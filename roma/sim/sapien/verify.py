"""Acceptance verification and full-dataset asset/URDF audit for roma.sim.sapien."""

from __future__ import annotations

import argparse
import base64
import io
import json
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.request import ProxyHandler, Request, build_opener

from PIL import Image

from roma.sim.sapien.assets import AssetRepository, configure_headless_lavapipe

_NO_PROXY_OPENER = build_opener(ProxyHandler({}))


def _extract_seed(meta: dict[str, Any]) -> int:
    app = meta.get("appearance") or {}
    if app.get("seed") is not None:
        return int(app["seed"])
    if meta.get("cam_seed") is not None:
        return int(meta["cam_seed"])
    return 0


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def audit_dataset(repo: AssetRepository, *, out_dir: Path | None = None) -> dict[str, Any]:
    """Audit all environments in a RoMA SAPIEN environment directory for visual, collision, fixture, texture, and robot URDF resolution."""
    total = 0
    ok_total = 0
    by_split: dict[str, Counter[str]] = {}
    by_emb: dict[str, Counter[str]] = {}
    failures: list[dict[str, Any]] = []
    runnable_train: list[dict[str, Any]] = []
    runnable_val: list[dict[str, Any]] = []

    for env_id, row in repo.environments.items():
        total += 1
        emb = row["embodiment"]
        raw_splits = row.get("splits")
        if isinstance(raw_splits, list) and raw_splits:
            splits = [str(s) for s in raw_splits]
        elif row.get("split"):
            splits = [str(row["split"])]
        else:
            splits = ["default"]
        errs: list[str] = []

        try:
            _, meta, task_src, _ = repo.load_episode_files(env_id)
        except Exception as exc:  # noqa: BLE001
            errs.append(f"load_failed:{exc}")
            meta, task_src = {}, ""

        if not errs:
            # 1. Robot URDF/SRDF
            try:
                repo.embodiment_config(emb)
            except Exception as exc:  # noqa: BLE001
                errs.append(f"robot_urdf:{exc}")

            spec = meta.get("spec") or {}
            prims = spec.get("prims") or {}
            rcr = (meta.get("replay") or {}).get("catalog_rows") or {}

            # 2. Objects: visual + collision
            for oname, ocfg in (spec.get("objects") or {}).items():
                rec = repo.resolve_object_record(oname, ocfg, prims, rcr)
                aid = rec.get("asset_id")
                if rec.get("shape") in ("box", "plane", "wall", "ramp", "tray", "cylinder"):
                    continue
                vis = rec.get("visual")
                cols = rec.get("collision") or []
                if not vis:
                    errs.append(f"missing_visual:{oname}={aid}")
                else:
                    try:
                        vis_path = repo._confine_asset_path(str(vis))
                        if not vis_path.is_file():
                            errs.append(f"missing_visual:{oname}={aid}")
                    except ValueError as exc:
                        errs.append(f"invalid_visual_path:{oname}={aid}:{exc}")
                if not cols:
                    errs.append(f"missing_collision_entry:{oname}={aid}")
                else:
                    for c in cols:
                        try:
                            col_path = repo._confine_asset_path(str(c))
                            if not col_path.is_file():
                                errs.append(f"missing_collision_file:{oname}={aid}:{c}")
                        except ValueError as exc:
                            errs.append(f"invalid_collision_path:{oname}={aid}:{c}:{exc}")

            # 3. Fixtures: URDF
            for fname, fcfg in (spec.get("fixtures") or {}).items():
                fid = fcfg.get("asset")
                try:
                    repo.resolve_fixture(str(fid))
                except Exception as exc:  # noqa: BLE001
                    errs.append(f"fixture:{fname}={fid}:{exc}")

            # 4. Textures: verify any referenced texture IDs resolve on disk
            if repo.textures_catalog:
                app_textures = (meta.get("appearance") or {}).get("textures") or {}
                spec_textures = spec.get("textures") or {}
                tex_ids: list[tuple[str, str]] = []
                for slot_key, entry in app_textures.items():
                    tid = entry.get("id") if isinstance(entry, dict) else entry
                    if tid:
                        tex_ids.append((f"appearance.{slot_key}", str(tid)))
                for slot_key, tid in spec_textures.items():
                    if tid:
                        tex_ids.append((f"spec.{slot_key}", str(tid)))
                for oname, ocfg in (spec.get("objects") or {}).items():
                    tid = ocfg.get("texture_id") or ocfg.get("texture")
                    if tid:
                        tex_ids.append((f"object.{oname}", str(tid)))
                for loc, tid in tex_ids:
                    if repo.resolve_texture_path(tid) is None:
                        errs.append(f"missing_texture:{loc}={tid}")

            # 5. Syntax check task.py
            if not task_src.strip():
                errs.append("empty_task_py")
            else:
                try:
                    compile(task_src, "<task.py>", "exec")
                except SyntaxError as exc:
                    errs.append(f"task_syntax:{exc}")

        ok = len(errs) == 0
        if ok:
            ok_total += 1
            seed_val = _extract_seed(meta)
            entry = {
                "spec": env_id,
                "seed": seed_val,
                "embodiment": emb,
                "rel_dir": row["rel_dir"],
                "task": str(meta.get("task") or row.get("canonical_text") or ""),
            }
            if "val" in splits:
                runnable_val.append(entry)
            elif emb in ("franka", "piper_pika"):
                runnable_train.append(entry)
        else:
            failures.append({"env_id": env_id, "embodiment": emb, "splits": splits, "errors": errs})

        by_emb.setdefault(emb, Counter())["total"] += 1
        by_emb[emb]["ok" if ok else "fail"] += 1
        for sp in splits:
            by_split.setdefault(sp, Counter())["total"] += 1
            by_split[sp]["ok" if ok else "fail"] += 1

    report = {
        "total": total,
        "ok": ok_total,
        "failed": total - ok_total,
        "by_embodiment": {k: dict(v) for k, v in sorted(by_emb.items())},
        "by_split": {k: dict(v) for k, v in sorted(by_split.items())},
        "runnable_train_franka_piper_pika": len(runnable_train),
        "runnable_val": len(runnable_val),
        "sample_failures": failures[:20],
    }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "audit_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        with (out_dir / "runnable_train.jsonl").open("w", encoding="utf-8") as f:
            for item in runnable_train:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        with (out_dir / "runnable_val.jsonl").open("w", encoding="utf-8") as f:
            for item in runnable_val:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
    return report


def _http_json(url: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    if payload is None:
        req = Request(url, method="GET")
    else:
        req = Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
    with _NO_PROXY_OPENER.open(req, timeout=180.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def verify_acceptance(
    repo: AssetRepository,
    *,
    franka_env_id: str | None = None,
    piper_pika_env_id: str | None = None,
    out_dir: Path,
    vulkan_icd: str | None = None,
) -> dict[str, Any]:
    """Run live SAPIEN 3.0 + mplib 0.2.1 + HTTP server acceptance checks."""
    configure_headless_lavapipe(vulkan_icd)
    from roma.sim.sapien.server import SapienServerPool, _DualStackHTTPServer, make_handler
    from roma.sim.sapien.world import SapienWorld

    targets = [
        (tag, eid)
        for tag, eid in (("franka_drawer", franka_env_id), ("piper_pika", piper_pika_env_id))
        if eid
    ]
    if not targets:
        raise ValueError("No acceptance environments available for verify_acceptance")

    out_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}

    # Part A: Direct world verification (initial check()==False, goal() -> check()==True)
    for tag, eid in targets:
        _, meta, _, _ = repo.load_episode_files(eid)
        seed = _extract_seed(meta)
        w = SapienWorld(repo, eid, seed=seed)
        try:
            init_check = w.check_task(allow_settle=False)
            views = w.render_views()
            goal_ops = w.apply_goal()
            goal_check = w.check_task(allow_settle=False)
            goal_views = w.render_views()

            for cname, arr in views.items():
                Image.fromarray(arr).save(out_dir / f"{tag}_init_{cname}.jpg", quality=92)
            for cname, arr in goal_views.items():
                Image.fromarray(arr).save(out_dir / f"{tag}_goal_{cname}.jpg", quality=92)

            results[tag] = {
                "env_id": eid,
                "embodiment": w.emb,
                "seed": seed,
                "instruction": w.instruction,
                "init_check": init_check,
                "goal_ops": goal_ops,
                "goal_check": goal_check,
                "init_shapes": {k: list(v.shape) for k, v in views.items()},
            }
            _require(init_check is False, f"{tag}: expected initial check()==False, got True")
            _require(goal_check is True, f"{tag}: expected goal() check()==True, got False")
        finally:
            w.close()

    # Part B: Full HTTP server verification (/health, /reset, /keepalive, /step with SKIPPED, /close)
    pool = SapienServerPool(
        repo_dir=repo.repo_dir,
        assets_dir=repo.assets_dir,
        workers=2,
        episodes_per_worker=2,
        allow_done=True,
        vulkan_icd=vulkan_icd,
    )
    server = _DualStackHTTPServer(("127.0.0.1", 0), make_handler(pool))
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{port}"

    try:
        health = _http_json(f"{base_url}/health")
        _require(health["status"] == "ok", f"Unhealthy server: {health}")
        http_results: dict[str, Any] = {"health": health}

        for tag, eid in targets:
            _, meta, _, _ = repo.load_episode_files(eid)
            seed = _extract_seed(meta)

            r_reset = _http_json(
                f"{base_url}/reset", {"spec": eid, "seed": seed, "max_turns": 10}
            )
            ep_id = r_reset["episode_id"]
            _require(bool(r_reset["system"] and r_reset["user_text"]), f"{tag}: empty reset prompt")
            _require(r_reset["image_names"] == ["front", "wrist"], f"{tag}: unexpected image_names {r_reset['image_names']}")
            _require(len(r_reset["images"]) == 2, f"{tag}: expected 2 images, got {len(r_reset['images'])}")
            img_sizes = []
            for b64 in r_reset["images"]:
                im = Image.open(io.BytesIO(base64.b64decode(b64)))
                _require(im.format == "JPEG", f"{tag}: expected JPEG, got {im.format}")
                _require(im.size == (384, 384), f"{tag}: expected 384x384, got {im.size}")
                img_sizes.append(list(im.size))

            ka = _http_json(f"{base_url}/keepalive", {"episode_id": ep_id})
            _require(ka == {}, f"{tag}: unexpected keepalive response {ka}")

            # Turn 1: Valid RoMA <think>/NOTES:/COMMANDS: reply exercising move, rotate, point, gripper, wait, home
            if tag == "franka_drawer":
                cmd_block1 = "move z -2\nrotate yaw 15\ngripper close\nwait"
            else:
                # PiPER+Pika starts folded at joint2 ~ 0; unfold forward first, then test point/gripper/wait.
                cmd_block1 = "point down45\nmove +5 +0 +0\ngripper close\nwait"
            reply1 = (
                "<think>\nTesting closed-loop primitive execution and settle in SAPIEN.\n</think>\n"
                "NOTES:\nTurn 1 smoke commands.\n"
                "COMMANDS:\n"
                f"{cmd_block1}\n"
            )
            r_step1 = _http_json(f"{base_url}/step", {"episode_id": ep_id, "reply": reply1})
            _require(r_step1["info"]["valid"] is True, f"{tag}: turn 1 rejected: {r_step1['info']}")
            _require(len(r_step1["info"]["feedback"]) == 4, f"{tag}: expected 4 feedback items")
            _require(
                all(fb["ok"] is True for fb in r_step1["info"]["feedback"]),
                f"{tag}: turn 1 command failed: {r_step1['info']['feedback']}",
            )

            # Turn 2: Deliberate failure (out-of-bounds single-axis move) followed by command -> must be SKIPPED!
            reply2 = (
                "<think>\nTesting failure and SKIPPED propagation.\n</think>\n"
                "NOTES:\nTurn 2 skip check.\n"
                "COMMANDS:\n"
                "move x 99\n"
                "home\n"
            )
            r_step2 = _http_json(f"{base_url}/step", {"episode_id": ep_id, "reply": reply2})
            _require(r_step2["info"]["valid"] is True, f"{tag}: turn 2 rejected")
            fbs2 = r_step2["info"]["feedback"]
            _require(fbs2[0]["ok"] is False and fbs2[0]["skipped"] is False, f"{tag}: expected cmd 1 fail: {fbs2}")
            _require(fbs2[1]["skipped"] is True, f"{tag}: expected cmd 2 SKIPPED: {fbs2}")
            _require("SKIPPED" in r_step2["user_text"], f"{tag}: SKIPPED missing from user_text")

            # Turn 3: Test gripper open + home + done when task is incomplete -> terminal done=True, outcome='done_without_success'
            reply3 = (
                "<think>\nReopening gripper, homing, and terminating smoke episode.\n</think>\n"
                "NOTES:\nDone.\n"
                "COMMANDS:\n"
                "gripper open\n"
                "home\n"
                "done\n"
            )
            r_step3 = _http_json(f"{base_url}/step", {"episode_id": ep_id, "reply": reply3})
            _require(r_step3["done"] is True, f"{tag}: expected done=True")
            _require(r_step3["outcome"] == "done_without_success", f"{tag}: unexpected outcome {r_step3['outcome']}")
            _require(r_step3["reward"] == 0.0, f"{tag}: unexpected reward {r_step3['reward']}")

            # Verify idempotent /close after terminal step
            r_close = _http_json(f"{base_url}/close", {"episode_id": ep_id})
            _require(r_close == {}, f"{tag}: unexpected /close response {r_close}")

            http_results[tag] = {
                "reset_s": r_reset["reset_s"],
                "jpeg_sizes": img_sizes,
                "step1_feedback": r_step1["info"]["feedback"],
                "step2_feedback": fbs2,
                "step3_outcome": r_step3["outcome"],
                "step3_reward": r_step3["reward"],
            }

        results["http"] = http_results
    finally:
        server.shutdown()
        server.server_close()
        pool.shutdown()

    (out_dir / "acceptance_report.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results


def _default_env_ids(repo: AssetRepository) -> tuple[str | None, str | None]:
    def _pick(emb: str) -> str | None:
        preferred = next(
            (
                eid
                for eid, r in repo.environments.items()
                if r.get("embodiment") == emb
                and r.get("n_fixtures", 0) > 0
                and "drawer" in str(r.get("canonical_text", "")).lower()
            ),
            None,
        )
        if preferred is not None:
            return preferred
        return next((eid for eid, r in repo.environments.items() if r.get("embodiment") == emb), None)

    return _pick("franka"), _pick("piper_pika")


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit RoMA SAPIEN environment assets and run SAPIEN acceptance tests.")
    ap.add_argument("--repo-dir", type=Path, required=True)
    ap.add_argument("--assets-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--franka-env", default=None)
    ap.add_argument("--piper-pika-env", default=None)
    ap.add_argument("--vulkan-icd", default=None)
    ap.add_argument("--skip-audit", action="store_true")
    ap.add_argument("--skip-acceptance", action="store_true")
    args = ap.parse_args()

    repo = AssetRepository(args.repo_dir, args.assets_dir)
    try:
        summary: dict[str, Any] = {}
        if not args.skip_audit:
            t0 = time.monotonic()
            summary["audit"] = audit_dataset(repo, out_dir=args.out_dir)
            summary["audit_s"] = round(time.monotonic() - t0, 2)
        if not args.skip_acceptance:
            def_franka, def_pp = _default_env_ids(repo)
            franka_env = args.franka_env or def_franka
            piper_pika_env = args.piper_pika_env or def_pp
            t0 = time.monotonic()
            summary["acceptance"] = verify_acceptance(
                repo,
                franka_env_id=franka_env,
                piper_pika_env_id=piper_pika_env,
                out_dir=args.out_dir,
                vulkan_icd=args.vulkan_icd,
            )
            summary["acceptance_s"] = round(time.monotonic() - t0, 2)
        print(json.dumps(summary, indent=2))
        audit = summary.get("audit")
        if isinstance(audit, dict) and (audit.get("failed", 0) > 0 or audit.get("total", 0) == 0):
            raise SystemExit(1)
    finally:
        repo.close()


if __name__ == "__main__":
    main()
