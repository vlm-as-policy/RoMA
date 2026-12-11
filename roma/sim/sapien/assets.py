"""Repository, shard, catalog, URDF, and headless Vulkan/lavapipe loader for RoMA SAPIEN environments."""

from __future__ import annotations

import atexit
import json
import os
import shutil
import sys
import tarfile
import tempfile
import threading
from pathlib import Path
from typing import Any

_PRIVATE_TMP_LOCK = threading.Lock()
_PRIVATE_TMP_DIRS: dict[str, Path] = {}


def _get_private_temp_dir(kind: str) -> Path:
    """Return a per-process 0700 temporary directory cleaned up at interpreter exit."""
    with _PRIVATE_TMP_LOCK:
        existing = _PRIVATE_TMP_DIRS.get(kind)
        if existing is not None and existing.is_dir():
            return existing
        d = Path(tempfile.mkdtemp(prefix=f"roma_sapien_{kind}_"))
        os.chmod(d, 0o700)
        _PRIVATE_TMP_DIRS[kind] = d
        atexit.register(shutil.rmtree, d, True)
        return d

# Common locations where Mesa lavapipe Vulkan ICD manifests live on Linux.
_LAVAPIPE_ICD_CANDIDATES = (
    "/usr/share/vulkan/icd.d/lvp_icd.x86_64.json",
    "/usr/share/vulkan/icd.d/lvp_icd.aarch64.json",
    "/etc/vulkan/icd.d/lvp_icd.x86_64.json",
)


def configure_headless_lavapipe(icd_path: str | None = None) -> dict[str, str]:
    """Configure CPU lavapipe rendering environment variables before importing sapien.

    Returns the dictionary of applied environment variables. Never requires a GPU.
    """
    applied: dict[str, str] = {}

    # Force CPU-only visibility so SAPIEN never attempts to initialize CUDA/GPU Vulkan devices.
    if os.environ.get("ROMA_SAPIEN_ALLOW_GPU", "0") != "1":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ["NVIDIA_VISIBLE_DEVICES"] = ""
        applied["CUDA_VISIBLE_DEVICES"] = ""
        applied["NVIDIA_VISIBLE_DEVICES"] = ""

    if icd_path:
        os.environ["VK_ICD_FILENAMES"] = str(icd_path)
        applied["VK_ICD_FILENAMES"] = str(icd_path)
    elif not os.environ.get("VK_ICD_FILENAMES"):
        env_icd = os.environ.get("VULKAN_ICD")
        if env_icd:
            os.environ["VK_ICD_FILENAMES"] = env_icd
            applied["VK_ICD_FILENAMES"] = env_icd
        else:
            candidates = list(_LAVAPIPE_ICD_CANDIDATES)
            conda_prefix = os.environ.get("CONDA_PREFIX")
            if conda_prefix:
                candidates.insert(0, os.path.join(conda_prefix, "share/vulkan/icd.d/lvp_icd.x86_64.json"))
            # Check the active interpreter's prefix first so cross-env launches
            # (e.g. /path/to/sapien-env/bin/python from a GPU Ray worker) find sapien-env's mesalib.
            if sys.prefix:
                candidates.insert(0, os.path.join(sys.prefix, "share/vulkan/icd.d/lvp_icd.x86_64.json"))
            for cand in candidates:
                if os.path.isfile(cand):
                    os.environ["VK_ICD_FILENAMES"] = cand
                    applied["VK_ICD_FILENAMES"] = cand
                    break

    # SAPIEN's _vulkan_tricks.py scans __EGL_VENDOR_LIBRARY_DIRS or /usr/share/glvnd/egl_vendor.d.
    # On minimal containers without libglvnd, provide a private 0700 empty directory so import sapien succeeds.
    if not os.environ.get("__EGL_VENDOR_LIBRARY_DIRS") and not os.path.isdir("/usr/share/glvnd/egl_vendor.d"):
        egl_dir = _get_private_temp_dir("egl")
        os.environ["__EGL_VENDOR_LIBRARY_DIRS"] = str(egl_dir)
        applied["__EGL_VENDOR_LIBRARY_DIRS"] = str(egl_dir)

    if not os.environ.get("XDG_RUNTIME_DIR"):
        xdg_dir = _get_private_temp_dir("xdg")
        os.environ["XDG_RUNTIME_DIR"] = str(xdg_dir)
        applied["XDG_RUNTIME_DIR"] = str(xdg_dir)

    os.environ.setdefault("LP_NUM_THREADS", "2")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    return applied


def _load_jsonl_map(path: Path, key: str) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return out
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if key in row:
                out[str(row[key])] = row
    return out


class AssetRepository:
    """Indexed loader for RoMA SAPIEN environments tasks, episode metadata, 3D assets, fixtures, textures, and URDFs."""

    def __init__(
        self,
        repo_dir: str | Path,
        assets_dir: str | Path | None = None,
    ) -> None:
        self.repo_dir = Path(repo_dir).resolve()
        self.assets_dir = Path(assets_dir).resolve() if assets_dir else (self.repo_dir / "assets_unpacked")
        if not self.repo_dir.is_dir():
            raise FileNotFoundError(f"Repository directory does not exist: {self.repo_dir}")

        conv_path = self.repo_dir / "scene_conventions.json"
        if not conv_path.is_file():
            raise FileNotFoundError(f"Missing scene_conventions.json in {self.repo_dir}")
        self.conventions: dict[str, Any] = json.loads(conv_path.read_text(encoding="utf-8"))

        self.environments: dict[str, dict[str, Any]] = _load_jsonl_map(
            self.repo_dir / "environments.jsonl", "env_id"
        )
        self.rel_dir_to_env_id: dict[str, str] = {
            row["rel_dir"]: eid for eid, row in self.environments.items() if row.get("rel_dir")
        }

        self.objects_catalog: dict[str, dict[str, Any]] = _load_jsonl_map(
            self.repo_dir / "assets" / "catalog_objects.jsonl", "asset_id"
        )
        self.fixtures_catalog: dict[str, dict[str, Any]] = _load_jsonl_map(
            self.repo_dir / "assets" / "catalog_fixtures.jsonl", "model_id"
        )
        self.textures_catalog: dict[str, dict[str, Any]] = _load_jsonl_map(
            self.repo_dir / "assets" / "catalog_textures.jsonl", "texture_id"
        )
        self._tar_cache: dict[str, tuple[tarfile.TarFile, dict[str, tarfile.TarInfo]]] = {}

    def _confine_asset_path(self, rel_path: str) -> Path:
        resolved = (self.assets_dir / rel_path).resolve()
        try:
            resolved.relative_to(self.assets_dir)
        except ValueError as exc:
            raise ValueError(f"Asset path escapes assets_dir: {rel_path!r}") from exc
        return resolved

    def _confine_repo_path(self, path: Path) -> Path:
        resolved = path.resolve()
        try:
            resolved.relative_to(self.repo_dir)
        except ValueError as exc:
            raise ValueError(f"Path escapes repository root: {path}") from exc
        return resolved

    def close(self) -> None:
        for tf, _ in self._tar_cache.values():
            try:
                tf.close()
            except Exception:  # noqa: BLE001
                pass
        self._tar_cache.clear()

    def _read_from_tar(self, shard_rel: str, member_name: str) -> bytes:
        shard_resolved = self._confine_repo_path(self.repo_dir / shard_rel)
        shard_path = str(shard_resolved)
        cached = self._tar_cache.get(shard_path)
        if cached is None:
            tf = tarfile.open(shard_path, "r:gz")
            members: dict[str, tarfile.TarInfo] = {}
            for m in tf.getmembers():
                if not m.isfile():
                    continue
                norm = m.name[2:] if m.name.startswith("./") else m.name
                if norm.startswith("/") or ".." in Path(norm).parts:
                    continue
                members[norm] = m
            cached = (tf, members)
            self._tar_cache[shard_path] = cached
        tf, members = cached
        key = member_name[2:] if member_name.startswith("./") else member_name
        if key.startswith("/") or ".." in Path(key).parts:
            raise ValueError(f"Unsafe tar member name: {member_name!r}")
        info = members.get(key)
        if info is None:
            raise FileNotFoundError(f"Member {member_name!r} not found in shard {shard_rel}")
        handle = tf.extractfile(info)
        if handle is None:
            raise FileNotFoundError(f"Could not extract {member_name!r} from shard {shard_rel}")
        return handle.read()

    def _read_file_bytes(self, rel_path: str, shard_rel: str | None) -> bytes:
        direct = (self.repo_dir / rel_path).resolve()
        try:
            direct.relative_to(self.repo_dir)
        except ValueError as exc:
            raise ValueError(f"Task file path escapes repository root: {rel_path!r}") from exc
        if direct.is_file():
            return direct.read_bytes()
        if shard_rel:
            return self._read_from_tar(shard_rel, rel_path)
        raise FileNotFoundError(f"Task file not found on disk or in shard: {rel_path}")

    def resolve_env(self, spec: str) -> tuple[str, dict[str, Any] | None, Path | None]:
        """Resolve a caller spec to (env_id, env_index_row_or_None, direct_dir_or_None).

        Accepts:
          - env_id in environments.jsonl (e.g. 'franka_001')
          - relative path 'envs/<emb>/<task>' or '<emb>/<task>' inside repo_dir
          - directory path strictly inside repo_dir containing episode_meta.json
        """
        s = str(spec).strip().rstrip("/")
        if not s:
            raise KeyError("Empty environment spec")
        if s in self.environments:
            return s, self.environments[s], None

        rel_candidates = [s]
        if not s.startswith("envs/"):
            rel_candidates.append(f"envs/{s}")
        for cand in rel_candidates:
            if cand in self.rel_dir_to_env_id:
                eid = self.rel_dir_to_env_id[cand]
                return eid, self.environments[eid], None

        # Direct directory path strictly confined within self.repo_dir (blocks path traversal).
        candidates = [Path(s)] if Path(s).is_absolute() else [self.repo_dir / s, self.repo_dir / "envs" / s]
        for base in candidates:
            try:
                resolved = base.resolve()
                rel = str(resolved.relative_to(self.repo_dir))
            except (OSError, ValueError):
                continue
            if resolved.is_dir() and (resolved / "episode_meta.json").is_file():
                if rel in self.rel_dir_to_env_id:
                    eid = self.rel_dir_to_env_id[rel]
                    return eid, self.environments[eid], resolved
                return resolved.name, None, resolved

        raise KeyError(f"Unknown environment spec {spec!r} in repository {self.repo_dir}")

    def load_episode_files(self, spec: str) -> tuple[str, dict[str, Any], str, dict[str, Any]]:
        """Load (env_id, episode_meta, task_py_source, env_row) for a given spec."""
        env_id, row, direct_dir = self.resolve_env(spec)
        if direct_dir is not None:
            meta_path = self._confine_repo_path(direct_dir / "episode_meta.json")
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            task_path = direct_dir / "task.py"
            if task_path.exists():
                task_src = self._confine_repo_path(task_path).read_text(encoding="utf-8")
            else:
                task_src = str(((meta.get("spec") or {}).get("checker") or {}).get("source") or "")
            env_row = dict(row or {})
            if not env_row:
                known_embs = set((self.conventions.get("embodiments") or {}).keys())
                inferred_emb = meta.get("emb")
                if not inferred_emb:
                    parts = direct_dir.parts
                    for candidate in (parts[-2] if len(parts) >= 2 else "", parts[-3] if len(parts) >= 3 else ""):
                        if candidate in known_embs:
                            inferred_emb = candidate
                            break
                env_row = {
                    "env_id": env_id,
                    "embodiment": inferred_emb or "franka",
                    "task": direct_dir.name,
                    "rel_dir": str(direct_dir.relative_to(self.repo_dir)),
                }
            return env_id, meta, task_src, env_row

        assert row is not None
        rel_dir = row["rel_dir"]
        shard = row.get("shard")
        meta = json.loads(self._read_file_bytes(f"{rel_dir}/episode_meta.json", shard).decode("utf-8"))
        try:
            task_src = self._read_file_bytes(f"{rel_dir}/task.py", shard).decode("utf-8")
        except FileNotFoundError:
            task_src = str(((meta.get("spec") or {}).get("checker") or {}).get("source") or "")
        return env_id, meta, task_src, row

    def embodiment_config(self, emb: str) -> dict[str, Any]:
        """Return resolved embodiment config including URDF/SRDF paths and TCP offsets."""
        embs = self.conventions["embodiments"]
        if emb not in embs:
            raise KeyError(f"Unsupported embodiment {emb!r}; expected one of {sorted(embs)}")
        cfg = dict(embs[emb])
        urdf_rel = cfg["urdf"]
        srdf_rel = cfg["srdf"]
        tcp_lat = list(cfg.get("tcp_lateral_xy_m", [0.0, 0.0]))
        urdf_path = self._confine_asset_path(urdf_rel)
        srdf_path = self._confine_asset_path(srdf_rel)
        if not urdf_path.is_file():
            raise FileNotFoundError(
                f"Robot URDF not found: {urdf_path}. Unpack assets/robots.tar.gz into {self.assets_dir}."
            )
        if not srdf_path.is_file():
            raise FileNotFoundError(
                f"Robot SRDF not found: {srdf_path}. Unpack assets/robots.tar.gz into {self.assets_dir}."
            )
        cfg["name"] = emb
        cfg["urdf_path"] = str(urdf_path)
        cfg["srdf_path"] = str(srdf_path)
        cfg["tcp_lateral_xy_m"] = tcp_lat
        return cfg

    def resolve_object_record(
        self,
        name: str,
        spec_obj: dict[str, Any],
        prims: dict[str, Any],
        replay_catalog_rows: dict[str, Any],
    ) -> dict[str, Any]:
        """Merge catalog_objects.jsonl paths with replay.catalog_rows physics/semantic metadata."""
        aid = spec_obj.get("asset")
        rec: dict[str, Any] = {}

        # 1. Start from primitive definition if present in spec["prims"].
        if aid and aid in prims and isinstance(prims[aid], dict):
            for k, v in prims[aid].items():
                if k not in ("visual", "collision", "texture_file"):
                    rec[k] = v

        # 2. Merge replay.catalog_rows semantic/physics metadata (container, color, mass, friction, noun, etc.).
        rcr_entry = replay_catalog_rows.get(name)
        if isinstance(rcr_entry, dict) and isinstance(rcr_entry.get("row"), dict):
            for k, v in rcr_entry["row"].items():
                if k not in ("visual", "collision", "texture_file"):
                    rec[k] = v

        # 3. Merge sanitized asset catalog paths from assets/catalog_objects.jsonl.
        if aid and aid in self.objects_catalog:
            crow = self.objects_catalog[aid]
            for k, v in crow.items():
                if k in ("visual", "collision", "collision_multi", "shard", "source"):
                    rec[k] = v
                else:
                    rec.setdefault(k, v)

        # 4. Apply per-object spec overrides (mass, friction, restitution, static, scale).
        for k in ("mass", "friction", "restitution", "static", "scale", "scale_z", "color", "texture"):
            if spec_obj.get(k) is not None:
                rec[k] = spec_obj[k]

        rec.setdefault("asset_id", aid)
        rec.setdefault("mass", 0.1)
        rec.setdefault("friction", 0.5)
        rec.setdefault("restitution", 0.0)
        rec.setdefault("scale", 1.0)
        rec.setdefault("scale_z", 1.0)
        return rec

    def resolve_texture_path(self, texture_id: str | None) -> Path | None:
        if not texture_id:
            return None
        row = self.textures_catalog.get(texture_id)
        if row is None:
            return None
        fp = self._confine_asset_path(row["file"])
        return fp if fp.is_file() else None

    def resolve_fixture(self, model_id: str) -> tuple[Path, dict[str, Any]]:
        row = self.fixtures_catalog.get(model_id)
        if row is None:
            raise KeyError(f"Fixture {model_id!r} not found in assets/catalog_fixtures.jsonl")
        urdf_path = self._confine_asset_path(row["urdf"])
        if not urdf_path.is_file():
            raise FileNotFoundError(
                f"Fixture URDF not found: {urdf_path}. Unpack {row.get('shard')} into {self.assets_dir}."
            )
        return urdf_path, row
