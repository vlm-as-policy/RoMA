"""MuJoCo / robosuite LIBERO-Pro world and episode wrapper for RoMA zero-shot evaluation.

Exposes LIBERO-Pro scenes and official ``.pruned_init`` states behind RoMA's
base-frame primitive action vocabulary, dual-view calibrated cameras
(``agentview`` as ``front`` and ``robot0_eye_in_hand`` as ``wrist``, rendered at
2x supersampling and box-downsampled to 384x384), and binary task success check.

Supports both upstream ``Zxy-MLlab/LIBERO-PRO`` (``libero.libero.envs``) and
``liberopro`` (``liberopro.liberopro.envs``) package layouts automatically.
"""

from __future__ import annotations

import hashlib
import importlib
import math
import os
from pathlib import Path
from typing import Any

from roma.protocol.actions import MAX_COMMANDS_PER_TURN
from roma.sim.libero_pro.protocol import (
    DEFAULT_PROMPT_VARIANT,
    EMPTY_CLOSE_CM,
    MAX_MOVE_CM,
    OPEN_CM,
    PROMPT_VARIANTS,
    Z_MIN_CM,
    build_libero_system_prompt,
    build_libero_turn_prompt,
    format_camera_calibration,
    parse_libero_command,
    resolve_bddl_path,
    resolve_init_file,
    validate_libero_reply,
)

CM = 100.0
IMAGE_SIZE = 384
SUPERSAMPLE = 2
CAMS = {"front": "agentview", "wrist": "robot0_eye_in_hand"}
GRIPPER_STEPS = 12
WAIT_STEPS = 10
SETTLE_STEPS = 40
HOME_TOL_RAD = 0.02
POS_OK_CM = 1.0
ROT_OK_DEG = 5.0
IK_POS_M = 0.002
IK_ROT_RAD = math.radians(1.5)
IK_RESTARTS = 8
SCAN_CM = 2.0
MAX_WRIST_TURN_DEG = 30.0
LINE_CM = 1.0
LINE_DEG = 3.0
LINE_JUMP_RAD = 0.5
LINE_SPLITS = 3
JOINT_STEP_RAD = 0.03
DRIVE_KP = 400
TRACK_RAD = 0.3
SETTLE_MAX = 60
SETTLE_RAD = 0.005
DEFAULT_MAX_STEPS = 4000

NO_ORIENT = "no joint solution for this gripper orientation"
NO_ORIENT_HERE = (
    "no joint solution for this gripper orientation at the target "
    "(reachable with the gripper turned: 'rotate yaw')"
)
WRIST_LIMIT = "wrist joint limit (turn the other way, or home first)"
WRIST_TURN = "would turn the wrist {:.0f} deg"
SKIP_NOTE = "an earlier command in this turn failed"


def _import_offscreen_env():
    """Import ``OffScreenRenderEnv`` from ``liberopro`` or upstream ``libero``."""
    os.environ.setdefault("MUJOCO_GL", "osmesa")
    if os.environ.get("MUJOCO_GL") == "osmesa":
        os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")

    errors: list[str] = []
    for mod_name in ("liberopro.liberopro.envs", "libero.libero.envs"):
        try:
            mod = importlib.import_module(mod_name)
            return mod.OffScreenRenderEnv
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{mod_name}: {exc}")
    raise ImportError(
        "Could not import OffScreenRenderEnv from liberopro or libero. "
        "Install LIBERO-PRO first (see examples/eval/libero_pro/README.md). "
        f"Import errors: {'; '.join(errors)}"
    )


def _load_init_states(bddl_path: Path):
    """Load the official ``.pruned_init`` array for ``bddl_path`` if present."""
    init_path = resolve_init_file(bddl_path)
    if init_path is None:
        return None
    import torch

    return torch.load(str(init_path), weights_only=False)


class LiberoProWorld:
    """Robosuite / LIBERO-Pro MuJoCo scene behind RoMA's base-frame primitive interface."""

    cams = CAMS
    max_open_cm = OPEN_CM

    def __init__(
        self,
        bddl_file: str | Path,
        *,
        seed: int = 0,
        init_states: Any = None,
        image_size: int = IMAGE_SIZE,
        supersample: int = SUPERSAMPLE,
    ) -> None:
        import numpy as np

        self._np = np
        OffScreenRenderEnv = _import_offscreen_env()

        self.bddl_file = str(Path(bddl_file).resolve())
        self.out_size = int(image_size)
        self.supersample = max(1, int(supersample))
        self.render_size = self.out_size * self.supersample
        self.seed = int(seed)
        self.init_states = init_states
        self.cams = dict(CAMS)
        self._ikd: Any = None
        self.cmd_exec: dict[str, Any] = {}

        self.env = OffScreenRenderEnv(
            bddl_file_name=self.bddl_file,
            camera_heights=self.render_size,
            camera_widths=self.render_size,
            use_camera_obs=False,
            ignore_done=True,
            horizon=10**7,
        )
        self.env.seed(self.seed)
        self.e = self.env.env
        # Preserve the constructor initializer list so repeated resets stay deterministic.
        self._reset_property_initializers = list(self.e.object_property_initializers)
        self.reset()
        self.render(self.cams["front"])

    def close(self) -> None:
        """Release MuJoCo and offscreen OpenGL resources cleanly."""
        ctx = getattr(self.e.sim, "_render_context_offscreen", None)
        if ctx is not None:
            ctx.gl_ctx.make_current()
        self.env.close()
        del ctx

    # ------------------------------------------------------------------ frames
    def _ids(self) -> None:
        np = self._np
        m = self.e.sim.model
        rb = self.e.robots[0]
        self._site = m.site_name2id(rb.controller.eef_name)
        hand = rb.robot_model.eef_name
        self._hand = m.body_name2id(hand if hand.startswith("robot0_") else "robot0_" + hand)
        self._qadr = [m.jnt_qposadr[m.joint_name2id(n)] for n in rb.robot_joints]
        self._dof = [m.jnt_dofadr[m.joint_name2id(n)] for n in rb.robot_joints]
        self._jrange = np.array([m.jnt_range[m.joint_name2id(n)] for n in rb.robot_joints])
        self._ikd = None

    def reseed(self, seed: int) -> None:
        """Reuse this compiled MuJoCo world with a new seed / official init state."""
        self.seed = int(seed)
        self.env.seed(self.seed)
        self.reset()

    def reset(self) -> None:
        np = self._np
        self._ids()
        self.e.object_property_initializers = list(self._reset_property_initializers)
        self.obs = self.env.reset()
        if self.init_states is not None:
            self.obs = self.env.set_init_state(self.init_states[self.seed % len(self.init_states)])
        self.steps_used = 0
        self.grip_cmd = -1.0
        a = np.zeros(7)
        a[6] = self.grip_cmd
        for _ in range(SETTLE_STEPS):
            self.obs, _, _, _ = self.env.step(a)
        self._ids()
        self.home_q = self._joint_pos()
        self.home_pos, self.home_rot = self._tcp()
        m, d = self.e.sim.model, self.e.sim.data
        base_id = m.body_name2id("robot0_base")
        self.base = np.array(d.body_xpos[base_id]).copy()
        self.base_rot = np.array(d.body_xmat[base_id]).reshape(3, 3).copy()
        self.support, self.support_z = self._support()
        self.table_top = self.support_z

    def _support(self) -> tuple[str, float]:
        np = self._np
        m, d = self.e.sim.model, self.e.sim.data
        corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        tops: list[float] = []
        for g in range(m.ngeom):
            if m.geom_contype[g] and "table" in (m.body_id2name(m.geom_bodyid[g]) or "").lower():
                c, h = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
                pts = d.geom_xpos[g] + (corners * h + c) @ d.geom_xmat[g].reshape(3, 3).T
                tops.append(float(pts[:, 2].max()))
        if tops:
            return "table", max(tops)
        return "floor", float(d.geom_xpos[m.geom_name2id("floor")][2])

    @property
    def support_top(self) -> str:
        return "table top" if self.support == "table" else "floor"

    def w2b(self, p: Any) -> Any:
        return (self._np.asarray(p, float) - self.base) @ self.base_rot

    def b2w(self, p: Any) -> Any:
        return self._np.asarray(p, float) @ self.base_rot.T + self.base

    def v_b(self, v: Any) -> Any:
        return self._np.asarray(v, float) @ self.base_rot

    def v_w(self, v: Any) -> Any:
        return self._np.asarray(v, float) @ self.base_rot.T

    def _joint_pos(self) -> Any:
        return self._np.array(self.e.robots[0]._joint_positions)

    def _tcp(self) -> tuple[Any, Any]:
        from scipy.spatial.transform import Rotation as R

        d = self.e.sim.data
        return (
            self._np.array(d.site_xpos[self._site]),
            R.from_matrix(self._np.array(d.body_xmat[self._hand]).reshape(3, 3)),
        )

    # ------------------------------------------------------------------ state
    def opening_cm(self) -> float:
        g = self.obs["robot0_gripper_qpos"]
        return float(min(abs(g[0]) + abs(g[1]), OPEN_CM / CM) * CM)

    def state(self) -> dict[str, Any]:
        p, rot = self._tcp()
        mat = rot.as_matrix()
        return {
            "pos": (self.w2b(p) * CM).round(1).tolist(),
            "approach": self.v_b(mat[:, 2]).round(2).tolist(),
            "finger_axis": self.v_b(mat[:, 1]).round(2).tolist(),
            "opening_cm": round(self.opening_cm(), 1),
        }

    def state_text(self) -> str:
        s = self.state()

        def _f1(vals: list[float]) -> str:
            return "(" + ", ".join(f"{x:.1f}" for x in vals) + ")"

        def _f2(vals: list[float]) -> str:
            return "(" + ", ".join(f"{x:.2f}" for x in vals) + ")"

        return (
            f"gripper position (fingertip centre) = {_f1(s['pos'])} cm, "
            f"approach = {_f2(s['approach'])}, "
            f"finger axis = {_f2(s['finger_axis'])}, "
            f"opening = {s['opening_cm']:.1f} cm\n"
            f"steps used: {self.steps_used}"
        )

    def brief(self) -> str:
        s = self.state()
        return "tip@(" + ", ".join(str(round(v)) for v in s["pos"]) + f") opening {s['opening_cm']:.1f} cm"

    def start_note(self) -> str:
        p = self.w2b(self.home_pos) * CM
        a = self.v_b(self.home_rot.as_matrix()[:, 2])
        look = "fingers pointing down" if a[2] < -0.9 else f"approach ({a[0]:.2f}, {a[1]:.2f}, {a[2]:.2f})"
        h = p[2] - (self.support_z - self.base[2]) * CM
        return f"{look}, about {p[0]:.0f} cm in front of the base, {h:.0f} cm above the {self.support_top}"

    # ------------------------------------------------------------------ IK & planning
    def _ik(self, p_w: Any, r_w: Any, **kwargs: Any) -> bool:
        return self._ik_q(p_w, r_w, **kwargs) is not None

    def _ik_q(
        self,
        p_w: Any,
        r_w: Any,
        *,
        wrist_free: bool = False,
        iters: int = 300,
        local: bool = False,
        seeds: Any = None,
    ) -> Any:
        import mujoco
        from scipy.spatial.transform import Rotation as R

        np = self._np
        m = self.e.sim.model._model
        if self._ikd is None:
            self._ikd = mujoco.MjData(m)
            rng = np.random.default_rng(540)
            lo0, hi0 = self._jrange[:, 0], self._jrange[:, 1]
            self._ik_seeds = [lo0 + (hi0 - lo0) * (0.1 + 0.8 * rng.random(len(lo0))) for _ in range(IK_RESTARTS)]
            self._ik_jit = [0.25 * (rng.random(len(lo0)) - 0.5) for _ in range(2)]

        d, live = self._ikd, self.e.sim.data._data
        lo, hi = self._jrange[:, 0].copy(), self._jrange[:, 1].copy()
        if wrist_free:
            lo[-1], hi[-1] = -4.0 * math.pi, 4.0 * math.pi

        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        q_now = np.array([live.qpos[a] for a in self._qadr])
        if seeds == "near":
            seed_list = [q_now, self.home_q]
        elif seeds is None:
            seed_list = [q_now] + (
                [q_now + j for j in self._ik_jit] if local else [self.home_q] + self._ik_seeds
            )
        else:
            seed_list = list(seeds)

        d.qpos[:] = live.qpos
        for q0 in seed_list:
            q = np.clip(q0, lo, hi)
            for _ in range(iters):
                d.qpos[self._qadr] = q
                mujoco.mj_kinematics(m, d)
                mujoco.mj_comPos(m, d)
                ep = p_w - d.site_xpos[self._site]
                er = (r_w * R.from_matrix(d.xmat[self._hand].reshape(3, 3)).inv()).as_rotvec()
                if np.linalg.norm(ep) < IK_POS_M and np.linalg.norm(er) < IK_ROT_RAD:
                    return q
                mujoco.mj_jacSite(m, d, jp, jr, self._site)
                jac = np.vstack([jp[:, self._dof], jr[:, self._dof]])
                dq = jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(6), np.r_[ep, er])
                norm = np.linalg.norm(dq)
                q_new = np.clip(q + (dq * 0.2 / norm if norm > 0.2 else dq), lo, hi)
                if np.abs(q_new - q).max() < 1e-6:
                    break
                q = q_new
        return None

    def _fk(self, q: Any) -> tuple[Any, Any]:
        import mujoco
        from scipy.spatial.transform import Rotation as R

        np = self._np
        m, d = self.e.sim.model._model, self._ikd
        d.qpos[:] = self.e.sim.data._data.qpos
        d.qpos[self._qadr] = q
        mujoco.mj_kinematics(m, d)
        return np.array(d.site_xpos[self._site]), R.from_matrix(d.xmat[self._hand].reshape(3, 3))

    def _fail_cause(self, p_w: Any, r_w: Any) -> str:
        from scipy.spatial.transform import Rotation as R

        np = self._np
        p0, _ = self._tcp()
        dist = float(np.linalg.norm(p_w - p0) * CM)
        if dist < 1e-6 or not self._ik(p0, r_w):
            return WRIST_LIMIT if self._ik(p0, r_w, wrist_free=True) else NO_ORIENT
        for yaw in range(15, 180, 15):
            if self._ik(p_w, r_w * R.from_euler("z", yaw, degrees=True), seeds="near"):
                return NO_ORIENT_HERE
        steps, good = max(1, int(dist // SCAN_CM)), 0.0
        for k in range(1, steps + 1):
            frac = k / steps
            if not self._ik(p0 + frac * (p_w - p0), r_w):
                lo, hi = good, frac
                for _ in range(3):
                    mid = (lo + hi) / 2.0
                    lo, hi = (mid, hi) if self._ik(p0 + mid * (p_w - p0), r_w) else (lo, mid)
                good = lo
                break
            good = frac
        beyond = (1.0 - good) * dist
        return f"out of reach ({beyond:.0f} cm beyond reach)" if beyond >= 0.5 else NO_ORIENT

    # ------------------------------------------------------------------ motion
    def _step(self, action: Any) -> None:
        self.obs, _, _, _ = self.env.step(action)
        self.steps_used += 1

    @staticmethod
    def _densify(qs: list[Any], step: float = JOINT_STEP_RAD) -> list[Any]:
        import numpy as np

        out = [qs[0]]
        for q in qs[1:]:
            n = max(1, int(math.ceil(float(np.abs(q - out[-1]).max()) / step)))
            out.extend(out[-1] + (q - out[-1]) * (i / n) for i in range(1, n + 1))
        return out

    def _line(self, q0: Any, p0: Any, r0: Any, p_w: Any, r_w: Any, *, wrist_free: bool = False) -> list[Any] | None:
        from scipy.spatial.transform import Rotation as R, Slerp

        np = self._np
        dist = float(np.linalg.norm(p_w - p0) * CM)
        ang = math.degrees(float(np.linalg.norm((r_w * r0.inv()).as_rotvec())))
        n = max(1, int(math.ceil(dist / LINE_CM)), int(math.ceil(ang / LINE_DEG)))
        slerp = Slerp([0, 1], R.concatenate([r0, r_w]))
        qs, f0 = [q0], 0.0

        def _step_seg(fa: float, fb: float, depth: int) -> bool:
            q = self._ik_q(p0 + fb * (p_w - p0), slerp(fb), seeds=[qs[-1]], iters=100, wrist_free=wrist_free)
            if q is not None and float(np.abs(q - qs[-1]).max()) <= LINE_JUMP_RAD:
                qs.append(q)
                return True
            if depth >= LINE_SPLITS:
                if q is None:
                    why = "no IK"
                else:
                    diff = np.abs(q - qs[-1])
                    why = f"jump {float(diff.max()):.2f} rad (joint {int(diff.argmax()) + 1})"
                self.line_fail = {"at": round(fb, 3), "why": why}
                return False
            mid = (fa + fb) / 2.0
            return _step_seg(fa, mid, depth + 1) and _step_seg(mid, fb, depth + 1)

        for i in range(1, n + 1):
            if not _step_seg(f0, i / n, 0):
                return None
            f0 = i / n
        return qs

    def _ik_all(self, p_w: Any, r_w: Any) -> list[Any]:
        np = self._np
        q_now = self._joint_pos()
        out: list[Any] = []
        for q0 in [q_now, self.home_q] + self._ik_seeds:
            q = self._ik_q(p_w, r_w, seeds=[q0])
            if q is not None and all(float(np.abs(q - x).max()) > 0.05 for x in out):
                out.append(q)
        return out

    def _plan(
        self,
        p_w: Any,
        r_w: Any,
        limit_deg: float,
        *,
        turn: bool = False,
        explain: bool = True,
    ) -> tuple[list[Any] | None, str | None]:
        np = self._np
        p0, r0 = self._tcp()
        q0 = self._joint_pos()
        if self._ikd is None:
            self._ik(p0, r0, seeds=[q0])
        self.line_fail: dict[str, Any] | None = None
        qs = self._line(q0, p0, r0, p_w, r_w)
        if qs is not None:
            return self._densify(qs), None
        self.cmd_exec["line_fail"] = self.line_fail
        if turn and self._line(q0, p0, r0, p_w, r_w, wrist_free=True) is not None:
            return None, WRIST_LIMIT
        sols = self._ik_all(p_w, r_w)
        if not sols and not explain:
            return None, "unreachable"
        if not sols:
            if float(np.linalg.norm(p_w - p0) * CM) < 0.1:
                return None, WRIST_LIMIT if self._ik(p_w, r_w, wrist_free=True) else NO_ORIENT
            return None, self._fail_cause(p_w, r_w)
        best: tuple[float, list[Any]] | None = None
        for qg in sols:
            path = self._densify([q0, qg])
            max_turn = max(
                math.degrees(float(np.linalg.norm((self._fk(qk)[1] * r0.inv()).as_rotvec())))
                for qk in path[::3] + [qg]
            )
            if best is None or max_turn < best[0]:
                best = (max_turn, path)
        assert best is not None
        self.cmd_exec["plan"] = {"type": "joint", "solutions": len(sols), "wrist_turn_deg": round(best[0], 1)}
        if best[0] > limit_deg + 1.0:
            return None, WRIST_TURN.format(best[0])
        return best[1], None

    @staticmethod
    def _osc_hold(osc: Any) -> None:
        osc.update(force=True)
        osc.reset_goal()

    def _drive(self, path: list[Any]) -> bool:
        from robosuite.controllers import controller_factory, load_controller_config

        np = self._np
        rb = self.e.robots[0]
        cfg = load_controller_config(default_controller="JOINT_POSITION")
        cfg.update(
            {
                k: rb.controller_config[k]
                for k in (
                    "robot_name",
                    "sim",
                    "eef_name",
                    "eef_rot_offset",
                    "joint_indexes",
                    "actuator_range",
                    "policy_freq",
                    "ndim",
                )
            }
        )
        cfg["kp"] = DRIVE_KP
        ctrl = controller_factory("JOINT_POSITION", cfg)
        target = {"q": self._joint_pos()}
        orig_set_goal = ctrl.set_goal
        ctrl.set_goal = lambda action, set_qpos=None: orig_set_goal(np.zeros(len(target["q"])), set_qpos=target["q"])

        osc, action_dim = rb.controller, self.e._action_dim
        rb.controller, self.e._action_dim = ctrl, action_dim + 1
        ctrl.reset_goal()
        a = np.zeros(action_dim + 1)
        blocked, errs = False, []
        try:
            for qk in path:
                if float(np.abs(target["q"] - self._joint_pos()).max()) > TRACK_RAD:
                    blocked = True
                    break
                target["q"] = qk
                a[-1] = self.grip_cmd
                self._step(a)
            for k in range(SETTLE_MAX):
                if blocked:
                    break
                errs.append(float(np.abs(path[-1] - self._joint_pos()).max()))
                if errs[-1] < SETTLE_RAD:
                    break
                if k >= 8 and errs[-9] - errs[-1] < 0.002:
                    blocked = errs[-1] > 0.03
                    break
                self._step(a)
        finally:
            rb.controller, self.e._action_dim = osc, action_dim
            self._osc_hold(osc)
        return blocked

    def joint_home(self, max_steps: int = 250) -> dict[str, Any]:
        from robosuite.controllers import controller_factory, load_controller_config

        np = self._np
        rb = self.e.robots[0]
        cfg = load_controller_config(default_controller="JOINT_POSITION")
        cfg.update(
            {
                k: rb.controller_config[k]
                for k in (
                    "robot_name",
                    "sim",
                    "eef_name",
                    "eef_rot_offset",
                    "joint_indexes",
                    "actuator_range",
                    "policy_freq",
                    "ndim",
                )
            }
        )
        cfg["kp"] = 150
        joint_ctrl = controller_factory("JOINT_POSITION", cfg)
        p0, r0 = self._tcp()
        osc, action_dim = rb.controller, self.e._action_dim
        rb.controller, self.e._action_dim = joint_ctrl, action_dim + 1
        joint_ctrl.reset_goal()
        errs, stalled = [], False
        try:
            for k in range(max_steps):
                dq = self.home_q - self._joint_pos()
                errs.append(float(np.abs(dq).max()))
                if errs[-1] < HOME_TOL_RAD:
                    break
                if k >= 12 and errs[-9] - errs[-1] < 0.005:
                    stalled = True
                    break
                self._step(np.r_[np.clip(dq / 0.05, -1, 1), self.grip_cmd])
        finally:
            rb.controller, self.e._action_dim = osc, action_dim
            self._osc_hold(osc)
        p, r = self._tcp()
        return {
            "pos_err_cm": float(np.linalg.norm(self.home_pos - p) * CM),
            "rot_err_deg": float(np.degrees(np.linalg.norm((self.home_rot * r.inv()).as_rotvec()))),
            "moved_cm": float(np.linalg.norm(p - p0) * CM),
            "turned_deg": float(np.degrees(np.linalg.norm((r * r0.inv()).as_rotvec()))),
            "stalled": stalled,
        }

    def _grip_width(self, value: float) -> None:
        np = self._np
        cmd = 1.0 - 2.0 * value
        self.e.robots[0].gripper.current_action = np.array([-cmd, cmd])
        self.grip_cmd = 0.0
        a = np.zeros(7)
        for _ in range(GRIPPER_STEPS):
            self._step(a)

    def _grip_binary(self, value: float) -> None:
        np = self._np
        self.grip_cmd = 1.0 - 2.0 * value
        a = np.zeros(7)
        a[6] = self.grip_cmd
        for _ in range(GRIPPER_STEPS):
            self._step(a)

    def _grip_reached(self) -> bool:
        np = self._np
        rob, d = self.e.robots[0], self.e.sim.data
        q = d.qpos[rob._ref_gripper_joint_pos_indexes]
        tgt = d.ctrl[rob._ref_joint_gripper_actuator_indexes]
        return bool(np.all(np.abs(np.asarray(q) - np.asarray(tgt)) <= 0.0015))

    def _move(self, p_w: Any, r_w: Any, *, turn: bool = False) -> str | None:
        np = self._np
        p_w = np.array(p_w, float)
        zmin = float(self.b2w([0.0, 0.0, (self.support_z - self.base[2]) + Z_MIN_CM / CM])[2])
        p_w[2] = max(float(p_w[2]), zmin)
        _, r0 = self._tcp()
        req = math.degrees(float(np.linalg.norm((r_w * r0.inv()).as_rotvec()))) if turn else 0.0
        path, note = self._plan(p_w, r_w, req + MAX_WRIST_TURN_DEG, turn=turn)
        if path is None:
            return note
        blocked = self._drive(path)
        p, r = self._tcp()
        dp = float(np.linalg.norm(p_w - p) * CM)
        dr = float(np.degrees(np.linalg.norm((r_w * r.inv()).as_rotvec())))
        self.cmd_exec["drive"] = {
            "waypoints": len(path),
            "blocked": blocked,
            "err_cm": round(dp, 2),
            "err_deg": round(dr, 1),
        }
        if dp > POS_OK_CM or dr > ROT_OK_DEG:
            return f"stopped {dp:.1f} cm short" + (f" / {dr:.0f} deg off" if dr > ROT_OK_DEG else "")
        return None

    def _preset(self, name: str) -> Any:
        from scipy.spatial.transform import Rotation as R

        np = self._np
        _, r = self._tcp()
        f_now = self.v_b(r.as_matrix()[:, 1])
        tilt = math.radians(90 if name == "forward" else int(name[4:] or 0))
        a = np.array([math.sin(tilt), 0.0, -math.cos(tilt)])
        f = f_now - a * float(f_now @ a)
        if float(np.linalg.norm(f)) < 1e-3:
            f = np.array([0.0, 1.0, 0.0]) - a * a[1]
        f /= float(np.linalg.norm(f))
        aw, fw = self.v_w(a), self.v_w(f)
        return R.from_matrix(np.stack([np.cross(fw, aw), fw, aw], axis=1))

    def execute(self, command: str, *, turn: int | None = None, k: int | None = None) -> dict[str, Any]:
        """Execute one canonical primitive command and return structured feedback."""
        from scipy.spatial.transform import Rotation as R

        np = self._np
        self.cmd_exec = {"turn": turn, "line": k}
        c = parse_libero_command(command)
        if c is None:
            return {"command": command, "ok": False, "note": f"invalid command: {command}", "moved_cm": 0.0, "turned_deg": 0.0}

        fb: dict[str, Any] = {"command": command, "ok": True, "note": "", "moved_cm": 0.0, "turned_deg": 0.0}
        p0, r0 = self._tcp()
        op, note = c["op"], None

        if op == "move":
            if abs(c["cm"]) > MAX_MOVE_CM:
                note = f"|cm| must be <= {MAX_MOVE_CM:.0f}; use 'move <dx> <dy> <dz>' for long moves"
            else:
                d = np.zeros(3)
                d["xyz".index(c["axis"])] = c["cm"] / CM
                note = self._move(p0 + self.v_w(d), r0)
        elif op == "rel":
            d = np.asarray(c["d"], float) / CM
            note = self._move(p0 + self.v_w(d), r0)
        elif op == "rotate":
            step = 15 * round(c["deg"] / 15)
            if step == 0 or abs(step) > 90:
                note = "deg must be a non-zero multiple of 15 up to 90"
            else:
                axis_idx = "xyz".index({"roll": "x", "pitch": "y", "yaw": "z"}[c["axis"]])
                axis = self.v_w(np.eye(3)[axis_idx])
                note = self._move(p0, R.from_rotvec(axis * math.radians(step)) * r0, turn=True)
        elif op == "point":
            note = self._move(p0, self._preset(c["preset"]), turn=True)
        elif op == "home":
            if float(np.abs(self._joint_pos() - self.home_q).max()) > 1e-3:
                info = self.joint_home()
                self.cmd_exec["home"] = {
                    "stalled": info["stalled"],
                    "pos_err_cm": round(info["pos_err_cm"], 2),
                    "dq": (self.home_q - self._joint_pos()).round(3).tolist(),
                }
                if info["stalled"] or float(np.abs(self._joint_pos() - self.home_q).max()) > 0.05:
                    note = "stopped before the start pose"
        elif op == "gripper":
            val = float(c["value"])
            if 0.005 < val < 0.995:
                self._grip_width(val)
            else:
                self._grip_binary(1.0 if val >= 0.995 else 0.0)
            o = self.opening_cm()
            if val < 0.5:
                if 0.005 < val and self._grip_reached():
                    fb["note"] = f"closed to {o:.1f} cm, the commanded opening: nothing stopped the fingers"
                elif o < EMPTY_CLOSE_CM:
                    fb["note"] = (
                        f"closed; opening {o:.1f} cm - almost fully closed: nothing, or only something very thin, "
                        f"between the fingers; the wrist view tells which"
                    )
                else:
                    fb["note"] = f"closed; opening {o:.1f} cm - something about {o:.1f} cm wide is between the fingers"
            else:
                fb["note"] = f"opened; opening {o:.1f} cm"
        elif op == "wait":
            a = np.zeros(7)
            a[6] = self.grip_cmd
            for _ in range(WAIT_STEPS):
                self._step(a)

        if note:
            fb.update(ok=False, note=note)
        p1, r1 = self._tcp()
        fb["moved_cm"] = round(float(np.linalg.norm(p1 - p0)) * CM, 2)
        fb["turned_deg"] = round(float(np.degrees(np.linalg.norm((r1 * r0.inv()).as_rotvec()))), 1)
        fb["exec"] = self.cmd_exec
        return fb

    # ------------------------------------------------------------------ cameras
    def render(self, camera: str) -> Any:
        import mujoco

        np = self._np
        ctx = getattr(self.e.sim, "_render_context_offscreen", None)
        if ctx is not None:
            ctx.gl_ctx.make_current()
            n = self.render_size
            if ctx.con.offWidth < n or ctx.con.offHeight < n:
                m = self.e.sim.model._model
                m.vis.global_.offwidth = max(n, m.vis.global_.offwidth)
                m.vis.global_.offheight = max(n, m.vis.global_.offheight)
                mujoco.mjr_resizeOffscreen(m.vis.global_.offwidth, m.vis.global_.offheight, ctx.con)
        img = self.e.sim.render(camera_name=camera, height=self.render_size, width=self.render_size)
        arr = img[::-1].copy().astype(np.float64)
        ss = self.supersample
        if ss > 1:
            h, w = arr.shape[0] // ss, arr.shape[1] // ss
            arr = arr[: h * ss, : w * ss].reshape(h, ss, w, ss, 3).mean(axis=(1, 3))
        return (arr + 0.5).astype(np.uint8)

    def observe(self) -> dict[str, Any]:
        return {name: self.render(cam) for name, cam in self.cams.items()}

    def camera_pose(self, key: str) -> tuple[Any, Any, Any, Any, float, tuple[float, float], tuple[int, int]]:
        np = self._np
        m, d = self.e.sim.model, self.e.sim.data
        self.e.sim.forward()
        cid = m.camera_name2id(self.cams[key])
        rot = np.array(d.cam_xmat[cid]).reshape(3, 3)
        n = self.out_size
        focal = (n / 2.0) / math.tan(math.radians(float(m.cam_fovy[cid])) / 2.0)
        return (
            self.w2b(d.cam_xpos[cid]) * CM,
            self.v_b(rot[:, 0]),
            self.v_b(-rot[:, 1]),
            self.v_b(-rot[:, 2]),
            float(focal),
            (n / 2.0, n / 2.0),
            (n, n),
        )

    # ------------------------------------------------------------------ success
    def success(self) -> bool:
        return bool(self.e._check_success())


class LiberoProEpisode:
    """Single closed-loop LIBERO-Pro evaluation episode implementing RoMA's turn protocol."""

    def __init__(
        self,
        spec: str | Path,
        seed: int = 1,
        *,
        bddl_root: Path | None = None,
        max_turns: int = 40,
        max_steps: int = DEFAULT_MAX_STEPS,
        max_bad: int = 5,
        prompt_variant: str = DEFAULT_PROMPT_VARIANT,
        world: LiberoProWorld | None = None,
    ) -> None:
        if prompt_variant not in PROMPT_VARIANTS:
            raise ValueError(f"prompt_variant must be one of {PROMPT_VARIANTS}: {prompt_variant!r}")

        bddl_path = resolve_bddl_path(str(spec), bddl_root=bddl_root)
        if world is not None:
            if Path(world.bddl_file).resolve() != bddl_path:
                raise ValueError(f"Cached world is {world.bddl_file}, requested {bddl_path}")
            world.reseed(seed)
            self.world = world
        else:
            init_states = _load_init_states(bddl_path)
            self.world = LiberoProWorld(bddl_path, seed=seed, init_states=init_states)

        raw_task = self.world.e.parsed_problem["language_instruction"]
        self.task = " ".join(raw_task) if isinstance(raw_task, list) else str(raw_task)
        self.bddl_path = bddl_path
        self.seed = int(seed)
        self.max_turns = int(max_turns)
        self.max_steps = int(max_steps)
        self.max_bad = int(max_bad)
        self.prompt_variant = prompt_variant
        self.allow_done = prompt_variant not in ("c1_nodone", "c1_nodone_think")
        self.omit_empty_blocks = prompt_variant in ("c1", "c1_nodone", "c1_think", "c1_nodone_think")

        table_z_cm = float((self.world.support_z - self.world.base[2]) * CM)
        front_cal = format_camera_calibration("FRONT CAMERA CALIBRATION", self.world.camera_pose("front"))
        self.system = build_libero_system_prompt(
            table_z_cm=table_z_cm,
            home_note=self.world.start_note(),
            front_cal=front_cal,
            support=self.world.support,
            prompt_variant=prompt_variant,
            max_commands=MAX_COMMANDS_PER_TURN,
        )

        self.turn = 1
        self.memory = ""
        self.history: list[str] = []
        self.last_feedback: list[dict[str, Any]] = []
        self.outcome: str | None = None
        self.bad = 0
        self.note = ""
        self.rejected_done_retries = 0
        self._images: dict[str, Any] = {}
        self._image_names: list[str] = []
        self._prompt = ""
        self.observe()

    def observe(self) -> dict[str, Any]:
        frames = self.world.observe()
        self._images = {f"turn{self.turn:03d}_{cam}.jpg": img for cam, img in frames.items()}
        self._image_names = [f"frames/{name}" for name in self._images]
        wrist_cal = format_camera_calibration(
            "WRIST CAMERA CALIBRATION (current pose)",
            self.world.camera_pose("wrist"),
        )
        self._prompt = build_libero_turn_prompt(
            task=self.task,
            turn=self.turn,
            max_turns=self.max_turns,
            state_text=self.world.state_text(),
            wrist_cal=wrist_cal,
            last_feedback=self.last_feedback,
            memory=self.memory,
            history=self.history,
            image_names=self._image_names,
            omit_empty_blocks=self.omit_empty_blocks,
        )
        return self.obs()

    def obs(self) -> dict[str, Any]:
        text = f"{self.note}\n\n{self._prompt}" if self.note else self._prompt
        return {
            "turn": self.turn,
            "system": self.system,
            "user_text": text,
            "image_names": list(self._image_names),
            "images": list(self._images.values()),
        }

    def step(self, raw_reply: str) -> dict[str, Any]:
        w = self.world
        reply, err = validate_libero_reply(
            raw_reply,
            max_commands=MAX_COMMANDS_PER_TURN,
            allow_done=self.allow_done,
        )
        if err is not None or reply is None:
            self.bad += 1
            if err and "not a valid command in this protocol" in err:
                self.rejected_done_retries += 1
            self.note = f"REPLY REJECTED: {err}\nNothing was executed. Fix the reply and submit again."
            done = self.bad >= self.max_bad
            if done:
                self.outcome = "too_many_bad_replies"
            out: dict[str, Any] = {
                "reward": -1.0,
                "done": done,
                "outcome": self.outcome,
                "info": {
                    "valid": False,
                    "error": err,
                    "success": bool(w.success()),
                    "turn": self.turn,
                    "rejected_done_retries": self.rejected_done_retries,
                },
            }
            if not done:
                out.update(self.obs())
            return out

        s0 = w.success()
        fbs: list[dict[str, Any]] = []
        failed = False
        turn_idx = len(self.history) + 1
        for cmd_idx, cmd in enumerate(reply["commands"], start=1):
            if failed:
                fbs.append({"command": cmd, "ok": False, "skipped": True, "note": SKIP_NOTE})
                continue
            fb = w.execute(cmd, turn=turn_idx, k=cmd_idx)
            fbs.append(fb)
            if cmd == "done" or w.success():
                break
            failed = not fb["ok"]

        self.memory = reply["memory"]
        self.last_feedback = fbs
        self.history.append(
            f"turn {self.turn}: "
            + "; ".join(
                f"{f['command']} -> {'SKIPPED' if f.get('skipped') else 'ok' if f['ok'] else 'FAILED'}"
                for f in fbs
            )
            + f" | after: {w.brief()}"
        )

        s1 = w.success()
        if s1:
            self.outcome = "success"
        elif any(f["command"] == "done" and not f.get("skipped") for f in fbs):
            self.outcome = "done_without_success"
        elif self.turn >= self.max_turns:
            self.outcome = "turn_budget"
        elif w.steps_used >= self.max_steps:
            self.outcome = "step_budget"
        else:
            self.turn += 1

        self.note = ""
        done = self.outcome is not None
        out = {
            "reward": 1.0 if (s1 and not s0) else 0.0,
            "done": done,
            "outcome": self.outcome,
            "info": {
                "valid": True,
                "error": None,
                "success": bool(s1),
                "turn": len(self.history),
                "feedback": [{k: f.get(k) for k in ("command", "ok", "note", "skipped")} for f in fbs],
                "steps_used": w.steps_used,
                "rejected_done_retries": self.rejected_done_retries,
            },
        }
        if not done:
            out.update(self.observe())
        return out

    def close(self) -> None:
        self.world.close()

    def image_hashes(self) -> dict[str, str]:
        return {name: hashlib.sha256(img.tobytes()).hexdigest() for name, img in self._images.items()}
