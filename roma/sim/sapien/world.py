"""Standalone SAPIEN 3.0 + mplib 0.2.1 simulation world and multi-turn RL episode runtime."""

from __future__ import annotations

import gc
import hashlib
import math
import os
import random
import threading
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation as R

from roma.sim.sapien.assets import AssetRepository, _get_private_temp_dir, configure_headless_lavapipe
from roma.sim.sapien.protocol import (
    MAX_COMMANDS_PER_TURN,
    MAX_MOVE_CM,
    CameraCalibration,
    PrimitiveCommand,
    build_system_prompt,
    format_history_line,
    format_turn_prompt,
    validate_reply,
)
from roma.sim.sapien.task_dsl import (
    BASE_W,
    CM,
    FINGERS,
    JOINT_DAMPING,
    JOINT_FRICTION,
    REST_S,
    CompiledTask,
    b2w,
    build_task_snapshot,
    compute_part_boxes_b,
    compute_part_names,
    fixture_aabb_w,
    fixture_joint_state,
    isolate_fixture_parts,
    parse_fixture_parts,
    relax_snapshot,
    set_fixture_part,
    v_b,
    v_w,
    w2b,
    yaw_b2w,
)

# OpenGL camera frame (+X right, +Y up, -Z forward) <-> SAPIEN camera frame (+X forward, +Y left, +Z up).
_T_GL_FROM_SAPIEN = np.array(
    [
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=float,
)

# Physics and motion-planning constants matching paper GRPO setup.
DEFAULT_DT = 0.004
DEFAULT_ROBOT_ITERS = (64, 8)
DEFAULT_IMAGE_SIZE = 384
DEFAULT_SUPERSAMPLE = 2
DEPEN_V = 0.3
STOP_SPEED = 1.0
STOP_IMPULSE = 1.5
OFF_TABLE_M = 0.05
Z_MIN_CM = 1.0
POS_TOL_CM = 2.0
ROT_TOL_DEG = 5.0
MAX_WRIST_TURN_DEG = 30.0
TRACK_CMD_RAD = 0.30
SETTLE_STEPS = 25
WAIT_STEPS = 100
GRIP_STEPS = 250
TICK = 25
RRT_TRIES = 3
SCAN_CM = 2.0
EMPTY_CLOSE_CM = 0.3
PEN_CM = 0.3
PEN_DEPTH_CM = 0.1
SQUEEZE_COS = 0.5
FINGER_LOCK_TOL_M = 0.0015
FINGER_LOCK_EPS_M = 0.0005
FORCE_PAST_M = 0.005
SETTLE_V = 0.01
SETTLE_MAX_S = 2.0

NO_PATH = "no path (blocked by the table or the arm)"
NO_ORIENT = "no joint solution for this gripper orientation"
NO_ORIENT_HERE = (
    "no joint solution for this gripper orientation at the target "
    "(reachable with the gripper turned: 'rotate yaw')"
)
WRIST_LIMIT = "wrist joint limit (turn the other way, or home first)"
WRIST_TURN = "would turn the wrist {:.0f} deg"
PROTECT_STOP = "stopped: protective stop"
REJECT_TEMPLATE = "REPLY REJECTED: {err}\nNothing was executed. Fix the reply and submit again."

_FINGER_LINK_MAP = {
    "link7": "finger_l",
    "link8": "finger_r",
    "fer_leftfinger": "finger_l",
    "fer_rightfinger": "finger_r",
    "gripper_left_link": "finger_l",
    "gripper_right_link": "finger_r",
}

_DEFAULT_START_Q = {
    "franka": {
        "fer_joint1": 0.0,
        "fer_joint2": -0.7853981633974483,
        "fer_joint3": 0.0,
        "fer_joint4": -2.356194490192345,
        "fer_joint5": 0.0,
        "fer_joint6": 1.5707963267948966,
        "fer_joint7": 0.7853981633974483,
    },
    "piper": {
        "joint1": 0.0,
        "joint2": 0.8494,
        "joint3": -0.6182,
        "joint4": 0.0,
        "joint5": 0.6414,
        "joint6": 0.0,
    },
    "piper_pika": {
        "joint1": 0.0,
        "joint2": 0.0005,
        "joint3": -0.001,
        "joint4": 0.0,
        "joint5": 0.0013,
        "joint6": 0.0,
    },
}


def _flip_rot(rot: R) -> R:
    return rot * R.from_euler("z", 180.0, degrees=True)


def _wedge_obj(size_cm: list[float]) -> str:
    l, w, h = (float(v) / 100.0 for v in size_cm)
    verts = [
        (-l / 2, -w / 2, -h / 2),
        (l / 2, -w / 2, -h / 2),
        (l / 2, w / 2, -h / 2),
        (-l / 2, w / 2, -h / 2),
        (l / 2, -w / 2, h / 2),
        (l / 2, w / 2, h / 2),
    ]
    faces = [(1, 2, 3), (1, 3, 4), (2, 5, 6), (2, 6, 3), (1, 5, 2), (4, 3, 6), (1, 4, 6), (1, 6, 5)]
    txt = "".join(f"v {x:.5f} {y:.5f} {z:.5f}\n" for x, y, z in verts) + "".join(
        f"f {a} {b} {c}\n" for a, b, c in faces
    )
    d = _get_private_temp_dir("prims")
    p = d / (hashlib.sha1(txt.encode("utf-8")).hexdigest()[:16] + ".obj")
    if not p.is_file():
        tmp = d / f".{p.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        tmp.write_text(txt, encoding="utf-8")
        os.replace(tmp, p)
    return str(p)


def _grey_cubemap_faces(grey: int = 128) -> list[str]:
    d = _get_private_temp_dir(f"cubemap_{grey}")
    faces: list[str] = []
    for i in range(6):
        p = d / f"face{i}.png"
        if not p.is_file():
            tmp = d / f".{p.name}.{os.getpid()}.{threading.get_ident()}.tmp"
            Image.fromarray(np.full((16, 16, 3), grey, dtype=np.uint8)).save(tmp, format="PNG")
            os.replace(tmp, p)
        faces.append(str(p))
    return faces


def _look_pose(position_w: np.ndarray, look_at_w: np.ndarray, up: tuple[float, float, float] = (0.0, 0.0, 1.0)):
    import sapien

    f = np.asarray(look_at_w, dtype=float) - np.asarray(position_w, dtype=float)
    f = f / max(float(np.linalg.norm(f)), 1e-9)
    left = np.cross(np.asarray(up, dtype=float), f)
    if float(np.linalg.norm(left)) < 1e-6:
        left = np.cross(np.array([1.0, 0.0, 0.0]), f)
    left = left / max(float(np.linalg.norm(left)), 1e-9)
    up_v = np.cross(f, left)
    q = R.from_matrix(np.column_stack([f, left, up_v])).as_quat()
    return sapien.Pose(position_w.tolist(), [q[3], q[0], q[1], q[2]])


def _is_pen(opening_cm: float, width_cm: float, sep_cm: float) -> bool:
    return sep_cm <= -PEN_CM or (opening_cm < width_cm - PEN_CM and sep_cm <= -PEN_DEPTH_CM)


class SapienWorld:
    """Interactive physics & rendering SAPIEN 3.0 world for one RoMA SAPIEN episode."""

    def __init__(
        self,
        repo: AssetRepository,
        spec: str,
        *,
        seed: int | None = None,
        supersample: int = DEFAULT_SUPERSAMPLE,
        image_size: int = DEFAULT_IMAGE_SIZE,
        include_side: bool = False,
        visit_random: bool = False,
        timestep_override: float | None = None,
    ) -> None:
        configure_headless_lavapipe()
        import mplib
        import sapien
        from mplib.collision_detection import fcl

        self.repo = repo
        self.env_id, self.meta, self.task_src, self.env_row = repo.load_episode_files(spec)
        self.task_mod = CompiledTask(self.task_src)
        self.include_side = bool(include_side)
        self.ss = max(1, int(supersample))
        self.image_size = int(image_size)

        self.emb = str(self.meta.get("emb") or self.env_row.get("embodiment") or "franka")
        self.ecfg = repo.embodiment_config(self.emb)

        app = dict(self.meta.get("appearance") or {})
        app_seed = app.get("seed", self.meta.get("cam_seed", 0))
        self.appearance_seed = int(app_seed) if app_seed is not None else 0
        self.seed = self.appearance_seed if seed is None else int(seed)
        self.appearance = app

        replay = dict(self.meta.get("replay") or {})
        rules = dict(replay.get("rules") or {})
        self.rules = rules
        self.spec_data = dict(self.meta.get("spec") or {})
        self.start_state = dict(self.meta.get("start_state") or {})
        self.instruction = str(
            self.meta.get("task")
            or self.spec_data.get("instruction")
            or (self.task_mod.instructions[0] if self.task_mod.instructions else "")
        )

        # Configure PhysX scene determinism & gravity before creating sapien.Scene().
        sapien.render.set_camera_shader_dir("default")
        physx_cfg = sapien.physx.get_scene_config()
        physx_cfg.enable_enhanced_determinism = True
        physx_cfg.gravity = list(repo.conventions["physics"].get("gravity", [0.0, 0.0, -9.81]))
        sapien.physx.set_scene_config(physx_cfg)

        dt = (
            float(timestep_override)
            if timestep_override is not None
            else float(replay.get("timestep") or repo.conventions["physics"].get("sim_timestep_s", DEFAULT_DT))
        )
        self.dt = dt
        self.scene = sapien.Scene()
        try:
            self.scene.set_timestep(dt)
            self.scene.add_ground(0.0)
            self.scene.set_environment_map(sapien.render.RenderCubemap(*_grey_cubemap_faces(128)))

            # Lighting
            amb = app.get("ambient", 0.5)
            if isinstance(amb, (int, float)):
                self.scene.set_ambient_light([float(amb)] * 3)
            else:
                self.scene.set_ambient_light([float(x) for x in amb[:3]])
            light = app.get("light") or {"dir_w": [0.0, 0.5, -1.0], "rgb": [0.8, 0.8, 0.8]}
            self.scene.add_directional_light(
                light.get("dir_w", [0.0, 0.5, -1.0]),
                light.get("rgb", [0.8, 0.8, 0.8]),
                shadow=True,
            )
            for extra_l in app.get("lights_extra") or []:
                self.scene.add_point_light(extra_l["pos_w"], extra_l["rgb"], shadow=False)

            # Table, walls, floor: derive exact table_dz from start_state vs spec.objects when available
            # (handles B.set_table(height=...) overrides accurately).
            dz = self._resolve_table_dz(app)
            self.table_dz = dz
            self.table_top = float(repo.conventions["table"]["base_top_z_m"]) + dz
            self._build_room_and_table(app)

            # Robot
            self._build_robot(replay, rules)

            # Rigid objects & articulated fixtures
            self.actors: dict[str, tuple[Any, Any]] = {}
            self.obj_recs: dict[str, dict[str, Any]] = {}
            self.arts: dict[str, tuple[Any, dict[str, Any]]] = {}
            self._build_objects_and_fixtures(replay, rules, dz)

            # Restore settled start_state (if present) and populate PhysX contacts.
            self.rest_s: dict[str, float] = {n: REST_S for n in self.actors}
            self.hold_s: dict[str, float] = {n: 0.0 for n in self.actors}
            self.steps_used = 0
            self.cur_turn = 0
            self.off_table: str | None = None
            self.protective: list[Any] | None = None
            self.stop_contact: str | None = None
            self.grip_cmd: float | None = None
            self.grip_held: str | None = None
            self.finger_lock: list[list[float]] | None = None
            self._cap_on = False
            self._succ = False
            self._part_names = {
                n: compute_part_names(art, info) for n, (art, info) in self.arts.items()
            }

            self._restore_start_state()

            # Contact guard (max depenetration velocity) & finger pad material
            self._apply_depen_cap()
            self._apply_finger_material(rules)

            # Cameras (ss=2 supersampled 384x384, mounted wrist rides robot link)
            self.cams: dict[str, Any] = {}
            self._build_cameras()

            # Setup mplib 0.2.1 planner
            self._build_planner(mplib, fcl)

            # Initialize start_support, gripper force parameters, and initial task snapshot.
            self.start_support = {
                n: float(b.compute_global_aabb_tight()[0][2])
                for n, (_, b) in self.actors.items()
                if b is not None
            }
            self._init_grip_force(rules)
            self.task_objs = sorted(
                n
                for n in ((self.spec_data.get("checker") or {}).get("targets") or ())
                if n in self.actors
            )

            # Warm up PhysX briefly so contacts are populated cleanly while preserving settled poses.
            self._wake_all()
            for _ in range(5):
                self._step_phys(count_step=False)

            self._start_snap: dict[str, Any] | None = None
            self._start_snap = self.task_snapshot()

            # Optional deterministic start-state jitter for randomized RL visits when seed != appearance_seed.
            if visit_random and self.seed != self.appearance_seed:
                self._apply_visit_jitter(self.seed)

            self._finger_lock(True)
            self.steps_used = 0
            self._succ = False
        except Exception:
            self.close()
            raise

    # ------------------------------------------------------------------ scene construction
    def _resolve_table_dz(self, app: dict[str, Any]) -> float:
        """Infer the exact vertical shift (m) of the support surface from settled start_state."""
        diffs: list[float] = []
        spec_objs = self.spec_data.get("objects") or {}
        ss_acts = self.start_state.get("actors") or {}
        for name, ocfg in spec_objs.items():
            pose = ocfg.get("pose")
            st = ss_acts.get(name)
            if pose and st and st.get("p_w"):
                diffs.append(float(st["p_w"][2]) - float(pose[2]))
        if not diffs:
            spec_fix = self.spec_data.get("fixtures") or {}
            ss_arts = self.start_state.get("arts") or {}
            for name, fcfg in spec_fix.items():
                if fcfg.get("on") == "floor":
                    continue
                pose = fcfg.get("pose")
                st = ss_arts.get(name)
                if pose and st and st.get("root_pose"):
                    diffs.append(float(st["root_pose"][2]) - float(pose[2]))
        if diffs:
            return float(np.median(diffs))
        return float(app.get("table_dz_cm", 0.0)) / CM

    def _make_tex_mat(self, app: dict[str, Any], slot_key: str, default_rgba: list[float]):
        import sapien

        t_entry = (app.get("textures") or {}).get(slot_key)
        tid = t_entry.get("id") if isinstance(t_entry, dict) else t_entry
        if not tid:
            tid = (self.spec_data.get("textures") or {}).get(slot_key)
        fp = self.repo.resolve_texture_path(tid)
        if fp is not None:
            mat = sapien.render.RenderMaterial(base_color=[1.0, 1.0, 1.0, 1.0])
            mat.base_color_texture = sapien.render.RenderTexture2D(str(fp), mipmap_levels=6)
            return mat
        return sapien.render.RenderMaterial(base_color=default_rgba)

    def _build_room_and_table(self, app: dict[str, Any]) -> None:
        import sapien

        conv = self.repo.conventions
        th = list(conv["table"]["half_extents_m"])
        table_center_y = 0.0
        self._table_half = th
        self._table_center_y = table_center_y

        tb = self.scene.create_actor_builder()
        table_mat = sapien.physx.PhysxMaterial(0.5, 0.5, 0.0)
        tb.add_box_collision(half_size=th, material=table_mat)
        tb.add_box_visual(half_size=th, material=self._make_tex_mat(app, "table", [0.93, 0.93, 0.93, 1.0]))
        table = tb.build_static(name="table")
        table.set_pose(sapien.Pose([0.0, table_center_y, self.table_top - th[2]]))

        rx = float(conv["room"]["half_x_m"])
        ry0, ry1 = (float(v) for v in conv["room"]["y_range_m"])
        rh = float(conv["room"]["height_m"])
        wmat = self._make_tex_mat(app, "wall", [0.8, 0.8, 0.8, 1.0])
        for wn, wc, wh in (
            ("wall_back", [0.0, ry0, rh / 2.0], [rx, 0.01, rh / 2.0]),
            ("wall_front", [0.0, ry1, rh / 2.0], [rx, 0.01, rh / 2.0]),
            ("wall_left", [-rx, (ry0 + ry1) / 2.0, rh / 2.0], [0.01, (ry1 - ry0) / 2.0, rh / 2.0]),
            ("wall_right", [rx, (ry0 + ry1) / 2.0, rh / 2.0], [0.01, (ry1 - ry0) / 2.0, rh / 2.0]),
        ):
            wb = self.scene.create_actor_builder()
            wb.add_box_visual(half_size=wh, material=wmat)
            wb.build_static(name=wn).set_pose(sapien.Pose(wc))

        fb = self.scene.create_actor_builder()
        fb.add_box_visual(
            half_size=[rx, (ry1 - ry0) / 2.0, 0.005],
            material=self._make_tex_mat(app, "floor", [0.5, 0.5, 0.5, 1.0]),
        )
        fb.build_static(name="floor").set_pose(sapien.Pose([0.0, (ry0 + ry1) / 2.0, 0.005]))

    def _build_robot(self, replay: dict[str, Any], rules: dict[str, Any]) -> None:
        import sapien

        loader = self.scene.create_urdf_loader()
        loader.fix_root_link = True
        self.robot = loader.load(self.ecfg["urdf_path"])

        iters = rules.get("robot_iters") or DEFAULT_ROBOT_ITERS
        self.robot.set_solver_position_iterations(int(iters[0]))
        self.robot.set_solver_velocity_iterations(int(iters[1]))

        base = (
            (self.start_state.get("robot") or {}).get("root_pose")
            or self.repo.conventions["robot_base_pose_w"]
        )
        self.robot_base_pose_w = [float(x) for x in base]
        self.robot.set_root_pose(sapien.Pose(self.robot_base_pose_w[:3], self.robot_base_pose_w[3:]))

        self.arm = list(self.ecfg["arm_joints"])
        self.fingers = list(self.ecfg["finger_joints"])
        self.move_group = str(self.ecfg["move_group"])
        self.tcp_vec = np.array(
            [
                float(self.ecfg["tcp_lateral_xy_m"][0]),
                float(self.ecfg["tcp_lateral_xy_m"][1]),
                float(self.ecfg["tcp_offset_z_m"]),
            ],
            dtype=float,
        )

        self.joints = {j.get_name(): j for j in self.robot.get_active_joints()}
        self.qnames = [j.get_name() for j in self.robot.get_active_joints()]
        self.links = {l.get_name(): l for l in self.robot.get_links()}

        ctrl = replay.get("controller") or {}
        gains_cfg = ctrl.get("gains") or self.ecfg.get("gains") or {"arm": [1000.0, 200.0], "gripper": [1000.0, 200.0]}
        arm_kp, arm_kd = (float(gains_cfg["arm"][0]), float(gains_cfg["arm"][1]))
        grip_kp, grip_kd = (float(gains_cfg["gripper"][0]), float(gains_cfg["gripper"][1]))

        # Finger limits and open/closed values
        f_lims = [np.asarray(self.joints[k].get_limit()).reshape(-1)[:2] for k in self.fingers]
        self._f_lim0 = [[float(lo), float(hi)] for lo, hi in f_lims]
        self.f_closed = np.array([lo if abs(lo) <= abs(hi) else hi for lo, hi in f_lims], dtype=float)
        self.f_open = np.array([hi if abs(lo) <= abs(hi) else lo for lo, hi in f_lims], dtype=float)
        self.max_open_cm = float(np.abs(self.f_open - self.f_closed).sum() * CM)
        self.lim = np.array([self.joints[k].get_limit()[0] for k in self.arm], dtype=float)

        # Default start qpos (overridden by start_state.robot if available)
        default_q = dict(_DEFAULT_START_Q.get(self.emb, {}))
        for k, v in zip(self.fingers, self.f_open):
            default_q[k] = float(v)

        ss_robot = self.start_state.get("robot") or {}
        if ss_robot.get("qnames") and ss_robot.get("qpos"):
            for jn, qv in zip(ss_robot["qnames"], ss_robot["qpos"]):
                default_q[str(jn)] = float(qv)

        self.home_q = np.array([default_q.get(k, 0.0) for k in self.arm], dtype=float)
        init_q = np.array([default_q.get(j, 0.0) for j in self.qnames], dtype=np.float32)
        self.robot.set_qpos(init_q)
        self.robot.set_qvel(np.zeros_like(init_q))
        for j in self.robot.get_active_joints():
            jname = j.get_name()
            if jname in self.fingers:
                j.set_drive_property(stiffness=grip_kp, damping=grip_kd)
            else:
                j.set_drive_property(stiffness=arm_kp, damping=arm_kd)
            j.set_drive_target(float(default_q.get(jname, 0.0)))
            j.set_drive_velocity_target(0.0)

    def _build_rigid_actor(self, name: str, rec: dict[str, Any]):
        import sapien

        b = self.scene.create_actor_builder()
        mu = float(rec.get("friction", 0.5))
        rest = float(rec.get("restitution", 0.0) or 0.0)
        mat = sapien.physx.PhysxMaterial(mu, mu, rest)
        colors = self.repo.conventions["primitives"]["colors_rgba"]
        rmat = sapien.render.RenderMaterial(base_color=colors.get(rec.get("color"), colors["grey"]))
        tid = rec.get("texture_id") or rec.get("texture")
        tfp = self.repo.resolve_texture_path(tid)
        if tfp is not None:
            rmat = sapien.render.RenderMaterial(base_color=[1.0, 1.0, 1.0, 1.0])
            rmat.base_color_texture = sapien.render.RenderTexture2D(str(tfp), mipmap_levels=6)

        aid = rec.get("asset_id")
        shape = rec.get("shape")
        if shape in ("box", "plane", "wall"):
            size = list(rec["size_cm"]) + (
                [self.repo.conventions["primitives"]["plane_thickness_cm"]] if shape == "plane" else []
            )
            half = [float(v) / 200.0 for v in size]
            b.add_box_collision(half_size=half, material=mat)
            b.add_box_visual(half_size=half, material=rmat)
        elif shape == "ramp":
            wp = _wedge_obj(rec["size_cm"])
            b.add_convex_collision_from_file(wp, material=mat)
            b.add_visual_from_file(wp, material=rmat)
        elif shape == "tray":
            dx, dy, h = (float(v) / 100.0 for v in rec["size_cm"][:3])
            t = float(
                rec["size_cm"][3]
                if len(rec["size_cm"]) > 3
                else self.repo.conventions["primitives"]["tray_wall_thickness_cm"]
            ) / 100.0
            for c, hs in (
                ([0, 0, -h / 2 + t / 2], [dx / 2, dy / 2, t / 2]),
                ([dx / 2 - t / 2, 0, 0], [t / 2, dy / 2, h / 2]),
                ([-dx / 2 + t / 2, 0, 0], [t / 2, dy / 2, h / 2]),
                ([0, dy / 2 - t / 2, 0], [dx / 2, t / 2, h / 2]),
                ([0, -dy / 2 + t / 2, 0], [dx / 2, t / 2, h / 2]),
            ):
                b.add_box_collision(pose=sapien.Pose(c), half_size=hs, material=mat)
                b.add_box_visual(pose=sapien.Pose(c), half_size=hs, material=rmat)
        elif shape == "cylinder":
            r_m, hl_m = float(rec["size_cm"][0]) / 200.0, float(rec["size_cm"][1]) / 200.0
            up = sapien.Pose(q=[0.7071068, 0.0, 0.7071068, 0.0])
            b.add_cylinder_collision(pose=up, radius=r_m, half_length=hl_m, material=mat)
            b.add_cylinder_visual(pose=up, radius=r_m, half_length=hl_m, material=rmat)
        else:
            vis_rel = rec.get("visual")
            col_rels = rec.get("collision") or []
            if not vis_rel:
                raise KeyError(
                    f"Object {name!r} (asset={aid!r}) has no visual mesh in assets/catalog_objects.jsonl"
                )
            vis_path = self.repo._confine_asset_path(vis_rel)
            if not vis_path.is_file():
                raise FileNotFoundError(
                    f"Missing visual mesh {vis_path} for {aid!r} (shard={rec.get('shard')})"
                )
            sc_xy = float(rec.get("scale", 1.0))
            sc_z = sc_xy * float(rec.get("scale_z", 1.0))
            scale_vec = [sc_xy, sc_xy, sc_z]
            for c_rel in col_rels:
                c_path = self.repo._confine_asset_path(c_rel)
                if not c_path.is_file():
                    raise FileNotFoundError(
                        f"Missing collision mesh {c_path} for {aid!r} (shard={rec.get('shard')})"
                    )
                if rec.get("collision_multi"):
                    b.add_multiple_convex_collisions_from_file(str(c_path), scale=scale_vec, material=mat)
                else:
                    b.add_convex_collision_from_file(str(c_path), scale=scale_vec, material=mat)
            b.add_visual_from_file(str(vis_path), scale=scale_vec)

        is_static = bool(rec.get("static"))
        actor = b.build_kinematic(name=name) if is_static else b.build(name=name)
        body = actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
        if not is_static and body is not None:
            body.set_mass(max(1e-4, float(rec.get("mass", 0.1))))
        return actor, body

    def _build_objects_and_fixtures(
        self, replay: dict[str, Any], rules: dict[str, Any], dz: float
    ) -> None:
        import sapien

        prims = self.spec_data.get("prims") or {}
        replay_cat_rows = replay.get("catalog_rows") or {}
        obj_frictions = rules.get("obj_friction") or {}

        for name, ocfg in (self.spec_data.get("objects") or {}).items():
            rec = self.repo.resolve_object_record(name, ocfg, prims, replay_cat_rows)
            if name in obj_frictions and ocfg.get("friction") is None:
                rec["friction"] = float(obj_frictions[name])
            actor, body = self._build_rigid_actor(name, rec)
            if ocfg.get("pose"):
                p = ocfg["pose"]
                actor.set_pose(sapien.Pose([p[0], p[1], p[2] + dz], p[3:]))
            self.actors[name] = (actor, body)
            self.obj_recs[name] = rec

        replay_fix = replay.get("fixtures") or {}
        ss_arts = self.start_state.get("arts") or {}
        part_mu = rules.get("part_mu")

        for fname, fcfg in (self.spec_data.get("fixtures") or {}).items():
            model_id = str(fcfg["asset"])
            urdf_path, frow = self.repo.resolve_fixture(model_id)
            scale = float(
                fcfg.get("scale")
                or (replay_fix.get(fname) or {}).get("scale")
                or frow.get("default_scale", 1.0)
            )
            loader = self.scene.create_urdf_loader()
            loader.fix_root_link = True
            loader.scale = scale
            art = loader.load(str(urdf_path))
            art.set_name(fname)

            rp = (ss_arts.get(fname) or {}).get("root_pose")
            if rp is None and fcfg.get("pose"):
                rp = list(fcfg["pose"])
                if fcfg.get("on") != "floor":
                    rp[2] += dz
            if rp is not None:
                art.set_root_pose(sapien.Pose(rp[:3], rp[3:]))

            verified_joints = (replay_fix.get(fname) or {}).get("parts") or frow.get("parts") or None
            parts = parse_fixture_parts(urdf_path.parent, verified_joints=verified_joints)
            active_joints = {j.get_name(): j for j in art.get_active_joints()}
            parts = [p for p in parts if p["joint"] in active_joints]
            for p in parts:
                if p["type"] == "prismatic":
                    for k in ("lower", "upper", "rest", "far"):
                        p[k] *= scale

            for j in active_joints.values():
                j.set_friction(JOINT_FRICTION)
                j.set_drive_property(0.0, JOINT_DAMPING)

            if part_mu:
                pmat = sapien.physx.PhysxMaterial(float(part_mu), float(part_mu), 0.0)
                for j in active_joints.values():
                    for shape in j.get_child_link().get_collision_shapes():
                        shape.set_physical_material(pmat)

            art.set_qpos(np.zeros(art.dof, dtype=np.float32))
            art.set_qvel(np.zeros(art.dof, dtype=np.float32))
            closed_w = fixture_aabb_w(art)
            info = {
                "model_id": model_id,
                "category": (replay_fix.get(fname) or {}).get("category") or frow.get("category") or "fixture",
                "scale": scale,
                "parts": parts,
                "closed_w": closed_w,
            }
            for jn, frac in (fcfg.get("set") or {}).items():
                if jn in active_joints:
                    set_fixture_part(art, info, jn, float(frac))

            isolate_fixture_parts(art, bool(rules.get("part_isolation", True)))
            self.arts[fname] = (art, info)

    def _restore_start_state(self) -> None:
        import sapien

        ss = self.start_state
        if not ss:
            return

        for name, st in (ss.get("actors") or {}).items():
            if name not in self.actors:
                continue
            actor, body = self.actors[name]
            actor.set_pose(sapien.Pose(st["p_w"], st["q_w"]))
            if body is not None and not getattr(body, "kinematic", False):
                body.set_linear_velocity(st.get("v", [0.0, 0.0, 0.0]))
                body.set_angular_velocity(st.get("w", [0.0, 0.0, 0.0]))

        for fname, st in (ss.get("arts") or {}).items():
            if fname not in self.arts:
                continue
            art, _ = self.arts[fname]
            if st.get("root_pose"):
                rp = st["root_pose"]
                art.set_root_pose(sapien.Pose(rp[:3], rp[3:]))
            if st.get("qnames") and st.get("qpos"):
                name_to_val = {str(n): float(v) for n, v in zip(st["qnames"], st["qpos"])}
                cur = art.get_qpos().copy()
                for i, j in enumerate(art.get_active_joints()):
                    if j.get_name() in name_to_val:
                        cur[i] = name_to_val[j.get_name()]
                art.set_qpos(cur)
                art.set_qvel(np.zeros_like(cur))

        ss_robot = ss.get("robot") or {}
        if ss_robot.get("qnames") and ss_robot.get("qpos"):
            qmap = {str(n): float(v) for n, v in zip(ss_robot["qnames"], ss_robot["qpos"])}
            dtmap = {}
            if ss_robot.get("drive_target"):
                dtmap = {str(n): float(v) for n, v in zip(ss_robot["qnames"], ss_robot["drive_target"])}
            cur = self.robot.get_qpos().copy()
            for i, j in enumerate(self.robot.get_active_joints()):
                jn = j.get_name()
                if jn in qmap:
                    cur[i] = qmap[jn]
                    j.set_drive_target(dtmap.get(jn, qmap[jn]))
                    j.set_drive_velocity_target(0.0)
            self.robot.set_qpos(cur)
            self.robot.set_qvel(np.zeros_like(cur))

        wd = ss.get("world") or {}
        if wd.get("rest_s"):
            for n, v in wd["rest_s"].items():
                if n in self.rest_s:
                    self.rest_s[n] = max(float(v), REST_S)
        if wd.get("hold_s"):
            for n, v in wd["hold_s"].items():
                if n in self.hold_s:
                    self.hold_s[n] = float(v)

    def _apply_depen_cap(self) -> None:
        comps = [b for _, b in self.actors.values() if b is not None] + [
            self.links[n] for n in (*self.ecfg["finger_links"], self.move_group) if n in self.links
        ]
        for comp in comps:
            if hasattr(comp, "set_max_depenetration_velocity"):
                comp.set_max_depenetration_velocity(DEPEN_V)

    def _apply_finger_material(self, rules: dict[str, Any]) -> None:
        import sapien

        finger_mu = rules.get("finger_mu")
        if finger_mu:
            mat = sapien.physx.PhysxMaterial(float(finger_mu), float(finger_mu), 0.0)
            for link_name in self.ecfg["finger_links"]:
                if link_name in self.links:
                    for shape in self.links[link_name].get_collision_shapes():
                        shape.set_physical_material(mat)

    def _init_grip_force(self, rules: dict[str, Any]) -> None:
        gf = rules.get("grip_force")
        if gf is None:
            gf = 70.0 if self.emb == "franka" else (12.0 if self.emb == "piper_pika" else 0.0)
        self.grip_force = float(gf) or None
        self.f_limit0 = [float(self.joints[k].get_force_limit()) for k in self.fingers]
        self.f_kd = [(float(self.joints[k].stiffness), float(self.joints[k].damping)) for k in self.fingers]
        self.f_push = [
            (self.qnames.index(k), math.copysign(1.0, lo - hi))
            for k, lo, hi in zip(self.fingers, self.f_closed, self.f_open)
        ]
        self.f_past = self.f_closed.copy()
        if self.grip_force:
            for i, (lo, hi) in enumerate(zip(self.f_closed, self.f_open)):
                self.f_past[i] = lo - math.copysign(
                    self.grip_force / max(self.f_kd[i][0], 1e-6) + FORCE_PAST_M, hi - lo
                )

    def _grip_cap(self, on: bool) -> None:
        on = bool(on and self.grip_force)
        if on == self._cap_on:
            return
        self._cap_on = on
        for k, f0, (kp, kd) in zip(self.fingers, self.f_limit0, self.f_kd):
            self.joints[k].set_drive_property(0.0 if on else kp, kd, force_limit=f0)

    def _build_cameras(self) -> None:
        import sapien

        ss_cams = self.start_state.get("cams") or {}
        cam_sample = (self.meta.get("cam_sample") or {}).get("cameras") or {}
        wm = self.ecfg["wrist_mount"]

        names = ["front", "wrist"]
        if self.include_side and ("side" in ss_cams or "side" in cam_sample):
            names = ["front", "side", "wrist"]

        for cname in names:
            w_render = self.image_size * self.ss
            h_render = self.image_size * self.ss
            cdata = ss_cams.get(cname)
            if cdata is not None:
                wh = cdata.get("wh") or [self.image_size, self.image_size]
                w_render = int(wh[0]) * self.ss
                h_render = int(wh[1]) * self.ss
                K = np.asarray(cdata["K"], dtype=float)
                fx, fy, cx, cy = (
                    float(K[0, 0]) * self.ss,
                    float(K[1, 1]) * self.ss,
                    float(K[0, 2]) * self.ss,
                    float(K[1, 2]) * self.ss,
                )
                is_mounted = bool(cdata.get("mounted")) or (cname == "wrist")
                if is_mounted:
                    link = self.links[wm["link"]]
                    near = float(wm.get("near_m", 0.03))
                    cam = self.scene.add_mounted_camera(
                        cname, link.entity, sapien.Pose(), w_render, h_render, np.deg2rad(60.0), near, 10.0
                    )
                    cam.set_perspective_parameters(near, 10.0, fx, fy, cx, cy, 0.0)
                    if "local_pose" in cdata:
                        lp = cdata["local_pose"]
                        cam.set_local_pose(sapien.Pose(lp[:3], lp[3:]))
                    else:
                        mm = np.asarray(cdata["model_matrix"], dtype=float)
                        world_sapien = sapien.Pose(mm @ _T_GL_FROM_SAPIEN)
                        cam.set_local_pose(link.entity.get_pose().inv() * world_sapien)
                else:
                    cam = self.scene.add_camera(cname, w_render, h_render, np.deg2rad(45.0), 0.05, 10.0)
                    cam.set_perspective_parameters(0.05, 10.0, fx, fy, cx, cy, 0.0)
                    if "entity_pose" in cdata:
                        ep = cdata["entity_pose"]
                        cam.entity.set_pose(sapien.Pose(ep[:3], ep[3:]))
                        if "local_pose" in cdata:
                            lp = cdata["local_pose"]
                            cam.set_local_pose(sapien.Pose(lp[:3], lp[3:]))
                    else:
                        mm = np.asarray(cdata["model_matrix"], dtype=float)
                        cam.entity.set_pose(sapien.Pose(mm @ _T_GL_FROM_SAPIEN))
                self.cams[cname] = cam
                continue

            # Fallback from cam_sample when start_state.cams is absent.
            cs = cam_sample.get(cname) or {}
            fovy = float(cs.get("fovy_deg", 45.0 if cname != "wrist" else 58.0))
            if cname == "wrist":
                link = self.links[wm["link"]]
                near = float(wm.get("near_m", 0.03))
                if "chain" in wm:
                    pose = sapien.Pose()
                    for seg in wm["chain"]:
                        q = R.from_euler("xyz", seg["rpy"]).as_quat()
                        pose = pose * sapien.Pose(seg["xyz"], [q[3], q[0], q[1], q[2]])
                else:
                    q = R.from_euler("xyz", wm["rpy"]).as_quat()
                    pose = sapien.Pose(wm["xyz"], [q[3], q[0], q[1], q[2]])
                if cs.get("jitter_m") is not None and cs.get("jitter_deg") is not None:
                    qj = R.from_euler("xyz", cs["jitter_deg"], degrees=True).as_quat()
                    pose = pose * sapien.Pose(cs["jitter_m"], [qj[3], qj[0], qj[1], qj[2]])
                cam = self.scene.add_mounted_camera(
                    cname, link.entity, pose, w_render, h_render, np.deg2rad(fovy), near, 10.0
                )
            else:
                cam = self.scene.add_camera(cname, w_render, h_render, np.deg2rad(fovy), 0.05, 10.0)
                pos_b = cs.get("position_b", [1.2, 0.0, 0.55])
                look_b = cs.get("look_at_b", [0.45, 0.0, 0.0])
                cam.entity.set_pose(_look_pose(b2w(pos_b), b2w(look_b)))
            if cs.get("K") is not None:
                K = np.asarray(cs["K"], dtype=float)
                near = float(wm.get("near_m", 0.03)) if cname == "wrist" else 0.05
                cam.set_perspective_parameters(
                    near,
                    10.0,
                    float(K[0, 0]) * self.ss,
                    float(K[1, 1]) * self.ss,
                    (float(K[0, 2]) + 0.5) * self.ss,
                    (float(K[1, 2]) + 0.5) * self.ss,
                    0.0,
                )
            self.cams[cname] = cam

    def _build_planner(self, mplib: Any, fcl: Any) -> None:
        self.P = mplib.Planner(
            urdf=self.ecfg["urdf_path"],
            srdf=self.ecfg["srdf_path"],
            move_group=self.move_group,
        )
        self.P.set_base_pose(mplib.Pose(self.robot_base_pose_w[:3], self.robot_base_pose_w[3:]))
        th = self._table_half
        box = fcl.CollisionObject(fcl.Box([th[0] * 2.0, th[1] * 2.0, th[2] * 2.0]))
        tpose = mplib.Pose([0.0, self._table_center_y, self.table_top - th[2]], [1.0, 0.0, 0.0, 0.0])
        self.P.planning_world.add_object(fcl.FCLObject("table", tpose, [box], [mplib.Pose()]))
        self.pnames = list(self.P.user_joint_names)
        self.move_idx = [self.pnames.index(k) for k in self.arm]

    # ------------------------------------------------------------------ physics & state queries
    def _wake_all(self) -> None:
        for _, b in self.actors.values():
            if b is not None and not getattr(b, "kinematic", False):
                b.wake_up()
        for art, _ in self.arts.values():
            art.get_root().wake_up()

    def _fixture_link_names(self) -> dict[int, str]:
        return {
            link.entity.per_scene_id: fname
            for fname, (art, _) in self.arts.items()
            for link in art.get_links()
        }

    def _touches(self) -> dict[str, set[str]]:
        names = {a.per_scene_id: n for n, (a, _) in self.actors.items()}
        names.update(self._fixture_link_names())
        out: dict[str, set[str]] = {}
        for c in self.scene.get_contacts():
            if not any(pt.separation < 0.002 for pt in c.points):
                continue
            ents = [b.entity for b in c.bodies]
            for me, other in ((ents[0], ents[1]), (ents[1], ents[0])):
                n = names.get(me.per_scene_id)
                if n is None:
                    continue
                o = names.get(other.per_scene_id) or _FINGER_LINK_MAP.get(other.name) or other.name or "ground"
                out.setdefault(n, set()).add(o)
        return out

    def _step_phys(self, *, count_step: bool = True) -> None:
        qf = self.robot.compute_passive_force(gravity=True, coriolis_and_centrifugal=True)
        if self._cap_on and self.grip_force:
            for idx, sign in self.f_push:
                qf[idx] += sign * self.grip_force
        self.robot.set_qf(qf)
        for art, _ in self.arts.values():
            art.set_qf(art.compute_passive_force(gravity=True, coriolis_and_centrifugal=False))
        self.scene.step()
        if count_step:
            self.steps_used += 1
            if self.steps_used % TICK == 0 and self.actors:
                self._tick()

    def _tick(self) -> None:
        dt = TICK * self.dt
        t = self._touches()
        for n, (_, body) in self.actors.items():
            if body is None or getattr(body, "kinematic", False):
                self.rest_s[n] = max(self.rest_s[n], REST_S)
                continue
            slow = float(np.linalg.norm(body.linear_velocity)) < 0.01
            self.rest_s[n] = self.rest_s[n] + dt if slow else 0.0
            both = all(f in t.get(n, ()) for f in FINGERS)
            self.hold_s[n] = self.hold_s[n] + dt if both else 0.0
            if (
                n in self.task_objs
                and self.off_table is None
                and float(np.mean(body.compute_global_aabb_tight(), axis=0)[2]) < self.table_top - OFF_TABLE_M
            ):
                self.off_table = n

    def state_s(self) -> dict[str, dict[str, Any]]:
        t = self._touches()
        out: dict[str, dict[str, Any]] = {}
        for n, (actor, body) in self.actors.items():
            rec = self.obj_recs[n]
            lo_w, hi_w = body.compute_global_aabb_tight()
            pts_b = w2b(np.array([lo_w, hi_w], dtype=float))
            aabb = [pts_b.min(axis=0).tolist(), pts_b.max(axis=0).tolist()]
            centre = (np.asarray(aabb[0]) + np.asarray(aabb[1])) / 2.0
            cav = None
            if rec.get("container"):
                cav = [
                    [aabb[0][0] + 0.01, aabb[0][1] + 0.01, aabb[0][2]],
                    [aabb[1][0] - 0.01, aabb[1][1] - 0.01, aabb[1][2] + 0.03],
                ]
            q = actor.pose.q
            m = R.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
            xb = v_b(m[:, 0])
            cat = str(rec.get("noun") or rec.get("category") or rec.get("kind") or "object")
            vel = float(np.linalg.norm(body.linear_velocity)) if not getattr(body, "kinematic", False) else 0.0
            out[n] = {
                "category": cat,
                "color": rec.get("color"),
                "pos": centre,
                "aabb": aabb,
                "up": m[:, 2],
                "yaw": float(np.degrees(np.arctan2(xb[1], xb[0]))),
                "lin_speed": vel,
                "rest_s": self.rest_s[n],
                "hold_s": self.hold_s[n],
                "start_support_z": float(w2b(np.array([0.0, 0.0, self.start_support.get(n, self.table_top)]))[2]),
                "cavity": cav,
                "touch": t.get(n, set()),
            }

        for fname, (art, info) in self.arts.items():
            lo_w, hi_w = fixture_aabb_w(art)
            pts_b = w2b(np.array([lo_w, hi_w], dtype=float))
            aabb = [pts_b.min(axis=0).tolist(), pts_b.max(axis=0).tolist()]
            clo_w, chi_w = info.get("closed_w") or (lo_w, hi_w)
            bpts = w2b(np.array([clo_w, chi_w], dtype=float))
            body_box = [bpts.min(axis=0).tolist(), bpts.max(axis=0).tolist()]
            q = art.get_root_pose().q
            out[fname] = {
                "category": str(info.get("category") or "fixture"),
                "color": None,
                "pos": (np.asarray(body_box[0]) + np.asarray(body_box[1])) / 2.0,
                "aabb": aabb,
                "body": body_box,
                "up": R.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()[:, 2],
                "lin_speed": 0.0,
                "rest_s": 999.0,
                "hold_s": 0.0,
                "start_support_z": aabb[0][2],
                "cavity": None,
                "touch": t.get(fname, set()) - {fname},
                "fixture": True,
                "joints": fixture_joint_state(art, info),
            }
        return out

    def task_snapshot(self) -> dict[str, Any]:
        st = self.robot_state()
        return build_task_snapshot(
            self.state_s(),
            gripper={"pos": st["pos"], "opening_cm": st["opening_cm"]},
            table_top_b_m=self.table_top - BASE_W[2],
            start=self._start_snap,
            part_boxes={n: compute_part_boxes_b(art, info) for n, (art, info) in self.arts.items()},
            part_names=self._part_names,
        )

    def check_task(self, *, allow_settle: bool = False) -> bool:
        """Evaluate task.py check(S) on current simulator state."""
        snap = self.task_snapshot()
        now = self.task_mod.check(snap)
        if now or not allow_settle:
            return now
        if not self.task_mod.check(relax_snapshot(snap)):
            return False
        for _ in range(int(round(REST_S / self.dt)) + TICK):
            self._step_phys()
        return self.task_mod.check(self.task_snapshot())

    # ------------------------------------------------------------------ arm & gripper state
    def _q_arm(self) -> np.ndarray:
        q = self.robot.get_qpos()
        return np.array([q[self.qnames.index(k)] for k in self.arm], dtype=float)

    def _q_planner(self) -> np.ndarray:
        q = self.robot.get_qpos()
        return np.array([q[self.qnames.index(k)] for k in self.pnames], dtype=float)

    def _move_link_pose(self) -> tuple[np.ndarray, R]:
        p = self.links[self.move_group].entity_pose
        return np.asarray(p.p, dtype=float), R.from_quat([p.q[1], p.q[2], p.q[3], p.q[0]])

    def tcp(self) -> tuple[np.ndarray, R]:
        p, rot = self._move_link_pose()
        return p + rot.as_matrix() @ self.tcp_vec, rot

    def opening_cm(self) -> float:
        q = self.robot.get_qpos()
        vals = np.array([q[self.qnames.index(k)] for k in self.fingers], dtype=float)
        return float(np.abs(vals - self.f_closed).sum() * CM)

    def robot_state(self) -> dict[str, Any]:
        p, rot = self.tcp()
        m = rot.as_matrix()
        return {
            "pos": (w2b(p) * CM).round(1).tolist(),
            "approach": v_b(m[:, 2]).round(2).tolist(),
            "finger_axis": v_b(m[:, 1]).round(2).tolist(),
            "opening_cm": round(self.opening_cm(), 1),
        }

    # ------------------------------------------------------------------ cameras & rendering
    def camera_calibration(self, name: str) -> CameraCalibration:
        cam = self.cams[name]
        m = np.asarray(cam.get_model_matrix(), dtype=float)
        k = np.asarray(cam.get_intrinsic_matrix(), dtype=float)
        k[:2] /= self.ss
        w = int(cam.width) // self.ss
        h = int(cam.height) // self.ss
        pos_cm = w2b(m[:3, 3]) * CM
        right = v_b(m[:3, 0])
        down = v_b(-m[:3, 1])
        viewing = v_b(-m[:3, 2])
        return CameraCalibration(
            name=name,
            width=w,
            height=h,
            fx=float(k[0, 0]),
            fy=float(k[1, 1]),
            cx=float(k[0, 2]),
            cy=float(k[1, 2]),
            position_cm=(float(pos_cm[0]), float(pos_cm[1]), float(pos_cm[2])),
            right=(float(right[0]), float(right[1]), float(right[2])),
            down=(float(down[0]), float(down[1]), float(down[2])),
            viewing=(float(viewing[0]), float(viewing[1]), float(viewing[2])),
        )

    def render_views(self) -> dict[str, np.ndarray]:
        q, qv = self.robot.get_qpos(), self.robot.get_qvel()
        self.robot.set_qpos(q)
        self.robot.set_qvel(qv)
        self.scene.update_render()
        out: dict[str, np.ndarray] = {}
        for cname in self.cams:
            cam = self.cams[cname]
            cam.take_picture()
            x = np.clip(cam.get_picture("Color")[..., :3], 0.0, 1.0)
            if self.ss > 1:
                h, w = x.shape[0] // self.ss, x.shape[1] // self.ss
                x = x[: h * self.ss, : w * self.ss].reshape(h, self.ss, w, self.ss, 3).mean(axis=(1, 3))
            out[cname] = (x * 255.0 + 0.5).astype(np.uint8)
        return out

    # ------------------------------------------------------------------ motion planning & control
    def _goal_pose(self, p_tcp: np.ndarray, rot: R):
        import mplib

        q = rot.as_quat()
        return mplib.Pose((p_tcp - rot.as_matrix() @ self.tcp_vec).tolist(), [q[3], q[0], q[1], q[2]])

    def _ik_local(self, p_tcp: np.ndarray, rot: R) -> np.ndarray | None:
        q0 = self._q_planner()
        lo, hi = q0 - 1e-9, q0 + 1e-9
        lo[self.move_idx], hi[self.move_idx] = self.lim[:, 0], self.lim[:, 1]
        idx = self.P.link_name_2_idx[self.move_group]
        goal = self.P.robot.get_base_pose().inv() * self._goal_pose(p_tcp, rot)
        q, ok, _ = self.P.pinocchio_model.compute_IK_CLIK_JL(idx, goal, q0, lo, hi)
        if not ok:
            return None
        self.P.pinocchio_model.compute_forward_kinematics(q)
        if goal.distance(self.P.pinocchio_model.get_link_pose(idx)) > 1e-3:
            return None
        if self.P.check_for_self_collision(q) or self.P.check_for_env_collision(q):
            return None
        return np.asarray(q, dtype=float)

    def _ik(self, p_tcp: np.ndarray, rot: R, *, sym: bool = True) -> np.ndarray | None:
        q0 = self._q_planner()
        sols: list[np.ndarray] = []
        if not sym:
            q_loc = self._ik_local(p_tcp, rot)
            if q_loc is not None:
                sols.append(q_loc)
        for rr in ((rot, _flip_rot(rot)) if sym else (rot,)):
            st, ss = self.P.IK(
                self.P.robot.get_base_pose().inv() * self._goal_pose(p_tcp, rr), q0, n_init_qpos=20
            )
            if st == "Success":
                sols.extend(list(ss))
        if not sols:
            return None
        cur = q0[self.move_idx]
        best = None
        for s in sols:
            cand = np.asarray(s, dtype=float)[self.move_idx]
            cand = cur + (cand - cur + np.pi) % (2.0 * np.pi) - np.pi
            if np.all(cand >= self.lim[:, 0] - 1e-3) and np.all(cand <= self.lim[:, 1] + 1e-3):
                if best is None or np.abs(cand - cur).sum() < np.abs(best - cur).sum():
                    best = cand
        return best

    def _link_rot_fk(self, q_arm: np.ndarray) -> R:
        q = self._q_planner()
        q[self.move_idx] = q_arm
        self.P.pinocchio_model.compute_forward_kinematics(q)
        m = self.P.robot.get_base_pose() * self.P.pinocchio_model.get_link_pose(
            self.P.link_name_2_idx[self.move_group]
        )
        return R.from_quat([m.q[1], m.q[2], m.q[3], m.q[0]])

    def _path_turn_deg(self, res: dict[str, Any], ref: R) -> float:
        pos = np.asarray(res["position"], dtype=float)
        ks = sorted(set(range(0, len(pos), 5)) | {len(pos) - 1})
        return max(
            math.degrees(float(np.linalg.norm((self._link_rot_fk(pos[k]) * ref.inv()).as_rotvec())))
            for k in ks
        )

    def _ends_at(self, res: dict[str, Any], p_tcp: np.ndarray) -> bool:
        q = self._q_planner()
        q[self.move_idx] = np.asarray(res["position"], dtype=float)[-1]
        self.P.pinocchio_model.compute_forward_kinematics(q)
        m = self.P.robot.get_base_pose() * self.P.pinocchio_model.get_link_pose(
            self.P.link_name_2_idx[self.move_group]
        )
        rot = R.from_quat([m.q[1], m.q[2], m.q[3], m.q[0]])
        tcp = np.asarray(m.p, dtype=float) + rot.as_matrix() @ self.tcp_vec
        return float(np.linalg.norm(tcp - p_tcp)) * CM <= 0.5

    def _plan_line(self, goal_q: np.ndarray) -> dict[str, Any] | None:
        q0 = self._q_planner()
        a, b = q0[self.move_idx], np.asarray(goal_q, dtype=float)
        if float(np.abs(b - a).max()) < 1e-4:
            return None
        n_steps = max(2, int(math.ceil(float(np.abs(b - a).max()) / 0.02)) + 1)
        for qm in np.linspace(a, b, n_steps):
            full = q0.copy()
            full[self.move_idx] = qm
            if self.P.check_for_self_collision(full) or self.P.check_for_env_collision(full):
                return None
        try:
            times, pos, vel, acc, dur = self.P.TOPP(np.linspace(a, b, 3), self.dt)
        except RuntimeError:
            return None
        return {
            "status": "Success",
            "kind": "line",
            "time": times,
            "position": pos,
            "velocity": vel,
            "acceleration": acc,
            "duration": dur,
        }

    def _plan_q(
        self, goal_q: np.ndarray, keep_r: R | None = None, limit: float = MAX_WRIST_TURN_DEG
    ) -> tuple[dict[str, Any] | None, str | None]:
        q0 = self._q_planner()
        full = q0.copy()
        full[self.move_idx] = goal_q
        least = None
        for _ in range(RRT_TRIES):
            try:
                res = self.P.plan_qpos([full], q0, time_step=self.dt, planning_time=2.0)
            except RuntimeError:
                continue
            if res.get("status") == "Success" and len(res["position"]):
                res["kind"] = "rrt"
                if keep_r is None:
                    return res, None
                turn = self._path_turn_deg(res, keep_r)
                if turn <= limit:
                    return res, None
                least = turn if least is None else min(least, turn)
        return None, (NO_PATH if least is None else WRIST_TURN.format(least))

    def _fail_cause(self, p_tcp: np.ndarray, rot: R) -> str:
        p0, _ = self.tcp()
        d = float(np.linalg.norm(p_tcp - p0)) * CM
        if d < 1e-6 or self._ik(p0, rot) is None:
            return NO_ORIENT
        for yaw in range(15, 180, 15):
            if self._ik(p_tcp, rot * R.from_euler("z", yaw, degrees=True)) is not None:
                return NO_ORIENT_HERE
        n = max(1, int(d // SCAN_CM))
        good = 0.0
        for k in range(1, n + 1):
            f = k / n
            if self._ik(p0 + f * (p_tcp - p0), rot) is None:
                lo, hi = good, f
                for _ in range(3):
                    mid = (lo + hi) / 2.0
                    lo, hi = (mid, hi) if self._ik(p0 + mid * (p_tcp - p0), rot) is not None else (lo, mid)
                good = lo
                break
            good = f
        beyond = (1.0 - good) * d
        return f"out of reach ({beyond:.0f} cm beyond reach)" if beyond >= 0.5 else NO_ORIENT

    def _plan(
        self,
        p_tcp: np.ndarray,
        rot: R,
        *,
        straight: bool = True,
        keep: bool = True,
        ref: R | None = None,
        limit: float = MAX_WRIST_TURN_DEG,
    ) -> tuple[dict[str, Any] | None, str | None]:
        q0 = self._q_planner()
        is_orient = ref is not None
        ref_r = rot if ref is None else ref
        if straight:
            try:
                res = self.P.plan_screw(self._goal_pose(p_tcp, rot), q0, time_step=self.dt)
                if (
                    res.get("status") == "Success"
                    and len(res["position"])
                    and self._ends_at(res, p_tcp)
                    and (not keep or self._path_turn_deg(res, ref_r) <= limit)
                ):
                    res["kind"] = "screw"
                    return res, None
            except RuntimeError:
                pass

        goal_q = self._ik(p_tcp, rot, sym=not keep)
        if goal_q is None:
            if keep and self._ik(p_tcp, rot, sym=True) is not None:
                if is_orient:
                    return None, WRIST_LIMIT
                deg = math.degrees(float(np.linalg.norm((_flip_rot(rot) * ref_r.inv()).as_rotvec())))
                return None, WRIST_TURN.format(deg)
            return None, self._fail_cause(p_tcp, rot)

        if keep:
            line_res = self._plan_line(goal_q)
            if line_res is not None and self._path_turn_deg(line_res, ref_r) <= limit:
                return line_res, None
        return self._plan_q(goal_q, ref_r if keep else None, limit)

    def _guard_hit(self, free: list[str], held_ids: set[int], robot_ids: set[int]) -> str | None:
        for n in free:
            _, b = self.actors[n]
            if b is not None and not getattr(b, "kinematic", False):
                if float(np.linalg.norm(b.linear_velocity)) > STOP_SPEED:
                    return n
        ids = {self.actors[n][0].per_scene_id: n for n in free}
        for c in self.scene.get_contacts():
            e0, e1 = (b.entity.per_scene_id for b in c.bodies)
            for me, other in ((e0, e1), (e1, e0)):
                if me in ids and (other in robot_ids or other in held_ids):
                    imp = float(np.linalg.norm(np.sum([pt.impulse for pt in c.points], axis=0))) if c.points else 0.0
                    if imp > STOP_IMPULSE:
                        return ids[me]
        return None

    def _drive(self, res: dict[str, Any]) -> bool:
        pos = np.asarray(res["position"], dtype=float)
        vel = np.asarray(res["velocity"], dtype=float)
        arm_joints = [self.joints[k] for k in self.arm]
        self.stop_contact = None

        t = self._touches()
        held = {n for n in self.actors if all(f in t.get(n, ()) for f in FINGERS)}
        free = [n for n in self.actors if n not in held]
        held_ids = {self.actors[n][0].per_scene_id for n in held}
        robot_ids = {l.entity.per_scene_id for l in self.robot.get_links()}

        for k in range(len(pos)):
            for i, j in enumerate(arm_joints):
                j.set_drive_target(float(pos[k][i]))
                j.set_drive_velocity_target(float(vel[k][i]))
            self._step_phys()
            if free:
                hit = self._guard_hit(free, held_ids, robot_ids)
                if hit is not None:
                    self.stop_contact = hit
                    q = self._q_arm()
                    for i, j in enumerate(arm_joints):
                        j.set_drive_target(float(q[i]))
                        j.set_drive_velocity_target(0.0)
                    for _ in range(SETTLE_STEPS):
                        self._step_phys()
                    return True
            if k % 10 == 9:
                if float(np.abs(self._q_arm() - pos[k]).max()) > TRACK_CMD_RAD:
                    q = self._q_arm()
                    for i, j in enumerate(arm_joints):
                        j.set_drive_target(float(q[i]))
                        j.set_drive_velocity_target(0.0)
                    for _ in range(SETTLE_STEPS):
                        self._step_phys()
                    return True

        for j in arm_joints:
            j.set_drive_velocity_target(0.0)
        for _ in range(SETTLE_STEPS):
            self._step_phys()
        return False

    def _move_to(
        self,
        p_tcp: np.ndarray,
        rot: R,
        *,
        keep: bool = True,
        ref: R | None = None,
        limit: float = MAX_WRIST_TURN_DEG,
    ) -> str | None:
        zmin = self.table_top + Z_MIN_CM / CM
        req = np.asarray(p_tcp, dtype=float)
        target = req.copy()
        target[2] = max(target[2], zmin)
        res, note = self._plan(target, rot, straight=True, keep=keep, ref=ref, limit=limit)
        if res is None:
            return note
        blocked = self._drive(res)
        if (
            not self.stop_contact
            and (blocked or float(np.abs(self._q_arm() - np.asarray(res["position"][-1], dtype=float)).max()) > TRACK_CMD_RAD)
        ):
            self.protective = [self.cur_turn]
            return PROTECT_STOP
        p1, r1 = self.tcp()
        dp = float(np.linalg.norm(p1 - target)) * CM
        dr = min(
            math.degrees(float(np.linalg.norm((rr * r1.inv()).as_rotvec())))
            for rr in ((rot,) if keep else (rot, _flip_rot(rot)))
        )
        if self.stop_contact:
            return f"stopped {dp:.1f} cm short (contact)"
        if dp > POS_TOL_CM or dr > ROT_TOL_DEG:
            return f"stopped {dp:.1f} cm short" + (f" / {dr:.0f} deg off" if dr > ROT_TOL_DEG else "")
        if (zmin - req[2]) * CM >= 0.5:
            return f"stopped {float(np.linalg.norm(p1 - req)) * CM:.1f} cm short"
        return None

    def _preset_rot(self, preset: str) -> R:
        _, rot = self.tcp()
        f_now = v_b(rot.as_matrix()[:, 1])
        tilt = math.radians(90.0 if preset == "forward" else float(preset[4:] or 0.0))
        a = np.array([math.sin(tilt), 0.0, -math.cos(tilt)], dtype=float)
        f = f_now - a * float(f_now @ a)
        if float(np.linalg.norm(f)) < 1e-3:
            f = np.array([0.0, 1.0, 0.0], dtype=float) - a * a[1]
        f = f / float(np.linalg.norm(f))
        aw, fw = v_w(a), v_w(f)
        return R.from_matrix(np.stack([np.cross(fw, aw), fw, aw], axis=1))

    # ------------------------------------------------------------------ gripper helpers
    def _fingers_reached(self) -> bool:
        q = self.robot.get_qpos()
        return all(
            abs(
                float(q[self.qnames.index(k)])
                - float(np.asarray(self.joints[k].get_drive_target()).reshape(-1)[0])
            )
            <= FINGER_LOCK_TOL_M
            for k in self.fingers
        )

    def _finger_lock(self, on: bool) -> None:
        lock = None
        if on and self._fingers_reached():
            q = self.robot.get_qpos()
            lock = [
                [max(lo, v - FINGER_LOCK_EPS_M), min(hi, v + FINGER_LOCK_EPS_M)]
                for v, (lo, hi) in zip(
                    (float(q[self.qnames.index(k)]) for k in self.fingers), self._f_lim0
                )
            ]
        for k, lim in zip(self.fingers, lock or self._f_lim0):
            self.joints[k].set_limit(np.array([lim], dtype=np.float32))
        self.finger_lock = lock

    def _finger_contacts(self, *, squeeze: bool = True) -> dict[str, dict[str, Any]]:
        ids = {a.per_scene_id: n for n, (a, _) in self.actors.items()}
        ax = self.tcp()[1].as_matrix()[:, 1] if squeeze else None
        out: dict[str, dict[str, Any]] = {}
        for c in self.scene.get_contacts():
            ents = [b.entity for b in c.bodies]
            for me, other in ((ents[0], ents[1]), (ents[1], ents[0])):
                n = ids.get(me.per_scene_id)
                f = _FINGER_LINK_MAP.get(other.name)
                if n is None or f is None:
                    continue
                pts = [
                    p
                    for p in c.points
                    if p.separation < 0.002
                    and (ax is None or abs(float(np.asarray(p.normal, dtype=float) @ ax)) >= SQUEEZE_COS)
                ]
                if pts:
                    d = out.setdefault(n, {"finger_l": [], "finger_r": [], "sep": 1.0})
                    d[f].extend(np.asarray(p.position, dtype=float) for p in pts)
                    d["sep"] = min(d["sep"], *(float(p.separation) for p in pts))
        return out

    def _close_check(self) -> tuple[str | None, float]:
        def measure() -> dict[str, tuple[float, float]]:
            ax = self.tcp()[1].as_matrix()[:, 1]
            res: dict[str, tuple[float, float]] = {}
            for n, d in self._finger_contacts(squeeze=True).items():
                if d["finger_l"] and d["finger_r"]:
                    gap = np.mean(d["finger_l"], axis=0) - np.mean(d["finger_r"], axis=0)
                    res[n] = (abs(float(np.dot(gap, ax))) * CM, d["sep"] * CM)
            return res

        m, o = measure(), self.opening_cm()
        pen = {n: w for n, (w, d) in m.items() if _is_pen(o, w, d)}
        if pen:
            w = max(max(pen.values()), o) / CM + 0.004
            half = (self.f_open - self.f_closed) / max(float(np.abs(self.f_open - self.f_closed).sum()), 1e-9)
            self._grip_cap(False)
            for k, v, s in zip(self.fingers, self.f_closed, half):
                self.joints[k].set_drive_target(float(v + s * w))
            for _ in range(GRIP_STEPS // 2):
                self._step_phys()
            self._grip_cap(True)
            for k, v in zip(self.fingers, self.f_past):
                self.joints[k].set_drive_target(float(v))
            for _ in range(GRIP_STEPS):
                self._step_phys()
            m, o = measure(), self.opening_cm()
        held = max(m, key=lambda n: m[n][0]) if m else None
        return held, o

    # ------------------------------------------------------------------ command execution
    def _seed_command(self, turn: int, cmd_idx: int) -> None:
        import mplib

        digest = hashlib.sha256(f"{self.seed}:{turn}:{cmd_idx}".encode("utf-8")).digest()[:4]
        s = int.from_bytes(digest, "little")
        mplib.set_global_seed(s)
        np.random.seed(s)
        random.seed(s)

    def execute_command(self, cmd: PrimitiveCommand, *, turn: int, cmd_idx: int) -> dict[str, Any]:
        self.cur_turn = int(turn)
        self._seed_command(turn, cmd_idx)
        raw = cmd.to_canonical()
        fb: dict[str, Any] = {"command": raw, "ok": True, "note": "", "skipped": False}

        if self.protective:
            fb.update(ok=False, note=PROTECT_STOP)
            return fb

        p0, r0 = self.tcp()
        note: str | None = None

        if cmd.op == "move":
            dx, dy, dz = (float(v) for v in cmd.args)
            note = self._move_to(p0 + v_w(np.array([dx, dy, dz]) / CM), r0, keep=True)
        elif cmd.op == "move_axis":
            axis = str(cmd.args[0])
            dist = float(cmd.args[1])
            if abs(dist) > MAX_MOVE_CM:
                note = f"|cm| must be <= {MAX_MOVE_CM:.0f}; use 'move <dx> <dy> <dz>' for long moves"
            else:
                d = np.zeros(3, dtype=float)
                d["xyz".index(axis)] = dist / CM
                note = self._move_to(p0 + v_w(d), r0, keep=True)
        elif cmd.op == "rotate":
            axis_name = str(cmd.args[0])
            deg = float(cmd.args[1])
            if abs(deg) < 1e-6 or abs(deg) > 90.0:
                note = "deg must be non-zero and within [-90, 90]"
            else:
                axis_vec = v_w(np.eye(3)["xyz".index({"roll": "x", "pitch": "y", "yaw": "z"}[axis_name])])
                target_r = R.from_rotvec(axis_vec * math.radians(deg)) * r0
                req_deg = math.degrees(float(np.linalg.norm((target_r * r0.inv()).as_rotvec())))
                note = self._move_to(p0, target_r, keep=True, ref=r0, limit=req_deg + MAX_WRIST_TURN_DEG)
        elif cmd.op == "point":
            preset = str(cmd.args[0])
            target_r = self._preset_rot(preset)
            req_deg = math.degrees(float(np.linalg.norm((target_r * r0.inv()).as_rotvec())))
            note = self._move_to(p0, target_r, keep=True, ref=r0, limit=req_deg + MAX_WRIST_TURN_DEG)
        elif cmd.op == "home":
            if float(np.abs(self._q_arm() - self.home_q).max()) > 1e-3:
                res, note = self._plan_q(self.home_q)
                if res is not None:
                    blocked = self._drive(res)
                    if (
                        not self.stop_contact
                        and (blocked or float(np.abs(self._q_arm() - self.home_q).max()) > TRACK_CMD_RAD)
                    ):
                        self.protective = [self.cur_turn]
                        note = PROTECT_STOP
                    elif self.stop_contact:
                        note = "stopped before the start pose (contact)"
                    elif float(np.abs(self._q_arm() - self.home_q).max()) > 0.05:
                        note = "stopped before the start pose"
        elif cmd.op == "gripper":
            arg = cmd.args[0]
            val = 1.0 if arg == "open" else (0.0 if arg == "close" else float(arg))
            self._finger_lock(False)
            self.grip_cmd = val
            self.grip_held = None
            tgt = self.f_closed + val * (self.f_open - self.f_closed)
            self._grip_cap(val <= 0.0)
            if val <= 0.0:
                tgt = self.f_past
            for k, v in zip(self.fingers, tgt):
                self.joints[k].set_drive_target(float(v))
            for _ in range(GRIP_STEPS):
                self._step_phys()
            o = self.opening_cm()
            if val < 0.5:
                held, o = self._close_check()
                self.grip_held = held if held and o >= EMPTY_CLOSE_CM else None
                if val > 0.0 and held is None and self._fingers_reached():
                    fb["note"] = f"closed to {o:.1f} cm, the commanded opening: nothing stopped the fingers"
                elif o < EMPTY_CLOSE_CM:
                    fb["note"] = (
                        f"closed; opening {o:.1f} cm - almost fully closed: nothing, or only something very "
                        "thin, between the fingers; the wrist view tells which"
                    )
                else:
                    fb["note"] = f"closed; opening {o:.1f} cm - something about {o:.1f} cm wide is between the fingers"
            else:
                fb["note"] = f"opened; opening {o:.1f} cm"
            self._finger_lock(True)
        elif cmd.op == "wait":
            for _ in range(WAIT_STEPS):
                self._step_phys()
        elif cmd.op == "done":
            fb["note"] = "done declared"

        if note:
            fb.update(ok=False, note=note)
        return fb

    def settle_after_turn(self) -> None:
        max_ticks = max(1, int(round(SETTLE_MAX_S / self.dt)) // TICK)
        for _ in range(max_ticks):
            moving = any(
                b is not None
                and not getattr(b, "kinematic", False)
                and float(np.linalg.norm(b.linear_velocity)) >= SETTLE_V
                for _, b in self.actors.values()
            )
            if not moving:
                break
            for _ in range(TICK):
                self._step_phys()

    # ------------------------------------------------------------------ goal() applier for verification
    def apply_goal(self) -> list[dict[str, Any]]:
        """Execute task.py's goal(B, S) edits on the current world and settle physics."""
        import sapien

        snap0 = self.task_snapshot()
        ops = self.task_mod.goal_ops(snap0)

        for op in ops:
            kind = op["op"]
            if kind == "set_joint":
                fname, pname, frac = op["fixture"], op["part"], float(op["frac"])
                art, info = self.arts[fname]
                inv_map = {v: k for k, v in self._part_names.get(fname, {}).items()}
                jname = inv_map.get(pname, pname)
                set_fixture_part(art, info, jname, frac)
                for _ in range(10):
                    self._step_phys(count_step=False)
            elif kind in ("place", "place_on", "place_inside", "place_near"):
                snap_now = self.task_snapshot()
                name = op["name"]
                actor, body = self.actors[name]
                yaw_deg = op.get("yaw")
                drop_z_cm = op.get("z")

                if kind == "place":
                    x_cm, y_cm = float(op["x"]), float(op["y"])
                elif kind == "place_on":
                    tgt = op["target"]
                    trow = (
                        snap_now["objects"].get(tgt)
                        or snap_now["fixtures"].get(tgt)
                    )
                    x_cm = float(trow["pos"][0]) + float(op.get("dx", 0.0))
                    y_cm = float(trow["pos"][1]) + float(op.get("dy", 0.0))
                elif kind == "place_inside":
                    c = op["container"]
                    if c in snap_now["fixtures"]:
                        fparts = snap_now["fixtures"][c]["parts"]
                        pn = op.get("part") or next(
                            (p for p, v in fparts.items() if v.get("kind") == "open" and v.get("box")),
                            None,
                        )
                        if pn is None or pn not in fparts or not fparts[pn].get("box"):
                            raise KeyError(f"Fixture {c!r} has no openable part with a bounding box")
                        lo, hi = fparts[pn]["box"]
                        fbody = snap_now["fixtures"][c].get("body")
                        if fbody and fparts[pn].get("type") in ("revolute", "continuous"):
                            blo, bhi = fbody
                            x_cm = (blo[0] + bhi[0]) / 2.0
                            y_cm = (blo[1] + bhi[1]) / 2.0
                            drop_z_cm = (blo[2] + bhi[2]) / 2.0 - snap_now["table_z"]
                        else:
                            x_cm = (lo[0] + hi[0]) / 2.0
                            y_cm = (lo[1] + hi[1]) / 2.0
                            if fbody:
                                blo, bhi = fbody
                                d, ax_i, sgn = max(
                                    [(hi[i] - bhi[i], i, 1) for i in (0, 1)]
                                    + [(blo[i] - lo[i], i, -1) for i in (0, 1)]
                                )
                                if d >= 1.0:
                                    a_lim, b_lim = (
                                        (bhi[ax_i], hi[ax_i] - 1.5)
                                        if sgn > 0
                                        else (lo[ax_i] + 1.5, blo[ax_i])
                                    )
                                    val = (a_lim + b_lim) / 2.0 if b_lim > a_lim else (
                                        (bhi[ax_i] + hi[ax_i]) / 2.0 if sgn > 0 else (lo[ax_i] + blo[ax_i]) / 2.0
                                    )
                                    if ax_i == 0:
                                        x_cm = val
                                    else:
                                        y_cm = val
                            drop_z_cm = hi[2] - snap_now["table_z"]
                    else:
                        crow = snap_now["objects"][c]
                        x_cm, y_cm = float(crow["pos"][0]), float(crow["pos"][1])
                else:  # place_near
                    sides = {"front": (1.0, 0.0), "behind": (-1.0, 0.0), "left": (0.0, 1.0), "right": (0.0, -1.0)}
                    ux, uy = sides[op["side"]]
                    rrow = snap_now["objects"].get(op["ref"]) or snap_now["fixtures"].get(op["ref"])
                    orow = snap_now["objects"][name]
                    hr = [(rrow["aabb"][1][i] - rrow["aabb"][0][i]) / 2.0 for i in (0, 1)]
                    hn = [(orow["aabb"][1][i] - orow["aabb"][0][i]) / 2.0 for i in (0, 1)]
                    d = (hr[0] + hn[0] if ux else hr[1] + hn[1]) + float(op.get("gap_cm", 5.0))
                    x_cm = float(rrow["pos"][0]) + ux * d
                    y_cm = float(rrow["pos"][1]) + uy * d

                # Orientation
                rot_arg = op.get("rot")
                if rot_arg is not None:
                    rot_arr = np.asarray(rot_arg, dtype=float)
                    if rot_arr.size == 4:
                        q_wxyz = [float(v) for v in rot_arr.reshape(4)]
                    elif rot_arr.size == 3:
                        q_xyzw = R.from_euler("xyz", rot_arr.reshape(3), degrees=True).as_quat()
                        q_wxyz = [float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2])]
                    else:
                        q_wxyz = [float(v) for v in actor.pose.q]
                elif yaw_deg is not None:
                    q_xyzw = R.from_euler("z", yaw_b2w(float(yaw_deg)), degrees=True).as_quat()
                    q_wxyz = [q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]]
                else:
                    q_wxyz = [float(v) for v in actor.pose.q]

                xw, yw = b2w(np.array([x_cm / CM, y_cm / CM, 0.0]))[:2]
                actor.set_pose(sapien.Pose([float(xw), float(yw), self.table_top + 1.0], q_wxyz))
                if body is None:
                    continue
                lo_w, hi_w = (np.asarray(v, dtype=float) for v in body.compute_global_aabb_tight())
                off = np.asarray(actor.pose.p, dtype=float) - (lo_w + hi_w) / 2.0
                half = (hi_w - lo_w) / 2.0

                if drop_z_cm is not None:
                    top_w = self.table_top + float(drop_z_cm) / CM
                else:
                    top_w = self.table_top
                    for oname, (_, ob) in self.actors.items():
                        if oname == name or ob is None:
                            continue
                        olo, ohi = ob.compute_global_aabb_tight()
                        if olo[0] - half[0] < xw < ohi[0] + half[0] and olo[1] - half[1] < yw < ohi[1] + half[1]:
                            top_w = max(top_w, float(ohi[2]))
                    for art, _ in self.arts.values():
                        olo, ohi = fixture_aabb_w(art)
                        if olo[0] - half[0] < xw < ohi[0] + half[0] and olo[1] - half[1] < yw < ohi[1] + half[1]:
                            top_w = max(top_w, float(ohi[2]))

                actor.set_pose(
                    sapien.Pose([float(xw + off[0]), float(yw + off[1]), float(top_w + half[2] + 0.008 + off[2])], q_wxyz)
                )
                if body is not None and not getattr(body, "kinematic", False):
                    body.set_linear_velocity([0.0, 0.0, 0.0])
                    body.set_angular_velocity([0.0, 0.0, 0.0])
                    body.wake_up()
            elif kind == "hold":
                name = op["name"]
                lift_cm = float(op.get("lift_cm", 10.0))
                actor, body = self.actors[name]
                p0 = np.asarray(actor.pose.p, dtype=float)
                actor.set_pose(sapien.Pose([p0[0], p0[1], p0[2] + lift_cm / CM], actor.pose.q))
                if body is not None and not getattr(body, "kinematic", False):
                    body.set_linear_velocity([0.0, 0.0, 0.0])
                    body.set_angular_velocity([0.0, 0.0, 0.0])

        # Settle until all dynamic bodies rest (up to 5 seconds).
        self._wake_all()
        for step_i in range(1250):
            self._step_phys()
            if step_i >= 150 and step_i % TICK == 0:
                if all(
                    b is None
                    or getattr(b, "kinematic", False)
                    or float(np.linalg.norm(b.linear_velocity)) < SETTLE_V
                    for _, b in self.actors.values()
                ):
                    break
        # Ensure settled bodies have rest_s >= REST_S for stationary check() evaluation.
        for n, (_, b) in self.actors.items():
            if b is None or getattr(b, "kinematic", False) or float(np.linalg.norm(b.linear_velocity)) < SETTLE_V:
                self.rest_s[n] = max(self.rest_s[n], REST_S)
        return ops

    def _apply_visit_jitter(self, seed: int) -> None:
        """Apply mild deterministic table-group XY/yaw jitter for randomized RL training visits."""
        import sapien

        t0 = self._touches()
        free = [
            n
            for n, (_, b) in self.actors.items()
            if b is not None
            and not getattr(b, "kinematic", False)
            and (t0.get(n, set()) - {n}) == {"table"}
        ]
        if not free:
            return
        saved = {
            n: (self.actors[n][0].pose, self.actors[n][1].linear_velocity.copy(), self.actors[n][1].angular_velocity.copy())
            for n in self.actors
            if self.actors[n][1] is not None
        }
        rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, 7383])
        for _ in range(3):
            for n in free:
                a, b = self.actors[n]
                p0, _, _ = saved[n]
                dx, dy = rng.uniform(-0.02, 0.02, 2)
                turn = float(rng.uniform(-15.0, 15.0))
                rz = R.from_euler("z", turn, degrees=True)
                q = p0.q
                qn = (rz * R.from_quat([q[1], q[2], q[3], q[0]])).as_quat()
                a.set_pose(sapien.Pose([p0.p[0] + dx, p0.p[1] + dy, p0.p[2]], [qn[3], qn[0], qn[1], qn[2]]))
                b.set_linear_velocity([0.0, 0.0, 0.0])
                b.set_angular_velocity([0.0, 0.0, 0.0])
                b.wake_up()
            for _ in range(100):
                self._step_phys(count_step=False)
            if not self.check_task(allow_settle=False):
                self._start_snap = None
                self._start_snap = self.task_snapshot()
                return
            for n, (pose, lv, av) in saved.items():
                a, b = self.actors[n]
                a.set_pose(pose)
                if not getattr(b, "kinematic", False):
                    b.set_linear_velocity(lv)
                    b.set_angular_velocity(av)

    def close(self) -> None:
        if getattr(self, "scene", None) is not None:
            try:
                self.scene.clear()
            except Exception:  # noqa: BLE001
                pass
        self.scene = None
        self.robot = None
        self.P = None
        self.cams = {}
        self.joints = {}
        self.links = {}
        self.actors = {}
        self.arts = {}
        self.obj_recs = {}
        self.task_mod = None
        gc.collect()


class SapienEpisode:
    """Multi-turn closed-loop RL episode over a SapienWorld matching the RoMA contract."""

    def __init__(
        self,
        repo: AssetRepository,
        *,
        spec: str,
        seed: int | None = None,
        max_turns: int = 25,
        max_bad: int = 5,
        allow_done: bool = True,
        supersample: int = DEFAULT_SUPERSAMPLE,
        image_size: int = DEFAULT_IMAGE_SIZE,
        include_side: bool = False,
        visit_random: bool = False,
        timestep_override: float | None = None,
    ) -> None:
        if max_turns < 1:
            raise ValueError("max_turns must be >= 1")
        self.world = SapienWorld(
            repo,
            spec,
            seed=seed,
            supersample=supersample,
            image_size=image_size,
            include_side=include_side,
            visit_random=visit_random,
            timestep_override=timestep_override,
        )
        self.max_turns = int(max_turns)
        self.max_bad = int(max_bad)
        self.allow_done = bool(allow_done)

        self.turn = 1
        self.bad_replies = 0
        self.notes = ""
        self.history: list[str] = []
        self.last_feedback: list[dict[str, Any]] = []
        self.reject_note = ""
        self.outcome: str | None = None
        self._last_frames: dict[str, Any] | None = None

        try:
            front_cal = self.world.camera_calibration("front") if "front" in self.world.cams else None
            side_cal = self.world.camera_calibration("side") if "side" in self.world.cams else None
            self.system = build_system_prompt(
                embodiment=self.world.emb,
                open_cm=self.world.max_open_cm,
                table_z_cm=(self.world.table_top - BASE_W[2]) * CM,
                front_camera=front_cal,
                side_camera=side_cal,
                max_commands=MAX_COMMANDS_PER_TURN,
                allow_done=self.allow_done,
            )
        except Exception:
            self.world.close()
            raise

    def obs(self, *, reuse_frames: bool = False) -> dict[str, Any]:
        if reuse_frames and self._last_frames is not None:
            frames = self._last_frames
        else:
            frames = self.world.render_views()
            self._last_frames = frames
        cam_order = [c for c in ("front", "side", "wrist") if c in frames]
        wrist_cal = self.world.camera_calibration("wrist") if "wrist" in self.world.cams else None
        user_text = format_turn_prompt(
            task=self.world.instruction,
            turn=self.turn,
            max_turns=self.max_turns,
            state=self.world.robot_state(),
            steps_used=self.world.steps_used,
            wrist_camera=wrist_cal,
            last_feedback=self.last_feedback,
            notes=self.notes,
            history=self.history,
            image_labels=cam_order,
        )
        if self.reject_note:
            user_text = self.reject_note + "\n\n" + user_text
        return {
            "turn": self.turn,
            "system": self.system,
            "user_text": user_text,
            "image_names": cam_order,
            "images": [frames[c] for c in cam_order],
            "env_id": self.world.env_id,
            "embodiment": self.world.emb,
            "seed": self.world.seed,
        }

    def step(self, reply: str) -> dict[str, Any]:
        parsed, err = validate_reply(
            reply, max_commands=MAX_COMMANDS_PER_TURN, allow_done=self.allow_done
        )
        if err is not None or parsed is None:
            self.bad_replies += 1
            self.reject_note = REJECT_TEMPLATE.format(err=err or "invalid reply")
            done = self.bad_replies >= self.max_bad
            if done:
                self.outcome = "too_many_bad_replies"
            out: dict[str, Any] = {
                "done": done,
                "outcome": self.outcome,
                "reward": 0.0,
                "info": {
                    "valid": False,
                    "error": err,
                    "success": False,
                    "turn": self.turn,
                    "steps_used": self.world.steps_used,
                },
            }
            if not done:
                out.update(self.obs(reuse_frames=True))
            return out

        self.reject_note = ""
        if parsed.notes:
            self.notes = parsed.notes

        feedback: list[dict[str, Any]] = []
        failed = False
        declared_done = False

        for idx, cmd in enumerate(parsed.commands, start=1):
            if failed:
                feedback.append(
                    {
                        "command": cmd.to_canonical(),
                        "ok": False,
                        "note": "an earlier command in this turn failed",
                        "skipped": True,
                    }
                )
                continue
            if cmd.op == "done":
                declared_done = True
                feedback.append(
                    {"command": "done", "ok": True, "note": "done declared", "skipped": False}
                )
                break
            fb = self.world.execute_command(cmd, turn=self.turn, cmd_idx=idx)
            feedback.append(fb)
            if not fb["ok"]:
                failed = True

        self.world.settle_after_turn()
        success = self.world.check_task(allow_settle=True)
        self.world._succ = success

        self.last_feedback = feedback
        self.history.append(format_history_line(self.turn, feedback, self.world.robot_state()))

        if success:
            self.outcome = "success"
        elif declared_done:
            self.outcome = "done_without_success"
        elif self.world.protective:
            self.outcome = "protective_stop"
        elif self.world.off_table:
            self.outcome = "object_off_table"
        elif self.turn >= self.max_turns:
            self.outcome = "turn_budget"

        done = self.outcome is not None
        reward = 1.0 if self.outcome == "success" else 0.0
        executed_turn = self.turn
        if not done:
            self.turn += 1

        out = {
            "done": done,
            "outcome": self.outcome,
            "reward": reward,
            "info": {
                "valid": True,
                "error": None,
                "success": bool(success),
                "turn": executed_turn,
                "feedback": feedback,
                "steps_used": self.world.steps_used,
            },
        }
        if not done:
            out.update(self.obs())
        return out

    def close(self) -> None:
        self.world.close()
