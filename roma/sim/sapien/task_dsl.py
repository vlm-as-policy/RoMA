"""Restricted-builtins task.py DSL runtime (TaskState S, GoalRecorder B, and articulated fixture helpers).

Executes trusted repository ``task.py`` ``check(S)`` and ``goal(B, S)`` functions
over a robot base-frame state snapshot. The restricted ``__builtins__`` namespace
is defense-in-depth for repository task programs and is not an untrusted-code
security sandbox.
"""

from __future__ import annotations

import itertools
import math
import random
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation as R

# Robot base frame constants matching scene_conventions.json:
# Base sits at world [0.0, -0.45, 0.75] with world yaw +90 deg (+x_b = +y_w, +y_b = -x_w, +z_b = +z_w).
BASE_W = np.array([0.0, -0.45, 0.75], dtype=float)
YAW_W_DEG = 90.0
M_W2B = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=float)

CM = 100.0
REST_S = 0.5
ON_CENTRE_CM = 3.0
IN_REGION_CM = 6.11
UPRIGHT_DEG = 30.0
FINGERS = ("finger_l", "finger_r")

# Articulated fixture part semantics & passive physics parameters.
OPENS = (
    "door",
    "drawer",
    "lid",
    "rotation_door",
    "slider_drawer",
    "hinge_door",
    "slider_lid",
    "hinge_lid",
    "tray",
)
TURNS = (
    "switch",
    "knob",
    "button",
    "handle",
    "lever",
    "toggle_button",
    "rotation_knob",
    "slider_button",
)
CONTINUOUS_ON_RAD = math.pi / 2.0
JOINT_FRICTION = 0.05
JOINT_DAMPING = 0.5
PART_ISOLATION_BIT = 1 << 30

_SAFE_BUILTINS: dict[str, Any] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "pow": pow,
    "range": range,
    "reversed": reversed,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "True": True,
    "False": False,
    "None": None,
}


def w2b(p: Any) -> np.ndarray:
    arr = np.asarray(p, dtype=float) - BASE_W
    return np.stack([arr[..., 1], -arr[..., 0], arr[..., 2]], axis=-1)


def b2w(p: Any) -> np.ndarray:
    arr = np.asarray(p, dtype=float)
    return np.stack([-arr[..., 1], arr[..., 0], arr[..., 2]], axis=-1) + BASE_W


def v_b(v_w: Any) -> np.ndarray:
    return M_W2B @ np.asarray(v_w, dtype=float)


def v_w(v_b_: Any) -> np.ndarray:
    return M_W2B.T @ np.asarray(v_b_, dtype=float)


def yaw_b2w(deg: float) -> float:
    return float(deg) + YAW_W_DEG


def _v_cm(vec: Any) -> list[float]:
    return [round(float(c) * CM, 2) for c in vec]


def _tilt_deg(up: Any) -> float:
    n = math.sqrt(sum(float(c) ** 2 for c in up)) or 1.0
    return round(math.degrees(math.acos(max(-1.0, min(1.0, float(up[2]) / n)))), 1)


# ---------------------------------------------------------------------------
# Articulated fixture URDF / semantics / part naming helpers
# ---------------------------------------------------------------------------

def label_noun(label: str) -> str:
    return re.sub(r"^(slider|hinge|rotation|toggle)_", "", str(label)).replace("_", " ")


def parse_fixture_parts(fixture_dir: Path, verified_joints: list[str] | None = None) -> list[dict[str, Any]]:
    """Parse movable parts from mobility.urdf + semantics.txt (or joint-name heuristics)."""
    urdf_path = fixture_dir / "mobility.urdf"
    sem_path = fixture_dir / "semantics.txt"
    sem: dict[str, str] = {}
    if sem_path.is_file():
        for line in sem_path.read_text(encoding="utf-8", errors="replace").splitlines():
            toks = line.split()
            if len(toks) >= 3:
                sem[toks[0]] = toks[2]

    verified_set = set(verified_joints) if verified_joints else None
    out: list[dict[str, Any]] = []
    root = ET.parse(str(urdf_path)).getroot()
    for j in root.iter("joint"):
        jtype = j.get("type")
        if jtype not in ("revolute", "prismatic", "continuous"):
            continue
        jname = j.get("name") or ""
        if verified_set is not None and jname not in verified_set:
            continue
        child_el = j.find("child")
        if child_el is None:
            continue
        child = child_el.get("link") or ""
        label = sem.get(child, "")
        if not label:
            low = jname.lower()
            if "drawer" in low or jtype == "prismatic":
                label = "slider_drawer"
            elif "door" in low:
                label = "rotation_door"
            elif "lid" in low:
                label = "hinge_lid"
            elif any(k in low for k in ("knob", "switch", "button", "handle", "lever")):
                label = "rotation_knob"
            else:
                label = "slider_drawer" if jtype == "prismatic" else "rotation_door"
        kind = (
            "open"
            if any(k in label for k in OPENS)
            else "turn"
            if any(k in label for k in TURNS)
            else None
        )
        if kind is None or (jtype == "prismatic" and "lid" in label):
            continue
        lim = j.find("limit")
        lo, hi = (float(lim.get("lower", 0.0)), float(lim.get("upper", 0.0))) if lim is not None else (0.0, 0.0)
        if jtype == "continuous":
            lo, hi = 0.0, CONTINUOUS_ON_RAD
        if hi - lo < 1e-4:
            continue
        rest = min(max(0.0, lo), hi)
        far = hi if abs(hi - rest) >= abs(lo - rest) else lo
        out.append(
            {
                "link": child,
                "joint": jname,
                "type": jtype,
                "label": label,
                "kind": kind,
                "lower": lo,
                "upper": hi,
                "rest": rest,
                "far": far,
            }
        )
    return out


def isolate_fixture_parts(art: Any, on: bool = True) -> None:
    """Prevent sibling moving links of the same fixture from colliding with each other."""
    root = art.get_root()
    tag = root.entity.per_scene_id & 0xFFFF
    for link in art.get_links():
        if link.entity.per_scene_id == root.entity.per_scene_id:
            continue
        for shape in link.get_collision_shapes():
            groups = list(shape.get_collision_groups())
            if on:
                shape.set_collision_groups([groups[0], groups[1], groups[2] | PART_ISOLATION_BIT, tag])
            elif groups[2] & PART_ISOLATION_BIT:
                shape.set_collision_groups([groups[0], groups[1], groups[2] & ~PART_ISOLATION_BIT, 0])


def link_points_w(link: Any) -> np.ndarray:
    """World-frame vertices of a link's collision shapes (or AABB corners fallback)."""
    lp = link.entity.get_pose()
    out: list[np.ndarray] = []
    for sh in link.get_collision_shapes():
        if hasattr(sh, "get_vertices"):
            verts = np.asarray(sh.get_vertices(), dtype=float) * np.asarray(sh.get_scale(), dtype=float)
        elif hasattr(sh, "half_size"):
            h = np.asarray(sh.half_size, dtype=float)
            verts = np.array(
                [[x, y, z] for x in (-h[0], h[0]) for y in (-h[1], h[1]) for z in (-h[2], h[2])],
                dtype=float,
            )
        else:
            continue
        sp = lp * sh.get_local_pose()
        rot = R.from_quat([sp.q[1], sp.q[2], sp.q[3], sp.q[0]])
        out.append(rot.apply(verts) + np.asarray(sp.p, dtype=float))
    if out:
        return np.concatenate(out, axis=0)
    lo, hi = link.compute_global_aabb_tight()
    return np.array(
        [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])],
        dtype=float,
    )


def fixture_aabb_w(art: Any) -> tuple[np.ndarray, np.ndarray]:
    boxes = [l.compute_global_aabb_tight() for l in art.get_links() if l.get_collision_shapes()]
    if not boxes:
        p = np.asarray(art.get_root_pose().p, dtype=float)
        return p - 0.01, p + 0.01
    return np.min([b[0] for b in boxes], axis=0), np.max([b[1] for b in boxes], axis=0)


def _axis_words(vals: list[float], words: dict[int, list[str]], tol: float = 0.03) -> list[str | None]:
    order = sorted(set(round(v / tol) for v in vals), reverse=True)
    if len(order) < 2:
        return [None] * len(vals)
    levels = {k: i for i, k in enumerate(order)}
    n = len(order)
    names = words.get(n) or (
        [words[2][0]]
        + [f"{i}{'nd' if i == 2 else 'rd' if i == 3 else 'th'}" for i in range(2, n)]
        + [words[2][1]]
    )
    return [names[levels[round(v / tol)]] for v in vals]


def _group_part_names(noun_: str, cens: list[np.ndarray]) -> list[str]:
    if len(cens) == 1:
        return [noun_]
    axes = {
        "v": _axis_words([float(c[2]) for c in cens], {2: ["top", "bottom"], 3: ["top", "middle", "bottom"]}),
        "h": _axis_words([float(c[1]) for c in cens], {2: ["left", "right"], 3: ["left", "middle", "right"]}),
        "d": _axis_words([-float(c[0]) for c in cens], {2: ["front", "back"], 3: ["front", "middle", "back"]}),
    }
    for k in range(1, 4):
        for sub in itertools.combinations("vhd", k):
            if any(axes[a][0] is None for a in sub):
                continue
            words = [[axes[a][i] for a in sub] for i in range(len(cens))]
            for drop_middle in (True, False):
                names = [
                    "_".join(
                        [noun_]
                        + [
                            w
                            for w in ws
                            if w is not None
                            and not (drop_middle and w == "middle" and any(x != "middle" for x in ws))
                        ]
                    )
                    for ws in words
                ]
                if len(set(names)) == len(names):
                    return names
    seen: dict[str, int] = {}
    out = []
    for _ in cens:
        seen[noun_] = seen.get(noun_, 0) + 1
        out.append(noun_ if seen[noun_] == 1 else f"{noun_}_{seen[noun_]}")
    return out


def compute_part_names(art: Any, info: dict[str, Any]) -> dict[str, str]:
    """Compute human-readable part names ('drawer', 'drawer_top', 'door_left', ...) from rest-pose geometry."""
    q0 = art.get_qpos().copy()
    art.set_qpos(np.zeros(art.dof, dtype=np.float32))
    try:
        rp = art.get_root_pose()
        rot = R.from_quat([rp.q[1], rp.q[2], rp.q[3], rp.q[0]])
        links = {l.get_name(): l for l in art.get_links()}
        cen: dict[str, np.ndarray] = {}
        for p in info["parts"]:
            loc = rot.inv().apply(link_points_w(links[p["link"]]) - np.asarray(rp.p, dtype=float))
            cen[p["joint"]] = (loc.min(axis=0) + loc.max(axis=0)) / 2.0
    finally:
        art.set_qpos(q0)

    groups: dict[str, list[str]] = {}
    for p in info["parts"]:
        groups.setdefault(label_noun(p["label"]).replace(" ", "_"), []).append(p["joint"])
    out: dict[str, str] = {}
    for noun_, joints in groups.items():
        out.update(zip(joints, _group_part_names(noun_, [cen[j] for j in joints])))
    return out


def compute_part_boxes_b(art: Any, info: dict[str, Any]) -> dict[str, list[list[float]]]:
    links = {l.get_name(): l for l in art.get_links()}
    out: dict[str, list[list[float]]] = {}
    for p in info["parts"]:
        pts_b = w2b(link_points_w(links[p["link"]]))
        out[p["joint"]] = [pts_b.min(axis=0).tolist(), pts_b.max(axis=0).tolist()]
    return out


def fixture_joint_state(art: Any, info: dict[str, Any]) -> list[dict[str, Any]]:
    names = [j.get_name() for j in art.get_active_joints()]
    q = art.get_qpos()
    out: list[dict[str, Any]] = []
    for p in info["parts"]:
        if p["joint"] not in names:
            continue
        val = float(q[names.index(p["joint"])])
        if p["type"] == "continuous":
            frac = min(abs(val), p["upper"]) / p["upper"]
            deg = round(math.degrees(abs(val)), 1)
        else:
            span = p["far"] - p["rest"]
            frac = (val - p["rest"]) / span if abs(span) > 1e-9 else 0.0
            deg = None if p["type"] == "prismatic" else round(math.degrees(abs(val - p["rest"])), 1)
        out.append(
            {
                "label": p["label"],
                "kind": p["kind"],
                "joint": p["joint"],
                "type": p["type"],
                "q": round(val, 4),
                "frac": round(float(np.clip(frac, 0.0, 1.0)), 3),
                "deg": deg,
            }
        )
    return out


def set_fixture_part(art: Any, info: dict[str, Any], joint_name: str, frac: float) -> None:
    names = [j.get_name() for j in art.get_active_joints()]
    part = next((p for p in info["parts"] if p["joint"] == joint_name), None)
    if part is None or joint_name not in names:
        raise KeyError(f"Fixture has no movable joint {joint_name!r}")
    q = art.get_qpos().copy()
    f = float(np.clip(frac, 0.0, 1.0))
    q[names.index(joint_name)] = part["rest"] + f * (part["far"] - part["rest"])
    art.set_qpos(q)
    art.set_qvel(np.zeros_like(q))


# ---------------------------------------------------------------------------
# TaskState (S) snapshot and API matching task.py check(S) / goal(B, S)
# ---------------------------------------------------------------------------

def build_task_snapshot(
    state_s: dict[str, dict[str, Any]],
    *,
    gripper: dict[str, Any] | None = None,
    table_top_b_m: float = 0.0,
    start: dict[str, Any] | None = None,
    part_boxes: dict[str, dict[str, list[list[float]]]] | None = None,
    part_names: dict[str, dict[str, str]] | None = None,
) -> dict[str, Any]:
    objs: dict[str, Any] = {}
    fixs: dict[str, Any] = {}
    for name, o in state_s.items():
        touch = sorted(str(t) for t in o["touch"])
        row: dict[str, Any] = {
            "kind": o["category"],
            "color": o.get("color"),
            "pos": _v_cm(o["pos"]),
            "aabb": [_v_cm(o["aabb"][0]), _v_cm(o["aabb"][1])],
            "touch": touch,
        }
        if o.get("fixture"):
            pnames = (part_names or {}).get(name, {})
            pboxes = (part_boxes or {}).get(name, {})
            row["parts"] = {
                pnames.get(j["joint"], j["joint"]): {
                    "kind": j["kind"],
                    "type": j.get("type"),
                    "frac": round(float(j["frac"]), 3),
                    "deg": j.get("deg"),
                    "box": (
                        [_v_cm(pboxes[j["joint"]][0]), _v_cm(pboxes[j["joint"]][1])]
                        if j["joint"] in pboxes
                        else None
                    ),
                }
                for j in o.get("joints") or ()
            }
            if o.get("body") is not None:
                row["body"] = [_v_cm(o["body"][0]), _v_cm(o["body"][1])]
            fixs[name] = row
            continue

        row.update(
            tilt=_tilt_deg(o["up"]),
            yaw=round(float(o.get("yaw", 0.0)), 1),
            speed=round(float(o.get("lin_speed", 0.0)) * CM, 2),
            rest_s=round(float(o.get("rest_s", 0.0)), 3),
            hold_s=round(float(o.get("hold_s", 0.0)), 3),
            cavity=(
                None
                if o.get("cavity") is None
                else [_v_cm(o["cavity"][0]), _v_cm(o["cavity"][1])]
            ),
        )
        objs[name] = row

    snap: dict[str, Any] = {
        "version": 1,
        "table_z": round(float(table_top_b_m) * CM, 2),
        "objects": objs,
        "fixtures": fixs,
        "gripper": dict(gripper or {"pos": None, "opening_cm": None}),
    }
    st = start if start is not None else snap
    snap["start"] = {
        "objects": {
            n: {"pos": o["pos"], "yaw": o["yaw"], "tilt": o["tilt"]}
            for n, o in st["objects"].items()
        },
        "fixtures": {
            n: {p: v["frac"] for p, v in f["parts"].items()}
            for n, f in st["fixtures"].items()
        },
    }
    return snap


def relax_snapshot(snap: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of snap with all rest_s and hold_s timers saturated at REST_S."""
    return {
        **snap,
        "objects": {
            n: {**o, "rest_s": max(o["rest_s"], REST_S), "hold_s": max(o["hold_s"], REST_S)}
            for n, o in snap["objects"].items()
        },
    }


class TaskState:
    """State proxy passed as S to task.py check(S) and goal(B, S)."""

    def __init__(self, snap: dict[str, Any]) -> None:
        self._s = snap
        self.table_z = snap["table_z"]

    def _row(self, name: str) -> dict[str, Any]:
        if name in self._s["objects"]:
            return self._s["objects"][name]
        if name in self._s["fixtures"]:
            return self._s["fixtures"][name]
        raise KeyError(f"No object or fixture named {name!r} in the scene")

    def _obj(self, name: str) -> dict[str, Any]:
        if name in self._s["fixtures"]:
            raise KeyError(f"{name!r} is a fixture; this method expects a movable object")
        return self._row(name)

    def _part(self, fixture: str, part: str) -> dict[str, Any]:
        f = self._s["fixtures"].get(fixture)
        if f is None:
            self._row(fixture)
            raise KeyError(f"{fixture!r} is not a fixture")
        if part not in f["parts"]:
            raise KeyError(
                f"{fixture!r} has no part {part!r} (available: {', '.join(sorted(f['parts']))})"
            )
        return f["parts"][part]

    def names(self) -> list[str]:
        return sorted(self._s["objects"]) + sorted(self._s["fixtures"])

    def objects(self) -> list[str]:
        return sorted(self._s["objects"])

    def fixtures(self) -> list[str]:
        return sorted(self._s["fixtures"])

    def kind(self, name: str) -> str:
        return str(self._row(name)["kind"])

    def color(self, name: str) -> str:
        return str(self._row(name).get("color") or "")

    def pos(self, name: str) -> tuple[float, float, float]:
        p = self._row(name)["pos"]
        return (float(p[0]), float(p[1]), float(p[2]))

    def aabb(self, name: str) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        lo, hi = self._row(name)["aabb"]
        return (
            (float(lo[0]), float(lo[1]), float(lo[2])),
            (float(hi[0]), float(hi[1]), float(hi[2])),
        )

    def size(self, name: str) -> tuple[float, float, float]:
        lo, hi = self._row(name)["aabb"]
        return (
            round(float(hi[0]) - float(lo[0]), 2),
            round(float(hi[1]) - float(lo[1]), 2),
            round(float(hi[2]) - float(lo[2]), 2),
        )

    def bottom(self, name: str) -> float:
        return float(self._row(name)["aabb"][0][2])

    def top(self, name: str) -> float:
        return float(self._row(name)["aabb"][1][2])

    def dist(self, a: str, b: str) -> float:
        pa, pb = self._row(a)["pos"], self._row(b)["pos"]
        return round(math.hypot(pa[0] - pb[0], pa[1] - pb[1]), 2)

    def dist3(self, a: str, b: str) -> float:
        pa, pb = self._row(a)["pos"], self._row(b)["pos"]
        return round(math.dist(pa, pb), 2)

    def yaw(self, name: str) -> float:
        return float(self._obj(name)["yaw"])

    def tilt(self, name: str) -> float:
        return float(self._obj(name)["tilt"])

    def start_pos(self, name: str) -> tuple[float, float, float]:
        st = self._s["start"]["objects"]
        if name not in st:
            self._obj(name)
            raise KeyError(f"{name!r} has no start position")
        p = st[name]["pos"]
        return (float(p[0]), float(p[1]), float(p[2]))

    def start_yaw(self, name: str) -> float:
        st = self._s["start"]["objects"]
        if name not in st:
            self._obj(name)
            raise KeyError(f"{name!r} has no start yaw")
        return float(st[name]["yaw"])

    def moved(self, name: str) -> float:
        p = self._obj(name)["pos"]
        q = self._s["start"]["objects"].get(name, {}).get("pos")
        return 0.0 if q is None else round(math.hypot(p[0] - q[0], p[1] - q[1]), 2)

    def turned(self, name: str) -> float:
        a = self._obj(name)["yaw"]
        b = self._s["start"]["objects"].get(name, {}).get("yaw")
        d = 0.0 if b is None else abs((a - b + 180.0) % 360.0 - 180.0)
        return round(d, 1)

    def touching(self, a: str, b: str) -> bool:
        t = self._row(a)["touch"]
        out = any(f in t for f in FINGERS) if b == "gripper" else b in t
        if b not in ("table", "gripper"):
            self._row(b)
            out = out or a in self._row(b)["touch"]
        return bool(out)

    def contacts(self, name: str) -> list[str]:
        t = self._row(name)["touch"]
        return sorted(
            {
                "gripper" if x in FINGERS else x
                for x in t
                if x in FINGERS
                or x == "table"
                or x in self._s["objects"]
                or x in self._s["fixtures"]
            }
        )

    def speed(self, name: str) -> float:
        return float(self._obj(name)["speed"])

    def at_rest(self, name: str) -> bool:
        if name in self._s["fixtures"]:
            return True
        return float(self._obj(name)["rest_s"]) >= REST_S

    def released(self, name: str) -> bool:
        return not any(f in self._row(name)["touch"] for f in FINGERS)

    def held(self) -> str | None:
        h = [
            (o["hold_s"], n)
            for n, o in self._s["objects"].items()
            if all(f in o["touch"] for f in FINGERS)
        ]
        return max(h)[1] if h else None

    def gripper(self) -> tuple[float, float, float] | None:
        p = self._s["gripper"].get("pos")
        return None if p is None else (float(p[0]), float(p[1]), float(p[2]))

    def opening(self) -> float | None:
        v = self._s["gripper"].get("opening_cm")
        return None if v is None else float(v)

    def parts(self, fixture: str) -> list[str]:
        f = self._s["fixtures"].get(fixture)
        if f is None:
            self._row(fixture)
            raise KeyError(f"{fixture!r} is not a fixture")
        return sorted(f["parts"])

    def part(self, fixture: str, part: str) -> float:
        return float(self._part(fixture, part)["frac"])

    def part_deg(self, fixture: str, part: str) -> float | None:
        v = self._part(fixture, part).get("deg")
        return None if v is None else float(v)

    def start_part(self, fixture: str, part: str) -> float | None:
        self._part(fixture, part)
        v = self._s["start"]["fixtures"].get(fixture, {}).get(part)
        return None if v is None else float(v)

    def part_box(
        self, fixture: str, part: str
    ) -> tuple[tuple[float, float, float], tuple[float, float, float]] | None:
        b = self._part(fixture, part)["box"]
        if b is None:
            return None
        return (
            (float(b[0][0]), float(b[0][1]), float(b[0][2])),
            (float(b[1][0]), float(b[1][1]), float(b[1][2])),
        )

    def on(self, a: str, b: str) -> bool:
        A, B = self._obj(a), self._row(b)
        lo, hi = B["aabb"]
        inside = (
            math.hypot(A["pos"][0] - (lo[0] + hi[0]) / 2.0, A["pos"][1] - (lo[1] + hi[1]) / 2.0)
            <= ON_CENTRE_CM
        )
        return bool(
            b in A["touch"]
            and "table" not in A["touch"]
            and inside
            and A["pos"][2] > hi[2] - 2.0
            and A["rest_s"] >= REST_S
            and not any(f in A["touch"] for f in FINGERS)
        )

    def inside(self, a: str, b: str, part: str | None = None) -> bool:
        A = self._obj(a)
        if part is not None:
            box = self._part(b, part)["box"]
            if box is None:
                raise KeyError(f"{b} {part} has no bounding box")
        elif b in self._s["fixtures"]:
            box = self._s["fixtures"][b]["aabb"]
        else:
            box = self._obj(b).get("cavity")
            if box is None:
                return False
        lo, hi = box
        if part is None and b not in self._s["fixtures"]:
            cx, cy = (lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0
            lo = [max(lo[0], cx - IN_REGION_CM), max(lo[1], cy - IN_REGION_CM), lo[2] - 1.0]
            hi = [min(hi[0], cx + IN_REGION_CM), min(hi[1], cy + IN_REGION_CM), hi[2]]
        return bool(
            all(lo[k] <= A["pos"][k] <= hi[k] for k in range(3))
            and "table" not in A["touch"]
            and not any(f in A["touch"] for f in FINGERS)
        )

    def upright(self, a: str) -> bool:
        A = self._obj(a)
        return bool(
            A["tilt"] <= UPRIGHT_DEG
            and A["rest_s"] >= REST_S
            and not any(f in A["touch"] for f in FINGERS)
        )


# ---------------------------------------------------------------------------
# GoalRecorder (B) for task.py goal(B, S) verification
# ---------------------------------------------------------------------------

class GoalRecorder:
    """Records declarative edits emitted by task.py's goal(B, S)."""

    def __init__(self, known_names: set[str]) -> None:
        self.names = set(known_names)
        self.ops: list[dict[str, Any]] = []

    def _check(self, name: str) -> str:
        if name not in self.names:
            raise KeyError(f"Unknown scene entity {name!r} in goal()")
        return name

    def place(
        self,
        name: str,
        x: float,
        y: float,
        z: float | None = None,
        yaw: float | None = None,
        rot: Any = None,
    ) -> None:
        self.ops.append(
            {
                "op": "place",
                "name": self._check(name),
                "x": float(x),
                "y": float(y),
                "z": None if z is None else float(z),
                "yaw": None if yaw is None else float(yaw),
                "rot": None if rot is None else [float(v) for v in rot],
            }
        )

    def set_joint(self, fixture: str, part: str, frac: float) -> None:
        self.ops.append(
            {
                "op": "set_joint",
                "fixture": self._check(fixture),
                "part": str(part),
                "frac": float(frac),
            }
        )

    def hold(self, name: str, lift_cm: float = 10.0) -> None:
        self.ops.append({"op": "hold", "name": self._check(name), "lift_cm": float(lift_cm)})

    def place_on(
        self,
        name: str,
        target: str,
        dx: float = 0.0,
        dy: float = 0.0,
        yaw: float | None = None,
    ) -> None:
        self.ops.append(
            {
                "op": "place_on",
                "name": self._check(name),
                "target": self._check(target),
                "dx": float(dx),
                "dy": float(dy),
                "yaw": None if yaw is None else float(yaw),
            }
        )

    def place_inside(
        self,
        name: str,
        container: str,
        part: str | None = None,
        yaw: float | None = None,
    ) -> None:
        self.ops.append(
            {
                "op": "place_inside",
                "name": self._check(name),
                "container": self._check(container),
                "part": None if part is None else str(part),
                "yaw": None if yaw is None else float(yaw),
            }
        )

    def place_near(
        self,
        name: str,
        ref: str,
        side: str,
        gap_cm: float = 5.0,
        yaw: float | None = None,
    ) -> None:
        self.ops.append(
            {
                "op": "place_near",
                "name": self._check(name),
                "ref": self._check(ref),
                "side": str(side),
                "gap_cm": float(gap_cm),
                "yaw": None if yaw is None else float(yaw),
            }
        )


# ---------------------------------------------------------------------------
# Restricted-builtins task.py compilation and invocation
# ---------------------------------------------------------------------------

class CompiledTask:
    """Compiled repository task.py module exposing check(S) and goal(B, S).

    Uses a restricted builtins namespace as defense-in-depth; only load task
    programs from trusted environment repositories.
    """

    def __init__(self, source: str) -> None:
        self.source = source
        ns: dict[str, Any] = {"__builtins__": dict(_SAFE_BUILTINS), "math": math}
        code = compile(source, "<task.py>", "exec")
        exec(code, ns, ns)  # noqa: S102
        self._ns = ns
        self._check_fn = ns.get("check")
        self._goal_fn = ns.get("goal")
        self._build_fn = ns.get("build")
        self.instructions: list[str] = list(ns.get("INSTRUCTIONS") or [])

    def check(self, snap: dict[str, Any]) -> bool:
        if not callable(self._check_fn):
            raise RuntimeError("task.py defines no callable check(S)")
        res = self._check_fn(TaskState(snap))
        return bool(res is True)

    def goal_ops(self, snap: dict[str, Any]) -> list[dict[str, Any]]:
        if not callable(self._goal_fn):
            return []
        state = TaskState(snap)
        rec = GoalRecorder(set(state.names()))
        self._goal_fn(rec, state)
        return rec.ops
