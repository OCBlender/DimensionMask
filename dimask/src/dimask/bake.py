"""Turns an aligned head into the two GLBs the app loads.

head.glb  the character's own textures, unlit
toon.glb  the same, with a soft two-tone light baked into vertex colours and outline shells

Everything that moves at run time is a morph target: expressions, gaze, and six hair-sway poses
(HairSwayL/R/F/B, HairTwistL/R) that the app's hair physics blends.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

from .align import CHIN_Y, Head
from .channels import Plan, Term
from .model import Part, smooth_normals

HAIR = ["HairSwayL", "HairSwayR", "HairSwayF", "HairSwayB", "HairTwistL", "HairTwistR"]
GAZE = ["GazeL", "GazeR", "GazeU", "GazeD"]
GAZE_X, GAZE_Y = 0.0065, 0.0035  # how far the iris travels, metres

# Hair: curvature grows below ear height, roots stay on the skull (same constants as the built-in head).
KAPPA, KAPPA_TWIST = 3.2, 2.6
JOINT_MAX, CHAIN_MAX, TWIST_MAX = 0.24, 0.50, 0.40
FREE_TOP, FREE_FULL, FRINGE = 0.070, -0.040, 0.28
SKULL_AXIS, NECK_AXIS, NECK_RADIUS = np.array([0.0, -0.03]), np.array([0.0, -0.055]), 0.060

KEY = np.array([-0.22, 0.42, 0.88]) / np.linalg.norm([-0.22, 0.42, 0.88])


@dataclass
class Node:
    name: str
    pos: np.ndarray
    nrm: np.ndarray
    uv: np.ndarray | None
    color: np.ndarray | None  # linear RGB per vertex
    tri: np.ndarray
    material: int
    targets: dict[str, np.ndarray]


@dataclass
class Surface:
    """A finished glTF material."""

    name: str
    image: Image.Image | None
    color: tuple[float, float, float]
    masked: bool = False
    cutoff: float = 0.5
    double_sided: bool = True


def _smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def region(part: Part, kind: str, spec: str) -> np.ndarray:
    """Per-vertex 0..1 for a term's region, e.g. "L+brow"."""
    w = np.ones(len(part.pos))
    y = part.pos[:, 1]
    for r in filter(None, spec.split("+")):
        if r in "LR":
            x = part.pos[:, 0] * (1 if r == "L" else -1)
            w *= _smooth((x + 0.004) / 0.008)
        elif r == "mouth":
            w *= _smooth((0.004 - y) / 0.012) if kind not in ("eye", "brow") else 0
        elif r == "brow":
            w *= 1 if kind == "brow" else _smooth((y - 0.040) / 0.008) if kind == "face" else 0
        elif r == "eyes":
            w *= _smooth((y + 0.006) / 0.010) * _smooth((0.052 - y) / 0.008) if kind != "brow" else 0
    return w


def expression(part: Part, kind: str, terms: list[Term]) -> np.ndarray:
    out = np.zeros_like(part.pos)
    for t in terms:
        if t.morph in part.morphs:
            out += part.morphs[t.morph] * (t.weight * region(part, kind, t.region))[:, None]
    return out


def _rotation(axis, angle: float) -> np.ndarray:
    x, y, z = np.asarray(axis, float) / np.linalg.norm(axis)
    c, s = np.cos(angle), np.sin(angle)
    k = 1 - c
    return np.array([[c + x * x * k, x * y * k - z * s, x * z * k + y * s],
                     [y * x * k + z * s, c + y * y * k, y * z * k - x * s],
                     [z * x * k - y * s, z * y * k + x * s, c + z * z * k]])


def gaze(head: Head) -> list[dict[str, np.ndarray]]:
    """GazeL/R/U/D from the eye bones: each eye turned until its iris has travelled GAZE_X / GAZE_Y."""
    out: list[dict[str, np.ndarray]] = [{} for _ in head.parts]
    for role in ("leftEye", "rightEye"):
        bone = head.model.roles.get(role)
        if bone is None:
            continue
        mask, pivot = head.model.subtree(bone), head.model.bones[bone].pos
        w = [head.model.bone_weight(p, mask) for p in head.parts]
        front = np.concatenate([p.pos[k > 0.5] for p, k in zip(head.parts, w)] or [np.zeros((0, 3))])
        if not len(front):
            continue
        reach = max(float(np.percentile(front[:, 2], 80) - pivot[2]), 0.012)
        for name, axis, travel in (("GazeL", (0, 1, 0), GAZE_X), ("GazeR", (0, 1, 0), -GAZE_X),
                                   ("GazeU", (1, 0, 0), -GAZE_Y), ("GazeD", (1, 0, 0), GAZE_Y)):
            r = _rotation(axis, np.clip(travel / reach, -0.45, 0.45))
            for i, (p, k) in enumerate(zip(head.parts, w)):
                if (k > 0).any():
                    d = ((p.pos - pivot) @ r.T + pivot - p.pos) * k[:, None]
                    out[i][name] = out[i].get(name, 0) + d
    return out


class HairRig:
    def __init__(self, head: Head):
        self.head, m = head, head.model
        self.pos = np.array([b.pos for b in m.bones]) if m.bones else np.zeros((0, 3))
        self.parent = [b.parent for b in m.bones]
        self.depth = np.zeros(len(m.bones), int)
        if head.root < 0:
            return
        blocked = np.zeros(len(m.bones), bool)
        for role in ("leftEye", "rightEye", "jaw"):
            if role in m.roles:
                blocked |= m.subtree(m.roles[role])
        below = m.subtree(head.root) & ~blocked
        below[head.root] = False
        for b in np.flatnonzero(below):
            d, k = 0, b
            while k != head.root:
                d, k = d + 1, self.parent[k]
            self.depth[b] = d
        self.order = [int(b) for b in np.argsort(self.depth, kind="stable") if self.depth[b] > 0]

    def _angles(self, kappa: float, limit: float) -> np.ndarray:
        a, total = np.zeros(len(self.pos)), np.zeros(len(self.pos))
        for b in self.order:
            up = self.parent[b]
            if self.depth[b] < 2:
                continue
            y, z = self.pos[b][1], self.pos[b][2]
            flex = _smooth((FREE_TOP - y) / (FREE_TOP - FREE_FULL))
            if z > 0.03 and y > -0.06:
                flex = min(float(flex), FRINGE)
            angle = min(kappa * np.linalg.norm(self.pos[b] - self.pos[up]) * flex, JOINT_MAX, limit - total[up])
            a[b] = max(angle, 0.0)
            total[b] = total[up] + a[b]
        return a

    def _pose(self, kind: str, sign: int) -> np.ndarray:
        a = self._angles(KAPPA_TWIST, TWIST_MAX) if kind == "twist" else self._angles(KAPPA, CHAIN_MAX)
        m = np.tile(np.eye(4), (len(self.pos), 1, 1))
        for b in self.order:
            up = m[self.parent[b]]
            if a[b] == 0:
                m[b] = up
                continue
            if kind == "twist":
                pivot, axis = np.array([SKULL_AXIS[0], self.pos[b][1], SKULL_AXIS[1]]), (0, 1, 0)
            else:
                pivot, axis = (up @ np.append(self.pos[b], 1))[:3], (0, 0, 1) if kind == "side" else (1, 0, 0)
            local = np.eye(4)
            local[:3, :3] = _rotation(axis, sign * a[b])
            local[:3, 3] = pivot - local[:3, :3] @ pivot
            m[b] = local @ up
        return m

    @staticmethod
    def _outside(rest: np.ndarray, moved: np.ndarray) -> np.ndarray:
        """No closer to the skull or neck axis than at rest."""
        out = moved.copy()
        for axis, pick, floor in ((SKULL_AXIS, rest[:, 1] > CHIN_Y - 0.03, None), (NECK_AXIS, rest[:, 1] <= CHIN_Y - 0.03, NECK_RADIUS)):
            r0 = np.hypot(rest[:, 0] - axis[0], rest[:, 2] - axis[1])
            r1 = np.hypot(out[:, 0] - axis[0], out[:, 2] - axis[1])
            limit = r0 * 0.96 if floor is None else np.minimum(r0, floor)
            bad = pick & (r1 < limit) & (r1 > 1e-6)
            k = (limit[bad] / r1[bad])[:, None]
            out[np.ix_(bad, [0, 2])] = axis + (out[np.ix_(bad, [0, 2])] - axis) * k
        return out

    def _boneless(self, p: Part, name: str) -> np.ndarray:
        """Hair without strand bones: bend by how far a vertex hangs below ear height."""
        hang = np.maximum(0.03 - p.pos[:, 1], 0)
        bend = np.minimum(0.5 * KAPPA * hang ** 2, 0.45 * hang)
        bend *= np.where((p.pos[:, 2] > 0.03) & (p.pos[:, 1] > -0.06), FRINGE, 1)
        d = np.zeros_like(p.pos)
        if name.startswith("HairTwist"):
            a = np.minimum(KAPPA_TWIST * hang, TWIST_MAX) * (1 if name.endswith("L") else -1)
            x, z = p.pos[:, 0] - SKULL_AXIS[0], p.pos[:, 2] - SKULL_AXIS[1]
            d[:, 0], d[:, 2] = x * np.cos(a) + z * np.sin(a) - x, z * np.cos(a) - x * np.sin(a) - z
            return d
        axis, sign = {"HairSwayL": (0, 1), "HairSwayR": (0, -1), "HairSwayF": (2, 1), "HairSwayB": (2, -1)}[name]
        d[:, axis] = sign * bend
        return d

    def bake(self) -> tuple[list[dict[str, np.ndarray]], str]:
        swing = [k in ("hair", "other") for k in self.head.kinds]
        jointed = self.depth >= 2
        ruled = any(s and self.head.model.bone_weight(p, jointed).max(initial=0) > 0.3 for p, s in zip(self.head.parts, swing)) \
            if self.head.root >= 0 else False
        out: list[dict[str, np.ndarray]] = [{} for _ in self.head.parts]
        if ruled:
            poses = [self._pose(*k) for k in (("side", 1), ("side", -1), ("fore", -1), ("fore", 1), ("twist", 1), ("twist", -1))]
            for i, p in enumerate(self.head.parts):
                if not swing[i] or self.head.model.bone_weight(p, jointed).max(initial=0) < 0.05:
                    continue
                h = np.concatenate([p.pos, np.ones((len(p.pos), 1))], 1)
                for name, m in zip(HAIR, poses):
                    moved = sum(p.weights[:, k : k + 1] * np.einsum("nij,nj->ni", m[np.maximum(p.joints[:, k], 0)], h)[:, :3]
                                for k in range(p.joints.shape[1]))
                    out[i][name] = self._outside(p.pos, moved) - p.pos
            return out, "strand bones"
        any_hair = False
        for i, p in enumerate(self.head.parts):
            if self.head.kinds[i] == "hair" and p.pos[:, 1].min() < -0.05:
                any_hair = True
                for name in HAIR:
                    out[i][name] = self._outside(p.pos, p.pos + self._boneless(p, name)) - p.pos
        return out, "hanging length" if any_hair else "none"


# ---- textures -------------------------------------------------------------------------------------


def _uv_box(uv: np.ndarray) -> np.ndarray | None:
    """Bounds of the used texture area after removing whole-tile shifts; None when it really tiles."""
    lo = np.floor(uv.min(0) + 1e-4)
    local = uv - lo
    return np.array([local.min(0), local.max(0)]) if local.max() <= 1.001 else None


def _alpha_at(image: Image.Image, uv: np.ndarray, tri: np.ndarray) -> np.ndarray:
    a = np.asarray(image.getchannel("A"), np.float32) / 255
    corners = uv[tri]
    pts = np.concatenate([corners, corners.mean(1, keepdims=True),
                          (corners + corners.mean(1, keepdims=True)) / 2], 1).reshape(-1, 2)
    x = (np.mod(pts[:, 0], 1) * a.shape[1]).astype(int).clip(0, a.shape[1] - 1)
    y = (np.mod(pts[:, 1], 1) * a.shape[0]).astype(int).clip(0, a.shape[0] - 1)
    return a[y, x]


def _rgba(image: Image.Image) -> Image.Image:
    return image if image.mode == "RGBA" else image.convert("RGBA")


def merge_overlays(head: Head) -> int:
    """MMD models draw a second, coplanar copy of a surface for details: fold its texture into the first."""
    done, i = 0, 0
    while i < len(head.parts):
        p = head.parts[i]
        base = next((q for q in head.parts[:i] if len(q.pos) == len(p.pos) and len(q.tri) == len(p.tri)
                     and np.abs(q.pos - p.pos).max() < 1e-6 and np.abs(q.uv - p.uv).max() < 1e-5), None)
        if base is None:
            i += 1
            continue
        a, b = head.model.materials[base.material], head.model.materials[p.material]
        if a.image is not None and b.image is not None:
            low, high = _rgba(a.image), _rgba(b.image)
            size = max(low.size, high.size)
            low, high = low.resize(size), high.resize(size)
            strength = high.getchannel("A").point(lambda v, k=b.color[3]: int(v * k))
            keep = low.getchannel("A")
            merged = Image.composite(high.convert("RGB"), low.convert("RGB"), strength)
            merged.putalpha(keep)
            a.image = merged
        del head.parts[i], head.kinds[i]
        done += 1
    return done


def surfaces(head: Head, max_texture: int, budget: float) -> tuple[list[Surface], list[np.ndarray], list[bool]]:
    """One cropped, size-limited texture per part, its new UVs, and whether the part is visible at all."""
    out, uvs, visible = [], [], []
    for p in head.parts:
        m = head.model.materials[p.material]
        image, masked, shown = m.image, False, True
        alpha = m.color[3]
        if image is not None:
            image = _rgba(image)
            if m.alpha != "OPAQUE":
                seen = _alpha_at(image, p.uv, p.tri) * alpha
                level = min(m.cutoff, 0.5) if m.alpha == "MASK" else 0.5
                solid = float((seen > level).mean())
                if solid < 0.03 and seen.max(initial=0) < 0.75:
                    shown = False  # soft shadow or tint layers cannot be drawn as solid pixels
                masked = float((seen >= 0.9).mean()) < 0.985 or m.alpha == "MASK" and solid < 0.999
        elif alpha < 0.5 and m.alpha != "OPAQUE":
            shown = False
        uv = p.uv.copy()
        if image is not None and shown:
            box = _uv_box(uv)
            if box is not None:
                uv = uv - np.floor(uv.min(0) + 1e-4)
                w, h = image.size
                x0, y0 = np.maximum(np.floor(box[0] * (w, h)).astype(int) - 6, 0)
                x1, y1 = np.minimum(np.ceil(box[1] * (w, h)).astype(int) + 6, (w, h))
                if (x1 - x0) * (y1 - y0) < 0.8 * w * h:
                    image = image.crop((x0, y0, x1, y1))
                    uv = (uv * (w, h) - (x0, y0)) / (x1 - x0, y1 - y0)
            if alpha < 0.999 and masked:
                image = image.copy()
                image.putalpha(image.getchannel("A").point(lambda v, k=alpha: int(v * k)))
            if max(image.size) > max_texture:
                k = max_texture / max(image.size)
                image = image.resize((max(1, round(image.width * k)), max(1, round(image.height * k))), Image.LANCZOS)
        out.append(Surface(m.name, image if shown else None, m.color[:3], masked,
                           min(m.cutoff, 0.5) if m.alpha == "MASK" else 0.5, m.double_sided))
        uvs.append(uv)
        visible.append(shown)
    while True:  # overall memory limit: halve the largest texture until it fits
        big = [s for s in out if s.image is not None]
        if not big or sum(s.image.width * s.image.height for s in big) <= budget * 1e6:
            break
        s = max(big, key=lambda s: s.image.width * s.image.height)
        s.image = s.image.resize((max(1, s.image.width // 2), max(1, s.image.height // 2)), Image.LANCZOS)
    return out, uvs, visible


# ---- toon look ------------------------------------------------------------------------------------


def toon_color(p: Part, kind: str, shade: tuple[float, float, float] | None, base) -> np.ndarray:
    """Multiplier per vertex: 1 on the lit side, the material's own shade tint on the other."""
    if kind in ("eye", "brow"):
        return np.ones((len(p.pos), 3))
    skin = kind == "face"
    tint = np.array([0.93, 0.80, 0.80] if skin else [0.62, 0.55, 0.66])
    if shade is not None:
        own = np.clip(np.array(shade) / np.maximum(np.array(base[:3]), 0.05), 0, 1)
        if own.max() > 0.02:
            tint = np.clip(own, 0.55 if skin else 0.38, 1)
    n = p.nrm.copy()
    if skin:  # noses and lids of stylised faces shade badly; use the broad head shape instead
        ball = p.pos - (0, 0.02, -0.02)
        ball /= np.maximum(np.linalg.norm(ball, axis=1, keepdims=True), 1e-9)
        n = 0.35 * n + 0.65 * ball
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    lit = _smooth((n @ KEY + 0.12) / 0.30)
    if skin:
        under = _smooth((-p.nrm[:, 1] - 0.45) / 0.3) * _smooth((-0.045 - p.pos[:, 1]) / 0.015)
        lit = np.minimum(lit, 1 - 0.8 * under)
    return tint + (1 - tint) * lit[:, None]


def _average(surface: Surface, uv: np.ndarray) -> np.ndarray:
    """Mean linear colour of the used texels."""
    tint = np.array(surface.color)
    if surface.image is None:
        return tint
    a = np.asarray(surface.image, np.float32) / 255
    x = (np.mod(uv[:, 0], 1) * a.shape[1]).astype(int).clip(0, a.shape[1] - 1)
    y = (np.mod(uv[:, 1], 1) * a.shape[0]).astype(int).clip(0, a.shape[0] - 1)
    c = a[y, x]
    w = c[:, 3:4] + 1e-3
    return (((c[:, :3] ** 2.2) * w).sum(0) / w.sum()) * tint


def outline(node: Node, kind: str) -> Node | None:
    """Inverted hull: a welded copy pushed out along smooth normals, winding reversed, fading at open edges."""
    _, first, ids = np.unique(np.round(node.pos, 5), axis=0, return_index=True, return_inverse=True)
    tri = ids.ravel()[node.tri]
    tri = tri[(tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 2] != tri[:, 0])]
    if not len(tri):
        return None
    pos = node.pos[first]
    n = smooth_normals(pos, tri)
    width = np.full(len(pos), 0.0006 if kind == "face" else 0.0010)
    edges = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
    unique, count = np.unique(edges, axis=0, return_counts=True)
    rings = np.full(len(pos), 3)
    rings[np.unique(unique[count == 1])] = 0
    for r in (1, 2):
        near = (rings[edges] == r - 1).any(1)
        hit = np.unique(edges[near])
        rings[hit] = np.minimum(rings[hit], r)
    if kind == "face":
        width *= rings / 3
    used, tri = np.unique(tri, return_inverse=True)
    pick = first[used]
    return Node(node.name + "_Outline", pos[used] + n[used] * width[used, None], n[used], None, None,
                tri.reshape(-1, 3)[:, ::-1].copy(), -1, {k: v[pick] for k, v in node.targets.items()})


@dataclass
class Baked:
    base: tuple[list[Node], list[Surface]]
    toon: tuple[list[Node], list[Surface]]
    targets: list[str]
    hair: str
    merged: int
    hidden: list[str]


def bake(head: Head, plan: Plan, *, max_texture: int = 2048, texture_budget: float = 12.0, outlines: bool = True) -> Baked:
    merged = merge_overlays(head)
    surface, uvs, visible = surfaces(head, max_texture, texture_budget)
    eyes = gaze(head) if plan.gaze_bones else [{} for _ in head.parts]
    hair, hair_kind = HairRig(head).bake()
    nodes, colored, kinds, found, hidden = [], [], [], set(), []
    names: dict[str, int] = {}
    slots: list[Surface] = []
    for i, p in enumerate(head.parts):
        m = head.model.materials[p.material]
        if not visible[i]:
            hidden.append(m.name)
            continue
        targets = {name: expression(p, head.kinds[i], terms) for name, terms in plan.targets.items()}
        for name, d in {**eyes[i], **hair[i]}.items():
            targets[name] = targets.get(name, 0) + d
        targets = {k: np.where(np.linalg.norm(v, axis=1, keepdims=True) < 2e-5, 0, v) for k, v in targets.items()}
        targets = {k: v for k, v in targets.items() if np.abs(v).max(initial=0) > 1e-4}
        found |= set(targets)
        clean = "".join(c if c.isalnum() else "_" for c in m.name)[:32] or "part"
        names[clean] = names.get(clean, 0) + 1
        label = clean if names[clean] == 1 else f"{clean}_{names[clean]}"
        node = Node(label, p.pos, p.nrm, uvs[i], None, p.tri, len(slots), targets)
        slots.append(surface[i])
        nodes.append(node)
        kinds.append(head.kinds[i])
        light = toon_color(p, head.kinds[i], m.shade, m.color)
        colored.append(Node(label, p.pos, p.nrm, uvs[i], light, p.tri, node.material, targets))
    if not nodes:
        from . import DimaskError
        raise DimaskError("every part of the head is invisible", "check the textures, or --include the right materials")
    toon_slots = list(slots)
    if outlines:
        for node, kind in zip(list(colored), kinds):
            s = slots[node.material]
            if kind in ("eye", "brow") or s.masked:
                continue
            shell = outline(node, kind)
            if shell is None:
                continue
            dark = _average(s, node.uv) * np.array([0.22, 0.14, 0.17] if kind == "face" else [0.20, 0.17, 0.24])
            shell.material = len(toon_slots)
            toon_slots.append(Surface("Outline" + node.name, None, tuple(float(v) for v in dark), double_sided=False))
            colored.append(shell)
    order = [t for t in [*plan.targets, *GAZE, *HAIR] if t in found]
    return Baked((nodes, slots), (colored, toon_slots), list(dict.fromkeys(order)), hair_kind, merged, hidden)
