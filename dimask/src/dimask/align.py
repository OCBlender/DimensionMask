"""Cuts the head out of a character and moves it into the app's head space.

Head space (what the app's tracker poses): metres, +Y up, +Z out of the face, origin inside the
head. A pack must put these landmarks where the app expects them, because face registration, the
neck occluder and the preview placement are all built on them:
    eye line y = EYE_Y, nose tip z = NOSE_Z, eye line to chin = EYE_TO_CHIN.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from . import DimaskError
from .channels import Plan
from .model import Model, Part, compact

EYE_Y, NOSE_Z, EYE_TO_CHIN = 0.0230, 0.0796, 0.0982
CHIN_Y = EYE_Y - EYE_TO_CHIN
MIN_FACE_WIDTH = 0.150  # narrower than this and the real face shows at the sides

_HAIR = re.compile(r"hair|kami|bang|ahoge|髪|髮|毛|鬓|刘海|(^|[^a-z])tail|发(?!饰|卡|带|夹|光)", re.I)
_BROW = re.compile(r"brow|眉|mayu", re.I)
_EYE = re.compile(r"eye|iris|pupil|目|瞳|眼|睫|lash|matsuge|hitomi|二重", re.I)


@dataclass
class Head:
    model: Model
    parts: list[Part]
    kinds: list[str]  # face, skin, eye, brow, hair, other
    root: int  # head bone, -1 when the file has none
    scale: float = 1.0
    shift: np.ndarray = field(default_factory=lambda: np.zeros(3))
    report: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def delta(part: Part, terms) -> np.ndarray:
    """Morph displacement of a part for a list of channel terms, ignoring regions."""
    out = np.zeros_like(part.pos)
    for t in terms:
        if t.morph in part.morphs:
            out += part.morphs[t.morph] * t.weight
    return out


def _matches(words: list[str], *names: str) -> bool:
    return any(w.lower() in n.lower() for w in words for n in names)


def _select(model: Model, include: list[str], exclude: list[str]) -> tuple[list[Part], int]:
    root = model.roles.get("head", -1)
    inside = model.subtree(root) if root >= 0 else None
    parts = []
    for p in model.parts:
        name = model.materials[p.material].name
        if exclude and _matches(exclude, p.name, name):
            continue
        if inside is None or (include and _matches(include, p.name, name)):
            keep = np.ones(len(p.tri), bool)
        else:
            keep = (model.bone_weight(p, inside)[p.tri] >= 0.5).all(1)
        cut = compact(p, keep) if keep.any() else None
        # Shapes a character keeps folded into a point until an expression opens them.
        if cut is not None and np.ptp(cut.pos, axis=0).max() > 1e-4:
            parts.append(cut)
    if not parts:
        raise DimaskError("nothing is attached to the head bone" if root >= 0 else "no geometry left after the filters",
                          "check `dimask inspect`; use --include to force parts in by material name")
    return parts, root


def _kinds(model: Model, parts: list[Part], plan: Plan) -> list[str]:
    spring = np.zeros(len(model.bones), bool)
    spring[list(model.spring)] = True
    moved = []
    kinds = []
    terms = [t for ts in plan.targets.values() for t in ts] + plan.blink
    for p in parts:
        name = f"{p.name.split('#')[0] if len(p.name) < 40 else ''} {model.materials[p.material].name}"
        material = model.materials[p.material].name
        d = delta(p, terms)
        moved.append(int((np.abs(d).max(1) > 1e-6).sum()))
        if _BROW.search(material):
            kinds.append("brow")
        elif _HAIR.search(material) or (not moved[-1] and _HAIR.search(name)):
            kinds.append("hair")
        elif model.bone_weight(p, spring).mean() > 0.5:
            kinds.append("hair")
        elif _EYE.search(material):
            kinds.append("eye")
        else:
            kinds.append("other")
    # The face is the largest surface that expressions deform (or simply the largest non-hair one).
    size = [np.linalg.norm(np.cross(*(p.pos[p.tri[:, k]] - p.pos[p.tri[:, 0]] for k in (1, 2))), axis=1).sum() for p in parts]
    pool = [i for i, k in enumerate(kinds) if k == "other" and moved[i]] or [i for i, k in enumerate(kinds) if k == "other"]
    pool = pool or list(range(len(parts)))
    kinds[max(pool, key=lambda i: size[i])] = "face"
    return kinds


def _eyes(model: Model, parts: list[Part], kinds: list[str], plan: Plan) -> tuple[np.ndarray, str] | None:
    """Points on the two eyes, from the most to the least direct evidence."""
    if {"leftEye", "rightEye"} <= set(model.roles):
        mask = model.subtree(model.roles["leftEye"]) | model.subtree(model.roles["rightEye"])
        pts = [p.pos[model.bone_weight(p, mask) > 0.5] for p in parts]
        pts = np.concatenate([p for p in pts if len(p)] or [np.zeros((0, 3))])
        if len(pts) > 5:
            return pts, "eye bones"
    if plan.blink:
        pts = []
        for p, k in zip(parts, kinds):
            d = delta(p, plan.blink)
            size = np.abs(d).max(1)
            if k in ("face", "eye", "other") and size.max(initial=0) > 1e-5:
                hit = size > size.max() * 0.35
                pts += [p.pos[hit], p.pos[hit] + d[hit]]
        if pts:
            return np.concatenate(pts), "blink morph"
    pts = [p.pos for p, k in zip(parts, kinds) if k == "eye"]
    return (np.concatenate(pts), "eye materials") if pts else None


def _measure(parts, kinds, eyes: np.ndarray, eye_y: float | None):
    y = eye_y if eye_y is not None else float((eyes[:, 1].min() + eyes[:, 1].max()) / 2)
    half = float(np.abs(eyes[:, 0] - np.median(eyes[:, 0])).mean())
    face = np.concatenate([p.pos for p, k in zip(parts, kinds) if k == "face"])
    middle = face[np.abs(face[:, 0]) < 0.35 * half]
    nose = middle[(middle[:, 1] < y) & (middle[:, 1] > y - 2.2 * half)]
    if not len(nose):
        return None
    nose_z = float(nose[:, 2].max())
    low = middle[(middle[:, 1] < y - 1.2 * half) & (middle[:, 2] > nose_z - 1.4 * half)]
    if not len(low):
        return None
    row = face[np.abs(face[:, 1] - y) < 0.4 * half]
    return y, half, nose_z, float(low[:, 1].min()), float(np.ptp(row[:, 0])) if len(row) else 0.0


def extract(model: Model, plan: Plan, *, include=(), exclude=(), yaw: float | None = None, size: float = 1.0,
            offset=(0.0, 0.0, 0.0), eye_y: float | None = None, chin_y: float | None = None, keep_neck: bool = False) -> Head:
    parts, root = _select(model, list(include), list(exclude))
    kinds = _kinds(model, parts, plan)
    head = Head(model, parts, kinds, root)
    head.warnings += model.warnings
    if root < 0:
        head.warnings.append("no head bone found: the whole file is used as the head")
    found = _eyes(model, parts, kinds, plan)
    if found is None and eye_y is None:
        raise DimaskError("cannot tell where the eyes are", "pass --eye-y and --chin-y (heights in the file's own units)")
    eyes, how = found if found else (np.concatenate([p.pos for p in parts]), "--eye-y")

    turn = yaw
    if turn is None:
        everything = np.concatenate([p.pos for p in parts])
        middle = (everything[:, 2].min() + everything[:, 2].max()) / 2
        back = model.kind == "gltf" and found is not None and eyes[:, 2].mean() < middle
        turn = 180.0 if back else 0.0
    if turn:
        a = np.radians(turn)
        r = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        for p in parts:
            p.pos, p.nrm = p.pos @ r.T, p.nrm @ r.T
            p.morphs = {k: v @ r.T for k, v in p.morphs.items()}
        for b in model.bones:
            b.pos = r @ b.pos
        eyes = eyes @ r.T

    # Characters are rarely modelled exactly on x = 0.
    centre = float((eyes[:, 0].min() + eyes[:, 0].max()) / 2)
    for p in parts:
        p.pos = p.pos - (centre, 0, 0)
    eyes = eyes - (centre, 0, 0)
    m = _measure(parts, kinds, eyes, eye_y)
    if m is None:
        raise DimaskError("cannot find the nose and chin on the face", "pass --eye-y and --chin-y, or --yaw 180 if the character looks backwards")
    y, half, nose_z, chin, width = m
    if chin_y is not None:
        chin = chin_y
    if not y - chin > 1e-6:
        raise DimaskError("the chin is not below the eyes", "check --eye-y / --chin-y")
    scale = EYE_TO_CHIN / (y - chin)
    if width and width * scale < MIN_FACE_WIDTH:
        wider = min(MIN_FACE_WIDTH / (width * scale), 1.12)
        head.warnings.append(f"narrow face: enlarged by {wider:.2f} so that it covers a real one")
        scale *= wider
    scale *= size
    shift = np.array([-centre * scale, EYE_Y - y * scale, NOSE_Z - nose_z * scale]) + np.array(offset, float)
    for p in parts:
        p.pos = p.pos * scale + (shift + (centre * scale, 0, 0))
        p.morphs = {k: v * scale for k, v in p.morphs.items()}
    for b in model.bones:
        b.pos = b.pos * scale + shift
    head.scale, head.shift = scale, shift

    if not keep_neck and root >= 0:
        _trim(head)
    everything = np.concatenate([p.pos for p in head.parts])
    lo, hi = everything.min(0), everything.max(0)
    head.report = {
        "scale": round(scale, 5), "turned_deg": round(float(turn), 1), "eyes_from": how,
        "eye_half_distance_mm": round(half * scale * 1000, 1), "face_width_mm": round(width * scale * 1000, 1),
        "size_mm": [round(float(v) * 1000) for v in hi - lo],
        "bounds_mm": [[round(float(v) * 1000) for v in lo], [round(float(v) * 1000) for v in hi]],
    }
    if (hi - lo).max() > 0.9:
        head.warnings.append("the head is larger than 90 cm in one direction; --exclude large accessories if they get in the way")
    return head


def _trim(head: Head) -> None:
    """Removes neck skin and other rigid leftovers: the real neck is visible in the app."""
    parts, kinds = [], []
    for p, k in zip(head.parts, head.kinds):
        keep = np.ones(len(p.tri), bool)
        if k in ("face", "eye", "brow", "other"):
            keep &= ~(p.pos[p.tri][:, :, 1].max(1) < CHIN_Y - 0.003)
        if k == "other" and not p.morphs:
            low, back = p.pos[p.tri][:, :, 1].min(1) < -0.027, p.pos[p.tri][:, :, 2].max(1) < 0.0
            skin = np.abs(p.pos[p.tri][:, :, 0]).max(1) < 0.085
            touches_neck = p.pos[:, 1].min() < -0.045 and np.ptp(p.pos[:, 1]) > 0.08
            if touches_neck:
                keep &= ~(low & back & skin)
        cut = compact(p, keep)
        if cut is not None:
            parts.append(cut)
            kinds.append(k)
    head.parts, head.kinds = parts, kinds
