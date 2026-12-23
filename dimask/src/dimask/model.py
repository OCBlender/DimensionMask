"""Format-independent character: what every reader produces and every later step consumes.

Space: metres-ish source units, right-handed, +Y up, the character looks along +Z, so the
character's own left is +X. Readers convert into this space; `align.py` then moves the head into
the app's head space.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from PIL import Image


@dataclass
class Material:
    name: str
    image: Image.Image | None = None
    color: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)  # linear, multiplies the texture
    shade: tuple[float, float, float] | None = None  # linear colour of the unlit side, None = unknown
    alpha: str = "OPAQUE"  # OPAQUE, MASK, BLEND, or AUTO (decide from the texture)
    cutoff: float = 0.5
    double_sided: bool = True


@dataclass
class Part:
    """Triangles of one material. Vertices are private to the part."""

    name: str
    material: int
    pos: np.ndarray
    nrm: np.ndarray
    uv: np.ndarray
    tri: np.ndarray
    joints: np.ndarray  # (N, K) bone indices, -1 = none
    weights: np.ndarray  # (N, K), rows sum to 1 (or 0 when unskinned)
    morphs: dict[str, np.ndarray] = field(default_factory=dict)  # morph id -> (N, 3)
    color: np.ndarray | None = None  # (N, 3) linear vertex colour
    rgba: bool | None = None  # whether the file stored `color` with alpha


@dataclass
class Bone:
    name: str
    parent: int
    pos: np.ndarray


@dataclass
class Model:
    kind: str
    parts: list[Part]
    materials: list[Material]
    bones: list[Bone]
    roles: dict[str, int] = field(default_factory=dict)  # head, neck, leftEye, rightEye, jaw
    morph_names: dict[str, str] = field(default_factory=dict)  # morph id -> readable name
    expressions: dict[str, list[tuple[str, float]]] = field(default_factory=dict)  # VRM presets
    spring: set[int] = field(default_factory=set)  # bones the format marks as swinging
    meta: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def subtree(self, root: int) -> np.ndarray:
        """Boolean mask over bones: root and everything below it."""
        inside = np.zeros(len(self.bones), bool)
        inside[root] = True
        changed = True
        while changed:
            changed = False
            for i, b in enumerate(self.bones):
                if not inside[i] and b.parent >= 0 and inside[b.parent]:
                    inside[i] = changed = True
        return inside

    def bone_weight(self, part: Part, mask: np.ndarray) -> np.ndarray:
        """Per vertex: how much of its skin weight belongs to the bones in `mask`."""
        if not len(self.bones) or part.joints.size == 0:
            return np.zeros(len(part.pos))
        hit = (part.joints >= 0) & mask[np.maximum(part.joints, 0)]
        return (part.weights * hit).sum(1)


def compact(part: Part, keep_tri: np.ndarray) -> Part | None:
    """The part reduced to the selected triangles and the vertices they use."""
    tri = part.tri[keep_tri]
    if not len(tri):
        return None
    used, inverse = np.unique(tri, return_inverse=True)
    return Part(
        part.name, part.material, part.pos[used], part.nrm[used], part.uv[used],
        inverse.reshape(-1, 3), part.joints[used], part.weights[used],
        {k: v[used] for k, v in part.morphs.items() if np.abs(v[used]).max(initial=0) > 1e-7},
        None if part.color is None else part.color[used],
    )


def fix_winding(part: Part) -> None:
    """Makes triangles counter-clockwise as seen from the side the normals point to."""
    a, b, c = (part.pos[part.tri[:, k]] for k in range(3))
    face = np.cross(b - a, c - a)
    vote = (face * part.nrm[part.tri].sum(1)).sum(1)
    if vote.sum() < 0:
        part.tri = part.tri[:, ::-1].copy()


def smooth_normals(pos: np.ndarray, tri: np.ndarray) -> np.ndarray:
    n = np.zeros_like(pos)
    f = np.cross(pos[tri[:, 1]] - pos[tri[:, 0]], pos[tri[:, 2]] - pos[tri[:, 0]])
    for k in range(3):
        np.add.at(n, tri[:, k], f)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
