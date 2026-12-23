"""MikuMikuDance PMX 2.0 / 2.1 reader (geometry, materials, bones, vertex and group morphs)."""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
from PIL import Image

from . import DimaskError
from .model import Bone, Material, Model, Part, compact, fix_winding

METRES = 0.08  # one MMD unit


class _Reader:
    def __init__(self, data: bytes):
        self.b, self.o = data, 0

    def u(self, fmt: str):
        fmt = "<" + fmt
        v = struct.unpack_from(fmt, self.b, self.o)
        self.o += struct.calcsize(fmt)
        return v if len(v) > 1 else v[0]

    def text(self, enc: int) -> str:
        n = self.u("i")
        s = self.b[self.o : self.o + n]
        self.o += n
        return s.decode("utf-16-le" if enc == 0 else "utf-8", "replace")

    def index(self, size: int, vertex: bool = False) -> int:
        return self.u(("BH" if vertex else "bh")[size - 1] if size < 4 else "i")


def _axis(v: np.ndarray) -> np.ndarray:
    """MMD is left-handed and faces -Z; mirroring Z gives right-handed, facing +Z."""
    return np.asarray(v, float) * (1, 1, -1)


def _texture(folder: Path, name: str) -> Path | None:
    """Texture path as written on Windows, matched without regard to case."""
    here = folder
    for piece in name.replace("\\", "/").split("/"):
        if piece in ("", "."):
            continue
        if piece == "..":
            return None
        if not here.is_dir():
            return None
        exact = here / piece
        here = exact if exact.exists() else next((p for p in here.iterdir() if p.name.lower() == piece.lower()), exact)
    return here if here.is_file() else None


def load(path: Path) -> Model:
    try:
        return _load(path)
    except (struct.error, IndexError) as e:
        raise DimaskError(f"the PMX file is damaged or truncated: {e}") from e


def _load(path: Path) -> Model:
    r = _Reader(path.read_bytes())
    if r.b[:4] != b"PMX ":
        raise DimaskError("not a PMX file", "old .pmd models must be saved as .pmx in PMXEditor first")
    r.o = 4
    r.u("f")
    g = [r.u("B") for _ in range(r.u("B"))]
    enc, extra, vsz, tsz, msz, bsz, mosz, rsz = g[:8]
    title = r.text(enc)
    r.text(enc)
    comment = r.text(enc)
    r.text(enc)

    n = r.u("i")
    pos, nrm, uv = np.zeros((n, 3)), np.zeros((n, 3)), np.zeros((n, 2))
    joints, weights = np.full((n, 4), -1), np.zeros((n, 4))
    for i in range(n):
        v = r.u("8f")
        pos[i], nrm[i], uv[i] = v[:3], v[3:6], v[6:8]
        r.o += 16 * extra
        kind = r.u("B")
        if kind == 0:
            joints[i, 0], weights[i, 0] = r.index(bsz), 1
        elif kind in (1, 3):
            joints[i, 0], joints[i, 1] = r.index(bsz), r.index(bsz)
            w = r.u("f")
            weights[i, :2] = w, 1 - w
            r.o += 36 if kind == 3 else 0
        elif kind in (2, 4):
            joints[i] = [r.index(bsz) for _ in range(4)]
            weights[i] = r.u("4f")
        else:
            raise DimaskError(f"unknown vertex weight type {kind}")
        r.o += 4
    count = r.u("i")
    size = {1: np.uint8, 2: np.uint16, 4: np.int32}[vsz]
    faces = np.frombuffer(r.b, size, count, r.o).astype(np.int64).reshape(-1, 3)
    r.o += count * vsz
    files = [r.text(enc) for _ in range(r.u("i"))]

    warnings: list[str] = []
    images: dict[int, Image.Image | None] = {}

    def picture(i: int) -> Image.Image | None:
        if i < 0 or i >= len(files):
            return None
        if i not in images:
            images[i] = None
            found = _texture(path.parent, files[i])
            if found is None:
                warnings.append(f"texture not found: {files[i]}")
            else:
                try:
                    im = Image.open(found)
                    im.load()
                    images[i] = im
                except Exception as e:  # a broken texture should not stop the import
                    warnings.append(f"texture {files[i]} cannot be read: {e}")
        return images[i]

    materials, ranges, start = [], [], 0
    for _ in range(r.u("i")):
        name = r.text(enc)
        r.text(enc)
        diffuse = r.u("4f")
        r.o += 16
        ambient = r.u("3f")
        flags = r.u("B")
        r.o += 20
        texture = r.index(tsz)
        r.index(tsz)
        r.o += 1
        if r.u("B"):
            r.o += 1
        else:
            r.index(tsz)
        r.text(enc)
        used = r.u("i")
        image = picture(texture)
        # MMD shows min(1, diffuse * light + ambient) * texture; its default light makes that ~1.
        tint = [min(1.0, 0.6 * d + a) for d, a in zip(diffuse[:3], ambient)]
        color = tuple((1.0 if image is not None and t > 0.85 else t ** 2.2) for t in tint)
        materials.append(Material(name, image, (*color, diffuse[3]), None, "AUTO", 0.5, bool(flags & 1)))
        ranges.append((start // 3, (start + used) // 3))
        start += used

    bones = []
    for _ in range(r.u("i")):
        name = r.text(enc)
        r.text(enc)
        p = r.u("3f")
        up = r.index(bsz)
        r.o += 4
        flags = r.u("H")
        if flags & 0x0001:
            r.index(bsz)
        else:
            r.o += 12
        if flags & 0x0300:
            r.index(bsz)
            r.o += 4
        r.o += 12 if flags & 0x0400 else 0
        r.o += 24 if flags & 0x0800 else 0
        r.o += 4 if flags & 0x2000 else 0
        if flags & 0x0020:
            r.index(bsz)
            r.o += 8
            for _ in range(r.u("i")):
                r.index(bsz)
                if r.u("B"):
                    r.o += 24
        bones.append(Bone(name, up, _axis(np.array(p)) * METRES))

    vertex_morphs: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    groups: dict[int, list[tuple[int, float]]] = {}
    morph_names: dict[int, str] = {}
    entry = {3: 16 + vsz, 4: 16 + vsz, 5: 16 + vsz, 6: 16 + vsz, 7: 16 + vsz, 2: 28 + bsz, 8: 113 + msz, 10: 25 + rsz}
    for m in range(r.u("i")):
        morph_names[m] = r.text(enc)
        r.text(enc)
        r.o += 1
        kind, count = r.u("B"), r.u("i")
        if kind == 1:
            rows = np.frombuffer(r.b, np.dtype([("v", {1: "u1", 2: "<u2", 4: "<i4"}[vsz]), ("d", "<f4", 3)]), count, r.o)
            r.o += count * (vsz + 12)
            vertex_morphs[m] = rows["v"].astype(np.int64), rows["d"].astype(float)
        elif kind in (0, 9):
            groups[m] = [(r.index(mosz), r.u("f")) for _ in range(count)]
        else:
            r.o += count * entry[kind]

    pos, nrm = _axis(pos) * METRES, _axis(nrm)
    weights /= np.maximum(weights.sum(1, keepdims=True), 1e-9)
    deltas = {}
    for m, (at, d) in vertex_morphs.items():
        full = np.zeros((n, 3))
        np.add.at(full, at, _axis(d) * METRES)
        deltas[m] = full
    for m, members in groups.items():
        full = sum((deltas[k] * w for k, w in members if k in vertex_morphs), np.zeros((n, 3)))
        if np.abs(full).max(initial=0) > 1e-7:
            deltas[m] = full

    whole = Part("", 0, pos, nrm, uv, faces, joints, weights, {f"m:{m}": d for m, d in deltas.items()})
    model = Model("pmx", [], materials, bones, morph_names={f"m:{m}": morph_names[m] for m in deltas}, warnings=warnings)
    for i, (a, b) in enumerate(ranges):
        if materials[i].color[3] < 0.02:
            continue
        pick = np.zeros(len(faces), bool)
        pick[a:b] = True
        part = compact(whole, pick)
        if part is None:
            continue
        part.name, part.material = materials[i].name, i
        fix_winding(part)
        model.parts.append(part)
    from .gltf_in import guess_roles

    model.roles = guess_roles([b.name for b in bones])
    model.meta = {"title": title, "comment": comment.strip()[:600]}
    return model
