"""Offline preview: a small z-buffer rasteriser that draws a finished pack the way the app shows it."""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from . import gltf_in
from .align import CHIN_Y, EYE_Y

BACKDROP = np.array([52, 56, 66], np.float32) / 255
GUIDE = (90, 200, 255)
CHUNK = 1_000_000  # candidate pixels handled at once


class Scene:
    def __init__(self, glb: Path):
        self.model = gltf_in.load(glb, keep_winding=True)
        self.textures = {}
        for i, m in enumerate(self.model.materials):
            if m.image is not None:
                self.textures[i] = (np.asarray(m.image.convert("RGBA"), np.float32) / 255)
        self.names = sorted(set(self.model.morph_names.values()))

    def posed(self, weights: dict[str, float]):
        for p in self.model.parts:
            pos = p.pos
            for key, d in p.morphs.items():
                w = weights.get(self.model.morph_names[key], 0.0)
                if w:
                    pos = pos + d * w
            yield p, pos

    def draw(self, weights: dict[str, float], yaw: float = 0.0, size: int = 360,
             box=(-0.19, 0.19, -0.22, 0.20), guides: bool = False) -> Image.Image:
        a = np.radians(yaw)
        turn = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        width, height = size, round(size * (box[3] - box[2]) / (box[1] - box[0]))
        scale = np.array([width / (box[1] - box[0]), -height / (box[3] - box[2])])
        origin = np.array([box[0], box[3]])
        depth = np.full(width * height, -np.inf, np.float32)
        color = np.tile(BACKDROP, (width * height, 1))
        for p, pos in self.posed(weights):
            m = self.model.materials[p.material]
            v = pos @ turn.T
            xy = (v[:, :2] - origin) * scale
            t = xy[p.tri]
            e1, e2 = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
            det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
            keep = np.abs(det) > 1e-9
            if not m.double_sided:  # screen y points down, so front faces turn negative
                keep &= det < 0
            lo = np.maximum(np.floor(t.min(1) - 0.5).astype(int), 0)
            hi = np.minimum(np.ceil(t.max(1) - 0.5).astype(int), (width - 1, height - 1))
            extent = np.maximum(hi - lo + 1, 0)
            index = np.flatnonzero(keep & (extent > 0).all(1))
            texture = self.textures.get(p.material)
            pixels = extent[index].prod(1)
            for g in np.split(index, np.flatnonzero(np.diff(np.cumsum(pixels) // CHUNK)) + 1):
                if len(g):
                    count = extent[g].prod(1)
                    f = np.repeat(g, count)
                    step = np.arange(len(f)) - np.repeat(np.cumsum(count) - count, count)
                    x = lo[f, 0] + step % extent[f, 0]
                    y = lo[f, 1] + step // extent[f, 0]
                    rx, ry = x + 0.5 - t[f, 0, 0], y + 0.5 - t[f, 0, 1]
                    b = (rx * e2[f, 1] - ry * e2[f, 0]) / det[f]
                    c = (ry * e1[f, 0] - rx * e1[f, 1]) / det[f]
                    hit = np.flatnonzero((b >= -1e-6) & (c >= -1e-6) & (b + c <= 1 + 1e-6))
                    if not len(hit):
                        continue
                    f, x, y, b, c = f[hit], x[hit], y[hit], b[hit], c[hit]
                    bary = np.stack([1 - b - c, b, c], 1)
                    corner = p.tri[f]
                    z = (v[corner, 2] * bary).sum(1).astype(np.float32)
                    at = y * width + x
                    ahead = z > depth[at]
                    if not ahead.any():
                        continue
                    z, at, corner, bary = z[ahead], at[ahead], corner[ahead], bary[ahead]
                    rgb = np.tile(np.array(m.color[:3]), (len(at), 1))
                    if p.color is not None:
                        rgb = rgb * (p.color[corner] * bary[:, :, None]).sum(1)
                    if texture is not None:
                        uv = np.mod((p.uv[corner] * bary[:, :, None]).sum(1), 1)
                        tx = (uv[:, 0] * texture.shape[1]).astype(int).clip(0, texture.shape[1] - 1)
                        ty = (uv[:, 1] * texture.shape[0]).astype(int).clip(0, texture.shape[0] - 1)
                        texel = texture[ty, tx]
                        rgb = rgb * texel[:, :3] ** 2.2
                        if m.alpha == "MASK":
                            solid = texel[:, 3] >= m.cutoff
                            z, at, rgb = z[solid], at[solid], rgb[solid]
                    order = np.argsort(z, kind="stable")  # nearest fragment last wins
                    z, at, rgb = z[order], at[order], rgb[order]
                    np.maximum.at(depth, at, z)
                    win = z >= depth[at]
                    color[at[win]] = np.clip(rgb[win], 0, 1) ** (1 / 2.2)
        image = Image.fromarray((color.reshape(height, width, 3) * 255).astype(np.uint8))
        if guides:
            pen = ImageDraw.Draw(image)
            for y in (EYE_Y, CHIN_Y):
                row = (y - box[3]) * scale[1]
                pen.line([(0, row), (12, row)], fill=GUIDE, width=2)
                pen.line([(width - 12, row), (width, row)], fill=GUIDE, width=2)
        return image


def crisp(scene: Scene, weights, yaw=0.0, size=360, **k) -> Image.Image:
    big = scene.draw(weights, yaw, size * 2, **k)
    return big.resize((size, big.height // 2), Image.LANCZOS)


def sheet(pack: Path, manifest: dict, look: str = "toon", size: int = 300) -> Image.Image:
    """Contact sheet: four angles of the neutral face, then every kind of motion the pack has."""
    models = manifest["models"]
    scene = Scene(pack / models.get(look, models["base"]))
    have = set(scene.names)
    face = (-0.105, 0.105, -0.115, 0.115)
    shots = [("front", {}, 0, None), ("45 deg", {}, -45, None), ("side", {}, -90, None), ("back", {}, 180, None)]
    presets = manifest.get("presets", {})
    options = [("blink (one eye)", presets.get("blink", {})), ("smile", presets.get("smile", {}))]
    both = {k: 1.0 for k in ("BlinkL", "BlinkR", "eyeBlinkLeft", "eyeBlinkRight") if k in have}
    options.append(("both eyes", both))
    for label, names in (("mouth A", ("A", "jawOpen")), ("mouth O", ("O", "mouthFunnel")), ("mouth U", ("U", "mouthPucker")),
                         ("brows up", ("BrowUpL", "BrowUpR", "browInnerUp", "browOuterUpLeft", "browOuterUpRight")),
                         ("gaze L", ("GazeL", "eyeLookOutLeft", "eyeLookInRight")), ("gaze U", ("GazeU", "eyeLookUpLeft", "eyeLookUpRight"))):
        options.append((label, {n: 1.0 for n in names if n in have}))
    shots += [(label, w, 0, face) for label, w in options if w]
    shots += [(f"hair {n[4:]}", {n: 1.0}, a, None) for n, a in (("HairSwayL", 0), ("HairSwayB", -90)) if n in have]
    columns = 4

    def shoot(shot) -> Image.Image:
        label, w, yaw, box = shot
        tile = crisp(scene, w, yaw, size, guides=box is None and yaw in (0, -90), **({"box": box} if box else {}))
        tile = tile.crop((0, 0, size, min(tile.height, round(size * 1.1))))
        ImageDraw.Draw(tile).text((7, 5), label, fill=(255, 235, 120))
        return tile

    with ThreadPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        tiles = list(pool.map(shoot, shots))
    row = max(t.height for t in tiles)
    out = Image.new("RGB", (columns * size, -(-len(tiles) // columns) * row), tuple(int(v * 255) for v in BACKDROP))
    for i, t in enumerate(tiles):
        out.paste(t, (i % columns * size, i // columns * row))
    return out
