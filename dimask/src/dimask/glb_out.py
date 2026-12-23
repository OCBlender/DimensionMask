"""GLB writer: one unlit mesh node per part, morph targets, embedded PNG/JPEG textures."""
from __future__ import annotations

import io
import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from . import __version__
from .bake import Node, Surface


def _bleed(image: Image.Image) -> Image.Image:
    """Colour under transparent texels: filtering would otherwise pull a white or black fringe in."""
    solid = image.getchannel("A").point(lambda v: 255 if v > 100 else 0)
    if solid.getextrema()[0] == 255:
        return image
    work = Image.new("RGBA", image.size, (0, 0, 0, 0))
    work.paste(image.convert("RGB"), (0, 0), solid)
    out = work.copy()
    for radius in (2, 6, 18):
        blur = np.asarray(work.filter(ImageFilter.GaussianBlur(radius)), np.float32)
        a = blur[:, :, 3:4]
        fill = np.where(a > 2, blur[:, :, :3] / np.maximum(a, 1) * 255, 0).clip(0, 255).astype(np.uint8)
        have = np.asarray(out.getchannel("A")) > 0
        grown = np.asarray(out).copy()
        new = ~have & (a[:, :, 0] > 2)
        grown[new, :3], grown[new, 3] = fill[new], 255
        out = Image.fromarray(grown)
    result = out.convert("RGB").convert("RGBA")
    result.putalpha(image.getchannel("A"))
    return result


def encode(surface: Surface) -> tuple[bytes, str]:
    buffer = io.BytesIO()
    if surface.masked:
        _bleed(surface.image).save(buffer, "PNG", compress_level=6)
        return buffer.getvalue(), "image/png"
    surface.image.convert("RGB").save(buffer, "JPEG", quality=94, subsampling=0)
    return buffer.getvalue(), "image/jpeg"


def write(path: Path, nodes: list[Node], surfaces: list[Surface], pictures: dict[int, tuple[bytes, str]]) -> dict:
    g: dict = dict(
        asset=dict(version="2.0", generator=f"dimask {__version__}"), scene=0, scenes=[dict(nodes=[])], nodes=[], meshes=[],
        materials=[], images=[], samplers=[dict(magFilter=9729, minFilter=9987, wrapS=10497, wrapT=10497)], textures=[],
        buffers=[], bufferViews=[], accessors=[], extensionsUsed=["KHR_materials_unlit"],
    )
    blob = bytearray()

    def view(data: bytes, target: int | None = None) -> int:
        blob.extend(bytes(-len(blob) % 4))
        g["bufferViews"].append(dict(buffer=0, byteOffset=len(blob), byteLength=len(data), **({"target": target} if target else {})))
        blob.extend(data)
        return len(g["bufferViews"]) - 1

    def floats(a: np.ndarray, bounds: bool = False) -> int:
        a = np.asarray(a, "<f4")
        item = dict(bufferView=view(a.tobytes(), 34962), componentType=5126, count=len(a), type=f"VEC{a.shape[1]}")
        if bounds:
            item.update(min=[float(v) for v in a.min(0)], max=[float(v) for v in a.max(0)])
        g["accessors"].append(item)
        return len(g["accessors"]) - 1

    textures: dict[int, int] = {}
    for i, s in enumerate(surfaces):
        pbr: dict = dict(metallicFactor=0, roughnessFactor=1, baseColorFactor=[*[float(np.clip(c, 0, 1)) for c in s.color], 1.0])
        if s.image is not None:
            if id(s.image) not in textures:
                data, mime = pictures.setdefault(id(s), encode(s))
                g["images"].append(dict(bufferView=view(data), mimeType=mime))
                g["textures"].append(dict(source=len(g["images"]) - 1, sampler=0))
                textures[id(s.image)] = len(g["textures"]) - 1
            pbr["baseColorTexture"] = dict(index=textures[id(s.image)])
        material = dict(name=s.name, doubleSided=s.double_sided, extensions=dict(KHR_materials_unlit={}), pbrMetallicRoughness=pbr)
        if s.masked:
            material.update(alphaMode="MASK", alphaCutoff=round(float(s.cutoff), 3))
        g["materials"].append(material)

    triangles = vertices = 0
    for n in nodes:
        attributes = dict(POSITION=floats(n.pos, True), NORMAL=floats(n.nrm))
        if n.uv is not None:
            attributes["TEXCOORD_0"] = floats(n.uv)
        if n.color is not None:
            # Always RGBA: the app's renderer reads a missing alpha as 0, which cuts masked parts away.
            attributes["COLOR_0"] = floats(np.column_stack([n.color, np.ones(len(n.color))]))
        wide = len(n.pos) > 65535
        indices = np.asarray(n.tri, "<u4" if wide else "<u2").ravel()
        g["accessors"].append(dict(bufferView=view(indices.tobytes(), 34963), componentType=5125 if wide else 5123,
                                   count=len(indices), type="SCALAR"))
        primitive = dict(attributes=attributes, indices=len(g["accessors"]) - 1, material=n.material, mode=4)
        mesh = dict(name=n.name, primitives=[primitive])
        if n.targets:
            primitive["targets"] = [dict(POSITION=floats(d, True)) for d in n.targets.values()]
            mesh.update(weights=[0.0] * len(n.targets), extras=dict(targetNames=list(n.targets)))
        g["meshes"].append(mesh)
        g["nodes"].append(dict(name=n.name, mesh=len(g["meshes"]) - 1))
        g["scenes"][0]["nodes"].append(len(g["nodes"]) - 1)
        triangles += len(n.tri)
        vertices += len(n.pos)
    if not g["images"]:
        for k in ("images", "textures", "samplers"):
            del g[k]
    blob.extend(bytes(-len(blob) % 4))
    g["buffers"] = [dict(byteLength=len(blob))]
    text = json.dumps(g, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    text += b" " * (-len(text) % 4)
    data = struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(blob)) + struct.pack("<II", len(text), 0x4E4F534A) + text
    data += struct.pack("<II", len(blob), 0x004E4942) + bytes(blob)
    path.write_bytes(data)
    return dict(nodes=len(nodes), triangles=triangles, vertices=vertices, bytes=len(data))
