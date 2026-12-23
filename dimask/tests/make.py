"""Synthetic characters for the tests: everything is generated here, no third-party model is needed."""
from __future__ import annotations

import io
import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image

BONES = [("hips", -1, (0, 0.9, 0)), ("neck", 0, (0, 1.28, 0)), ("head", 1, (0, 1.34, 0)), ("eye_L", 2, (0.03, 1.45, 0.05)),
         ("eye_R", 2, (-0.03, 1.45, 0.05)), ("hair_root", 2, (0, 1.5, -0.05)), ("hair_tip", 5, (0, 1.2, -0.12))]
EYE_Y, CHIN_Y = 1.45, 1.33


def ball(centre, radii, n=24, m=16):
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, n), np.linspace(0, np.pi, m), indexing="ij")
    p = np.stack([np.sin(v) * np.sin(u), np.cos(v), np.sin(v) * np.cos(u)], -1).reshape(-1, 3)
    tri = []
    for i in range(n - 1):
        for j in range(m - 1):
            a, b = i * m + j, (i + 1) * m + j
            tri += [(a, a + 1, b), (b, a + 1, b + 1)]
    uv = np.stack([u / (2 * np.pi), v / np.pi], -1).reshape(-1, 2)
    normal = p / np.array(radii)
    return p * radii + centre, normal / np.linalg.norm(normal, axis=1, keepdims=True), uv, np.array(tri)


def _near(p, x, y, r=0.02):
    return np.exp(-((p[:, 0] - x) ** 2 + (p[:, 1] - y) ** 2) / (2 * (r / 2) ** 2)) * (p[:, 2] > 0.02)


def _move(p, amount, direction):
    return amount[:, None] * np.array(direction, float)


def character(arkit: bool = False):
    """[(name, material, pos, nrm, uv, tri, bone per vertex, {morph: delta})]"""
    face = ball((0, 1.43, 0), (0.075, 0.10, 0.075), 48, 40)
    p = face[0]
    p[:, 2] += 0.012 * _near(p, 0, 1.415, 0.016)
    left, right = _near(p, 0.03, 1.458), _near(p, -0.03, 1.458)
    lip = _near(p, 0, 1.365, 0.03)
    corner_l, corner_r = _near(p, 0.02, 1.37), _near(p, -0.02, 1.37)
    if arkit:
        morphs = {
            "eyeBlinkLeft": _move(p, left, (0, -0.012, 0)), "eyeBlinkRight": _move(p, right, (0, -0.012, 0)),
            "jawOpen": _move(p, lip, (0, -0.02, 0)), "mouthSmileLeft": _move(p, corner_l, (0.004, 0.006, 0)),
            "mouthSmileRight": _move(p, corner_r, (-0.004, 0.006, 0)), "mouthFunnel": _move(p, lip, (0, 0, 0.006)),
            "mouthPucker": _move(p, lip, (0, 0, 0.009)), "browInnerUp": _move(p, _near(p, 0, 1.49), (0, 0.006, 0)),
            "eyeWideLeft": _move(p, left, (0, 0.004, 0)), "eyeWideRight": _move(p, right, (0, 0.004, 0)),
            "browDownLeft": _move(p, _near(p, 0.03, 1.49), (0, -0.006, 0)), "browDownRight": _move(p, _near(p, -0.03, 1.49), (0, -0.006, 0)),
        }
    else:
        morphs = {
            "Blink_L": _move(p, left, (0, -0.012, 0)), "Blink_R": _move(p, right, (0, -0.012, 0)),
            "あ": _move(p, lip, (0, -0.02, 0)), "う": _move(p, lip, (0, 0, 0.006)), "お": _move(p, lip, (0, -0.01, 0.004)),
            "口角上げ": _move(p, corner_l + corner_r, (0, 0.006, 0)),
        }
    out = [("Face", "Skin", *face, 2, morphs)]
    for side, x, bone in (("L", 0.03, 3), ("R", -0.03, 4)):
        out.append((f"Eye{side}", "EyeIris", *ball((x, EYE_Y, 0.052), (0.014, 0.014, 0.012), 16, 12), bone, {}))
    hair = ball((0, 1.44, -0.02), (0.095, 0.115, 0.085), 32, 24)
    hair = (*hair[:3], hair[3][(hair[0][hair[3]][:, :, 2] < 0.03).all(1)])
    out.append(("Hair", "HairFront", *hair, 5, {}))
    out.append(("Tail", "HairBack", *ball((0, 1.22, -0.10), (0.05, 0.16, 0.02), 24, 24), 6, {}))
    out.append(("Body", "Cloth", *ball((0, 1.0, 0), (0.18, 0.3, 0.1)), 0, {}))
    return out


COLOURS = {"Skin": (250, 220, 200), "EyeIris": (60, 90, 200), "HairFront": (200, 80, 90), "HairBack": (200, 80, 90), "Cloth": (40, 160, 60)}


def _png(rgb) -> bytes:
    b = io.BytesIO()
    Image.new("RGB", (32, 32), rgb).save(b, "PNG")
    return b.getvalue()


def glb(path: Path, kind: str = "vrm1", *, arkit: bool = False, turn: bool = False, bones: bool = True) -> Path:
    """kind: vrm0, vrm1 or gltf. VRM 0.x files store the character looking along -Z, as real ones do."""
    flip = np.array([-1, 1, -1]) if kind == "vrm0" or turn else np.array([1, 1, 1])
    blob = bytearray()
    g: dict = dict(asset=dict(version="2.0"), scene=0, nodes=[], meshes=[], materials=[], images=[], textures=[], bufferViews=[], accessors=[])

    def view(data: bytes) -> int:
        blob.extend(bytes(-len(blob) % 4))
        g["bufferViews"].append(dict(buffer=0, byteOffset=len(blob), byteLength=len(data)))
        blob.extend(data)
        return len(g["bufferViews"]) - 1

    def accessor(a, dtype, code, shape) -> int:
        a = np.asarray(a, dtype)
        g["accessors"].append(dict(bufferView=view(a.tobytes()), componentType=code, count=len(a), type=shape))
        return len(g["accessors"]) - 1

    for i, (name, parent, pos) in enumerate(BONES):
        origin = np.array(BONES[parent][2]) if parent >= 0 else np.zeros(3)
        g["nodes"].append(dict(name=name if bones else f"n{i}", translation=[float(v) for v in (np.array(pos) - origin) * flip],
                               children=[k for k, b in enumerate(BONES) if b[1] == i]))
        if not g["nodes"][-1]["children"]:
            del g["nodes"][-1]["children"]
    inverse = np.stack([np.eye(4) for _ in BONES])
    for m, b in zip(inverse, BONES):
        m[:3, 3] = -np.array(b[2]) * flip
    if bones:
        g["skins"] = [dict(joints=list(range(len(BONES))), inverseBindMatrices=accessor(inverse.transpose(0, 2, 1).reshape(-1, 16), "<f4", 5126, "MAT4"))]
    for i, (name, rgb) in enumerate(COLOURS.items()):
        g["images"].append(dict(bufferView=view(_png(rgb)), mimeType="image/png"))
        g["textures"].append(dict(source=i))
        g["materials"].append(dict(name=name, pbrMetallicRoughness=dict(baseColorTexture=dict(index=i))))
    where = {}
    for name, material, pos, nrm, uv, tri, bone, morphs in character(arkit):
        prim = dict(
            attributes=dict(POSITION=accessor(pos * flip, "<f4", 5126, "VEC3"), NORMAL=accessor(nrm * flip, "<f4", 5126, "VEC3"),
                            TEXCOORD_0=accessor(uv, "<f4", 5126, "VEC2")),
            indices=accessor(tri.reshape(-1, 1), "<u4", 5125, "SCALAR"), material=list(COLOURS).index(material),
        )
        if bones:
            prim["attributes"]["JOINTS_0"] = accessor(np.tile([bone, 0, 0, 0], (len(pos), 1)), "<u2", 5123, "VEC4")
            prim["attributes"]["WEIGHTS_0"] = accessor(np.tile([1, 0, 0, 0], (len(pos), 1)), "<f4", 5126, "VEC4")
        mesh = dict(name=name, primitives=[prim])
        if morphs:
            prim["targets"] = [dict(POSITION=accessor(d * flip, "<f4", 5126, "VEC3")) for d in morphs.values()]
            mesh["extras"] = dict(targetNames=list(morphs))
            where = {m: (len(g["meshes"]), k, len(g["nodes"])) for k, m in enumerate(morphs)}
        g["nodes"].append(dict(name=name, mesh=len(g["meshes"]), **(dict(skin=0) if bones else {})))
        g["meshes"].append(mesh)
    g["scenes"] = [dict(nodes=[0, *range(len(BONES), len(g["nodes"]))])]
    human = {"hips": 0, "neck": 1, "head": 2, "leftEye": 3, "rightEye": 4}
    names = {"aa": "あ", "ou": "う", "oh": "お", "blinkLeft": "Blink_L", "blinkRight": "Blink_R"}
    if kind == "vrm1":
        g["extensions"] = {
            "VRMC_vrm": dict(specVersion="1.0", meta=dict(name="Sample", authors=["dimask tests"], licenseUrl="https://example.org/licence"),
                             humanoid=dict(humanBones={k: dict(node=v) for k, v in human.items()}),
                             expressions=dict(preset={e: dict(morphTargetBinds=[dict(node=where[m][2], index=where[m][1], weight=1)]) for e, m in names.items()})),
            "VRMC_springBone": dict(springs=[dict(joints=[dict(node=5), dict(node=6)])]),
        }
    elif kind == "vrm0":
        preset = {"aa": "a", "ou": "u", "oh": "o", "blinkLeft": "blink_l", "blinkRight": "blink_r"}
        g["extensions"] = dict(VRM=dict(
            meta=dict(title="Sample", author="dimask tests", licenseName="CC0"),
            humanoid=dict(humanBones=[dict(bone=k, node=v) for k, v in human.items()]),
            blendShapeMaster=dict(blendShapeGroups=[dict(name=e, presetName=preset[e], binds=[dict(mesh=where[m][0], index=where[m][1], weight=100)]) for e, m in names.items()]),
            secondaryAnimation=dict(boneGroups=[dict(bones=[5])]),
        ))
    g["buffers"] = [dict(byteLength=len(blob))]
    text = json.dumps(g).encode()
    text += b" " * (-len(text) % 4)
    blob.extend(bytes(-len(blob) % 4))
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(blob)) + struct.pack("<II", len(text), 0x4E4F534A) + text
                     + struct.pack("<II", len(blob), 0x004E4942) + bytes(blob))
    return path


def pmx(path: Path) -> Path:
    """A minimal PMX 2.0 file: left-handed, 0.08 m per unit, Japanese bone and morph names."""
    names = {"hips": "センター", "neck": "首", "head": "頭", "eye_L": "左目", "eye_R": "右目", "hair_root": "髪1", "hair_tip": "髪2"}
    morph_names = {"Blink_L": "ウィンク", "Blink_R": "ウィンク右"}
    unit, mirror = 1 / 0.08, np.array([1, 1, -1])
    text = lambda s: struct.pack("<i", len(s.encode("utf-16-le"))) + s.encode("utf-16-le")  # noqa: E731
    out = bytearray(b"PMX " + struct.pack("<f", 2.0) + bytes([8, 0, 0, 4, 4, 4, 4, 4, 4]))
    out += text("サンプル") + text("Sample") + text("") + text("")
    parts = character()
    vertices, faces, materials, morphs, base = bytearray(), [], bytearray(), {}, 0
    for i, (name, material, pos, nrm, uv, tri, bone, part_morphs) in enumerate(parts):
        for p, n, t in zip(pos * mirror * unit, nrm * mirror, uv):
            vertices += struct.pack("<8f", *p, *n, *t) + bytes([0]) + struct.pack("<i", bone) + struct.pack("<f", 1.0)
        faces.append(tri[:, ::-1].reshape(-1) + base)
        materials += text(material) + text(material) + struct.pack("<4f3ff3f", 1, 1, 1, 1, 0, 0, 0, 5, 0.5, 0.5, 0.5) + bytes([0])
        materials += struct.pack("<4ff", 0, 0, 0, 1, 1) + struct.pack("<ii", list(COLOURS).index(material), -1) + bytes([0, 1, 0]) + text("") + struct.pack("<i", tri.size)
        for m, d in part_morphs.items():
            hit = np.flatnonzero(np.abs(d).max(1) > 1e-6)
            morphs[morph_names.get(m, m)] = [(base + k, d[k] * mirror * unit) for k in hit]
        base += len(pos)
    out += struct.pack("<i", base) + vertices
    index = np.concatenate(faces).astype("<i4")
    out += struct.pack("<i", len(index)) + index.tobytes()
    out += struct.pack("<i", len(COLOURS)) + b"".join(text(f"tex\\{n}.png") for n in COLOURS)
    (path.parent / "tex").mkdir(exist_ok=True)
    for n, rgb in COLOURS.items():
        (path.parent / "tex" / f"{n}.png").write_bytes(_png(rgb))
    out += struct.pack("<i", len(parts)) + materials
    out += struct.pack("<i", len(BONES))
    for name, parent, pos in BONES:
        out += text(names[name]) + text(name) + struct.pack("<3f", *(np.array(pos) * mirror * unit)) + struct.pack("<ii", parent, 0) + struct.pack("<H", 0) + struct.pack("<3f", 0, 0, 0)
    out += struct.pack("<i", len(morphs))
    for m, moves in morphs.items():
        out += text(m) + text(m) + bytes([1, 1]) + struct.pack("<i", len(moves)) + b"".join(struct.pack("<i3f", k, *d) for k, d in moves)
    out += struct.pack("<i", 0) * 3
    path.write_bytes(out)
    return path
