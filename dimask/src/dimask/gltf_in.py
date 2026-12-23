"""glTF 2.0 / GLB / VRM 0.x / VRM 1.0 reader."""
from __future__ import annotations

import base64
import io
import json
import re
import struct
from pathlib import Path
from urllib.parse import unquote

import numpy as np
from PIL import Image

from . import DimaskError
from .model import Bone, Material, Model, Part, fix_winding, smooth_normals

_TYPES = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}
_COMPRESSED = {"KHR_draco_mesh_compression", "EXT_meshopt_compression"}

# VRM 0.x preset names -> VRM 1.0 names, which the rest of the tool uses.
_PRESET0 = {
    "a": "aa", "i": "ih", "u": "ou", "e": "ee", "o": "oh", "blink": "blink", "blink_l": "blinkLeft",
    "blink_r": "blinkRight", "joy": "happy", "angry": "angry", "sorrow": "sad", "fun": "relaxed",
    "lookup": "lookUp", "lookdown": "lookDown", "lookleft": "lookLeft", "lookright": "lookRight",
}


class _File:
    def __init__(self, path: Path):
        data = path.read_bytes()
        self.dir = path.parent
        self.bin = b""
        if data[:4] == b"glTF":
            version, _ = struct.unpack_from("<II", data, 4)
            if version != 2:
                raise DimaskError(f"glTF {version} is not supported", "re-export as glTF 2.0")
            offset = 12
            self.json = None
            while offset + 8 <= len(data):
                size, kind = struct.unpack_from("<II", data, offset)
                chunk = data[offset + 8 : offset + 8 + size]
                if kind == 0x4E4F534A:
                    self.json = json.loads(chunk)
                elif kind == 0x004E4942:
                    self.bin = chunk
                offset += 8 + size
            if self.json is None:
                raise DimaskError("the file has no glTF JSON chunk", "the download may be incomplete")
        else:
            try:
                self.json = json.loads(data)
            except ValueError as e:
                raise DimaskError("not a glTF / GLB / VRM file", "check the file; FBX and .blend need a VRM or GLB export first") from e
        used = _COMPRESSED & set(self.json.get("extensionsRequired", []) + self.json.get("extensionsUsed", []))
        if used:
            raise DimaskError(f"compressed geometry ({', '.join(sorted(used))}) is not supported",
                              "re-export without mesh compression, e.g. `npx @gltf-transform/cli copy in.glb out.glb`")
        self._buffers: dict[int, bytes] = {}

    def _uri(self, uri: str) -> bytes:
        if uri.startswith("data:"):
            return base64.b64decode(uri.split(",", 1)[1])
        target = (self.dir / unquote(uri)).resolve()
        if not target.is_relative_to(self.dir.resolve()):
            raise DimaskError(f"the file refers to {uri}, outside its own folder", "keep the .gltf and its files together")
        if not target.is_file():
            raise DimaskError(f"missing file {uri}", "keep the .gltf and its files together, or export a .glb")
        return target.read_bytes()

    def buffer(self, i: int) -> bytes:
        if i not in self._buffers:
            b = self.json["buffers"][i]
            self._buffers[i] = self._uri(b["uri"]) if "uri" in b else self.bin
        return self._buffers[i]

    def view(self, i: int) -> bytes:
        v = self.json["bufferViews"][i]
        start = v.get("byteOffset", 0)
        return self.buffer(v["buffer"])[start : start + v["byteLength"]]

    def _read(self, view: int, offset: int, count: int, width: int, dtype) -> np.ndarray:
        raw = self.view(view)
        size = width * np.dtype(dtype).itemsize
        stride = self.json["bufferViews"][view].get("byteStride") or size
        if stride == size:
            return np.frombuffer(raw, dtype, count * width, offset).reshape(count, width)
        rows = np.arange(count)[:, None] * stride + np.arange(size)[None] + offset
        return np.frombuffer(raw, np.uint8)[rows].copy().view(dtype).reshape(count, width)

    def accessor(self, i: int) -> np.ndarray:
        a = self.json["accessors"][i]
        width, dtype = _WIDTH[a["type"]], _TYPES[a["componentType"]]
        if "bufferView" in a:
            out = self._read(a["bufferView"], a.get("byteOffset", 0), a["count"], width, dtype)
        else:
            out = np.zeros((a["count"], width), dtype)
        if "sparse" in a:
            s = a["sparse"]
            at = self._read(s["indices"]["bufferView"], s["indices"].get("byteOffset", 0), s["count"], 1,
                            _TYPES[s["indices"]["componentType"]]).ravel()
            values = self._read(s["values"]["bufferView"], s["values"].get("byteOffset", 0), s["count"], width, dtype)
            out = out.copy()
            out[at] = values
        if a.get("normalized") and dtype is not np.float32:
            out = np.maximum(out.astype(np.float32) / np.iinfo(dtype).max, -1)
        return out

    def image(self, i: int) -> Image.Image:
        im = self.json["images"][i]
        data = self.view(im["bufferView"]) if "bufferView" in im else self._uri(im["uri"])
        try:
            picture = Image.open(io.BytesIO(data))
            picture.load()
            return picture
        except Exception as e:
            raise DimaskError(f"image {im.get('name', i)} cannot be decoded: {e}",
                              "KTX2/Basis textures must be converted to PNG or JPEG first") from e


def _node_matrix(n: dict) -> np.ndarray:
    if "matrix" in n:
        return np.array(n["matrix"], float).reshape(4, 4).T
    x, y, z, w = n.get("rotation", [0, 0, 0, 1])
    r = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
    m = np.eye(4)
    m[:3, :3] = r * np.array(n.get("scale", [1, 1, 1]))[None]
    m[:3, 3] = n.get("translation", [0, 0, 0])
    return m


def _srgb_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _materials(f: _File, vrm0: dict | None) -> list[Material]:
    j, out, cache = f.json, [], {}
    extra = (vrm0 or {}).get("materialProperties", [])
    for i, m in enumerate(j.get("materials", [])):
        pbr = m.get("pbrMetallicRoughness", {})
        color = tuple(float(c) for c in pbr.get("baseColorFactor", [1, 1, 1, 1]))
        ref = pbr.get("baseColorTexture") or (m.get("extensions", {}).get("KHR_materials_pbrSpecularGlossiness", {}).get("diffuseTexture"))
        image = None
        if ref is not None:
            tex = j["textures"][ref["index"]]
            source = tex.get("source", tex.get("extensions", {}).get("EXT_texture_webp", {}).get("source"))
            if source is None:
                raise DimaskError(f"material {m.get('name', i)} uses an unsupported texture format", "convert the textures to PNG or JPEG")
            if source not in cache:
                cache[source] = f.image(source)
            image = cache[source]
        elif m.get("emissiveTexture") is None and any(m.get("emissiveFactor", [0])) and max(color[:3]) < 0.02:
            color = (*[float(c) for c in m["emissiveFactor"]], color[3])
        shade = None
        mtoon = m.get("extensions", {}).get("VRMC_materials_mtoon")
        if mtoon:
            shade = tuple(mtoon.get("shadeColorFactor", [1, 1, 1]))
        alpha, cutoff = m.get("alphaMode", "OPAQUE"), float(m.get("alphaCutoff", 0.5))
        if i < len(extra) and "MToon" in extra[i].get("shader", ""):
            v, fl = extra[i].get("vectorProperties", {}), extra[i].get("floatProperties", {})
            if "_Color" in v:
                color = (*[_srgb_to_linear(c) for c in v["_Color"][:3]], v["_Color"][3])
            if "_ShadeColor" in v:
                shade = tuple(_srgb_to_linear(c) for c in v["_ShadeColor"][:3])
            alpha = {0: "OPAQUE", 1: "MASK"}.get(int(fl.get("_BlendMode", 0)), "BLEND")
            cutoff = float(fl.get("_Cutoff", 0.5))
        out.append(Material(m.get("name") or f"material{i}", image, color, shade, alpha, cutoff, bool(m.get("doubleSided", False))))
    out.append(Material("default", None))
    return out


def _uv_transform(m: dict) -> tuple[np.ndarray, np.ndarray]:
    t = (m.get("pbrMetallicRoughness", {}).get("baseColorTexture") or {}).get("extensions", {}).get("KHR_texture_transform", {})
    return np.array(t.get("offset", [0, 0]), float), np.array(t.get("scale", [1, 1]), float)


_HEAD = re.compile(r"(^|[:_.\s|])(head|頭)$", re.I)
_NECK = re.compile(r"(^|[:_.\s|])(neck|首)$", re.I)
_JAW = re.compile(r"(^|[:_.\s|])(jaw|lowerjaw)$", re.I)


def eye_side(name: str) -> str | None:
    """'leftEye' / 'rightEye' for the usual eye bone spellings, else None."""
    n = re.sub(r"^.*[:|]", "", name)
    if n in ("左目", "右目"):
        return "leftEye" if n == "左目" else "rightEye"
    k = re.sub(r"[\s_.\-]", "", n).lower()
    if k in ("lefteye", "eyeleft", "eyel", "leye", "lefteyeball", "jadjlfaceeye"):
        return "leftEye"
    if k in ("righteye", "eyeright", "eyer", "reye", "righteyeball", "jadjrfaceeye"):
        return "rightEye"
    return None


def guess_roles(names: list[str]) -> dict[str, int]:
    roles: dict[str, int] = {}
    for i, n in enumerate(names):
        for role, pattern in (("head", _HEAD), ("neck", _NECK), ("jaw", _JAW)):
            if role not in roles and pattern.search(n):
                roles[role] = i
        side = eye_side(n)
        if side and side not in roles:
            roles[side] = i
    if "head" not in roles:
        loose = [i for i, n in enumerate(names) if "head" in n.lower() and "end" not in n.lower() and "top" not in n.lower()]
        if loose:
            roles["head"] = min(loose, key=lambda i: len(names[i]))
    return roles


def _vrm(j: dict, model: Model, v0: dict | None, v1: dict | None, mesh_nodes: dict[int, list[int]]) -> None:
    if v0:
        for b in v0.get("humanoid", {}).get("humanBones", []):
            if b.get("bone") in ("head", "neck", "leftEye", "rightEye", "jaw") and b.get("node", -1) >= 0:
                model.roles[b["bone"]] = b["node"]
        for g in v0.get("blendShapeMaster", {}).get("blendShapeGroups", []):
            preset = _PRESET0.get((g.get("presetName") or "").lower())
            key = preset or g.get("name", "")
            binds = [(f"{b['mesh']}:{b['index']}", b.get("weight", 100) / 100) for b in g.get("binds") or []]
            if key and binds:
                model.expressions.setdefault(key, binds)
        for group in v0.get("secondaryAnimation", {}).get("boneGroups", []):
            for root in group.get("bones", []):
                if 0 <= root < len(model.bones):
                    model.spring |= set(np.flatnonzero(model.subtree(root)).tolist())
        m = v0.get("meta", {})
        model.meta = {"title": m.get("title"), "author": m.get("author"), "license": m.get("licenseName"),
                      "license_url": m.get("otherLicenseUrl"), "allowed_user": m.get("allowedUserName"),
                      "commercial": m.get("commercialUssageName"), "vrm": "0.x"}
        look = v0.get("firstPerson", {})
        model.meta["look_type"] = "expression" if look.get("lookAtTypeName") == "BlendShape" else "bone"
    if v1:
        for role in ("head", "neck", "leftEye", "rightEye", "jaw"):
            b = v1.get("humanoid", {}).get("humanBones", {}).get(role)
            if b:
                model.roles[role] = b["node"]
        ex = v1.get("expressions", {})
        for group in (ex.get("preset", {}), ex.get("custom", {})):
            for key, e in group.items():
                binds = [(f"{j['nodes'][b['node']]['mesh']}:{b['index']}", float(b.get("weight", 1)))
                         for b in e.get("morphTargetBinds") or [] if "mesh" in j["nodes"][b["node"]]]
                if binds:
                    model.expressions.setdefault(key, binds)
        for s in j.get("extensions", {}).get("VRMC_springBone", {}).get("springs", []):
            model.spring |= {x["node"] for x in s.get("joints", [])}
        m = v1.get("meta", {})
        model.meta = {"title": m.get("name"), "author": ", ".join(m.get("authors", [])), "license_url": m.get("licenseUrl"),
                      "allowed_user": m.get("avatarPermission"), "commercial": m.get("commercialUsage"),
                      "modification": m.get("modification"), "redistribution": m.get("allowRedistribution"),
                      "credit": m.get("creditNotation"), "vrm": "1.0"}
        model.meta["look_type"] = v1.get("lookAt", {}).get("type", "bone")


def load(path: Path, *, keep_winding: bool = False) -> Model:
    """`keep_winding` leaves inside-out shells (outlines) as they are in the file."""
    try:
        return _load(path, keep_winding)
    except (struct.error, IndexError, KeyError, TypeError, ValueError) as e:
        raise DimaskError(f"{path.name} is damaged or incomplete ({type(e).__name__}: {str(e)[:120]})", "download or export the file again") from e


def _load(path: Path, keep_winding: bool) -> Model:
    f = _File(path)
    j = f.json
    ext = j.get("extensions", {})
    v0, v1 = ext.get("VRM"), ext.get("VRMC_vrm")
    nodes = j.get("nodes", [])
    parent = [-1] * len(nodes)
    for i, n in enumerate(nodes):
        for c in n.get("children", []):
            parent[c] = i
    world: list[np.ndarray | None] = [None] * len(nodes)

    def solve(i: int) -> np.ndarray:
        chain = []
        while i >= 0 and world[i] is None:
            chain.append(i)
            i = parent[i]
        for k in reversed(chain):
            local = _node_matrix(nodes[k])
            world[k] = local if parent[k] < 0 else world[parent[k]] @ local
        return world[chain[0]] if chain else world[i]

    for i in range(len(nodes)):
        if world[i] is None:
            solve(i)
    # VRM 0.x characters look along -Z; everything else is taken as glTF's +Z.
    turn = np.diag([-1.0, 1.0, -1.0, 1.0]) if v0 and not v1 else np.eye(4)
    world = [turn @ w for w in world]
    bones = [Bone(n.get("name") or f"node{i}", parent[i], world[i][:3, 3].copy()) for i, n in enumerate(nodes)]
    model = Model("vrm1" if v1 else "vrm0" if v0 else "gltf", [], _materials(f, v0), bones)
    mesh_nodes: dict[int, list[int]] = {}
    for i, n in enumerate(nodes):
        if "mesh" in n:
            mesh_nodes.setdefault(n["mesh"], []).append(i)
    if v0 or v1:
        _vrm(j, model, v0, v1, mesh_nodes)
    joints_used = {k for s in j.get("skins", []) for k in s["joints"]}
    if "head" not in model.roles:
        guessed = guess_roles([b.name if i in joints_used or not joints_used else "" for i, b in enumerate(bones)])
        model.roles = {**guessed, **model.roles}

    gltf_materials = j.get("materials", [])
    for mesh_index, owners in mesh_nodes.items():
        mesh = j["meshes"][mesh_index]
        for owner in owners:
            node = nodes[owner]
            skin = j["skins"][node["skin"]] if "skin" in node else None
            if skin is not None:
                skin_joints = np.array(skin["joints"])
                bind = (f.accessor(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1).astype(float)
                        if "inverseBindMatrices" in skin else np.tile(np.eye(4), (len(skin_joints), 1, 1)))
                skin_matrix = np.stack([world[k] for k in skin_joints]) @ bind
            for number, prim in enumerate(mesh["primitives"]):
                if prim.get("mode", 4) != 4:
                    continue
                attr = prim["attributes"]
                if "POSITION" not in attr:
                    continue
                names = mesh.get("extras", {}).get("targetNames") or prim.get("extras", {}).get("targetNames") or []
                tri = (f.accessor(prim["indices"]).ravel().astype(np.int64) if "indices" in prim
                       else np.arange(j["accessors"][attr["POSITION"]]["count"]))
                tri = tri[: len(tri) // 3 * 3].reshape(-1, 3)
                used, inverse = np.unique(tri, return_inverse=True)
                tri = inverse.reshape(-1, 3)
                take = lambda key: f.accessor(attr[key])[used]  # noqa: E731
                pos = take("POSITION").astype(float)
                nrm = take("NORMAL").astype(float) if "NORMAL" in attr else smooth_normals(pos, tri)
                uv = take("TEXCOORD_0").astype(float) if "TEXCOORD_0" in attr else np.zeros((len(pos), 2))
                mat = prim.get("material", len(gltf_materials))
                if mat < len(gltf_materials):
                    offset, scale = _uv_transform(gltf_materials[mat])
                    uv = uv * scale + offset
                if skin is not None and "JOINTS_0" in attr:
                    joints = skin_joints[take("JOINTS_0").astype(int)]
                    local = take("JOINTS_0").astype(int)
                    weights = take("WEIGHTS_0").astype(float)
                    if "JOINTS_1" in attr and "WEIGHTS_1" in attr:
                        local = np.concatenate([local, take("JOINTS_1").astype(int)], 1)
                        joints = skin_joints[local]
                        weights = np.concatenate([weights, take("WEIGHTS_1").astype(float)], 1)
                    weights = weights / np.maximum(weights.sum(1, keepdims=True), 1e-9)
                    matrix = np.einsum("nk,nkij->nij", weights, skin_matrix[local])
                else:
                    joints = np.full((len(pos), 1), owner)
                    weights = np.ones((len(pos), 1))
                    matrix = np.broadcast_to(world[owner], (len(pos), 4, 4))
                linear = matrix[:, :3, :3]
                part = Part(
                    f"{node.get('name') or mesh.get('name') or f'mesh{mesh_index}'}#{number}", mat,
                    np.einsum("nij,nj->ni", linear, pos) + matrix[:, :3, 3],
                    np.einsum("nij,nj->ni", linear, nrm), uv, tri, joints, weights,
                )
                if "COLOR_0" in attr:
                    colours = take("COLOR_0").astype(float)
                    part.color, part.rgba = colours[:, :3], colours.shape[1] == 4
                part.nrm /= np.maximum(np.linalg.norm(part.nrm, axis=1, keepdims=True), 1e-12)
                for t, target in enumerate(prim.get("targets", [])):
                    key = f"{mesh_index}:{t}"
                    model.morph_names.setdefault(key, str(names[t]) if t < len(names) else f"morph{t}")
                    if "POSITION" not in target:
                        continue
                    delta = f.accessor(target["POSITION"])[used].astype(float)
                    if np.abs(delta).max(initial=0) > 1e-7:
                        part.morphs[key] = np.einsum("nij,nj->ni", linear, delta)
                if not keep_winding:
                    fix_winding(part)
                model.parts.append(part)
    if not model.parts:
        raise DimaskError("the file has no triangle meshes")
    return model
