"""Character pack: a folder (or `.dimask` zip) the app can load.

    character.json   manifest, see MANIFEST_VERSION
    head.glb         base look            toon.glb   shaded look with outlines (optional)
    mapping.tsv      tracked face scores -> morph targets
    preview.png      contact sheet        thumb.png  icon
    recipe.json      the build settings, so the pack can be rebuilt with changes
"""
from __future__ import annotations

import hashlib
import json
import re
import zipfile
from pathlib import Path

import numpy as np

from . import DimaskError, __version__, align, bake, channels, gltf_in, glb_out, pmx_in, render
from .model import Model

FORMAT, MANIFEST_VERSION = "dimask.character", 1
ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,39}")
FILES = {"character.json", "head.glb", "toon.glb", "mapping.tsv", "preview.png", "thumb.png", "recipe.json"}
MAX_BYTES = 200_000_000
RESERVED = {"builtin"}
RECIPE = dict(include=[], exclude=[], yaw=None, size=1.0, offset_mm=[0, 0, 0], eye_y=None, chin_y=None, keep_neck=False,
              style="auto", channels={}, outlines=True, max_texture=2048, texture_budget=12.0, default_look="toon")


def load_model(path: Path) -> Model:
    if not path.is_file():
        raise DimaskError(f"file not found: {path}")
    kind = path.suffix.lower()
    if kind == ".pmx":
        return pmx_in.load(path)
    if kind in (".vrm", ".glb", ".gltf"):
        return gltf_in.load(path)
    raise DimaskError(f"{kind or 'this'} files are not supported", "use .vrm, .glb, .gltf or .pmx; export FBX and .blend from Blender as GLB with shape keys")


def slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:32].strip("-")
    return s if s and s not in RESERVED else "character-" + hashlib.sha256(text.encode()).hexdigest()[:8]


def merge_recipe(*layers: dict) -> dict:
    out = json.loads(json.dumps(RECIPE))
    for layer in layers:
        unknown = set(layer) - set(RECIPE)
        if unknown:
            raise DimaskError(f"unknown recipe keys: {', '.join(sorted(unknown))}", "known keys: " + ", ".join(RECIPE))
        out.update({k: v for k, v in layer.items() if v is not None or k in ("yaw", "eye_y", "chin_y")})
    return out


def build(source: Path, out: Path, *, name: str | None = None, id: str | None = None, recipe: dict | None = None,
          preview: bool = True) -> dict:
    r = merge_recipe(recipe or {})
    model = load_model(source)
    title = name or model.meta.get("title") or source.stem
    title = re.sub(r"\s+", " ", str(title)).strip()[:40] or source.stem
    ident = id or slug(title)
    if not ID.fullmatch(ident) or ident in RESERVED:
        raise DimaskError(f"invalid id: {ident}", "use lower-case letters, digits, - and _, at most 40 characters")
    if out.exists() and any(p.name not in FILES for p in out.iterdir()):
        raise DimaskError(f"{out} contains other files", "choose an empty or new folder with -o")
    plan = channels.plan(model, r["channels"], r["style"])
    head = align.extract(model, plan, include=r["include"], exclude=r["exclude"], yaw=r["yaw"], size=float(r["size"]),
                         offset=[float(v) / 1000 for v in r["offset_mm"]], eye_y=r["eye_y"], chin_y=r["chin_y"], keep_neck=r["keep_neck"])
    baked = bake.bake(head, plan, max_texture=int(r["max_texture"]), texture_budget=float(r["texture_budget"]), outlines=bool(r["outlines"]))
    lost = [t for t in plan.targets if t not in baked.targets]
    if lost:  # a morph that only moves parts which are not in the head
        plan.rules = [x for x in plan.rules if x.split("\t")[0] not in lost]
        for t in lost:
            plan.sources.pop(t, None)
    out.mkdir(parents=True, exist_ok=True)
    pictures: dict = {}
    stats = {"base": glb_out.write(out / "head.glb", *baked.base, pictures), "toon": glb_out.write(out / "toon.glb", *baked.toon, pictures)}
    (out / "mapping.tsv").write_text(plan.table(title), encoding="utf-8", newline="\n")
    warnings = list(head.warnings)
    missing = [k for k, v in {"blinking": ("BlinkL", "eyeBlinkLeft"), "mouth": ("A", "jawOpen"), "gaze": ("GazeL", "eyeLookOutLeft")}.items()
               if not any(x in baked.targets for x in v)]
    if missing:
        warnings.append("no morph found for: " + ", ".join(missing) + " (map them by hand with recipe `channels`)")
    if stats["toon"]["triangles"] > 150_000:
        warnings.append(f"{stats['toon']['triangles']} triangles: may drop frames on the headset; reduce the hair in the source model")
    if len(baked.targets) > 80:
        warnings.append(f"{len(baked.targets)} morph targets")
    manifest = dict(
        format=FORMAT, version=MANIFEST_VERSION, id=ident, name=title, author=model.meta.get("author") or "",
        license={k: v for k, v in model.meta.items() if k in ("license", "license_url", "allowed_user", "commercial", "modification", "redistribution", "credit") and v not in (None, "")},
        source=dict(file=source.name, kind=model.kind, sha256=hashlib.sha256(source.read_bytes()).hexdigest()),
        models=dict(base="head.glb", toon="toon.glb"), default_look=r["default_look"], mapping="mapping.tsv",
        presets=channels.presets(baked.targets), generator=f"dimask {__version__}",
        report=dict(style=plan.style, channels=plan.sources, hair=baked.hair, hidden_layers=baked.hidden, merged_layers=baked.merged,
                    align=head.report, stats=stats, warnings=warnings),
    )
    _write_json(out / "character.json", manifest)
    _write_json(out / "recipe.json", r)
    if preview:
        render.sheet(out, manifest).save(out / "preview.png")
    thumb = render.crisp(render.Scene(out / "toon.glb"), {}, -18, 256, box=(-0.17, 0.17, -0.15, 0.19))
    thumb.save(out / "thumb.png")
    return manifest


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")


def read_manifest(pack: Path) -> dict:
    f = pack / "character.json"
    if not f.is_file():
        raise DimaskError(f"{pack} is not a character pack (no character.json)", "create one with `dimask build`")
    try:
        m = json.loads(f.read_text(encoding="utf-8"))
    except ValueError as e:
        raise DimaskError(f"character.json is not valid JSON: {e}") from e
    if not isinstance(m, dict) or m.get("format") != FORMAT:
        raise DimaskError("character.json has the wrong format")
    if m.get("version") != MANIFEST_VERSION:
        raise DimaskError(f"pack version {m.get('version')} is not supported by dimask {__version__}", "update dimask")
    return m


def check_mapping(text: str) -> tuple[list[str], list[str]]:
    """(target names, problems) of a rule table, with the same rules the app enforces."""
    targets, problems = [], []
    known = set(channels.ARKIT)
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        f = line.split("\t")
        try:
            if line[0] in "@~":
                ok = f[0][1:] in known and all(0 <= float(v) <= 1 for v in f[1:3]) and len(f) >= 4
            else:
                ok = 1 <= float(f[1]) <= 150 and bool(f[0])
                for term in f[2].split(" "):
                    piece = term.lstrip("!").split(":")
                    ok = ok and piece[0] in known and np.isfinite(float(piece[1])) and (len(piece) < 3 or 0 <= float(piece[2]) <= 1)
                targets.append(f[0])
        except (ValueError, IndexError):
            ok = False
        if not ok:
            problems.append(f"mapping.tsv line {number} is invalid: {line[:80]}")
    if len(set(targets)) != len(targets):
        problems.append("mapping.tsv drives the same target twice")
    return targets, problems


def validate(pack: Path) -> dict:
    """Everything that would make the app refuse the pack (problems) or look wrong (warnings)."""
    m = read_manifest(pack)
    problems, warnings = [], []
    if not ID.fullmatch(str(m.get("id", ""))) or m["id"] in RESERVED:
        problems.append("invalid id")
    if not str(m.get("name", "")).strip():
        problems.append("missing name")
    names = [m.get("mapping"), *(m.get("models") or {}).values()]
    if not (m.get("models") or {}).get("base"):
        problems.append("models.base is missing")
    for n in names:
        if n not in FILES:
            problems.append(f"unexpected file name in the manifest: {n}")
        elif not (pack / n).is_file():
            problems.append(f"missing file: {n}")
    size = sum(f.stat().st_size for f in pack.iterdir() if f.is_file())
    if size > MAX_BYTES:
        problems.append(f"the pack is {size / 1e6:.0f} MB, the limit is {MAX_BYTES / 1e6:.0f} MB")
    driven: list[str] = []
    if not problems:
        driven, bad = check_mapping((pack / m["mapping"]).read_text(encoding="utf-8"))
        problems += bad
        for look, file in m["models"].items():
            try:
                scene = gltf_in.load(pack / file)
            except DimaskError as e:
                problems.append(f"{look}: {e}")
                continue
            pts = np.concatenate([p.pos for p in scene.parts])
            width = float(np.ptp(pts[:, 0]))
            if not 0.10 <= width <= 1.2 or not np.isfinite(pts).all():
                problems.append(f"{look}: the head is {width * 100:.0f} cm wide")
            if any(p.rgba is False for p in scene.parts):
                problems.append(f"{look}: vertex colours have no alpha channel, the app would hide cut-out parts")
            have = set(scene.morph_names.values())
            absent = [t for t in driven if t not in have]
            if absent:
                warnings.append(f"{look}: driven but not in the model: {', '.join(absent)}")
        if not driven:
            warnings.append("no expressions: the head will be rigid")
    return dict(ok=not problems, id=m.get("id"), name=m.get("name"), bytes=size, driven=len(driven), problems=problems,
                warnings=warnings + m.get("report", {}).get("warnings", []))


def export(pack: Path, target: Path) -> Path:
    result = validate(pack)
    if not result["ok"]:
        raise DimaskError("the pack is not valid: " + "; ".join(result["problems"]))
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        for n in sorted(FILES):
            if (pack / n).is_file():
                z.write(pack / n, n)
    return target


def unpack(archive: Path, into: Path) -> Path:
    """Extracts a .dimask file. Only the known flat file names are accepted."""
    try:
        with zipfile.ZipFile(archive) as z:
            items = z.infolist()
            strange = [i.filename for i in items if i.filename not in FILES]
            if strange:
                raise DimaskError(f"unexpected content in {archive.name}: {strange[0]}")
            if sum(i.file_size for i in items) > MAX_BYTES:
                raise DimaskError(f"{archive.name} is too large")
            into.mkdir(parents=True, exist_ok=True)
            z.extractall(into)
    except zipfile.BadZipFile as e:
        raise DimaskError(f"{archive.name} is not a .dimask file") from e
    return into
