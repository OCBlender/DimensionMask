"""Command line. Every command takes --json and then prints exactly one JSON object on stdout.

Exit codes: 0 done, 1 the request could not be carried out (message + hint), 2 wrong usage.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from importlib import resources
from pathlib import Path

from . import DimaskError, __version__


def _recipe(args) -> dict:
    data: dict = {}
    if args.recipe:
        try:
            data = json.loads(Path(args.recipe).read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise DimaskError(f"cannot read the recipe {args.recipe}: {e}") from e
        if not isinstance(data, dict):
            raise DimaskError("a recipe is a JSON object")
    flags = dict(include=args.include, exclude=args.exclude, yaw=args.yaw, size=args.size, offset_mm=args.offset, eye_y=args.eye_y,
                 chin_y=args.chin_y, max_texture=args.max_texture, default_look=args.look,
                 keep_neck=args.keep_neck or None, outlines=False if args.no_outline else None)
    data.update({k: v for k, v in flags.items() if v is not None})
    return data


def cmd_inspect(args) -> dict:
    from . import channels, pack

    model = pack.load_model(Path(args.model))
    plan = channels.plan(model)
    root = model.roles.get("head")
    inside = model.subtree(root) if root is not None else None
    materials: dict[str, dict] = {}
    for p in model.parts:
        m = materials.setdefault(model.materials[p.material].name, dict(triangles=0, in_head=0))
        m["triangles"] += len(p.tri)
        m["in_head"] += len(p.tri) if inside is None else int((model.bone_weight(p, inside)[p.tri] >= 0.5).all(1).sum())
    return dict(
        file=Path(args.model).name, kind=model.kind, meta=model.meta, warnings=model.warnings,
        bones={k: model.bones[v].name for k, v in model.roles.items()}, materials=materials,
        expressions=sorted(model.expressions), morphs=list(model.morph_names.values()), style=plan.style, channels=plan.sources,
        unmapped=[c for c in channels.CHANNELS if c not in plan.sources] if plan.style != "arkit" else [],
    )


def show_inspect(r: dict) -> None:
    print(f"{r['file']}  ({r['kind']})")
    for k, v in r["meta"].items():
        if v not in (None, "", []) and k not in ("look_type", "comment"):
            print(f"  {k}: {v}")
    print("bones:     " + (", ".join(f"{k}={v}" for k, v in r["bones"].items()) or "none"))
    print("materials: (triangles that belong to the head / all)")
    for name, m in r["materials"].items():
        print(f"  {'+' if m['in_head'] else '-'} {name}: {m['in_head']} / {m['triangles']}")
    print(f"expressions ({r['style']}):")
    for c, source in r["channels"].items():
        print(f"  {c:<10} <- {source}")
    if r["unmapped"]:
        print("not mapped: " + ", ".join(r["unmapped"]))
    for w in r["warnings"]:
        print("! " + w)


def cmd_build(args) -> dict:
    from . import pack

    source = Path(args.model)
    out = Path(args.out) if args.out else Path(pack.slug(args.id or args.name or source.stem))
    manifest = pack.build(source, out, name=args.name, id=args.id, recipe=_recipe(args), preview=not args.no_preview)
    check = pack.validate(out)
    if not check["ok"]:
        raise DimaskError("the finished pack is not usable: " + "; ".join(check["problems"]),
                          "look at preview.png; --include / --exclude / --size / --eye-y / --chin-y change what is cut out")
    return dict(pack=str(out.resolve()), id=manifest["id"], name=manifest["name"], preview=None if args.no_preview else str((out / "preview.png").resolve()),
                bytes=check["bytes"], license=manifest["license"], **manifest["report"])


def show_build(r: dict) -> None:
    a, s = r["align"], r["stats"]["toon"]
    print(f"built {r['name']} -> {r['pack']}  (id {r['id']}, {r['bytes'] / 1e6:.1f} MB)")
    print(f"  size {' x '.join(str(v) for v in a['size_mm'])} mm, face {a['face_width_mm']} mm wide, eyes from {a['eyes_from']}")
    print(f"  {s['triangles']} triangles, {len(r['channels'])} expression channels ({r['style']}), hair motion from {r['hair']}")
    if r["preview"]:
        print(f"  preview: {r['preview']}")
    for w in r["warnings"]:
        print("! " + w)


def cmd_preview(args) -> dict:
    from . import pack, render

    folder = Path(args.pack)
    target = Path(args.out) if args.out else folder / "preview.png"
    render.sheet(folder, pack.read_manifest(folder), args.look).save(target)
    return dict(preview=str(target.resolve()))


def cmd_validate(args) -> dict:
    from . import pack

    r = pack.validate(Path(args.pack))
    if not r["ok"]:
        raise DimaskError("invalid pack: " + "; ".join(r["problems"]), "rebuild it with `dimask build`")
    return r


def cmd_export(args) -> dict:
    from . import pack

    folder = Path(args.pack)
    m = pack.read_manifest(folder)
    target = pack.export(folder, Path(args.out) if args.out else Path(f"{m['id']}.dimask"))
    return dict(file=str(target.resolve()), bytes=target.stat().st_size, license=m.get("license", {}))


def cmd_install(args) -> dict:
    from . import pack
    from .device import Headset

    source = Path(args.pack)
    with tempfile.TemporaryDirectory() as tmp:
        folder = pack.unpack(source, Path(tmp) / "pack") if source.is_file() else source
        check = pack.validate(folder)
        if not check["ok"]:
            raise DimaskError("invalid pack: " + "; ".join(check["problems"]), "rebuild it with `dimask build`")
        headset = Headset(args.serial)
        headset.require_app()
        headset.push(folder, check["id"])
    if args.no_select:
        return dict(installed=check["id"], shown=False)
    return dict(installed=check["id"], **_select(headset, check["id"], args.wait))


def _select(headset, ident: str, wait: float) -> dict:
    state = headset.request(ident, wait)
    if state.get("error") or state.get("current") != ident:
        raise DimaskError(f"the app could not show {ident}: {state.get('error') or 'it kept ' + str(state.get('current'))}",
                          "run `dimask validate` on the pack and `dimask status` for the app's own message")
    return dict(shown=True, app_status=state.get("status"), look=state.get("look"))


def cmd_select(args) -> dict:
    from .device import Headset

    headset = Headset(args.serial)
    headset.require_app()
    if args.id != "builtin" and args.id not in headset.installed():
        raise DimaskError(f"{args.id} is not installed", "`dimask list` shows what is")
    return dict(id=args.id, **_select(headset, args.id, args.wait))


def cmd_list(args) -> dict:
    from .device import Headset

    headset = Headset(args.serial)
    headset.require_app()
    state = headset.state() or {}
    return dict(installed=headset.installed(), current=state.get("current"))


def cmd_remove(args) -> dict:
    from .device import Headset

    headset = Headset(args.serial)
    headset.require_app()
    headset.remove(args.id)
    return dict(removed=args.id)


def cmd_status(args) -> dict:
    from .device import Headset

    headset = Headset(args.serial)
    headset.require_app()
    return dict(running=headset.running(), state=headset.state())


def cmd_launch(args) -> dict:
    from .device import Headset

    headset = Headset(args.serial)
    if headset.app_version() is None:
        raise DimaskError("次元面具 is not installed on the headset", "install the app's APK first: adb install -r <apk>")
    headset.launch()
    return dict(launched=True)


def cmd_screenshot(args) -> dict:
    from .device import Headset

    return dict(file=str(Headset(args.serial).screenshot(Path(args.out)).resolve()))


def cmd_doctor(args) -> dict:
    from .device import MIN_VERSION_CODE, Headset, find_adb

    checks = [dict(name="dimask", ok=True, detail=__version__)]
    try:
        checks.append(dict(name="adb", ok=True, detail=find_adb()))
        headset = Headset(args.serial)
        checks.append(dict(name="headset", ok=True, detail=headset.serial))
        v = headset.app_version()
        ok = v is not None and v[1] >= MIN_VERSION_CODE
        checks.append(dict(name="app", ok=ok, detail=f"{v[0]}" if v else "not installed", hint="" if ok else "install 次元面具 0.4.0 or later"))
        if ok:
            headset.require_app()
            checks.append(dict(name="characters folder", ok=True, detail=", ".join(headset.installed()) or "empty"))
    except DimaskError as e:
        checks.append(dict(name="next step", ok=False, detail=str(e), hint=e.hint))
    return dict(ok=all(c["ok"] for c in checks), checks=checks, note="building and previewing packs works without a headset")


def show_doctor(r: dict) -> None:
    for c in r["checks"]:
        print(f"{'ok  ' if c['ok'] else 'FAIL'} {c['name']}: {c['detail']}" + (f"  -> {c['hint']}" if c.get("hint") else ""))
    if not r["ok"]:
        print(r["note"])


def skill_source() -> Path:
    packaged = Path(str(resources.files("dimask"))) / "skill" / "dimask-character"
    return packaged if packaged.is_dir() else Path(__file__).resolve().parents[2] / "skill" / "dimask-character"


def cmd_skill(args) -> dict:
    source = skill_source()
    if args.dir:
        target = Path(args.dir) / source.name
    else:
        home = Path.home() if args.scope == "user" else Path.cwd()
        target = home / {"claude": ".claude", "codex": ".codex"}[args.agent] / "skills" / source.name
    if target.exists():
        if not args.force:
            raise DimaskError(f"{target} already exists", "repeat with --force to replace it")
        if not (target / "SKILL.md").is_file() or "name: dimask-character" not in (target / "SKILL.md").read_text(encoding="utf-8"):
            raise DimaskError(f"{target} is something else and was left alone")
        shutil.rmtree(target)
    shutil.copytree(source, target)
    return dict(skill=str(target))


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="dimask", description="Character import for the 次元面具 (Dimension Mask) MR app.")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True, metavar="COMMAND")

    def add(name: str, run, help: str, show=None, headset: bool = False):
        s = sub.add_parser(name, help=help, description=help)
        s.set_defaults(run=run, show=show)
        s.add_argument("--json", action="store_true", help="print one JSON object")
        if headset:
            s.add_argument("--serial", help="which headset, when several are connected")
        return s

    s = add("inspect", cmd_inspect, "show what a model file contains and how it would be mapped", show_inspect)
    s.add_argument("model", help=".vrm, .glb, .gltf or .pmx")
    s = add("build", cmd_build, "turn a model into a character pack", show_build)
    s.add_argument("model", help=".vrm, .glb, .gltf or .pmx")
    s.add_argument("-o", "--out", help="pack folder (default: named after the model)")
    s.add_argument("--name", help="name shown in the app")
    s.add_argument("--id", help="unique id: a-z 0-9 - _")
    s.add_argument("--recipe", help="JSON file with build settings; flags below win over it")
    s.add_argument("--include", action="append", metavar="TEXT", help="also take materials whose name contains TEXT (repeatable)")
    s.add_argument("--exclude", action="append", metavar="TEXT", help="leave out materials whose name contains TEXT (repeatable)")
    s.add_argument("--size", type=float, help="extra scale, e.g. 1.05")
    s.add_argument("--offset", type=float, nargs=3, metavar=("X", "Y", "Z"), help="shift in mm: character's left, up, forward")
    s.add_argument("--yaw", type=float, help="turn the model, degrees; 180 if it faces backwards")
    s.add_argument("--eye-y", type=float, help="eye height in the file's units, if detection fails")
    s.add_argument("--chin-y", type=float, help="chin height in the file's units, if detection fails")
    s.add_argument("--max-texture", type=int, help="largest texture side in pixels (default 2048)")
    s.add_argument("--look", choices=["toon", "base"], help="look shown first (default toon)")
    s.add_argument("--keep-neck", action="store_true", help="keep neck geometry")
    s.add_argument("--no-outline", action="store_true", help="no outline shells")
    s.add_argument("--no-preview", action="store_true", help="skip preview.png")
    s = add("preview", cmd_preview, "draw the contact sheet of a pack")
    s.add_argument("pack")
    s.add_argument("-o", "--out")
    s.add_argument("--look", choices=["toon", "base"], default="toon")
    s = add("validate", cmd_validate, "check a pack the way the app will")
    s.add_argument("pack")
    s = add("export", cmd_export, "zip a pack into one .dimask file")
    s.add_argument("pack")
    s.add_argument("-o", "--out")
    s = add("install", cmd_install, "copy a pack to the headset and show it", headset=True)
    s.add_argument("pack", help="pack folder or .dimask file")
    s.add_argument("--no-select", action="store_true", help="only copy it")
    s.add_argument("--wait", type=float, default=45, help="seconds to wait for the app")
    s = add("select", cmd_select, "show an installed character", headset=True)
    s.add_argument("id", help="character id, or builtin")
    s.add_argument("--wait", type=float, default=45, help="seconds to wait for the app")
    add("list", cmd_list, "list installed characters", headset=True)
    s = add("remove", cmd_remove, "delete a character from the headset", headset=True)
    s.add_argument("id")
    add("status", cmd_status, "show the app's own report", headset=True)
    add("launch", cmd_launch, "open the app on the headset", headset=True)
    s = add("screenshot", cmd_screenshot, "save what the headset shows (needs pico-cli)", headset=True)
    s.add_argument("out")
    add("doctor", cmd_doctor, "check adb, headset and app", show_doctor, headset=True)
    s = add("skill", cmd_skill, "install the agent skill")
    s.add_argument("--agent", choices=["claude", "codex"], default="claude")
    s.add_argument("--scope", choices=["user", "project"], default="user")
    s.add_argument("--dir", help="skills folder of any other agent")
    s.add_argument("--force", action="store_true", help="replace an existing copy")
    return p


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = parser().parse_args(argv)
    try:
        result = args.run(args)
    except DimaskError as e:
        if args.json:
            print(json.dumps(dict(ok=False, error=str(e), hint=e.hint), ensure_ascii=False))
        else:
            print(f"error: {e}" + (f"\n  hint: {e.hint}" if e.hint else ""), file=sys.stderr)
        return 1
    ok = result.get("ok", True)
    if args.json:
        print(json.dumps({"ok": ok, **result}, ensure_ascii=False, indent=1))
    elif args.show:
        args.show(result)
    else:
        for k, v in result.items():
            print(f"{k}: {v if isinstance(v, (str, int, float, bool)) or v is None else json.dumps(v, ensure_ascii=False)}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
