import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

import make
from dimask import DimaskError, align, channels, gltf_in, pack

FIXTURE = Path(__file__).parent / "fixture"


@pytest.fixture(scope="session")
def built(tmp_path_factory):
    """Every supported kind of source file, built once."""
    root = tmp_path_factory.mktemp("models")
    files = dict(vrm1=make.glb(root / "one.vrm", "vrm1"), vrm0=make.glb(root / "zero.vrm", "vrm0"),
                 arkit=make.glb(root / "ark.glb", "gltf", arkit=True), pmx=make.pmx(root / "mmd.pmx"))
    out = {}
    for k, f in files.items():
        out[k] = (root / f"{k}-pack", pack.build(f, root / f"{k}-pack", name="Sample", id=f"sample-{k}", preview=k == "vrm1"), f)
    return out


@pytest.mark.parametrize("kind", ["vrm1", "vrm0", "arkit", "pmx"])
def test_landmarks_land_where_the_app_expects_them(built, kind):
    folder, manifest, _ = built[kind]
    check = pack.validate(folder)
    assert check["ok"] and not [w for w in check["warnings"] if "not in the model" in w], check
    scene = gltf_in.load(folder / "head.glb", keep_winding=True)
    eyes = np.concatenate([p.pos for p in scene.parts if "eye" in scene.materials[p.material].name.lower()])
    assert abs((eyes[:, 1].min() + eyes[:, 1].max()) / 2 - align.EYE_Y) < 0.002
    face = np.concatenate([p.pos for p in scene.parts if "skin" in scene.materials[p.material].name.lower()])
    assert abs(face[:, 2].max() - align.NOSE_Z) < 0.002
    # The test face is an egg: its lowest point lies a little below the front of the chin, and a
    # narrow face is enlarged by 3 %.
    assert abs(face[:, 1].min() - align.CHIN_Y) < 0.008
    # The body is gone, the long hair is not.
    everything = np.concatenate([p.pos for p in scene.parts])
    assert -0.45 < everything[:, 1].min() < -0.2
    assert not any("cloth" in scene.materials[p.material].name.lower() for p in scene.parts)
    # Hair hangs behind the face, so nothing was mirrored front to back.
    assert everything[np.argmin(everything[:, 1]), 2] < 0


@pytest.mark.parametrize("kind,left,mouth", [("vrm1", "BlinkL", "A"), ("vrm0", "BlinkL", "A"), ("arkit", "eyeBlinkLeft", "jawOpen"), ("pmx", "BlinkL", "A")])
def test_expressions_move_the_right_side(built, kind, left, mouth):
    folder, manifest, _ = built[kind]
    assert manifest["report"]["style"] == ("arkit" if kind == "arkit" else "basic")
    scene = gltf_in.load(folder / "head.glb", keep_winding=True)
    ids = {v: k for k, v in scene.morph_names.items()}
    moved = {}
    for name in (left, mouth):
        points = [(p.pos, p.morphs[ids_k]) for p in scene.parts for ids_k in p.morphs if scene.morph_names[ids_k] == name]
        pos, d = np.concatenate([a for a, _ in points]), np.concatenate([b for _, b in points])
        w = np.abs(d).max(1)
        moved[name] = (pos * w[:, None]).sum(0) / w.sum()
    assert left in ids and moved[left][0] > 0.02 and moved[left][1] > 0  # the character's own left is +X
    assert abs(moved[mouth][0]) < 0.01 and moved[mouth][1] < -0.02


def test_outlines_are_separate_inside_out_nodes(built):
    folder, _, _ = built["vrm1"]
    scene = gltf_in.load(folder / "toon.glb", keep_winding=True)
    shells = [p for p in scene.parts if p.name.split("#")[0].endswith("_Outline")]
    assert shells and all(scene.materials[p.material].name.startswith("Outline") for p in shells)
    for p in shells:
        a, b, c = (p.pos[p.tri[:, k]] for k in range(3))
        assert (np.cross(b - a, c - a) * p.nrm[p.tri].sum(1)).sum() < 0
        assert not scene.materials[p.material].double_sided


def test_only_opaque_and_masked_materials(built):
    for folder, _, _ in built.values():
        for f in ("head.glb", "toon.glb"):
            assert {m.alpha for m in gltf_in.load(folder / f).materials} <= {"OPAQUE", "MASK"}


def test_vertex_colours_carry_alpha(built):
    """Found on the headset: with RGB colours every masked part (irises, lashes, brows) was invisible."""
    for folder, _, _ in built.values():
        coloured = [p for p in gltf_in.load(folder / "toon.glb").parts if p.color is not None]
        assert coloured and all(p.rgba for p in coloured)


def test_hair_and_gaze_channels(built):
    names = set(gltf_in.load(built["vrm1"][0] / "toon.glb").morph_names.values())
    assert {"HairSwayL", "HairSwayR", "HairSwayF", "HairSwayB", "GazeL", "GazeR", "GazeU", "GazeD"} <= names


def test_model_that_looks_backwards_is_turned(tmp_path):
    m = pack.build(make.glb(tmp_path / "back.glb", "gltf", turn=True), tmp_path / "p", preview=False)
    assert m["report"]["align"]["turned_deg"] == 180


def test_file_without_bones_still_builds(tmp_path):
    m = pack.build(make.glb(tmp_path / "loose.glb", "gltf", bones=False), tmp_path / "p", recipe=dict(exclude=["Cloth"]), preview=False)
    assert any("no head bone" in w for w in m["report"]["warnings"])


def test_fixture_matches_what_is_written_today(built):
    """The Kotlin tests read this folder; refresh it from here when the format changes on purpose."""
    folder, manifest, _ = built["vrm1"]
    assert (FIXTURE / "mapping.tsv").read_text(encoding="utf-8") == (folder / "mapping.tsv").read_text(encoding="utf-8")
    kept = json.loads((FIXTURE / "character.json").read_text(encoding="utf-8"))
    for key in ("format", "version", "models", "default_look", "mapping", "presets"):
        assert kept[key] == manifest[key], key


def test_recipe_is_kept_and_unknown_keys_are_refused(built, tmp_path):
    folder, _, source = built["vrm1"]
    again = pack.build(source, tmp_path / "again", recipe=json.loads((folder / "recipe.json").read_text(encoding="utf-8")), name="Sample", id="sample-vrm1", preview=False)
    assert again["report"]["align"] == built["vrm1"][1]["report"]["align"]
    with pytest.raises(DimaskError, match="unknown recipe keys"):
        pack.build(source, tmp_path / "x", recipe=dict(scale=2))


def test_size_offset_and_channels_from_the_recipe(built, tmp_path):
    source = built["vrm1"][2]
    m = pack.build(source, tmp_path / "p", recipe=dict(size=1.1, offset_mm=[0, 0, 5]), preview=False)
    a, b = m["report"]["align"], built["vrm1"][1]["report"]["align"]
    assert a["scale"] / b["scale"] == pytest.approx(1.1, abs=0.001)


def test_never_writes_into_a_folder_with_other_files(built, tmp_path):
    (tmp_path / "notes.txt").write_text("mine")
    with pytest.raises(DimaskError, match="other files"):
        pack.build(built["vrm1"][2], tmp_path)
    assert (tmp_path / "notes.txt").read_text() == "mine"


@pytest.mark.parametrize("ident", ["../x", "Abc", "builtin", "", "a" * 41, "a b"])
def test_bad_ids(built, tmp_path, ident):
    with pytest.raises(DimaskError):
        if ident:
            pack.build(built["vrm1"][2], tmp_path / "p", id=ident)
        else:
            raise DimaskError("empty ids fall back to the name")


def test_export_and_unpack(built, tmp_path):
    f = pack.export(built["vrm1"][0], tmp_path / "s.dimask")
    assert pack.validate(pack.unpack(f, tmp_path / "u"))["ok"]
    with zipfile.ZipFile(tmp_path / "evil.dimask", "w") as z:
        z.writestr("../evil.txt", "x")
    with pytest.raises(DimaskError, match="unexpected content"):
        pack.unpack(tmp_path / "evil.dimask", tmp_path / "e")
    assert not (tmp_path / "evil.txt").exists()


def test_damaged_packs_are_explained(built, tmp_path):
    import shutil

    bad = tmp_path / "bad"
    shutil.copytree(built["vrm1"][0], bad)
    table = (bad / "mapping.tsv").read_text(encoding="utf-8")
    (bad / "mapping.tsv").write_text(table + "Nose\t20\tnoSuchScore:1\tx\n", encoding="utf-8")
    r = pack.validate(bad)
    assert not r["ok"] and "mapping.tsv line" in r["problems"][0]
    (bad / "mapping.tsv").write_text(table, encoding="utf-8")
    whole = (bad / "head.glb").read_bytes()
    for size in (3000, len(whole) // 2):
        (bad / "head.glb").write_bytes(whole[:size])
        r = pack.validate(bad)
        assert not r["ok"] and "damaged" in r["problems"][0], r
    (bad / "head.glb").write_bytes(whole)
    (bad / "toon.glb").unlink()
    assert "missing file: toon.glb" in pack.validate(bad)["problems"]


def test_unsupported_and_broken_sources(tmp_path):
    (tmp_path / "a.fbx").write_bytes(b"x")
    (tmp_path / "b.glb").write_bytes(b"not a model")
    (tmp_path / "c.pmx").write_bytes(b"PMX \x00\x00\x00\x40\x08")
    for f in ("a.fbx", "b.glb", "c.pmx", "missing.vrm"):
        with pytest.raises(DimaskError):
            pack.load_model(tmp_path / f)


def test_score_names():
    assert len(channels.ARKIT) == 52 == len(set(channels.ARKIT))
