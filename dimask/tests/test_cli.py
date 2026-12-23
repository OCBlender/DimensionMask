import json
import os
import stat
import sys

import pytest

import make
from dimask import cli, device

FAKE = r'''
import json, os, shutil, sys
from pathlib import Path
root = Path(os.environ["FAKE_HEADSET"]); a = sys.argv[1:]
def local(p): return root / p.lstrip("/")
if a == ["devices"]:
    print("List of devices attached"); [print(l) for l in os.environ.get("FAKE_DEVICES", "SER1\tdevice").split("|") if l]; sys.exit()
assert a[:2] == ["-s", "SER1"], a
a = a[2:]
with open(root / "log.txt", "a") as f: f.write(" ".join(a) + "\n")
if a[0] == "push":
    shutil.copy(a[1], local(a[2])); sys.exit()
c = a[1].replace("'", "").split()
if c[0] == "dumpsys": print("  versionCode=%s minSdk=1\n  versionName=0.x" % os.environ.get("FAKE_VERSION", "24"))
elif c[0] == "pidof": print("77")
elif c[0] == "[": print("yes" if local(c[2]).exists() else "")
elif c[0] == "ls": [print(p.name) for p in local(c[2]).iterdir()]
elif c[0] == "mkdir": local(c[2]).mkdir(parents=True)
elif c[:2] == ["rm", "-rf"]: shutil.rmtree(local(c[2]), ignore_errors=True)
elif c[0] == "cat": print(local(c[1]).read_text() if local(c[1]).exists() else "")
elif c[0] == "mv":
    os.replace(local(c[1]), local(c[2]))
    if c[2].endswith("request.json"):
        r = json.loads(local(c[2]).read_text()); refuse = os.environ.get("FAKE_REFUSE")
        local(c[2]).with_name("state.json").write_text(json.dumps(dict(nonce=r["nonce"], busy=False, live=False,
            current="builtin" if refuse else r["select"], error=refuse, status="ready", look="toon")))
elif c[0] not in ("am", "cmd"): sys.exit("unexpected " + a[1])
'''


@pytest.fixture
def headset(tmp_path, monkeypatch):
    """A stand-in adb that keeps the headset's files in a local folder."""
    root = tmp_path / "headset"
    (root / device.ROOT.lstrip("/")).mkdir(parents=True)
    script = tmp_path / "fake_adb.py"
    script.write_text(FAKE, encoding="utf-8")
    monkeypatch.setenv("FAKE_HEADSET", str(root))
    monkeypatch.setattr(device, "find_adb", lambda: "adb")
    real = device.Headset._run
    monkeypatch.setattr(device.Headset, "_run", staticmethod(lambda c, timeout=120: real([sys.executable, str(script), *c[1:]], timeout)))
    return root / device.ROOT.lstrip("/")


@pytest.fixture(scope="module")
def ready(tmp_path_factory):
    root = tmp_path_factory.mktemp("cli")
    source = make.glb(root / "Mein Modell.vrm")
    assert cli.main(["build", str(source), "-o", str(root / "p"), "--id", "sample", "--no-preview", "--json"]) == 0
    return root


def run(capsys, *args):
    capsys.readouterr()
    code = cli.main([*args, "--json"])
    text = capsys.readouterr().out
    return code, json.loads(text)


def test_build_install_select_remove(capsys, headset, ready):
    code, r = run(capsys, "install", str(ready / "p"))
    assert code == 0 and r["ok"] and r["shown"] and r["installed"] == "sample"
    assert sorted(p.name for p in (headset / "sample").iterdir()) == ["character.json", "head.glb", "mapping.tsv", "recipe.json", "thumb.png", "toon.glb"]
    assert not list(headset.glob(".incoming*"))
    assert run(capsys, "list")[1]["installed"] == ["sample"]
    assert run(capsys, "select", "builtin")[0] == 0
    assert run(capsys, "status")[1]["state"]["current"] == "builtin"
    assert run(capsys, "remove", "sample")[0] == 0
    assert not (headset / "sample").exists()
    code, r = run(capsys, "remove", "sample")
    assert code == 1 and not r["ok"] and r["hint"]


def test_install_from_an_exported_file(capsys, headset, ready):
    target = ready / "s.dimask"
    assert run(capsys, "export", str(ready / "p"), "-o", str(target))[0] == 0
    assert run(capsys, "install", str(target), "--no-select")[1]["installed"] == "sample"
    assert (headset / "sample" / "character.json").is_file()


def test_the_apps_refusal_reaches_the_user(capsys, headset, ready, monkeypatch):
    monkeypatch.setenv("FAKE_REFUSE", "no-head")
    code, r = run(capsys, "install", str(ready / "p"))
    assert code == 1 and "no-head" in r["error"]


@pytest.mark.parametrize("name,value,word", [("FAKE_DEVICES", "|", "no headset"), ("FAKE_DEVICES", "X\tunauthorized", "allowed"),
                                             ("FAKE_DEVICES", "A\tdevice|B\tdevice", "several"), ("FAKE_VERSION", "23", "cannot load")])
def test_connection_problems_have_a_next_step(capsys, headset, ready, monkeypatch, name, value, word):
    monkeypatch.setenv(name, value)
    code, r = run(capsys, "install", str(ready / "p"))
    assert code == 1 and word in r["error"] and r["hint"]
    code, r = run(capsys, "doctor")
    assert code == 1 and any(not c["ok"] and c.get("hint") for c in r["checks"])


def test_doctor_and_inspect(capsys, headset, ready):
    assert run(capsys, "doctor")[1]["ok"]
    code, r = run(capsys, "inspect", str(ready / "Mein Modell.vrm"))
    assert code == 0 and r["bones"]["head"] == "head" and r["materials"]["Cloth"]["in_head"] == 0 and r["channels"]["A"] == "expression aa"


def test_flags_win_over_the_recipe(capsys, ready):
    recipe = ready / "r.json"
    recipe.write_text(json.dumps(dict(size=1.3, outlines=True)))
    code, r = run(capsys, "build", str(ready / "Mein Modell.vrm"), "-o", str(ready / "q"), "--recipe", str(recipe), "--size", "1.0", "--no-outline", "--no-preview")
    assert code == 0
    kept = json.loads((ready / "q" / "recipe.json").read_text(encoding="utf-8"))
    assert kept["size"] == 1.0 and kept["outlines"] is False


def test_skill_install(capsys, tmp_path):
    code, r = run(capsys, "skill", "--dir", str(tmp_path))
    assert code == 0 and (tmp_path / "dimask-character" / "SKILL.md").is_file()
    assert run(capsys, "skill", "--dir", str(tmp_path))[0] == 1
    assert run(capsys, "skill", "--dir", str(tmp_path), "--force")[0] == 0
    (tmp_path / "dimask-character" / "SKILL.md").write_text("name: other")
    assert run(capsys, "skill", "--dir", str(tmp_path), "--force")[0] == 1


def test_skill_mentions_only_real_commands_and_keys():
    import re

    from dimask.pack import RECIPE

    known = set(cli.parser()._subparsers._group_actions[0].choices)
    for f in cli.skill_source().rglob("*.md"):
        text = f.read_text(encoding="utf-8")
        assert set(re.findall(r"(?m)^dimask ([a-z]+)|`dimask ([a-z]+)", text)) and {a or b for a, b in re.findall(r"(?m)^dimask ([a-z]+)|`dimask ([a-z]+)", text)} <= known, f
    table = (cli.skill_source() / "references" / "recipe.md").read_text(encoding="utf-8")
    assert set(re.findall(r"(?m)^\| `(\w+)` \|", table)) == set(RECIPE)
