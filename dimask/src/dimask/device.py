"""Headset side: copies packs over adb and talks to the running app through two small files.

    <app files>/characters/<id>/...        installed packs
    <app files>/characters/request.json    written here: {"nonce": "...", "select": "<id>" | null}
    <app files>/characters/state.json      written by the app: what is installed, shown, and any error
"""
from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

from . import DimaskError
from .pack import FILES, ID, RESERVED

PACKAGE = "local.ldk.headlab"
ACTIVITY = f"{PACKAGE}/com.pico.spatial.ml.sample.facelandmarker.platform.MainActivity"
ROOT = f"/sdcard/Android/data/{PACKAGE}/files/characters"
MIN_VERSION_CODE = 24


def find_adb() -> str:
    exe = "adb.exe" if os.name == "nt" else "adb"
    options = [shutil.which("adb")]
    for var in ("ANDROID_HOME", "ANDROID_SDK_ROOT"):
        if os.environ.get(var):
            options.append(str(Path(os.environ[var]) / "platform-tools" / exe))
    home = Path.home()
    options += [str(home / p / "platform-tools" / exe) for p in ("AppData/Local/Android/Sdk", "Library/Android/sdk", "Android/Sdk")]
    for o in options:
        if o and Path(o).is_file():
            return o
    raise DimaskError("adb was not found", "install Android platform-tools (https://developer.android.com/tools/releases/platform-tools) and add it to PATH")


class Headset:
    def __init__(self, serial: str | None = None):
        self.adb = find_adb()
        listed = self._run([self.adb, "devices"]).splitlines()[1:]
        rows = [r.split("\t") for r in listed if "\t" in r]
        ready = [s for s, state in rows if state == "device"]
        if serial:
            if serial not in ready:
                raise DimaskError(f"headset {serial} is not connected", "connected: " + (", ".join(ready) or "none"))
            self.serial = serial
        elif len(ready) == 1:
            self.serial = ready[0]
        elif ready:
            raise DimaskError("several devices are connected", "choose one with --serial: " + ", ".join(ready))
        elif any(state == "unauthorized" for _, state in rows):
            raise DimaskError("the headset has not allowed this computer yet", "put it on and accept the USB debugging prompt")
        else:
            raise DimaskError("no headset is connected", "connect it by USB and turn on USB debugging in its developer settings")

    @staticmethod
    def _run(command: list[str], timeout: float = 120) -> str:
        try:
            r = subprocess.run(command, capture_output=True, timeout=timeout)
        except subprocess.TimeoutExpired as e:
            raise DimaskError("adb did not answer in time", "reconnect the headset and try again") from e
        out = r.stdout.decode("utf-8", "replace")
        if r.returncode:
            detail = (r.stderr.decode("utf-8", "replace").strip() or out.strip()).splitlines()
            raise DimaskError("adb failed: " + (detail[-1] if detail else f"exit code {r.returncode}"))
        return out

    def _adb(self, *args: str, timeout: float = 120) -> str:
        return self._run([self.adb, "-s", self.serial, *args], timeout)

    def shell(self, *args: str) -> str:
        return self._adb("shell", " ".join(shlex.quote(a) for a in args))

    # ---- app -------------------------------------------------------------------------------

    def app_version(self) -> tuple[str, int] | None:
        text = self._adb("shell", f"dumpsys package {PACKAGE}")
        name = code = None
        for line in text.splitlines():
            line = line.strip()
            if line.startswith("versionCode=") and code is None:
                code = int(line.split("=", 1)[1].split()[0])
            elif line.startswith("versionName=") and name is None:
                name = line.split("=", 1)[1]
        return (name or "?", code) if code is not None else None

    def require_app(self) -> None:
        v = self.app_version()
        if v is None:
            raise DimaskError("次元面具 is not installed on the headset", "install the app's APK first: adb install -r <apk>")
        if v[1] < MIN_VERSION_CODE:
            raise DimaskError(f"次元面具 {v[0]} cannot load character packs", "update the app to 0.4.0 or later")
        if not self._exists(ROOT):
            raise DimaskError("the app has never been started", "open 次元面具 once on the headset (or `dimask launch`), then repeat")

    def running(self) -> bool:
        return bool(self._adb("shell", f"pidof {PACKAGE} || true").strip())

    def launch(self) -> None:
        self.shell("am", "start", "-n", ACTIVITY)

    def _exists(self, path: str) -> bool:
        return self._adb("shell", f"[ -e {shlex.quote(path)} ] && echo yes || true").strip() == "yes"

    # ---- packs -----------------------------------------------------------------------------

    def installed(self) -> list[str]:
        names = self._adb("shell", f"ls -1 {ROOT}/ 2>/dev/null || true").split()
        return sorted(n for n in names if ID.fullmatch(n) and n not in RESERVED and self._exists(f"{ROOT}/{n}/character.json"))

    def push(self, pack: Path, ident: str) -> None:
        """Copies to a temporary folder first, so the app never sees half a pack."""
        self._check(ident)
        staging = f"{ROOT}/.incoming-{ident}"
        self.shell("rm", "-rf", staging)
        self.shell("mkdir", "-p", staging)
        try:
            for f in sorted(pack.iterdir()):
                if f.name in FILES and f.name != "preview.png":
                    self._adb("push", str(f), f"{staging}/{f.name}", timeout=300)
            self.shell("rm", "-rf", f"{ROOT}/{ident}")
            self.shell("mv", staging, f"{ROOT}/{ident}")
        except DimaskError:
            self._adb("shell", f"rm -rf {shlex.quote(staging)} || true")
            raise

    def remove(self, ident: str) -> None:
        self._check(ident)
        if ident not in self.installed():
            raise DimaskError(f"{ident} is not installed", "`dimask list` shows what is")
        self.shell("rm", "-rf", f"{ROOT}/{ident}")

    @staticmethod
    def _check(ident: str) -> None:
        if not ID.fullmatch(ident) or ident in RESERVED:
            raise DimaskError(f"invalid character id: {ident}")

    # ---- conversation with the app ------------------------------------------------------------

    def state(self) -> dict | None:
        text = self._adb("shell", f"cat {ROOT}/state.json 2>/dev/null || true").strip()
        try:
            return json.loads(text) if text else None
        except ValueError:
            return None  # caught in the middle of a write

    def request(self, select: str | None, wait: float = 45) -> dict:
        """Asks the app to rescan (and show `select`); returns its state once it has answered."""
        nonce = uuid.uuid4().hex[:12]
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "request.json"
            f.write_text(json.dumps(dict(nonce=nonce, select=select)), encoding="utf-8")
            self._adb("push", str(f), f"{ROOT}/request.tmp")
        self.shell("mv", f"{ROOT}/request.tmp", f"{ROOT}/request.json")
        if not self.running():
            self.launch()
        end = time.monotonic() + wait
        last, awake = None, 0.0
        while time.monotonic() < end:
            # A headset that nobody wears falls asleep within seconds, and the app then stands still.
            if time.monotonic() - awake > 5:
                self._adb("shell", "cmd power wakeup || true")
                awake = time.monotonic()
            last = self.state() or last
            if last and last.get("nonce") == nonce and not last.get("busy"):
                return last
            time.sleep(1)
        if last and last.get("live"):
            raise DimaskError("the app is in live mode, so it keeps the current character",
                              "press 结束换脸 in the app; the change is applied right after that")
        raise DimaskError("the app did not answer",
                          "wake the headset, open 次元面具 and keep it in front, then run `dimask select <id>`")

    def screenshot(self, target: Path) -> Path:
        cli = shutil.which("pico-cli")
        if not cli:
            raise DimaskError("pico-cli is needed for headset screenshots", "npm install -g @picoxr/pico-cli, or take one on the headset")
        target.parent.mkdir(parents=True, exist_ok=True)
        self._run([cli, "capture", "screenshot", "--out", str(target)], 60)
        if not target.is_file():
            raise DimaskError("no screenshot was written", "wake the headset and keep the app in front")
        return target
