"""Expression mapping: which of the character's morphs follow which of the 52 tracked face scores.

The app tracks a real face as the 52 ARKit-style scores in ARKIT. A character pack carries a small
set of morph targets plus `mapping.tsv`, the rule table the app's HeadMotion class evaluates:

    target <TAB> rate (1/s) <TAB> source:gain[:offset] ... !source:gain[:offset] ... <TAB> label

`source` terms add up, `!source` terms multiply by (1 - x).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .model import Model

ARKIT = """_neutral browDownLeft browDownRight browInnerUp browOuterUpLeft browOuterUpRight cheekPuff
cheekSquintLeft cheekSquintRight eyeBlinkLeft eyeBlinkRight eyeLookDownLeft eyeLookDownRight eyeLookInLeft
eyeLookInRight eyeLookOutLeft eyeLookOutRight eyeLookUpLeft eyeLookUpRight eyeSquintLeft eyeSquintRight
eyeWideLeft eyeWideRight jawForward jawLeft jawOpen jawRight mouthClose mouthDimpleLeft mouthDimpleRight
mouthFrownLeft mouthFrownRight mouthFunnel mouthLeft mouthLowerDownLeft mouthLowerDownRight mouthPressLeft
mouthPressRight mouthPucker mouthRight mouthRollLower mouthRollUpper mouthShrugLower mouthShrugUpper
mouthSmileLeft mouthSmileRight mouthStretchLeft mouthStretchRight mouthUpperUpLeft mouthUpperUpRight
noseSneerLeft noseSneerRight""".split()
LOOKS = [n for n in ARKIT if n.startswith("eyeLook")]

# Same normalisation as the built-in character: resting level of the lids, population ranges.
NORMALISE = """~eyeBlinkLeft\t0.03\t0.40\t0.62
~eyeBlinkRight\t0.03\t0.40\t0.62
@eyeLookOutLeft\t0.06\t0.70\t0.9
@eyeLookOutRight\t0.06\t0.70\t0.9
@eyeLookInLeft\t0.06\t0.70\t0.9
@eyeLookInRight\t0.06\t0.70\t0.9
@eyeLookUpLeft\t0.06\t0.50\t0.9
@eyeLookUpRight\t0.06\t0.50\t0.9
@eyeLookDownLeft\t0.08\t0.70\t0.9
@eyeLookDownRight\t0.08\t0.70\t0.9
@eyeWideLeft\t0.03\t0.35\t0.8
@eyeWideRight\t0.03\t0.35\t0.8
@jawOpen\t0.02\t0.50\t0.75
@mouthFunnel\t0.05\t0.50\t1.0
@mouthPucker\t0.08\t0.65\t1.0
@mouthSmileLeft\t0.02\t0.60\t0.9
@mouthSmileRight\t0.02\t0.60\t0.9
@browInnerUp\t0.03\t0.60\t1.0
@browOuterUpLeft\t0.02\t0.50\t1.0
@browOuterUpRight\t0.02\t0.50\t1.0"""

_LID = "!eyeBlinkLeft:0.9:0.25 !eyeBlinkRight:0.9:0.25"
# channel -> (response rate, terms). {S} is Left / Right for the per-side channels.
_RULES = {
    "Blink": (52, "eyeBlink{S}:1.18:0.08 eyeWide{S}:-0.12"),
    "Wide": (36, "eyeWide{S}:1.0 eyeBlink{S}:-1.4"),
    "BrowUp": (22, "browOuterUp{S}:0.86 browInnerUp:0.34 browDown{S}:-0.6"),
    "BrowDown": (22, "browDown{S}:0.8 browOuterUp{S}:-0.45"),
    "BrowSad": (22, "browInnerUp:0.42 browDown{S}:-0.25"),
    "Smile": (22, "mouthSmile{S}:1.0 mouthFrown{S}:-0.75"),
    "Frown": (22, "mouthFrown{S}:0.94 mouthSmile{S}:-0.9"),
    "A": (31, "jawOpen:1.0 !mouthClose:1 !mouthFunnel:0.68 !mouthPucker:0.75"),
    "I": (29, "mouthStretchLeft:0.4 mouthStretchRight:0.4 !mouthClose:1 !mouthPucker:1"),
    "U": (29, "mouthPucker:0.9 !mouthClose:0.76"),
    "O": (29, "mouthFunnel:0.95 !mouthClose:1 !mouthPucker:0.85"),
    "GazeL": (25, "eyeLookOutLeft:0.58 eyeLookInRight:0.58 eyeLookInLeft:-0.52 eyeLookOutRight:-0.52 " + _LID),
    "GazeR": (25, "eyeLookInLeft:0.58 eyeLookOutRight:0.58 eyeLookOutLeft:-0.52 eyeLookInRight:-0.52 " + _LID),
    "GazeU": (25, "eyeLookUpLeft:0.58 eyeLookUpRight:0.58 eyeLookDownLeft:-0.52 eyeLookDownRight:-0.52 " + _LID),
    "GazeD": (25, "eyeLookDownLeft:0.58 eyeLookDownRight:0.58 eyeLookUpLeft:-0.52 eyeLookUpRight:-0.52 " + _LID),
}
SIDED = ["Blink", "Wide", "BrowUp", "BrowDown", "BrowSad", "Smile", "Frown"]
CHANNELS = [c + s for c in SIDED for s in "LR"] + ["A", "I", "U", "O", "GazeL", "GazeR", "GazeU", "GazeD"]

# Where each channel comes from, best first: `=x` VRM expression, `=x@region` only that region of it,
# anything else a normalised morph name (see `norm`). Regions keep a full-face expression from
# moving the parts another channel already drives.
_SOURCES = {
    "Blink": ["=blink", "fcleyeclose", "まばたき", "blink", "eyeclose", "eyesclosed", "eyesclose", "vrcblink", "眨眼", "闭眼"],
    "Wide": ["fcleyesurprised", "fcleyespread", "びっくり", "eyewide", "eyeopen", "瞪眼", "=surprised@eyes", "=Surprised@eyes"],
    "BrowUp": ["fclbrwsurprised", "上", "眉上", "browup", "eyebrowup", "browsup", "=surprised@brow", "=Surprised@brow"],
    "BrowDown": ["fclbrwangry", "怒り", "下", "眉下", "browdown", "eyebrowdown", "browsdown", "browangry", "=angry@brow"],
    "BrowSad": ["fclbrwsorrow", "困る", "悲し", "悲しい", "browsad", "=sad@brow"],
    "Smile": ["口角上げ", "fclmthfun", "mouthsmile", "smile", "=relaxed@mouth", "=happy@mouth"],
    "Frown": ["口角下げ", "fclmthsorrow", "mouthfrown", "=sad@mouth"],
    "A": ["=aa", "あ", "fclmtha", "vaa", "mouthopen", "jawopen", "aa", "mtha"],
    "I": ["=ih", "い", "fclmthi", "vih", "ih"],
    "U": ["=ou", "う", "fclmthu", "vou", "ou"],
    "O": ["=oh", "お", "fclmtho", "voh", "oh"],
    "GazeL": ["=lookLeft"],
    "GazeR": ["=lookRight"],
    "GazeU": ["=lookUp"],
    "GazeD": ["=lookDown"],
}
_ONE_SIDE = {
    "BlinkL": ["=blinkLeft", "fcleyeclosel", "blinkl", "blinkleft", "eyeclosel", "winkl", "ウィンク2", "ウィンク"],
    "BlinkR": ["=blinkRight", "fcleyecloser", "blinkr", "blinkright", "eyecloser", "winkr", "ウィンク2右", "ウィンク右"],
}
_WIDTH = str.maketrans("ｳｨﾝｸ２", "ウィンク2")


def norm(name: str) -> str:
    """Spelling-independent morph name: `Face.M_F00_Fcl_EYE_Close_L` -> `fcleyeclosel`."""
    n = name.translate(_WIDTH)
    found = re.search(r"(?i)fcl_[a-z]+_.*$", n)
    n = found.group(0) if found else re.split(r"[.|:/]", n)[-1]
    return re.sub(r"[\s_\-()（）]", "", n).lower()


@dataclass
class Term:
    morph: str
    weight: float
    region: str = ""  # "", "L", "R", "eyes", "brow", "mouth" or combinations like "L+brow"


@dataclass
class Plan:
    """target name -> what to bake into it, and the rule lines that drive it."""

    style: str  # "arkit", "basic" or "static"
    targets: dict[str, list[Term]] = field(default_factory=dict)
    rules: list[str] = field(default_factory=list)
    sources: dict[str, str] = field(default_factory=dict)
    gaze_bones: bool = False
    blink: list[Term] = field(default_factory=list)  # both lids, used to locate the eyes

    def table(self, title: str) -> str:
        safe = re.sub(r"[\r\n\t]+", " ", title)
        return "\n".join([f"# {safe} · generated by dimask ({self.style})", NORMALISE, *self.rules]) + "\n"


def _arkit(model: Model) -> dict[str, str]:
    """ARKit score name -> morph id, for the usual spellings (eyeBlinkLeft, eyeBlink_L, EyeBlinkLeft)."""
    wanted = {}
    for name in ARKIT[1:]:
        k = name.lower()
        wanted[k] = name
        for side, short in (("left", "l"), ("right", "r")):
            if k.endswith(side) and k not in ("jawleft", "jawright", "mouthleft", "mouthright"):
                wanted[k[: -len(side)] + short] = name
    out: dict[str, str] = {}
    for key, name in model.morph_names.items():
        hit = wanted.get(norm(name))
        if hit:
            out.setdefault(hit, key)
    for name, binds in model.expressions.items():  # Perfect Sync models expose them as expressions
        hit = wanted.get(norm(name))
        if hit and hit not in out and len(binds) == 1:
            out[hit] = binds[0][0]
    return out


def _usable(model: Model, terms: list[Term]) -> bool:
    return any(t.morph in p.morphs for t in terms for p in model.parts)


def _find(model: Model, names: dict[str, str], wanted: list[str]) -> tuple[list[Term], str] | None:
    for w in wanted:
        if w.startswith("="):
            key, _, region = w[1:].partition("@")
            if key in model.expressions:
                terms = [Term(m, v, region) for m, v in model.expressions[key]]
                if _usable(model, terms):
                    return terms, f"expression {key}" + (f" ({region} only)" if region else "")
        elif w in names and _usable(model, [Term(names[w], 1.0)]):
            return [Term(names[w], 1.0)], f"morph {model.morph_names[names[w]]}"
    return None


def _join(region: str, side: str) -> str:
    return f"{side}+{region}" if region else side


def rule(channel: str, label: str) -> str:
    base, side = (channel[:-1], channel[-1]) if channel[:-1] in SIDED else (channel, "")
    rate, terms = _RULES[base]
    return f"{channel}\t{rate}\t{terms.replace('{S}', 'Left' if side == 'L' else 'Right')}\t{label}"


def _by_name(model: Model, name: str) -> str:
    if name in model.morph_names:
        return name
    hits = [k for k, v in model.morph_names.items() if v == name] or \
           [k for k, v in model.morph_names.items() if norm(v) == norm(name)]
    if not hits:
        from . import DimaskError
        raise DimaskError(f"the recipe names a morph the model does not have: {name}", "`dimask inspect` lists the morph names")
    return hits[0]


def plan(model: Model, overrides: dict | None = None, style: str = "auto") -> Plan:
    """Chooses the morphs. `overrides`: channel -> [[morph name, weight, region?], ...] or null to drop it."""
    names: dict[str, str] = {}
    for key, name in model.morph_names.items():
        names.setdefault(norm(name), key)
    have = _arkit(model)
    eyes = {"leftEye", "rightEye"} <= set(model.roles)
    result = Plan("basic", gaze_bones=eyes)
    blink = _find(model, names, _SOURCES["Blink"])
    if blink:
        result.blink = blink[0]
    # A model with fewer ARKit shapes still uses them when it has the essential ones and no vowels.
    essential = {"eyeBlinkLeft", "eyeBlinkRight", "jawOpen"} <= set(have) and not _find(model, names, ["=aa", "あ", "fclmtha", "vaa"])
    if style == "arkit" or (style == "auto" and (len(have) >= 40 or essential)):
        result.style = "arkit"
        for name in ARKIT[1:]:
            if name in have and not (name == "mouthClose"):
                result.targets[name] = [Term(have[name], 1.0)]
                result.sources[name] = f"morph {model.morph_names[have[name]]}"
        result.blink = [Term(have[n], 1.0) for n in ("eyeBlinkLeft", "eyeBlinkRight") if n in have] or result.blink
        if all(n in result.targets for n in LOOKS):
            result.gaze_bones = False
        else:
            for n in LOOKS:
                result.targets.pop(n, None)
                result.sources.pop(n, None)
        for name in result.targets:
            terms = f"{name}:1.0"
            rate = 52 if "Blink" in name else 36 if "Wide" in name else 25 if name in LOOKS else 22 if name.startswith("brow") else 31
            if "Blink" in name:
                terms = f"{name}:1.18:0.08"
            elif name in LOOKS:
                terms += " " + _LID
            elif name == "jawOpen":
                terms += " !mouthClose:1"
            result.rules.append(f"{name}\t{rate}\t{terms}\t{name}")
    else:
        for base in SIDED:
            for side in "LR":
                found = _find(model, names, _ONE_SIDE.get(base + side, []))
                word, mark = ("left", "左") if side == "L" else ("right", "右")
                spelled = [w + tail for w in _SOURCES[base] if not w.startswith("=") for tail in (side.lower(), word, mark)]
                found = found or _find(model, names, spelled)
                if not found or (base == "Blink" and "ウィンク" in found[1]):
                    both = _find(model, names, _SOURCES[base])
                    if both:  # one morph for both sides: take the half on this side
                        found = [Term(t.morph, t.weight, _join(t.region, side)) for t in both[0]], both[1] + f", {word} half"
                if found:
                    result.targets[base + side], result.sources[base + side] = found
        for c in ("A", "I", "U", "O", "GazeL", "GazeR", "GazeU", "GazeD"):
            if c.startswith("Gaze") and eyes and model.meta.get("look_type") != "expression":
                continue
            found = _find(model, names, _SOURCES[c])
            if found:
                result.targets[c], result.sources[c] = found
        if any(c.startswith("Gaze") for c in result.targets):
            result.gaze_bones = False
        result.rules = [rule(c, result.sources[c]) for c in CHANNELS if c in result.targets]
    for channel, terms in (overrides or {}).items():
        if channel not in CHANNELS and channel not in ARKIT[1:]:
            from . import DimaskError
            raise DimaskError(f"unknown channel in the recipe: {channel}", "channels: " + ", ".join(CHANNELS))
        result.rules = [r for r in result.rules if not r.startswith(channel + "\t")]
        result.targets.pop(channel, None)
        result.sources.pop(channel, None)
        if terms:
            result.targets[channel] = [Term(_by_name(model, str(t[0])), float(t[1]) if len(t) > 1 else 1.0, t[2] if len(t) > 2 else "") for t in terms]
            result.sources[channel] = "recipe: " + ", ".join(str(t[0]) for t in terms)
            result.rules.append(rule(channel, "recipe") if channel in CHANNELS else f"{channel}\t31\t{channel}:1.0\trecipe")
    if result.gaze_bones:
        for c in ("GazeL", "GazeR", "GazeU", "GazeD"):
            result.sources[c] = "eye bones"
            result.rules.append(rule(c, "eye bones"))
    if not result.rules:
        result.style = "static"
    return result


def presets(targets: list[str]) -> dict[str, dict[str, float]]:
    """Weights the app shows for its "眨眼" and "微笑" preview buttons."""
    def pick(options: list[dict[str, float]]) -> dict[str, float]:
        for o in options:
            hit = {k: v for k, v in o.items() if k in targets}
            if hit:
                return hit
        return {}

    return {
        "blink": pick([{"BlinkL": 1.0}, {"eyeBlinkLeft": 1.0}]),
        "smile": pick([{"SmileL": 0.85, "SmileR": 0.85, "A": 0.4},
                       {"mouthSmileLeft": 0.85, "mouthSmileRight": 0.85, "jawOpen": 0.3}, {"A": 0.5}]),
    }
