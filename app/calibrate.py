"""Articulator - your printer's own numbers.

The book says a ball joint needs a 0.25 mm air gap. Your printer's real number is
whatever the test strip shows. This module makes the test strips, remembers the
number you report, and hands it out as the default for every joint from then on.

The numbers live in one small text file, calibration.yaml, in the Articulator folder.
"""
from __future__ import annotations

import datetime
import io
import os
from pathlib import Path

import numpy as np
from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap

ROOT = Path(__file__).resolve().parent.parent
FILE = ROOT / "calibration.yaml"            # the numbers you found
FOLDER = ROOT / "calibration"               # the test strips to print

# The starting values. The first four are air gaps in mm per side; "catch" is how far a door catch's bump sticks out.
BOOK = {"ball": 0.25, "hinge": 0.25, "axle": 0.40, "fit": 0.15, "catch": 0.5}
WORDS = {"ball": "ball joints", "hinge": "hinges", "axle": "wheels and axles", "fit": "push-together parts", "catch": "door catches"}
LOWEST, HIGHEST = 0.05, 1.0                 # a gap outside this is a typing mistake
LIMITS = {"catch": (0.1, 1.5)}              # ...and a catch bump outside this
SIZES = ("catch",)                          # numbers that are a size, not an air gap: PETG does not change them
STRIP_FOR = {"catch": "fit"}                # the catch test lives on the push-fit strip
PETG_EXTRA = 0.08                           # PETG needs this much more gap per side than PLA
MATERIALS = ("PLA", "PETG")
STRIP_TOLERANCE = 0.005                     # mm - how closely the strip's triangles follow the true curves

HEADER = """\
# Articulator - your printer's real air gaps, in mm per side, found by printing the test strips.
# Every new project starts from these. Delete a line to go back to the book number.
# The gaps are for PLA. PETG automatically gets 0.08 mm more. "catch" is a bump height, the same in any plastic.
"""


def _yaml():
    y = YAML()
    y.width = 200
    return y


def saved() -> dict:
    """The numbers you have typed in so far. Empty until a strip has been printed and reported."""
    try:
        doc = _yaml().load(FILE.read_text(encoding="utf-8-sig"))
    except Exception:                                   # no file yet, or it was damaged: fall back to the book
        return {}
    if not isinstance(doc, dict):
        return {}
    out = {}
    for kind, value in doc.items():
        if kind in BOOK and isinstance(value, (int, float)) and not isinstance(value, bool) and limits(kind)[0] <= value <= limits(kind)[1]:
            out[kind] = float(value)
    return out


def limits(kind):
    """The smallest and biggest value that makes sense for this number."""
    return LIMITS.get(kind, (LOWEST, HIGHEST))


_RECIPE = {}                    # while a recipe is being built: the gaps it says it was made with (a reprint comes out the same)


def current() -> dict:
    """The gap to use for each kind of mechanism: the recipe's own number while one is being built, otherwise your number
    where you have one, the book number otherwise."""
    return {**BOOK, **saved(), **_RECIPE}


class using:
    """`with calibrate.using(resolved["calibration"]):` builds with the gaps the recipe was made with."""

    def __init__(self, values):
        self.values = {k: float(v) for k, v in (values or {}).items() if k in BOOK}

    def __enter__(self):
        self.before = dict(_RECIPE)
        _RECIPE.clear()
        _RECIPE.update(self.values)
        return self

    def __exit__(self, *exc):
        _RECIPE.clear()
        _RECIPE.update(self.before)
        return False


def strips() -> dict:
    """Every test strip the tool can make, by the number it calibrates."""
    from mechanisms import all_mechanisms
    out = {}
    for m in all_mechanisms().values():
        if hasattr(m, "CALIBRATES"):
            out[m.CALIBRATES] = m
            for extra in getattr(m, "ALSO_CALIBRATES", []):
                out[extra] = m
    return out


def strip_kind(kind):
    """Which strip finds this number: usually its own, but the door catch is tested on the push-fit strip."""
    return STRIP_FOR.get(kind, kind)


def strip_files(kind):
    base = FOLDER / f"{strip_kind(kind)}_strip"
    return {"stl": base.with_suffix(".stl"), "step": base.with_suffix(".step"),
            "how_to": FOLDER / f"{strip_kind(kind)}_strip_how_to.txt"}


def status() -> list:
    """One entry per kind of mechanism, for the page and the command line."""
    mine = saved()
    try:
        can_make = set(strips())
    except Exception:
        can_make = set()
    return [{"kind": kind, "words": WORDS[kind], "book": BOOK[kind], "value": mine.get(kind, BOOK[kind]),
             "petg": round(mine.get(kind, BOOK[kind]) + (0 if kind in SIZES else PETG_EXTRA), 3), "calibrated": kind in mine,
             "is_gap": kind not in SIZES, "strip": strip_kind(kind),
             "has_strip": kind in can_make, "strip_made": strip_files(kind)["stl"].exists()} for kind in BOOK]


def check(kind, value, material="PLA"):
    """Turn what was typed into the number to save. Raises ValueError with a plain reason if it can't be right."""
    if kind not in BOOK:
        raise ValueError(f"I don't have a calibration called '{kind}'. The ones I know are: {', '.join(BOOK)}.")
    try:
        value = float(str(value).strip().replace(",", "."))
    except (TypeError, ValueError):
        raise ValueError("Type the number printed on the joint that moved best, like 0.3.") from None
    material = str(material or "PLA").upper()
    if material not in MATERIALS:
        raise ValueError("The plastic should be PLA or PETG.")
    lowest, highest = limits(kind)
    if kind in SIZES:
        if not lowest <= value <= highest:
            raise ValueError(f"The catch height should be between {lowest:g} and {highest:g} mm. The numbers on the strip look like 0.5.")
        return round(value, 3), material
    if value > 5:                                       # someone typed 30 meaning 0.30
        raise ValueError(f"{value:g} mm is far too big for an air gap. The numbers on the strip look like 0.30.")
    if not lowest <= value <= highest:
        raise ValueError(f"The gap should be between {lowest:g} and {highest:g} mm. The numbers on the strip look like 0.30.")
    base = value - PETG_EXTRA if material == "PETG" else value      # stored as the PLA number; PETG adds 0.08 back
    return round(max(lowest, base), 3), material


def save(kind, value, material="PLA") -> dict:
    """Remember the number from the test strip. From now on it is the default gap for that kind of joint."""
    base, material = check(kind, value, material)
    y = _yaml()
    try:
        doc = y.load(FILE.read_text(encoding="utf-8-sig"))
    except Exception:
        doc = None
    today = datetime.date.today().isoformat()
    note = f"{WORDS[kind]} - set {today} from the test strip (printed in {material})"
    if isinstance(doc, CommentedMap) and len(doc):
        doc[kind] = base                                # keep the other numbers and any notes typed by hand
        doc.yaml_add_eol_comment(note, kind)
        buf = io.StringIO()
        y.dump(doc, buf)
        text = buf.getvalue()
    else:
        text = HEADER + f"{kind}: {base:g}    # {note}\n"
    tmp = FILE.with_suffix(".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, FILE)
    return {"kind": kind, "value": base, "petg": round(base + (0 if kind in SIZES else PETG_EXTRA), 3), "material": material,
            "book": BOOK[kind], "is_gap": kind not in SIZES, "words": WORDS[kind]}


def forget(kind):
    """Go back to the book number for one kind of mechanism."""
    y = _yaml()
    try:
        doc = y.load(FILE.read_text(encoding="utf-8-sig"))
    except Exception:
        return
    if isinstance(doc, dict) and kind in doc:
        del doc[kind]
        buf = io.StringIO()
        y.dump(doc, buf)
        FILE.write_text(buf.getvalue() if len(doc) else HEADER, encoding="utf-8")


def make_strip(kind="ball", progress=lambda m: None, folder: Path | None = None) -> dict:
    """Build the test strip for one kind of mechanism and save it as STL + STEP with printing instructions.
    Returns the saved files, the strip's sizes, and a mesh of it for the 3D view."""
    from . import cad, joints
    known = strips()
    if kind not in known:
        if kind in BOOK:
            raise ValueError(f"The test strip for {WORDS[kind]} isn't built yet - it arrives in a later phase. "
                             f"So far I can make: {', '.join(known) or 'none'}.")
        raise ValueError(f"I don't have a test strip called '{kind}'. I can make: {', '.join(known) or 'none'}.")
    mech = known[kind]
    kind = mech.CALIBRATES                              # asking for the catch strip gives the push-fit strip it lives on
    progress(f"Building the test strip for {WORDS[kind]} (about half a minute)…")
    strip = getattr(mech, mech.KEYWORD)()
    files = strip_files(kind)
    if folder is not None:
        files = {k: Path(folder) / f.name for k, f in files.items()}
    progress("Saving the test strip…")
    step, stl, pieces = cad.save(cad.join(*strip.solids), files["stl"].with_suffix(""), tolerance=STRIP_TOLERANCE, angular=0.1)
    files["how_to"].write_text(mech.instructions(strip.dims, BOOK[kind]), encoding="utf-8")
    verts, faces, owner = joints.merged(pieces)
    lo, hi = verts.min(axis=0), verts.max(axis=0)
    verts = verts - np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])      # centred on the bed for the view
    return {"kind": kind, "stl": stl, "step": step, "how_to": files["how_to"], "folder": stl.parent,
            "dims": strip.dims, "size": [float(x) for x in np.round(hi - lo, 1)],
            "pieces": len(pieces), "verts": verts, "faces": faces, "owner": owner}
