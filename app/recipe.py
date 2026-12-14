"""Articulator - the recipe file.

A project is one human-readable YAML file. It is the source of truth: the 3D view
shows what the recipe says, and anything changed in the 3D view is written back here.

This module reads a recipe, checks it, explains problems in plain English with the
line number, fills in defaults for anything left out, and writes changes back
without disturbing the comments or layout the owner typed.
"""
from __future__ import annotations

import difflib
import re
import io
import os
from pathlib import Path

from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap, CommentedSeq
from ruamel.yaml.error import MarkedYAMLError, YAMLError

from . import calibrate, repair

CALIBRATION_DEFAULTS = calibrate.BOOK   # the book numbers; your own numbers (calibration.yaml) replace them
PRINTER_DEFAULTS = {"bed": [256, 256, 256], "material": "PLA", "nozzle": 0.4, "bridge": 8.0}
DEFAULT_LONGEST_MM = 100.0          # a fresh model is sized so its longest side is this
MIN_BALL_MM = 4.0                   # smallest ball joint we will ever make
MIN_SOCKET_WALL_MM = 1.6            # wall needed around a socket

TOP_KEYS = ["project", "scale", "printer", "calibration", "kit", "parts"]
MESH_KEYS = ["id", "type", "file", "height", "up", "front", "mode", "repair", "sculpt", "edits", "colors", "keyring", "smooth", "hollow", "joints"]
COLOR_KEYS = ["picture", "count", "depth", "change", "merge", "paint"]
MODES = ["flexi", "assembly"]       # flexi = one print that comes off the bed moving; assembly = parts that snap together
MODE_JOINT = {"flexi": "ball", "assembly": "snap"}      # the joint each mode uses unless a joint says otherwise
DIRECTIONS = ["x", "y", "z", "-x", "-y", "-z", "+x", "+y", "+z"]
JOINT_KEYS = ["id", "type", "at", "axis", "d", "clearance", "gap", "swing", "lip", "flip", "bends", "belly"]
JOINT_BELLY = ["open", "closed"]   # a flexi joint: open underneath (the classic) or a closed belly (the lifted eye)
JOINT_TYPES = ["ball", "snap", "flexi", "hinge", "dome", "spring", "bobble", "belt"]
# flexi: the pin-in-a-hood hinge for flat critters; hinge: a knee or elbow; dome: a printed-in-place ball as big as the body
# allows; spring: a springy zig-zag middle (one piece); bobble: a wobbly head on a thin post; belt: the belt becomes its
# own piece with a ball joint at each edge
SPINE_TYPES = ["ball", "snap", "flexi", "hinge", "dome", "spring"]   # the kinds that can go along a body by themselves
SPINE_KEYS = ["auto_spine", "along", "type", "figure"]
SPINE_ALONG = ["auto", "front-to-back", "side-to-side", "up-and-down"]
SPINE_MOST = 20                     # more automatic joints than this is a typing mistake
# name -> (lowest, highest, example)
JOINT_NUMBERS = {"clearance": (0, 1.0, 0.25), "gap": (0.3, 3.0, 0.8), "swing": (0, 150, 20), "lip": (2, 20, 10)}
BALL_SWING_MOST = 45          # a ball (or a flexi tongue) can't bend further than this; a hinge goes to 150
JOINT_BENDS = ["back", "front", "out"]   # which way a hinge folds: back (a knee), front (an elbow) or out to the side (a shoulder)
LATER_TYPES = ["hinge", "hitch"]
PANEL_KEYS = {
    "wall_panel": ["id", "type", "size", "openings", "gable", "plain", "count", "color", "trim"],
    "floor_panel": ["id", "type", "size", "plain", "count", "color"],
    "roof_panel": ["id", "type", "length", "span", "pitch", "overhang", "thickness", "count", "color"],
    "ridge": ["id", "type", "length", "pitch", "leg", "thickness", "count", "color"],
    "base_plate": ["id", "type", "room", "margin", "thickness", "grid", "count", "color"],
    "corner_post": ["id", "type", "height", "leg", "thickness", "count", "color"],
}
HINGED_KEYS = ["id", "type", "fits", "hinge", "catch", "side", "color"]
SLOT_WORDS = {"color": "the filament this part prints in", "trim": "the filament for the frame round each opening, and for the doors",
              "wheel_color": "the filament the wheels print in", "hubcap_color": "the filament the hubcaps print in"}
HINGE_DEFAULTS = {"knuckles": 0, "barrel_d": 4.0, "clearance": None, "tight": None, "bore_comp": 0.1, "stop": 110.0}
DOOR_SIDES = ["left", "right"]
OPENING_KEYS = ["type", "at", "size"]
OPENING_TYPES = ["door", "half_door", "window", "arch"]
PANEL_EDGES = ["top", "right", "bottom", "left"]
# part type -> name -> (lowest, highest, example, what it is)
PANEL_NUMBERS = {
    "wall_panel": {"gable": (10, 60, 35, "the roof pitch in degrees")},
    "floor_panel": {},
    "roof_panel": {"length": (16, 240, 96, "the building's length in mm"), "span": (32, 250, 96, "the gable walls' width in mm"),
                   "pitch": (10, 60, 35, "the roof pitch in degrees"), "overhang": (0, 30, 8, "how far the roof sticks out in mm"),
                   "thickness": (2, 12, 4, "the thickness in mm")},
    "ridge": {"length": (16, 250, 112, "the length in mm"), "pitch": (10, 60, 35, "the roof pitch in degrees"),
              "leg": (5, 30, 10, "the width of each side in mm"), "thickness": (1.2, 4, 1.6, "the thickness in mm")},
    "base_plate": {"margin": (6, 60, 16, "how far the plate goes beyond the walls in mm"), "thickness": (3, 12, 4, "the thickness in mm")},
    "corner_post": {"height": (16, 250, 64, "the height in mm"), "leg": (5, 30, 10, "the width of each side in mm"),
                    "thickness": (1.2, 4, 1.6, "the thickness in mm")},
}
CHASSIS_KEYS = ["id", "type", "size", "thickness", "wheels", "wheel_d", "wheel_w", "tread", "hubcap", "axles", "kids_toy", "axle_d", "clearance",
                "color", "wheel_color", "hubcap_color"]
WHEEL_SET_KEYS = ["id", "type", "count", "wheel_d", "wheel_w", "tread", "hubcap", "axle_d", "color", "hubcap_color"]
TREADS = ["smooth", "grooved", "lug"]
AXLE_KINDS = ["print-in-place", "snap-on"]
# name -> (lowest, highest, example, what it is)
ROLLING_NUMBERS = {
    "thickness": (2, 12, 4, "how thick the deck is in mm"),
    "wheel_d": (8, 120, 16, "the wheel's diameter in mm"),
    "wheel_w": (4, 40, 8, "the wheel's width in mm"),
    "axle_d": (2, 20, 4, "the axle's diameter in mm"),
    "clearance": (0.05, 1.0, 0.4, "the air gap round the axle in mm"),
}

CHASSIS_TEMPLATE = """\
# Articulator recipe. This file IS the project.
# Edit it in Notepad and save - the 3D view reloads by itself.
# Anything you delete falls back to the default.

project: {project}

printer:
  bed: [256, 256, 256]       # build space in mm
  material: PLA
  nozzle: 0.4
  bridge: 8                  # widest unsupported roof (mm) your printer copes with before it sags

# The joint gaps (mm per side) this project was built with, so a reprint next year comes out the same.
calibration:
  ball: {ball}
  hinge: {hinge}
  axle: {axle}
  fit: {fit}
  catch: {catch}

parts:
  - id: {part_id}
    type: chassis              # a flat deck on wheels. It prints deck downwards and is turned over to roll
    size: [90, 46]             # the deck: length and width in mm
    thickness: 4               # how thick the deck is, mm
    wheels: 4                  # 4 or 6
    wheel_d: 16                # wheel diameter, mm
    wheel_w: 8                 # wheel width, mm
    tread: smooth              # the tyre: smooth, grooved or lug
    hubcap: yes                # a shallow recess in each wheel's outer face, for a second colour
    axles: print-in-place      # print-in-place (one print that rolls) or snap-on (separate axles: stronger)
    kids_toy: no               # yes = snap-on wheels unless the line above says otherwise
"""
DOOR_KEYS = ["id", "type", "size", "thickness", "frame", "hinge"]
HINGE_KEYS = ["style", "knuckles", "barrel_d", "clearance", "tight", "bore_comp", "stop"]
HINGE_STYLES = ["knuckle"]
DOOR_DEFAULTS = {"size": [30.0, 40.0], "thickness": 4.0, "frame": 8.0}
# name -> (lowest, highest, example, what it is)
HINGE_NUMBERS = {
    "barrel_d": (2, 20, 4, "the outside diameter of the knuckles in mm"),
    "clearance": (0.05, 1.0, 0.25, "the air gap between pin and hole in mm"),
    "tight": (0.05, 0.5, 0.12, "the air gap at the ends of each knuckle on a long hinge, in mm"),
    "bore_comp": (0, 0.5, 0.1, "the extra added to the hole's diameter in mm"),
    "stop": (20, 175, 110, "how far the door can open, in degrees"),
}

DESIGN_TEMPLATE = """\
# Articulator recipe. This file IS the project.
# Edit it in Notepad and save - the 3D view reloads by itself.
# Anything you delete falls back to the default.

project: {project}

printer:
  bed: [256, 256, 256]       # build space in mm
  material: PLA
  nozzle: 0.4
  bridge: 8                  # widest unsupported roof (mm) your printer copes with before it sags

# The joint gaps (mm per side) this project was built with, so a reprint next year comes out the same.
calibration:
  ball: {ball}
  hinge: {hinge}
  axle: {axle}
  fit: {fit}
  catch: {catch}

parts:
  - id: {part_id}
    type: design               # built from exact shapes on the shape board
    shapes: []                 # each: shape, size [mm], at [x, y, height off the bed], turn (degrees), hole (yes/no)
"""

DOOR_TEMPLATE = """\
# Articulator recipe. This file IS the project.
# Edit it in Notepad and save - the 3D view reloads by itself.
# Anything you delete falls back to the default.

project: {project}

printer:
  bed: [256, 256, 256]       # build space in mm
  material: PLA
  nozzle: 0.4
  bridge: 8                  # widest unsupported roof (mm) your printer copes with before it sags

# The joint gaps (mm per side) this project was built with, so a reprint next year comes out the same.
calibration:
  ball: {ball}
  hinge: {hinge}
  axle: {axle}
  fit: {fit}
  catch: {catch}

parts:
  - id: {part_id}
    type: test_door            # a small flat door in a frame, joined by a print-in-place hinge
    size: [30, 40]             # the door: width and height in mm
    thickness: 4               # how thick the panel is, mm
    frame: 8                   # width of the frame around the door, mm
    hinge:
      style: knuckle           # barrel and pin printed together
      barrel_d: 4              # outside diameter of the knuckles, mm
      bore_comp: 0.1           # extra on the hole: a hole printed on its side comes out squashed, not round
      stop: 110                # the door cannot open further than this, degrees
"""

# name -> (kind, lowest, highest)
REPAIR_RULES = {
    "triangles": ("whole", 5_000, 2_000_000),
    "junk_percent": ("number", 0, 50),
    "remesh": ("choice", ["auto", "always", "never"], None),
    "remesh_detail": ("whole", 100, 600),
    "flatten_bottom": ("number_or_auto", 0, 5),   # or auto: just enough for every foot, fin and paw to touch; or back: a lying figure's back cut flat
    "thin_wall": ("number", 0.4, 5),
    "thicken_thin_walls": ("yesno", None, None),
    "touch_gap": ("number", 0, 3),
}

TEMPLATE = """\
# Articulator recipe. This file IS the project.
# Edit it in Notepad and save - the 3D view reloads by itself.
# Anything you delete falls back to the default.

project: {project}

printer:
  bed: [256, 256, 256]       # build space in mm
  material: PLA
  nozzle: 0.4
  bridge: 8                  # widest unsupported roof (mm) your printer copes with before it sags

# The joint gaps (mm per side) this project was built with, so a reprint next year comes out the same.
calibration:
  ball: {ball}
  hinge: {hinge}
  axle: {axle}
  fit: {fit}
  catch: {catch}

parts:
  - id: {part_id}
    type: mesh
    file: {file}
    height: {height}             # real height in mm
    up: {up}                    # which direction in the file points up
    front: {front}                 # which direction in the file is the front
    repair:
      triangles: 150000        # workable triangle count after simplifying
      junk_percent: 1          # remove floating crumbs smaller than this % of the main body
      remesh: auto             # heavy rebuild of the whole skin: auto, always or never
      remesh_detail: 400       # grid cells along the longest side when rebuilding
      flatten_bottom: 0.5      # mm shaved off the underside so it sits flat on the bed (0 = off, auto = just enough for every foot)
      thin_wall: 1.2           # flag walls thinner than this many mm
      thicken_thin_walls: no   # yes = bulk thin walls up to thin_wall
      touch_gap: 0.4           # flag facing surfaces closer together than this many mm
"""


def _yaml():
    y = YAML()
    y.preserve_quotes = True
    y.width = 200
    y.indent(mapping=2, sequence=4, offset=2)
    return y


def _line(node, key=None, index=None):
    """1-based line number of a key or list item, or None."""
    try:
        if key is not None:
            return node.lc.key(key)[0] + 1
        if index is not None:
            return node.lc.item(index)[0] + 1
        return node.lc.line + 1
    except Exception:
        return None


def _problem(line, text, level="error"):
    return {"line": line, "text": text, "level": level}


def _is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _yes_no(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, str) and v.strip().lower() in ("yes", "y", "true", "on"):
        return True
    if isinstance(v, str) and v.strip().lower() in ("no", "n", "false", "off"):
        return False
    return None


def _unknown(node, key, allowed, what):
    guess = difflib.get_close_matches(str(key), allowed, n=1, cutoff=0.6)
    hint = f" Did you mean '{guess[0]}'?" if guess else f" The words I know here are: {', '.join(allowed)}."
    return _problem(_line(node, key=key), f"I don't know the {what} '{key}'.{hint}")


def _read_slots(node, keys, entry, what, problems):
    """Read filament numbers (1 to 8) from a part or kit into `entry`."""
    for key in keys:
        if key in node and node[key] is not None:
            n = node[key]
            if not (_is_number(n) and float(n) == int(n) and 1 <= n <= 8):
                words = SLOT_WORDS.get(key, "a filament number")
                problems.append(_problem(_line(node, key=key), f"{what}: '{key}' is {words} - a whole number from 1 to 8."))
            else:
                entry[key] = int(n)


def _three_numbers(value):
    return isinstance(value, list) and len(value) == 3 and all(_is_number(v) for v in value)


def _read_joints(part, pid, problems, usual="ball"):
    """Check the joints of one mesh part. Returns (the usable hand-placed ones, the automatic-spine
    request or None); adds any mistakes to `problems`."""
    joints = part["joints"]
    if not isinstance(joints, list):
        problems.append(_problem(_line(part, key="joints"), "'joints' should be a list, with each joint starting '- id: some_name' on the lines below."))
        return [], None
    out, seen, spine = [], {}, None
    for i, j in enumerate(joints):
        line = _line(joints, index=i)
        if not isinstance(j, dict):
            problems.append(_problem(line, "Each joint should start with '- id: some_name' and have its settings on the lines below."))
            continue
        if "auto_spine" in j:
            before = len(problems)
            if spine is not None:
                problems.append(_problem(line, f"Part '{pid}' has two 'auto_spine' lines. Keep one."))
            for key in j:
                if key not in SPINE_KEYS:
                    problems.append(_unknown(j, key, SPINE_KEYS, "automatic-joint setting"))
            count = j["auto_spine"]
            if not (_is_number(count) and float(count) == int(count) and 0 <= count <= SPINE_MOST):
                problems.append(_problem(_line(j, key="auto_spine"), f"'auto_spine' is how many joints to place along the body by itself - "
                                                                    f"a whole number from 0 to {SPINE_MOST}, like: auto_spine: 4"))
            along = str(j.get("along", "auto")).strip().lower().replace("_", "-").replace(" ", "-")
            if along not in SPINE_ALONG:
                problems.append(_problem(_line(j, key="along"), f"'along' says which way the spine runs. It should be one of: {', '.join(SPINE_ALONG)}."))
            kind = str(j.get("type", usual)).strip().lower()
            if kind not in SPINE_TYPES:
                problems.append(_problem(_line(j, key="type"), f"The automatic joints' 'type' should be one of: {', '.join(SPINE_TYPES)}."))
            figure = _yes_no(j.get("figure", False))
            if figure is None:
                problems.append(_problem(_line(j, key="figure"), "'figure' should be yes or no: yes puts the automatic joints at a lying "
                                                                 "figure's neck and waist instead of evenly along the body."))
            if len(problems) == before:
                spine = {"n": int(count), "along": along, "line": line, "type": kind, "own_type": "type" in j, "figure": bool(figure)}
            continue
        errors_before = len(problems)
        for key in j:
            if key not in JOINT_KEYS:
                problems.append(_unknown(j, key, JOINT_KEYS, "joint setting"))
        jid = str(j.get("id", f"joint{i + 1}"))
        if jid.startswith("auto") and jid[4:].isdigit():
            problems.append(_problem(line, f"The name '{jid}' is kept for the automatic joints. Give this joint another id."))
        if jid in seen:
            problems.append(_problem(line, f"Two joints are both called '{jid}'. Each joint needs its own id."))
        seen[jid] = line
        jtype = str(j.get("type", usual)).strip().lower()
        if jtype not in JOINT_TYPES:
            problems.append(_problem(_line(j, key="type"), f"Joint '{jid}': I don't know the joint type '{jtype}'. So far there are: "
                                                           "ball (printed in place, already moving), snap (pushed together after printing), "
                                                           "flexi (a hinge for flat critters that bends side to side), hinge (a knee or elbow), "
                                                           "dome (a big ball, printed in place), spring (a springy middle), bobble (a wobbly head) "
                                                           "and belt (the belt becomes its own piece)."))
        at = j.get("at")
        if not _three_numbers(at) or not all(-5 <= v <= 105 for v in at):
            problems.append(_problem(_line(j, key="at") if "at" in j else line,
                                     f"Joint '{jid}' needs an 'at:' line with three numbers from 0 to 100: how far across, front-to-back and up "
                                     "the model it sits, in percent - like: at: [50, 30, 62]. The easy way is to click the model in the 3D view, "
                                     "which fills this in for you. (Named places like 'neck' can't be used.)"))
        axis = j.get("axis")
        if axis is not None and (not _three_numbers(axis) or sum(float(v) ** 2 for v in axis) < 1e-6):
            problems.append(_problem(_line(j, key="axis"), f"Joint '{jid}': 'axis' should be three numbers giving the direction of the cut, like: axis: [0, 1, 0]. "
                                                           "Delete the line to let me choose the direction."))
        d = j.get("d")
        if isinstance(d, str) and d.strip().lower() == "auto":
            d = None
        if jtype in ("spring", "bobble"):
            if d is not None and not (_is_number(d) and 0.8 <= d <= 6):
                what = "the width of the spring's strips" if jtype == "spring" else "the thickness of the bobble's post"
                problems.append(_problem(_line(j, key="d"), f"Joint '{jid}': 'd' is {what} in mm - a number between 0.8 and 6, or the word auto."))
        elif d is not None and not (_is_number(d) and 2 <= d <= 80):
            problems.append(_problem(_line(j, key="d"), f"Joint '{jid}': 'd' is the ball diameter in mm - a number between 2 and 80, or the word auto."))
        entry = {"id": jid, "type": jtype, "line": line, "at": at, "axis": axis, "d": d}
        for key, (lo, hi, example) in JOINT_NUMBERS.items():
            value = j.get(key)
            if value is not None and not (_is_number(value) and lo <= value <= hi):
                problems.append(_problem(_line(j, key=key), f"Joint '{jid}': '{key}' should be a number between {lo:g} and {hi:g}, like {example:g}."))
            entry[key] = float(value) if _is_number(value) else None
        if jtype != "hinge" and entry["swing"] is not None and entry["swing"] > BALL_SWING_MOST:
            problems.append(_problem(_line(j, key="swing"), f"Joint '{jid}': a {jtype} joint bends at most {BALL_SWING_MOST} degrees "
                                                            "('swing'). Only a hinge (a knee or elbow) bends further."))
        bends = str(j.get("bends", "back")).strip().lower()
        if bends not in JOINT_BENDS:
            problems.append(_problem(_line(j, key="bends"), f"Joint '{jid}': 'bends' is which way a hinge folds: back (a knee), front (an elbow) or out (a shoulder, lifting out to the side)."))
        entry["bends"] = bends
        belly = str(j.get("belly", "open")).strip().lower()
        if belly not in JOINT_BELLY:
            problems.append(_problem(_line(j, key="belly"), f"Joint '{jid}': 'belly' is open (the classic flexi joint) or closed "
                                                            "(the hood keeps a floor, so the belly is closed underneath)."))
        entry["belly"] = belly
        flip = _yes_no(j.get("flip", False))
        if flip is None:
            problems.append(_problem(_line(j, key="flip"), f"Joint '{jid}': 'flip' should be yes or no."))
        entry["flip"] = bool(flip)
        if len(problems) == errors_before:
            entry["at"] = [float(v) for v in at]
            entry["axis"] = [float(v) for v in axis] if axis is not None else None
            entry["d"] = float(d) if d is not None else None
            out.append(entry)
    return out, spine


def _read_door(part, pid, line, problems):
    """Check one test-door part. Returns the usable entry or None; adds any mistakes to `problems`."""
    before = len(problems)
    for key in part:
        if key not in DOOR_KEYS:
            problems.append(_unknown(part, key, DOOR_KEYS, "door setting"))
    entry = {"id": pid, "type": "test_door", "line": line, "size": list(DOOR_DEFAULTS["size"]),
             "thickness": DOOR_DEFAULTS["thickness"], "frame": DOOR_DEFAULTS["frame"], "hinge": dict(HINGE_DEFAULTS)}
    if "size" in part:
        size = part["size"]
        if not (isinstance(size, list) and len(size) == 2 and all(_is_number(v) for v in size) and 8 <= size[0] <= 250 and 12 <= size[1] <= 250):
            problems.append(_problem(_line(part, key="size"), f"Door '{pid}': 'size' is the door's width and height in mm, like: size: [30, 40]. "
                                                             "The width can be 8 to 250 and the height 12 to 250."))
        else:
            entry["size"] = [float(v) for v in size]
    for key, lo, hi, example, what in (("thickness", 1.2, 12, 4, "how thick the panel is"), ("frame", 3, 40, 8, "the width of the frame around the door")):
        if key in part:
            value = part[key]
            if not (_is_number(value) and lo <= value <= hi):
                problems.append(_problem(_line(part, key=key), f"Door '{pid}': '{key}' is {what} in mm - a number between {lo:g} and {hi:g}, like {example:g}."))
            else:
                entry[key] = float(value)
    _read_hinge(part, pid, entry["hinge"], problems)
    return entry if len(problems) == before or all(p["level"] == "note" for p in problems[before:]) else None


def _read_keyring(part, pid, problems):
    """The keyring loop: where it sits (percent across, front-to-back and up the model, like a joint), which way it
    stands out, and its hole and thickness in mm. Returns a dict, or None after saying what is wrong."""
    from . import keyring
    k = part["keyring"]
    line = _line(part, key="keyring")
    if not isinstance(k, dict):
        problems.append(_problem(line, f"Part '{pid}': 'keyring' should have its settings on the lines below it, indented, like: hole: 5"))
        return None
    out = {"hole": keyring.HOLE_MM, "thick": keyring.THICK_MM}
    for key in k:
        if key not in ("at", "normal", "hole", "thick"):
            problems.append(_unknown(k, key, ["at", "normal", "hole", "thick"], "keyring setting"))
    for key in ("at", "normal"):
        v = k.get(key)
        if not (isinstance(v, (list, tuple)) and len(v) == 3 and all(_is_number(x) for x in v)):
            problems.append(_problem(_line(k, key=key) if key in k else line,
                                     f"Part '{pid}': the keyring's '{key}' should be three numbers, like [50, 50, 100]. "
                                     "Easiest is to delete the keyring lines and click the model to place it again."))
            return None
        out[key] = [float(x) for x in v]
    if sum(x * x for x in out["normal"]) < 1e-9:
        problems.append(_problem(_line(k, key="normal"), f"Part '{pid}': the keyring's 'normal' can't be all zeros."))
        return None
    for key in ("hole", "thick"):
        if key in k:
            lo, hi = keyring.SMALLEST[key], keyring.LARGEST[key]
            if not _is_number(k[key]) or not lo <= float(k[key]) <= hi:
                problems.append(_problem(_line(k, key=key), f"Part '{pid}': the keyring's '{key}' should be a number of mm between {lo:g} and {hi:g}."))
                return None
            out[key] = float(k[key])
    return out


def _read_edits(part, pid, problems):
    """Slices and simple shapes, in order. A line that can't be read is skipped with a note; the rest still happen."""
    from . import edits
    rows = part["edits"]
    if not isinstance(rows, list):
        problems.append(_problem(_line(part, key="edits"), f"Part '{pid}': 'edits' should be a list, one slice or shape per line starting with '-'."))
        return []
    out = []
    for n, e in enumerate(rows, 1):
        where = _line(rows, index=n - 1)
        bad = lambda why: problems.append(_problem(where, f"Part '{pid}', slice or shape {n}: {why} I left it out.", "note"))   # noqa: E731
        if not isinstance(e, dict):
            bad("it should be settings like do: cut, shape: cylinder.")
            continue
        do, shape = str(e.get("do", "")).strip().lower(), str(e.get("shape", "")).strip().lower()
        if do not in edits.KINDS:
            bad(f"'do' should be one of: {', '.join(edits.KINDS)}.")
            continue
        drawn = do in edits.DRAWN
        item = {"do": do, "shape": None if do == "slice" or drawn else shape}
        ok = True
        if drawn:
            pts = e.get("outline")
            if not (isinstance(pts, (list, tuple)) and 3 <= len(pts) <= edits.MOST_POINTS
                    and all(isinstance(q, (list, tuple)) and len(q) == 2 and all(_is_number(x) and abs(float(x)) <= 2000 for x in q) for q in pts)):
                bad(f"'outline' should be 3 to {edits.MOST_POINTS} pairs of numbers (mm).")
                continue
            item["outline"] = [[float(x), float(y)] for x, y in pts]
        for key in ("at", "axis") + (() if do == "slice" or drawn else ("size",)):
            v = e.get(key)
            if not (isinstance(v, (list, tuple)) and len(v) == 3 and all(_is_number(x) for x in v)):
                bad(f"'{key}' should be three numbers.")
                ok = False
                break
            item[key] = [float(x) for x in v]
        if not ok:
            continue
        if sum(x * x for x in item["axis"]) < 1e-9:
            bad("'axis' can't be all zeros.")
            continue
        if do != "slice" and not drawn:
            if shape not in edits.SHAPES:
                bad(f"'shape' should be one of: {', '.join(edits.SHAPES)}.")
                continue
            if not all(edits.SMALLEST_MM <= s <= edits.LARGEST_MM for s in item["size"]):
                bad(f"each size should be between {edits.SMALLEST_MM:g} and {edits.LARGEST_MM:g} mm.")
                continue
        out.append(item)
    return out


def set_edits(path, part_id, items):
    """Write the slices and shapes into the recipe (an empty list takes them all out)."""
    y, doc = _load(path)
    part = _find_part(doc, part_id)
    if not items:
        part.pop("edits", None)
        _store(path, y, doc)
        return
    rows = CommentedSeq()
    for it in items:
        row = CommentedMap()
        row["do"] = it["do"]
        drawn = it["do"] in ("trim", "keep")
        if it["do"] != "slice" and not drawn:
            row["shape"] = it["shape"]
        row["at"] = _row(it["at"], 1)
        row["axis"] = _row(it["axis"], 3)
        if drawn:
            pts = CommentedSeq([_row(q, 2) for q in it["outline"]])
            pts.fa.set_flow_style()
            row["outline"] = pts
        elif it["do"] != "slice":
            row["size"] = _row(it["size"], 1)
        rows.append(row)
    keys = list(part)
    position = keys.index("edits") if "edits" in keys else (keys.index("repair") + 1 if "repair" in keys else len(keys))
    part.pop("edits", None)
    part.insert(position, "edits", rows,
                comment="slices, shapes and trims, in order. at: percent across, front-to-back and up; axis: which way; size and outline: mm")
    _store(path, y, doc)


def set_file(path, part_id, file_name, comment=None):
    """Point a part at a different model file beside the recipe (the old file is left where it is)."""
    y, doc = _load(path)
    part = _find_part(doc, part_id)
    part["file"] = file_name
    if comment:
        part.yaml_add_eol_comment(comment, "file")
    _store(path, y, doc)


def set_colors_off(path, part_id):
    y, doc = _load(path)
    part = _find_part(doc, part_id)
    part.pop("colors", None)
    _store(path, y, doc)


def set_sculpt(path, part_id, file_name):
    """Point the recipe at the sculpting file beside it, or take the sculpting out (None)."""
    y, doc = _load(path)
    part = _find_part(doc, part_id)
    if file_name is None:
        part.pop("sculpt", None)
    elif part.get("sculpt") != file_name:
        keys = list(part)
        position = keys.index("repair") + 1 if "repair" in keys else len(keys)
        part.pop("sculpt", None)
        part.insert(position, "sculpt", file_name, comment="your brush strokes: how far each point of the model was moved")
    _store(path, y, doc)


def restore_part(path, part_id, snapshot_path):
    """Put one part back exactly as it is in an earlier copy of the recipe (other parts are left as they are now)."""
    y, doc = _load(path)
    _, old = _load(snapshot_path)
    parts = doc.get("parts") or []
    for i, p in enumerate(parts):
        if isinstance(p, dict) and str(p.get("id")) == part_id:
            parts[i] = _find_part(old, part_id)
            _store(path, y, doc)
            return
    raise KeyError(part_id)


def set_smooth(path, part_id, passes):
    """Smooth the model's skin this many gentle passes (0 takes it away)."""
    y, doc = _load(path)
    part = _find_part(doc, part_id)
    part.pop("smooth", None)
    if passes:
        keys = list(part)
        at = keys.index("hollow") if "hollow" in keys else keys.index("joints") if "joints" in keys else len(keys)
        part.insert(at, "smooth", int(passes), comment="smoothed: gentle passes that keep its size (0 to 20)")
    _store(path, y, doc)


def set_hollow(path, part_id, values):
    """Hollow the model out for printing ({wall, drain} in mm) or make it solid again (None)."""
    y, doc = _load(path)
    part = _find_part(doc, part_id)
    part.pop("hollow", None)
    if values:
        h = CommentedMap()
        h["wall"] = _tidy(float(values["wall"]))
        h["drain"] = _tidy(float(values.get("drain", 0)))
        h.fa.set_flow_style()
        keys = list(part)
        position = keys.index("joints") if "joints" in keys else len(keys)
        part.insert(position, "hollow", h, comment="hollowed out for printing: walls (mm), drain holes (mm, 0 = none)")
    _store(path, y, doc)


def set_keyring(path, part_id, values):
    """Write the keyring loop into the recipe, or take it out (values None). values: {"at", "normal", "hole", "thick"}; any left out are kept."""
    y, doc = _load(path)
    part = _find_part(doc, part_id)
    if values is None:
        part.pop("keyring", None)
        _store(path, y, doc)
        return
    old = part.get("keyring") if isinstance(part.get("keyring"), dict) else {}
    fresh = CommentedMap()
    fresh["at"] = _row(values.get("at", old.get("at")), 1)
    fresh["normal"] = _row(values.get("normal", old.get("normal")), 3)
    fresh["hole"] = float(values.get("hole", old.get("hole", 5.0)))
    fresh["thick"] = float(values.get("thick", old.get("thick", 3.0)))
    fresh.yaml_add_eol_comment("where: percent across, front-to-back and up the model", "at")
    fresh.yaml_add_eol_comment("which way the loop stands out", "normal")
    fresh.yaml_add_eol_comment("the hole in mm (5 fits a normal split ring)", "hole")
    fresh.yaml_add_eol_comment("how thick the ring is in mm", "thick")
    keys = list(part)
    position = keys.index("joints") if "joints" in keys else len(keys)
    if "keyring" in part:
        position = keys.index("keyring")
        part.pop("keyring")
    part.insert(position, "keyring", fresh, comment="a loop for a keychain")
    _store(path, y, doc)


def _read_colors(part, pid, folder, problems):
    """Check a model's 'colors:' block. Returns its settings with every default filled in, or None to print in one colour."""
    from . import colors
    node = part["colors"]
    line = _line(part, key="colors")
    if _yes_no(node) is not None:                       # colors: yes   is short for the usual settings
        node = {} if _yes_no(node) else None
    if node is None:
        return None
    if not isinstance(node, dict):
        problems.append(_problem(line, f"Part '{pid}': 'colors' should have its settings on the lines below it, indented, like: count: 4"))
        return None
    out = {"picture": None, "count": colors.DEFAULT_COUNT, "depth": colors.SKIN_MM, "change": {}, "merge": {}, "paint": None}
    for key in node:
        if key not in COLOR_KEYS:
            problems.append(_unknown(node, key, COLOR_KEYS, "colour setting"))
    if node.get("picture") is not None:
        named = folder / str(node["picture"])
        if not named.exists():
            problems.append(_problem(_line(node, key="picture"), f"Part '{pid}': I can't find the colour picture '{node['picture']}' in the project folder. "
                                                                 "Put the picture that came with the model there, or delete this line."))
        else:
            out["picture"] = named
    if "count" in node:
        n = node["count"]
        if not (_is_number(n) and float(n) == int(n) and 1 <= n <= colors.MAX_COLORS):
            problems.append(_problem(_line(node, key="count"), f"Part '{pid}': 'count' is how many colours to print in - a whole number from 1 to {colors.MAX_COLORS}."))
        else:
            out["count"] = int(n)
    if "depth" in node:
        d = node["depth"]
        if not (_is_number(d) and 0.8 <= d <= 5):
            problems.append(_problem(_line(node, key="depth"), f"Part '{pid}': 'depth' is how deep each colour goes into the model, in mm - a number between 0.8 and 5, like 1.6."))
        else:
            out["depth"] = float(d)
    for key, words in (("change", "like: change: {2: \"#ffffff\"}  (print colour 2 as white)"), ("merge", "like: merge: {4: 2}  (colour 4 becomes part of colour 2)")):
        if node.get(key) is None:
            continue
        value = node[key]
        good = isinstance(value, dict) and all(_is_number(k) and float(k) == int(k) and 1 <= k <= out["count"] for k in value)
        if good and key == "change":
            good = all(colors.from_hex(v) is not None for v in value.values())
        if good and key == "merge":
            good = all(_is_number(v) and float(v) == int(v) and 1 <= v <= out["count"] and int(v) != int(k) for k, v in value.items())
        if not good:
            problems.append(_problem(_line(node, key=key), f"Part '{pid}': '{key}' goes by colour number (1 to {out['count']}), {words}."))
        else:
            out[key] = {int(k): (str(v) if key == "change" else int(v)) for k, v in value.items()}
    if node.get("paint") is not None:
        out["paint"] = folder / str(node["paint"])       # the strokes painted by hand; fine if the file isn't there yet
    return out


def _read_hinge(part, pid, into, problems):
    """Check a part's 'hinge:' settings and put the good ones into `into`."""
    hinge = part.get("hinge")
    if hinge is None:
        return
    if not isinstance(hinge, dict):
        problems.append(_problem(_line(part, key="hinge"), f"Door '{pid}': 'hinge' should have its settings on the lines below it, indented."))
        return
    for key in hinge:
        if key not in HINGE_KEYS:
            problems.append(_unknown(hinge, key, HINGE_KEYS, "hinge setting"))
    style = str(hinge.get("style", "knuckle")).strip().lower()
    if style == "pin":
        problems.append(_problem(_line(hinge, key="style"), f"Door '{pid}': the separate-pin hinge isn't built yet - it arrives in a later phase. "
                                                            "I used the print-in-place knuckle hinge instead.", "note"))
    elif style not in HINGE_STYLES:
        problems.append(_problem(_line(hinge, key="style"), f"Door '{pid}': I don't know the hinge style '{style}'. So far there is: knuckle."))
    if "knuckles" in hinge:
        n = hinge["knuckles"]
        if isinstance(n, str) and n.strip().lower() == "auto":
            n = 0
        if not (_is_number(n) and float(n) == int(n) and int(n) in (0, 3, 5, 7, 9)):
            problems.append(_problem(_line(hinge, key="knuckles"), f"Door '{pid}': 'knuckles' should be an odd number - 3, 5 or 7 - so the pin is "
                                                                   "held at both ends. Delete the line to let me choose."))
        else:
            into["knuckles"] = int(n)
    for key, (lo, hi, example, what) in HINGE_NUMBERS.items():
        if key in hinge:
            value = hinge[key]
            if not (_is_number(value) and lo <= value <= hi):
                problems.append(_problem(_line(hinge, key=key), f"Door '{pid}': '{key}' is {what} - a number between {lo:g} and {hi:g}, like {example:g}."))
            else:
                into[key] = float(value)


def _read_hinged(part, pid, line, walls, problems):
    """Check one hinged door and fit it to its wall's doorway. Adds any mistakes to `problems`."""
    before = len(problems)
    for key in part:
        if key not in HINGED_KEYS:
            problems.append(_unknown(part, key, HINGED_KEYS, "door setting"))
    how = ("'fits' says which doorway the door is printed in: the wall's id, then which of its openings, counting from 0. "
           "Like: fits: wall_front.openings[0]")
    found = re.fullmatch(r"\s*([\w\-]+)\s*(?:\.\s*openings\s*\[\s*(\d+)\s*\])?\s*", str(part.get("fits", "")))
    if not found:
        problems.append(_problem(_line(part, key="fits") or line, f"Door '{pid}': {how}"))
        return
    wall = next((w for w in walls if w["id"] == found.group(1) and w["type"] == "wall_panel"), None)
    n = int(found.group(2) or 0)
    where = _line(part, key="fits")
    if wall is None:
        problems.append(_problem(where, f"Door '{pid}': there is no wall called '{found.group(1)}' in this recipe for it to fit."))
        return
    if n >= len(wall["openings"]):
        has = "no openings" if not wall["openings"] else f"only {len(wall['openings'])} opening{'s' if len(wall['openings']) > 1 else ''} (they are counted from 0)"
        problems.append(_problem(where, f"Door '{pid}': wall '{wall['id']}' has {has}."))
        return
    kind = wall["openings"][n]["type"]
    if kind not in ("door", "half_door"):
        problems.append(_problem(where, f"Door '{pid}': only a door or half_door opening can have a hinged door. That opening is {'an' if kind == 'arch' else 'a'} {kind}."))
        return
    if any(d["opening"] == n for d in wall["doors"]):
        problems.append(_problem(where, f"Door '{pid}': that doorway already has a door ('{next(d['id'] for d in wall['doors'] if d['opening'] == n)}')."))
        return
    entry = {"id": pid, "opening": n, "side": "left", "catch": True, "hinge": dict(HINGE_DEFAULTS), "line": line, "color": None}
    _read_slots(part, ["color"], entry, f"Door '{pid}'", problems)
    if "side" in part:
        side = str(part["side"]).strip().lower()
        if side not in DOOR_SIDES:
            problems.append(_problem(_line(part, key="side"), f"Door '{pid}': 'side' is the side of the doorway the hinges are on, seen from outside: left or right."))
        else:
            entry["side"] = side
    if "catch" in part:
        yn = _yes_no(part["catch"])
        if yn is None:
            problems.append(_problem(_line(part, key="catch"), f"Door '{pid}': 'catch' should be yes or no."))
        else:
            entry["catch"] = yn
    _read_hinge(part, pid, entry["hinge"], problems)
    if not any(q["level"] == "error" for q in problems[before:]):
        wall["doors"].append(entry)


def _read_kit(doc, problems, path=None):
    """Check the 'kit:' block. Returns the kit's settings with every default filled in, or None."""
    from . import kits
    node, line = doc["kit"], _line(doc, key="kit")
    known = ", ".join(kits.KITS)
    if not isinstance(node, dict):
        problems.append(_problem(line, f"'kit' should have its settings on the lines below it, indented, starting with: type: stable"))
        return None
    kind = str(node.get("type", "")).strip().lower()
    if kind not in kits.KITS:
        problems.append(_problem(_line(node, key="type") or line, f"A kit needs a 'type' I know. So far there are: {known}."))
        return None
    spec = kits.KITS[kind]
    allowed = ["type"] + list(spec["defaults"])
    before = len(problems)
    for key in node:
        if key not in allowed:
            problems.append(_unknown(node, key, allowed, "kit setting"))
    kit = {"type": kind, "line": line}
    for key, value in spec["defaults"].items():
        kit[key] = list(value) if isinstance(value, list) else value
    for key, (lo, hi, words, example) in spec["pairs"].items():
        if key in node:
            value = node[key]
            if not (isinstance(value, list) and len(value) == 2 and all(_is_number(v) and lo <= v <= hi for v in value)):
                problems.append(_problem(_line(node, key=key), f"Kit: '{key}' is {words}, like: {key}: [{example[0]}, {example[1]}]. Each can be {lo:g} to {hi:g}."))
            else:
                kit[key] = [float(v) for v in value]
    for key, (lo, hi, words, example) in (spec.get("triples") or {}).items():
        if key in node:
            value = node[key]
            if not (isinstance(value, list) and len(value) == 3 and all(_is_number(v) and lo <= v <= hi for v in value)):
                problems.append(_problem(_line(node, key=key), f"Kit: '{key}' is {words}, like: {key}: [{example[0]}, {example[1]}, {example[2]}]. "
                                                               f"Each can be {lo:g} to {hi:g}."))
            else:
                kit[key] = [float(v) for v in value]
    for key, (lo, hi, example, words) in spec["numbers"].items():
        if key in node and node[key] is not None:
            value = node[key]
            if not (_is_number(value) and lo <= value <= hi):
                problems.append(_problem(_line(node, key=key), f"Kit: '{key}' is {words} - a number between {lo:g} and {hi:g}, like {example:g}."))
            else:
                kit[key] = float(value)
    for key in spec.get("flags") or []:
        if key in node and key != "catch":
            yn = _yes_no(node[key])
            if yn is None:
                problems.append(_problem(_line(node, key=key), f"Kit: '{key}' should be yes or no."))
            else:
                kit[key] = yn
    if spec.get("cargo"):                               # what a trailer carries: one of the owner's models, or three sizes
        from . import vehicle_kits
        models = vehicle_kits.models_beside(path) if path is not None else {}
        kit["cargo_choices"] = list(models)
        value = node.get("cargo")
        how = ("'cargo' is what has to fit inside: the name of one of your projects with a model in it, or three sizes in mm "
               "(length, width, height), like: cargo: [90, 40, 80]")
        if value is None:
            kit["cargo"] = {"name": None, "size": list(vehicle_kits.PLAIN_CARGO), "file": None}
        elif isinstance(value, list):
            if not (len(value) == 3 and all(_is_number(v) and 10 <= v <= 200 for v in value)):
                problems.append(_problem(_line(node, key="cargo"), f"Kit: {how}. Each size can be 10 to 200."))
            else:
                kit["cargo"] = {"name": None, "size": [float(v) for v in value], "file": None}
        elif str(value).strip() in models:
            name = str(value).strip()
            kit["cargo"] = {"name": name, "size": vehicle_kits.model_size(models[name]), "file": models[name]}
        else:
            have = f" The models I can see are: {', '.join(models)}." if models else " I can't see any projects with a model in them yet."
            problems.append(_problem(_line(node, key="cargo"), f"Kit: I can't find a project called '{value}' with a repaired model in it. {how}.{have}"))
    _read_slots(node, [k for k in spec["defaults"] if k.endswith("_color")], kit, "Kit", problems)
    if "hinge_side" in node:
        side = str(node["hinge_side"]).strip().lower()
        if side not in DOOR_SIDES:
            problems.append(_problem(_line(node, key="hinge_side"), "Kit: 'hinge_side' is the side of the doorway the hinges are on, seen from outside: left or right."))
        else:
            kit["hinge_side"] = side
    if "catch" in node:
        yn = _yes_no(node["catch"])
        if yn is None:
            problems.append(_problem(_line(node, key="catch"), "Kit: 'catch' should be yes or no."))
        else:
            kit["catch"] = yn
    return kit if len(problems) == before else None


def _read_panel(part, pid, ptype, line, problems):
    """Check one building part (wall, floor, roof, ridge, base plate, corner post). Returns the usable entry or None."""
    from . import panels
    before = len(problems)
    what = panels.TITLES[ptype]
    for key in part:
        if key not in PANEL_KEYS[ptype]:
            problems.append(_unknown(part, key, PANEL_KEYS[ptype], f"{what.lower()} setting"))
    entry = {"id": pid, "type": ptype, "line": line}
    for key, value in panels.DEFAULTS[ptype].items():
        entry[key] = list(value) if isinstance(value, list) else value
    if ptype in ("wall_panel", "floor_panel") and "size" in part:
        size = part["size"]
        second = "height" if ptype == "wall_panel" else "depth"
        if not (isinstance(size, list) and len(size) in (2, 3) and all(_is_number(v) for v in size) and all(16 <= v <= 250 for v in size[:2])
                and (len(size) == 2 or 2 <= size[2] <= 12)):
            problems.append(_problem(_line(part, key="size"), f"{what} '{pid}': 'size' is the width, {second} and thickness in mm, like: size: [96, 64, 4]. "
                                                             f"The width and {second} can be 16 to 250 and the thickness 2 to 12."))
        else:
            entry["size"] = [float(v) for v in size] + ([4.0] if len(size) == 2 else [])
    if ptype == "base_plate" and "room" in part:
        room = part["room"]
        if not (isinstance(room, list) and len(room) == 2 and all(_is_number(v) and 32 <= v <= 240 for v in room)):
            problems.append(_problem(_line(part, key="room"), f"{what} '{pid}': 'room' is the width and depth of the room the walls stand round, in mm, "
                                                             "like: room: [96, 64]. Each can be 32 to 240."))
        else:
            entry["room"] = [float(v) for v in room]
    for key, (lo, hi, example, words) in PANEL_NUMBERS[ptype].items():
        if key in part and part[key] is not None:
            value = part[key]
            if not (_is_number(value) and lo <= value <= hi):
                problems.append(_problem(_line(part, key=key), f"{what} '{pid}': '{key}' is {words} - a number between {lo:g} and {hi:g}, like {example:g}."))
            else:
                entry[key] = float(value)
    if "count" in part:
        n = part["count"]
        if not (_is_number(n) and float(n) == int(n) and 1 <= n <= 20):
            problems.append(_problem(_line(part, key="count"), f"{what} '{pid}': 'count' is how many of this part to print - a whole number from 1 to 20."))
        else:
            entry["count"] = int(n)
    _read_slots(part, [k for k in ("color", "trim") if k in PANEL_KEYS[ptype]], entry, f"{what} '{pid}'", problems)
    if "grid" in part and ptype == "base_plate":
        yn = _yes_no(part["grid"])
        if yn is None:
            problems.append(_problem(_line(part, key="grid"), f"{what} '{pid}': 'grid' should be yes or no."))
        else:
            entry["grid"] = yn
    if "plain" in part and "plain" in PANEL_KEYS[ptype]:
        plain = part["plain"]
        plain = [plain] if isinstance(plain, str) else plain
        if not (isinstance(plain, list) and all(str(e).strip().lower() in PANEL_EDGES for e in plain)):
            problems.append(_problem(_line(part, key="plain"), f"{what} '{pid}': 'plain' lists the edges to leave straight - any of top, right, bottom, left, "
                                                              "like: plain: [top]"))
        else:
            entry["plain"] = [str(e).strip().lower() for e in plain]
    if ptype == "wall_panel" and part.get("openings"):
        openings = part["openings"]
        if not isinstance(openings, list):
            problems.append(_problem(_line(part, key="openings"), f"{what} '{pid}': 'openings' should be a list, each one like: "
                                                                 "- {type: door, at: [30, 0], size: [28, 44]}"))
        else:
            for i, o in enumerate(openings):
                where = _line(openings, index=i)
                if not isinstance(o, dict):
                    problems.append(_problem(where, f"{what} '{pid}': each opening should look like: - {{type: door, at: [30, 0], size: [28, 44]}}"))
                    continue
                for key in o:
                    if key not in OPENING_KEYS:
                        problems.append(_unknown(o, key, OPENING_KEYS, "opening setting"))
                kind = str(o.get("type", "")).strip().lower()
                at, size = o.get("at"), o.get("size")
                ok = True
                if kind not in OPENING_TYPES:
                    problems.append(_problem(where, f"{what} '{pid}': an opening's 'type' should be door, half_door, window or arch."))
                    ok = False
                if not (isinstance(at, list) and len(at) == 2 and all(_is_number(v) and 0 <= v <= 250 for v in at)):
                    problems.append(_problem(where, f"{what} '{pid}': an opening's 'at' is how far it is from the wall's left side and up from the floor, "
                                                    "in mm, like: at: [30, 0]"))
                    ok = False
                if not (isinstance(size, list) and len(size) == 2 and all(_is_number(v) and 6 <= v <= 240 for v in size)):
                    problems.append(_problem(where, f"{what} '{pid}': an opening's 'size' is its width and height in mm, like: size: [28, 44]"))
                    ok = False
                if ok:
                    entry["openings"].append({"type": kind, "at": [float(v) for v in at], "size": [float(v) for v in size]})
    return entry if len(problems) == before else None


def _read_rolling(part, pid, ptype, line, problems):
    """Check one chassis or wheel-set part. Returns the usable entry or None; adds any mistakes to `problems`."""
    before = len(problems)
    what = "Chassis" if ptype == "chassis" else "Wheel set"
    allowed = CHASSIS_KEYS if ptype == "chassis" else WHEEL_SET_KEYS
    for key in part:
        if key not in allowed:
            problems.append(_unknown(part, key, allowed, f"{what.lower()} setting"))
    if ptype == "chassis":
        entry = {"id": pid, "type": "chassis", "line": line, "size": [90.0, 46.0], "thickness": 4.0, "wheels": 4, "wheel_d": 16.0,
                 "wheel_w": 8.0, "tread": "smooth", "hubcap": True, "axles": None, "kids_toy": False, "axle_d": None, "clearance": None}
        if "size" in part:
            size = part["size"]
            if not (isinstance(size, list) and len(size) == 2 and all(_is_number(v) for v in size) and 30 <= size[0] <= 250 and 20 <= size[1] <= 250):
                problems.append(_problem(_line(part, key="size"), f"{what} '{pid}': 'size' is the deck's length and width in mm, like: size: [90, 46]. "
                                                                 "The length can be 30 to 250 and the width 20 to 250."))
            else:
                entry["size"] = [float(v) for v in size]
        count_key = "wheels"
    else:
        entry = {"id": pid, "type": "wheel_set", "line": line, "count": 4, "wheel_d": 16.0, "wheel_w": 8.0, "tread": "smooth",
                 "hubcap": True, "axle_d": None}
        count_key = "count"
    if count_key in part:
        n = part[count_key]
        if not (_is_number(n) and int(n) == n and int(n) in (4, 6)):
            problems.append(_problem(_line(part, key=count_key), f"{what} '{pid}': '{count_key}' should be 4 or 6."))
        else:
            entry[count_key] = int(n)
    for key, (lo, hi, example, words) in ROLLING_NUMBERS.items():
        if key in part and key in allowed:
            value = part[key]
            if not (_is_number(value) and lo <= value <= hi):
                problems.append(_problem(_line(part, key=key), f"{what} '{pid}': '{key}' is {words} - a number between {lo:g} and {hi:g}, like {example:g}."))
            else:
                entry[key] = float(value)
    if "tread" in part:
        tread = str(part["tread"]).strip().lower()
        if tread not in TREADS:
            problems.append(_problem(_line(part, key="tread"), f"{what} '{pid}': 'tread' is the tyre style - smooth, grooved or lug."))
        else:
            entry["tread"] = tread
    for key in ("hubcap", "kids_toy"):
        if key in part and key in allowed:
            yn = _yes_no(part[key])
            if yn is None:
                problems.append(_problem(_line(part, key=key), f"{what} '{pid}': '{key}' should be yes or no."))
            else:
                entry[key] = yn
    if "axles" in part and ptype == "chassis":
        kind = str(part["axles"]).strip().lower().replace("_", "-").replace(" ", "-")
        if kind not in AXLE_KINDS:
            problems.append(_problem(_line(part, key="axles"), f"{what} '{pid}': 'axles' says how the wheels go on - print-in-place (one print that rolls) "
                                                               "or snap-on (separate axles: stronger)."))
        else:
            entry["axles"] = kind
    entry.update(color=1, wheel_color=None, hubcap_color=None)
    _read_slots(part, ["color", "wheel_color", "hubcap_color"], entry, f"{what} '{pid}'", problems)
    return entry if len(problems) == before else None


def read(path: str | Path):
    """Read and check a recipe. Returns (resolved recipe or None, list of problems).
    The resolved recipe has every default filled in. Problems with level 'error' mean it can't be built."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return None, [_problem(None, f"I can't find the recipe file '{path.name}'.")]
    except UnicodeDecodeError:
        return None, [_problem(None, "This file isn't plain text. Save it from Notepad as UTF-8 and try again.")]
    if "\t" in text:
        n = next(i for i, l in enumerate(text.splitlines(), 1) if "\t" in l)
        return None, [_problem(n, "This line uses a Tab. Recipes need spaces for indenting - replace the Tab with spaces.")]
    try:
        doc = _yaml().load(text)
    except MarkedYAMLError as e:
        mark = e.problem_mark or e.context_mark
        line = mark.line + 1 if mark else None
        return None, [_problem(line, "I couldn't make sense of this line. Check that it lines up with the lines around it "
                                     "(spaces matter), that every setting has a colon and a space after its name, "
                                     "and that any [ has a matching ].")]
    except YAMLError:
        return None, [_problem(None, "I couldn't read this file as a recipe. Check the spacing and colons.")]
    if not isinstance(doc, dict):
        return None, [_problem(1, "The recipe is empty. It needs at least a 'project:' line and a 'parts:' list.")]

    problems = []
    mine = calibrate.saved()                # numbers found with the test strips, if any
    out = {"project": path.stem, "printer": dict(PRINTER_DEFAULTS), "calibration": {**CALIBRATION_DEFAULTS, **mine},
           "calibration_differs": {}, "parts": []}

    for key in doc:
        if key not in TOP_KEYS:
            problems.append(_unknown(doc, key, TOP_KEYS, "setting"))

    out["scale"] = 24.0                                 # everything is 1:24 unless the recipe says otherwise
    if "scale" in doc:
        value = doc["scale"]
        parsed = None
        if isinstance(value, str) and value.strip().startswith("1") and any(ch in value for ch in ":/"):
            try:
                parsed = float(value.replace("/", ":").split(":")[1])
            except (ValueError, IndexError):
                parsed = None
        elif _is_number(value):
            parsed = float(value) if value >= 1 else (1 / float(value) if value > 0 else None)
        if parsed is None or not 1 <= parsed <= 200:
            problems.append(_problem(_line(doc, key="scale"), "'scale' says how big everything is, like: scale: 1:24 (half scale). "
                                                              "The second number can be from 1 to 200."))
        else:
            out["scale"] = parsed
    if "project" in doc:
        if isinstance(doc["project"], (str, int, float)):
            out["project"] = str(doc["project"])
        else:
            problems.append(_problem(_line(doc, key="project"), "'project' should be a simple name, like: project: horse_stable"))

    printer = doc.get("printer")
    if printer is not None:
        if not isinstance(printer, dict):
            problems.append(_problem(_line(doc, key="printer"), "'printer' should have its settings on the lines below it, indented."))
        else:
            for key in printer:
                if key not in PRINTER_DEFAULTS:
                    problems.append(_unknown(printer, key, list(PRINTER_DEFAULTS), "printer setting"))
            bed = printer.get("bed", PRINTER_DEFAULTS["bed"])
            if not (isinstance(bed, list) and len(bed) == 3 and all(_is_number(b) and b > 0 for b in bed)):
                problems.append(_problem(_line(printer, key="bed"), "'bed' should be three sizes in mm, like: bed: [256, 256, 256]"))
            else:
                out["printer"]["bed"] = [float(b) for b in bed]
            mat = str(printer.get("material", "PLA")).upper()
            if mat not in ("PLA", "PETG"):
                problems.append(_problem(_line(printer, key="material"), "'material' should be PLA or PETG."))
            else:
                out["printer"]["material"] = mat
            noz = printer.get("nozzle", 0.4)
            if not (_is_number(noz) and 0.1 <= noz <= 1.2):
                problems.append(_problem(_line(printer, key="nozzle"), "'nozzle' should be the nozzle size in mm, like 0.4."))
            else:
                out["printer"]["nozzle"] = float(noz)
            span = printer.get("bridge", PRINTER_DEFAULTS["bridge"])
            if not (_is_number(span) and 2 <= span <= 60):
                problems.append(_problem(_line(printer, key="bridge"), "'bridge' is the widest unsupported roof your printer copes with, in mm - a number between 2 and 60, like 8."))
            else:
                out["printer"]["bridge"] = float(span)

    cal = doc.get("calibration")
    if cal is not None:
        if not isinstance(cal, dict):
            problems.append(_problem(_line(doc, key="calibration"), "'calibration' should have its numbers on the lines below it, indented."))
        else:
            for key, value in cal.items():
                if key not in CALIBRATION_DEFAULTS:
                    problems.append(_unknown(cal, key, list(CALIBRATION_DEFAULTS), "calibration number"))
                elif not (_is_number(value) and calibrate.limits(key)[0] <= value <= calibrate.limits(key)[1]):
                    lo, hi = calibrate.limits(key)
                    problems.append(_problem(_line(cal, key=key), f"'{key}' should be a number of mm between {lo:g} and {hi:g}, like {CALIBRATION_DEFAULTS[key]}."))
                else:
                    out["calibration"][key] = float(value)
                    if key in mine and abs(mine[key] - float(value)) > 1e-9:
                        out["calibration_differs"][key] = [float(value), mine[key]]
                        problems.append(_problem(_line(cal, key=key),
                                                 f"This project was built with a gap of {float(value):g} mm for {calibrate.WORDS[key]}, but your printer "
                                                 f"is now calibrated to {mine[key]:g} mm. I kept {float(value):g} so a reprint comes out the same. To switch, "
                                                 f"press 'Use my printer's number' under Calibrate my printer, or change this line.", "note"))

    parts = doc.get("parts")
    out["kit"] = None
    if "kit" in doc:
        kit = _read_kit(doc, problems, path)
        if kit is not None:
            from . import kits
            try:
                out["parts"] += kits.expand(kit)
                out["kit"] = kit
            except ValueError as e:
                problems.append(_problem(kit["line"], f"Kit: {e}"))
        if parts is None:
            parts = []
    if not isinstance(parts, list) or (not parts and "kit" not in doc):
        problems.append(_problem(_line(doc, key="parts") if "parts" in doc else None,
                                 "The recipe needs a 'parts:' list with at least one part under it."))
        return out, problems

    seen = {q["id"]: q["line"] for q in out["parts"]}        # a kit's own parts already have their names
    doors_waiting = []
    for i, part in enumerate(parts):
        line = _line(parts, index=i)
        if not isinstance(part, dict):
            problems.append(_problem(line, "Each part should start with '- id: some_name' and have its settings on the lines below."))
            continue
        pid = part.get("id")
        if pid is None:
            problems.append(_problem(line, "This part has no 'id'. Give it a short name, like: id: horse"))
            continue
        pid = str(pid)
        if pid in seen:
            problems.append(_problem(line, f"Two parts are both called '{pid}' (the other is on line {seen[pid]}). Each part needs its own id."))
            continue
        seen[pid] = line
        ptype = str(part.get("type", "mesh")).strip().lower()
        if ptype == "hinged_door":                      # fitted to its wall once every wall has been read
            doors_waiting.append((part, pid, line))
            continue
        if ptype == "test_door":
            door = _read_door(part, pid, line, problems)
            if door is not None:
                out["parts"].append(door)
            continue
        if ptype in PANEL_KEYS:
            panel = _read_panel(part, pid, ptype, line, problems)
            if panel is not None:
                out["parts"].append(panel)
            continue
        if ptype == "design":
            out["parts"].append(_read_design(part, pid, line, problems))
            continue
        if ptype == "maker":
            maker = _read_maker(part, pid, line, problems)
            if maker is not None:
                out["parts"].append(maker)
            continue
        if ptype in ("chassis", "wheel_set"):
            rolling = _read_rolling(part, pid, ptype, line, problems)
            if rolling is not None:
                out["parts"].append(rolling)
            continue
        if ptype != "mesh":
            if ptype in LATER_TYPES:
                problems.append(_problem(_line(part, key="type"), f"Part '{pid}': the part type '{ptype}' isn't built yet - it arrives in a later phase. I skipped this part.", "note"))
            else:
                problems.append(_problem(_line(part, key="type"), f"Part '{pid}': I don't know the part type '{ptype}'. So far only 'mesh' works."))
            continue
        problems_before = len(problems)
        for key in part:
            if key not in MESH_KEYS:
                problems.append(_unknown(part, key, MESH_KEYS, "setting"))

        entry = {"id": pid, "type": "mesh", "line": line, "file": None, "height": None,
                 "up": None, "front": None, "mode": "flexi", "repair": dict(repair.DEFAULTS), "joints": [], "spine": None, "colors": None, "keyring": None, "sculpt": None, "edits": [], "hollow": None, "smooth": 0}
        mode = str(part.get("mode", "flexi")).strip().lower()
        if mode not in MODES:
            problems.append(_problem(_line(part, key="mode"), "'mode' should be flexi (one print that comes off the bed already moving) "
                                                              "or assembly (separate parts that snap together)."))
        else:
            entry["mode"] = mode
        fname = part.get("file")
        if not isinstance(fname, str) or not fname.strip():
            problems.append(_problem(_line(part, key="file") if "file" in part else line,
                                     f"Part '{pid}' needs a 'file:' line naming its OBJ or STL, like: file: horse_tripo.obj"))
        else:
            fpath = (path.parent / fname.strip()).resolve()
            if not fpath.is_relative_to(path.parent.resolve()):
                problems.append(_problem(_line(part, key="file"), f"'{fname}' isn't in this project's folder. Copy the model into "
                                                                  f"{path.parent} and name just the file, like: file: horse_tripo.obj"))
            elif fpath.suffix.lower() not in repair.SUPPORTED:
                problems.append(_problem(_line(part, key="file"), f"I can't read '{fpath.suffix}' files. Use an OBJ or STL."))
            elif not fpath.exists():
                problems.append(_problem(_line(part, key="file"), f"I can't find '{fname}'. It should be in the same folder as this recipe ({path.parent})."))
            else:
                entry["file"] = fpath

        if "height" in part:
            h = part["height"]
            if not (_is_number(h) and 5 <= h <= 2000):
                problems.append(_problem(_line(part, key="height"), "'height' should be the real height in mm, a number between 5 and 2000, like: height: 70"))
            else:
                entry["height"] = float(h)
                if entry["height"] > out["printer"]["bed"][2]:
                    problems.append(_problem(_line(part, key="height"), f"Part '{pid}' is {h:g} mm tall, which is taller than the printer's {out['printer']['bed'][2]:g} mm build height.", "note"))

        d_up, d_front = repair.default_up_front(entry["file"] or "x.obj")
        up = str(part.get("up", d_up)).strip().lower()
        front = str(part.get("front", d_front)).strip().lower()
        for name, value in (("up", up), ("front", front)):
            if value not in DIRECTIONS:
                problems.append(_problem(_line(part, key=name), f"'{name}' should be one of: x, y, z, -x, -y, -z."))
        if up in DIRECTIONS and front in DIRECTIONS:
            if up.lstrip("+-") == front.lstrip("+-"):
                problems.append(_problem(_line(part, key="front") if "front" in part else _line(part, key="up"),
                                         f"'up' and 'front' can't both lie along {up.lstrip('+-')}. Pick two different directions."))
            else:
                entry["up"], entry["front"] = up.lstrip("+"), front.lstrip("+")

        rep = part.get("repair")
        if rep is not None:
            if not isinstance(rep, dict):
                problems.append(_problem(_line(part, key="repair"), "'repair' should have its settings on the lines below it, indented."))
            else:
                for key, value in rep.items():
                    rule = REPAIR_RULES.get(key)
                    where = _line(rep, key=key)
                    if rule is None:
                        problems.append(_unknown(rep, key, list(REPAIR_RULES), "repair setting"))
                    elif rule[0] == "choice":
                        if str(value).strip().lower() not in rule[1]:
                            problems.append(_problem(where, f"'{key}' should be one of: {', '.join(rule[1])}."))
                        else:
                            entry["repair"][key] = str(value).strip().lower()
                    elif rule[0] == "number_or_auto" and str(value).strip().lower() == "auto":
                        entry["repair"][key] = "auto"
                    elif key == "flatten_bottom" and str(value).strip().lower() == "back":
                        entry["repair"][key] = "back"
                    elif rule[0] == "yesno":
                        yn = _yes_no(value)
                        if yn is None:
                            problems.append(_problem(where, f"'{key}' should be yes or no."))
                        else:
                            entry["repair"][key] = yn
                    else:
                        if not _is_number(value) or not (rule[1] <= value <= rule[2]):
                            problems.append(_problem(where, f"'{key}' should be a number between {rule[1]:,} and {rule[2]:,}"
                                                     + ((", or auto (or back, for a figure lying face up)." if key == "flatten_bottom" else ", or auto.")
                                                        if rule[0] == "number_or_auto" else ".")))
                        elif rule[0] == "whole" and float(value) != int(value):
                            problems.append(_problem(where, f"'{key}' should be a whole number."))
                        else:
                            entry["repair"][key] = int(value) if rule[0] == "whole" else float(value)

        if "colors" in part and part["colors"] is not None:
            entry["colors"] = _read_colors(part, pid, path.parent, problems)

        if "keyring" in part and part["keyring"] is not None:
            entry["keyring"] = _read_keyring(part, pid, problems)

        if "edits" in part and part["edits"] is not None:
            entry["edits"] = _read_edits(part, pid, problems)

        if "smooth" in part and part["smooth"] is not None:         # smoothed (CAD studio A7 mesh tools): how many gentle passes
            sm = part["smooth"]
            if _is_number(sm) and 0 <= float(sm) <= 20:
                entry["smooth"] = int(sm)
            else:
                problems.append(_problem(_line(part, key="smooth"), f"Part '{pid}': 'smooth' should be how many passes, 0 to 20.", "note"))

        if "hollow" in part and part["hollow"] is not None:         # hollowed out for printing, with drain holes
            from . import printprep
            h = part["hollow"]
            if _yes_no(h) is not None:
                h = {} if _yes_no(h) else None
            if isinstance(h, dict):
                wall, drain = h.get("wall", 2.0), h.get("drain", 3.0)
                if not (_is_number(wall) and printprep.WALL_RANGE[0] <= float(wall) <= printprep.WALL_RANGE[1]):
                    problems.append(_problem(_line(part, key="hollow"), f"Part '{pid}': the hollow 'wall' should be {printprep.WALL_RANGE[0]:g} to {printprep.WALL_RANGE[1]:g} mm.", "note"))
                elif not (_is_number(drain) and (float(drain) == 0 or printprep.DRAIN_RANGE[0] <= float(drain) <= printprep.DRAIN_RANGE[1])):
                    problems.append(_problem(_line(part, key="hollow"), f"Part '{pid}': the 'drain' holes should be 0 (none) or {printprep.DRAIN_RANGE[0]:g} to {printprep.DRAIN_RANGE[1]:g} mm.", "note"))
                else:
                    entry["hollow"] = {"wall": float(wall), "drain": float(drain)}
            elif h is not None:
                problems.append(_problem(_line(part, key="hollow"), f"Part '{pid}': 'hollow' should have wall and drain under it, like wall: 2.", "note"))

        if "sculpt" in part and part["sculpt"] is not None:
            name = str(part["sculpt"]).strip()
            if not name.lower().endswith(".npz") or "/" in name or "\\" in name:
                problems.append(_problem(_line(part, key="sculpt"), f"Part '{pid}': 'sculpt' should be the name of the sculpting file beside this "
                                                                     "recipe, like dog_sculpt.npz.", "note"))
            elif not (path.parent / name).exists():
                problems.append(_problem(_line(part, key="sculpt"), f"Part '{pid}': I can't find the sculpting file '{name}' beside this recipe, "
                                                                     "so the model is built without its sculpting.", "note"))
            else:
                entry["sculpt"] = path.parent / name

        if "joints" in part and part["joints"] is not None:
            entry["joints"], entry["spine"] = _read_joints(part, pid, problems, MODE_JOINT[entry["mode"]])

        if not any(p["level"] == "error" for p in problems[problems_before:]):
            out["parts"].append(entry)

    for part, pid, line in doors_waiting:
        _read_hinged(part, pid, line, out["parts"], problems)
    if not out["parts"] and not any(p["level"] == "error" for p in problems):
        problems.append(_problem(None, "There are no parts in this recipe that I can build yet."))
    return out, problems


def has_errors(problems):
    return any(p["level"] == "error" for p in problems)


def explain(problems):
    """Problems as plain text lines, for the command line and the report."""
    lines = []
    for p in problems:
        tag = "Note" if p["level"] == "note" else "Problem"
        where = f"line {p['line']}: " if p["line"] else ""
        lines.append(f"{tag} - {where}{p['text']}")
    return lines


def joint_min_mm(resolved):
    """Smallest body width that can host the smallest ball joint with proper walls."""
    return round(MIN_BALL_MM + 2 * resolved["calibration"]["ball"] + 2 * MIN_SOCKET_WALL_MM, 2)


def _tidy(value):
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float) and value == int(value):
        return int(value)
    if isinstance(value, float):
        return round(value, 3)
    return value


def create(path: str | Path, project: str, part_id: str, file: str, height: float, up: str, front: str):
    """Write a fresh recipe for one mesh part."""
    gaps = {k: _tidy(float(v)) for k, v in calibrate.current().items()}
    text = TEMPLATE.format(project=project, part_id=part_id, file=file, height=_tidy(float(height)), up=up, front=front, **gaps)
    Path(path).write_text(text, encoding="utf-8")


def update(path: str | Path, part_id: str | None, changes: dict):
    """Write changes made in the 3D view back into the recipe, keeping the owner's comments and layout.
    `changes` may hold height, up, front and a 'repair' dict."""
    path = Path(path)
    y = _yaml()
    doc = y.load(path.read_text(encoding="utf-8-sig"))
    part = None
    for p in doc.get("parts") or []:
        if isinstance(p, dict) and (part_id is None or str(p.get("id")) == part_id):
            part = p
            break
    if part is None:
        raise KeyError(part_id)
    for key in ("height", "up", "front"):
        if key in changes:
            part[key] = _tidy(changes[key])
    if changes.get("repair"):
        if not isinstance(part.get("repair"), dict):
            part["repair"] = CommentedMap()
        for key, value in changes["repair"].items():
            if key in REPAIR_RULES:
                part["repair"][key] = _tidy(value)
    buf = io.StringIO()
    y.dump(doc, buf)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(buf.getvalue(), encoding="utf-8")
    os.replace(tmp, path)


def _load(path):
    y = _yaml()
    return y, y.load(Path(path).read_text(encoding="utf-8-sig"))


def _store(path, y, doc):
    path = Path(path)
    buf = io.StringIO()
    y.dump(doc, buf)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(buf.getvalue(), encoding="utf-8")
    os.replace(tmp, path)


def _find_part(doc, part_id):
    for p in doc.get("parts") or []:
        if isinstance(p, dict) and (part_id is None or str(p.get("id")) == part_id):
            return p
    raise KeyError(part_id)


def _row(values, digits):
    seq = CommentedSeq([_tidy(round(float(v), digits)) for v in values])
    seq.fa.set_flow_style()                     # keep it on one line: [50, 30, 62]
    return seq


def add_joint(path, part_id, at_percent, axis, joint_type=None, name=None, bends=None):
    """A joint was clicked onto the model: write it into the recipe. Returns the new joint's id.
    name: a plain word such as "neck" from the guided buttons; a number is added if it is taken ("leg", "leg2").
    bends: for a hinge, which way it folds (back = a knee, front = an elbow)."""
    y, doc = _load(path)
    part = _find_part(doc, part_id)
    if not isinstance(part.get("joints"), list):
        part["joints"] = CommentedSeq()
    jid = _new_joint(part, at_percent, axis, joint_type, name)
    if bends:
        new = next(j for j in part["joints"] if isinstance(j, dict) and str(j.get("id")) == jid)
        new["bends"] = bends
        new.yaml_add_eol_comment("which way the hinge folds: back (a knee), front (an elbow) or out (a shoulder)", "bends")
    _store(path, y, doc)
    return jid


def _new_joint(part, at_percent, axis, joint_type=None, name=None):
    used = {str(j.get("id")) for j in part["joints"] if isinstance(j, dict)}
    word = "".join(ch for ch in str(name or "").lower() if ch.isalpha())[:20]
    if word:
        jid, n = word, 2
        while jid in used:
            jid, n = f"{word}{n}", n + 1
    else:
        n = 1
        while f"joint{n}" in used:
            n += 1
        jid = f"joint{n}"
    j = CommentedMap()
    j["id"] = jid
    if joint_type:
        j["type"] = joint_type
    j["at"] = _row(at_percent, 1)
    j["axis"] = _row(axis, 3)
    j["d"] = "auto"
    j.yaml_add_eol_comment("where: percent across, front-to-back and up the model", "at")
    j.yaml_add_eol_comment("direction of the cut", "axis")
    j.yaml_add_eol_comment("ball diameter in mm (auto = half the body's width there)", "d")
    part["joints"].append(j)
    return j["id"]


def _spine_item(part):
    for i, j in enumerate(part.get("joints") or []):
        if isinstance(j, dict) and "auto_spine" in j:
            return i
    return None


def set_spine(path, part_id, n=None, along=None, kind=None, figure=None):
    """Set how many joints are placed along the body automatically (0 = none), which way the spine runs, and what
    kind of joint they are (kind "auto" = the usual one for the part's mode)."""
    y, doc = _load(path)
    part = _find_part(doc, part_id)
    if not isinstance(part.get("joints"), list):
        part["joints"] = CommentedSeq()
    i = _spine_item(part)
    if n is not None and int(n) <= 0:
        if i is not None:
            del part["joints"][i]
    else:
        if i is None:
            item = CommentedMap()
            item["auto_spine"] = int(n if n is not None else 0)
            item.yaml_add_eol_comment("how many joints to place along the body automatically", "auto_spine")
            part["joints"].append(item)
        else:
            item = part["joints"][i]
            if n is not None:
                item["auto_spine"] = int(n)
        if along is not None:
            if along == "auto":
                item.pop("along", None)
            else:
                item["along"] = along
        if kind is not None:
            if kind == "auto":
                item.pop("type", None)
            else:
                item["type"] = kind
        if figure is not None:
            if figure:
                item["figure"] = True
                item.yaml_add_eol_comment("joints at a lying figure's neck and waist", "figure")
            else:
                item.pop("figure", None)
    if not part["joints"]:
        del part["joints"]
    _store(path, y, doc)


def keep_spine_joints(path, part_id, placed):
    """Turn the automatic joints into ordinary joints of your own, so each can be changed or deleted.
    `placed` is a list of (position in percent, cut direction). Returns the new joint ids, in the same order."""
    y, doc = _load(path)
    part = _find_part(doc, part_id)
    if not isinstance(part.get("joints"), list):
        part["joints"] = CommentedSeq()
    i = _spine_item(part)
    kind = None
    if i is not None:
        kind = part["joints"][i].get("type")                # automatic flexi joints stay flexi when kept
        del part["joints"][i]
    ids = [_new_joint(part, at, axis, kind) for at, axis in placed]
    if not part["joints"]:
        del part["joints"]
    _store(path, y, doc)
    return ids


def update_joint(path, part_id, joint_id, changes):
    """Change settings of one joint. A value of None removes the line (back to the default)."""
    y, doc = _load(path)
    part = _find_part(doc, part_id)
    for j in part.get("joints") or []:
        if isinstance(j, dict) and str(j.get("id")) == joint_id:
            for key, value in changes.items():
                if key not in JOINT_KEYS or key == "id":
                    continue
                if key in ("at", "axis") and value is not None:
                    j[key] = _row(value, 1 if key == "at" else 3)
                elif key == "d" and value is None:
                    j["d"] = "auto"
                elif value is None or (key == "flip" and not value):
                    j.pop(key, None)
                else:
                    j[key] = _tidy(value)
            _store(path, y, doc)
            return
    raise KeyError(joint_id)


def delete_joint(path, part_id, joint_id):
    y, doc = _load(path)
    part = _find_part(doc, part_id)
    joints = part.get("joints") or []
    for i, j in enumerate(joints):
        if isinstance(j, dict) and str(j.get("id")) == joint_id:
            del joints[i]
            if not joints:
                del part["joints"]
            _store(path, y, doc)
            return
    raise KeyError(joint_id)


def turn_joints(path, part_id, quarter):
    """The model was quarter-turned: move every joint with it. `quarter` is the 3x3 turn."""
    y, doc = _load(path)
    part = _find_part(doc, part_id)
    changed = False
    for j in part.get("joints") or []:
        if not isinstance(j, dict) or not _three_numbers(j.get("at")):
            continue
        centred = [float(v) / 100 - 0.5 for v in j["at"]]
        turned = [sum(quarter[r][c] * centred[c] for c in range(3)) for r in range(3)]
        j["at"] = _row([(v + 0.5) * 100 for v in turned], 1)
        if _three_numbers(j.get("axis")):
            j["axis"] = _row([sum(quarter[r][c] * float(j["axis"][c]) for c in range(3)) for r in range(3)], 3)
        changed = True
    i = _spine_item(part)
    if i is not None and str(part["joints"][i].get("along", "auto")) in SPINE_ALONG[1:]:
        names = SPINE_ALONG[1:]
        order = {"side-to-side": 0, "front-to-back": 1, "up-and-down": 2}
        old = order[str(part["joints"][i]["along"])]
        new = max(range(3), key=lambda r: abs(quarter[r][old]))
        part["joints"][i]["along"] = next(k for k in names if order[k] == new)
        changed = True
    if changed:
        _store(path, y, doc)


def set_calibration(path, values: dict):
    """Write joint gaps into the recipe's calibration block (making the block if it isn't there)."""
    y, doc = _load(path)
    cal = doc.get("calibration")
    if not isinstance(cal, dict):
        cal = CommentedMap()
        position = list(doc).index("parts") if "parts" in doc else len(doc)
        doc.insert(position, "calibration", cal,
                   comment="the joint gaps (mm per side) this project was built with, so a reprint comes out the same")
    for key, value in values.items():
        if key not in CALIBRATION_DEFAULTS:
            continue
        if key not in cal and len(cal):
            # a new line goes directly under the last one: any blank line that followed the block stays after it
            last = list(cal)[-1]
            trailing = cal.ca.items.get(last)
            cal[key] = _tidy(float(value))
            if trailing and trailing[2] is not None and not trailing[2].value.strip():
                cal.ca.items[key] = [None, None, trailing[2], None]
                trailing[2] = None
        else:
            cal[key] = _tidy(float(value))
    _store(path, y, doc)


def record_calibration(path) -> bool:
    """Make sure the recipe says which gaps it is built with. Any that are missing are filled in
    with the printer's current numbers. Returns True if the file was changed."""
    try:
        _, doc = _load(path)
    except Exception:                                   # unreadable recipe: read() will explain what is wrong
        return False
    if not isinstance(doc, dict) or not isinstance(doc.get("parts"), list):
        return False
    cal = doc.get("calibration")
    if cal is not None and not isinstance(cal, dict):
        return False
    missing = {k: v for k, v in calibrate.current().items() if cal is None or k not in cal}
    if not missing:
        return False
    set_calibration(path, missing)
    return True


def set_colors(path, part_id, values):
    """Write a model's colour settings into the recipe. `values` is None to print in one colour again, or
    {"count", "picture", "change", "merge", "paint"}: only the keys given are touched, and a value of None removes that line."""
    from ruamel.yaml.scalarstring import DoubleQuotedScalarString
    y, doc = _load(path)
    part = _find_part(doc, part_id)
    if values is None:
        part.pop("colors", None)
        _store(path, y, doc)
        return
    if not isinstance(part.get("colors"), dict):
        fresh = y.load("colors:                        # print it in more than one colour\n"
                       "  count: 4                     # how many colours to reduce the model's own colours to (1 to 8)\n")["colors"]
        keys = list(part)
        position = keys.index("joints") if "joints" in keys else len(keys)
        part.insert(position, "colors", fresh, comment="print it in more than one colour")
    block = part["colors"]
    for key, value in values.items():
        if value is None or value == {}:
            block.pop(key, None)
        elif isinstance(value, dict):
            flow = CommentedMap()
            for k in sorted(value):
                flow[int(k)] = DoubleQuotedScalarString(value[k]) if key == "change" else int(value[k])
            flow.fa.set_flow_style()
            block[key] = flow
        else:
            block[key] = _tidy(value)
    _store(path, y, doc)


def set_mode(path, part_id, mode):
    """Switch a part between flexi (one print, already moving) and assembly (parts that snap together).
    Every joint then follows the new mode: lines that pinned a joint to one type are removed."""
    y, doc = _load(path)
    part = _find_part(doc, part_id)
    if mode == "flexi":
        part.pop("mode", None)                          # flexi is the default, so the line isn't needed
    else:
        if "mode" not in part:
            keys = list(part)
            position = keys.index("repair") if "repair" in keys else keys.index("joints") if "joints" in keys else len(keys)
            part.insert(position, "mode", mode, comment="flexi = one print, already moving; assembly = parts that snap together")
        else:
            part["mode"] = mode
    for j in part.get("joints") or []:
        if isinstance(j, dict) and "auto_spine" not in j:
            j.pop("type", None)
    _store(path, y, doc)


def _read_design(part, pid, line, problems):
    """A part built on the shape board. Any shape line that can't be read is left out with a note; the rest still build."""
    from . import design
    for key in part:
        if key not in ("id", "type", "shapes", "sizes", "sets", "set"):
            problems.append(_unknown(part, key, ["id", "type", "shapes", "sizes", "sets", "set"], "setting"))
    rows = part.get("shapes") or []
    entry = {"id": pid, "type": "design", "line": line, "shapes": [], "sizes": {}, "sets": {}, "set": None}
    # named sizes: a number, or a sum of other sizes ("width/2 + wall")
    sizes = part.get("sizes") or {}
    if not isinstance(sizes, dict):
        problems.append(_problem(_line(part, key="sizes"), f"Part '{pid}': 'sizes' should be names with a number or a sum, like width: 60.", "note"))
        sizes = {}
    for k, v in sizes.items():
        name = design.size_name(k)
        if not name or not (isinstance(v, (int, float, str)) and not isinstance(v, bool)) or len(str(v)) > 120:
            problems.append(_problem(_line(part, key="sizes"), f"Part '{pid}': the size '{k}' should be a name (letters, numbers, _) with a number or a sum. I left it out.", "note"))
            continue
        entry["sizes"][name] = str(v).strip()
    sets = part.get("sets") or {}
    if isinstance(sets, dict):
        for set_name, vals in sets.items():
            set_name = str(set_name).strip()[:30]
            if not set_name or set_name == design.MAIN_SET or not isinstance(vals, dict):
                continue
            entry["sets"][set_name] = {design.size_name(k): str(v).strip() for k, v in vals.items() if design.size_name(k) in entry["sizes"]}
    if part.get("set") is not None and str(part.get("set")).strip() in entry["sets"]:
        entry["set"] = str(part.get("set")).strip()
    said = []
    for set_name in [None, *entry["sets"]]:                 # every size set is checked, not just the one shown
        for msg in design.size_values(entry["sizes"], entry["sets"], set_name)[1]:
            msg = msg if set_name is None else f"In the {set_name} set: {msg[0].lower()}{msg[1:]}"
            if msg not in said:
                said.append(msg)
                problems.append(_problem(_line(part, key="sizes"), f"Part '{pid}': {msg}", "note"))
    if not isinstance(rows, list):
        problems.append(_problem(_line(part, key="shapes"), f"Part '{pid}': 'shapes' should be a list, one shape per line starting with '-'."))
        return entry
    for n, s in enumerate(rows, 1):
        where = _line(rows, index=n - 1)
        bad = lambda why: problems.append(_problem(where, f"Part '{pid}', shape {n}: {why} I left it out.", "note"))   # noqa: E731
        if not isinstance(s, dict):
            bad("it should be settings like shape: box.")
            continue
        kind = str(s.get("shape", "")).strip().lower()
        if kind not in design.KINDS:
            bad(f"'shape' should be one of: {', '.join(design.KINDS)}.")
            continue
        item = {"shape": kind, "turn": 0.0, "hole": False}
        ok = True
        for key in ("size", "at"):
            v = s.get(key)
            if not (isinstance(v, (list, tuple)) and len(v) == 3 and all(_is_number(x) for x in v)):
                bad(f"'{key}' should be three numbers in mm.")
                ok = False
                break
            item[key] = [float(x) for x in v]
        if not ok:
            continue
        if kind == "model":                            # a model is sized by its height; its width and depth follow from its shape
            item["size"][:2] = [min(design.LARGEST_MM * 3, max(design.SMALLEST_MM, x)) for x in item["size"][:2]]
        if not all(design.SMALLEST_MM <= x <= design.LARGEST_MM for x in item["size"][(2 if kind == "model" else 0):]):
            bad(f"each size should be between {design.SMALLEST_MM:g} and {design.LARGEST_MM:g} mm.")
            continue
        if "turn" in s:
            if not _is_number(s["turn"]):
                bad("'turn' should be a number of degrees.")
                continue
            item["turn"] = float(s["turn"]) % 360
        if "hole" in s:
            yn = _yes_no(s["hole"])
            if yn is None:
                bad("'hole' should be yes or no.")
                continue
            item["hole"] = yn
        if kind == "tube":
            wall = s.get("wall", design.WALL_MM)
            if not _is_number(wall) or not 0.4 <= float(wall) < item["size"][0] / 2:
                bad("a tube's 'wall' should be a number of mm, less than half of its size across.")
                continue
            item["wall"] = float(wall)
        if kind == "drawing":
            pts = s.get("points")
            if not (isinstance(pts, (list, tuple)) and 3 <= len(pts) <= design.MOST_POINTS and
                    all(isinstance(q, (list, tuple)) and len(q) == 2 and all(_is_number(c) and abs(float(c)) <= 1000 for c in q) for q in pts)):
                bad(f"a drawing's 'points' should be 3 to {design.MOST_POINTS} pairs of numbers, like [10, 5].")
                continue
            item["points"] = [[float(q[0]), float(q[1])] for q in pts]
            item["mode"] = "spin" if str(s.get("mode", "pull")).strip().lower() == "spin" else "pull"
            # how it is pulled or spun (CAD studio A4); a setting that can't be read is left at its plain value
            way = str(s.get("extrude", "out")).strip().lower()
            if way in design.PULLS and way != "out":
                item["extrude"] = way
            top = str(s.get("top", "same")).strip().lower()
            if top in design.TOPS and top != "same":
                item["top"] = top
            for key, lo, hi in (("top_scale", 1, 400), ("twist", -1440, 1440), ("angle", 1, 360), ("frame", 0.4, 50)):
                if key in s:
                    if _is_number(s[key]) and lo <= float(s[key]) <= hi:
                        item[key] = float(s[key])
                    else:
                        bad(f"'{key}' should be a number from {lo} to {hi}.")
                        ok = False
                        break
            if not ok:
                continue
        if kind == "model":
            item["model"] = str(s.get("model", "")).strip()[:300]
            if not item["model"]:
                bad("a model shape needs 'model': which model it is.")
                continue
        # the steps' extra settings (CAD studio A1-A3): each one that can't be read is dropped with a note
        note = lambda why: problems.append(_problem(where, f"Part '{pid}', shape {n}: {why} I left that setting out.", "note"))   # noqa: E731
        if _is_number(s.get("id")):
            item["id"] = int(s["id"])
        for flag in ("off", "free", "overlap"):
            if flag in s:
                yn = _yes_no(s[flag])
                if yn is None:
                    note(f"'{flag}' should be yes or no.")
                elif yn:
                    item[flag] = True
        if "tilt" in s:
            v = s["tilt"]
            if isinstance(v, (list, tuple)) and len(v) == 2 and all(_is_number(x) for x in v):
                item["tilt"] = [float(x) % 360 for x in v]
            else:
                note("'tilt' should be two numbers: degrees round left-right and round front-back.")
        if "flip" in s:
            f = "".join(c for c in "xyz" if c in str(s["flip"]).lower())
            if f:
                item["flip"] = f
        if "repeat" in s:
            rp = s["repeat"]
            if isinstance(rp, dict) and str(rp.get("kind", "")).lower() in design.REPEATS and _is_number(rp.get("n", 1)):
                r = {"kind": str(rp["kind"]).lower(), "n": max(1, min(design.MOST_COPIES, int(rp.get("n", 1))))}
                if r["kind"] == "grid":
                    r["m"] = max(1, min(design.MOST_COPIES, int(rp.get("m", 1)) if _is_number(rp.get("m", 1)) else 1))
                if r["kind"] in ("row", "grid"):
                    r["gap"] = float(rp.get("gap", 25)) if _is_number(rp.get("gap", 25)) else 25.0
                    if r["kind"] == "grid":
                        r["gap2"] = float(rp.get("gap2", r["gap"])) if _is_number(rp.get("gap2", r["gap"])) else r["gap"]
                if r["kind"] == "ring" and _is_number(rp.get("about")):
                    r["about"] = int(rp["about"])
                if r["kind"] == "path":                     # copies along a drawing's line (its id), open or all the way round
                    if _is_number(rp.get("along")):         # (with no drawing named, the build says so and makes just the shape)
                        r["along"] = int(rp["along"])
                    for flag in ("closed", "follow"):
                        if _yes_no(rp.get(flag)):
                            r[flag] = True
                    if "gap" in rp:                         # a set gap between copies instead of how many
                        if _is_number(rp["gap"]) and float(rp["gap"]) > 0:
                            r["gap"] = min(design.LARGEST_MM, max(design.SMALLEST_GAP_MM, float(rp["gap"])))
                        else:
                            note("A pattern along a drawing: 'gap' should be the mm between copies, more than 0.")
                item["repeat"] = r
            else:
                note("'repeat' should say kind: row, grid, ring or path, and n: how many.")
        if "only" in s and item["hole"]:
            if _is_number(s["only"]):
                item["only"] = int(s["only"])
            elif isinstance(s["only"], (list, tuple)) and s["only"] and all(_is_number(x) for x in s["only"]):
                item["only"] = design.only_value(list(s["only"]))       # several shapes: a list of their ids
            else:
                note("'only' should be the id number of the shape the hole cuts, or a list of ids like [1, 2].")
        if "shell" in s:
            if _is_number(s["shell"]) and 0.4 <= float(s["shell"]) <= 50:
                item["shell"] = float(s["shell"])
                o = str(s.get("open", "top")).strip().lower()
                item["open"] = o if o in design.OPENINGS else "top"
            else:
                note("'shell' should be the wall thickness in mm, from 0.4 to 50.")
        if "edges" in s:
            e = " ".join(str(s["edges"]).replace("-", " ").replace("_", " ").lower().split())
            if e in design.BOX_EDGES and item["shape"] != "box":
                note("'edges' names one edge (like top front) only on a box; here it should be all, top, bottom or upright.")
            elif e in design.EDGE_CHOICES:
                item["edges"] = e
        if "use" in s:
            u = s["use"]
            if isinstance(u, dict):
                item["use"] = {k: str(v).strip()[:120] for k, v in u.items() if k in design.USE_KEYS and str(v).strip()}
                if not item["use"]:
                    item.pop("use")
            else:
                note("'use' should say which number comes from which size, like w: width.")
        for flag in ("apart", "fit"):
            if flag in s:
                yn = _yes_no(s[flag])
                if yn is None:
                    bad(f"'{flag}' should be yes or no.")
                    ok = False
                    break
                item[flag] = yn
        if not ok:
            continue
        if kind == "text":
            item["text"] = str(s.get("text", design.DEFAULT_TEXT))[:200] or design.DEFAULT_TEXT
            item["font"] = str(s.get("font", design.DEFAULT_FONT))[:80] or design.DEFAULT_FONT
        if "moves" in s or (kind == "split" and "lip" in s):        # joints and lips (CAD studio A6)
            from . import cad_fits
            if "moves" in s:
                mv = cad_fits.clean_moves(s["moves"])
                if mv:
                    item["moves"] = mv
                else:
                    note("'moves' should say kind: turn or slide, the axis, where it turns (at), and how far (lo, hi).")
            if kind == "split" and _yes_no(s.get("lip")):
                item["lip"] = True
        if kind in ("screw", "thread", "picture", "text"):        # screw holes, threads, pictures, wrapping (CAD studio A5)
            from . import cad_extras
            more, why = cad_extras.extra_fields(s, kind)
            if kind == "picture" and "picture" not in more:
                bad(why[0])
                continue
            for w in why:
                note(w)
            item.update(more)
            if kind == "screw":
                item["hole"] = True
        if "colour" in s or "color" in s:                   # which filament a solid shape prints in (1 if not said)
            c = s.get("colour", s.get("color"))
            if _is_number(c) and float(c) == int(float(c)) and 1 <= int(float(c)) <= design.COLOURS:
                if int(float(c)) > 1 and not item["hole"]:
                    item["colour"] = int(float(c))
            else:
                note(f"'colour' should be a filament number from 1 to {design.COLOURS}.")
        if "round" in s:
            if not _is_number(s["round"]) or not 0 <= float(s["round"]) <= 100:
                bad("'round' should be how many mm to round the edges by, from 0 to 100.")
                continue
            item["round"] = float(s["round"])
            item["edge"] = "bevel" if str(s.get("edge", "round")).strip().lower() == "bevel" else "round"
        entry["shapes"].append(item)
    return entry


def _read_maker(part, pid, line, problems):
    """A part made from a template in the maker library. Settings are kept as written; the template keeps them in range."""
    from . import makers
    for key in part:
        if key not in ("id", "type", "template", "output", "settings"):
            problems.append(_unknown(part, key, ["id", "type", "template", "output", "settings"], "setting"))
    tid = str(part.get("template", "")).strip()
    if tid not in makers.TEMPLATES:
        problems.append(_problem(_line(part, key="template") if "template" in part else line,
                                 f"Part '{pid}': I don't know the template '{tid}'. Start it again from New > Make something."))
        return None
    output = str(part.get("output", makers.TEMPLATES[tid]["outputs"][0])).strip().lower()
    if output not in makers.TEMPLATES[tid]["outputs"]:
        problems.append(_problem(_line(part, key="output"), f"Part '{pid}': this template makes {' or '.join(makers.TEMPLATES[tid]['outputs'])}, "
                                                             f"not '{output}'. I used {makers.TEMPLATES[tid]['outputs'][0]}.", "note"))
        output = makers.TEMPLATES[tid]["outputs"][0]
    settings = part.get("settings") or {}
    if not isinstance(settings, dict):
        problems.append(_problem(_line(part, key="settings"), f"Part '{pid}': 'settings' should be lines below it, indented, like: text: Lilly", "note"))
        settings = {}
    return {"id": pid, "type": "maker", "line": line, "template": tid, "output": output,
            "settings": makers.clean_settings(tid, dict(settings))}


MAKER_TEMPLATE = """\
# Articulator recipe. This file IS the project.
# Edit it in Notepad and save - the 3D view reloads by itself.

project: {project}

printer:
  bed: [256, 256, 256]       # build space in mm
  material: PLA
  nozzle: 0.4
  bridge: 8

calibration:
  ball: {ball}
  hinge: {hinge}
  axle: {axle}
  fit: {fit}
  catch: {catch}

parts:
  - id: {part_id}
    type: maker                # made from a template in the maker library
    template: {template}
    output: {output}           # 3d (print it) or laser (cut it)
"""


def create_maker(path, project, template, output, settings, part_id="make"):
    gaps = {k: _tidy(float(v)) for k, v in calibrate.current().items()}
    Path(path).write_text(MAKER_TEMPLATE.format(project=project, part_id=part_id, template=template, output=output, **gaps), encoding="utf-8")
    set_maker(path, part_id, output, settings)


def set_maker(path, part_id, output, settings):
    """Write a template part's output (3d or laser) and its settings into the recipe."""
    y, doc = _load(path)
    part = _find_part(doc, part_id)
    part["output"] = output
    rows = CommentedMap()
    for k, v in settings.items():
        if isinstance(v, float):
            v = _tidy(v)
        rows[k] = v
    part["settings"] = rows
    _store(path, y, doc)


def create_design(path, project, part_id="design"):
    """Write a fresh recipe with an empty shape board."""
    gaps = {k: _tidy(float(v)) for k, v in calibrate.current().items()}
    Path(path).write_text(DESIGN_TEMPLATE.format(project=project, part_id=part_id, **gaps), encoding="utf-8")


def set_design_shapes(path, part_id, shapes):
    """Write every shape on the board into the recipe, in order."""
    from . import design
    y, doc = _load(path)
    part = _find_part(doc, part_id)
    rows = CommentedSeq()
    for s in shapes:
        row = CommentedMap()
        row["shape"] = s["shape"]
        row["size"] = _row(s["size"], 2)
        row["at"] = _row(s["at"], 2)
        if s.get("turn"):
            row["turn"] = _tidy(float(s["turn"]))
        if s.get("hole"):
            row["hole"] = True
        if s["shape"] == "tube" and s.get("wall") is not None:
            row["wall"] = _tidy(float(s["wall"]))
        if s["shape"] == "text":
            row["text"] = str(s.get("text") or "")
            row["font"] = str(s.get("font") or "")
        if s["shape"] == "model":
            row["model"] = str(s.get("model") or "")
        if s.get("moves"):
            mv = CommentedMap()
            for k in ("kind", "axis", "at", "lo", "hi"):
                mv[k] = s["moves"][k] if k == "kind" else _row(s["moves"][k], 2) if k in ("axis", "at") else _tidy(float(s["moves"][k]))
            mv.fa.set_flow_style()
            row["moves"] = mv
        if s["shape"] == "split" and s.get("lip"):
            row["lip"] = True
        for key in ("screw", "head", "pitch", "hand", "picture", "wrap"):
            if s.get(key) is not None and s["shape"] in ("screw", "thread", "picture", "text"):
                row[key] = _tidy(float(s[key])) if key == "pitch" else int(s[key]) if key == "wrap" else str(s[key])
        if s["shape"] == "drawing":
            pts = CommentedSeq()
            for q in s.get("points") or []:
                pts.append(_row(q, 2))
            row["points"] = pts
            if s.get("mode") == "spin":
                row["mode"] = "spin"
                if s.get("angle") and float(s["angle"]) < 360:
                    row["angle"] = _tidy(float(s["angle"]))
            else:
                if s.get("extrude") in ("in", "both"):
                    row["extrude"] = s["extrude"]
                if s.get("top") in ("circle", "square"):
                    row["top"] = s["top"]
                if s.get("top_scale") is not None and abs(float(s["top_scale"]) - 100) > 0.01:
                    row["top_scale"] = _tidy(float(s["top_scale"]))
                if s.get("twist"):
                    row["twist"] = _tidy(float(s["twist"]))
                if s.get("frame"):
                    row["frame"] = _tidy(float(s["frame"]))
        if s.get("apart") and not s.get("hole"):
            row["apart"] = True
        if s.get("fit") and s.get("hole"):
            row["fit"] = True
        if s.get("round"):
            row["round"] = _tidy(float(s["round"]))
            if s.get("edge") == "bevel":
                row["edge"] = "bevel"
            if s.get("edges") and s["edges"] != "all":
                row["edges"] = s["edges"]
        if s.get("colour") and int(s["colour"]) > 1 and not s.get("hole"):
            row["colour"] = int(s["colour"])
        if s.get("id") is not None:
            row["id"] = int(s["id"])
        for flag in ("off", "free", "overlap"):
            if s.get(flag):
                row[flag] = True
        if s.get("tilt") and any(float(v) for v in s["tilt"]):
            row["tilt"] = _row(s["tilt"], 1)
        if s.get("flip"):
            row["flip"] = s["flip"]
        if s.get("repeat"):
            rp = CommentedMap()
            for k in ("kind", "n", "m", "gap", "gap2", "about"):
                if s["repeat"].get(k) is not None:
                    rp[k] = s["repeat"][k] if k == "kind" else _tidy(s["repeat"][k])
            if s["repeat"].get("kind") == "path":
                if s["repeat"].get("along") is not None:
                    rp["along"] = int(s["repeat"]["along"])
                for flag in ("closed", "follow"):
                    if s["repeat"].get(flag):
                        rp[flag] = True
            rp.fa.set_flow_style()
            row["repeat"] = rp
        if s.get("hole") and s.get("only") is not None:
            only = design.only_value(s["only"])
            if isinstance(only, list):
                only = CommentedSeq(only)
                only.fa.set_flow_style()
            if only is not None:
                row["only"] = only
        if s.get("shell"):
            row["shell"] = _tidy(float(s["shell"]))
            row["open"] = s.get("open") or "top"
        if s.get("use"):
            u = CommentedMap((k, v) for k, v in s["use"].items())
            u.fa.set_flow_style()
            row["use"] = u
        rows.append(row)
    part["shapes"] = rows
    _store(path, y, doc)


def _plain(v):
    """A size as written in the recipe: a plain number if it is one, otherwise the sum as words."""
    try:
        return _tidy(float(str(v).strip()))
    except ValueError:
        return str(v).strip()


def set_design_sizes(path, part_id, sizes, sets, active):
    """Write the board's named sizes, its other size sets and which set is shown."""
    y, doc = _load(path)
    part = _find_part(doc, part_id)
    for key in ("sizes", "sets", "set"):
        part.pop(key, None)
    if sizes:
        m = CommentedMap()
        for k, v in sizes.items():
            m[k] = _plain(v)
        part.insert(2, "sizes", m, comment="your sizes: a number, or a sum of other sizes (use them in the shapes with 'use')")
        if sets:
            sm = CommentedMap()
            for name, vals in sets.items():
                inner = CommentedMap((k, _plain(v)) for k, v in vals.items())
                inner.fa.set_flow_style()
                sm[name] = inner
            part.insert(3, "sets", sm, comment="other size sets: only the sizes that are different. Each is saved as its own file")
            if active and active in sets:
                part.insert(4, "set", active, comment="the size set shown")
    _store(path, y, doc)


def create_door(path, project, part_id="door"):
    """Write a fresh recipe for one small test door."""
    gaps = {k: _tidy(float(v)) for k, v in calibrate.current().items()}
    Path(path).write_text(DOOR_TEMPLATE.format(project=project, part_id=part_id, **gaps), encoding="utf-8")


def update_door(path, part_id, changes: dict):
    """Write changes to a door made in the 3D view back into the recipe. `changes` may hold width, height,
    thickness, frame and a 'hinge' dict; a hinge value of None removes that line (back to the default)."""
    y, doc = _load(path)
    part = _find_part(doc, part_id)
    if "width" in changes or "height" in changes:
        old = part.get("size") if isinstance(part.get("size"), list) and len(part["size"]) == 2 else DOOR_DEFAULTS["size"]
        part["size"] = _row([changes.get("width", old[0]), changes.get("height", old[1])], 1)
    for key in ("thickness", "frame"):
        if key in changes:
            part[key] = _tidy(float(changes[key]))
    if changes.get("hinge"):
        if not isinstance(part.get("hinge"), dict):
            part["hinge"] = CommentedMap()
        for key, value in changes["hinge"].items():
            if key not in HINGE_KEYS:
                continue
            if value is None:
                part["hinge"].pop(key, None)
            else:
                part["hinge"][key] = _tidy(value)
        if not part["hinge"]:
            del part["hinge"]
    _store(path, y, doc)


def create_chassis(path, project, part_id="truck"):
    """Write a fresh recipe for one flat chassis on wheels."""
    gaps = {k: _tidy(float(v)) for k, v in calibrate.current().items()}
    Path(path).write_text(CHASSIS_TEMPLATE.format(project=project, part_id=part_id, **gaps), encoding="utf-8")


def update_part(path, part_id, changes: dict):
    """Write simple settings of a code-built part back into the recipe. A value of None removes that line
    (back to the default); a list is written on one line."""
    y, doc = _load(path)
    part = _find_part(doc, part_id)
    for key, value in changes.items():
        if key in ("id", "type"):
            continue
        if value is None:
            part.pop(key, None)
        elif key == "openings":                         # a list of openings, each written on one line
            seq = CommentedSeq()
            for o in value:
                m = CommentedMap()
                m["type"] = o["type"]
                m["at"] = _row(o["at"], 1)
                m["size"] = _row(o["size"], 1)
                m.fa.set_flow_style()
                seq.append(m)
            part[key] = seq
        elif isinstance(value, (list, tuple)) and all(isinstance(v, str) for v in value):
            seq = CommentedSeq(list(value))
            seq.fa.set_flow_style()
            part[key] = seq
        elif isinstance(value, (list, tuple)):
            part[key] = _row(value, 1)
        else:
            part[key] = _tidy(value)
    _store(path, y, doc)


def create_wheel_set(path, project, part_id="wheels"):
    """Write a fresh recipe for a matching set of snap-on wheels."""
    gaps = {k: _tidy(float(v)) for k, v in calibrate.current().items()}
    head = CHASSIS_TEMPLATE.split("parts:")[0].format(project=project, **gaps)
    body = (f"parts:\n  - id: {part_id}\n"
            "    type: wheel_set            # a matching set of snap-on wheels, all on one plate\n"
            "    count: 4                   # 4 or 6\n"
            "    wheel_d: 16                # wheel diameter, mm\n"
            "    wheel_w: 8                 # wheel width, mm\n"
            "    tread: smooth              # the tyre: smooth, grooved or lug\n"
            "    hubcap: yes                # a separate hubcap disc for each wheel, to print in a second colour\n")
    Path(path).write_text(head + body, encoding="utf-8")


PART_WORDS = {
    "wall_panel": ("wall", "    size: [96, 64, 4]          # width, height and thickness in mm\n"),
    "floor_panel": ("floor", "    size: [96, 64, 4]          # width, depth and thickness in mm\n"),
    "roof_panel": ("roof", "    length: 64                 # the building's length over its two gable walls, mm\n"
                           "    span: 96                   # the width of the gable walls, mm\n"
                           "    pitch: 35                  # roof pitch in degrees\n"),
    "ridge": ("ridge", "    length: 80                 # mm\n    pitch: 35                  # roof pitch in degrees\n"),
    "base_plate": ("base", "    room: [96, 64]             # width and depth of the room the walls stand round, mm\n"),
    "corner_post": ("post", "    height: 64                 # mm\n"),
}


def create_building(path, project, parts):
    """Write a fresh recipe holding building parts. `parts` is a list of (id, type, extra lines) - extra lines replace the usual ones."""
    gaps = {k: _tidy(float(v)) for k, v in calibrate.current().items()}
    text = CHASSIS_TEMPLATE.split("parts:")[0].format(project=project, **gaps) + "parts:\n"
    text = text.replace(f"project: {project}\n", f"project: {project}\nscale: 1:24                 # the size of everything here; the 3D view can show a person at this scale\n", 1)
    for pid, ptype, lines in parts:
        text += f"  - id: {pid}\n    type: {ptype}\n" + (lines if lines is not None else PART_WORDS[ptype][1])
    Path(path).write_text(text, encoding="utf-8")


KIT_WORDS = {
    "stable": """\
# A kit is a whole building described in a few lines. Change a size here and every part follows.
kit:
  type: stable               # four walls, a floor, a pitched roof and two hinged half-doors
  size: [180, 120]           # width and depth over the outside of the walls, mm
  wall_height: 120           # height of the walls up to the eaves, mm
  pitch: 35                  # roof pitch in degrees
  door: [50, 90]             # the doorway's width and height, mm
  overhang: 8                # how far the roof sticks out past the walls, mm
  hinge_side: left           # which side of the doorway the hinges are on, seen from outside: left or right
  catch: yes                 # a small ridge that keeps each half-door shut
""",
    "trailer": """\
# A kit is a whole toy described in a few lines. Change a size here and every part follows.
kit:
  type: trailer              # a box on two wheels with a rear door, a lift-off roof and a drawbar that clicks onto a tow ball
  cargo: [90, 40, 80]        # what has to fit inside: the name of one of your projects, or three sizes (length, width, height) in mm
  spare: 8                   # empty space left round it, mm
  wheel_d: 30                # wheel size, mm
  roof: yes                  # a roof panel that pushes on and lifts off
  prop: yes                  # a leg under the drawbar, so the trailer stands level on its own
  hinge_side: left           # which side of the doorway the hinges are on, seen from behind: left or right
  catch: yes                 # a small ridge that keeps each door shut
""",
    "truck": """\
# A kit is a whole toy described in a few lines. Change a size here and every part follows.
kit:
  type: truck                # a cab, a cargo box with a rear door, four wheels and a tow ball
  box: [100, 56, 64]         # the space inside the cargo box: length, width and height, mm
  cab: 44                    # length of the cab, mm
  wheel_d: 30                # wheel size, mm
  hinge_side: left           # which side of the doorway the hinges are on, seen from behind: left or right
  catch: yes                 # a small ridge that keeps each door shut
""",
}
KITS_FOLDER = Path(__file__).resolve().parent.parent / "kits"


def create_kit(path, project, kind="stable", preset=None, cargo=None):
    """Write a fresh recipe for a kit: a built-in one, or a saved preset (a file in the kits folder).
    cargo: for a trailer, the project whose model it should be sized to carry."""
    gaps = {k: _tidy(float(v)) for k, v in calibrate.current().items()}
    text = CHASSIS_TEMPLATE.split("parts:")[0].format(project=project, **gaps)
    text = text.replace(f"project: {project}\n", f"project: {project}\nscale: 1:24                 # the size of everything here; the 3D view can show a person at this scale\n", 1)
    block = KIT_WORDS[kind]
    if cargo:
        block = block.replace("  cargo: [90, 40, 80]        #", f"  cargo: {cargo:<19}#" if len(cargo) < 19 else f"  cargo: {cargo}  #")
    if preset is not None:
        saved = Path(preset).read_text(encoding="utf-8-sig")
        block = saved[saved.index("kit:"):] if "kit:" in saved else block
        block = "# A kit is a whole toy described in a few lines. Change a size here and every part follows.\n" + block
    Path(path).write_text(text + block, encoding="utf-8")


def update_kit(path, changes: dict):
    """Write a kit's settings back into the recipe. A value of None removes that line (back to the usual)."""
    y, doc = _load(path)
    kit = doc.get("kit")
    if not isinstance(kit, dict):
        raise KeyError("kit")
    for key, value in changes.items():
        if key == "type":
            continue
        if value is None:
            kit.pop(key, None)
        elif isinstance(value, bool):
            kit[key] = "yes" if value else "no"
        elif isinstance(value, (list, tuple)):
            kit[key] = _row(value, 1)
        else:
            kit[key] = _tidy(value)
    _store(path, y, doc)


def kit_presets() -> list:
    """The kits saved in the kits folder: [{"name", "file", "type"}]."""
    out = []
    if KITS_FOLDER.is_dir():
        for f in sorted(KITS_FOLDER.glob("*.yaml")):
            try:
                doc = _yaml().load(f.read_text(encoding="utf-8-sig"))
                kind = str(doc["kit"]["type"]).strip().lower()
            except Exception:                           # noqa: BLE001 - a file that isn't a kit is simply not listed
                continue
            if kind in KIT_WORDS:
                out.append({"name": f.stem, "file": f, "type": kind})
    return out


def save_kit_preset(path, name) -> Path:
    """Save this project's kit, with its sizes, as a preset to start new projects from. Returns the preset's file."""
    y, doc = _load(path)
    kit = doc.get("kit")
    if not isinstance(kit, dict):
        raise KeyError("kit")
    KITS_FOLDER.mkdir(exist_ok=True)
    out = KITS_FOLDER / f"{name}.yaml"
    only = CommentedMap()
    only["kit"] = kit
    buf = io.StringIO()
    y.dump(only, buf)
    out.write_text(f"# Articulator kit preset '{name}'. Start a new project from it with 'New from a kit' on the page.\n" + buf.getvalue(), encoding="utf-8")
    return out


def _door_fits(part):
    """(wall id, opening number) a hinged_door entry in a recipe is fitted to, or None."""
    if not isinstance(part, dict) or str(part.get("type", "")).strip().lower() != "hinged_door":
        return None
    found = re.fullmatch(r"\s*([\w\-]+)\s*(?:\.\s*openings\s*\[\s*(\d+)\s*\])?\s*", str(part.get("fits", "")))
    return (found.group(1), int(found.group(2) or 0)) if found else None


def set_door(path, wall_id, settings, opening=0):
    """Give a wall's doorway a hinged door, change it, or (settings None) take it away.
    settings: {"side": left or right, "catch": True or False}. Returns the door's id, or None if there is now no door."""
    y, doc = _load(path)
    parts = doc.get("parts") or []
    at = next((i for i, q in enumerate(parts) if _door_fits(q) == (wall_id, opening)), None)
    if settings is None:
        if at is not None:
            del parts[at]
            _store(path, y, doc)
        return None
    if at is None:
        used = {str(q.get("id")) for q in parts if isinstance(q, dict)}
        name, n = f"{wall_id}_door", 2
        while name in used:
            name, n = f"{wall_id}_door{n}", n + 1
        new = y.load(f"- id: {name}\n  type: hinged_door          # printed inside its wall, already hinged\n"
                     f"  fits: {wall_id}.openings[{opening}]      # the wall, and which of its openings (counted from 0)\n")[0]
        parts.append(new)
        at = len(parts) - 1
    door = parts[at]
    door["side"] = settings.get("side", "left")
    door["catch"] = "yes" if settings.get("catch", True) else "no"
    _store(path, y, doc)
    return str(door.get("id"))


def add_part(path, ptype):
    """Add one more part to a project, with its usual settings. Returns the new part's id."""
    y, doc = _load(path)
    if doc.get("parts") is None and "kit" in doc:       # a kit with nothing added to it yet
        doc["parts"] = CommentedSeq()
    if not isinstance(doc.get("parts"), list):
        raise KeyError("parts")
    used = {str(p.get("id")) for p in doc["parts"] if isinstance(p, dict)}
    base, n = PART_WORDS[ptype][0], 1
    while f"{base}{n}" in used:
        n += 1
    snippet = f"- id: {base}{n}\n  type: {ptype}\n" + PART_WORDS[ptype][1].replace("    ", "  ", 1).replace("\n    ", "\n  ")
    new = y.load(snippet)[0]
    doc["parts"].append(new)
    _store(path, y, doc)
    return f"{base}{n}"


def delete_part(path, part_id):
    """Remove one part from a project. The last part can't be removed: a project needs at least one."""
    y, doc = _load(path)
    parts = doc.get("parts") or []
    for i, p in enumerate(parts):
        if isinstance(p, dict) and str(p.get("id")) == part_id:
            mine = [q for q in parts if _door_fits(q) and _door_fits(q)[0] == part_id]      # a wall's doors go with it
            others = [q for q in parts if q is not p and not any(q is m for m in mine) and not _door_fits(q)]
            if not others and "kit" not in doc and not _door_fits(p):
                raise ValueError("A project needs at least one part. To start again, make a new project.")
            for q in [p] + mine:
                parts.remove(q)
            if not parts and "kit" in doc:
                del doc["parts"]
            _store(path, y, doc)
            return
    raise KeyError(part_id)
