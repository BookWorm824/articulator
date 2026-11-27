"""Articulator - code-built building parts: walls, floors, roofs, ridges, base plates, corner posts.

Every panel is flat, built from CAD code, and prints lying down with no supports. Walls,
floors and base plates share the one edge connector (mechanisms/edge_connector.py), so any
two of them push together at a right angle.
"""
from __future__ import annotations

import math
import time

import numpy as np

from . import cad, calibrate, checks, joints, repair
from . import doors as door_tools

TYPES = ("wall_panel", "floor_panel", "roof_panel", "ridge", "base_plate", "corner_post")
TITLES = {"wall_panel": "Wall panel", "floor_panel": "Floor panel", "roof_panel": "Roof panel", "ridge": "Ridge piece",
          "base_plate": "Base plate", "corner_post": "Corner post"}
OPENINGS = ("door", "half_door", "window", "arch")
OPENING_WORDS = {"door": "door", "half_door": "stable half-door", "window": "window", "arch": "arch"}
EDGE_NAMES = ("top", "right", "bottom", "left")
GRID_MM = 16.0               # the base plate's grid, the same as the squares on the bed in the 3D view
DEFAULTS = {
    "wall_panel": {"size": [96.0, 64.0, 4.0], "openings": [], "gable": None, "plain": [], "doors": [], "count": 1, "color": 1, "trim": None},
    "floor_panel": {"size": [96.0, 64.0, 4.0], "plain": [], "count": 1, "color": 1},
    "roof_panel": {"length": 64.0, "span": 96.0, "pitch": 35.0, "overhang": 8.0, "thickness": 4.0, "count": 1, "color": 1},
    "ridge": {"length": 80.0, "pitch": 35.0, "leg": 10.0, "thickness": 1.6, "count": 1, "color": 1},
    "base_plate": {"room": [96.0, 64.0], "margin": 16.0, "thickness": 4.0, "grid": True, "count": 1, "color": 1},
    "corner_post": {"height": 64.0, "leg": 10.0, "thickness": 1.6, "count": 1, "color": 1},
}
DOOR_HINGE = {"knuckles": 0, "barrel_d": 4.0, "clearance": None, "tight": None, "bore_comp": 0.1, "stop": 110.0}
PIN_SPAN_MM = door_tools.PIN_SPAN_MM


TRIM_MM = 3.0                # width of the frame of trim colour round each opening


def fields(part, resolved):
    """The settings shown on the page for this part, each with its plain-English help."""
    from . import colors
    out = _fields(part, resolved)
    out.append(colors.slot_field("color", "Filament number", part.get("color", 1),
                                 "Which of the printer's filaments (1 to 8) this part prints in. Parts with the same number print in the same colour."))
    if part["type"] == "wall_panel":
        out.append(colors.slot_field("trim", "Filament for trim and doors", part.get("trim"),
                                     f"A frame {TRIM_MM:g} mm wide round each opening, and any doors, print in this filament. Leave empty for the same as the wall.",
                                     placeholder="same"))
    return out


def changes_for_recipe(part, given):
    """Check what was typed on the page and turn it into recipe lines. Raises ValueError with a plain reason."""
    from . import colors
    out = _changes(part, given)
    if "color" in given:
        n = colors.slot_given(given, "color", "The filament number")
        out["color"] = n if n != 1 else None                # filament 1 is the usual: no line needed
    if part["type"] == "wall_panel" and "trim" in given:
        out["trim"] = colors.slot_given(given, "trim", "The trim's filament number", optional=True)
    return out


def _fields(part, resolved):
    num = lambda key, label, value, lo, hi, step=1, **more: {"key": key, "label": label, "type": "number", "value": value,   # noqa: E731
                                                              "min": lo, "max": hi, "step": step, **more}
    kind = part["type"]
    if kind == "wall_panel":
        w, h, t = part["size"]
        one = part["openings"][0] if len(part["openings"]) == 1 else None
        out = [num("width", "Width (mm)", w, 16, 250), num("height", "Height to the eaves (mm)", h, 16, 250), num("thickness", "Thickness (mm)", t, 2, 12, 0.5),
               num("gable", "Roof pitch (degrees)", part["gable"], 10, 60, 5, placeholder="flat top",
                   help="Leave empty for a flat-topped wall. A number makes the top a peak with tabs for two roof panels."),
               {"key": "plain_top", "label": "Straight top edge", "type": "check", "value": "top" in part["plain"],
                "help": "Tick this if nothing sits on top of the wall, to leave the top edge smooth."}]
        if len(part["openings"]) > 1:
            out.append({"key": "note", "label": f"{len(part['openings'])} openings", "type": "note",
                        "help": "This wall has more than one opening. Change them in the recipe (Edit recipe in Notepad)."})
        else:
            out += [{"key": "opening", "label": "Opening", "type": "select", "value": one["type"] if one else "none",
                     "options": [["none", "None"], ["door", "Door"], ["half_door", "Stable half-door"], ["window", "Window"], ["arch", "Arch"]],
                     "help": "One opening can be set here. For more, add them in the recipe."},
                    num("open_x", "Opening: from the left (mm)", one["at"][0] if one else 24, 0, 250),
                    num("open_y", "Opening: up from the floor (mm)", one["at"][1] if one else 0, 0, 250, help="Only used for a window. Doors and arches start at the floor."),
                    num("open_w", "Opening: width (mm)", one["size"][0] if one else 28, 6, 240),
                    num("open_h", "Opening: height (mm)", one["size"][1] if one else 44, 6, 240)]
            door = part["doors"][0] if part["doors"] else None
            out += [{"key": "hinged", "label": "Hinged door in the doorway", "type": "check", "value": door is not None,
                     "help": "For a door or a stable half-door opening: the door prints inside the wall, already hinged. A half-door opening gets two."},
                    {"key": "door_side", "label": "Door hinges on the", "type": "select", "value": door["side"] if door else "left",
                     "options": [["left", "Left"], ["right", "Right"]], "help": "Seen from outside."},
                    {"key": "door_catch", "label": "Catch to keep the door shut", "type": "check", "value": door["catch"] if door else True,
                     "help": "A small ridge on the door frame that the door clicks past."}]
        return out
    if kind == "floor_panel":
        w, d, t = part["size"]
        return [num("width", "Width (mm)", w, 16, 250), num("height", "Depth (mm)", d, 16, 250), num("thickness", "Thickness (mm)", t, 2, 12, 0.5)]
    if kind == "roof_panel":
        return [num("length", "Length of the building (mm)", part["length"], 16, 240, help="Measured over the outsides of the two gable walls."),
                num("span", "Width of the gable walls (mm)", part["span"], 32, 250), num("pitch", "Roof pitch (degrees)", part["pitch"], 10, 60, 5),
                num("overhang", "Overhang (mm)", part["overhang"], 0, 30, help="How far the roof sticks out past the walls, at the eaves and at each end."),
                num("thickness", "Thickness (mm)", part["thickness"], 2, 12, 0.5)]
    if kind == "ridge":
        return [num("length", "Length (mm)", part["length"], 16, 250), num("pitch", "Roof pitch (degrees)", part["pitch"], 10, 60, 5),
                num("leg", "Width of each side (mm)", part["leg"], 5, 30)]
    if kind == "base_plate":
        return [num("room_w", "Room width (mm)", part["room"][0], 32, 240), num("room_d", "Room depth (mm)", part["room"][1], 32, 240),
                num("margin", "Plate beyond the walls (mm)", part["margin"], 6, 60), num("thickness", "Thickness (mm)", part["thickness"], 3, 12, 0.5),
                {"key": "grid", "label": "Grid lines on top", "type": "check", "value": part["grid"],
                 "help": f"Shallow lines every {GRID_MM:g} mm, to line furniture and fences up by."}]
    return [num("height", "Height (mm)", part["height"], 16, 250), num("leg", "Width of each side (mm)", part["leg"], 5, 30)]


def _changes(part, given):
    def number(key, lo, hi, words, optional=False):
        value = given.get(key)
        if value in (None, ""):
            if optional:
                return None
            raise ValueError(f"{words} is missing.")
        try:
            value = float(value)
        except (TypeError, ValueError):
            raise ValueError("That value doesn't look like a number.") from None
        if not lo <= value <= hi:
            raise ValueError(f"{words} should be between {lo:g} and {hi:g}.")
        return value

    kind, out = part["type"], {}
    if kind in ("wall_panel", "floor_panel"):
        out["size"] = [number("width", 16, 250, "The width"), number("height", 16, 250, "The height" if kind == "wall_panel" else "The depth"),
                       number("thickness", 2, 12, "The thickness")]
    if kind == "wall_panel":
        out["gable"] = number("gable", 10, 60, "The roof pitch", optional=True)
        plain = [e for e in part["plain"] if e != "top"] + (["top"] if given.get("plain_top") else [])
        out["plain"] = plain or None
        if "opening" in given:
            if given["opening"] == "none":
                out["openings"] = None
            elif given["opening"] in OPENINGS:
                y = number("open_y", 0, 250, "The opening's height above the floor") if given["opening"] == "window" else 0.0
                out["openings"] = [{"type": given["opening"], "at": [number("open_x", 0, 250, "The opening's distance from the left"), y],
                                    "size": [number("open_w", 6, 240, "The opening's width"), number("open_h", 6, 240, "The opening's height")]}]
            else:
                raise ValueError("I don't know that kind of opening.")
        if "hinged" in given:                               # a door printed in the doorway: its own entry in the recipe
            doorway = (out.get("openings") or [{}])[0].get("type") if "openings" in out else (part["openings"][0]["type"] if part["openings"] else None)
            wanted = bool(given["hinged"]) and doorway in ("door", "half_door")
            if given.get("door_side", "left") not in ("left", "right"):
                raise ValueError("The hinge side should be left or right.")
            out["door"] = {"side": given.get("door_side", "left"), "catch": bool(given.get("door_catch", True))} if wanted else None
    elif kind == "roof_panel":
        out = {"length": number("length", 16, 240, "The building's length"), "span": number("span", 32, 250, "The gable width"),
               "pitch": number("pitch", 10, 60, "The roof pitch"), "overhang": number("overhang", 0, 30, "The overhang"),
               "thickness": number("thickness", 2, 12, "The thickness")}
    elif kind == "ridge":
        out = {"length": number("length", 16, 250, "The length"), "pitch": number("pitch", 10, 60, "The roof pitch"), "leg": number("leg", 5, 30, "The side width")}
    elif kind == "base_plate":
        out = {"room": [number("room_w", 32, 240, "The room's width"), number("room_d", 32, 240, "The room's depth")],
               "margin": number("margin", 6, 60, "The margin"), "thickness": number("thickness", 3, 12, "The thickness"), "grid": bool(given.get("grid"))}
    elif kind == "corner_post":
        out = {"height": number("height", 16, 250, "The height"), "leg": number("leg", 5, 30, "The side width")}
    return out


def wall_slots(w, dp, c, wall_t=4.0, skip=None) -> list:
    """The slots a floor needs for the bottom fingers of four walls standing round a room `w` by `dp`:
    a list of (x0, x1, y0, y1), measured from the room's front left outside corner. Each slot is its finger plus the air gap all round.
    skip: {side: [(from, to)]} - stretches of a wall, measured along it from its left seen from outside, where a doorway
    takes the fingers away, so no slot is needed."""
    from mechanisms import edge_connector as ec
    out = []
    for side, length in (("front", w), ("right", dp), ("back", w), ("left", dp)):
        gone = (skip or {}).get(side) or []
        for s0, s1 in ec.fingers(length, wall_t, c):
            if any(length - s1 >= lo - 1e-9 and length - s0 <= hi + 1e-9 for lo, hi in gone):
                continue                                    # this finger is cut away by a doorway
            a, b = s0 - c, s1 + c
            if side == "front":
                out.append((w - b, w - a, -c, wall_t + c))
            elif side == "right":
                out.append((w - wall_t - c, w + c, dp - b, dp - a))
            elif side == "back":
                out.append((a, b, dp - wall_t - c, dp + c))
            else:
                out.append((-c, wall_t + c, a, b))
    return out


def with_changes(part, changes):
    """The part as it would be after these recipe changes: a setting that is removed goes back to its usual value."""
    out = {**part, **{k: (v if v is not None else DEFAULTS[part["type"]].get(k)) for k, v in changes.items() if k != "door"}}
    if "door" in changes:
        out["doors"] = [] if changes["door"] is None else [{"id": "door", "opening": 0, "hinge": dict(DOOR_HINGE), **changes["door"]}]
    return out


# ----------------------------------------------------------------------------
# Building each kind
# ----------------------------------------------------------------------------
def _fit(resolved):
    extra = calibrate.PETG_EXTRA if resolved["printer"]["material"] == "PETG" else 0.0
    return resolved["calibration"]["fit"] + extra


def build_cad(part, resolved):
    """The part as a CAD solid lying the way it prints, with its sizes. Raises ValueError if the numbers can't make one.
    A wall with hinged doors comes back without the doors themselves: see build_shapes."""
    return build_shapes(part, resolved)[:2]


def build_shapes(part, resolved):
    """The part as CAD solids lying the way they print: (the part, its sizes, its doors - loose pieces printed with it)."""
    solid, dims = _build_main(part, resolved)
    leaves = []
    dims["doors"] = []
    if part["type"] == "wall_panel" and part.get("doors"):
        from mechanisms import hinged_door as hd
        t = part["size"][2]
        for door in part["doors"]:
            o = part["openings"][door["opening"]]
            made = hd.doors(o["type"], o["at"][0], o["size"][0], o["at"][1] + o["size"][1], thickness=t, sill=t + dims["clearance"],
                            side=door["side"], catch=door["catch"], catch_h=resolved["calibration"]["catch"],
                            hinge=door_tools.hinge_args(door["hinge"], resolved))
            solid = hd.in_wall(solid, made)
            if len(solid.solids()) != 1:
                raise ValueError("The door's hinge does not join the wall properly. Move the doorway further from the wall's edges.")
            dims["doors"].append({"id": door["id"], "first": len(leaves), **made.dims})
            leaves += made.leaves
    return solid, dims, leaves


def _build_main(part, resolved):
    from build123d import Align, Box, Plane, Polygon, Pos, extrude
    from mechanisms import edge_connector as ec
    kind, c = part["type"], _fit(resolved)
    low = (Align.MIN, Align.MIN, Align.MIN)
    if kind == "wall_panel":
        w, h, t = part["size"]
        cuts = [(o["type"], o["at"][0], o["at"][1], o["size"][0], o["size"][1]) for o in part["openings"]]
        solid, d = ec.panel(w, h, t, clearance=c, plain=part["plain"], openings=cuts, gable=part["gable"])
        return solid, {**d, "kind": kind, "openings": len(cuts)}
    if kind == "floor_panel":
        w, dp, t = part["size"]
        solid, d = ec.panel(w, dp, t, clearance=c, plain=part["plain"])
        return solid, {**d, "kind": kind}
    if kind == "roof_panel":
        t, pitch, over = part["thickness"], part["pitch"], part["overhang"]
        slope, at = ec.gable_tabs(part["span"], pitch, t)
        length, deep = part["length"] + 2 * over, slope + over
        solid = Box(length, deep, t, align=low)            # x along the ridge; y from the ridge (0) down to the eaves
        for wall_x in (over, length - over - t):            # one row of slots over each gable wall
            for u in at:
                y = slope - u
                solid = solid - Pos(wall_x - c, y - ec.DEFAULTS["tab_w"] / 2 - c, -1) * Box(t + 2 * c, ec.DEFAULTS["tab_w"] + 2 * c, t + 2, align=low)
        return solid, {"kind": kind, "length": length, "slope": slope, "deep": deep, "pitch": pitch, "overhang": over, "thickness": t,
                       "span": part["span"], "tabs": at, "clearance": c, "slots": 2 * len(at)}
    if kind in ("ridge", "corner_post"):
        length = part["length"] if kind == "ridge" else part["height"]
        leg, th = part["leg"], part["thickness"]
        angle = 180.0 - 2 * part["pitch"] if kind == "ridge" else 90.0      # the angle between the two sides
        b = math.radians(angle)
        if leg < 3 * th:
            raise ValueError("The sides are too narrow for their thickness. Make them wider.")
        end = (leg * math.cos(b), leg * math.sin(b))
        inner = (th / math.tan(b / 2), th)
        section = Polygon((0, 0), (leg, 0), (leg, th), inner, (end[0] + th * math.sin(b), end[1] - th * math.cos(b)), end, align=None)
        solid = extrude(Plane.YZ * section, amount=length)   # lying on one side, the other standing up
        lowest = solid.bounding_box().min
        solid = Pos(-lowest.X, -lowest.Y, -lowest.Z) * solid
        return solid, {"kind": kind, "length": length, "leg": leg, "thickness": th, "angle": angle,
                       "apex": [inner[0] - lowest.Y, inner[1] - lowest.Z]}      # where its two inside faces meet, as it lies
    if kind == "base_plate":
        (w, dp), m, t = part["room"], part["margin"], part["thickness"]
        solid = Box(w + 2 * m, dp + 2 * m, t, align=low)
        wall_t = 4.0                                        # the walls that stand on it are the usual 4 mm
        slots = 0
        for x0, x1, y0, y1 in wall_slots(w, dp, c, wall_t):
            solid = solid - Pos(m + x0, m + y0, -1) * Box(x1 - x0, y1 - y0, t + 2, align=low)
            slots += 1
        if part["grid"]:                                    # shallow lines on top, every 16 mm, to line things up by
            lines = None
            for k in range(1, int((w + 2 * m) / GRID_MM) + 1):
                bar = Pos(k * GRID_MM - 0.3, 0, t - 0.4) * Box(0.6, dp + 2 * m, 1.0, align=low)
                lines = bar if lines is None else lines + bar
            for k in range(1, int((dp + 2 * m) / GRID_MM) + 1):
                lines = lines + Pos(0, k * GRID_MM - 0.3, t - 0.4) * Box(w + 2 * m, 0.6, 1.0, align=low)
            if lines is not None:
                solid = solid - lines
        if len(solid.solids()) != 1:
            raise ValueError("The base plate came apart. Make it thicker or the margin wider.")
        return solid, {"kind": kind, "room": [w, dp], "margin": m, "thickness": t, "slots": slots, "wall_t": wall_t, "clearance": c,
                       "size": [w + 2 * m, dp + 2 * m]}
    raise ValueError(f"I don't know how to build a '{kind}'.")


# ----------------------------------------------------------------------------
# Standing panels up, to try them against each other in the computer
# ----------------------------------------------------------------------------
def _placed(solid, rot, move):
    return solid.transform(np.hstack([np.asarray(rot, dtype=float), np.asarray(move, dtype=float).reshape(3, 1)]))


def matrix(side, thickness, width, depth):
    """The move that stands a flat panel (outside face up) up as one wall of a box `width` by `depth`: (turn, shift).
    side is front, right, back or left."""
    t = thickness
    if side == "front":       # (x, y, z) -> (x, t - z, y)
        return [[1, 0, 0], [0, 0, -1], [0, 1, 0]], [0, t, 0]
    if side == "right":       # -> (width - t + z, x, y)
        return [[0, 0, 1], [1, 0, 0], [0, 1, 0]], [width - t, 0, 0]
    if side == "back":        # -> (width - x, depth - t + z, y)
        return [[-1, 0, 0], [0, 0, 1], [0, 1, 0]], [width, depth - t, 0]
    return [[0, 0, -1], [-1, 0, 0], [0, 1, 0]], [t, depth, 0]          # left: -> (t - z, depth - x, y)


def stood(solid, thickness, side, width, depth):
    """A flat panel stood up as one wall of a box (see matrix)."""
    return _placed(solid, *matrix(side, thickness, width, depth))


def opened(leaf, entry, degrees):
    """One door (a mesh solid, lying with its wall) opened by this many degrees, upwards off the bed."""
    a = np.radians(degrees) * entry["sign"]
    c, s = np.cos(a), np.sin(a)
    rot = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
    pivot = np.array([entry["axis_x"], 0.0, entry["axis_z"]])
    return leaf.transform(np.hstack([rot, (pivot - rot @ pivot).reshape(3, 1)]))


def door_test(wall, leaf, entry):
    """Try one door against its wall. Returns a dict: free as printed, the air gap, where it jams (or None),
    whether the stop works, and whether the catch is in the way when the door is nudged."""
    out = {"free": float((wall ^ leaf).volume()) < 1e-6, "air": float(wall.min_gap(leaf, 2.0)), "jam": None}
    for angle in list(range(10, int(entry["stop"]), 10)) + [entry["stop"] - 1.0]:
        if (wall ^ opened(leaf, entry, angle)).volume() > 0.01:
            out["jam"] = angle
            break
    out["stopped"] = (wall ^ opened(leaf, entry, entry["stop"] + 8.0)).volume() > 0.05
    out["held"] = (wall ^ opened(leaf, entry, 1.5)).volume() > 0.005
    return out


def laid(solid, thickness, depth):
    """A flat panel laid as the floor of a box `depth` deep, outside face down: (x, y, z) -> (x, depth - y, t - z)."""
    return _placed(solid, [[1, 0, 0], [0, -1, 0], [0, 0, -1]], [0, depth, thickness])


def corner_pair(solid, d):
    """The panel stood up as a front wall, with a neighbour pushed against its side edge at a right angle.
    The neighbour is a copy of the panel itself, or for a gable a flat-topped wall the same size: two gables never meet at a corner.
    Returns [front, right], or None if a side edge is plain."""
    if d["edges"]["left"]["plain"] or d["edges"]["right"]["plain"]:
        return None
    w, t = d["width"], d["thickness"]
    other = solid
    if d.get("gable"):
        from mechanisms import edge_connector as ec
        other = cad.to_manifold(ec.panel(w, d["height"], t, clearance=d["clearance"])[0])
    return [stood(solid, t, "front", w, w), stood(other, t, "right", w, w)]


def fits_itself(solid, d):
    """Returns (overlap in mm3, air gap in mm) for the panel and its neighbour at a corner, or None if a side edge is plain."""
    pair = corner_pair(solid, d)
    if pair is None:
        return None
    return float((pair[0] ^ pair[1]).volume()), float(pair[0].min_gap(pair[1], 2.0))


# ----------------------------------------------------------------------------
# Checks, words, files
# ----------------------------------------------------------------------------
def _door_checks(d, solid, leaves) -> list:
    """The checks for the doors printed inside a wall."""
    item = checks._item
    out, entries = [], [(door, e, leaves[door["first"] + k]) for door in d["doors"] for k, e in enumerate(door["leaves"])]
    tried = [door_test(solid, leaf, e) for _, e, leaf in entries]
    n = len(entries)
    doors_word = "door" if n == 1 else f"{n} doors"
    air = min(t["air"] for t in tried)
    if all(t["free"] and t["air"] > 0.05 for t in tried):
        out.append(item("pass", "Doors are separate from the wall", f"The {doors_word} and the wall never touch as printed. The tightest place is each "
                                                                    f"hinge pin in its hole: {air:.2f} mm of air all round."))
    else:
        out.append(item("warn", "Doors are separate from the wall", "A door touches the wall somewhere as printed, so they would fuse."))
    stop = entries[0][1]["stop"]
    jams = [t["jam"] for t in tried if t["jam"] is not None]
    if not jams and all(t["stopped"] for t in tried):
        out.append(item("pass", "Doors open and stop", f"Opened step by step in the computer, {'the door swings' if n == 1 else 'each door swings'} freely to "
                                                       f"{stop:g} degrees and is stopped by the wall just past that, so it can't bend its own hinge."))
    elif jams:
        out.append(item("warn", "Doors open and stop", f"A door runs into the wall at about {jams[0]:g} degrees, before its {stop:g} degree limit."))
    else:
        out.append(item("warn", "Doors open and stop", f"Nothing stops a door past {stop:g} degrees, so it could be bent back until the hinge snaps."))
    caught = [(e, t) for (_, e, _), t in zip(entries, tried) if e["catch"]]
    if caught:
        e = caught[0][0]["catch"]
        if all(t["held"] for _, t in caught):
            out.append(item("pass", "Door catch", f"A ridge on the door frame overlaps {'the door' if n == 1 else 'each door'}'s free edge by {e['height']:g} mm, "
                                                  f"so it stays shut until it is pushed. That edge is a springy strip {e['arm_len']:g} mm long, which bends by about "
                                                  f"{max(c['catch']['stretch'] for c, _ in caught):.1f} percent as it clicks past (under {1.5:g} is safe for PLA). "
                                                  "The bend is an estimate, not a test."))
        else:
            out.append(item("warn", "Door catch", "The catch ridge does not reach the door's edge, so the door would not stay shut."))
    notes = [m[len("Warning: "):] if m.startswith("Warning: ") else m for door in d["doors"] for m in door["notes"]]
    notes = list(dict.fromkeys(notes))
    e0 = entries[0][1]
    if notes:
        out.append(item("warn", "Hinge size", f"{checks._plural(len(notes), 'thing')} to know about {'this door' if n == 1 else 'these doors'}.", notes))
    else:
        out.append(item("pass", "Hinge size", f"A {e0['barrel_d']:g} mm barrel with {e0['knuckles']} knuckles and a {e0['pin_d']:.1f} mm pin on each door: "
                                              "inside the usual range for a small door."))
    span = max(e["knuckle_len"] for _, e, _ in entries)
    if span > PIN_SPAN_MM:
        out.append(item("warn", "Overhangs at the hinges", f"Inside a door's knuckles the pin crosses {span:.0f} mm of thin air with nothing under it "
                                                            f"(more than {PIN_SPAN_MM:g} mm). It may sag and fuse to the knuckle. More knuckles make each crossing shorter."))
    else:
        out.append(item("pass", "Overhangs at the hinges", f"The pins cross at most {span:.0f} mm of air inside a door's knuckles, which a printer bridges cleanly "
                                                            f"(the limit used is {PIN_SPAN_MM:g} mm)."))
    beside = 2 * e0["reach"]
    gap = d["doors"][0]["gap"]
    if beside > 5.0:
        out.append(item("warn", "Finger gaps", f"With a door open, the gap beside its hinge is about {beside:.1f} mm wide - wide enough for a small finger, "
                                               "which the door would nip as it shuts. A smaller hinge barrel narrows it. A chamfer on the door's edges would soften the nip; "
                                               "that isn't built yet."))
    else:
        out.append(item("pass", "Finger gaps", f"With a door open, the gap beside its hinge is never wider than about {beside:.1f} mm, too narrow for a finger. "
                                               f"The free edge shuts against the frame with {gap:g} mm to spare. The door's edges are square; a chamfer to soften them isn't built yet."))
    return out


def part_checks(result, resolved, solid, leaves=()) -> list:
    d, part = result["dims"], result["part"]
    item = checks._item
    out = []
    sealed = repair.manifold_ok(solid) and all(repair.manifold_ok(leaf) for leaf in leaves)
    out.append(item("pass" if sealed else "warn", "Sealed solid", ("The part is a sealed solid." if not leaves else "The wall and its doors are all sealed solids.")
                    if sealed else "The part did not come out as a sealed solid. Tell Claude: this is a fault in the tool."))
    if d["kind"] in ("wall_panel", "floor_panel"):
        tried = fits_itself(solid, d)
        if tried is None:
            out.append(item("pass", "Edges push together", "Its side edges are straight, so there is nothing to fit."))
        elif tried[0] > 1e-6:
            out.append(item("warn", "Edges push together", "Stood against its neighbour at a right angle, the fingers run into each other. Tell Claude: this is a fault in the tool."))
        else:
            out.append(item("pass", "Edges push together", f"Stood against {'a flat-topped wall the same size' if d.get('gable') else 'a copy of itself'} at a right angle in the computer, the fingers fill the notches "
                                                           f"with {tried[1]:.2f} mm of air each side. If two panels ever meet finger to finger, turn one over."))
    if d["kind"] == "wall_panel" and d.get("gable"):
        out.append(item("pass", "Roof tabs", f"The peak has {2 * len(d['tabs'])} tabs, {d['tab_w']:g} mm wide, standing square off its slopes for two roof panels "
                                             f"at a {d['gable']:g} degree pitch."))
    if leaves:
        out += _door_checks(d, solid, leaves)
    if d["kind"] == "roof_panel":
        out.append(item("pass", "Roof slots", f"It has {d['slots']} slots for the tabs of two gable walls {d['span']:g} mm wide at a {d['pitch']:g} degree pitch, "
                                              f"with {d['clearance']:g} mm of air round each tab."))
    if d["kind"] == "base_plate":
        out.append(item("pass", "Wall slots", f"It has {d['slots']} slots for the bottom fingers of four {d['wall_t']:g} mm walls round a "
                                              f"{d['room'][0]:g} x {d['room'][1]:g} mm room, with {d['clearance']:g} mm of air round each finger."))
    out.append(item("pass", "Overhangs", "It is flat and prints lying down: nothing hangs over, so no supports are needed."
                    if d["kind"] not in ("ridge", "corner_post") else
                    "It prints lying on one side with the other side standing up steeply, so no supports are needed."))
    pts = repair.from_manifold(solid)[0]
    cyl = f"the small-parts cylinder ({checks.SMALL_ACROSS:g} mm across, {checks.SMALL_DEEP:g} mm deep)"
    note = "This is a size check only, not a safety test or a certification."
    loose = [leaf for leaf in leaves if checks.fits_cylinder(repair.from_manifold(leaf)[0])["fits"]]
    if checks.fits_cylinder(pts)["fits"]:
        out.append(item("warn", "Small parts (choking hazard for under-3s)", f"This part would fit completely inside {cyl}, the size used to judge choking hazards "
                                                                             f"for children under 3. Not for under-3s as a loose part. {note}"))
    elif loose:
        out.append(item("warn", "Small parts (choking hazard for under-3s)", f"The wall does not fit inside {cyl}, but {'a door' if len(loose) == 1 else 'each door'} "
                                                                             f"on its own would if its hinge ever broke. {note}"))
    else:
        out.append(item("pass", "Small parts (choking hazard for under-3s)", f"The part does not fit inside {cyl}. {note}"))
    bed, size = resolved["printer"]["bed"], result["after"]["size"]
    too_big = any(size[k] > bed[k] + 1e-6 for k in range(3))
    out.append(item("warn" if too_big else "pass", "Fits the printer",
                    (f"At {' x '.join(f'{x:g}' for x in size)} mm it is too big for the {bed[0]:g} x {bed[1]:g} x {bed[2]:g} mm printer. "
                     "Splitting big panels with pegs arrives in a later phase." if too_big else
                     f"It fits inside the {bed[0]:g} x {bed[1]:g} x {bed[2]:g} mm printer.")))
    return out


def facts(part, d):
    kind = d["kind"]
    if kind == "wall_panel":
        top = f"a peak for a {d['gable']:g} degree roof, {d['peak']:.0f} mm to the top" if d.get("gable") else "a flat top"
        holes = "" if not d["openings"] else f" It has {checks._plural(d['openings'], 'opening')}: " + \
            ", ".join(f"{'an' if o['type'] == 'arch' else 'a'} {OPENING_WORDS[o['type']]} {o['size'][0]:g} x {o['size'][1]:g} mm" for o in part["openings"]) + "."
        hung = ""
        for door in d.get("doors") or []:
            ls = door["leaves"]
            hung += (f" The doorway has {'a door' if len(ls) == 1 else 'two half-doors, one above the other'}, "
                     f"{'' if len(ls) == 1 else 'each '}{ls[0]['width']:g} x {ls[0]['height']:.0f} mm, printed already hinged on the {door['side']}"
                     f"{', with a catch to keep ' + ('it' if len(ls) == 1 else 'them') + ' shut' if ls[0]['catch'] else ''}.")
        return (f"A wall {d['width']:g} mm wide and {d['height']:g} mm high, {d['thickness']:g} mm thick, with {top}. "
                f"Its edges carry the push-together connector ({d['clearance']:g} mm of air each side).{holes}{hung}")
    if kind == "floor_panel":
        return (f"A floor or ceiling {d['width']:g} x {d['height']:g} mm, {d['thickness']:g} mm thick. All four edges carry the push-together connector, "
                "so walls plug in all the way round.")
    if kind == "roof_panel":
        return (f"One side of a pitched roof: {d['length']:g} mm long and {d['deep']:.0f} mm from ridge to eaves, for a {d['pitch']:g} degree pitch. "
                f"It drops over the tabs of the two gable walls and overhangs by {d['overhang']:g} mm. A roof needs two of these and a ridge piece.")
    if kind == "ridge":
        return (f"A ridge cap {d['length']:g} mm long: two {d['leg']:g} mm sides meeting at {d['angle']:g} degrees, to sit over the top of a "
                f"{part['pitch']:g} degree roof where the two roof panels meet.")
    if kind == "base_plate":
        return (f"A base {d['size'][0]:g} x {d['size'][1]:g} mm with slots for the bottom edges of four walls round a {d['room'][0]:g} x {d['room'][1]:g} mm room, "
                f"so the walls stand in the same place every time." + (f" The top has grid lines every {GRID_MM:g} mm." if part["grid"] else ""))
    return (f"A corner trim {d['length']:g} mm tall: two {d['leg']:g} mm sides at a right angle, to fit over the outside of a corner where two walls meet. "
            "It covers the joint and stiffens it.")


def card_text(project, result, resolved) -> str:
    d = result["dims"]
    printer = resolved["printer"]
    warns, _ = checks.summary(result["checklist"])
    lying = ("Lying on one side as the file loads, the other side standing up." if d["kind"] in ("ridge", "corner_post")
             else "Lying flat as the file loads.")
    hung = d.get("doors") or []
    count = result.get("count", 1)
    out = [f"PRINT SETTINGS CARD - {project}, part '{result['part']['id']}'", f"Made: {time.strftime('%Y-%m-%d %H:%M')}", "",
           "What to print", f"  {result['outputs']['print'].name}" + (f"   (print it {count} times)" if count > 1 else "")
           + ("   (one print: the wall and its doors, already hinged together)" if hung else ""), "",
           "Slicer settings", "  Layer height    0.2 mm or finer.", f"  Orientation     {lying} Do not turn it.",
           "  Supports        None." if not hung else "  Supports        None at all. Supports inside a hinge would lock it solid.",
           f"  Plastic         {printer['material']} (from the recipe).", f"  Nozzle          {printer['nozzle']:g} mm (from the recipe)."]
    if hung:
        e = hung[0]["leaves"][0]
        gap = (f"{e['tight']:g} mm near each knuckle's ends and {e['relief']:g} mm through the middle" if e["two_stage"] else f"{e['clearance']:g} mm")
        mine = calibrate.saved().get("hinge")
        source = "your printer's number, from the hinge test strip" if mine is not None and abs(mine - resolved["calibration"]["hinge"]) < 1e-9 \
            else "the book number - print the hinge test strip to find yours"
        out.append(f"  Hinge air gap   {gap} ({source}).")
        if e["catch"]:
            out.append(f"  Door catch      {e['catch']['height']:g} mm (from the push-fit test strip's catch notches, or the book number).")
    if "clearance" in d:
        mine = calibrate.saved().get("fit")
        source = "your printer's number, from the push-fit test strip" if mine is not None and abs(mine - resolved["calibration"]["fit"]) < 1e-9 \
            else "the book number - print the push-fit test strip to find yours"
        out.append(f"  Push-fit gap    {d['clearance']:g} mm each side ({source}).")
        out += ["", "If the panels will not push together", "  Lower the flow (extrusion multiplier) by 2 to 5 percent and print again,",
                "  or give the project a bigger push-fit gap. If two panels meet finger to finger, turn one of them over."]
    if hung:
        out += ["", "The first time you open a door", "  Let it cool fully. Hold the wall flat and lift the door's free edge gently.",
                f"  Work it a little way back and forth before opening it wide. It stops at {hung[0]['leaves'][0]['stop']:g} degrees: do not push past that.",
                "", "If a hinge comes out fused", "  Lower the flow (extrusion multiplier) by 2 to 5 percent and print again.",
                "  If it still fuses, give the project a bigger hinge gap (Calibrate my printer)."]
    out += ["", f"Checks: {checks._plural(warns, 'warning')}." + (" Read them in the checks file next to this card before printing." if warns else " Nothing flagged."), ""]
    return "\n".join(out)


def build(resolved, part, folder, progress=lambda m: None, write_files=True) -> dict:
    """Build one building part. Returns a result the page and the command line understand."""
    progress(f"Building {TITLES[part['type']].lower()} '{part['id']}'…")
    shape, dims, leaves = build_shapes(part, resolved)
    if leaves:
        progress("Opening the doors in the computer to check they swing…")
    raw = cad.to_manifold(shape)                           # where the CAD put it: a corner at (0, 0), lying on the bed
    raw_leaves = [cad.to_manifold(leaf) for leaf in leaves]
    box = raw.bounding_box()
    move = (-(box[0] + box[3]) / 2, -(box[1] + box[4]) / 2, -box[2])       # into the middle of the bed for the view
    solids = [m.translate(move) for m in [raw] + raw_leaves]
    v, f, owner = joints.merged(solids)
    size = [round(float(box[3] - box[0]), 1), round(float(box[4] - box[1]), 1), round(float(box[5] - box[2]), 1)]
    count = int(part.get("count", 1))
    in_kit = bool(part.get("kit"))
    result = {
        "kind": "part", "title": part.get("title") or TITLES[part["type"]], "part": part, "dims": dims, "facts": facts(part, dims),
        "notes": ["This part belongs to the kit. To change it, change the kit's sizes at the top."] if in_kit else [],
        "fields": [] if in_kit else fields(part, resolved), "flip": False, "kit": in_kit, "count": count,
        "jointed": {"verts": v, "faces": f, "owner": owner, "pieces": len(solids), "piece_part": [0] * len(solids),
                    "part_centres": [[0.0, 0.0, size[2] / 2]]},
        "after": {"size": size, "watertight": True, "volume_cm3": round(sum(m.volume() for m in solids) / 1000, 1), "triangles": int(len(f))},
        "fits_one_plate": True, "plate_solids": solids, "raw_solids": [raw] + raw_leaves,
        "parts": [{"n": 1, "name": (part.get("title") or TITLES[part["type"]]).lower(), "qty": count, "file": f"{part['id']}.stl", "size": size,
                   "note": "with its doors printed in place" if leaves else ""}],
        "print_note": ("It prints lying on one side, with no supports." if part["type"] in ("ridge", "corner_post")
                       else "It prints lying flat, with no supports. The doors print in place inside it, already hinged." if leaves
                       else "It prints lying flat, with no supports.") + (f" Print it {count} times." if count > 1 else ""),
        # each door, for the page's "open the doors" slider: which piece it is and the line it turns about
        "doors": [{"piece": 1 + door["first"] + k, "axis_x": round(e["axis_x"] + move[0], 3), "axis_z": round(e["axis_z"], 3),
                   "sign": e["sign"], "stop": e["stop"]} for door in dims["doors"] for k, e in enumerate(door["leaves"])],
    }
    # which filament each bit prints in: the panel, a frame of trim round each opening, and the doors
    import manifold3d
    slot = int(part.get("color") or 1)
    trim = int(part.get("trim") or slot)
    colored = [(slot, raw)]
    if part["type"] == "wall_panel" and trim != slot and part["openings"]:
        frames = None
        for o in part["openings"]:
            (ox, oy), (ow, oh) = o["at"], o["size"]
            low_y = oy - TRIM_MM if o["type"] == "window" else -1.0
            box_ = manifold3d.Manifold.cube((ow + 2 * TRIM_MM, oy + oh + TRIM_MM - low_y, dims["thickness"] + 2.0)).translate((ox - TRIM_MM, low_y, -1.0))
            frames = box_ if frames is None else frames + box_
        band = raw ^ frames
        if not band.is_empty() and band.volume() > 0.01:
            colored = [(slot, raw - band), (trim, band)]
    owners = {}
    for door in part.get("doors") or []:
        made = next((m for m in dims["doors"] if m["id"] == door["id"]), None)
        if made:
            for k in range(len(made["leaves"])):
                owners[made["first"] + k] = int(door.get("color") or trim)
    colored += [(owners.get(k, trim), leaf) for k, leaf in enumerate(raw_leaves)]
    result["raw_colored"] = colored
    result["colored"] = [(s_, m.translate(move)) for s_, m in colored]
    result["slots"] = sorted({s_ for s_, _ in colored})
    result["checklist"] = part_checks(result, resolved, raw, raw_leaves)
    pair = corner_pair(raw, dims) if part["type"] in ("wall_panel", "floor_panel") else None
    if pair is not None:
        # the panel stood up with a neighbour pushed against it at a right angle: what the connector looks like in use
        w = dims["width"]
        pair += [stood(leaf, dims["thickness"], "front", w, w) for leaf in raw_leaves]
        cv, cf, co = joints.merged(pair)
        result["corner"] = {"verts": cv - np.array([w / 2, w / 2, 0.0]), "faces": cf, "owner": co,
                            "size": [w, w, round(float(dims["peak"]), 1)]}
    result["outputs"] = {"print": None, "files": [], "all_parts": None, "parts_list": None, "step": None, "card": None, "checks_file": None,
                         "folder": folder / "output"}
    if write_files:
        out = folder / "output"
        out.mkdir(parents=True, exist_ok=True)
        step, stl, _ = cad.save(cad.join(shape, *leaves) if leaves else shape, out / part["id"])
        result["outputs"].update(print=stl, files=[stl], step=step, checks_file=out / f"{part['id']}_checks.txt",
                                 card=out / f"{part['id']}_print_settings.txt")
        result["outputs"]["checks_file"].write_text(checks.checks_text(resolved["project"], result["checklist"]), encoding="utf-8")
        result["outputs"]["card"].write_text(card_text(resolved["project"], result, resolved), encoding="utf-8")
    return result
