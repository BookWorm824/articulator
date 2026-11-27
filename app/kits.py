"""Articulator - kits: a whole building described in a few lines of the recipe.

A kit is a recipe block (kit:) that stands for a set of parts which are sized to fit each
other. Change one of the kit's sizes and every part follows. So far there is one kit: the
stable. This file knows what parts a kit is made of, where each one goes when the kit is
put together, and the steps for putting it together.
"""
from __future__ import annotations

import math

import numpy as np

THICKNESS = 4.0              # every panel in a kit is this thick, mm
RIDGE_LEG, RIDGE_T = 10.0, 1.6
HINGE = {"knuckles": 0, "barrel_d": 4.0, "clearance": None, "tight": None, "bore_comp": 0.1, "stop": 110.0}
SIDES = ("left", "right")

# kit type -> what it is, its usual sizes, and what each setting may be
KITS = {
    "stable": {
        "title": "Stable",
        "words": "four walls, a floor, a pitched roof and two hinged half-doors",
        "defaults": {"size": [180.0, 120.0], "wall_height": 120.0, "pitch": 35.0, "door": [50.0, 90.0], "door_at": None,
                     "overhang": 8.0, "hinge_side": "left", "catch": True, "wall_color": 1, "trim_color": 2, "roof_color": 3, "floor_color": 1},
        # filament numbers: name -> what it colours
        "slots": {"wall_color": "the walls", "trim_color": "the door and the frame round the doorway", "roof_color": "the roof", "floor_color": "the floor"},
        # name -> (lowest, highest, example, what it is)
        "numbers": {"wall_height": (40, 200, 120, "the height of the walls up to the eaves in mm"),
                    "pitch": (10, 60, 35, "the roof pitch in degrees"),
                    "door_at": (6, 220, 65, "how far the doorway is from the front wall's left side in mm"),
                    "overhang": (0, 30, 8, "how far the roof sticks out past the walls in mm")},
        # name -> (lowest, highest, what it is, example)
        "pairs": {"size": (64, 240, "the width and depth over the outside of the walls in mm", [180, 120]),
                  "door": (20, 180, "the doorway's width and height in mm", [50, 90])},
    },
}


from .vehicle_kits import SPECS as _VEHICLES      # noqa: E402 - the truck and the trailer live in their own file

KITS["stable"]["flags"] = ["catch"]
KITS.update(_VEHICLES)
for _spec in KITS.values():               # every set: one piece unless it is marked modular, colours split off only when asked
    _spec["defaults"].update(modular=False, split_colours=False)
    _spec["flags"] = list(dict.fromkeys(_spec["flags"] + ["modular", "split_colours"]))


def _vehicle(kit):
    return kit["type"] in _VEHICLES


def door_at(kit):
    """How far the doorway is from the front wall's left side: where the recipe says, or in the middle."""
    if kit["door_at"] is not None:
        return kit["door_at"]
    return round((kit["size"][0] - kit["door"][0]) / 2 * 2) / 2


def peak(kit):
    """Height of the top of the gable walls, mm."""
    return kit["wall_height"] + kit["size"][1] / 2 * math.tan(math.radians(kit["pitch"]))


def expand(kit) -> list:
    """The parts a kit stands for, each one a finished recipe entry. Raises ValueError with a plain reason
    if the kit's sizes can't make a building."""
    from . import panels, vehicle_kits
    if _vehicle(kit):
        return vehicle_kits.expand(kit)
    w, d = kit["size"]
    h, t, pitch, over = kit["wall_height"], THICKNESS, kit["pitch"], kit["overhang"]
    dw, dh = kit["door"]
    x = door_at(kit)
    if dh > h - (t + 2):
        raise ValueError(f"The doorway ({dh:g} mm high) is too tall for the walls ({h:g} mm). Leave at least {t + 2:g} mm of wall above it.")
    if x < t + 2 or x + dw > w - (t + 2):
        raise ValueError(f"The doorway doesn't fit across the front wall. Leave at least {t + 2:g} mm of wall each side of it.")
    name = kit["type"]

    def part(ptype, role, **more):
        entry = {"id": f"{name}_{role}", "type": ptype, "line": kit["line"], "kit": True, "role": role}
        for key, value in panels.DEFAULTS[ptype].items():
            entry[key] = list(value) if isinstance(value, list) else value
        entry.update(more)
        return entry

    door = {"id": f"{name}_door", "opening": 0, "side": kit["hinge_side"], "catch": kit["catch"], "hinge": dict(HINGE), "line": kit["line"], "color": None}
    wall, trim, roof = kit["wall_color"], kit["trim_color"], kit["roof_color"]
    return [
        part("wall_panel", "wall_front", size=[w, h, t], plain=["top"], doors=[door], color=wall, trim=trim,
             openings=[{"type": "half_door", "at": [x, 0.0], "size": [dw, dh]}]),
        part("wall_panel", "wall_back", size=[w, h, t], plain=["top"], color=wall, trim=trim),
        part("wall_panel", "wall_left", size=[d, h, t], gable=pitch, color=wall, trim=trim),
        part("wall_panel", "wall_right", size=[d, h, t], gable=pitch, color=wall, trim=trim),
        part("floor_panel", "floor", size=[w, d, t], color=kit["floor_color"]),
        part("roof_panel", "roof", length=w, span=d, pitch=pitch, overhang=over, thickness=t, count=2, color=roof),
        part("ridge", "ridge", length=w + 2 * over, pitch=pitch, leg=RIDGE_LEG, thickness=RIDGE_T, color=roof),
    ]


# ----------------------------------------------------------------------------
# The page's settings for a kit
# ----------------------------------------------------------------------------
def fields(kit) -> list:
    """The page's settings for a kit: its sizes, then which filament each kind of part prints in."""
    from . import colors
    out = _fields(kit)
    out.append({"key": "modular", "label": "Modular: print every panel on its own", "type": "check", "value": kit.get("modular", False),
                "help": "For mix-and-match sets. Otherwise the body prints in one piece, and is split only when there is a reason."})
    out.append({"key": "split_colours", "label": "Print parts with their own colour separately", "type": "check", "value": kit.get("split_colours", False),
                "help": "Saves purge filament on a multi-colour printer, but makes more pieces. The purge grams are shown either way."})
    for key, words in KITS[kit["type"]]["slots"].items():
        out.append(colors.slot_field(key, f"Filament number for {words}", kit[key],
                                     "Which of the printer's filaments (1 to 8). Parts with the same number print in the same colour."))
    return out


def changes_for_recipe(kit, given) -> dict:
    """Check what was typed on the page and turn it into kit settings. Raises ValueError with a plain reason."""
    from . import colors
    out = _changes(kit, given)
    for key in ("modular", "split_colours"):
        if key in given:
            out[key] = bool(given[key])
    for key, words in KITS[kit["type"]]["slots"].items():
        if key in given:
            out[key] = colors.slot_given(given, key, f"The filament number for {words}")
    return out


def _fields(kit) -> list:
    if _vehicle(kit):
        from . import vehicle_kits
        return vehicle_kits.fields(kit)
    num = lambda key, label, value, lo, hi, step=1, **more: {"key": key, "label": label, "type": "number", "value": value,   # noqa: E731
                                                              "min": lo, "max": hi, "step": step, **more}
    return [num("width", "Width (mm)", kit["size"][0], 64, 240), num("depth", "Depth (mm)", kit["size"][1], 64, 240),
            num("wall_height", "Wall height to the eaves (mm)", kit["wall_height"], 40, 200),
            num("pitch", "Roof pitch (degrees)", kit["pitch"], 10, 60, 5),
            num("door_w", "Doorway width (mm)", kit["door"][0], 20, 180), num("door_h", "Doorway height (mm)", kit["door"][1], 20, 180),
            num("door_at", "Doorway: from the left (mm)", kit["door_at"], 6, 220, placeholder="in the middle",
                help="Leave empty to put the doorway in the middle of the front wall."),
            num("overhang", "Roof overhang (mm)", kit["overhang"], 0, 30),
            {"key": "hinge_side", "label": "Door hinges on the", "type": "select", "value": kit["hinge_side"],
             "options": [["left", "Left"], ["right", "Right"]], "help": "Seen from outside the stable."},
            {"key": "catch", "label": "Catch to keep the doors shut", "type": "check", "value": kit["catch"],
             "help": "A small ridge on the door frame that each half-door clicks past."}]


def _changes(kit, given) -> dict:
    if _vehicle(kit):
        from . import vehicle_kits
        return vehicle_kits.changes_for_recipe(kit, given)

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

    if given.get("hinge_side", kit["hinge_side"]) not in SIDES:
        raise ValueError("The hinge side should be left or right.")
    return {"size": [number("width", 64, 240, "The width"), number("depth", 64, 240, "The depth")],
            "wall_height": number("wall_height", 40, 200, "The wall height"), "pitch": number("pitch", 10, 60, "The roof pitch"),
            "door": [number("door_w", 20, 180, "The doorway's width"), number("door_h", 20, 180, "The doorway's height")],
            "door_at": number("door_at", 6, 220, "The doorway's distance from the left", optional=True),
            "overhang": number("overhang", 0, 30, "The overhang"), "hinge_side": given.get("hinge_side", kit["hinge_side"]),
            "catch": bool(given.get("catch"))}


def facts(kit, scale) -> str:
    if _vehicle(kit):
        from . import vehicle_kits
        return vehicle_kits.facts(kit, scale)
    w, d = kit["size"]
    top = peak(kit) + THICKNESS / math.cos(math.radians(kit["pitch"]))
    real = lambda mm: f"{mm * scale / 1000:.1f}"            # noqa: E731
    return (f"A stable {w:g} mm wide, {d:g} mm deep and {top:.0f} mm to the top of the roof, with a doorway {kit['door'][0]:g} x {kit['door'][1]:g} mm "
            f"closed by two half-doors. At 1:{scale:g} that is a real building {real(w)} m wide, {real(d)} m deep and {real(top)} m high, "
            f"with a doorway {real(kit['door'][0])} m wide and {real(kit['door'][1])} m high.")


# ----------------------------------------------------------------------------
# Putting it together in the computer
# ----------------------------------------------------------------------------
def _matrix(rot, move):
    return np.hstack([np.asarray(rot, dtype=float), np.asarray(move, dtype=float).reshape(3, 1)])


def placements(kit, results) -> dict:
    """Where each part goes when the kit is put together: {part id: [one move for each copy]}.
    Each move takes the part from the way it lies on the bed to its place in the building."""
    from . import panels, vehicle_kits
    if _vehicle(kit):
        return vehicle_kits.placements(kit, results, [r["part"] for r in results.values()])
    w, d = kit["size"]
    h, t, over = kit["wall_height"], THICKNESS, kit["overhang"]
    p = math.radians(kit["pitch"])
    c, s = math.cos(p), math.sin(p)
    top = peak(kit)
    name = kit["type"]
    out = {f"{name}_wall_{side}": [_matrix(*panels.matrix(side, t, w, d))] for side in ("front", "back", "left", "right")}
    out[f"{name}_floor"] = [_matrix([[1, 0, 0], [0, -1, 0], [0, 0, -1]], [0, d, t])]
    # a roof panel lies with its ridge edge at y = 0; one goes down the front slope, the other down the back
    out[f"{name}_roof"] = [_matrix([[-1, 0, 0], [0, -c, -s], [0, -s, c]], [w + over, d / 2, top]),
                           _matrix([[1, 0, 0], [0, c, s], [0, -s, c]], [-over, d / 2, top])]
    # the ridge piece is turned over so its two sides lie on the two roof panels
    ay, az = results[f"{name}_ridge"]["dims"]["apex"]
    a = p - math.pi
    ca, sa = math.cos(a), math.sin(a)
    out[f"{name}_ridge"] = [_matrix([[1, 0, 0], [0, ca, -sa], [0, sa, ca]],
                                    [-over, d / 2 - (ay * ca - az * sa), top + t / c - (ay * sa + az * ca)])]
    return out


def rooms(kit, results) -> list:
    """The rooms of a kit put together (in the same place as placements() puts it), for the dry fit:
    [{"name", "centre": [x, y], "floor": height of the floor's top, "inside": [length, width, height], "floor_ids",
      "door": None or {"centre": [x, y] on the wall's outside face, "walk": the way in, "depth": wall thickness, "words"}}]."""
    if _vehicle(kit):
        from . import vehicle_kits
        return vehicle_kits.rooms(kit, results)
    w, d = kit["size"]
    t, name = THICKNESS, kit["type"]
    x, dw = door_at(kit), kit["door"][0]
    return [{"name": name, "centre": [w / 2, d / 2], "floor": t, "inside": [w - 2 * t, d - 2 * t, kit["wall_height"] - t],
             "floor_ids": [f"{name}_floor"],
             "door": {"centre": [x + dw / 2, 0.0], "walk": [0.0, 1.0], "depth": t, "words": "doorway", "part": f"{name}_wall_front"}}]


def assembled(kit, results) -> list:
    """Every piece of the kit in its place: a list of (part id, mesh solid)."""
    out = []
    for pid, moves in placements(kit, results).items():
        for move in moves:
            out += [(pid, solid.transform(move)) for solid in results[pid]["raw_solids"]]
    return out


def assembled_colored(kit, results) -> list:
    """Every piece of the kit in its place, with the filament it prints in: a list of (filament number, mesh solid)."""
    out = []
    for pid, moves in placements(kit, results).items():
        for move in moves:
            out += [(slot, solid.transform(move)) for slot, solid in results[pid].get("raw_colored") or []]
    return out


def groups(kit, results) -> list:
    """For each piece that assembled() returns, a number saying which printed part it belongs to
    (a wall and its doors share one; the two copies of a part printed twice get one each)."""
    out, g = [], 0
    for pid, moves in placements(kit, results).items():
        for _ in moves:
            out += [g] * len(results[pid]["raw_solids"])
            g += 1
    return out


def snug(kit, results, placed) -> list:
    """Which of the placed pieces push-fit against each other, one yes or no for each."""
    if _vehicle(kit):
        from . import vehicle_kits
        return vehicle_kits.snug(kit, results, placed)
    return ["wall" in pid or "floor" in pid for pid, _ in placed]


def fit_check(placed, fits=None) -> dict:
    """Try every pair of pieces against each other. Returns the pairs that overlap and the tightest air gap between walls.
    fits: which pieces push-fit against each other (see snug); left out, walls and floors do."""
    if fits is None:
        fits = ["wall" in pid or "floor" in pid for pid, _ in placed]
    clashes, touching, gaps = [], [], []
    boxes = [m.bounding_box() for _, m in placed]
    for i, (a_id, a) in enumerate(placed):
        for j in range(i + 1, len(placed)):
            b_id, b = placed[j]
            if a_id == b_id and "roof" not in a_id:          # a wall and its own doors: checked with the wall
                continue
            if any(boxes[i][k] > boxes[j][k + 3] + 0.01 or boxes[j][k] > boxes[i][k + 3] + 0.01 for k in range(3)):
                continue
            overlap = float((a ^ b).volume())
            if overlap > 0.01:                               # faces that rest on each other leave a sliver; real clashes are far bigger
                clashes.append((a_id, b_id, round(overlap, 2)))
            elif a_id != b_id and fits[i] and fits[j]:
                gap = float(a.min_gap(b, 1.0))               # walls and floor push together: they need their air gap everywhere
                gaps.append(gap)
                if gap < 0.05:
                    touching.append((a_id, b_id))
    return {"clashes": clashes, "touching": touching, "gap": min(gaps) if gaps else None}


def checks(kit, results, placed) -> list:
    from . import checks as ck
    item = ck._item
    name = KITS[kit["type"]]["title"].lower()
    found = fit_check(placed, snug(kit, results, placed))
    out = []
    if found["clashes"]:
        out.append(item("warn", "Goes together", f"Put together in the computer, {ck._plural(len(found['clashes']), 'pair')} of parts run into each other. "
                                                 "Tell Claude: this is a fault in the tool.",
                        [f"{a} and {b} overlap by {v:g} cubic mm" for a, b, v in found["clashes"]]))
    elif found["touching"]:
        out.append(item("warn", "Goes together", f"Put together in the computer, {ck._plural(len(found['touching']), 'pair')} of panels meet with no air "
                                                 "between them, so they would be very hard to push together. Tell Claude: this is a fault in the tool.",
                        [f"{a} and {b} touch" for a, b in found["touching"]]))
    else:
        out.append(item("pass", "Goes together", f"Put together in the computer, all {len(placed)} pieces of the {name} sit in their places "
                                                 f"and no two of them run into each other. The walls and floor meet with {found['gap']:.2f} mm of air, "
                                                 "the push-fit gap."))
    if _vehicle(kit):
        from . import vehicle_kits
        out += vehicle_kits.checks(kit, results, placed)
    from . import dryfit
    out += dryfit.door_items(dryfit.swing_doors(kit, results))
    warned = [f"{pid}: {c['title']} - {c['text']}" for pid, r in results.items() for c in r["checklist"] if c["level"] == "warn"]
    if warned:
        out.append(item("warn", "Every part's own checks", f"{ck._plural(len(warned), 'warning')} on the parts. Pick each part in the list to read them.", warned))
    else:
        out.append(item("pass", "Every part's own checks", f"All {len(results)} parts pass their own checks."))
    return out


def assembly_text(project, kit, results) -> str:
    """The steps for putting the kit together, in plain words."""
    if _vehicle(kit):
        from . import vehicle_kits
        return vehicle_kits.assembly_text(project, kit, results)
    name = kit["type"]
    file = lambda role: f"{name}_{role}.stl"                 # noqa: E731
    catch = " Each one clicks past a small catch as it opens and shuts." if kit["catch"] else ""
    steps = [
        f"Free the doors. Take the front wall ({file('wall_front')}), hold it flat on the table and gently lift the free edge of each "
        f"half-door. Work each one a little way back and forth before opening it wide. They stop at 110 degrees: don't push past that.{catch}",
        f"Lay the floor ({file('floor')}) flat on the table. Either face can be up.",
        f"Back wall ({file('wall_back')}). Stand it against the back edge of the floor, outside face outwards, and push it in "
        "so the floor's fingers fill the notches along the wall's bottom edge.",
        f"Left gable wall ({file('wall_left')}), the one with the pointed top. Stand it against the left edge of the floor and push it in. "
        "Its fingers also slot into the back wall at the corner.",
        f"Right gable wall ({file('wall_right')}). The same, on the right.",
        f"Front wall ({file('wall_front')}), with the doors. Push it in last, doors opening outwards. It locks the two gable walls in place.",
        f"Roof ({file('roof')}, printed twice). Lower one roof panel onto each slope so its four slots drop over the four tabs "
        "standing up from the gable walls. Each panel goes on, and lifts off again, square to its own slope, so the roof can come off for play.",
        f"Ridge piece ({file('ridge')}). Sit it over the join where the two roof panels meet at the top. It only rests there. "
        "A dab of glue along one of its sides fixes it to one roof panel, and the roof still lifts off in two halves.",
    ]
    out = [f"ASSEMBLY STEPS - {project} ({KITS[name]['title'].lower()} kit)", "",
           "You need every part on the parts list. The walls and floor push together with no glue.",
           "Which face is the outside? Every wall prints with its outside face UP. The face that was on the printer's bed goes inside.",
           "If two panels ever meet finger to finger instead of finger to notch, turn one of them over.",
           "The push-fits are meant to be snug. Push firmly and evenly along the whole edge; don't hammer.", ""]
    out += [f"{n}. {step}" for n, step in enumerate(steps, 1)]
    out += ["", "To take it apart again, pull the walls straight outwards one at a time, front wall first.", ""]
    return "\n".join(out)
