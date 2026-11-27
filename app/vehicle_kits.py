"""Articulator - the truck and trailer kits.

Both are a box (or two) of wall panels standing in slots in a rolling floor. The floor is the
Phase 9 chassis with snap-on wheels; the walls, roofs and doors are the Phase 10 and 11
panels; the hitch couples one to the other. A trailer sizes itself to fit a model from
another project, and that model is stood inside it in the computer to prove it fits.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

T = 4.0                      # every panel, and the floor, is this thick, mm
MARGIN = 6.0                 # floor left outside the walls all round, mm
GAP = 4.0                    # air between a truck's cab and its cargo box, mm
HINGE = {"knuckles": 0, "barrel_d": 4.0, "clearance": None, "tight": None, "bore_comp": 0.1, "stop": 110.0}
PLAIN_CARGO = [90.0, 40.0, 80.0]     # what a trailer is sized for when the recipe names nothing
SIDE_NAMES = {"front": "right", "back": "left", "left": "rear", "right": "front"}     # a box's sides, as sides of a vehicle

SPECS = {
    "trailer": {
        "title": "Trailer",
        "words": "a box on two wheels with a rear door, a lift-off roof and a drawbar that clicks onto a tow ball",
        "defaults": {"cargo": None, "spare": 8.0, "wheel_d": 30.0, "roof": True, "prop": True, "hinge_side": "left", "catch": True,
                     "wall_color": 1, "trim_color": 2, "roof_color": 1, "floor_color": 3, "wheel_color": 4},
        "slots": {"wall_color": "the walls", "trim_color": "the doors, their frame and the hubcaps", "roof_color": "the roof",
                  "floor_color": "the floor, drawbar and axle", "wheel_color": "the wheels"},
        "numbers": {"spare": (5, 30, 8, "the empty space left round what is carried, in mm"),
                    "wheel_d": (16, 60, 30, "the wheel size in mm")},
        "pairs": {}, "flags": ["roof", "prop", "catch"], "cargo": True,
    },
    "truck": {
        "title": "Truck",
        "words": "a cab, a cargo box with a rear door, four wheels and a tow ball",
        "defaults": {"box": [100.0, 56.0, 64.0], "cab": 44.0, "wheel_d": 30.0, "hinge_side": "left", "catch": True,
                     "wall_color": 1, "trim_color": 2, "roof_color": 1, "floor_color": 3, "wheel_color": 4},
        "slots": {"wall_color": "the walls", "trim_color": "the door, the frames round the door and windows, and the hubcaps", "roof_color": "the roofs",
                  "floor_color": "the floor, axles and tow ball", "wheel_color": "the wheels"},
        "numbers": {"cab": (32, 80, 44, "the length of the cab in mm"), "wheel_d": (24, 60, 30, "the wheel size in mm")},
        "pairs": {}, "triples": {"box": (30, 200, "the space inside the cargo box - its length, width and height in mm", [100, 56, 64])},
        "flags": ["catch"],
    },
}


# ----------------------------------------------------------------------------
# What is being carried
# ----------------------------------------------------------------------------
_sizes = {}


def model_size(file) -> list:
    """Length, width and height in mm of a repaired model, standing the way it was set up in its own project."""
    import trimesh
    file = Path(file)
    key = (str(file), file.stat().st_mtime)
    if key not in _sizes:
        ext = trimesh.load(file, process=False).extents
        _sizes[key] = [round(float(max(ext[0], ext[1])), 1), round(float(min(ext[0], ext[1])), 1), round(float(ext[2]), 1)]
    return list(_sizes[key])


def models_beside(recipe_path) -> dict:
    """The other projects that hold a repaired model: {project name: its repaired file}."""
    out = {}
    folder = Path(recipe_path).resolve().parent.parent
    if folder.is_dir():
        for sub in sorted(folder.iterdir()):
            found = sorted(sub.glob("*_repaired.stl")) if sub.is_dir() and sub != Path(recipe_path).resolve().parent else []
            if found:
                out[sub.name] = found[0]
    return out


# ----------------------------------------------------------------------------
# Laying a kit out
# ----------------------------------------------------------------------------
def layout(kit) -> dict:
    """Where everything goes: the floor's size, each box standing on it, the doorway, the wheels.
    Lengths run along X with the front of the vehicle at +X; the floor is centred on the origin.
    Raises ValueError with a plain reason if the sizes can't make a vehicle."""
    t, m = T, MARGIN
    wd = kit["wheel_d"]
    if kit["type"] == "trailer":
        cl, cw, ch = kit["cargo"]["size"]
        s = kit["spare"]
        inside = [math.ceil(cl + 2 * s), math.ceil(cw + 2 * s), math.ceil(ch + s)]
        rooms = [{"key": "", "inside": inside, "roof": kit["roof"], "door": True, "windows": False}]
    else:
        box = [float(v) for v in kit["box"]]
        height = box[2] + 2 * t
        rooms = [{"key": "box", "inside": box, "roof": True, "door": True, "windows": False},
                 {"key": "cab", "inside": [kit["cab"] - 2 * t, box[1], max(32.0, round(0.8 * height)) - 2 * t], "roof": True, "door": False, "windows": True}]
    x = 0.0
    for room in rooms:
        i = room["inside"]
        room["length"], room["width"] = i[0] + 2 * t, i[1] + 2 * t
        room["height"] = i[2] + t + (t if room["roof"] else 0.0)      # the walls, from the floor's underside up
        if room["length"] < 32 or room["width"] < 32 or room["height"] < 32:
            raise ValueError("That is too small to build: each wall needs to be at least 32 mm long and 32 mm high.")
        if room["length"] > 250 or room["width"] > 250 or room["height"] > 250:
            raise ValueError("That is too big to build: no wall can be more than 250 mm long or high.")
        room["x0"] = x
        x += room["length"] + GAP
        if room["door"]:
            ow = room["width"] - 2 * (t + 2)
            oh = room["height"] - (t + 2) - (2.0 if room["roof"] else 0.0)
            room["doorway"] = {"type": "half_door" if oh - (t + 0.65) > 80 else "door", "at": [t + 2, 0.0], "size": [ow, oh],
                               "clear": [ow - 4.9, oh - t - 0.5]}       # what can pass: the hinge takes a little off the width
    length = 2 * m + x - GAP
    width = rooms[0]["width"] + 2 * m
    for room in rooms:
        room["x0"] += m - length / 2
        room["y0"] = -room["width"] / 2
    out = {"rooms": rooms, "deck": [length, width], "wheel_d": wd, "wheel_w": 10.0 if wd >= 24 else 8.0}
    out["axles_x"] = [round(-0.08 * length, 1)] if kit["type"] == "trailer" else None
    return out


def expand(kit) -> list:
    """The parts a truck or trailer kit stands for, each one a finished recipe entry."""
    from . import panels, vehicles
    lay = layout(kit)
    name = kit["type"]
    title = SPECS[name]["title"]

    def entry(ptype, role, defaults, **more):
        out = {"id": f"{name}_{role}" if role else name, "type": ptype, "line": kit["line"], "kit": True, "role": role}
        for key, value in defaults.items():
            out[key] = list(value) if isinstance(value, list) else value
        out.update(more)
        return out

    body = {"rooms": [], "axles_x": lay["axles_x"], "hitch": "socket" if name == "trailer" else "ball", "prop": bool(kit.get("prop"))}
    parts = []
    for n, room in enumerate(lay["rooms"]):
        pre = f"{room['key']}_" if room["key"] else ""
        ln, wi, h = room["length"], room["width"], room["height"]
        plain = [] if room["roof"] else ["top"]
        skip = {}
        paint = {"color": kit["wall_color"], "trim": kit["trim_color"]}
        side = {"size": [ln, h, T], "plain": list(plain), "count": 2, "place": {"room": n, "sides": ["front", "back"]}, **paint}
        rear = {"size": [wi, h, T], "plain": list(plain), "place": {"room": n, "sides": ["left"]}, **paint}
        front = {"size": [wi, h, T], "plain": list(plain), "place": {"room": n, "sides": ["right"]}, **paint}
        if room["door"]:
            d = room["doorway"]
            rear["openings"] = [{"type": d["type"], "at": list(d["at"]), "size": list(d["size"])}]
            rear["doors"] = [{"id": f"{name}_{pre}door", "opening": 0, "side": kit["hinge_side"], "catch": kit["catch"],
                              "hinge": dict(HINGE), "line": kit["line"], "color": None}]
            skip["left"] = [(d["at"][0], d["at"][0] + d["size"][0])]
        if room["windows"]:
            low = round(0.45 * h)
            tall = h - low - 10
            if tall >= 8:
                front["openings"] = [{"type": "window", "at": [8.0, float(low)], "size": [wi - 16, tall]}]
                if ln - 16 >= 8:
                    side["openings"] = [{"type": "window", "at": [8.0, float(low)], "size": [ln - 16, tall]}]
        body["rooms"].append({"x0": room["x0"], "y0": room["y0"], "length": ln, "width": wi, "skip": skip})
        parts += [entry("wall_panel", f"{pre}wall_rear", panels.DEFAULTS["wall_panel"], **rear),
                  entry("wall_panel", f"{pre}wall_side", panels.DEFAULTS["wall_panel"], **side),
                  entry("wall_panel", f"{pre}wall_front", panels.DEFAULTS["wall_panel"], **front)]
        if room["roof"]:
            parts.append(entry("floor_panel", f"{pre}roof", panels.DEFAULTS["floor_panel"], size=[ln, wi, T],
                               place={"room": n, "sides": ["roof"]}, title="Roof panel", color=kit["roof_color"]))
    chassis = entry("chassis", "", vehicles.DEFAULTS, size=list(lay["deck"]), thickness=T, wheels=4, wheel_d=lay["wheel_d"],
                    wheel_w=lay["wheel_w"], axles="snap-on", kids_toy=True, body=body, title=f"{title} floor on wheels",
                    color=kit["floor_color"], wheel_color=kit["wheel_color"], hubcap_color=kit["trim_color"])
    vehicles.precheck(chassis, {"calibration": {"axle": 0.4}})        # wheels too small for their axle, and the like
    return [chassis] + parts


# ----------------------------------------------------------------------------
# The page's settings
# ----------------------------------------------------------------------------
def _num(key, label, value, lo, hi, step=1, **more):
    return {"key": key, "label": label, "type": "number", "value": value, "min": lo, "max": hi, "step": step, **more}


def fields(kit) -> list:
    hinge = {"key": "hinge_side", "label": "Door hinges on the", "type": "select", "value": kit["hinge_side"],
             "options": [["left", "Left"], ["right", "Right"]], "help": "Seen from behind the vehicle."}
    catch = {"key": "catch", "label": "Catch to keep the doors shut", "type": "check", "value": kit["catch"],
             "help": "A small ridge on the door frame that each door clicks past."}
    wheels = _num("wheel_d", "Wheel size (mm)", kit["wheel_d"], 16 if kit["type"] == "trailer" else 24, 60)
    if kit["type"] == "truck":
        return [_num("box_l", "Cargo box: length inside (mm)", kit["box"][0], 30, 200), _num("box_w", "Cargo box: width inside (mm)", kit["box"][1], 30, 200),
                _num("box_h", "Cargo box: height inside (mm)", kit["box"][2], 30, 200), _num("cab", "Cab length (mm)", kit["cab"], 32, 80),
                wheels, hinge, catch]
    cargo = kit["cargo"]
    choices = [["", "A plain box (the sizes below)"]] + [[n, n] for n in kit.get("cargo_choices") or []]
    return [{"key": "cargo", "label": "What has to fit inside", "type": "select", "value": cargo["name"] or "", "options": choices,
             "help": "Pick one of your models and the trailer sizes itself to fit it."},
            _num("cargo_l", "Plain box: length (mm)", cargo["size"][0], 10, 200, help="These three are only used when no model is picked above."),
            _num("cargo_w", "Plain box: width (mm)", cargo["size"][1], 10, 200), _num("cargo_h", "Plain box: height (mm)", cargo["size"][2], 10, 200),
            _num("spare", "Space left round it (mm)", kit["spare"], 5, 30), wheels,
            {"key": "roof", "label": "Roof", "type": "check", "value": kit["roof"], "help": "A roof panel that pushes on and lifts off."},
            {"key": "prop", "label": "Leg under the drawbar", "type": "check", "value": kit["prop"],
             "help": "So the trailer stands level when it is not hitched up."}, hinge, catch]


def changes_for_recipe(kit, given) -> dict:
    """Check what was typed on the page and turn it into kit settings. Raises ValueError with a plain reason."""
    def number(key, lo, hi, words):
        value = given.get(key)
        if value in (None, ""):
            raise ValueError(f"{words} is missing.")
        try:
            value = float(value)
        except (TypeError, ValueError):
            raise ValueError("That value doesn't look like a number.") from None
        if not lo <= value <= hi:
            raise ValueError(f"{words} should be between {lo:g} and {hi:g}.")
        return value

    if given.get("hinge_side", kit["hinge_side"]) not in ("left", "right"):
        raise ValueError("The hinge side should be left or right.")
    out = {"hinge_side": given.get("hinge_side", kit["hinge_side"]), "catch": bool(given.get("catch"))}
    if kit["type"] == "truck":
        out.update(box=[number("box_l", 30, 200, "The box's length"), number("box_w", 30, 200, "The box's width"), number("box_h", 30, 200, "The box's height")],
                   cab=number("cab", 32, 80, "The cab's length"), wheel_d=number("wheel_d", 24, 60, "The wheel size"))
        return out
    picked = str(given.get("cargo") or "")
    if picked:
        if picked not in (kit.get("cargo_choices") or []):
            raise ValueError("I can't find that model any more.")
        out["cargo"] = picked
    else:
        out["cargo"] = [number("cargo_l", 10, 200, "The box's length"), number("cargo_w", 10, 200, "The box's width"),
                        number("cargo_h", 10, 200, "The box's height")]
    out.update(spare=number("spare", 5, 30, "The space left round it"), wheel_d=number("wheel_d", 16, 60, "The wheel size"),
               roof=bool(given.get("roof")), prop=bool(given.get("prop")))
    return out


def facts(kit, scale) -> str:
    lay = layout(kit)
    real = lambda mm: f"{mm * scale / 1000:.1f}"            # noqa: E731
    box = lay["rooms"][0]
    i = box["inside"]
    d = box["doorway"]
    leaves = "two half-doors, one above the other," if d["type"] == "half_door" else "a door"
    if kit["type"] == "trailer":
        cargo = kit["cargo"]
        what = (f"'{cargo['name']}' ({' x '.join(f'{v:g}' for v in cargo['size'])} mm)" if cargo["name"]
                else f"a box {' x '.join(f'{v:g}' for v in cargo['size'])} mm")
        return (f"A trailer {lay['deck'][0]:g} mm long and {lay['deck'][1]:g} mm wide on two {lay['wheel_d']:g} mm wheels, with a drawbar that clicks "
                f"onto a tow ball. Inside it is {i[0]:g} x {i[1]:g} x {i[2]:g} mm, sized to carry {what} with {kit['spare']:g} mm to spare. "
                f"The back has {leaves} over an opening {d['clear'][0]:.0f} mm wide and {d['clear'][1]:.0f} mm high"
                + (", and the roof lifts off." if kit["roof"] else ", and the top is open.")
                + f" At 1:{scale:g} that is a real trailer {real(i[0])} m long inside.")
    cab = lay["rooms"][1]
    return (f"A box truck {lay['deck'][0]:g} mm long and {lay['deck'][1]:g} mm wide on four {lay['wheel_d']:g} mm wheels. The cargo box is "
            f"{i[0]:g} x {i[1]:g} x {i[2]:g} mm inside, with {leaves} at the back over an opening {d['clear'][0]:.0f} mm wide and {d['clear'][1]:.0f} mm high. "
            f"In front of it is a cab {cab['length']:g} mm long with a windscreen and side windows, and behind it a tow ball for a trailer. "
            f"At 1:{scale:g} that is a real truck {real(lay['deck'][0])} m long.")


# ----------------------------------------------------------------------------
# Putting it together in the computer
# ----------------------------------------------------------------------------
def _matrix(rot, move):
    return np.hstack([np.asarray(rot, dtype=float), np.asarray(move, dtype=float).reshape(3, 1)])


def placements(kit, results, parts) -> dict:
    """Where each part goes when the kit is put together, standing on its wheels: {part id: [one move for each copy]}."""
    from . import panels
    lay = layout(kit)
    name = kit["type"]
    lift = results[name]["dims"]["drop"]                     # the floor's underside above the ground
    out = {name: [_matrix([[1, 0, 0], [0, -1, 0], [0, 0, -1]], [0, 0, T + lift])]}       # the floor, turned over onto its wheels
    for part in parts:
        place = part.get("place")
        if not place or part["id"] not in results:
            continue
        room = lay["rooms"][place["room"]]
        base = np.array([room["x0"], room["y0"], lift])
        moves = []
        for side in place["sides"]:
            if side == "roof":
                moves.append(_matrix(np.eye(3), base + [0, 0, room["height"] - T]))
            else:
                rot, move = panels.matrix(side, T, room["length"], room["width"])
                moves.append(_matrix(rot, np.asarray(move, dtype=float) + base))
        out[part["id"]] = moves
    return out


def rooms(kit, results) -> list:
    """The rooms of a truck or trailer put together, for the dry fit (see kits.rooms)."""
    lay = layout(kit)
    name = kit["type"]
    lift = results[name]["dims"]["drop"]
    out = []
    for room in lay["rooms"]:
        ln, wi = room["length"], room["width"]
        entry = {"name": {"": "trailer", "box": "cargo box", "cab": "cab"}[room["key"]], "centre": [room["x0"] + ln / 2, room["y0"] + wi / 2],
                 "floor": lift + T, "inside": list(room["inside"]), "floor_ids": [name], "door": None}
        if room["door"]:
            a, ow = room["doorway"]["at"][0], room["doorway"]["size"][0]
            pre = f"{room['key']}_" if room["key"] else ""
            entry["door"] = {"centre": [room["x0"], room["y0"] + wi - a - ow / 2], "walk": [1.0, 0.0], "depth": T,
                             "words": "back doors" if room["doorway"]["type"] == "half_door" else "back door", "part": f"{name}_{pre}wall_rear"}
        out.append(entry)
    return out


def snug(kit, results, placed) -> list:
    """Which of the placed pieces push-fit against each other (walls, roofs, the floor) - not doors, wheels or axles."""
    out, seen = [], {}
    for pid, _ in placed:
        k = seen.get(pid, 0)
        seen[pid] = k + 1
        per = len(results[pid]["raw_solids"])
        out.append(k % per == 0)                             # the first piece of each part: the wall itself, the floor itself
    return out


_models = {}


def cargo_piece(kit, results):
    """The model the trailer carries, stood inside it: (mesh solid, its length-width-height), or (None, None)."""
    from . import repair
    cargo = kit.get("cargo") or {}
    if kit["type"] != "trailer" or not cargo.get("file") or not Path(cargo["file"]).exists():
        return None, None
    key = (str(cargo["file"]), Path(cargo["file"]).stat().st_mtime)
    if key not in _models:
        _models.clear()                                      # only the latest one is kept
        _models[key] = repair.load_any(cargo["file"])
    v, f = _models[key]
    lo, hi = v.min(axis=0), v.max(axis=0)
    if hi[1] - lo[1] >= hi[0] - lo[0]:                       # turn it to face along the trailer (models face -Y)
        v = np.column_stack([-v[:, 1], v[:, 0], v[:, 2]])
        lo, hi = v.min(axis=0), v.max(axis=0)
    room = layout(kit)["rooms"][0]
    lift = results[kit["type"]]["dims"]["drop"]
    move = np.array([room["x0"] + room["length"] / 2 - (lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, lift + T + 0.3 - lo[2]])
    return repair.to_manifold(v + move, f), [float(x) for x in hi - lo]


def checks(kit, results, placed) -> list:
    """The checks that belong to a truck or trailer as a whole, beyond "goes together"."""
    from . import checks as ck
    item = ck._item
    lay = layout(kit)
    room = lay["rooms"][0]
    d = room["doorway"]
    out = []
    if kit["type"] == "trailer":
        cargo = kit["cargo"]
        solid, size = cargo_piece(kit, results)
        i = room["inside"]
        if solid is not None:
            hits = [pid for pid, m in placed if float((solid ^ m).volume()) > 0.01]
            # it stands in the middle of the floor, so its nearest wall or roof is found from its overall size
            gap = min([(i[0] - size[0]) / 2, (i[1] - size[1]) / 2] + ([i[2] - size[2] - 0.3] if kit["roof"] else []))
            if hits:
                out.append(item("warn", "Your model fits inside", f"Stood inside the trailer in the computer, '{cargo['name']}' runs into: "
                                                                  f"{', '.join(dict.fromkeys(hits))}. Give it more space."))
            else:
                out.append(item("pass", "Your model fits inside", f"'{cargo['name']}' ({size[0]:.0f} x {size[1]:.0f} x {size[2]:.0f} mm) was stood inside the "
                                                                  f"trailer in the computer with the doors shut" + (" and the roof on" if kit["roof"] else "")
                                                                  + f". It touches nothing: the nearest wall or roof is {gap:.1f} mm away."))
            w, h = size[1], size[2]
        else:
            w, h = cargo["size"][1], cargo["size"][2]
            out.append(item("pass", "Room inside", f"The space inside is {i[0]:g} x {i[1]:g} x {i[2]:g} mm: room for a box "
                                                   f"{' x '.join(f'{v:g}' for v in cargo['size'])} mm with {kit['spare']:g} mm to spare. "
                                                   "Pick one of your models as the cargo and it is stood inside to check it really fits."))
        through = w <= d["clear"][0] and h <= d["clear"][1]
        way = "With both half-doors open" if d["type"] == "half_door" else "With the door open"
        if through:
            out.append(item("pass", "Goes in through the back", f"{way} the opening is {d['clear'][0]:.0f} mm wide and {d['clear'][1]:.0f} mm high, and what it "
                                                                f"carries is {w:.0f} mm wide and {h:.0f} mm high, so it walks straight in. This compares sizes; "
                                                                "it does not try the model through the doorway."))
        else:
            out.append(item("warn", "Goes in through the back", f"{way} the opening is {d['clear'][0]:.0f} mm wide and {d['clear'][1]:.0f} mm high, but what it "
                                                                f"carries is {w:.0f} mm wide and {h:.0f} mm high. "
                                                                + ("It will have to go in through the top with the roof off." if kit["roof"] else "It goes in through the open top.")))
    return out


def assembly_text(project, kit, results) -> str:
    """The steps for putting a truck or trailer together, in plain words."""
    name = kit["type"]
    lay = layout(kit)
    file = lambda role: f"{name}_{role}.stl"                 # noqa: E731
    doors = "each half-door" if lay["rooms"][0]["doorway"]["type"] == "half_door" else "the door"
    steps = [f"Wheels. Lay the floor ({file('chassis')}) on the table with its blocks pointing up. Push each axle ({file('axle')}) through a pair of blocks: "
             f"it should slide and turn freely. Push a wheel ({file('wheel')}) onto each end, hubcap recess outwards, with the flat in the wheel's hole "
             f"lined up with the flat on the axle, until the axle's split tip clicks open inside the recess. Push a hubcap ({file('hubcap')}) into each wheel.",
             "Turn it over onto its wheels."]
    if name == "truck":
        steps.append(f"Tow ball ({file('tow_ball')}). Push its peg into the block under the back of the truck, ball upwards, until it clicks. "
                     "The flat on the peg goes downwards.")
    for room in lay["rooms"]:
        pre = f"{room['key']}_" if room["key"] else ""
        what = {"": "The body", "box": "The cargo box", "cab": "The cab"}[room["key"]]
        if room["door"]:
            steps.append(f"Free the doors. Take the rear wall ({file(pre + 'wall_rear')}), hold it flat on the table and gently lift the free edge of {doors}. "
                         "Work it a little way back and forth before opening it wide. It stops at 110 degrees: don't push past that.")
        steps.append(f"{what}: walls. On the table, push its four walls together into a ring, outside faces outwards: the rear wall ({file(pre + 'wall_rear')}), "
                     f"two side walls ({file(pre + 'wall_side')}, printed twice) and the front wall ({file(pre + 'wall_front')}). Each wall slides in square-on "
                     "to the two beside it.")
        steps.append(f"{what}: onto the floor. Lower the ring of walls onto the floor so that every finger along its bottom edge drops into its slot. "
                     + ("The doors go at the back. " if room["door"] else "The windscreen goes at the front. ") + "Press down evenly all round.")
        if room["roof"]:
            steps.append(f"{what}: roof ({file(pre + 'roof')}). Press it down inside the top of the walls. It lifts off again.")
    if name == "trailer":
        steps.append("Hitch up. Stand the trailer behind the truck and push the socket on the end of its drawbar down over the truck's tow ball until it clicks. "
                     "To unhitch, pull the two apart.")
        steps.append("Loading. Open the doors and walk your model in" + (", or lift the roof off and lower it in." if kit["roof"] else ", or lower it in through the open top."))
    out = [f"ASSEMBLY STEPS - {project} ({SPECS[name]['title'].lower()} kit)", "",
           "You need every part on the parts list. Nothing needs glue.",
           "Which face is the outside? Every wall prints with its outside face UP. The face that was on the printer's bed goes inside.",
           "If two panels ever meet finger to finger instead of finger to notch, turn one of them over.",
           "The push-fits are meant to be snug. Push firmly and evenly; don't hammer. Never force a wheel onto its axle: warm the wheel in warm water instead.", ""]
    out += [f"{n}. {step}" for n, step in enumerate(steps, 1)]
    out += ["", "To take it apart again, lift the roof off, lift the ring of walls straight up off the floor, then pull the walls apart.", ""]
    return "\n".join(out)
