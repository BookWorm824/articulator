"""Articulator - code-built rolling parts: the flat chassis, and sets of wheels.

A chassis is a flat deck with four or six wheels. It prints deck downwards, with everything
that hangs underneath built up on top, and is turned over to use. The wheels are either
printed in place (one print, rolls off the bed) or snap-on (separate axles and wheels,
stronger). Everything is built from CAD code and saved as STEP and STL.
"""
from __future__ import annotations

import time

import numpy as np

from . import cad, calibrate, checks, joints, repair

DEFAULTS = {"size": [90.0, 46.0], "thickness": 4.0, "wheels": 4, "wheel_d": 16.0, "wheel_w": 8.0, "tread": "smooth",
            "hubcap": True, "axles": None, "kids_toy": False, "axle_d": None, "clearance": None,
            "color": 1, "wheel_color": None, "hubcap_color": None}
SET_DEFAULTS = {"count": 4, "wheel_d": 16.0, "wheel_w": 8.0, "tread": "smooth", "hubcap": True, "axle_d": None, "color": 1, "hubcap_color": None}
AXLE_WORDS = {"print-in-place": "printed in place", "snap-on": "snap-on"}
END_MARGIN = 3.0             # deck left beyond the wheels at each end, mm
MIN_GROUND = 2.0             # less ground clearance than this and the chassis may drag
CAP_T = 1.0                  # thickness of a separate hubcap disc, mm


def axle_kind(part):
    """Printed in place or snap-on: what the recipe says, or snap-on for a kids' toy, or printed in place."""
    return part.get("axles") or ("snap-on" if part.get("kids_toy") else "print-in-place")


def fields(part, resolved):
    """The settings shown on the page for this part, each with its plain-English help."""
    from . import colors
    out = _fields(part, resolved)
    if part["type"] == "wheel_set":
        out.append(colors.slot_field("color", "Filament number for the wheels", part.get("color", 1), "Which of the printer's filaments (1 to 8) the wheels print in."))
    else:
        out.append(colors.slot_field("color", "Filament number for the chassis", part.get("color", 1), "Which of the printer's filaments (1 to 8) the deck and axles print in."))
        out.append(colors.slot_field("wheel_color", "Filament number for the wheels", part.get("wheel_color"), "Leave empty for the same as the chassis.", placeholder="same"))
    out.append(colors.slot_field("hubcap_color", "Filament number for the hubcaps", part.get("hubcap_color"),
                                 "Separate hubcap discs print in this filament. Leave empty for the same as the wheels.", placeholder="same"))
    return out


def changes_for_recipe(part, given):
    """Check what was typed on the page and turn it into recipe lines. Raises ValueError with a plain reason."""
    from . import colors
    out = _changes(part, given)
    if "color" in given:
        n = colors.slot_given(given, "color", "The filament number")
        out["color"] = n if n != 1 else None
    for key in ("wheel_color", "hubcap_color"):
        if key in given and (key != "wheel_color" or part["type"] == "chassis"):
            out[key] = colors.slot_given(given, key, "The filament number", optional=True)
    return out


def _fields(part, resolved):
    if part["type"] == "wheel_set":
        return [
            {"key": "count", "label": "How many wheels", "type": "select", "value": part["count"], "options": [[4, "4"], [6, "6"]]},
            {"key": "wheel_d", "label": "Wheel size (mm)", "type": "number", "value": part["wheel_d"], "min": 8, "max": 120, "step": 1},
            {"key": "wheel_w", "label": "Wheel width (mm)", "type": "number", "value": part["wheel_w"], "min": 6, "max": 40, "step": 1},
            {"key": "tread", "label": "Tyre", "type": "select", "value": part["tread"],
             "options": [["smooth", "Smooth"], ["grooved", "Grooved"], ["lug", "Tractor lugs"]]},
            {"key": "hubcap", "label": "Separate hubcaps", "type": "check", "value": part["hubcap"],
             "help": "A thin disc for each wheel that pushes into its recess, to print in a second colour."},
            {"key": "axle_d", "label": "Axle size (mm)", "type": "number", "value": part["axle_d"], "placeholder": "5", "min": 4, "max": 20, "step": 0.5,
             "help": "The snap-on axle these wheels are for. Leave empty for the usual 5 mm."},
        ]
    kind = axle_kind(part)
    usual = resolved["calibration"]["axle"]
    return [
        {"key": "length", "label": "Deck length (mm)", "type": "number", "value": part["size"][0], "min": 30, "max": 250, "step": 1},
        {"key": "width", "label": "Deck width (mm)", "type": "number", "value": part["size"][1], "min": 20, "max": 250, "step": 1},
        {"key": "thickness", "label": "Deck thickness (mm)", "type": "number", "value": part["thickness"], "min": 2, "max": 12, "step": 0.5},
        {"key": "wheels", "label": "Wheels", "type": "select", "value": part["wheels"], "options": [[4, "4"], [6, "6"]]},
        {"key": "wheel_d", "label": "Wheel size (mm)", "type": "number", "value": part["wheel_d"], "min": 8, "max": 120, "step": 1},
        {"key": "wheel_w", "label": "Wheel width (mm)", "type": "number", "value": part["wheel_w"], "min": 4, "max": 40, "step": 1},
        {"key": "tread", "label": "Tyre", "type": "select", "value": part["tread"],
         "options": [["smooth", "Smooth"], ["grooved", "Grooved"], ["lug", "Tractor lugs"]]},
        {"key": "hubcap", "label": "Hubcap recess", "type": "check", "value": part["hubcap"],
         "help": "A shallow round recess in each wheel's outer face, for a second colour. On snap-on wheels it also gets a separate hubcap disc."},
        {"key": "axles", "label": "How the wheels go on", "type": "select", "value": kind,
         "options": [["print-in-place", "Printed in place"], ["snap-on", "Snap-on (stronger)"]],
         "help": "Printed in place: one print that rolls as soon as it is turned over. Snap-on: separate axles and wheels pushed together, "
                 "which survives rough play."},
        {"key": "kids_toy", "label": "This is a kids' toy", "type": "check", "value": part["kids_toy"],
         "help": "Kids' toys get snap-on wheels unless you choose otherwise: thin printed-in-place axles are the first thing to snap."},
        {"key": "axle_d", "label": "Axle size (mm)", "type": "number", "value": part["axle_d"], "placeholder": "5" if kind == "snap-on" else "4",
         "min": 2, "max": 20, "step": 0.5, "help": "Leave empty for the usual size. Under 4 mm is a breakage risk."},
        {"key": "clearance", "label": "Air gap round the axle (mm)", "type": "number", "value": part["clearance"], "placeholder": f"{usual:g}",
         "min": 0.05, "max": 1, "step": 0.05, "help": "Leave empty to use your printer's number from the wheel test strip."},
    ]


LIMITS = {"length": (30, 250), "width": (20, 250), "thickness": (2, 12), "wheel_d": (8, 120), "wheel_w": (4, 40),
          "axle_d": (2, 20), "clearance": (0.05, 1.0)}
OPTIONAL = ("axle_d", "clearance")


def _changes(part, given):
    out = {}
    words = {"length": "The deck's length", "width": "The deck's width", "thickness": "The deck's thickness", "wheel_d": "The wheel size",
             "wheel_w": "The wheel width", "axle_d": "The axle size", "clearance": "The air gap"}
    size = list(part.get("size", [0, 0]))
    for key, value in given.items():
        if key in LIMITS:
            if value in (None, ""):
                if key in OPTIONAL:
                    out[key] = None
                continue
            try:
                value = float(value)
            except (TypeError, ValueError):
                raise ValueError("That value doesn't look like a number.") from None
            lo, hi = LIMITS[key]
            if not lo <= value <= hi:
                raise ValueError(f"{words[key]} should be between {lo:g} and {hi:g} mm.")
            if key == "length":
                size[0] = value
            elif key == "width":
                size[1] = value
            else:
                out[key] = value
        elif key in ("wheels", "count"):
            if int(value) not in (4, 6):
                raise ValueError("There can be 4 or 6 wheels.")
            out[key] = int(value)
        elif key == "tread":
            if value not in ("smooth", "grooved", "lug"):
                raise ValueError("The tyre should be smooth, grooved or lug.")
            out[key] = value
        elif key == "axles":
            if value not in AXLE_WORDS:
                raise ValueError("The wheels are either print-in-place or snap-on.")
            out[key] = value
        elif key in ("hubcap", "kids_toy"):
            out[key] = bool(value)
    if "length" in given or "width" in given:
        out["size"] = size
    return out


def precheck(part, resolved):
    """Try the numbers without building anything. Raises ValueError with a plain reason if they can't make a real part."""
    from mechanisms import axle as ax
    from mechanisms import wheel as wh
    wd, ww = part["wheel_d"], part["wheel_w"]
    if part["type"] == "wheel_set":
        d = ax.snap_sizes(wd, ww, 4.0, deck_w=40.0, axle_d=part["axle_d"] or ax.DEFAULTS["snap_axle_d"])
        extra = CAP_T + 0.2 if part["hubcap"] else 0.0
        if d["bore_len"] - extra < 3:
            raise ValueError("The wheels are too narrow for separate hubcaps. Make them at least 8 mm wide, or turn the hubcaps off.")
        wh.sizes(**{**wh.DEFAULTS, "d": wd, "width": ww, "tread": part["tread"], "bore_d": d["wheel_bore_d"], "hubcap": True,
                    "hub_d": d["hub_d"], "hub_depth": d["hub_depth"] + extra})
        return
    length, width = part["size"]
    kind = axle_kind(part)
    clearance = part["clearance"] if part["clearance"] is not None else resolved["calibration"]["axle"]
    if kind == "print-in-place":
        d = ax.pip_sizes(wd, ww, part["thickness"], axle_d=part["axle_d"] or ax.DEFAULTS["axle_d"], clearance=clearance)
        _axle_positions(length, wd, part["wheels"], d["rim_gap"])
        if width / 2 - d["boss"] - d["side_gap"] - ww / 2 - d["reach"] < 0.5:
            raise ValueError(f"The deck is too narrow for {ww:g} mm wide wheels on both sides. Make it at least {4 * d['reach'] + 1:.0f} mm wide.")
        wh.sizes(**{**wh.DEFAULTS, "d": wd, "width": ww, "tread": part["tread"], "bore_d": d["bore_d"], "hubcap": part["hubcap"]})
    else:
        d = ax.snap_sizes(wd, ww, part["thickness"], deck_w=width, axle_d=part["axle_d"] or ax.DEFAULTS["snap_axle_d"], clearance=clearance)
        extra = CAP_T + 0.2 if part["hubcap"] else 0.0
        if d["bore_len"] - extra < 3:
            raise ValueError("The wheels are too narrow for snap-on axles with separate hubcaps. Make them at least 8 mm wide, or turn the hubcap off.")
        if not (part.get("body") or {}).get("axles_x"):
            _axle_positions(length, wd, part["wheels"], 1.2)
        wh.sizes(**{**wh.DEFAULTS, "d": wd, "width": ww, "tread": part["tread"], "bore_d": d["wheel_bore_d"], "hubcap": True,
                    "hub_d": d["hub_d"], "hub_depth": d["hub_depth"] + extra})


# ----------------------------------------------------------------------------
# Building
# ----------------------------------------------------------------------------
def _mesh(shape):
    return cad.to_manifold(shape)


def _moved(solid, x=0.0, y=0.0, z=0.0):
    return solid.translate((float(x), float(y), float(z)))


def _axle_positions(length, wheel_d, count, rim_gap):
    reach = length / 2 - wheel_d / 2 - rim_gap - END_MARGIN
    if reach < wheel_d / 2 + rim_gap + 1.5:
        raise ValueError(f"The deck is too short for {wheel_d:g} mm wheels at both ends. Make it longer or the wheels smaller.")
    xs = [-reach, reach] if count == 4 else [-reach, 0.0, reach]
    if count == 6 and reach < wheel_d + 2 * rim_gap + 3:
        raise ValueError(f"The deck is too short for six {wheel_d:g} mm wheels. Make it longer, the wheels smaller, or use four.")
    return xs


def build_chassis(part, resolved, progress):
    """Returns (view pieces, print parts, dims, notes). View pieces are where everything sits when assembled, deck downwards.
    Print parts are [{name, qty, cad, solid}] each lying the way it prints."""
    from build123d import Align, Box, Pos
    from mechanisms import axle as ax
    from mechanisms import wheel as wh
    length, width = part["size"]
    t, n, wd, ww = part["thickness"], part["wheels"], part["wheel_d"], part["wheel_w"]
    kind = axle_kind(part)
    clearance = part["clearance"] if part["clearance"] is not None else resolved["calibration"]["axle"]
    if resolved["printer"]["material"] == "PETG":
        clearance += calibrate.PETG_EXTRA
    notes = []
    low = (Align.CENTER, Align.CENTER, Align.MIN)
    deck = Box(length, width, t, align=low)
    if kind == "print-in-place":
        axle_d = part["axle_d"] or ax.DEFAULTS["axle_d"]
        progress("Building the wheels and their axles…")
        units = {side: ax.pip_unit(wd, ww, t, outward=side, tread=part["tread"], hubcap=part["hubcap"], axle_d=axle_d, clearance=clearance)
                 for side in (-1, 1)}
        d = units[1][3]
        xs = _axle_positions(length, wd, n, d["rim_gap"])
        yw = width / 2 - d["boss"] - d["side_gap"] - ww / 2
        if yw - d["reach"] < 0.5:
            raise ValueError(f"The deck is too narrow for {ww:g} mm wide wheels on both sides. Make it at least {4 * d['reach'] + 1:.0f} mm wide.")
        chassis = deck
        wheels_cad, where = [], []
        for x in xs:
            for side in (-1, 1):
                well, housing, wheel, _ = units[side]
                here = Pos(x, side * yw, 0)
                chassis = chassis - here * well
        for x in xs:
            for side in (-1, 1):
                well, housing, wheel, _ = units[side]
                here = Pos(x, side * yw, 0)
                chassis = chassis + here * housing
                wheels_cad.append(here * wheel)
                where.append((x, side * yw, side))
        progress("Turning the chassis into a printable mesh…")
        chassis_m = _mesh(chassis)
        wheel_m = {side: _mesh(units[side][2]) for side in (-1, 1)}
        view = [chassis_m] + [_moved(wheel_m[side], x, y) for x, y, side in where]
        dims = {**d, "kind": kind, "axles_x": xs, "wheel_y": yw, "wheel_at": where, "wheel_d": wd, "wheel_w": ww, "tread": part["tread"],
                "hubcap": part["hubcap"], "count": n, "deck": [length, width, t]}
        parts = [{"name": "chassis with wheels", "qty": 1, "cad": cad.join(chassis, *wheels_cad), "solids": view, "file": f"{part['id']}.stl"}]
        return view, parts, dims, notes
    # snap-on
    axle_d = part["axle_d"] or ax.DEFAULTS["snap_axle_d"]
    progress("Building the axles and wheels…")
    d = ax.snap_sizes(wd, ww, t, deck_w=width, axle_d=axle_d, clearance=clearance, fit=resolved["calibration"]["fit"])
    if part["hubcap"]:                                       # room in the recess for a separate hubcap over the axle's tip
        d = ax.snap_sizes(wd, ww, t, deck_w=width, axle_d=axle_d, clearance=clearance, fit=resolved["calibration"]["fit"])
        d["hub_depth"] += CAP_T + 0.2
        d["bore_len"] -= CAP_T + 0.2
        d["length"] -= 2 * (CAP_T + 0.2)
        d["prong"] -= CAP_T + 0.2
        d["stretch"] = 150.0 * ((d["axle_d"] - d["slot_w"]) / 2) * d["barb"] / d["prong"] ** 2
        if d["bore_len"] < 3:
            raise ValueError("The wheels are too narrow for snap-on axles with separate hubcaps. Make them at least 8 mm wide, or turn the hubcap off.")
    body = part.get("body") or {}                           # set by a kit: this chassis is the floor of a truck or trailer
    if body.get("axles_x"):
        xs = list(body["axles_x"])
        n = 2 * len(xs)
    else:
        xs = _axle_positions(length, wd, n, 1.2)
    boss = ax.snap_boss(d, t)
    chassis = deck
    for x in xs:
        for side in (-1, 1):
            chassis = chassis + Pos(x, side * (width / 2 - d["snap_boss"] / 2), 0) * boss
    corner = (Align.MIN, Align.MIN, Align.MIN)
    from . import panels
    push = resolved["calibration"]["fit"] + (calibrate.PETG_EXTRA if resolved["printer"]["material"] == "PETG" else 0.0)
    slots = [(room["x0"] + a, room["x0"] + b, room["y0"] + lo, room["y0"] + hi) for room in body.get("rooms") or []
             for a, b, lo, hi in panels.wall_slots(room["length"], room["width"], push, 4.0, room.get("skip"))]
    for x0, x1, y0, y1 in slots:                             # slots for the walls' bottom fingers (the floor prints upside down: y is mirrored)
        chassis = chassis - Pos(x0, -y1, -1) * Box(x1 - x0, y1 - y0, t + 2, align=corner)
    made, hitched = None, None
    drop = d["axle_z"] - t + wd / 2                         # from the floor's underside down to the ground
    if body.get("hitch"):
        from build123d import Cylinder
        from mechanisms import hitch as hm
        ball_gap = resolved["calibration"]["ball"] + (calibrate.PETG_EXTRA if resolved["printer"]["material"] == "PETG" else 0.0)
        made = hm.hitch(t, ball_d=body.get("ball_d", hm.DEFAULTS["ball_d"]), clearance=ball_gap, fit=resolved["calibration"]["fit"])
        hitched = made.dims
        if body["hitch"] == "socket":                        # a trailer: a drawbar out of the front with the socket on its end
            reach = length / 2 + hitched["bar_len"]
            bar = Pos(length / 2 - 1, -hitched["bar_w"] / 2, 0) * Box(hitched["bar_len"] + 1, hitched["bar_w"], t, align=corner)
            chassis = (chassis + bar + Pos(reach, 0, 0) * made.blank) - Pos(reach, 0, 0) * made.cutter
            if body.get("prop"):                             # a leg under the drawbar, so the trailer stands level on its own
                chassis = chassis + Pos(length / 2 + 0.45 * hitched["bar_len"], 0, 0) * Cylinder(
                    3.0, t + drop - 1.5, align=(Align.CENTER, Align.CENTER, Align.MIN))
        else:                                                # a truck: a block under the back for the tow bar's peg
            chassis = chassis + Pos(-length / 2, 0, 0) * made.block
            d["ground_clearance"] = min(d["ground_clearance"], drop + hitched["block_low"])
    if len(chassis.solids()) != 1:
        raise ValueError("The floor came apart. Make it wider or longer.")
    axle = ax.snap_axle(d)
    wheel, ws = wh.wheel(d=wd, width=ww, tread=part["tread"], hubcap=True, hub_d=d["hub_d"], hub_depth=d["hub_depth"],
                         bore_d=d["wheel_bore_d"], bore="d", bore_flat=d["axle_flat"], hub_ring=d["hub_ring"])
    wheel = Pos(0, 0, d["hub_ring"]) * wheel                 # lying on the bed, on its raised ring
    progress("Turning the parts into printable meshes…")
    chassis_m, axle_m, wheel_m = _mesh(chassis), _mesh(axle), _mesh(wheel)
    axle_view = _mesh(ax.assembled_axle(axle, d))
    wheel_view = {side: _mesh(ax.assembled_wheel(Pos(0, 0, -d["hub_ring"]) * wheel, d, ww, side)) for side in (-1, 1)}
    view = [chassis_m] + [_moved(axle_view, x) for x in xs]
    where = []
    for x in xs:
        for side in (-1, 1):
            view.append(_moved(wheel_view[side], x))
            where.append((x, side * d["wheel_y"], side))
    parts = [{"name": "chassis", "qty": 1, "cad": chassis, "solids": [chassis_m], "file": f"{part['id']}_chassis.stl"},
             {"name": "axle", "qty": len(xs), "cad": axle, "solids": [axle_m], "file": f"{part['id']}_axle.stl"},
             {"name": "wheel", "qty": n, "cad": wheel, "solids": [wheel_m], "file": f"{part['id']}_wheel.stl"}]
    if part["hubcap"]:
        cap = wh.hubcap(d["hub_d"], CAP_T, resolved["calibration"]["fit"])
        cap_m = _mesh(cap)
        parts.append({"name": "hubcap", "qty": n, "cad": cap, "solids": [cap_m], "file": f"{part['id']}_hubcap.stl"})
        for x, y, side in where:                             # in the view each hubcap sits in its wheel's recess
            flat = _mesh(ax._along_y(d["hub_d"] / 2 - resolved["calibration"]["fit"], 0, CAP_T, z=d["axle_z"]))
            face = y + side * ww / 2                         # the wheel's outer face
            view.append(_moved(flat, x, face - CAP_T if side > 0 else face))
    dims = {**d, "kind": kind, "axles_x": xs, "wheel_at": where, "wheel_d": wd, "wheel_w": ww, "tread": part["tread"],
            "hubcap": part["hubcap"], "count": n, "deck": [length, width, t], "bridge": 0.0, "drop": drop,
            "hitch": body.get("hitch"), "hitch_dims": hitched, "slots": len(slots), "prop": bool(body.get("prop")) and body.get("hitch") == "socket"}
    if made is not None and body["hitch"] == "ball":         # the tow bar: its own small print, pushed into the block under the back
        bar_m = _mesh(made.tow_bar)
        parts.append({"name": "tow ball", "qty": 1, "cad": made.tow_bar, "solids": [bar_m], "file": f"{part['id']}_tow_ball.stl"})
        view.append(_mesh(Pos(-length / 2, 0, 0) * hm.bar_in_block(made.tow_bar, hitched)))
    if d["stretch"] > ax.SAFE_STRETCH:
        notes.append(f"Warning: the axle's split tip has to bend about {d['stretch']:.1f}% to let a wheel on, and PLA starts to crack around "
                     f"{ax.SAFE_STRETCH:g}%. A wider wheel or PETG is safer.")
    return view, parts, dims, notes


def build_wheel_set(part, resolved, progress):
    from build123d import Pos
    from mechanisms import axle as ax
    from mechanisms import wheel as wh
    wd, ww, n = part["wheel_d"], part["wheel_w"], part["count"]
    axle_d = part["axle_d"] or ax.DEFAULTS["snap_axle_d"]
    progress("Building the wheels…")
    d = ax.snap_sizes(wd, ww, 4.0, deck_w=40.0, axle_d=axle_d, fit=resolved["calibration"]["fit"])
    if part["hubcap"]:
        d["hub_depth"] += CAP_T + 0.2
        d["bore_len"] -= CAP_T + 0.2
    wheel, ws = wh.wheel(d=wd, width=ww, tread=part["tread"], hubcap=True, hub_d=d["hub_d"], hub_depth=d["hub_depth"],
                         bore_d=d["wheel_bore_d"], bore="d", bore_flat=d["axle_flat"], hub_ring=d["hub_ring"])
    wheel = Pos(0, 0, d["hub_ring"]) * wheel
    wheel_m = _mesh(wheel)
    parts = [{"name": "wheel", "qty": n, "cad": wheel, "solids": [wheel_m], "file": f"{part['id']}_wheel.stl"}]
    if part["hubcap"]:
        cap = wh.hubcap(d["hub_d"], CAP_T, resolved["calibration"]["fit"])
        parts.append({"name": "hubcap", "qty": n, "cad": cap, "solids": [_mesh(cap)], "file": f"{part['id']}_hubcap.stl"})
    dims = {**d, "kind": "wheel-set", "wheel_d": wd, "wheel_w": ww, "tread": part["tread"], "hubcap": part["hubcap"], "count": n}
    return None, parts, dims, []


def plate(parts, bed, space=6.0):
    """Set every printed piece down on the bed in rows (each identical part as many times as it is needed).
    Returns (pieces in place, which part each belongs to, True if it all fits one plate)."""
    placed, owner = [], []
    x = y = row = 0.0
    limit = bed[0] - 10
    for n, part in enumerate(parts):
        boxes = np.array([s.bounding_box() for s in part["solids"]])
        lo, hi = boxes[:, :3].min(axis=0), boxes[:, 3:].max(axis=0)
        w, dpt = hi[0] - lo[0], hi[1] - lo[1]
        for _ in range(part["qty"]):
            if x > 0 and x + w > limit:
                x, y, row = 0.0, y + row + space, 0.0
            for s in part["solids"]:
                placed.append(_moved(s, x - lo[0], y - lo[1], -lo[2]))
                owner.append(n)
            x += w + space
            row = max(row, dpt)
    fits = y + row <= bed[1] - 10
    boxes = np.array([p.bounding_box() for p in placed])
    cx, cy = (boxes[:, 0].min() + boxes[:, 3].max()) / 2, (boxes[:, 1].min() + boxes[:, 4].max()) / 2
    return [_moved(p, -cx, -cy) for p in placed], owner, bool(fits)


def _turned(solid, x, z, degrees):
    a = np.radians(degrees)
    c, s = np.cos(a), np.sin(a)
    rot = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    pivot = np.array([x, 0.0, z])
    return solid.transform(np.hstack([rot, (pivot - rot @ pivot).reshape(3, 1)]))


def part_checks(result, resolved, view, parts) -> list:
    d, part = result["dims"], result["part"]
    item = checks._item
    out = []
    every = [s for p in parts for s in p["solids"]]
    sealed = all(repair.manifold_ok(s) for s in every)
    out.append(item("pass" if sealed else "warn", "Sealed solid", "Every piece is a sealed solid." if sealed else
                    "A piece did not come out as a sealed solid. Tell Claude: this is a fault in the tool."))
    cyl = f"the small-parts cylinder ({checks.SMALL_ACROSS:g} mm across, {checks.SMALL_DEEP:g} mm deep)"
    note = "This is a size check only, not a safety test or a certification."
    if d["kind"] == "print-in-place":
        chassis, wheels = view[0], view[1:]
        air = min(chassis.min_gap(w, 2.0) for w in wheels)
        touching = any((chassis ^ w).volume() > 1e-6 for w in wheels)
        out.append(item("warn" if touching or air < 0.05 else "pass", "Wheels are separate from the chassis",
                        "A wheel touches the chassis as printed, so it would fuse." if touching or air < 0.05 else
                        f"No wheel touches the chassis as printed. The tightest place is each wheel's hole round its axle: {air:.2f} mm of air."))
        stuck = []
        for k, (w, (x, y, side)) in enumerate(zip(wheels, d["wheel_at"]), 1):
            if any((chassis ^ _turned(w, x, d["axle_z"], a)).volume() > 0.01 for a in (37, 111, 200)):
                stuck.append(f"wheel {k}")
        out.append(item("warn" if stuck else "pass", "Wheels turn",
                        f"Turned in the computer, {', '.join(stuck)} run{'s' if len(stuck) == 1 else ''} into the chassis." if stuck else
                        f"Turned in the computer, all {len(wheels)} wheels spin without touching the chassis."))
        from mechanisms import axle as ax
        if d["bridge"] > ax.MAX_BRIDGE:
            out.append(item("warn", "Axles bridge cleanly", f"Each axle crosses {d['bridge']:g} mm of thin air inside its wheel, more than {ax.MAX_BRIDGE:g} mm. "
                                                            "It is likely to sag. Narrower wheels shorten the crossing."))
        else:
            out.append(item("pass", "Axles bridge cleanly", f"Each wheel sits in a well with its axle held on both sides, so the axle only crosses "
                                                            f"{d['bridge']:g} mm of air (the limit used is {ax.MAX_BRIDGE:g} mm). No supports or break-off pieces are needed."))
    elif d["kind"] == "snap-on":
        chassis = view[0]
        n_axles = len(d["axles_x"])
        axles, wheels = view[1:1 + n_axles], view[1 + n_axles:1 + n_axles + d["count"]]
        clash = any((a ^ w).volume() > 1e-4 for a in axles for w in wheels) or any((chassis ^ a).volume() > 1e-4 for a in axles)
        held = all((axles[k // 2] ^ _moved(w, 0, side * 1.2)).volume() > 0.005 for k, (w, (x, y, side)) in enumerate(zip(wheels, d["wheel_at"])))
        if clash:
            out.append(item("warn", "Wheels snap on and stay on", "Put together in the computer, a wheel or axle runs into something. Tell Claude: this is a fault in the tool."))
        elif not held:
            out.append(item("warn", "Wheels snap on and stay on", "Nothing holds a wheel on its axle. Tell Claude: this is a fault in the tool."))
        else:
            out.append(item("pass", "Wheels snap on and stay on", f"Put together in the computer, each axle turns in its blocks with {d['clearance']:g} mm of air, "
                                                                  "each wheel fits its axle, and the axle's split tip stops the wheel pulling off."))
        if d["stretch"] > 2.5:
            out.append(item("warn", "Snap tips", f"Each axle tip has to bend about {d['stretch']:.1f}% to let a wheel on; PLA starts to crack around 2.5%. "
                                                 "A wider wheel or PETG is safer."))
    h = d.get("hitch_dims")
    if d.get("hitch") == "socket":
        ok = h["stretch"] <= 2.5
        out.append(item("pass" if ok else "warn", "Tow hitch",
                        f"The drawbar ends in a snap socket for a {h['ball_d']:g} mm ball: {h['socket_d']:g} mm inside with a {h['mouth_d']:g} mm mouth, "
                        f"so it clicks on, turns and rocks about {h['rock']:.0f} degrees, and pulls off when tugged hard. Its springy fingers bend about "
                        f"{h['stretch']:.1f} percent as the ball goes in" + (" (under 2.5 is safe for PLA). The bend is an estimate, not a test." if ok else
                        "; PLA starts to crack around 2.5. A bigger ball or PETG is safer.")))
    elif d.get("hitch") == "ball":
        bar = view[-1]
        fits = (view[0] ^ bar).volume() < 1e-3
        held = (view[0] ^ _moved(bar, -1.2)).volume() > 0.005
        if fits and held:
            out.append(item("pass", "Tow hitch", f"The tow ball is its own small piece. Put in place in the computer, its peg fits the block under the back of the "
                                                 f"truck with {h['fit']:g} mm of air, its flat stops it turning, and its split tip springs open behind the block so it "
                                                 f"can't pull out. The ball is {h['ball_d']:g} mm, for a trailer's snap socket."))
        else:
            out.append(item("warn", "Tow hitch", "The tow ball does not fit the block under the truck. Tell Claude: this is a fault in the tool."))
    if d["kind"] != "wheel-set":
        from mechanisms import axle as ax
        if d["axle_d"] < ax.MIN_AXLE_D:
            out.append(item("warn", "Axle thickness", f"The axles are {d['axle_d']:g} mm thick. Under {ax.MIN_AXLE_D:g} mm is a breakage risk on a toy."))
        else:
            out.append(item("pass", "Axle thickness", f"The axles are {d['axle_d']:g} mm thick ({ax.MIN_AXLE_D:g} mm is the least a toy axle should be)."))
        clear = d["ground_clearance"]
        out.append(item("pass" if clear >= MIN_GROUND else "warn", "Ground clearance",
                        f"Turned over to roll, the lowest part of the chassis is {clear:.1f} mm off the ground." +
                        ("" if clear >= MIN_GROUND else f" That is under {MIN_GROUND:g} mm, so it may drag. Bigger wheels lift it.")))
        if part.get("kids_toy") and d["kind"] == "print-in-place":
            out.append(item("warn", "Kids' toy", "This is marked as a kids' toy but has printed-in-place wheels. Thin printed-in-place axles are the "
                                                  "first thing to snap in rough play; snap-on wheels are stronger."))
    # small parts, by name
    small = []
    if d["kind"] == "print-in-place":
        pts = np.vstack([repair.from_manifold(s)[0] for s in view])
        if checks.fits_cylinder(pts)["fits"]:
            small.append("the whole print fits")
        if checks.fits_cylinder(repair.from_manifold(view[1])[0])["fits"]:
            small.append("a wheel would fit on its own if its axle ever broke")
    else:
        for p in parts:
            pts = np.vstack([repair.from_manifold(s)[0] for s in p["solids"]])
            if checks.fits_cylinder(pts)["fits"]:
                small.append(f"the {p['name']} fits ({p['qty']} of them)" if p["qty"] > 1 else f"the {p['name']} fits")
    if small:
        loose = d["kind"] != "print-in-place" or small[0].startswith("the whole")
        out.append(item("warn", "Small parts (choking hazard for under-3s)",
                        (f"Loose parts of this would fit completely inside {cyl}, the size used to judge choking hazards for children under 3. Not for under-3s as it is. {note}"
                         if loose else f"Nothing fits inside {cyl} as printed, but a part would if it broke off. {note}"), small))
    else:
        out.append(item("pass", "Small parts (choking hazard for under-3s)", f"No part fits inside {cyl}. {note}"))
    bed = resolved["printer"]["bed"]
    size = result["after"]["size"]
    too_big = any(size[k] > bed[k] + 1e-6 for k in range(3))
    fits_plate = result.get("fits_one_plate", True)
    if too_big:
        out.append(item("warn", "Fits the printer", f"At {' x '.join(f'{x:g}' for x in size)} mm it is too big for the {bed[0]:g} x {bed[1]:g} x {bed[2]:g} mm printer."))
    elif not fits_plate:
        out.append(item("warn", "Fits the printer", "Every piece fits the printer, but not all on one plate. Print the separate files a few at a time."))
    else:
        out.append(item("pass", "Fits the printer", f"It fits inside the {bed[0]:g} x {bed[1]:g} x {bed[2]:g} mm printer."))
    return out


def facts(part, d):
    tyre = {"smooth": "smooth", "grooved": "grooved", "lug": "tractor-lug"}[d["tread"]]
    if d["kind"] == "wheel-set":
        return (f"{d['count']} {tyre} wheels, {d['wheel_d']:g} mm across and {d['wheel_w']:g} mm wide, for a {d['axle_d']:g} mm snap-on axle"
                + (", each with a separate hubcap." if d["hubcap"] else "."))
    deck = d["deck"]
    start = f"A flat deck {deck[0]:g} x {deck[1]:g} mm, {deck[2]:g} mm thick, on {d['count']} {tyre} wheels {d['wheel_d']:g} mm across. "
    if d["kind"] == "print-in-place":
        return start + (f"The wheels are printed in place: each stands in a well in the deck on a {d['axle_d']:g} mm axle, with {d['clearance']:g} mm of air round it. "
                        f"It prints deck downwards and is turned over to roll, {d['ground_clearance']:.1f} mm off the ground.")
    axles = "1 separate" if len(d["axles_x"]) == 1 else f"{len(d['axles_x'])} separate"
    more = ""
    if d.get("slots"):
        more += f" The deck has {d['slots']} slots for the walls that stand on it."
    if d.get("hitch") == "socket":
        more += (f" A drawbar {d['hitch_dims']['bar_len']:g} mm long sticks out of the front, ending in a snap socket for a tow ball {d['hitch_dims']['ball_d']:g} mm across"
                 + (", with a leg under it so the trailer stands level on its own." if d.get("prop") else "."))
    elif d.get("hitch") == "ball":
        more += f" A separate tow ball, {d['hitch_dims']['ball_d']:g} mm across, pushes into a block under the back."
    return start + (f"The wheels snap on: {axles} {d['axle_d']:g} mm axle{'' if len(d['axles_x']) == 1 else 's'}, {d['length']:.0f} mm long, "
                    f"turn{'s' if len(d['axles_x']) == 1 else ''} in blocks under the deck, "
                    f"and a wheel pushes onto each end. Turned over to roll it stands {d['ground_clearance']:.1f} mm off the ground.{more}")


def parts_text(project, result) -> str:
    d = result["dims"]
    out = [f"Articulator parts list - project '{project}'", f"Made: {time.strftime('%Y-%m-%d %H:%M')}", "",
           f"{'Qty':<5}{'Part':<12}{'File':<30}Size in mm"]
    for p in result["parts"]:
        out.append(f"{p['qty']:<5}{p['name']:<12}{p['file']:<30}{' x '.join(f'{x:g}' for x in p['size'])}")
    out += ["", f"Everything, the right number of each, on one plate: {result['outputs']['all_parts'].name}" if result["outputs"].get("all_parts") else ""]
    if d["kind"] == "snap-on":
        out += ["", "How to put it together",
                "1. Turn the chassis over so its blocks point up.",
                f"2. Push each axle through a pair of blocks. It should slide and turn freely.",
                "3. Push a wheel onto each end of each axle, hubcap recess facing outwards, with the flat in the wheel's hole lined up with the flat on the axle.",
                "   Push until the axle's split tip springs open inside the recess with a click.",
                ("4. Push a hubcap into each wheel's recess." if d["hubcap"] else ""),
                ("5. Push the tow ball's peg into the block under the back of the chassis, ball upwards as the truck stands, until it clicks."
                 if d.get("hitch") == "ball" else ""),
                "", "Push straight. If a wheel will not go on, warm the wheel in warm water (about 40-50 C) and try again. Never force it.", ""]
    return "\n".join(line for line in out if line is not None)


def card_text(project, result, resolved, calibrated: bool) -> str:
    d = result["dims"]
    printer = resolved["printer"]
    warns, _ = checks.summary(result["checklist"])
    out = [f"PRINT SETTINGS CARD - {project}", f"Made: {time.strftime('%Y-%m-%d %H:%M')}", "", "What to print"]
    if result["outputs"].get("all_parts") and len(result["parts"]) > 1:
        out.append(f"  {result['outputs']['all_parts'].name}   (every piece, the right number of each, on one plate)")
        out.append(f"  or the separate files listed in {result['outputs']['parts_list'].name}")
    else:
        out.append(f"  {result['outputs']['print'].name}")
    out += ["", "Slicer settings", "  Layer height    0.2 mm or finer."]
    if d["kind"] == "print-in-place":
        out += ["  Orientation     As the file loads: deck downwards, wheels standing up. Do not turn it. Turn the finished print over to roll it.",
                "  Supports        None at all. Supports inside the wheel wells would lock the wheels solid."]
    elif d["kind"] == "snap-on":
        out += ["  Orientation     As the files load: chassis deck downwards, axles lying on their flat side, wheels lying flat with the recess up.",
                "  Supports        None."]
    else:
        out += ["  Orientation     As the file loads: wheels lying flat with the recess up.", "  Supports        None."]
    out += [f"  Plastic         {printer['material']} (from the recipe).", f"  Nozzle          {printer['nozzle']:g} mm (from the recipe)."]
    if d["kind"] != "wheel-set":
        source = "your printer's number, from the wheel test strip" if calibrated else "the book number - print the wheel test strip to find yours"
        out.append(f"  Axle air gap    {d['clearance']:g} mm ({source}).")
    if d["kind"] == "print-in-place":
        out += ["", "The first time you roll it", "  Let it cool fully, turn it over, and flick each wheel round with a finger to break it free.",
                "", "If the wheels come out fused", "  Lower the flow (extrusion multiplier) by 2 to 5 percent and print again.",
                "  If they still fuse, give the axles a bigger air gap in Articulator."]
    elif d["kind"] == "snap-on":
        out += ["", "If a wheel will not push onto its axle", "  Lower the flow (extrusion multiplier) by 2 to 5 percent and print the wheels again.",
                "  Never force it: that snaps the axle's tip."]
    out += ["", f"Checks: {checks._plural(warns, 'warning')}." + (" Read them in the checks file next to this card before printing." if warns else " Nothing flagged."), ""]
    return "\n".join(out)


def build(resolved, part, folder, progress=lambda m: None, write_files=True) -> dict:
    """Build a chassis or a wheel set. Returns a result the page and the command line understand."""
    if part["type"] == "wheel_set":
        view, parts, dims, notes = build_wheel_set(part, resolved, progress)
        title = "Wheel set"
    else:
        view, parts, dims, notes = build_chassis(part, resolved, progress)
        title = part.get("title") or "Truck chassis"
    in_kit = bool(part.get("kit"))
    if in_kit:
        notes = ["This part belongs to the kit. To change it, change the kit's sizes at the top."] + notes
    bed = resolved["printer"]["bed"]
    placed, owner, fits = plate(parts, bed)
    one_print = dims["kind"] == "print-in-place"
    shown = view if view is not None else placed
    for p in parts:
        boxes = np.array([s.bounding_box() for s in p["solids"]])
        p["size"] = [round(float(x), 1) for x in boxes[:, 3:].max(axis=0) - boxes[:, :3].min(axis=0)]
    v, f, piece = joints.merged(shown)
    boxes = np.array([s.bounding_box() for s in shown])
    lo, hi = boxes[:, :3].min(axis=0), boxes[:, 3:].max(axis=0)
    v = v - np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    centres = [[round(float(x), 2) for x in (b[:3] + b[3:]) / 2 - np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])] for b in boxes]
    result = {
        "kind": "part", "title": title, "part": part, "dims": dims, "notes": notes, "facts": facts(part, dims),
        "fields": [] if in_kit else fields(part, resolved), "flip": dims["kind"] != "wheel-set", "kit": in_kit, "count": 1,
        "raw_solids": view or [],                             # everything in place, the floor upside down as it prints
        "prints": [{"id": p["file"][:-4], "solids": p["solids"], "qty": p["qty"]} for p in parts],
        "jointed": {"verts": v, "faces": f, "owner": piece, "pieces": len(shown),
                    "piece_part": [0] * len(shown) if one_print else list(range(len(shown))), "part_centres": [centres[0]] if one_print else centres},
        "after": {"size": [round(float(x), 1) for x in hi - lo], "watertight": True,
                  "volume_cm3": round(sum(s.volume() for s in shown) / 1000, 1), "triangles": int(len(f))},
        "fits_one_plate": fits,
        "parts": [{"n": n + 1, "name": p["name"], "qty": p["qty"], "file": p["file"], "size": p["size"]} for n, p in enumerate(parts)],
    }
    # which filament each piece prints in
    body = int(part.get("color") or 1)
    wheel = int(part.get("wheel_color") or body)
    cap = int(part.get("hubcap_color") or wheel)
    by_name = {"wheel": wheel, "hubcap": cap}
    if one_print:
        result["prints"][0]["colored"] = [(body, view[0])] + [(wheel, w) for w in view[1:]]
        result["raw_colored"] = list(result["prints"][0]["colored"])
    else:
        for item, p in zip(result["prints"], parts):
            item["colored"] = [(by_name.get(p["name"], body), s) for s in p["solids"]]
        if view is not None:
            n_axles, n_wheels = len(dims["axles_x"]), dims["count"]
            order = [body] + [body] * n_axles + [wheel] * n_wheels + ([cap] * n_wheels if dims["hubcap"] else [])
            order += [body] * (len(view) - len(order))        # the tow ball, if there is one
            result["raw_colored"] = list(zip(order, view))
        else:
            result["raw_colored"] = []
    result["slots"] = sorted({s_ for item in result["prints"] for s_, _ in item["colored"]})
    progress("Running the checks…")
    result["checklist"] = part_checks(result, resolved, view if view is not None else placed, parts)
    result["outputs"] = {"print": None, "files": [], "all_parts": None, "parts_list": None, "step": None, "card": None, "checks_file": None,
                         "folder": folder / "output"}
    if write_files:
        import trimesh
        progress("Saving the files…")
        out = folder / "output"
        out.mkdir(parents=True, exist_ok=True)
        for old in list(out.glob(f"{part['id']}*.stl")) + list(out.glob(f"{part['id']}*.step")) + [out / f"{part['id']}_parts_list.txt"]:
            old.unlink(missing_ok=True)
        for p in parts:
            pv, pf, _ = joints.merged(p["solids"])
            pv = pv - np.array([0, 0, pv[:, 2].min()])
            trimesh.Trimesh(pv, pf, process=False).export(out / p["file"])
            cad.save_step(p["cad"], out / p["file"].replace(".stl", ".step"))
            result["outputs"]["files"].append(out / p["file"])
        result["outputs"]["print"] = result["outputs"]["files"][0]
        result["outputs"]["step"] = out / parts[0]["file"].replace(".stl", ".step")
        if len(parts) > 1 or parts[0]["qty"] > 1:
            av, af, _ = joints.merged(placed)
            result["outputs"]["all_parts"] = out / f"{part['id']}_all_parts.stl"
            trimesh.Trimesh(av, af, process=False).export(result["outputs"]["all_parts"])
            result["outputs"]["parts_list"] = out / f"{part['id']}_parts_list.txt"
            result["outputs"]["parts_list"].write_text(parts_text(resolved["project"], result), encoding="utf-8")
            result["outputs"]["print"] = result["outputs"]["all_parts"] if fits else result["outputs"]["files"][0]
        mine = calibrate.saved().get("axle")
        calibrated = mine is not None and abs(mine - resolved["calibration"]["axle"]) < 1e-9
        result["outputs"]["checks_file"] = out / f"{part['id']}_checks.txt"
        result["outputs"]["checks_file"].write_text(checks.checks_text(resolved["project"], result["checklist"]), encoding="utf-8")
        result["outputs"]["card"] = out / f"{part['id']}_print_settings.txt"
        result["outputs"]["card"].write_text(card_text(resolved["project"], result, resolved, calibrated), encoding="utf-8")
    return result
