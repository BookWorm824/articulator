"""Calibration strip for push-together parts and door catches."""
from __future__ import annotations

from .ball_strip import Strip, label

KEYWORD = "fit_strip"
CALIBRATES = "fit"        # which saved number this strip finds:  calibration: fit
ALSO_CALIBRATES = ["catch"]   # ...and it carries the door-catch test as well:  calibration: catch

NOTE = """\
PUSH-FIT TEST STRIP. One small print, in two pieces, that finds two numbers. The first is the
air gap that makes a peg push snugly into a slot - the fit that will hold wall panels together.
The bar has five slots, each a different amount bigger than the peg, with the gap written behind
it; the short end of the key is the peg. The second number is how tall a door catch should be.
The bar's front edge has three notches, each with a small bump on a springy arm, and the long
end of the key slides into them: the bump clicks into a dip in the key the way a catch holds a
door shut. Print it once, try the key in everything, and tell Articulator which slot is snug
and which bump clicks without being a fight.
"""

# Every number the strip is built from.
DEFAULTS = {
    "gaps": (0.10, 0.15, 0.20, 0.25, 0.30),   # air gap around the peg in each slot, mm per side
    "catch_heights": (0.3, 0.5, 0.7),         # how far each catch bump sticks out, mm
    "thickness": 4.0,       # thickness of the bar and the key, mm (the same as a wall panel)
    "peg_w": 8.0,           # width of the peg, mm
    "peg_len": 5.0,         # length of the peg, mm (it goes through a 4 mm panel)
    "wall": 3.0,            # plastic left around each slot, mm
    "catch_gap": 0.2,       # air each side of the key's tongue in a catch notch, mm
    "notch_len": 10.0,      # how deep each catch notch goes into the bar, mm
    "arm_t": 1.2,           # thickness of the springy arm that carries the bump, mm
    "arm_len": 8.5,         # length of that arm, mm
    "relief_w": 1.0,        # width of the slot behind the arm that lets it bend, mm
    "bump_r": 1.2,          # roundness of the bump, mm
    "bump_at": 2.2,         # how far in from the front edge the bump sits, mm
    "dip": 0.8,             # depth of the dip in the key that the bump drops into, mm
    "handle": 12.0,         # size of the key's handle, mm
    "space": 6.0,           # air between the bar and the key on the bed, mm
    "text_size": 5.0,       # height of the numbers' font, mm
    "text_rise": 0.6,       # how far the numbers stand up from the bar, mm
    "font": "Arial",
}


def catch_label(height):
    return f"{height:.1f}"


def fit_strip(gaps=DEFAULTS["gaps"], catch_heights=DEFAULTS["catch_heights"], thickness=DEFAULTS["thickness"],
              peg_w=DEFAULTS["peg_w"], peg_len=DEFAULTS["peg_len"], wall=DEFAULTS["wall"], catch_gap=DEFAULTS["catch_gap"],
              notch_len=DEFAULTS["notch_len"], arm_t=DEFAULTS["arm_t"], arm_len=DEFAULTS["arm_len"],
              relief_w=DEFAULTS["relief_w"], bump_r=DEFAULTS["bump_r"], bump_at=DEFAULTS["bump_at"], dip=DEFAULTS["dip"],
              handle=DEFAULTS["handle"], space=DEFAULTS["space"], text_size=DEFAULTS["text_size"],
              text_rise=DEFAULTS["text_rise"], font=DEFAULTS["font"]) -> Strip:
    """Build the strip: the bar (slots, catch notches, numbers) and, in front of it, the key."""
    from build123d import Align, Box, Cylinder, FontStyle, Pos, Text, extrude
    gaps = [round(float(g), 3) for g in gaps]
    heights = [round(float(h), 3) for h in catch_heights]
    if not 2 <= len(gaps) <= 10 or not 1 <= len(heights) <= 6:
        raise ValueError("A fit strip needs 2 to 10 slots and 1 to 6 catch notches.")
    if max(heights) > dip + 1e-9:
        raise ValueError("The dip in the key must be at least as deep as the tallest catch bump.")
    if arm_len >= notch_len:
        raise ValueError("The springy arm must be shorter than its notch, so it stays joined to the bar at the back.")
    low = (Align.MIN, Align.MIN, Align.MIN)
    t = thickness
    through = (Align.CENTER, Align.CENTER, Align.MIN)
    slot_pitch = peg_w + 2 * max(gaps) + wall
    notch_w = peg_w + 2 * catch_gap
    gate_pitch = notch_w + arm_t + relief_w + wall
    text_band = text_size + 1.0
    depth = max(wall + t + 2 * max(gaps) + wall, notch_len + 1.0) + text_band      # front edge at y = 0
    slots_end = wall + slot_pitch * len(gaps)
    length = slots_end + gate_pitch * len(heights)
    bar = Box(length, depth, t, align=low)
    text_y = depth - text_band / 2
    slot_y = (depth - text_band) / 2
    slot_x = []
    for i, g in enumerate(gaps):                              # the slots: straight through, like a slot in a wall panel
        x = wall + i * slot_pitch + (slot_pitch - wall) / 2
        slot_x.append(x)
        bar = bar - Pos(x, slot_y, -1) * Box(peg_w + 2 * g, t + 2 * g, t + 2, align=through)
        letters = extrude(Text(label(g), font_size=text_size, font=font, font_style=FontStyle.BOLD), amount=text_rise + 0.1)
        bar = bar + Pos(x, text_y, t - 0.1) * letters
    gate_x = []
    for k, h in enumerate(heights):                           # the catch notches, cut into the front edge
        left = slots_end + k * gate_pitch + wall / 2
        right = left + notch_w
        gate_x.append((left + right) / 2)
        bar = bar - Pos(left, -1, -1) * Box(notch_w, notch_len + 1, t + 2, align=low)
        bar = bar - Pos(right + arm_t, -1, -1) * Box(relief_w, arm_len + 1, t + 2, align=low)      # frees the arm so it can bend
        bump = Pos(right + bump_r - h, bump_at, 0) * Cylinder(bump_r, t, align=through)
        bump = bump & (Pos(right - h - 1, bump_at - bump_r - 1, -1) * Box(h + 1 + 0.05, 2 * bump_r + 2, t + 2, align=low))
        bar = bar + bump
        letters = extrude(Text(catch_label(h), font_size=text_size, font=font, font_style=FontStyle.BOLD), amount=text_rise + 0.1)
        bar = bar + Pos((left + right) / 2 + (arm_t + relief_w) / 2, text_y, t - 0.1) * letters

    # the key: a handle, the short peg on one end (for the slots) and the long tongue on the other (for the catches)
    tongue_len = notch_len - 0.3
    key = Pos(-handle / 2, 0, 0) * Box(handle, handle, t, align=low)
    key = key + Pos(-peg_w / 2, handle, 0) * Box(peg_w, peg_len, t, align=low)
    tongue = Pos(-peg_w / 2, -tongue_len, 0) * Box(peg_w, tongue_len, t, align=low)
    for corner in (-1, 1):                                   # a sloped nose pushes the bump aside; a dip either side lets it drop in
        nose = Pos(corner * peg_w / 2, -tongue_len, -1) * (Box(1.6, 1.6, t + 2, align=through).rotate(_z_axis(), 45))
        tongue = tongue - nose
        tongue = tongue - Pos(corner * (peg_w / 2 + bump_r + 0.1 - dip), -bump_at, -1) * Cylinder(bump_r + 0.1, t + 2, align=through)
    key = key + tongue
    key_y = -space - handle - peg_len                         # in front of the bar, peg pointing at it
    key = Pos(length / 2, key_y, 0) * key
    dims = {
        "gaps": gaps, "labels": [label(g) for g in gaps], "catch_heights": heights, "catch_labels": [catch_label(h) for h in heights],
        "thickness": t, "peg_w": peg_w, "peg_len": peg_len, "slot_x": slot_x, "slot_y": slot_y, "gate_x": gate_x,
        "notch_w": notch_w, "notch_len": notch_len, "tongue_len": tongue_len, "catch_gap": catch_gap, "arm_t": arm_t, "arm_len": arm_len,
        "bump_at": bump_at, "dip": dip, "key_at": [length / 2, key_y], "handle": handle,
        "stretch": [round(150.0 * arm_t * h / arm_len ** 2, 1) for h in heights],        # rough bending of the arm, percent
        "length": round(length, 1), "width": round(depth + space + handle + peg_len + tongue_len, 1), "height": round(t + text_rise, 1),
    }
    return Strip(bar, [key], dims)


def _z_axis():
    from build123d import Axis
    return Axis.Z


def peg_in_slot(strip, i):
    """The key moved so its short peg stands in slot number i (0 = the tightest), the way it is tried by hand."""
    from build123d import Pos, Rot
    d = strip.dims
    key = Pos(-d["key_at"][0], -d["key_at"][1], 0) * strip.tabs[0]            # back to its own middle
    key = Rot(-90, 0, 0) * (Pos(0, -d["handle"], -d["thickness"] / 2) * key)   # stood on end, peg pointing down
    return Pos(d["slot_x"][i], d["slot_y"], d["thickness"] + 1.5) * key      # most of the way in: its shoulder is 1.5 mm above the bar


def tongue_in_notch(strip, k, pushed=None):
    """The key moved so its long tongue is slid into catch notch number k (0 = the lowest bump)."""
    from build123d import Pos, Rot
    d = strip.dims
    key = Rot(0, 0, 180) * (Pos(-d["key_at"][0], -d["key_at"][1], 0) * strip.tabs[0])      # turned round: tongue pointing at the bar
    depth = d["tongue_len"] if pushed is None else pushed
    return Pos(d["gate_x"][k], depth - d["tongue_len"], 0) * key


def instructions(dims, book=0.15):
    """Plain steps for using the strip, saved as a text file next to it."""
    first, last = dims["labels"][0], dims["labels"][-1]
    low, high = dims["catch_labels"][0], dims["catch_labels"][-1]
    return "\n".join([
        "PUSH-FIT TEST STRIP - how to use it",
        "",
        f"What it is: a bar {dims['length']:g} mm long with {len(dims['gaps'])} slots and {len(dims['catch_heights'])} notches, and a separate key.",
        f"All of it fits in {dims['length']:g} x {dims['width']:g} x {dims['height']:g} mm.",
        "",
        "1. Open fit_strip.stl in your slicer. Leave it lying flat exactly as it loads. Do not turn it.",
        "2. No supports. No brim. 0.2 mm layers. Your normal settings otherwise.",
        "3. Use the same plastic you will print walls and doors in.",
        "",
        "THE SLOTS (how snugly parts push together)",
        f"The number behind each slot is the air gap around the peg in mm, from {first} (tightest) to {last} (loosest).",
        "4. Stand the key on end and push its SHORT end down into each slot in turn.",
        "5. Pick the SMALLEST number where the peg goes in with a firm push and stays put when you turn the bar over.",
        "   - Smaller numbers than that: it will not go in, or needs force.",
        "   - Bigger numbers: it drops in and falls out.",
        "6. In Articulator press 'Calibrate my printer', choose Push-fits, and type that number in.",
        "",
        "THE NOTCHES (how tall a door catch should be)",
        f"The number behind each notch is how far its little bump sticks out in mm, from {low} (lowest) to {high} (tallest).",
        "7. Lay the key flat and slide its LONG end into each notch in the bar's front edge, until it stops.",
        "8. Pick the SMALLEST number where you feel a click and the key stays in when you shake the bar gently.",
        "   - Smaller numbers than that: no click, the key slides straight out.",
        "   - Bigger numbers: it is a fight to push in, or the little arm bends and stays bent.",
        "9. Type that number into the 'Door catch' box in the same place.",
        "",
        f"Until you type numbers in, Articulator uses the book values: {book:g} mm for the fit and a 0.5 mm catch.",
        "Print a new strip when you change printer, nozzle or brand of plastic.",
        "",
    ])


def self_test():
    """Build the whole strip and try the key in every slot and notch."""
    from build123d import Align, Box, Pos
    s = fit_strip()
    d = s.dims
    bar, key = s.bar, s.tabs[0]
    assert len(d["gaps"]) == 5 and [round(g, 2) for g in d["gaps"]] == [0.10, 0.15, 0.20, 0.25, 0.30]
    assert len(d["catch_heights"]) == 3
    for name, shape in (("bar", bar), ("key", key)):
        assert shape.is_valid and len(shape.solids()) == 1, f"the {name} is not one valid solid"
    assert bar.distance_to(key) >= 5.9, "the key must print apart from the bar"
    assert abs(bar.bounding_box().min.Z) < 1e-6 and abs(key.bounding_box().min.Z) < 1e-6, "both pieces must lie flat on the bed"
    for i, gap in enumerate(d["gaps"]):                       # the peg stands in each slot with exactly that slot's gap around it
        peg = peg_in_slot(s, i)
        hit = bar & peg
        assert hit is None or hit.volume < 1e-6, f"the peg does not fit slot {i + 1}"
        air = bar.distance_to(peg)
        assert abs(air - gap) < 0.02, f"slot {i + 1}: air gap is {air:.3f} mm, the label says {gap}"
    for k, h in enumerate(d["catch_heights"]):
        seated = tongue_in_notch(s, k)                        # pushed home: the bump sits in the key's dip
        hit = bar & seated
        assert hit is None or hit.volume < 1e-6, f"catch {k + 1}: the key cannot sit fully in the notch"
        part_way = tongue_in_notch(s, k, pushed=d["tongue_len"] - 2.5)      # being pulled out: the bump is in the way
        hit = bar & part_way
        assert hit is not None and hit.volume > 0.01, f"catch {k + 1}: nothing holds the key in"
        clear = d["notch_w"] - d["peg_w"] - h                 # room left beside the tongue at the bump
        assert clear < d["catch_gap"] * 2, "the bump must stick out further than the slack beside the tongue"
    assert max(d["stretch"]) < 2.5, "the catch arm would bend too far and crack"
    return (f"{len(d['gaps'])} slots {d['labels'][0]} to {d['labels'][-1]} mm, {len(d['catch_heights'])} catch bumps "
            f"{d['catch_labels'][0]} to {d['catch_labels'][-1]} mm, {d['length']:g} x {d['width']:g} x {d['height']:g} mm")
