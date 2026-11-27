"""The maker library, Batch 6: holders that fit real things (the plan: articulator-plan-makers.md).

Type the size of the thing (a phone, a bottle, a tealight, a can) and the holder is made to fit it, with your printer's
calibrated gap. A name or words can go on each.
"""
from __future__ import annotations

import math

import manifold3d
import numpy as np

from . import makers, text2d
from .makers import CS, CHECK, CHOICE, FONT, MM, SLOT, TEXT, F, Made, centred, extrude, rounded_rect, size_of, union

GROUP = "Holders"
ROUND = manifold3d.JoinType.Round
M = manifold3d.Manifold


def fit_gap(extra):
    from . import calibrate
    return float(calibrate.current().get("fit", 0.15)) + extra


def words_on(text, font, w, h, biggest):
    """Words fitted in a w x h mm area centred on 0, 0."""
    from .gifts import fit_inside, line_count
    cs = makers.stacked(text, font, 20.0, 2.4) if str(text).strip() else CS()
    if cs.is_empty():
        return cs
    return fit_inside(cs, CS.square((w, h), True), (0, 0, w, h), 0.5, biggest, line_count(text))


def wrap_on_cylinder(flat, radius, z_mid, depth=0.8):
    """Raised words wrapped round a cylinder of `radius` (the words face outwards along -y, centred at z_mid)."""
    if flat.is_empty():
        return M()
    solid = extrude(flat, depth + 0.4).rotate((90, 0, 0)).translate((0, -radius + 0.4, z_mid))
    solid = solid.refine_to_length(1.0)

    def bend(v):
        v = np.asarray(v)
        x, y, z = v[:, 0], v[:, 1], v[:, 2]
        r = -y
        t = x / radius
        return np.column_stack([r * np.sin(t), -r * np.cos(t), z])
    return solid.warp_batch(bend)


# ----------------------------------------------------------------------------
# Phone stand
# ----------------------------------------------------------------------------
def phone_stand(s, output):
    made = Made()
    t_phone, angle, W = s["phone_t"], s["angle"], s["width"]
    gap = 1.0                                                    # a phone in a case drops in loosely
    slot = t_phone + gap
    depth = s["depth"]
    a = math.radians(angle)
    lip_h, base_t = s["lip"], 4.0
    # the side profile (x front to back, y up): a base, a front lip, and a back rest leaning back at the angle
    back_h = s["back_h"]
    bx0 = 8 + slot                                               # where the back rest starts, behind the slot
    pts = [(0, 0), (depth, 0), (depth, base_t), (bx0 + 6 + back_h * math.tan(a), back_h), (bx0 + back_h * math.tan(a), back_h),
           (bx0, base_t + 2), (8, base_t + 2), (8, base_t + lip_h), (0, base_t + lip_h)]
    profile = makers.poly(pts).offset(-1.2, ROUND).offset(1.2, ROUND, circular_segments=24)
    stand = extrude(profile, W).rotate((90, 0, 0)).rotate((0, 0, 90))
    b = stand.bounding_box()
    stand = stand.translate((-(b[0] + b[3]) / 2, -b[1], -b[2]))
    if s["cable"]:
        hole = M.cylinder(base_t + 10, 6, 6, 32).translate((0, 8 + slot / 2, -1))
        # (the channel for the lead is 9 mm wide: narrow enough for its flat roof to bridge cleanly while it prints)
        stand = stand - hole - M.cube((9, 20, base_t + 3)).translate((-4.5, 8 + slot / 2, -1))
    made.add(s["slot"], stand, "stand")
    if s["text"].strip():
        cs = words_on(s["text"], s["font"], W * 0.8, lip_h * 0.7, lip_h * 0.6)
        if not cs.is_empty():
            made.add(s["text_slot"], extrude(cs, 0.8).rotate((90, 0, 0)).translate((0, 0, base_t / 2 + lip_h / 2)), "name")
    made.notes.append(f"Fits a phone (with its case) up to {t_phone:g} mm thick, leaning back {angle:g} degrees. It prints standing up, the way it's used, with no supports.")
    return made


# ----------------------------------------------------------------------------
# Plant pot (with a saucer)
# ----------------------------------------------------------------------------
POT_SHAPES = {"round": "Round", "hexagon": "Hexagon", "faceted": "Faceted", "square": "Rounded square", "wavy": "Wavy"}


def pot_section(kind, d, n_facets=10):
    if kind == "hexagon":
        return CS.circle(d / 2, 6)
    if kind == "faceted":
        return CS.circle(d / 2, n_facets)
    if kind == "square":
        return rounded_rect(d, d, d * 0.18)
    if kind == "wavy":
        pts = [((d / 2) * (1 + 0.05 * math.sin(10 * t)) * math.cos(t), (d / 2) * (1 + 0.05 * math.sin(10 * t)) * math.sin(t))
               for t in np.linspace(0, 2 * math.pi, 240, endpoint=False)]
        return makers.poly(pts)
    return CS.circle(d / 2, 128)


def plant_pot(s, output):
    made = Made()
    top_d, H, wall, floor = s["top_d"], s["height"], s["wall"], s["floor"]
    taper = s["bottom_pct"] / 100
    sec = pot_section(s["shape"], top_d)
    outer = sec.scale((taper, taper)).extrude(H, n_divisions=8, twist_degrees=float(s["twist"]), scale_top=(1 / taper, 1 / taper))
    inner_sec = sec.offset(-wall, ROUND)
    inner = inner_sec.scale((taper, taper)).extrude(H, n_divisions=8, twist_degrees=float(s["twist"]), scale_top=(1 / taper, 1 / taper)).translate((0, 0, floor))
    pot = makers.round_top_auto(outer - inner, min(0.8, wall * 0.35))
    if s["drain"]:
        pot = pot - M.cylinder(floor + 2, s["drain_d"] / 2, s["drain_d"] / 2, 32).translate((0, 0, -1))
        foot = M.cube((top_d, 3, 1.6), True).translate((0, 0, 0.8))
        pot = pot - (foot + foot.rotate((0, 0, 90)))          # little channels underneath so water can run out
    made.add(s["slot"], pot, "pot")
    if s["saucer"]:
        bd = top_d * taper
        sd = bd + 2 * s["saucer_lip"] + 4
        saucer = makers.round_top_auto(M.cylinder(8, sd / 2, sd / 2 + 2, 96) - M.cylinder(8, sd / 2 - 2, sd / 2, 96).translate((0, 0, 2)), 0.6)
        made.add(s["saucer_slot"], saucer.translate((top_d + sd / 2 + 8, 0, 0)), "saucer")
    if s["text"].strip():
        cs = words_on(s["text"], s["font"], top_d * 0.7, H * 0.3, s["letter_mm"])
        r_mid = (top_d / 2) * (taper + (1 - taper) * 0.5)
        if not cs.is_empty() and s["shape"] in ("round", "wavy") and abs(s["twist"]) < 1:
            made.add(s["text_slot"], wrap_on_cylinder(cs, r_mid - 0.2, H * 0.5), "name")
        elif not cs.is_empty():
            made.notes.append("Words go round the round and wavy pots without a twist.")
    made.notes.append("Tip: print it in vase mode for a quick, thin pot, or as it is for a strong one.")
    return made


# ----------------------------------------------------------------------------
# Tealight / candle holder
# ----------------------------------------------------------------------------
def candle_holder(s, output):
    made = Made()
    cd, ch = s["candle_d"], s["candle_h"]
    gap = 0.8
    D, H = cd + 2 * s["wall"] + 2 * gap, max(ch + s["floor"] + 4, s["height"])
    body = pot_section(s["shape"], D).extrude(H)
    body = body - M.cylinder(H, cd / 2 + gap, cd / 2 + gap, 96).translate((0, 0, s["floor"]))
    body = makers.round_top(body, pot_section(s["shape"], D) - CS.circle(cd / 2 + gap, 96), H, 0.7)
    if s["pattern"] != "none" and s["shape"] in ("round", "faceted", "hexagon"):
        n = int(s["holes"])
        for k in range(n):
            ang = 360 * k / n
            if s["pattern"] == "stars":
                cut = extrude(makers.star(H * 0.28, H * 0.28, 5, 0.5), D)
            elif s["pattern"] == "hearts":
                cut = extrude(makers.heart(H * 0.28, H * 0.25), D)
            else:
                cut = extrude(makers.circle(H * 0.18), D)
            cut = cut.rotate((-90, 0, 0)).translate((0, 0, H * 0.55)).rotate((0, 0, ang))
            body = body - cut
        made.notes.append("Light shines out through the cut-outs. Never leave a lit candle alone, and use metal-cupped tealights.")
    made.add(s["slot"], body, "holder")
    made.notes.append(f"Fits a candle {cd:g} mm across. Use heat-resistant filament (PETG or ASA) for anything that sits near a flame.")
    return made


# ----------------------------------------------------------------------------
# Soap dish with drainage slots
# ----------------------------------------------------------------------------
def soap_dish(s, output):
    made = Made()
    W, D, H = s["width"], s["depth"], s["height"]
    outer = rounded_rect(W, D, min(W, D) * 0.25)
    dish = extrude(outer, H) - extrude(outer.offset(-s["wall"], ROUND), H, 2.0)
    dish = makers.round_top(dish, outer - outer.offset(-s["wall"], ROUND), H, min(0.8, s["wall"] * 0.35))
    n = int((D - 2 * s["wall"]) // 6)
    ribs = union(*[CS.square((W - 2 * s["wall"] - 4, 2.0), True).translate((0, -D / 2 + s["wall"] + 3 + i * 6)) for i in range(n)])
    slots = union(*[CS.square((W - 2 * s["wall"] - 10, 2.5), True).translate((0, -D / 2 + s["wall"] + 6 + i * 6)) for i in range(n - 1)])
    dish = dish - extrude(slots, 3, -0.5) + extrude(ribs ^ outer.offset(-s["wall"], ROUND), 3.0, 2.0)
    made.add(s["slot"], dish, "soap dish")
    made.notes.append("Raised ribs keep the soap out of the water, which drains through the slots.")
    return made


# ----------------------------------------------------------------------------
# Bottle holder (a sleeve for a sanitizer or lotion bottle, with a loop to clip on a bag)
# ----------------------------------------------------------------------------
def bottle_holder(s, output):
    made = Made()
    bw, bd, bh = s["bottle_w"], s["bottle_d"], s["bottle_h"]
    gap = fit_gap(0.4)
    wall = s["wall"]
    inner = rounded_rect(bw + 2 * gap, bd + 2 * gap, min(bw, bd) * 0.45)
    outer = inner.offset(wall, ROUND)
    H = bh * s["cover"] / 100
    sleeve = makers.round_top(extrude(outer, H) - extrude(inner, H, wall), outer - inner, H, min(0.8, wall * 0.35))
    window = rounded_rect(bw * 0.55, H * 0.6, 4)
    sleeve = sleeve - extrude(window, bd + 20, 0).rotate((90, 0, 0)).translate((0, bd + 10, H * 0.55)) if s["window"] else sleeve
    ring_r, ring_t = 6, 3.0
    inside_back = bd / 2 + gap                                 # the inside face of the back wall: the loop starts there and sticks out the back
    loop = (M.cylinder(ring_t, ring_r + 3, ring_r + 3, 48) - M.cylinder(ring_t + 2, ring_r, ring_r, 48).translate((0, 0, -1))).rotate((90, 0, 0))
    loop = loop.translate((0, inside_back + ring_t, H + ring_r + 1)) +         M.cube((8, ring_t, ring_r + 3)).translate((-4, inside_back, H - 1))
    made.add(s["slot"], sleeve + loop, "holder")
    if s["text"].strip():
        cs = words_on(s["text"], s["font"], bw * 0.8, H * 0.25, s["letter_mm"])
        if not cs.is_empty():
            made.add(s["text_slot"], extrude(cs, 0.8).rotate((90, 0, 0)).translate((0, -(bd / 2 + gap + wall), H * 0.22)), "name")
    made.notes.append(f"Fits a bottle {bw:g} x {bd:g} mm with a {gap:.2f} mm gap; the loop clips onto a bag or keyring.")
    return made


# ----------------------------------------------------------------------------
# NFC tag holder (keyring or puck)
# ----------------------------------------------------------------------------
def nfc_holder(s, output):
    made = Made()
    td, tt = s["tag_d"], s["tag_t"]
    D = td + 2 * s["rim"]
    t = s["thick"]
    shape = makers.circle(D) if s["shape"] == "circle" else makers.heart(D * 1.15, D * 1.05) if s["shape"] == "heart" else rounded_rect(D, D, D * 0.2)
    shape = makers.with_loop(shape, "top", 4.0) if s["loop"] else shape
    body = makers.soft_extrude(shape, t, 0.0, 0.5)
    # the tag hides inside: a pocket 0.6 mm under the top, so the print pauses and you drop it in
    pz = t - 0.6 - tt - 0.1
    body = body - extrude(makers.circle(td + 0.4), tt + 0.1, pz)
    made.add(s["slot"], body, "holder")
    if s["text"].strip():
        cs = words_on(s["text"], s["font"], D * 0.7, D * 0.4, s["letter_mm"])
        if not cs.is_empty():
            made.add(s["text_slot"], extrude(cs, 0.8, t), "words")
    made.notes.append(f"The tag goes inside: in your slicer, add a pause at {pz + tt + 0.1:.2f} mm, drop the tag in, and carry on. "
                      "Keep the plastic over the tag thin (0.6 mm) so phones can read it.")
    return made


# ----------------------------------------------------------------------------
# Can or pint sleeve (koozie)
# ----------------------------------------------------------------------------
def can_sleeve(s, output):
    made = Made()
    cd, H = s["can_d"], s["height"]
    gap = fit_gap(0.4)
    wall = s["wall"]
    r_in = cd / 2 + gap
    body = pot_section(s["shape"], 2 * (r_in + wall)).extrude(H) - M.cylinder(H, r_in, r_in, 128).translate((0, 0, s["floor"]))
    body = makers.round_top(body, pot_section(s["shape"], 2 * (r_in + wall)) - CS.circle(r_in, 128), H, min(0.8, wall * 0.35))
    made.add(s["slot"], body, "sleeve")
    if s["text"].strip():
        cs = words_on(s["text"], s["font"], math.pi * r_in * 0.6, H * 0.4, s["letter_mm"])
        if not cs.is_empty() and s["shape"] == "round":
            made.add(s["text_slot"], wrap_on_cylinder(cs, r_in + wall - 0.2, H * 0.5), "name")
    made.notes.append(f"Fits a can or glass {cd:g} mm across with a {gap:.2f} mm gap.")
    return made


TEMPLATES = {
    "phone_stand": {
        "title": "Phone stand", "group": GROUP, "outputs": ["3d"], "build": phone_stand,
        "about": "A stand that holds your phone (in its case) at the angle you choose, with a name on the front and a gap for the charging cable.",
        "fields": [MM("phone_t", "Phone thickness (with its case)", 12, 6, 30, step=0.5), F("angle", "Lean back (degrees)", "number", 20, min=5, max=45, step=1),
                   MM("width", "Width", 70, 30, 200), MM("depth", "Depth", 80, 50, 160), MM("back_h", "Back rest height", 60, 30, 150),
                   MM("lip", "Front lip height", 12, 6, 30), CHECK("cable", "A gap for the charging cable", True),
                   TEXT("Mia", label="Name on the front (optional)"), FONT("Fredoka Bold"), SLOT("slot", "Filament", 6), SLOT("text_slot", "Name colour", 1)]},
    "plant_pot": {
        "title": "Plant pot", "group": GROUP, "outputs": ["3d"], "build": plant_pot,
        "about": "A plant pot in a shape you like (round, hexagon, faceted, square, wavy, twisted), with a drainage hole and a saucer.",
        "fields": [CHOICE("shape", "Shape", "faceted", POT_SHAPES), MM("top_d", "Width at the top", 100, 30, 250), MM("height", "Height", 90, 20, 250),
                   F("bottom_pct", "Bottom width (% of the top)", "number", 80, min=50, max=100, step=5), F("twist", "Twist (degrees)", "number", 0, min=-180, max=180, step=15),
                   MM("wall", "Wall thickness", 2, 1.2, 5, step=0.1), MM("floor", "Floor thickness", 3, 1.6, 8, step=0.2),
                   CHECK("drain", "A drainage hole", True), MM("drain_d", "Drainage hole size", 12, 4, 30), CHECK("saucer", "A saucer", True),
                   MM("saucer_lip", "Saucer lip", 6, 2, 20), TEXT("", label="Name (optional, round and wavy pots)"), FONT("Pacifico"), MM("letter_mm", "Biggest letters", 16, 5, 50),
                   SLOT("slot", "Pot colour", 5), SLOT("saucer_slot", "Saucer colour", 5), SLOT("text_slot", "Name colour", 1)]},
    "candle_holder": {
        "title": "Candle holder", "group": GROUP, "outputs": ["3d"], "build": candle_holder,
        "about": "A holder for a tealight or candle (type its size), with star, heart or round cut-outs for the light to shine through.",
        "fields": [MM("candle_d", "Candle width", 38.5, 20, 100, step=0.5), MM("candle_h", "Candle height", 16, 5, 100), MM("height", "Holder height", 60, 20, 200),
                   CHOICE("shape", "Shape", "round", {"round": "Round", "faceted": "Faceted", "hexagon": "Hexagon"}),
                   CHOICE("pattern", "Cut-outs", "stars", {"stars": "Stars", "hearts": "Hearts", "dots": "Dots", "none": "None"}),
                   F("holes", "How many cut-outs", "number", 6, min=3, max=16, step=1), MM("wall", "Wall thickness", 2.4, 1.6, 6, step=0.2), MM("floor", "Floor thickness", 3, 1.6, 8, step=0.2),
                   SLOT("slot", "Filament", 4)]},
    "soap_dish": {
        "title": "Soap dish", "group": GROUP, "outputs": ["3d"], "build": soap_dish,
        "about": "A soap dish with raised ribs and drainage slots so the soap stays dry.",
        "fields": [MM("width", "Width", 110, 50, 200), MM("depth", "Depth", 80, 40, 160), MM("height", "Height", 15, 8, 40),
                   MM("wall", "Wall thickness", 2.4, 1.6, 6, step=0.2), SLOT("slot", "Filament", 6)]},
    "bottle_holder": {
        "title": "Bottle holder", "group": GROUP, "outputs": ["3d"], "build": bottle_holder,
        "about": "A holder for a hand sanitizer, lotion or lip balm bottle (type its size), with a loop to clip it to a bag and a name on it.",
        "fields": [MM("bottle_w", "Bottle width", 52, 15, 120), MM("bottle_d", "Bottle depth", 25, 10, 80), MM("bottle_h", "Bottle height", 95, 30, 220),
                   F("cover", "How far up it covers (%)", "number", 75, min=30, max=100, step=5), MM("wall", "Wall thickness", 1.8, 1.2, 4, step=0.1),
                   CHECK("window", "A window to see how much is left", True), TEXT("Mia", label="Name (optional)"), FONT("Pacifico"), MM("letter_mm", "Biggest letters", 10, 4, 30),
                   SLOT("slot", "Filament", 7), SLOT("text_slot", "Name colour", 1)]},
    "nfc_holder": {
        "title": "NFC tag holder", "group": GROUP, "outputs": ["3d"], "build": nfc_holder,
        "about": "A keyring or puck with an NFC tag hidden inside (pause the print to drop it in), with words on top. Tap it with a phone.",
        "fields": [MM("tag_d", "Tag width", 25, 10, 60, step=0.5), MM("tag_t", "Tag thickness", 0.6, 0.2, 3, step=0.1),
                   CHOICE("shape", "Shape", "circle", {"circle": "Circle", "rounded": "Rounded square", "heart": "Heart"}),
                   MM("rim", "Rim round the tag", 4, 2, 15), MM("thick", "Thickness", 4, 2.4, 10, step=0.2), CHECK("loop", "A keyring loop", True),
                   TEXT("Tap me", label="Words on top (optional)"), FONT("Fredoka Bold"), MM("letter_mm", "Biggest letters", 8, 3, 20),
                   SLOT("slot", "Filament", 1), SLOT("text_slot", "Words colour", 2)]},
    "can_sleeve": {
        "title": "Can and pint sleeve", "group": GROUP, "outputs": ["3d"], "build": can_sleeve,
        "about": "A sleeve for a can, a pint of ice cream or a glass (type how wide it is), with a name round it.",
        "fields": [MM("can_d", "Can or pint width", 66, 40, 120, step=0.5), MM("height", "Sleeve height", 90, 30, 200),
                   CHOICE("shape", "Outside", "round", {"round": "Round", "faceted": "Faceted", "hexagon": "Hexagon"}),
                   MM("wall", "Wall thickness", 2.4, 1.2, 8, step=0.2), MM("floor", "Floor thickness", 2, 1, 6, step=0.2),
                   TEXT("Mia", label="Name (optional, round sleeves)"), FONT("Pacifico"), MM("letter_mm", "Biggest letters", 18, 5, 50),
                   SLOT("slot", "Filament", 2), SLOT("text_slot", "Name colour", 1)]},
}


def _join_library():
    makers.TEMPLATES.update(TEMPLATES)
    if GROUP not in makers.GROUPS:
        at = makers.GROUPS.index("Laser only") if "Laser only" in makers.GROUPS else len(makers.GROUPS)
        makers.GROUPS.insert(at, GROUP)


_join_library()
