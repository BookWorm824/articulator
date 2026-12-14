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
PHONE_BACKS = {"plain": "A plain back rest", "picture": "A picture panel behind the phone"}
PANEL_T = 3.0              # the picture panel's thickness (mm)


def _lean(solid, angle_deg):
    """Stand a flat thing (lying face up, its top towards +y) up so its top leans back by angle_deg and its face looks
    forwards (towards -y) and a little up."""
    return solid.rotate((90.0 - angle_deg, 0.0, 0.0))


def phone_stand(s, output, folder=None, bed=None):
    from . import calibrate, puzzle
    from .marble import teardrop
    made = Made()
    t_phone, angle, W = s["phone_t"], s["angle"], s["width"]
    gap = 1.0                                                    # a phone in a case drops in loosely
    slot = t_phone + gap
    depth = s["depth"]
    a = math.radians(angle)
    lip_h, base_t = s["lip"], 4.0
    picture = s.get("back", "plain") == "picture"
    puck = bool(s.get("puck", False))
    fit = float(calibrate.current().get("fit", 0.15))
    # --- the picture panel (made first: it sets how wide the stand is)
    panel = None
    if picture:
        from .pictures import worked_out
        pa = worked_out(s, folder, made, s["pic_h"], s["colours"])
        outline, regions = pa["outline"], pa["regions"]
        if outline.is_empty():
            made.warnings.append("I couldn't find the picture's outline.")
            picture = False
        else:
            outline = CS.compose([CS([max(outline.to_polygons(), key=lambda q: abs(CS([q]).area()))])])
            ob = outline.bounds()
            shift = (-(ob[0] + ob[2]) / 2, -ob[1])
            outline = outline.translate(shift)
            regions = [r.translate(shift) for r in regions]
            pw, ph = ob[2] - ob[0], ob[3] - ob[1]
            foot = CS.square((pw, min(14.0, ph * 0.2)), True).translate((0, min(14.0, ph * 0.2) / 2)) ^ outline.offset(6.0, ROUND).offset(-6.0, ROUND)
            panel_cs = (outline + foot.hull()) if not foot.is_empty() else outline
            W = max(W, pw + 4.0)
            panel = (panel_cs, outline, regions, pa, ph)
    # the side profile (x front to back, y up): a base, a front lip, and a back rest leaning back at the angle
    back_h = s["back_h"]
    rest_t = 6.0
    if puck:
        need = s["puck_at"] + s["puck_d"] / 2 * math.sqrt(2) + 6.0          # the pocket's pointed top, and some above it
        if not picture:
            back_h = max(back_h, base_t + 2 + need * math.cos(a))
        rest_t = max(rest_t, s["puck_t"] + 2.4 - (PANEL_T if picture else 0.0))
    shove = PANEL_T * math.cos(a) if picture else 0.0
    bx0 = 8 + slot + shove                                       # where the back rest starts, behind the slot (and the panel)
    pts = [(0, 0), (depth, 0), (depth, base_t), (bx0 + rest_t + back_h * math.tan(a), back_h), (bx0 + back_h * math.tan(a), back_h),
           (bx0, base_t + 2), (8, base_t + 2), (8, base_t + lip_h), (0, base_t + lip_h)]
    if bx0 + rest_t + back_h * math.tan(a) > depth:
        made.warnings.append("The back rest leans out past the back of the base: make the stand deeper or lean it less.")
    profile = makers.poly(pts).offset(-1.2, ROUND).offset(1.2, ROUND, circular_segments=24)
    stand = extrude(profile, W).rotate((90, 0, 0)).rotate((0, 0, 90))
    b = stand.bounding_box()
    stand = stand.translate((-(b[0] + b[2 + 1]) / 2, -b[1], -b[2]))
    # the line the phone leans on: from the bottom of the back rest, up its front face
    lean = math.degrees(math.atan2(back_h * math.tan(a), back_h - base_t - 2))
    la = math.radians(lean)
    up = np.array([0.0, math.sin(la), math.cos(la)])
    out = np.array([0.0, -math.cos(la), math.sin(la)])
    p0 = np.array([0.0, bx0, base_t + 2])
    face0 = p0 + (PANEL_T * out if picture else 0.0)            # where the phone's back touches, at the bottom
    made.lean = (face0, up, out)                                # (for the tests: where the phone's back lies)
    if s["cable"]:
        hole = M.cylinder(base_t + 10, 6, 6, 32).translate((0, 8 + slot / 2, -1))
        # (the channel for the lead is 9 mm wide: narrow enough for its flat roof to bridge cleanly while it prints)
        stand = stand - hole - M.cube((9, 20, base_t + 3)).translate((-4.5, 8 + slot / 2, -1))
    pieces = []                                                 # (slot, solid, name) of the picture panel
    if panel is not None:
        panel_cs, outline, regions, pa, ph = panel
        slab = extrude(panel_cs, PANEL_T)
        inlays = []
        taken = CS()
        for c, reg in enumerate(regions[:6]):
            patch = puzzle._clean(reg ^ outline.offset(-0.4, ROUND)) - taken      # (each colour only where no other one is)
            if not patch.is_empty():
                inlays.append((c + 1, extrude(patch, 0.8, PANEL_T - 0.8)))
                taken = taken + patch
        if inlays:
            slab = slab - M.batch_boolean([i for _, i in inlays], manifold3d.OpType.Add)
        place = lambda sol: _lean(sol, lean).translate(tuple(p0))          # noqa: E731
        stand = stand + place(slab)
        pieces = [(c, place(i), f"picture colour {c}") for c, i in inlays]
        if ph * math.cos(la) + base_t > 200:
            made.notes.append("A tall picture panel: check it fits your printer standing up.")
    if puck:
        r = s["puck_d"] / 2 + fit
        pocket = extrude(teardrop(r), s["puck_t"] + 0.2 + 0.01, -(s["puck_t"] + 0.2))
        lead = M.cube((5.0, s["puck_at"] + 12.0, 60.0)).translate((-2.5, -(s["puck_at"] + 12.0), -59.0))
        at = face0 + s["puck_at"] * up
        place = lambda sol: _lean(sol, lean).translate(tuple(at))          # noqa: E731
        stand = stand - place(pocket) - place(lead)
        pieces = [(c, sol - place(pocket) - place(lead), n) for c, sol, n in pieces]
    if s.get("shelf", False):
        sw = s["shelf_w"]
        tray = makers.rounded_rect(sw, depth, 5.0)
        box = extrude(tray, 14.0) - extrude(tray.offset(-2.0, ROUND), 14.0, 2.0)
        box = box - M.cube((10.0, 6.0, 9.0)).translate((-5.0, depth / 2 - 3.0, 7.0))     # a notch for a lead at the back
        box = makers.round_top_auto(box, 0.6)
        stand = stand + box.translate((W / 2 + sw / 2 - 1.0, depth / 2, 0.0))
        made.notes.append(f"A side shelf {sw:g} mm wide for earbuds, a watch or the charger plug, with a notch for a lead.")
    if picture:
        made.palette = list(panel[3]["palette"][:6]) + ["#EFE3D0"]
        stand_slot = len(made.palette)
        darkest = min(range(min(6, len(panel[3]["rgb"]))), key=lambda i: float(np.mean(panel[3]["rgb"][i])))
        text_slot = darkest + 1
    else:
        stand_slot, text_slot = s["slot"], s["text_slot"]
    made.add(stand_slot, stand, "stand")
    for c, sol, n in pieces:
        made.add(c, sol, n)
    if s["text"].strip():
        cs = words_on(s["text"], s["font"], W * 0.8, lip_h * 0.7, lip_h * 0.6)
        if not cs.is_empty():
            made.add(text_slot, extrude(cs, 0.8).rotate((90, 0, 0)).translate((0, 0, base_t / 2 + lip_h / 2)), "name")
    made.notes.append(f"Fits a phone (with its case) up to {t_phone:g} mm thick, leaning back {angle:g} degrees. It prints standing up, the way it's used, with no supports.")
    if picture:
        made.notes.append("The phone leans on the picture panel; the picture shows above and round it, in its own colours.")
    if puck:
        made.notes.append(f"A pocket for a round wireless charging puck {s['puck_d']:g} x {s['puck_t']:g} mm (measure yours), its middle "
                          f"{s['puck_at']:g} mm up from the phone's bottom edge, where most phones' charging coil is. The pocket's top "
                          "comes to a point so it prints without supports, and a slot takes the lead down and out the back.")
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
SLEEVE_LOOKS = {"plain": "Plain", "cooler": "A sports cooler (ribs, lid, tap and handles)", "jersey": "A sports jersey (name and number)",
                "model": "My model (from Tripo or Meshy), hollowed for the can: a hoodie, a character..."}


def _around(solid, deg):
    return solid.rotate((0, 0, deg))


def _ledge(out, z_bottom, height, width, r):
    """A block sticking out `out` mm from the wall of radius r (at the front, -y), its underside sloping up at 45 degrees
    so it prints standing up without supports."""
    prof = makers.poly([(0, z_bottom), (out, z_bottom + out), (out, z_bottom + height), (0, z_bottom + height)])
    blk = extrude(prof, width).rotate((90, 0, 0)).translate((0, width / 2, 0))        # profile in x (out) and z (up)
    return blk.rotate((0, 0, -90)).translate((0, -r + 0.6, 0))


def sleeve_look(s, r_in, r_out, H):
    """The decorations for a look: [(slot, solid, name)], each one outside the plain sleeve's wall."""
    look = s.get("look", "plain")
    acc, txt = s.get("accent_slot", 1), s["text_slot"]
    parts = []
    if look == "cooler":
        band = max(12.0, H * 0.17)
        lid = (M.cylinder(band - 1.2, r_out + 1.2, r_out + 1.2, 128).translate((0, 0, H - band + 1.2))
               + M.cylinder(1.2, r_out, r_out + 1.2, 128).translate((0, 0, H - band))) - M.cylinder(H, r_in, r_in, 128)   # (sloping underneath)
        lid = makers.round_top_auto(lid, 0.8)
        parts.append((acc, lid, "lid band"))
        foot = M.cylinder(5.0, r_out + 1.0, r_out + 1.0, 128) - M.cylinder(6, r_out - 0.4, r_out - 0.4, 128).translate((0, 0, -0.5))
        foot = foot - M.cylinder(1.0, r_out + 2, r_out + 2, 128).translate((0, 0, -0.01)) + M.cylinder(1.0, r_out, r_out + 1.0, 128)
        parts.append((acc, foot, "base rim"))
        tap = _ledge(8.0, H * 0.1 + 5.0, 11.0, 10.0, r_out) + _ledge(11.0, H * 0.1 + 13.0, 3.0, 4.0, r_out)
        parts.append((acc, tap, "tap"))
        for side in (-1, 1):
            lug = _ledge(6.0, H - band - 18.0, 14.0, 12.0, r_out)
            parts.append((acc, _around(lug, 90 * side), f"handle {('left', 'right')[side > 0]}"))
        name = s["text"].strip()
        if name:                                             # on the smooth band between the ribs and the lid
            nm = words_on(name, s["font"], math.pi * r_out * 0.55, 13.0, min(12.0, s["letter_mm"]))
            if not nm.is_empty():
                parts.append((txt, wrap_on_cylinder(nm, r_out - 0.2, H - band - 11.0, 0.8), "name"))
    elif look == "jersey":
        vee = makers.union(*[CS.batch_hull([CS.circle(2.0, 16).translate((sx * 12.0, 0)), CS.circle(2.0, 16).translate((0, -15.0))])
                             for sx in (-1, 1)])
        rim_ring = makers.poly([(r_out - 0.6, H - 4.6), (r_out + 1.0, H - 3.0), (r_out + 1.0, H), (r_out - 0.6, H)]).revolve(160, 360.0)
        collar = wrap_on_cylinder(vee, r_out - 0.2, H - 2.0, 1.0) + rim_ring          # (the neck band slopes underneath)
        parts.append((acc, collar, "collar"))
        for side in (-1, 1):
            tear = makers.poly([(10 * math.cos(a), 10 * math.sin(a)) for a in [math.radians(d) for d in range(-45, 226, 10)]] + [(0, -10 * math.sqrt(2))])
            tear = tear.rotate(90)                           # (its point ends up underneath, so the sleeve prints without supports)
            arm = extrude(tear, 12.0).rotate((0, 90, 0)).translate((r_out - 1.0, 0, H - 18.0))
            band = extrude(tear, 3.0).rotate((0, 90, 0)).translate((r_out + 7.5, 0, H - 18.0))
            arm = arm - band
            parts.append((s["slot"], _around(arm, 0 if side > 0 else 180), f"sleeve {side}"))
            parts.append((acc, _around(band, 0 if side > 0 else 180), f"sleeve stripe {side}"))
        number = str(s.get("number", "")).strip()
        name = s["text"].strip()
        back = CS()
        if number:
            num = makers.centred(text2d.text_shape(number, "Luckiest Guy", min(H * 0.38, 40.0)))
            nw, nh = size_of(num)
            k = min(1.0, (math.pi * r_out * 0.55) / max(nw, 1e-6))
            back = back + num.scale((k, k)).translate((0, -H * 0.08))
        if name:
            nm = words_on(name.upper(), "Luckiest Guy", math.pi * r_out * 0.6, H * 0.14, 12.0)
            back = back + nm.translate((0, H * 0.22))
        if not back.is_empty():
            parts.append((txt, _around(wrap_on_cylinder(back, r_out - 0.2, H * 0.5, 0.8), 180), "name and number"))
    return parts


def model_sleeve(s, made, folder, r_in, wall):
    """Your model, made wide enough to hold the can, with the can's hole cut down through it from the top."""
    from . import finishing, models
    try:
        solid = models.load(s["model"], folder)
    except ValueError as e:
        made.warnings.append(str(e))
        return made
    from .cutters import deepest
    # how much room the model has inside it a third of the way up: it is made big enough for the can to fit there with
    # its wall to spare, and the can's hole goes down through that spot
    b = solid.bounding_box()
    sl = solid.slice(b[2] + (b[5] - b[2]) * 0.35)
    if sl.is_empty():
        made.warnings.append("I couldn't find the middle of that model.")
        return made
    spot, room = deepest(sl, pitch=max(0.2, (b[3] - b[0]) / 300))
    k = max((r_in + wall + 1.0) / max(room, 1e-6), s["height"] / max(b[5] - b[2], 1e-6))   # (never shorter than the sleeve)
    solid = finishing.floored(solid.translate((-spot[0], -spot[1], 0)).scale((k, k, k)), 0.6)
    H = solid.bounding_box()[5]
    floor = s["floor"]
    bore = M.cylinder(H + 2, r_in, r_in, 128).translate((0, 0, floor))
    band = max(10.0, min(H, s["height"]) - floor)               # (only where the can is held: up to the sleeve's height)
    keep = M.cylinder(band, r_in + wall, r_in + wall, 128).translate((0, 0, floor))
    thin = (keep - solid).volume() / max(keep.volume(), 1e-6)
    if thin > 0.08:
        made.warnings.append("The model is too thin in places to go all the way round the can: a rounder model, or one with arms "
                             "close to its body, works best.")
    made.add(s["slot"], solid - bore, "sleeve")
    if H > 1.6 * s["height"]:
        made.notes.append(f"Your model comes out {H:.0f} mm tall to be wide enough for the can: a squatter, rounder model makes a "
                          "handier sleeve.")
    made.notes.append(f"Your model, {H:.0f} mm tall and made wide enough round the can, with the can's hole cut down through it. "
                      "It prints standing up; a model with parts sticking out may need supports where your slicer says.")
    return made


def can_sleeve(s, output, folder=None, bed=None):
    made = Made()
    cd, H = s["can_d"], s["height"]
    gap = fit_gap(0.4)
    wall = s["wall"]
    r_in = cd / 2 + gap
    look = s.get("look", "plain")
    if look == "model":
        return model_sleeve(s, made, folder, r_in, wall)
    if look != "plain":
        r_out = r_in + wall
        body = M.cylinder(H, r_out, r_out, 128) - M.cylinder(H, r_in, r_in, 128).translate((0, 0, s["floor"]))
        if look == "cooler":                                 # ribs round the middle, like a sideline cooler
            band = max(12.0, H * 0.17)
            z = H * 0.18
            while z < H - band - 22.0:
                ring = makers.poly([(r_out - 0.8, 1.2), (r_out + 1.0, -0.6), (r_out + 1.0, 3.0)]).revolve(128, 360.0)   # a V groove
                body = body - ring.translate((0, 0, z))
                z += 7.0
        body = makers.round_top(body, CS.circle(r_out, 128) - CS.circle(r_in, 128), H, min(0.8, wall * 0.35))
        made.add(s["slot"], body, "sleeve")
        solid = M.cylinder(H, r_out, r_out, 128)
        taken = solid
        for slot, part, name in sleeve_look(s, r_in, r_out, H):
            part = part - taken
            if part.is_empty():
                continue
            made.add(slot, part, name)
            taken = taken + part
        made.notes.append(f"Fits a can or glass {cd:g} mm across with a {gap:.2f} mm gap. It prints standing up; everything "
                          "that sticks out has a sloping underside, so no supports are needed.")
        made.palette = colors_for(look)
        return made
    body = pot_section(s["shape"], 2 * (r_in + wall)).extrude(H) - M.cylinder(H, r_in, r_in, 128).translate((0, 0, s["floor"]))
    body = makers.round_top(body, pot_section(s["shape"], 2 * (r_in + wall)) - CS.circle(r_in, 128), H, min(0.8, wall * 0.35))
    made.add(s["slot"], body, "sleeve")
    if s["text"].strip():
        cs = words_on(s["text"], s["font"], math.pi * r_in * 0.6, H * 0.4, s["letter_mm"])
        if not cs.is_empty() and s["shape"] == "round":
            made.add(s["text_slot"], wrap_on_cylinder(cs, r_in + wall - 0.2, H * 0.5) - M.cylinder(H, r_in + wall, r_in + wall, 128), "name")
    made.notes.append(f"Fits a can or glass {cd:g} mm across with a {gap:.2f} mm gap.")
    return made


def colors_for(look):
    """Starting colours for each look (filament slots 1-8)."""
    from . import colors
    base = list(colors.SLOT_COLORS)
    if look == "cooler":
        base[1], base[0], base[2] = "#F28C28", "#F7F4EE", "#2B2B2B"         # body orange, lid and tap white, name dark
    elif look == "jersey":
        base[1], base[0], base[2] = "#1F4E9C", "#F7F4EE", "#F2C230"         # body blue, collar and stripes white, name gold
    return base


TEMPLATES = {
    "phone_stand": {
        "title": "Phone stand", "group": GROUP, "outputs": ["3d"], "build": phone_stand, "needs_folder": True,
        "about": "A stand that holds your phone (in its case) at the angle you choose, with a name on the front and a gap for the "
                 "charging cable. Add a picture panel behind the phone, a pocket for a wireless charging puck, or a side shelf.",
        "fields": [MM("phone_t", "Phone thickness (with its case)", 12, 6, 30, step=0.5), F("angle", "Lean back (degrees)", "number", 20, min=5, max=45, step=1),
                   CHOICE("back", "Behind the phone", "plain", PHONE_BACKS),
                   makers.when(F("picture", "Picture for the panel", "picture", "sample:bear_colour"), back=["picture"]),
                   makers.when(MM("pic_h", "Picture height", 120, 60, 200), back=["picture"]),
                   makers.when(F("colours", "Colours in the picture", "number", 4, min=2, max=6, step=1), back=["picture"]),
                   MM("width", "Width", 70, 30, 200), MM("depth", "Depth", 80, 50, 160), MM("back_h", "Back rest height", 60, 30, 150),
                   MM("lip", "Front lip height", 12, 6, 30), CHECK("cable", "A gap for the charging cable", True),
                   CHECK("puck", "A pocket for a wireless charging puck", False),
                   makers.when(MM("puck_d", "Charging puck width", 56, 40, 110), puck=[True]),
                   makers.when(MM("puck_t", "Charging puck thickness", 6, 3, 15, step=0.5), puck=[True]),
                   makers.when(MM("puck_at", "Puck's middle, up from the phone's bottom edge", 70, 35, 120), puck=[True]),
                   CHECK("shelf", "A side shelf for earbuds, a watch or the charger plug", False),
                   makers.when(MM("shelf_w", "Shelf width", 55, 30, 120), shelf=[True]),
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
        "title": "Can and pint sleeve", "group": GROUP, "outputs": ["3d"], "build": can_sleeve, "needs_folder": True,
        "picture_style": __import__("app.chatgpt", fromlist=["STYLES"]).STYLES["sleeve_model"],
        "about": "A sleeve for a can, a pint of ice cream or a glass (type how wide it is), with a name round it. Plain, or "
                 "dressed as a sports cooler or a jersey with a name and number, or your own model (a hoodie, a character) hollowed for the can.",
        "fields": [CHOICE("look", "Look", "plain", SLEEVE_LOOKS),
                   MM("can_d", "Can or pint width", 66, 40, 120, step=0.5), MM("height", "Sleeve height", 90, 30, 200),
                   makers.when(CHOICE("shape", "Outside", "round", {"round": "Round", "faceted": "Faceted", "hexagon": "Hexagon"}), look=["plain"]),
                   makers.when(F("number", "Number on the back", "text", "10"), look=["jersey"]),
                   makers.when(F("picture", "A picture of it (ChatGPT draws it; Tripo or Meshy makes the model)", "picture", "sample:bear",
                                 subject="a cosy grey hoodie with the hood down, a front pocket and drawstrings"), look=["model"]),
                   makers.when(F("model", "Your model (from Tripo or Meshy)", "model", "sample:tower"), look=["model"]),
                   MM("wall", "Wall thickness", 2.4, 1.2, 8, step=0.2), MM("floor", "Floor thickness", 2, 1, 6, step=0.2),
                   TEXT("Mia", label="Name (optional, round sleeves)"), FONT("Pacifico"), MM("letter_mm", "Biggest letters", 18, 5, 50),
                   SLOT("slot", "Filament", 2), SLOT("text_slot", "Name colour", 1),
                   makers.when(SLOT("accent_slot", "Second colour (lid, collar, stripes)", 1), look=["cooler", "jersey"])]},
}


def _join_library():
    makers.TEMPLATES.update(TEMPLATES)
    if GROUP not in makers.GROUPS:
        at = makers.GROUPS.index("Laser only") if "Laser only" in makers.GROUPS else len(makers.GROUPS)
        makers.GROUPS.insert(at, GROUP)


_join_library()
