"""The maker library: fidgets and moving toys that print in one go (shown with the games and puzzles).

- Slider fidget: sliders trapped in tracks, printed already in place.
- Spinner ring: a ring with a band that spins, sized from your finger.
- Twist-through puzzle: a twisted bar that screws through a hole the same shape (it looks impossible).
- Chain: links that print already joined.

Every moving gap comes from your printer's calibrated print-in-place gap, and never scales with the size.
"""
from __future__ import annotations

import math

import manifold3d

from . import makers
from .makers import CS, CHECK, CHOICE, FONT, MM, SLOT, TEXT, F, Made, extrude, poly, union

GROUP = "Games and puzzles"
M = manifold3d.Manifold
ROUND = manifold3d.JoinType.Round
MITER = manifold3d.JoinType.Miter


def moving_gap(extra=0.15):
    """The room a print-in-place part needs to move: your calibrated hinge gap plus a little."""
    from . import calibrate
    return float(calibrate.current().get("hinge", 0.25)) + extra


def box(x0, x1, y0, y1, z0, z1):
    return M.cube((x1 - x0, y1 - y0, z1 - z0)).translate((x0, y0, z0))


# ----------------------------------------------------------------------------
# Slider fidget
# ----------------------------------------------------------------------------
def _track_profile(bottom_w, slot_w, floor, pocket_h, top):
    """The track's cross-section (y across, z up): a pocket with a 45 degree roof narrowing to the slot at the top."""
    roof = (bottom_w - slot_w) / 2
    z1 = floor + pocket_h
    return poly([(-bottom_w / 2, floor), (bottom_w / 2, floor), (bottom_w / 2, z1), (slot_w / 2, z1 + roof),
                 (slot_w / 2, top + 1), (-slot_w / 2, top + 1), (-slot_w / 2, z1 + roof), (-bottom_w / 2, z1)])


def _slider_profile(bottom_w, slot_w, floor, pocket_h, top, g, knob_w, knob_h):
    """The slider's cross-section: the track shape shrunk by the gap all round, and a knob on top whose underside
    slopes at 45 degrees so it prints without support."""
    inside = _track_profile(bottom_w, slot_w, floor, pocket_h, top).offset(-g, MITER)
    k0 = top + g                                         # the knob starts just above the frame's top
    inside = inside ^ CS.square((bottom_w * 2, k0 + 1)).translate((-bottom_w, 0))
    sw = slot_w - 2 * g
    spread = (knob_w - sw) / 2
    knob = poly([(-sw / 2, k0 - 0.5), (sw / 2, k0 - 0.5), (sw / 2, k0), (knob_w / 2, k0 + spread), (knob_w / 2, k0 + spread + knob_h),
                 (-knob_w / 2, k0 + spread + knob_h), (-knob_w / 2, k0 + spread), (-sw / 2, k0)])
    return union(inside, knob)


def slider_fidget(s, output):
    made = Made()
    g = moving_gap()
    n = int(s["tracks"])
    L, H = s["length"], s["height"]
    slot_w, pocket_w = 6.0, 12.0
    floor, pocket_h = 1.6, 3.0
    if floor + pocket_h + (pocket_w - slot_w) / 2 > H - 1.2:
        H = floor + pocket_h + (pocket_w - slot_w) / 2 + 1.2
        made.notes.append(f"The frame is {H:g} mm tall: the least that holds the sliders in.")
    pitch = pocket_w + 3.0
    text = makers.stacked(s["text"], s["font"], s["letter_mm"], 1.2) if s["text"].strip() else CS()
    strip = (s["letter_mm"] + 5) if not text.is_empty() else 0
    W = n * pitch + 3.0 + strip
    end = 3.0
    frame = makers.rounded_rect(L, W, 4).extrude(H).translate((L / 2, W / 2, 0))
    pocket_len = L - 2 * end
    slider_len = min(s["slider_len"], pocket_len - 6)
    sliders = []
    for k in range(n):
        yc = 1.5 + pitch / 2 + k * pitch
        track = _track_profile(pocket_w, slot_w, floor, pocket_h, H)
        cut = track.extrude(pocket_len).rotate((90, 0, 90)).translate((end, yc, 0))
        frame = frame - cut
        prof = _slider_profile(pocket_w, slot_w, floor, pocket_h, H, g, s["knob_w"], 4.0)
        start = end + g + (pocket_len - 2 * g - slider_len) * (0.15 + 0.7 * (k % 2))   # sliders start at different places
        sl = prof.extrude(slider_len).rotate((90, 0, 90)).translate((start, yc, 0))
        sliders.append(sl)
    made.add(s["frame_slot"], frame, "frame")
    for k, sl in enumerate(sliders):
        made.add(s["slider_slot"], sl, f"slider {k + 1}")
    if not text.is_empty():
        tb = text.bounds()
        text = text.translate((L / 2 - (tb[0] + tb[2]) / 2, W - strip / 2 - (tb[1] + tb[3]) / 2))
        made.add(s["text_slot"], extrude(text, 0.8, H), "words")
    made.notes.append(f"Prints in one go with the sliders already in their tracks (a {g:.2f} mm gap). "
                      "When it's cool, push each slider firmly end to end a few times to free it.")
    return made


# ----------------------------------------------------------------------------
# Spinner ring
# ----------------------------------------------------------------------------
RING_SIZES = {"14.9": "US 4 / UK H (14.9 mm)", "15.7": "US 5 / UK J (15.7 mm)", "16.5": "US 6 / UK L (16.5 mm)",
              "17.3": "US 7 / UK N (17.3 mm)", "18.1": "US 8 / UK P (18.1 mm)", "19.0": "US 9 / UK R (19.0 mm)",
              "19.8": "US 10 / UK T (19.8 mm)", "20.6": "US 11 / UK V (20.6 mm)", "21.4": "US 12 / UK Y (21.4 mm)",
              "22.2": "US 13 / UK Z+1 (22.2 mm)"}


def spinner_parts(inner_d, width, g):
    """The inner ring (with a V ridge round its outside) and the band that spins on it (with the matching V groove),
    as cross-sections to spin round the middle: x = distance from the centre, y = height."""
    ri = inner_d / 2
    t1, v = 1.2, 0.8                                     # the inner ring's wall, and how far the ridge sticks out
    band = 1.0                                           # the spinning band's thinnest part
    h = width
    z1 = h / 2 - v
    inner = poly([(ri, 0.3), (ri + 0.3, 0), (ri + t1 - 0.3, 0), (ri + t1, 0.3), (ri + t1, z1), (ri + t1 + v, h / 2),
                  (ri + t1, h - z1), (ri + t1, h - 0.3), (ri + t1 - 0.3, h), (ri + 0.3, h), (ri, h - 0.3)])
    outer_r = ri + t1 + v + g * 1.42 + band
    whole = poly([(ri + t1 + g, 0.25), (ri + t1 + g + 0.25, 0), (outer_r - 0.3, 0), (outer_r, 0.3), (outer_r, h - 0.3),
                  (outer_r - 0.3, h), (ri + t1 + g + 0.25, h), (ri + t1 + g, h - 0.25)])
    spinner = whole - inner.offset(g, MITER)
    return inner, spinner, outer_r


def spinner_ring(s, output):
    made = Made()
    g = moving_gap(0.1)
    d = float(s["size"]) + 0.2                           # a hair loose: printed holes come out a little small
    inner, band, outer_r = spinner_parts(d, s["width"], g)
    ring = M.revolve(inner, 128)
    spin = M.revolve(band, 128)
    if s["pattern"] == "ridges":
        n = max(12, int(2 * math.pi * outer_r / 2.6))
        notch = M.cube((0.9, 1.4, s["width"] + 2), True)
        cuts = [notch.translate((outer_r, 0, s["width"] / 2)).rotate((0, 0, 360 * k / n)) for k in range(n)]
        spin = spin - M.batch_boolean(cuts, manifold3d.OpType.Add)
    elif s["pattern"] == "dots":
        n = max(8, int(2 * math.pi * outer_r / 5))
        dot = M.sphere(0.9, 16)
        cuts = [dot.translate((outer_r + 0.35, 0, s["width"] / 2)).rotate((0, 0, 360 * k / n)) for k in range(n)]
        spin = spin - M.batch_boolean(cuts, manifold3d.OpType.Add)
    made.add(s["ring_slot"], ring, "ring")
    made.add(s["band_slot"], spin, "spinning band")
    made.notes.append(f"Prints flat in one go, with the band already on the ring ({g:.2f} mm gap). If the band is stuck "
                      "when it comes off the printer, hold the ring and twist the band firmly once. The ring is "
                      f"{(outer_r - d / 2):.1f} mm thick; check the size with a ring you already wear.")
    made.notes.append("Not for small children: a ring is small enough to swallow.")
    return made


# ----------------------------------------------------------------------------
# Twist-through puzzle
# ----------------------------------------------------------------------------
def _twist_shape(kind, size, text, font):
    if kind == "letter":
        letter = (text.strip() or "A")[0].upper()
        cs = makers.stacked(letter, font, size, 1.0)
        cs = makers.bolder(cs, 1.0)
        parts = cs.decompose()
        if len(parts) > 1:                               # i, j and the like: keep the biggest part
            cs = max(parts, key=lambda p: p.area())
    elif kind == "plus":
        a = size / 3
        cs = union(makers.rounded_rect(size, a, a * 0.3), makers.rounded_rect(a, size, a * 0.3))
    elif kind == "triangle":
        r = size / 2
        cs = poly([(r * math.cos(math.radians(90 + 120 * k)), r * math.sin(math.radians(90 + 120 * k))) for k in range(3)])
        cs = cs.offset(-2, ROUND).offset(2, ROUND)
    elif kind == "gear":
        r = size / 2
        pts = []
        for k in range(64):
            a = 2 * math.pi * k / 64
            rr = r if (k // 4) % 2 == 0 else r * 0.78
            pts.append((rr * math.cos(a), rr * math.sin(a)))
        cs = poly(pts).offset(-0.8, ROUND).offset(0.8, ROUND)
    else:
        cs = makers.picture(kind, size) if kind in makers.PICTURES else makers.star(size, size)
    b = cs.bounds()
    return cs.translate((-(b[0] + b[2]) / 2, -(b[1] + b[3]) / 2))


TWIST_SHAPES = {"star": "Star", "heart": "Heart", "plus": "Plus", "triangle": "Triangle", "gear": "Gear",
                "letter": "First letter of the name"}


def twist_through(s, output):
    made = Made()
    g = moving_gap(0.2)
    shape = _twist_shape(s["shape"], s["size"], s["text"], s["font"])
    if s["shape"] == "heart":
        shape = makers.heart(s["size"], s["size"])
        b = shape.bounds()
        shape = shape.translate((-(b[0] + b[2]) / 2, -(b[1] + b[3]) / 2))
    L, twist = s["length"], s["twist"]
    steps = max(24, int(L / 1.0))
    bar = shape.extrude(L, steps, twist)
    # the hole: the shape as it turns while passing through the plate's thickness, plus the gap
    t = s["plate_t"]
    turn = twist * t / L
    k = max(2, int(abs(turn) / 1.5) + 2)
    hole = union(*[shape.rotate(turn * i / (k - 1)) for i in range(k)]).offset(g, ROUND)
    b = hole.bounds()
    half = max(b[2] - b[0], b[3] - b[1]) / 2 + s["border"]
    plate = makers.rounded_rect(2 * half, 2 * half, 6) - hole
    made.add(s["bar_slot"], bar, "twisted bar")
    made.add(s["plate_slot"], extrude(plate, t).translate((half + s["size"] / 2 + 10, 0, 0)), "plate")
    made.notes.append("Print the bar standing up and the plate flat. Then screw the bar through the hole: it turns as it "
                      "goes, so it fits all the way. Show someone the bar sitting in the plate and ask how it got there.")
    return made


# ----------------------------------------------------------------------------
# Chain that prints already joined
# ----------------------------------------------------------------------------
def chain_links(n, b, L, W, g):
    """Links along x, alternating flat links (two low walls with raised bars at the ends) and upright links (a loop
    standing on its edge that passes under one flat link's end bar and over it again). Returns [(kind, solid)]."""
    z1, zt = b + g, 2 * b + g
    H = zt + g + b
    e = L / 2 - b / 2
    d = b
    wB = d + b / 2 + g
    pitch = L + b
    out = []
    for i in range(n):
        if i % 2 == 0:
            xa = (i // 2) * pitch
            w1 = box(xa - L / 2, xa + L / 2, W / 2 - b, W / 2, 0, zt)
            w2 = box(xa - L / 2, xa + L / 2, -W / 2, -W / 2 + b, 0, zt)
            e1 = box(xa + L / 2 - b, xa + L / 2, -W / 2 + b - 0.01, W / 2 - b + 0.01, z1, zt)
            e2 = box(xa - L / 2, xa - L / 2 + b, -W / 2 + b - 0.01, W / 2 - b + 0.01, z1, zt)
            out.append(("flat", M.batch_boolean([w1, w2, e1, e2], manifold3d.OpType.Add)))
        else:
            xb = (i // 2) * pitch + e + d
            x0, x1 = xb - wB - b, xb + wB + b
            parts = [box(x0, x1, -b / 2, b / 2, 0, b), box(x0, x1, -b / 2, b / 2, H - b, H),
                     box(x0, x0 + b, -b / 2, b / 2, 0, H), box(x1 - b, x1, -b / 2, b / 2, 0, H)]
            out.append(("upright", M.batch_boolean(parts, manifold3d.OpType.Add)))
    return out


def _soft_link(sol, plan, z_top, bottom=0.4, top=0.8):
    """A link with its outside softened: rounded corners in plan (`plan`, a rounded outline), a 45 degree chamfer round
    the bottom edge and a bevel round the top edge. Only material is taken away, so the gaps between links only grow."""
    top = min(top, z_top * 0.3)
    cap = M.hull(M.batch_boolean([plan.offset(-bottom, manifold3d.JoinType.Round).extrude(0.01),
                                  plan.extrude(z_top - top - bottom).translate((0, 0, bottom)),
                                  plan.offset(-top, manifold3d.JoinType.Round).extrude(0.01).translate((0, 0, z_top - 0.01))],
                                 manifold3d.OpType.Add))
    return sol ^ cap


def _soft_loop(sol, x0, x1, H, b, r):
    """An upright loop with its top corners rounded and its bottom corners chamfered at 45 degrees (no overhang)."""
    side = makers.poly([(x0 + b * 0.5, 0.0), (x1 - b * 0.5, 0.0), (x1, b * 0.5), (x1, H - r), (x1 - r, H), (x0 + r, H), (x0, H - r), (x0, b * 0.5)])
    side = union(side, makers.rounded_rect(x1 - x0, 2 * r + 0.01, r).translate(((x0 + x1) / 2, H - r)) ^ CS.square((x1 - x0, r), True).translate(((x0 + x1) / 2, H - r / 2)))
    slab = side.extrude(4 * b).translate((0, 0, -2 * b)).rotate((90, 0, 0))     # (x, z) drawing stood up, b deep across y
    return sol ^ slab


def chain(s, output):
    made = Made()
    g = moving_gap(0.15)
    b = s["bar"]
    L = max(s["link_len"], 4 * b + 3 * g + 1)
    W = max(s["link_w"], 3 * b + 2 * g + 1)
    n = int(s["links"])
    if n % 2 == 0:
        n += 1                                           # start and end with a flat link
    z1, zt = b + g, 2 * b + g
    H = zt + g + b
    e, pitch, wB = L / 2 - b / 2, L + b, b + b / 2 + g
    r_plan = min(b * 1.4, W / 2 - 0.01)                  # rounded ends on the flat links
    stripe = s.get("accent", "stripe") == "stripe"
    for i, (kind, sol) in enumerate(chain_links(n, b, L, W, g)):
        if kind == "flat":
            xa = (i // 2) * pitch
            plan = makers.rounded_rect(L, W, r_plan).translate((xa, 0))
            sol = _soft_link(sol, plan, zt)
            if stripe:                                   # the accent: a stripe along the top of each side rail, flush
                band = (plan - plan.offset(-b, manifold3d.JoinType.Round)) ^ CS.square((L - 2 * r_plan, W + 2), True).translate((xa, 0))
                band = band.offset(-0.7, manifold3d.JoinType.Round)
                if not band.is_empty():
                    acc = band.extrude(0.6 + 0.01).translate((0, 0, zt - 0.6))
                    sol = sol - acc
                    made.add(s["accent_slot"], acc ^ M.cube((1e4, 1e4, zt), False).translate((-5e3, -5e3, 0)), f"link {i + 1} accent")
            made.add(s["flat_slot"], sol, f"link {i + 1}")
        else:
            xb = (i // 2) * pitch + e + b
            sol = _soft_loop(sol, xb - wB - b, xb + wB + b, H, b, min(b * 0.9, 2.0))
            made.add(s["upright_slot"], sol, f"link {i + 1}")
    length = (n // 2) * (L + b) + L
    made.view = 0.35
    made.notes.append(f"{n} chunky links, {length:.0f} mm long, printed already joined ({g:.2f} mm gaps). When it's cool, bend "
                      "each joint a few times to free it. Use it as a desk fidget, on a key ring or a bag, or join the ends with "
                      "a split ring.")
    if stripe:
        made.notes.append(f"The stripe on each flat link is filament {s['accent_slot']}: a colour change near the top (or leave it "
                          "the same colour as the links).")
    return made


TEMPLATES = {
    "slider_fidget": {
        "title": "Slider fidget", "group": GROUP, "outputs": ["3d"], "build": slider_fidget,
        "about": "A fidget with sliders trapped in their tracks: printed in one go, already in place. A name can go along the top.",
        "fields": [F("tracks", "Sliders", "number", 3, min=1, max=6, step=1), MM("length", "Length", 80, 50, 160),
                   MM("height", "Height", 10, 8, 20), MM("slider_len", "Slider length", 16, 8, 40), MM("knob_w", "Knob width", 10, 7, 14),
                   TEXT("", label="Name (optional)"), FONT("Fredoka Bold"), MM("letter_mm", "Letter height", 8, 5, 16),
                   SLOT("frame_slot", "Frame colour", 1), SLOT("slider_slot", "Slider colour", 2), SLOT("text_slot", "Name colour", 3)]},
    "spinner_ring": {
        "title": "Spinner ring", "group": GROUP, "outputs": ["3d"], "build": spinner_ring,
        "about": "A fidget ring with a band that spins round it, printed in one go. Pick the ring size.",
        "fields": [CHOICE("size", "Ring size", "18.1", RING_SIZES), MM("width", "Band width", 8, 6, 14),
                   CHOICE("pattern", "Spinning band", "ridges", {"ridges": "Ridges (good grip)", "dots": "Dots", "smooth": "Smooth"}),
                   SLOT("ring_slot", "Ring colour", 1), SLOT("band_slot", "Band colour", 2)]},
    "twist_through": {
        "title": "Twist-through puzzle", "group": GROUP, "outputs": ["3d"], "build": twist_through,
        "about": "A twisted bar that screws through a hole the same shape. It looks impossible until you try it.",
        "fields": [CHOICE("shape", "Shape", "star", TWIST_SHAPES), TEXT("Mia", label="Name (for the letter shape)"), FONT("Luckiest Guy"),
                   MM("size", "Shape size", 30, 18, 60), MM("length", "Bar length", 70, 30, 150), F("twist", "How much it twists (degrees)", "number", 180, min=45, max=540, step=15),
                   MM("plate_t", "Plate thickness", 3, 2, 6, step=0.5), MM("border", "Plate border", 8, 4, 20),
                   SLOT("bar_slot", "Bar colour", 2), SLOT("plate_slot", "Plate colour", 1)]},
    "chain": {
        "title": "Chain", "group": GROUP, "outputs": ["3d"], "build": chain,
        "about": "A chain that prints with its links already joined: for keys, bags, a dog-tag or just to fiddle with.",
        "fields": [F("links", "Links", "number", 9, min=3, max=61, step=2), MM("bar", "Link thickness", 3.5, 2, 5, step=0.5),
                   MM("link_len", "Link length", 22, 14, 40), MM("link_w", "Link width", 16, 10, 30),
                   CHOICE("accent", "Accent", "stripe", {"stripe": "A coloured stripe along each flat link", "none": "None"}),
                   SLOT("flat_slot", "Flat links colour", 1), SLOT("upright_slot", "Upright links colour", 2),
                   SLOT("accent_slot", "Stripe colour", 3)]},
}


def _join_library():
    makers.TEMPLATES.update(TEMPLATES)
    if GROUP not in makers.GROUPS:
        at = makers.GROUPS.index("Laser only") if "Laser only" in makers.GROUPS else len(makers.GROUPS)
        makers.GROUPS.insert(at, GROUP)


_join_library()
