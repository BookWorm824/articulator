"""Batch 12 (the plan: articulator-plan-makers.md): the "evil" box (a secret-code box), clickers and the spirit shaker.

- Secret code box: a tube that only opens when every ring is turned to the secret code. Each ring has one hidden
  notch; tabs on the inside part slide out through the notches only when they all line up. "Tricky" false notches
  let it move a little at wrong codes, to fool you.
- Clicker: a keychain fidget that holds a mechanical keyboard switch (the common "MX" kind, bought in packs), with a
  printed keycap showing a letter, a word or a little picture.
- Spirit shaker: a hand-held cheer shaker with your words on the front; beads print loose inside their own little
  rooms, held in by a floor ring smaller than the bead.

Moving parts use your printer's calibrated hinge gap (see the hinges test strip), which never grows with the size.
"""
from __future__ import annotations

import math
import random

import manifold3d
import numpy as np

from . import makers
from .makers import CHECK, CHOICE, CS, FONT, MM, SLOT, TEXT, F, Made, extrude, union, when

M = manifold3d.Manifold
ROUND = manifold3d.JoinType.Round
GAMES = "Games and puzzles"


def moving_gap():
    from .fidgets import moving_gap as mg
    return mg()


def push_fit():
    from . import calibrate
    return float(calibrate.current().get("fit", 0.15))


def prism(profile, width, angle_deg=0.0, z=0.0):
    """A flat (radius, height) profile made `width` mm thick across, standing at angle_deg round the z axis."""
    solid = profile.extrude(width).transform(np.array([[1, 0, 0, 0], [0, 0, -1, width / 2], [0, 1, 0, z]], float))
    return solid.rotate((0, 0, angle_deg))


# ----------------------------------------------------------------------------
# Secret code box (the "evil" box)
# ----------------------------------------------------------------------------
SYMBOLS = {"digits": "0123456789", "letters": "ABCDEFGHIJKLMNOPQRSTUVWXYZ"}


def code_of(s):
    chars = SYMBOLS[s["symbols"]]
    code = "".join(c for c in str(s["code"]).upper() if not c.isspace())
    bad = sorted({c for c in code if c not in chars})
    return code, chars, bad


def code_box_sizes(s, n):
    g = moving_gap()
    N = len(SYMBOLS[s["symbols"]])
    d = {"g": g, "N": N, "n": n}
    d["Rci"] = s["inside_d"] / 2
    d["Rc"] = d["Rci"] + 1.6                  # the inside part's outer wall
    d["Rsi"] = d["Rc"] + g                    # the sleeve it slides in
    d["Rso"] = d["Rsi"] + 1.6
    d["rb"] = d["Rso"] + g                    # the rings turn on the sleeve
    d["tip"] = d["Rso"] + 1.2                 # how far the tabs reach into the rings
    d["rg"] = d["tip"] + g
    d["th"] = 2 * (d["tip"] - d["Rc"]) + 1.6  # tab height: pointed top and bottom (45 degrees), so it prints without supports
    d["tw"] = 4.0                             # tab width
    d["vg"] = 1.5 * g                         # room above and below a tab in its groove
    d["w"] = max(12.0, d["th"] + 2 * d["vg"] + 3.2)
    d["s"] = 0.5                              # play between rings
    d["Ri"] = max(d["rg"] + 3.0, 5.2 / (2 * math.tan(math.pi / N)))      # rings' flat faces, wide enough for a symbol
    d["top"] = n * (d["w"] + d["s"])          # top of the sleeve; the cap sits on it
    d["cap"] = 4.0
    d["base"] = 4.0
    return d


def ring_centre(d, k):
    return k * (d["w"] + d["s"]) + d["w"] / 2


def tab_profile(d):
    Rc, tip, th = d["Rc"], d["tip"], d["th"]
    h = th / 2 - (tip - Rc)
    return makers.poly([(Rc - 0.6, -th / 2), (Rc, -th / 2), (tip, -h), (tip, h), (Rc, th / 2), (Rc - 0.6, th / 2)])


def code_ring(d, chars, true_char, font, tricky, seed):
    """One ring, as it prints (lying flat, z = 0 to its width). Symbol i faces angle 360*i/N; the notch sits under the
    secret symbol, so the ring lets the tabs out when that symbol is turned to the line."""
    N, w, Ri = d["N"], d["w"], d["Ri"]
    outer = CS.circle(Ri / math.cos(math.pi / N), N).rotate(180 / N)
    ring = extrude(outer - CS.circle(d["rb"], 128), w)
    zc = w / 2
    # the groove the tab runs round in, pointed top and bottom
    hb = d["th"] / 2 + d["vg"] - (d["rb"] - 0.5 - d["Rc"])
    ht = d["th"] / 2 + d["vg"] - (d["rg"] - d["Rc"])
    groove = makers.poly([(d["rb"] - 0.5, -hb), (d["rg"], -ht), (d["rg"], ht), (d["rb"] - 0.5, hb)]).translate((0, zc))
    ring = ring - groove.revolve(128)
    step = 360.0 / N
    i_true = chars.index(true_char)
    width = d["tw"] + 2 * d["g"]
    notch = M.cube((d["rg"] - d["rb"] + 1.0, width, w + 2)).translate((d["rb"] - 0.5, -width / 2, -1))
    ring = ring - notch.rotate((0, 0, i_true * step))
    if tricky:
        rng = random.Random(seed)
        options = [i for i in range(N) if min((i - i_true) % N, (i_true - i) % N) >= 2]
        rise = 1.0
        top = hb + rise
        gate = makers.poly([(-width / 2, 0), (width / 2, 0), (width / 2, top), (0, top + width / 2), (-width / 2, top)])
        gate = extrude(gate, d["rg"] - d["rb"] + 1.0).transform(np.array([[0, 0, 1, d["rb"] - 0.5], [1, 0, 0, 0], [0, 1, 0, zc]], float))
        for i in rng.sample(options, min(2, len(options))):
            ring = ring - gate.rotate((0, 0, i * step))
    # the symbols, inlaid 0.6 mm into each flat face, upright when the box stands on its base
    from .holders import words_on
    facet = 2 * Ri * math.tan(math.pi / N)
    inlays = []
    for i, ch in enumerate(chars):
        cs = words_on(ch, font, facet * 0.78, w * 0.72, w * 0.72)
        if cs.is_empty():
            continue
        a = math.radians(i * step)
        n_, t_ = np.array([math.cos(a), math.sin(a), 0]), np.array([-math.sin(a), math.cos(a), 0])
        mat = np.column_stack([t_, [0, 0, 1], n_, n_ * Ri + np.array([0, 0, zc])])
        inlays.append(extrude(cs, 0.7, -0.6).transform(mat))
    letters = M.batch_boolean(inlays, manifold3d.OpType.Add) if inlays else M()
    letters = letters ^ ring
    return ring - letters, letters


def code_box_parts(s, dial=None):
    """Every part placed as it goes together (the box standing on its base, the line at angle 0).
    dial: what each ring is turned to (the secret code if not given)."""
    code, chars, _ = code_of(s)
    n = len(code)
    d = code_box_sizes(s, n)
    dial = code if dial is None else dial
    g, top = d["g"], d["top"]
    Ri = d["Ri"]
    mark = M.cube((1.6, 1.4, 1.0)).translate((Ri - 0.8, -0.7, 0))            # the line to read the code along
    # the base: a flange with the sleeve standing on it, a slot up the sleeve for the tabs
    base = M.cylinder(d["base"], Ri, Ri, 128).translate((0, 0, -d["base"]))
    sleeve = M.cylinder(top, d["Rso"], d["Rso"], 128) - M.cylinder(top + 2, d["Rsi"], d["Rsi"], 128).translate((0, 0, -1))
    width = d["tw"] + 2 * g
    slot_from = ring_centre(d, 0) - d["th"] / 2 - g - 0.5
    sleeve = sleeve - M.cube((d["Rso"] - d["Rsi"] + 2, width, top)).translate((d["Rsi"] - 1, -width / 2, slot_from))
    base = (base + sleeve) - mark.scale((1, 1, d["base"] + 2)).translate((0, 0, -d["base"] - 1))
    # the inside part: a cup with the cap on top and a tab under each ring
    core = M.cylinder(top - 0.6 + d["cap"], d["Rc"], d["Rc"], 128).translate((0, 0, 0.6))
    core = core - M.cylinder(top - 0.6 + 0.01, d["Rci"], d["Rci"], 128).translate((0, 0, -0.01))
    core = core + M.cylinder(d["cap"], Ri, Ri, 128).translate((0, 0, top))
    tabs = [prism(tab_profile(d), d["tw"], 0.0, ring_centre(d, k)) for k in range(n)]
    core = core + M.batch_boolean(tabs, manifold3d.OpType.Add)
    core = core - mark.scale((1, 1, d["cap"] + 2)).translate((0, 0, top - 1))
    rings = []
    for k in range(n):
        ring, letters = code_ring(d, chars, code[k], s["font"], s["tricky"], int(s["seed"]) * 100 + k)
        turn = -360.0 * chars.index(dial[k]) / d["N"]
        z = ring_centre(d, k) - d["w"] / 2
        rings.append((ring.rotate((0, 0, turn)).translate((0, 0, z)), letters.rotate((0, 0, turn)).translate((0, 0, z))))
    return {"base": base, "core": core, "rings": rings, "d": d, "code": code}


def code_box(s, output):
    made = Made()
    code, chars, bad = code_of(s)
    if bad:
        made.warnings.append(f"The code can only use {'numbers' if s['symbols'] == 'digits' else 'letters A to Z'}: "
                             f"take out {' '.join(bad)}.")
        return made
    if not 3 <= len(code) <= 6:
        made.warnings.append("Make the code 3 to 6 long: one ring for each.")
        return made
    P = code_box_parts(s)
    d = P["d"]
    gap = 8.0
    pitch = 2 * d["Ri"] + gap
    made.add(s["slot"], P["base"].translate((0, 0, d["base"])), "base")
    core_print = P["core"].rotate((180, 0, 0)).translate((pitch, 0, d["top"] + d["cap"]))
    made.add(s["slot"], core_print, "inside part")
    cols = max(3, math.ceil(math.sqrt(len(code) + 2)))
    for k in range(len(code)):
        ring, letters = code_ring(d, chars, code[k], s["font"], s["tricky"], int(s["seed"]) * 100 + k)
        spot = k + 2
        at = ((spot % cols) * pitch, -(spot // cols) * pitch, 0)
        made.add(s["ring_slot"], ring.translate(at), f"ring {k + 1}")
        made.add(s["letter_slot"], letters.translate(at), f"ring {k + 1} symbols")
    inside_len = d["top"] - 0.6
    made.notes.append(f"Turn the rings to {code} along the line, then pull the cap: it only comes out at the right code. "
                      f"Room inside: {s['inside_d']:g} mm across and {inside_len:.0f} mm deep, for a small gift or money rolled up.")
    made.notes.append(f"To put it together: slide ring 1 to {len(code)} onto the base in order, symbols the right way up, turn them all to "
                      f"{code}, push the inside part in with its tabs along the line, then turn the rings to mix the code up.")
    if s["tricky"]:
        made.notes.append("Tricky: each ring has two false notches that let the cap move a little at a wrong code, to fool whoever's opening it.")
    made.notes.append(f"Rings turn with your printer's hinge gap ({d['g']:.2f} mm). Print the hinges test strip first if you haven't, "
                      "so the rings turn freely. Keep the code somewhere safe: there's no other way in without breaking it.")
    return made


# ----------------------------------------------------------------------------
# Clicker (a keychain with a keyboard switch)
# ----------------------------------------------------------------------------
CLICKER_SHAPES = {"round": "Round", "square": "Rounded square", "heart": "Heart", "star": "Star", "hexagon": "Hexagon"}
SWITCH = 14.0          # the standard plate hole for an MX-style switch
PLATE = 1.5            # the switch's clips need a plate this thick
KEY = 18.4             # keycap size
PITCH = 19.05          # switches in a row sit this far apart, like a keyboard's keys
CLICKER_KINDS = {"one": "One key with a letter or a little picture", "picture": "A picture that is the button",
                 "name": "A key for each letter of a name (1 to 5)"}


def clicker_outline(shape, size):
    if shape == "round":
        return makers.circle(size)
    if shape == "square":
        return makers.rounded_rect(size, size, size * 0.22)
    if shape == "heart":
        return makers.heart(size * 1.12, size)
    if shape == "star":
        return makers.star(size * 1.5, size * 1.5, 5, 0.62)
    return CS.circle(size / 2 / math.cos(math.pi / 6), 6).rotate(30)


def clicker_body(s):
    """The body as it prints: flat on the bed, the switch hole at (0, 0) on top."""
    T = 12.0
    hole = SWITCH + push_fit() * 0.5
    shape = clicker_outline(s["shape"], s["size"])
    b = shape.bounds()
    shape = shape.translate((-(b[0] + b[2]) / 2, -(b[1] + b[3]) / 2))
    if s["shape"] == "heart":
        shape = shape.translate((0, -s["size"] * 0.06))
    if s["shape"] == "star":
        shape = shape.translate((0, -s["size"] * 0.05))
    shape = makers.with_loop(shape, s["loop"], s["hole_mm"]) if s["loop"] != "none" else shape
    body = extrude(shape, T)
    body = body - M.cube((hole, hole, PLATE + 1)).translate((-hole / 2, -hole / 2, T - PLATE))
    cav = 15.6
    body = body - M.cube((cav, cav, T - PLATE - 1.2)).translate((-cav / 2, -cav / 2, 1.2))
    fits = (CS.square((cav + 2.4, cav + 2.4), True) - shape).is_empty()
    return makers.round_top(body, shape, T, 0.8), T, not fits, shape


def keycap(s):
    """The keycap as it prints: top face down on the bed, the stem pointing up. Returns (cap, picture inlay)."""
    g = push_fit()
    top, wall, depth = 1.6, 1.2, 5.4
    outer = makers.rounded_rect(KEY, KEY, 2.4) if s["key_shape"] == "square" else makers.circle(KEY + 0.6)
    inner = outer.offset(-wall, manifold3d.JoinType.Round)
    cap = extrude(outer, top + depth) - extrude(inner, depth + 1, top)
    stem = M.cylinder(depth - 0.8, 2.75, 2.75, 48).translate((0, 0, top - 0.01))
    arm_l, arm_w = 4.1 + g, 1.3 + g
    cross = M.cube((arm_l, arm_w, depth + 1), True) + M.cube((arm_w, arm_l, depth + 1), True)
    cap = cap + stem - cross.translate((0, 0, top + (depth + 1) / 2 + 0.01))
    # the picture or letter, inlaid in the top face (mirrored, because it prints face down)
    if s["key_pic"] != "none":
        pic = makers.picture(s["key_pic"], KEY * 0.62)
    else:
        from .holders import words_on
        pic = words_on(s["key_text"], s["font"], KEY * 0.72, KEY * 0.72, KEY * 0.62)
    pic = pic.mirror((1, 0)) ^ inner.offset(-0.6, ROUND)
    inlay = extrude(pic, 0.6) if not pic.is_empty() else M()
    return cap - inlay, inlay


def switch_body(shape, spots, T=12.0):
    """A body `T` mm thick in `shape` with a switch hole (and the room under it) at each spot. Returns (body, too small)."""
    hole = SWITCH + push_fit() * 0.5
    cav = 15.6
    body = extrude(shape, T)
    for x, y in spots:
        body = body - M.cube((hole, hole, PLATE + 1)).translate((x - hole / 2, y - hole / 2, T - PLATE))
        body = body - M.cube((cav, cav, T - PLATE - 1.2)).translate((x - cav / 2, y - cav / 2, 1.2))
    fits = all((CS.square((cav + 2.4, cav + 2.4), True).translate((x, y)) - shape).is_empty() for x, y in spots)
    return makers.round_top(body, shape, T, 0.8), not fits


def _switch_preview(spots, T):
    out = M()
    for x, y in spots:
        out = out + M.cube((15.6, 15.6, 5.0), True).translate((x, y, T + 2.5)) + M.cube((11.0, 11.0, 2.0), True).translate((x, y, T + 6.0))
    return out


SWITCH_NOTE = ("Push each switch into its square hole from the top until its clips snap under the edge, then press the "
               "keycap onto its stem.")


def picture_clicker(s, made, folder):
    """The whole picture is the button: a cap in the picture's shape and colours sits on one switch over a base the same
    shape. The cap prints face down (the colours on the bed, so the face is smooth)."""
    from . import cutters, puzzle
    from .pictures import worked_out
    a = worked_out(s, folder, made, s["pic_size"], s["colours"])
    outline, regions = a["outline"], a["regions"]
    if outline.is_empty():
        made.warnings.append("I couldn't find the picture's outline.")
        return made
    outline = CS.compose([CS([max(outline.to_polygons(), key=lambda q: abs(CS([q]).area()))])])
    spot, room = cutters.deepest(outline)
    outline = outline.translate((-spot[0], -spot[1]))
    regions = [r.translate((-spot[0], -spot[1])) for r in regions]
    if room < KEY / 2 * 1.42 + 1.0:
        made.warnings.append("The picture is too small (or too thin in the middle) to cover the switch: make it bigger.")
    n = len(regions)
    made.palette = list(a["palette"][:6]) + ["#FFF4DC", "#3A2E26"][: 8 - min(6, n)]
    cap_slot, body_slot = min(n + 1, 8), min(n + 2, 8)
    base = outline.offset(1.2, ROUND, circular_segments=48)
    base = makers.with_loop(base, s["loop"], s["hole_mm"]) if s["loop"] != "none" else base
    T = 12.0
    body, too_small = switch_body(base, [(0.0, 0.0)], T)
    if too_small:
        made.warnings.append("The picture is too small to hold the switch. Make it bigger.")
    made.add(body_slot, body, "base")
    # the cap: the picture's plate on top of an ordinary keycap's stem and skirt, face down
    plain, _ = keycap({**s, "key_pic": "none", "key_text": ""})
    face = outline.mirror((1, 0))
    plate = makers.soft_extrude(face, 2.4, 0.0, 0.6)
    cap = plate + plain
    inlays = []
    taken = CS()
    for c, reg in enumerate(regions[:6]):
        patch = puzzle._clean(reg.mirror((1, 0)) ^ face.offset(-0.6, ROUND)) - taken      # (each colour only where no other one is)
        if not patch.is_empty():
            inlays.append((c + 1, extrude(patch, 0.6)))
            taken = taken + patch
    if inlays:
        cap = cap - manifold3d.Manifold.batch_boolean([i for _, i in inlays], manifold3d.OpType.Add)
    bb = body.bounding_box()
    cb = cap.bounding_box()
    at = (bb[3] - cb[0] + 8.0, 0.0, 0.0)
    made.add(cap_slot, cap.translate(at), "picture cap")
    for slot, inlay in inlays:
        made.add(slot, inlay.translate(at), f"cap colour {slot}")
    on = lambda sol: sol.rotate((0, 180, 0)).translate((0, 0, T + 8.6))                 # noqa: E731
    made.preview = [(body_slot, body, "base"), (8, _switch_preview([(0.0, 0.0)], T), "keyboard switch (bought)"),
                    (cap_slot, on(cap), "picture cap")] + [(slot, on(inlay), f"cap colour {slot}") for slot, inlay in inlays]
    made.notes.append("The whole picture is the button: it sits on one keyboard switch of the common \"MX\" kind (sold in packs; "
                      "clicky blue ones click loudest). " + SWITCH_NOTE)
    made.notes.append(f"The picture is {s['pic_size']:g} mm: up to about 50 mm it presses down evenly; bigger ones tip if you press "
                      "an edge. The base prints flat, the cap prints face down with the picture's colours on the bed.")
    return made


def name_clicker(s, made):
    """A key for each letter of a name, in a row on one bar."""
    letters = [ch for ch in str(s["name"]).strip() if not ch.isspace()][:5] or ["A"]
    n = len(letters)
    spots = [((k - (n - 1) / 2) * PITCH, 0.0) for k in range(n)]
    bar = makers.rounded_rect(n * PITCH + 7.0, PITCH + 7.0, 6.0)
    bar = makers.with_loop(bar, s["loop"], s["hole_mm"]) if s["loop"] != "none" else bar
    T = 12.0
    body, too_small = switch_body(bar, spots, T)
    made.add(s["slot"], body, "clicker")
    bb = body.bounding_box()
    preview = [(s["slot"], body, "clicker"), (8, _switch_preview(spots, T), "keyboard switches (bought)")]
    for k, ch in enumerate(letters):
        cap, inlay = keycap({**s, "key_pic": "none", "key_text": ch})
        at = (spots[k][0], bb[1] - KEY / 2 - 8.0, 0.0)
        made.add(s["key_slot"], cap.translate(at), f"keycap {k + 1} ({ch})")
        made.add(s["pic_slot"], inlay.translate(at), f"letter {k + 1}")
        on = lambda sol, x=spots[k][0]: sol.rotate((0, 180, 0)).translate((x, 0, T + 8.6))     # noqa: E731
        preview += [(s["key_slot"], on(cap), f"keycap {k + 1}"), (s["pic_slot"], on(inlay), f"letter {k + 1}")]
    made.preview = preview
    if len(str(s["name"]).replace(" ", "")) > 5:
        made.notes.append("Only the first 5 letters fit: a longer name makes the keychain too long to carry.")
    made.notes.append(f"{n} key{'s' if n != 1 else ''}, one for each letter: you'll need {n} keyboard switch{'es' if n != 1 else ''} "
                      "of the common \"MX\" kind (sold in packs). " + SWITCH_NOTE)
    made.notes.append("The bar prints flat, the keycaps print face down with their letters on the bed.")
    return made


def clicker(s, output, folder=None, bed=None):
    made = Made()
    kind = s.get("kind", "one")
    if kind == "picture":
        return picture_clicker(s, made, folder)
    if kind == "name":
        return name_clicker(s, made)
    body, T, too_small, _ = clicker_body(s)
    if too_small:
        made.warnings.append("The shape is too small to hold the switch. Make it bigger.")
    made.add(s["slot"], body, "clicker")
    cap, inlay = keycap(s)
    bb = body.bounding_box()
    at = (bb[3] + KEY / 2 + 8, 0, 0)
    made.add(s["key_slot"], cap.translate(at), "keycap")
    made.add(s["pic_slot"], inlay.translate(at), "keycap picture")
    # the 3D view shows it put together: a switch (bought, shown grey) in the hole and the keycap on it, face up
    switch = M.cube((15.6, 15.6, 5.0), True).translate((0, 0, T + 2.5)) + M.cube((11.0, 11.0, 2.0), True).translate((0, 0, T + 6.0))
    on = lambda sol: sol.rotate((0, 180, 0)).translate((0, 0, T + 8.6))                 # noqa: E731
    made.preview = [(s["slot"], body, "clicker"), (8, switch, "keyboard switch (bought)"), (s["key_slot"], on(cap), "keycap"),
                    (s["pic_slot"], on(inlay), "keycap picture")]
    made.notes.append("You'll need one mechanical keyboard switch of the common \"MX\" kind (sold in packs; clicky ones like blue "
                      "switches click loudest). Push it into the square hole from the top until its clips snap under the edge, "
                      "then press the keycap onto its stem.")
    made.notes.append("The 3D view shows it put together (the grey block is the switch you buy). "
                      "The body prints flat, the keycap prints face down. If the keycap is too tight or loose on the stem, "
                      f"change your push-fit gap ({push_fit():.2f} mm) and make it again.")
    return made


# ----------------------------------------------------------------------------
# Spirit shaker (loose beads print inside)
# ----------------------------------------------------------------------------
SHAKER_SHAPES = {"circle": "Circle", "shield": "Shield", "star": "Star", "heart": "Heart", "rounded": "Rounded square"}


def shield(w, h):
    pts = [(-w / 2, h / 2), (w / 2, h / 2)]
    for t in np.linspace(0, 1, 40):
        x = w / 2 * (1 - t ** 1.6)
        y = h / 2 - h * 0.35 - (h * 0.65) * t ** 1.4
        pts.append((x, y))
    pts += [(-x, y) for x, y in reversed(pts[2:])]
    return makers.poly(pts).offset(-2, ROUND).offset(2, ROUND, circular_segments=32)


def shaker_outline(shape, size):
    return {"circle": lambda: makers.circle(size), "shield": lambda: shield(size * 0.86, size),
            "star": lambda: makers.star(size, size, 5, 0.55), "heart": lambda: makers.heart(size * 1.1, size),
            "rounded": lambda: makers.rounded_rect(size, size, size * 0.2)}[shape]()


def bead_sizes(bead_d):
    g = moving_gap()
    R = bead_d / 2
    r0 = min(2.0, R * 0.4)                      # the flat it prints on
    ft = 0.8                                    # the floor ring under each bead
    rh = r0 + ft + g * math.sqrt(2)             # the hole in the floor: the bead's lower point fits in it, its middle doesn't
    flat_top = R - r0 + R - r0                  # bead height (pointed top cut to a flat as small as the bottom)
    Rp = R + 1.5                                # the room each bead rattles in
    z1 = flat_top + 1.2
    T = z1 + Rp + 1.6
    return {"g": g, "R": R, "r0": r0, "ft": ft, "rh": rh, "h": flat_top, "Rp": Rp, "z1": z1, "T": T}


def bead(b):
    """A bead with 45 degree sides (prints without supports), sitting on the bed."""
    R, r0, h = b["R"], b["r0"], b["h"]
    prof = makers.poly([(0, 0), (r0, 0), (R, R - r0), (r0, h), (0, h)])
    return prof.revolve(64)


def bead_room(b):
    """The hole in the floor and the room above it, pointed roof (45 degrees)."""
    hole = M.cylinder(b["ft"] + 1.01, b["rh"], b["rh"], 64).translate((0, 0, -1))
    room = M.cylinder(b["z1"] - b["ft"], b["Rp"], b["Rp"], 64).translate((0, 0, b["ft"]))
    roof = M.cylinder(b["Rp"], b["Rp"], 0.01, 64).translate((0, 0, b["z1"] - 0.01))
    return hole + room + roof


def spread(region, n, step):
    """Up to n spots inside `region`, as far apart as they'll go."""
    if region.is_empty():
        return []
    x0, y0, x1, y1 = region.bounds()
    cand = [(x, y) for x in np.arange(x0, x1 + 1e-6, step) for y in np.arange(y0, y1 + 1e-6, step)
            if not (region ^ CS.circle(0.05, 6).translate((x, y))).is_empty()]
    if not cand:
        return []
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    picked = [min(cand, key=lambda p: (p[0] - cx) ** 2 + (p[1] - cy) ** 2)]
    while len(picked) < n:
        best = max(cand, key=lambda p: min((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 for q in picked))
        if min(math.hypot(best[0] - q[0], best[1] - q[1]) for q in picked) < 1e-6:
            break
        picked.append(best)
    return picked


def shaker_layout(s):
    b = bead_sizes(s["bead_d"])
    shape = makers.centred(shaker_outline(s["shape"], s["size"]))
    region = shape.offset(-(b["Rp"] + 2.0), ROUND)
    spots = spread(region, int(s["beads"]), 1.0)
    spots = [p for k, p in enumerate(spots) if all(math.hypot(p[0] - q[0], p[1] - q[1]) >= 2 * b["Rp"] + 1.6 for q in spots[:k])]
    return b, shape, spots


def spirit_shaker(s, output):
    made = Made()
    b, shape, spots = shaker_layout(s)
    sb = shape.bounds()
    hw = 24.0
    handle = makers.rounded_rect(hw, s["handle"] + 10, 8).translate(((sb[0] + sb[2]) / 2, sb[1] - s["handle"] / 2 + 5))
    outline = union(shape, handle).offset(3, ROUND).offset(-3, ROUND, circular_segments=48)
    T = b["T"]
    body = makers.soft_extrude(outline, T, 0.0, 0.9)
    rooms = [bead_room(b).translate((x, y, 0)) for x, y in spots]
    if rooms:
        body = body - M.batch_boolean(rooms, manifold3d.OpType.Add)
    made.add(s["slot"], body, "shaker")
    beads = [bead(b).translate((x, y, 0)) for x, y in spots]
    if beads:
        made.add(s["bead_slot"], M.batch_boolean(beads, manifold3d.OpType.Add), "beads")
    from .gifts import fit_inside, line_count
    w, h = makers.size_of(shape)
    words = makers.stacked(s["text"], s["font"], 20.0, 2.4) if str(s["text"]).strip() else CS()
    if not words.is_empty():
        words = fit_inside(words, shape, (0.0, h * 0.05, w * 0.8, h * 0.6), 3.0, h * 0.3, line_count(s["text"]))
    if not words.is_empty():
        made.add(s["text_slot"], makers.soft_letters(words, 1.2, T), "words")
    if len(spots) < int(s["beads"]):
        made.warnings.append(f"Only {len(spots)} bead{'s' if len(spots) != 1 else ''} fit{'s' if len(spots) == 1 else ''} in that shape. "
                             "Make it bigger or the beads smaller.")
    made.notes.append(f"{len(spots)} bead{'s' if len(spots) != 1 else ''} print loose inside, each in its own little room, "
                      f"held in by a floor ring smaller than the bead (you'll see a small round flat underneath). "
                      f"{T:.0f} mm thick. Snap them free after printing with a firm shake or a tap on the table.")
    made.notes.append(f"The beads use your printer's hinge gap ({b['g']:.2f} mm). Print the hinges test strip first if you haven't, "
                      "so the beads come free.")
    made.notes.insert(0, "Safety: the beads are small. If the shaker breaks they could come out, so keep it away from babies and young children.")
    return made


TEMPLATES = {
    "code_box": {
        "title": "Secret code box", "group": "Boxes and storage", "outputs": ["3d"], "build": code_box,
        "about": "The \"evil\" gift box: a tube that only opens when every ring is turned to your secret code.",
        "fields": [CHOICE("symbols", "Rings show", "digits", {"digits": "Numbers 0-9", "letters": "Letters A-Z"}),
                   F("code", "Secret code (3 to 6)", "text", "1234"), MM("inside_d", "Room inside (across)", 30, 16, 70),
                   CHECK("tricky", "Tricky false notches", True), F("seed", "Trick number", "number", 1, min=1, max=999, step=1),
                   FONT("Fredoka Bold"),
                   SLOT("slot", "Base and inside colour", 1), SLOT("ring_slot", "Ring colour", 3), SLOT("letter_slot", "Symbol colour", 2)]},
    "clicker": {
        "title": "Clicker keychain", "group": GAMES, "outputs": ["3d"], "build": clicker, "needs_folder": True,
        "about": "A clicky keychain fidget with keyboard switches: one key with a letter or little picture, a picture that is the "
                 "button, or a key for each letter of a name.",
        "fields": [CHOICE("kind", "Make", "one", CLICKER_KINDS),
                   when(F("picture", "Picture (the button)", "picture", "sample:bear_colour"), kind=["picture"]),
                   when(MM("pic_size", "Picture size", 42, 30, 60), kind=["picture"]),
                   when(F("colours", "Colours in the picture", "number", 4, min=2, max=6, step=1), kind=["picture"]),
                   when(F("name", "Name (up to 5 letters)", "text", "MIA"), kind=["name"]),
                   when(CHOICE("shape", "Shape", "round", CLICKER_SHAPES), kind=["one"]), when(MM("size", "Size", 34, 26, 70), kind=["one"]),
                   when(CHOICE("key_shape", "Keycap", "square", {"square": "Square", "round": "Round"}), kind=["one", "name"]),
                   when(CHOICE("key_pic", "On the keycap", "none", {"none": "Letters (type below)", **{k: v for k, v in makers.PICTURES.items() if k != "none"}}), kind=["one"]),
                   when(F("key_text", "Letter or word", "text", "A"), kind=["one"], key_pic=["none"]), when(FONT("Fredoka Bold"), kind=["one", "name"]),
                   CHOICE("loop", "Keyring loop", "top", {"top": "On top", "left": "Left", "right": "Right", "none": "None"}),
                   MM("hole_mm", "Loop hole", 5, 3, 10),
                   SLOT("slot", "Body colour", 1), SLOT("key_slot", "Keycap colour", 3), SLOT("pic_slot", "Picture colour", 2)]},
    "spirit_shaker": {
        "title": "Spirit shaker", "group": GAMES, "outputs": ["3d"], "build": spirit_shaker,
        "about": "A cheer shaker (like a spirit bell) with your words on the front and beads that print loose inside.",
        "fields": [TEXT("GO\nTEAM!", lines=True), FONT("Luckiest Guy"), CHOICE("shape", "Shape", "shield", SHAKER_SHAPES),
                   MM("size", "Size", 90, 60, 180), MM("handle", "Handle length", 90, 50, 160),
                   F("beads", "Beads", "number", 4, min=1, max=12, step=1), MM("bead_d", "Bead size", 10, 7, 16),
                   SLOT("slot", "Shaker colour", 1), SLOT("text_slot", "Words colour", 2), SLOT("bead_slot", "Bead colour", 1)]},
}


def _join_library():
    makers.TEMPLATES.update(TEMPLATES)


_join_library()
