"""Group C makers, part 2: gadgets (training plan, 27 November 2026).

  fidget_spinner  a hand spinner for a 608 bearing, 2-4 arms with coin weights, caps with your initials
  gyro_keychain   3-5 nested rings that spin through each other on cone pins, printed in place, a name in the middle
  name_gadget     a name as a pencil topper, a cable tidy or a pen pot, with "bumpy letters"
  bookends        a pair of bookends from a picture's silhouette or a name, panel and foot slotted together
  handy_keychain  a mini box with a twist lid, or a carabiner

All flat or geometric, so made by code. Art direction: research/group-c-art-direction.md. No supports anywhere.
"""
from __future__ import annotations

import math

import manifold3d
import numpy as np

from . import calibrate, makers, text2d
from .makers import CHECK, CHOICE, MM, SLOT, F, Made, when

M = manifold3d.Manifold
CS = manifold3d.CrossSection
ADD = manifold3d.OpType.Add
ROUND = manifold3d.JoinType.Round
GROUP = "Games and puzzles"
GIFTS = "Ornaments, tags and gifts"
FONT = "Fredoka Bold"


def fit():
    return float(calibrate.current()["fit"])


def moving_gap():
    return max(0.35, fit() + 0.2)


def palette(pairs):
    from .light_makers import palette as p
    return p(pairs)


def cone(r0, r1, length):
    """A cone along +x from r0 (at x=0) to r1 (at x=length)."""
    return M.cylinder(length, r0, r1, 48).rotate((0, 90, 0))


def soft_ring(outer, inner, t, r=1.2):
    """A flat band between two outlines with its top and bottom edges rounded (so rings flipping through each other
    don't catch)."""
    band = outer - inner
    piece = makers.soft_extrude(band, t / 2, t / 2 - 0.001, r)
    return piece + piece.mirror((0, 0, 1)).translate((0, 0, t))


# ---------------------------------------------------------------------------------------------------------- hand spinner
COINS = {"gbp1": ("£1 coin (23.4 mm)", 23.4, 2.8), "eur1": ("€1 coin (23.25 mm)", 23.25, 2.33), "usd25": ("US quarter (24.3 mm)", 24.26, 1.75),
         "nut": ("M8 nut (13 mm)", 14.4, 6.5), "none": ("No weights", 0.0, 0.0)}
BEARING = (22.0, 7.0, 8.0)                       # a 608 skateboard bearing: outside, width, hole


def fidget_spinner(s, output):
    made = Made()
    g = fit()
    n = int(s["arms"])
    name, cd, ct = COINS[s["coin"]]
    t = BEARING[1]
    hub_r = BEARING[0] / 2 + 3.5
    end_r = max(cd / 2 + 3.0, 10.0) if cd else 10.0
    reach = float(s["size"]) / 2 - end_r
    arms = []
    for k in range(n):
        a = 2 * math.pi * k / n + math.pi / 2
        end = (reach * math.cos(a), reach * math.sin(a))
        arms.append(CS.batch_hull([CS.circle(hub_r, 96), CS.circle(end_r * 0.62, 64).translate((end[0] * 0.55, end[1] * 0.55)),
                                   CS.circle(end_r, 96).translate(end)]))
    outline = CS.batch_boolean(arms + [CS.circle(hub_r, 96)], ADD)
    outline = outline.offset(5.0, ROUND).offset(-5.0, ROUND, circular_segments=64)          # soft inside corners
    body = makers.soft_extrude(outline, t / 2, t / 2 - 0.001, 2.0)
    body = body + body.mirror((0, 0, 1)).translate((0, 0, t))
    body = body - M.cylinder(t + 2, BEARING[0] / 2 + g * 0.5, BEARING[0] / 2 + g * 0.5, 96).translate((0, 0, -1))
    for k in range(n if cd else 0):
        a = 2 * math.pi * k / n + math.pi / 2
        body = body - M.cylinder(t + 2, cd / 2 + g, cd / 2 + g, 96 if cd > 14 else 6).translate((reach * math.cos(a), reach * math.sin(a), -1))
    # caps: a peg into the bearing's hole and a round face with initials, a pair
    cap_r = BEARING[0] / 2 - 0.5
    letters = str(s["text"]).strip()[:3]
    caps, inlays = [], []
    for k in range(2):
        cap = makers.soft_extrude(CS.circle(cap_r, 96), 2.4, 0.0, 0.8) + M.cylinder(BEARING[1] / 2 - 0.3, BEARING[2] / 2 - 0.05, BEARING[2] / 2 - 0.05, 48).translate((0, 0, 2.39))
        cap = cap + M.cylinder(0.6, BEARING[2] / 2 + 1.5, BEARING[2] / 2 + 1.5, 48).translate((0, 0, 2.39))    # rests on the inner race only
        inlay = M()
        if letters:
            txt = makers.centred(text2d.text_shape(letters, s["font"], 9.0))
            k_ = min(1.0, (cap_r * 1.5) / max(txt.bounds()[2] - txt.bounds()[0], 1e-6))
            txt = txt.scale((k_, k_)).mirror((1, 0))                       # (the face prints on the bed: mirror it)
            inlay = makers.extrude(txt, 0.8, 0.0)
            cap = cap - inlay
        x = float(s["size"]) / 2 + cap_r + 6 + k * (2 * cap_r + 4)
        caps.append(cap.translate((x, 0, 0)))
        inlays.append(inlay.translate((x, 0, 0)))
    made.add(int(s["slot"]), body, "spinner")
    for k, (c, i) in enumerate(zip(caps, inlays)):
        made.add(int(s["cap_slot"]), c, f"cap {k + 1}")
        if not i.is_empty():
            made.add(int(s["text_slot"]), i, f"initials {k + 1}")
    made.palette = palette([(s["slot"], "#69C7A3"), (s["cap_slot"], "#292C30"), (s["text_slot"], "#EAF52E")])
    made.view = "top"
    made.notes.append(f"A {n}-arm hand spinner {float(s['size']):g} mm across for a 608 skateboard bearing (22 x 7 mm, the commonest): "
                      "press the bearing into the middle, then push a cap into each side of it.")
    if cd:
        made.notes.append(f"Weights: press a {name.split(' (')[0]} into each arm's hole (a stack of two if they're thin) with a dab of "
                          "glue; the more weight at the ends, the longer it spins.")
    made.notes.append("Everything prints flat with no supports; the caps print face down so the initials are crisp. Not a toy for "
                      "children under 8 (small parts).")
    return made


# ---------------------------------------------------------------------------------------------------------- gyro keychain
GYRO_SHAPES = {"round": "Round", "heart": "Heart", "star": "Star", "square": "Square"}


def _gyro_outline(kind, size):
    if kind == "heart":
        return makers.heart(size, size * 0.92)
    if kind == "star":
        pts = [((size / 2 if i % 2 == 0 else size / 4.2) * math.sin(math.pi * i / 5),
                (size / 2 if i % 2 == 0 else size / 4.2) * math.cos(math.pi * i / 5)) for i in range(10)]
        return makers.poly(pts).offset(-3.0, ROUND).offset(3.0, ROUND, circular_segments=48)
    if kind == "square":
        return makers.rounded_rect(size, size, size * 0.18)
    return CS.circle(size / 2, 128)


def gyro_keychain(s, output):
    made = Made()
    g = moving_gap()
    size = float(s["size"])
    t = 6.0
    band = float(s["band"])
    n = int(s["rings"])
    shape = makers.centred(_gyro_outline(s["shape"], size))
    rings, pins_solid, holes = [], [], []
    edges = [shape]
    for k in range(1, n + 1):
        edges.append(shape.offset(-k * band - (k - 1) * g, ROUND) if k < n else None)
    parts = []
    cur = shape
    for k in range(n):
        inner = cur.offset(-band, ROUND)
        if inner.is_empty() or (k < n - 1 and inner.offset(-g, ROUND).is_empty()):
            break
        parts.append((cur, inner))
        cur = inner.offset(-g, ROUND)
    centre = cur                                              # the middle: a disc with the name
    solids = [soft_ring(o, i, t) for o, i in parts]
    middle = makers.soft_extrude(centre, t / 2, t / 2 - 0.001, 1.2)
    middle = middle + middle.mirror((0, 0, 1)).translate((0, 0, t))
    solids.append(middle)
    # cone pins: each ring holds the next one in on two pins, the axis turning 90 degrees each time
    pr = min(1.8, t / 2 - 1.0)
    for k in range(len(solids) - 1):
        axis_x = k % 2 == 0
        o_in = parts[k][1]
        for sign in (1, -1):
            # where the gap between ring k and ring k+1 crosses the axis
            probe = (o_in - o_in.offset(-g, ROUND)) ^ (CS.square((400, 0.6)).translate((0 if sign > 0 else -400, -0.3)) if axis_x
                                                         else CS.square((0.6, 400)).translate((-0.3, 0 if sign > 0 else -400)))
            if probe.is_empty():
                continue
            pb = probe.bounds()
            at = (pb[2] if sign > 0 else pb[0]) if axis_x else (pb[3] if sign > 0 else pb[1])
            reach = g + 1.6
            pin = cone(pr, 0.3, reach).translate((-0.0, 0, 0))
            pin = pin.translate((0, 0, t / 2))
            direction = 180.0 if sign > 0 else 0.0               # pointing inwards from the outer ring
            pin = pin.rotate((0, 0, direction + (0 if axis_x else 90)))
            spot = (at, 0.0) if axis_x else (0.0, at)
            pins_solid.append((k, pin.translate((spot[0], spot[1], 0)).translate(
                ((0.4 if sign > 0 else -0.4) if axis_x else 0, 0 if axis_x else (0.4 if sign > 0 else -0.4), 0))))
            sock = cone(pr + g, 0.3 + g, reach + g).translate((0, 0, t / 2)).rotate((0, 0, direction + (0 if axis_x else 90)))
            holes.append((k + 1, sock.translate((spot[0], spot[1], 0)).translate(
                ((0.4 if sign > 0 else -0.4) if axis_x else 0, 0 if axis_x else (0.4 if sign > 0 else -0.4), 0))))
    for k, pin in pins_solid:
        solids[k] = solids[k] + pin
    for k, sock in holes:
        solids[k] = solids[k] - sock
    # the name in the middle (flush, in its own colour) and a keyring loop on the outside
    txt = CS()
    words = str(s["text"]).strip()
    if words:
        from .finishing import fitted_text
        txt, _ = fitted_text(words, s["font"], centre.offset(-1.5, ROUND), 10.0, 2.5)
    name = makers.extrude(txt, 0.8, t - 0.8) if not txt.is_empty() else M()
    solids[-1] = solids[-1] - name
    sb = shape.bounds()
    loop = makers.extrude(CS.circle(4.5, 48) - CS.circle(2.4, 32), t * 0.6).translate((0, sb[3] + 2.5, 0))
    solids[0] = solids[0] + loop + makers.extrude(CS.square((3.0, 4.0)).translate((-1.5, sb[3] - 1.5)), t * 0.6, 0)
    for k, sol in enumerate(solids):
        made.add(int(s["slot"]) if k % 2 == 0 else int(s["slot2"]), sol, "middle" if k == len(solids) - 1 else f"ring {k + 1}")
    if not name.is_empty():
        made.add(int(s["text_slot"]), name, "name")
    made.palette = palette([(s["slot"], "#292C30"), (s["slot2"], "#69C7A3"), (s["text_slot"], "#EAF52E")])
    made.view = "top"
    made.notes.append(f"A {GYRO_SHAPES[s['shape']].lower()} gyro keychain {size:g} mm across: {len(parts)} rings and a middle that spin "
                      f"through each other on cone pins, each turned a quarter from the last. It prints in place, flat, with {g:.2f} mm of "
                      "air everywhere (your fit plus a little); when it's cool, turn each ring gently to free it.")
    return made


# ---------------------------------------------------------------------------------------------------------- name gadgets
GADGETS = {"topper": "Pencil topper", "tidy": "Cable tidy", "pot": "Pen pot"}


def bumpy(text, font, letter, rise, base_t):
    """A name as one piece whose every other letter stands `rise` mm higher (the 'bumpy letters' look)."""
    cs = text2d.joined(text, font, letter)[0]
    if cs.is_empty():
        return M(), cs
    cs = makers.centred(cs)
    # letters by position: split the name at its letter boundaries
    glyphs = [makers.centred(text2d.text_shape(ch, font, letter)) if ch.strip() else CS() for ch in text]
    widths = [g_.bounds()[2] - g_.bounds()[0] if not g_.is_empty() else letter * 0.3 for g_ in glyphs]
    b = cs.bounds()
    total = b[2] - b[0]
    k = total / max(sum(widths), 1e-6)
    x = b[0]
    solid = makers.soft_letters(cs, base_t, 0.0)
    for i, w in enumerate(widths):
        if i % 2 == 1 and rise > 0:
            band = cs ^ CS.square((w * k, 2 * letter + 20)).translate((x, b[1] - 10))
            band = CS.compose([piece for piece in band.decompose() if piece.area() > 2.0])     # no slivers of the next letter
            if not band.is_empty():
                solid = solid + makers.soft_letters(band, rise, base_t - 0.01)
        x += w * k
    solid = M.compose([piece for piece in solid.decompose() if piece.volume() > 2.0])     # crumbs left where a band clips a letter
    return solid, cs


def _no_crumbs(solid, least=5.0):
    """Drop tiny loose bits (a sliver of a letter left by a slot or a raised band): they would print as loose crumbs."""
    pieces = solid.decompose()
    return solid if len(pieces) < 2 else M.compose([piece for piece in pieces if piece.volume() > least])


def name_gadget(s, output):
    made = Made()
    g = fit()
    words = str(s["text"]).strip() or "Mia"
    rise = float(s["rise"])
    kind = s["gadget"]
    if kind == "topper":
        letter = 20.0
        body, cs = bumpy(words, s["font"], letter, rise, 6.0)
        b = cs.bounds()
        pencil = float(s["pencil"])
        tube_r = pencil / 2 + 2.4
        # an eight-sided sleeve below the name, lying along the bed (the name stands on the pencil), joined by a rail
        # along the foot of the letters so every letter holds on and the sleeve never covers the name
        rail = makers.soft_extrude(makers.rounded_rect(b[2] - b[0] + 2.0, 5.0, 2.4).translate(((b[0] + b[2]) / 2, b[1] + 1.2)), 5.4, 0.0, 1.0)
        tube = CS.circle(tube_r / math.cos(math.pi / 8), 8).rotate(22.5).extrude(24.0).rotate((90, 0, 0))
        tube = tube.translate((0, b[1] + 3.5, tube_r))
        bore_cs = CS.circle(pencil / 2 / math.cos(math.pi / 6) + g, 6) if s["hex"] else CS.circle(pencil / 2 + g, 6).rotate(30)
        bore = bore_cs.rotate(30 if s["hex"] else 0).extrude(19.0).rotate((90, 0, 0)).translate((0, b[1] - 1.5, tube_r))
        body = (body + rail + tube) - bore
        body = body.trim_by_plane((0, 0, 1), 0.0)
        made.notes.append(f"A pencil topper: push a pencil ({pencil:g} mm, {'six-sided' if s['hex'] else 'round'}) into the sleeve under the "
                          f"name (the hole is your {g:g} mm fit bigger). It prints flat, the sleeve's eight sides keeping it support-free.")
    elif kind == "tidy":
        letter = 26.0
        body, cs = bumpy(words, s["font"], letter, rise, 14.0)
        b = cs.bounds()
        base = makers.soft_extrude(makers.rounded_rect(b[2] - b[0] + 16, 22.0, 6.0).translate(((b[0] + b[2]) / 2, b[1] + 4)), 4.0, 0.0, 1.0)
        body = body + base
        sizes = [4.0, 6.0, 8.0]
        n = max(2, min(5, len(words) - 1))
        for i in range(n):
            x = b[0] + (b[2] - b[0]) * (i + 1) / (n + 1)
            d = sizes[i % 3]
            slot = CS.batch_hull([CS.circle(d / 2, 32).translate((x, b[3] + 5)), CS.circle(d / 2, 32).translate((x, b[1] + letter * 0.45))])
            body = body - makers.extrude(slot, 30.0, 6.0)
        made.notes.append("A cable tidy: the slots between the letters hold cables 4, 6 and 8 mm thick. Stick it to the desk with a "
                          "pad of double-sided tape. It prints flat, no supports.")
    else:
        D, H = 80.0, 100.0
        pot = M.cylinder(H, D / 2, D / 2, 128) - M.cylinder(H, D / 2 - 2.4, D / 2 - 2.4, 128).translate((0, 0, 3.0))
        pot = pot - (M.cylinder(0.8, D / 2 + 1, D / 2 + 1, 128) - M.cylinder(0.8, D / 2 - 0.8, D / 2, 128))      # chamfered foot
        from .holders import wrap_on_cylinder
        cs = makers.centred(text2d.joined(words, s["font"], 22.0)[0])
        bb = cs.bounds()
        k = min(1.0, (math.pi * D * 0.42) / max(bb[2] - bb[0], 1e-6))
        cs = cs.scale((k, k))
        raised = wrap_on_cylinder(cs, D / 2, H * 0.5, 1.6)
        bumps = M()
        if rise > 0:
            glyph_w = (cs.bounds()[2] - cs.bounds()[0]) / max(len(words), 1)
            alt = CS.batch_boolean([cs ^ CS.square((glyph_w, 200)).translate((cs.bounds()[0] + i * glyph_w, -100))
                                    for i in range(1, len(words), 2)], ADD) if len(words) > 1 else CS()
            if not alt.is_empty():
                bumps = wrap_on_cylinder(alt, D / 2, H * 0.5, 1.6 + min(rise, 1.6))
        body = pot
        made.add(int(s["text_slot"]), _no_crumbs(raised + bumps), "name")
        made.notes.append(f"A pen pot {D:g} mm wide and {H:g} mm tall with the name standing out round its front. It prints standing up, "
                          "no supports.")
    made.add(int(s["slot"]), _no_crumbs(body), GADGETS[kind].lower())
    made.palette = palette([(s["slot"], "#3C82C4"), (s["text_slot"], "#FF4F91")])
    made.view = "front" if kind == "pot" else 0.4
    if rise > 0 and kind != "pot":
        made.notes.append(f"Bumpy letters: every other letter stands {rise:g} mm higher.")
    return made


# ---------------------------------------------------------------------------------------------------------- bookends
def bookends(s, output, folder=None, bed=None):
    from . import cutters, puzzle
    made = Made()
    g = fit()
    H = float(s["height"])
    t = 5.0
    if s["from"] == "name":
        cs = makers.centred(text2d.joined(str(s["text"]).strip() or "Books", s["font"], 40.0)[0])
        cs = cs.rotate(90.0)                                     # the name stands up along the panel
        cut = CS()
    else:
        path = puzzle.picture_path(s["picture"], folder)
        if path is None:
            made.warnings.append("I couldn't find the picture. Choose it again.")
            return made
        try:
            d = cutters.read_drawing(path, H, 1.6)
        except Exception:                                    # noqa: BLE001
            made.warnings.append("I couldn't find a shape in that picture. Use one bold shape on white.")
            return made
        cs, cut = d["outline"], d["lines"]
    b = cs.bounds()
    k = H / max(b[3] - b[1], 1e-6)
    cs, cut = cs.scale((k, k)), cut.scale((k, k))
    b = cs.bounds()
    cs, cut = cs.translate((-(b[0] + b[2]) / 2, -b[1])), cut.translate((-(b[0] + b[2]) / 2, -b[1]))
    b = cs.bounds()
    width = b[2] - b[0]
    foot_w, foot_d = max(width, 100.0), 90.0
    # the panel stands on a straight bottom edge with two tabs that slot into the foot
    edge = CS.square((foot_w, 8.0)).translate((-foot_w / 2, 0)) ^ cs.offset(30.0, ROUND)
    panel_cs = cs + CS.square((min(width, foot_w), 8.0)).translate((-min(width, foot_w) / 2, 0))
    tab_w = min(24.0, foot_w * 0.22)
    tabs = CS.batch_boolean([CS.square((tab_w, t)).translate((x - tab_w / 2, -t)) for x in (-foot_w * 0.25, foot_w * 0.25)], ADD)
    panel_cs = panel_cs + tabs
    panel = makers.soft_extrude(panel_cs, t, 0.0, 1.2)
    if not cut.is_empty():                                         # the picture's own lines carved 1 mm into the face
        panel = panel - makers.extrude(cut ^ cs.offset(-3.0, ROUND), 1.01, t - 1.0)
    foot = makers.soft_extrude(makers.rounded_rect(foot_w, foot_d, 6.0), t, 0.0, 1.5)
    for x in (-foot_w * 0.25, foot_w * 0.25):
        foot = foot - makers.extrude(makers.rounded_rect(tab_w + 2 * g, t + 2 * g, 0.5).translate((x, foot_d / 2 - 12.0)), t + 1, -0.5)
    made.add(int(s["slot"]), panel, "bookend 1: picture")
    made.add(int(s["slot"]), panel.mirror((1, 0, 0)).translate((foot_w + 12, 0, 0)), "bookend 2: picture")
    pb = panel.bounding_box()
    made.add(int(s["foot_slot"]), foot.translate((0, -foot_d / 2 - 14, 0)), "bookend 1: foot")
    made.add(int(s["foot_slot"]), foot.translate((foot_w + 12, -foot_d / 2 - 14, 0)), "bookend 2: foot")
    up = panel.rotate((90, 0, 0)).translate((0, foot_d / 2 - 12.0 + t / 2 + 0 * pb[0], t))
    made.preview = [(int(s["foot_slot"]), foot, "foot"), (int(s["slot"]), up.translate((0, 0, 0)), "picture panel, slotted in")]
    made.palette = palette([(s["slot"], "#39715A"), (s["foot_slot"], "#24272A")])
    made.view = 0.55
    made.notes.append(f"A pair of bookends {H:g} mm tall (the second mirrored): each is a picture panel whose two tabs push into the "
                      f"slots in its foot ({g:g} mm of room; a drop of glue makes it solid). All four pieces print flat, no supports.")
    made.notes.append("The books stand on the foot, so their weight holds the bookend up. A non-slip pad under the foot helps.")
    return made


# ---------------------------------------------------------------------------------------------------------- handy keychains
HANDY = {"minibox": "Mini box with a twist lid", "carabiner": "Carabiner (clip)"}


def handy_keychain(s, output):
    made = Made()
    g = moving_gap()
    if s["kind"] == "minibox":
        D, H = float(s["size"]), float(s["size"]) * 0.8
        wall, lid_h = 1.8, 8.0
        r = D / 2
        body = makers.soft_extrude(CS.circle(r, 96), H, 0.0, 1.0) - M.cylinder(H, r - wall, r - wall, 96).translate((0, 0, 1.6))
        # two lugs inside the lid ride in L-shaped grooves on the box's neck: push down, turn a quarter, it locks
        neck_r = r - wall - g - 1.4
        body = body - (M.cylinder(lid_h + 1, r + 1, r + 1, 96) - M.cylinder(lid_h + 1, r - 1.4, r - 1.4, 96)).translate((0, 0, H - lid_h))
        groove_d = 1.0
        for k in (0, 180):
            vert = M.cube((3.4, groove_d + 1, lid_h - 2.0)).translate((-1.7, r - 1.4 - groove_d, H - lid_h + 2.0)).rotate((0, 0, k))
            ring = (M.cylinder(3.4, r - 1.4 + 1, r - 1.4 + 1, 96) - M.cylinder(3.4, r - 1.4 - groove_d, r - 1.4 - groove_d, 96)).translate(
                (0, 0, H - lid_h + 2.0))
            wedge = makers.poly([(0.0, 0.0)] + [(2 * r * math.cos(math.radians(a)), 2 * r * math.sin(math.radians(a)))
                                                for a in np.linspace(90, 150, 8)])
            body = body - vert - (ring ^ makers.extrude(wedge, 10, H - lid_h)).rotate((0, 0, k))
        lid = makers.soft_extrude(CS.circle(r, 96), lid_h + 1.6, 0.0, 1.0) - M.cylinder(lid_h + 0.01, r - 1.4 + g, r - 1.4 + g, 96).translate((0, 0, 1.6))
        for k in (0, 180):
            lug = M.cube((2.6, 1.6, 2.4)).translate((-1.3, r - 1.4 + g - 1.6 + 0.4, 1.6 + lid_h - 2.4 - 0.8)).rotate((0, 0, k))
            lid = lid + lug
        loop = makers.extrude(CS.circle(4.0, 48) - CS.circle(2.2, 32), 3.0).translate((0, 0, 0))
        lid = lid + loop.translate((0, -r - 2.5, 0)) + makers.extrude(CS.square((3.0, 4.0)).translate((-1.5, -r - 1.5)), 3.0, 0)
        made.add(int(s["slot"]), body, "box")
        made.add(int(s["slot2"]), lid.translate((D + 8, 0, 0)), "lid (prints top down)")
        made.notes.append(f"A mini box {D:g} mm across for a pill, a coin or a SIM pin: the lid's two lugs slide down the box's grooves, "
                          f"then turn a quarter to lock ({g:.2f} mm of room). Box and lid print flat, no supports.")
    else:
        L, W, T = float(s["size"]) * 1.9, float(s["size"]) * 1.05, 8.0
        outer = makers.rounded_rect(L, W, W / 2)
        inner = makers.rounded_rect(L - 10, W - 10, (W - 10) / 2)
        ring = outer - inner
        gap_cs = CS.square((14.0, 6.0)).translate((L * 0.12 - 7, W / 2 - 6.0))
        frame = ring - gap_cs
        # the gate: a thin springy strip from one side of the opening, resting against the other side, so it only opens inwards
        gate_pts = [(L * 0.12 + 7 + 1.0, W / 2 - 4.8), (L * 0.12 - 7 - 0.6, W / 2 - 4.0)]
        gate = CS.batch_hull([CS.circle(0.9, 24).translate(gate_pts[0]), CS.circle(0.9, 24).translate(gate_pts[1])])
        gate = gate + CS.circle(1.4, 24).translate(gate_pts[0])
        stop = CS.square((2.0, 4.0)).translate((L * 0.12 - 7 - 2.2, W / 2 - 6.2))
        body = makers.soft_extrude(frame + stop, T, 0.0, 1.5) + makers.extrude(gate - (frame + stop).offset(0.0, ROUND) + (gate ^ frame), T - 2.0, 1.0)
        made.add(int(s["slot"]), body, "carabiner")
        made.notes.append(f"A carabiner {L:.0f} mm long for keys and bags (not for climbing or anything that holds a person). The gate "
                          "springs inwards; print it in PETG if you can, PLA works but can snap. It prints flat, no supports.")
    made.palette = palette([(s["slot"], "#FF7A28"), (s["slot2"], "#24272A")])
    made.view = 0.5
    return made


# ---------------------------------------------------------------------------------------------------------- the templates
TEMPLATES = {
    "fidget_spinner": {
        "title": "Hand spinner", "group": GROUP, "outputs": ["3d"], "build": fidget_spinner,
        "about": "A hand spinner for a 608 skateboard bearing: 2, 3 or 4 arms with coin weights, and caps with your initials.",
        "fields": [F("arms", "Arms", "choice", "3", options={"2": "Two", "3": "Three", "4": "Four"}),
                   MM("size", "Size", 85, 70, 110, step=5), CHOICE("coin", "Weights", "gbp1", {k: v[0] for k, v in COINS.items()}),
                   makers.TEXT("AB", "Initials on the caps"), makers.FONT(FONT),
                   SLOT("slot", "Spinner", 1), SLOT("cap_slot", "Caps", 2), SLOT("text_slot", "Initials", 3)]},
    "gyro_keychain": {
        "title": "Gyro keychain", "group": GROUP, "outputs": ["3d"], "build": gyro_keychain,
        "about": "Rings inside rings that spin through each other on cone pins, printed in one go: round, heart, star or square, "
                 "with a name in the middle and a keyring loop.",
        "fields": [CHOICE("shape", "Shape", "round", GYRO_SHAPES), MM("size", "Size", 55, 40, 80, step=1),
                   F("rings", "Rings", "number", 3, min=2, max=5, step=1), MM("band", "Ring width", 4.0, 3.0, 6.0, step=0.5),
                   makers.TEXT("Mia", "Name in the middle"), makers.FONT(FONT),
                   SLOT("slot", "Rings", 1), SLOT("slot2", "Every other ring", 2), SLOT("text_slot", "Name", 3)]},
    "name_gadget": {
        "title": "Name gadgets", "group": GIFTS, "outputs": ["3d"], "build": name_gadget,
        "about": "A name becomes a pencil topper, a cable tidy or a pen pot, with bumpy letters (every other letter a little higher).",
        "fields": [CHOICE("gadget", "Make", "topper", GADGETS), makers.TEXT("Mia", "Name"), makers.FONT(FONT),
                   MM("rise", "Bumpy letters (how much higher)", 2.0, 0, 3, step=0.5),
                   when(MM("pencil", "Pencil thickness", 7.5, 6, 9, step=0.1), gadget=["topper"]),
                   when(CHECK("hex", "Six-sided pencil", True), gadget=["topper"]),
                   SLOT("slot", "Colour", 1), SLOT("text_slot", "Second colour", 2)]},
    "bookends": {
        "title": "Bookends", "group": GIFTS, "outputs": ["3d"], "build": bookends, "needs_folder": True,
        "picture_style": "One bold, simple silhouette shape in solid black on plain white, chunky, no thin parts, no text.",
        "about": "A pair of bookends from a picture's silhouette (an owl, a cat, a castle) or a name: a picture panel that slots into "
                 "a foot the books stand on. Four flat pieces, no supports.",
        "fields": [CHOICE("from", "From", "picture", {"picture": "A picture's silhouette", "name": "A name"}),
                   when(F("picture", "Picture", "picture", "sample:rocket"), **{"from": ["picture"]}),
                   when(makers.TEXT("Books", "Name"), **{"from": ["name"]}), when(makers.FONT(FONT), **{"from": ["name"]}),
                   MM("height", "Height", 160, 100, 220, step=5),
                   SLOT("slot", "Picture panel", 1), SLOT("foot_slot", "Foot", 2)]},
    "handy_keychain": {
        "title": "Handy keychain", "group": GIFTS, "outputs": ["3d"], "build": handy_keychain,
        "about": "A useful keychain: a mini box with a twist lid (for a pill, a coin or a SIM pin) or a carabiner clip.",
        "fields": [CHOICE("kind", "Make", "minibox", HANDY), MM("size", "Size", 36, 28, 50, step=1),
                   SLOT("slot", "Colour", 1), SLOT("slot2", "Lid colour", 2)]},
}


def _join_library():
    makers.TEMPLATES.update(TEMPLATES)


_join_library()
