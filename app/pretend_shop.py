"""The maker library: a Pretend shop (an ice-cream counter and shop front that the Ice-cream shop goods fit), Build list 11.

A flat-pack kit: every panel prints flat, face up, with its decoration raised in other colours, and they slot together with
tabs sized from your measured push fit. The counter is a front, two sides and a top with holes the cones drop into and slots
for the lolly sticks; the shop front stands on the table behind it and is the counter's back (a gable with a roof line, the sign
with the shop's name, a door beside the counter, a menu board behind it); a striped awning with a scalloped edge goes into slots in
the shop front and rests on two striped posts at the counter's front corners.
Themes, palettes and decorations match the shop goods (shop_themes.json, pretend_shop_themes.json written by ChatGPT).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import manifold3d
import numpy as np

M = manifold3d.Manifold
CS = manifold3d.CrossSection
ROUND = manifold3d.JoinType.Round
T = 5.0                     # panel thickness
RAISE = 1.0                 # raised decoration
TAB_OUT = T                 # tabs stick out as far as the panel they go into is thick
COUNTER_H, COUNTER_D = 80.0, 80.0   # the counter: its top sits on 80 mm high panels and is 80 mm deep
AWNING_UP = 98.0           # the awning's underside above the counter top: room for a hand above the tallest scoop (88)
RETURN_D = 60.0            # the side walls go this far back from the shop front, so it reads as a building
WALL_H = 232.0             # the shop front, from the table to the peak; a topper stands on the peak (it prints flat, so it
                           # needs a 256 mm bed: 245 mm tall in all)


def _themes():
    goods = {t["id"]: t for t in json.loads(Path(__file__).with_name("shop_themes.json").read_text(encoding="utf-8"))["themes"]}
    look = {t["id"]: t for t in json.loads(Path(__file__).with_name("pretend_shop_themes.json").read_text(encoding="utf-8"))["themes"]}
    return {k: {**goods[k], "shop": look.get(k, {})} for k in goods}


def _rr(w, h, r):
    from . import makers
    return makers.rounded_rect(w, h, max(0.01, min(r, w / 2 - 0.01, h / 2 - 0.01)))


def _rect(x0, y0, x1, y1):
    return CS.square((x1 - x0, y1 - y0)).translate((x0, y0))


def _panel(outline, slot, name, details=()):
    """A flat panel (outline extruded T, top edges softened) with raised details [(slot, CrossSection, height above, name)]."""
    from . import makers
    parts = [(slot, makers.soft_extrude(outline, T, 0.0, 0.8), name)]
    for dslot, cs, h, dname in details:
        cs = cs ^ outline.offset(-1.2, ROUND) if cs is not None else None
        if cs is not None and not cs.is_empty():
            parts.append((dslot, makers.soft_extrude(cs, h + 0.01, T - 0.01, 0.4), dname))
    return parts


def _scallops(width, y, r, up=False):
    """A row of round scallops along a line at height y (hanging down, or standing up)."""
    n = max(3, int(round(width / (2 * r))))
    r = width / (2 * n)
    out = CS()
    for k in range(n):
        out = out + CS.circle(r, 32).translate((-width / 2 + r + 2 * r * k, y))
    return out ^ (_rect(-width / 2, y - r - 0.01, width / 2, y + 0.01) if not up else _rect(-width / 2, y - 0.01, width / 2, y + r + 0.01))


def _roof_line(style, width, y, depth):
    """The decorated top edge of the wall, as a band hanging down from y."""
    band = _rect(-width / 2, y - depth * 0.45, width / 2, y)
    if style.startswith("zig"):
        n = int(width // 18)
        pts = [(-width / 2, y - depth * 0.45)]
        for k in range(n + 1):
            x = -width / 2 + k * width / n
            pts.append((x, y - depth * (0.45 if k % 2 == 0 else 1.0)))
        pts += [(width / 2, y), (-width / 2, y)]
        return CS([pts]) + band
    if style.startswith("wave"):
        xs = np.linspace(-width / 2, width / 2, 120)
        pts = [(x, y - depth * (0.7 + 0.3 * math.sin(x / width * 2 * math.pi * 5))) for x in xs] + [(width / 2, y), (-width / 2, y)]
        return CS([pts]) + band
    if style.startswith("snow"):                          # drips of different lengths
        out = band
        x = -width / 2 + 8
        k = 0
        while x < width / 2 - 8:
            L = depth * (0.6 + 0.4 * ((k * 37) % 5) / 4)
            out = out + _rr(9.0, L * 2, 4.5).translate((x, y - depth * 0.45 - L * 0.5 + 4.5))
            x += 16
            k += 1
        return out ^ _rect(-width / 2, y - depth * 2, width / 2, y)
    return band + _scallops(width, y - depth * 0.45, depth * 0.55)


def _motif(kind, size):
    from . import dough_kit
    return dough_kit.motif(kind, size)


def _tabbed(outline, tabs):
    """An outline with tabs added: [(x0, y0, x1, y1)] rectangles."""
    out = outline
    for r in tabs:
        out = out + _rect(*r)
    return out


def _slots(cs, rects, g):
    for x0, y0, x1, y1 in rects:
        cs = cs - _rect(x0 - g, y0 - g, x1 + g, y1 + g)
    return cs


def _pattern(look, x0, x1, y0, y1):
    """The counter's pattern over a face (x0..x1 across, y0..y1 up), in its colour: [(slot, CrossSection, raise, name)]."""
    pat = look.get("counter_pattern", "stripes")
    slot = look.get("counter_pattern_colours", [7])[0]
    w, h = x1 - x0, y1 - y0
    face = _rr(w, h, 4.0).translate(((x0 + x1) / 2, (y0 + y1) / 2))
    if "stripe" in pat:
        n = max(3, int(round(w / 16.0)) | 1)               # an odd number of bands, so both ends are the counter's colour
        cs = CS()
        for k in range(1, n, 2):
            cs = cs + _rect(x0 + k * w / n, y0, x0 + (k + 1) * w / n, y1)
        return [(slot, cs ^ face, RAISE, "stripes")]
    if "dot" in pat:
        cs = CS()
        nx, ny = max(1, int(w // 22)), max(1, int(h // 26))
        for i in range(nx + 1):
            for j in range(ny):
                x = x0 + (i + (0.5 if j % 2 else 0.0)) * w / nx
                cs = cs + CS.circle(4.0, 24).translate((x, y0 + (j + 0.5) * h / ny))
        return [(slot, cs ^ face.offset(-4.0, ROUND), RAISE, "dots")]
    if "scallop" in pat:
        cs = _scallops(w, 0.0, 9.0).translate(((x0 + x1) / 2, y1))
        return [(slot, cs ^ face, RAISE, "scallops")]
    cs = _roof_line("zigzag" if "zig" in pat else "waves", w, 0.0, 18.0).translate(((x0 + x1) / 2, y1))
    return [(slot, cs ^ face, RAISE, "trim")]


def _sign(shape, w, h, x, y):
    if shape.startswith("arch"):
        return _rect(x - w / 2, y - h / 2, x + w / 2, y + h * 0.1) + CS.circle(1.0, 64).scale((w / 2, h * 0.4)).translate((x, y + h * 0.1))
    if shape.startswith("scallop"):
        sign = _rr(w, h, 6.0).translate((x, y))
        return sign + _scallops(w, 0.0, 4.0).translate((x, y - h / 2 + 0.5)) + _scallops(w, 0.0, 4.0, up=True).translate((x, y + h / 2 - 0.5))
    return _rr(w, h, h / 2).translate((x, y))


def pretend_shop(s, output, folder=None, bed=None):
    from . import calibrate, makers, project, shop_goods, text2d
    made = makers.Made()
    themes = _themes()
    theme = themes.get(s["theme"]) or next(iter(themes.values()))
    look = theme["shop"]
    bed = bed or (256.0, 256.0, 256.0)
    g = float(calibrate.current()["fit"])
    # Where everything goes, put together: x across, z up from the table, y from the front (negative) to the shop front's
    # face at y = 0. The shop front stands on the table; the counter is a box in front of it, the shop front its back.
    WW, HALL, RISE = float(s["width"]), WALL_H, 26.0
    CW = WW - 44.0                                         # the counter: narrower, so the door shows beside it
    X0 = -WW / 2 - 16.0                                    # ...sticking out a little past the shop front on the left
    X1 = X0 + CW
    xc = (X0 + X1) / 2
    D, H = COUNTER_D, COUNTER_H                            # the counter top is D deep, H up (its top face at H + T)
    yf = -D + 6.0                                          # the counter front's outer face (the top overhangs it by 6)
    yb = yf + T                                            # ... and its inner face, where the sides start
    Ls = -yb                                               # the sides' length, from the front to the shop front
    xl, xr = -WW / 2 + 6.0, X1 - 14.0 - T                  # the sides' left edges (inside the shop front's ends, which they slot into)
    side_z = [(15.0, 32.0), (50.0, 67.0)]
    AWN = H + T + AWNING_UP
    # ---------------------------------------------------------------- the counter front (drawn x across, v up; face to the front)
    fx0, fx1 = X0 + 4.0, X1 - 4.0
    front_tabs = [(xc + d - 12, H, xc + d + 12, H + TAB_OUT) for d in (-(fx1 - fx0) * 0.32, 0.0, (fx1 - fx0) * 0.32)]
    front = _rr(fx1 - fx0, H, 5.0).translate((xc, H / 2))
    side_slots_front = [(x, z0, x + T, z1) for x in (xl, xr) for z0, z1 in side_z]
    front = _slots(_tabbed(front, front_tabs), side_slots_front, g)
    deco = _pattern(look, fx0 + 8, fx1 - 8, 8, H - 8)
    cd = look.get("counter_decor")
    if cd:
        m = makers.centred(_motif(cd, 34.0)).translate((xc, H * 0.48))
        deco = [(sl, cs - m.offset(2.0, ROUND), h, n) for sl, cs, h, n in deco]
        deco.append((look.get("counter_decor_colour", 5), m, RAISE + 0.4, "decoration"))
    front_parts = _panel(front, look.get("counter", 1), "counter front", deco)
    # ---------------------------------------------------------------- a side (drawn u from the front to the shop front, v up)
    top_tab_u = [(Ls * 0.2, Ls * 0.2 + 18), (Ls * 0.62, Ls * 0.62 + 18)]
    side = _rr(Ls, H, 2.0).translate((Ls / 2, H / 2))
    side = _tabbed(side, [(-TAB_OUT, z0, 0.0, z1) for z0, z1 in side_z] + [(Ls, z0, Ls + TAB_OUT, z1) for z0, z1 in side_z]
                   + [(u0, H, u1, H + TAB_OUT) for u0, u1 in top_tab_u])
    side_parts = _panel(side, look.get("counter", 1), "counter side", _pattern(look, 8, Ls - 8, 8, H - 8))
    left_parts = [(sl, sol.mirror((1, 0, 0)), n) for sl, sol, n in side_parts]   # the left one is its mirror image
    # ---------------------------------------------------------------- the counter top (flat: x across, y front to back)
    top = _rr(CW, D, 5.0).translate((xc, -D / 2))
    top_back = [(xc + d - 16, 0.0, xc + d + 16, TAB_OUT) for d in (-CW * 0.25, CW * 0.25)]
    top = _tabbed(top, top_back)
    top_slots = [(x0, yf, x1, yb) for x0, _, x1, _ in front_tabs] + [(x, yb + u0, x + T, yb + u1) for x in (xl, xr) for u0, u1 in top_tab_u]
    top = _slots(top, top_slots, g)
    scoop_d, sink = 50.0, 45.0
    n_cones = max(0, min(int(s["cone_holes"]), int((CW - 82.0) // 52.0) + 1))
    r_hole = shop_goods.cone_radius_at(scoop_d, sink) + g + 0.2
    cone_x = [xc + (-(n_cones - 1) / 2 + k) * 52.0 for k in range(n_cones)]
    y_cone = -30.0
    for x in cone_x:
        top = top - CS.circle(r_hole, 64).translate((x, y_cone))
    n_sticks = int(s["stick_slots"])
    reach_x = CW / 2 - 45.0                                # the outer lollies stay clear of the posts
    while n_sticks > 1 and 2 * reach_x / (n_sticks - 1) < 14.0:
        n_sticks -= 1
    pitch = min(30.0, 2 * reach_x / (n_sticks - 1)) if n_sticks > 1 else 0.0
    stick_x = [xc + (-(n_sticks - 1) / 2 + k) * pitch for k in range(n_sticks)]
    y_stick = yb + 9.0
    for x in stick_x:
        top = top - _rect(x - 3.0 - g, y_stick - 1.5 - g, x + 3.0 + g, y_stick + 1.5 + g)
    post_xy = [(X0 + 9.0, -D + 7.0), (X1 - 9.0, -D + 7.0)]
    pin_d = 5.0
    rim = _rr(CW, D, 5.0).translate((xc, -D / 2)) - _rr(CW - 7.0, D, 2.0).translate((xc, -D / 2 + 3.5))
    for px, py in post_xy:
        rim = rim - CS.circle(7.5, 32).translate((px, py))
    top_parts = _panel(top, look.get("counter", 1), "counter top", [(look.get("rim", 7), rim, 1.5, "rim")])
    for px, py in post_xy:
        top_parts.append((look.get("counter", 1), M.cylinder(6.0, pin_d / 2, pin_d / 2 - 0.4, 32).translate((px, py, T - 0.01)), "post pin"))
    # ---------------------------------------------------------------- the shop front (drawn x across, v up from the table)
    eave = HALL - RISE
    wall = CS([[(-WW / 2, 0), (WW / 2, 0), (WW / 2, eave), (0, HALL), (-WW / 2, eave)]])
    wall = wall.offset(-4.0, ROUND).offset(4.0, ROUND, circular_segments=32)
    aw_t = 4.0
    awn_tabs = [(xc + d - 15, xc + d + 15) for d in (-CW * 0.25, CW * 0.25)]
    wall_slots = [(x, z0, x + T, z1) for x in (xl, xr) for z0, z1 in side_z]
    wall_slots += [(x0, H, x1, H + T) for x0, _, x1, _ in top_back]
    wall_slots += [(x0, AWN, x1, AWN + aw_t) for x0, x1 in awn_tabs]
    xrw, xlw = WW / 2 - 3.5 - T, -WW / 2 + 3.5          # the side walls' left edges, just in from the shop front's ends
    ret_z = [(72.0, 84.0), (110.0, 140.0), (165.0, 190.0)]   # clear of the counter's own slots below
    wall_slots += [(x, z0, x + T, z1) for x in (xlw, xrw) for z0, z1 in ret_z]
    wall = _slots(wall, wall_slots, g)
    wd = []
    name = str(s["name"] or look.get("name", "Ice Cream"))[:24]
    sign_w, sign_h = WW * 0.53, 26.0
    sign_y = AWN + 6.0 + sign_h / 2
    sign = _sign(look.get("sign_shape", "rounded"), sign_w, sign_h, 0.0, sign_y)
    words = text2d.text_shape(name.upper(), s["font"], 14.0)
    if not words.is_empty():
        k = min(1.0, (sign_w - 18) / max(makers.size_of(words)[0], 1e-6))
        words = makers.centred(makers.sturdy(words, 1.0)).scale((k, k)).translate((0, sign_y))
    decor = []
    cols = look.get("wall_decor_colours", [5, 5])
    for k, kind in enumerate(look.get("wall_decor", [])[:2]):
        if k == 0:                                         # the first stands on the gable's peak, like a star on a tree
            m = makers.centred(_motif(kind, 26.0)).translate((0, HALL - 2.0))
            wall = wall + m.offset(2.0, ROUND)
            decor.append((cols[0], m, RAISE + 0.4, "topper"))
            continue
        x = sign_w / 2 + (WW / 2 - sign_w / 2) / 2         # the second beside the sign, on the door's side
        roof_at = eave + RISE * (1 - abs(x) / (WW / 2))     # the wall's top edge above it
        m = makers.centred(_motif(kind, 28.0)).translate((x, min(sign_y - 2.0, roof_at - 34.0)))
        decor.append((cols[min(k, len(cols) - 1)], m, RAISE + 0.4, "decoration"))
    slope = math.atan2(RISE, WW / 2)
    L = math.hypot(WW / 2, RISE) + 30.0
    roof = CS()
    for sx in (-1, 1):                                     # the roof line runs down both slopes, tucked behind the sign
        band = _roof_line(look.get("roof_style", "scallops"), L, 0.0, 20.0).rotate(math.degrees(-sx * slope))
        roof = roof + band.translate((sx * WW / 4, (HALL + eave) / 2))
    roof = (roof ^ wall.offset(-1.0, ROUND)) - sign.offset(2.0, ROUND)
    for _, m, _, _ in decor:
        roof = roof - m.offset(2.0, ROUND)
    wd.append((look.get("roof", 7), roof, RAISE, "roof line"))
    # beside the counter: a door with a little window, and a round window above it
    xd = (X1 + 4.0 + xrw - 3.0) / 2                         # between the counter and the side wall's slots
    dw, dh = min(42.0, xrw - 3.0 - X1 - 4.0 - 10.0), 104.0
    door = _rect(xd - dw / 2, 0, xd + dw / 2, dh - dw / 2) + CS.circle(dw / 2, 48).translate((xd, dh - dw / 2))
    pane = _rr(dw - 14, 26.0, 4.0).translate((xd, dh - dw / 2 - 4))
    knob = CS.circle(3.0, 24).translate((xd + dw / 2 - 8, dh * 0.45))
    door_frame = door.offset(4.0, ROUND) - door
    rw = CS.circle(16.0, 48).translate((xd, dh + 34.0))
    rw_frame = (rw.offset(2.5, ROUND) - rw) + _rect(xd - 1.6, dh + 18, xd + 1.6, dh + 50) + _rect(xd - 16, dh + 32.4, xd + 16, dh + 35.6)
    pane_bars = _rect(xd - 1.4, dh - dw / 2 - 17, xd + 1.4, dh - dw / 2 + 9) + _rect(xd - (dw - 14) / 2, dh - dw / 2 - 5.4, xd + (dw - 14) / 2, dh - dw / 2 - 2.6)
    wd.append((look.get("door", 8), door - pane.offset(1.0, ROUND) - knob.offset(1.0, ROUND), RAISE + 0.5, "door"))
    wd.append((look.get("frames", 5), door_frame + rw_frame + (pane_bars ^ pane), RAISE + 0.8, "window frames"))
    wd.append((look.get("panes", 7), (pane + rw) - rw_frame - pane_bars, 0.4, "window panes"))
    wd.append((look.get("frames", 5), knob, RAISE + 1.2, "door knob"))
    # behind the counter, under the awning: a menu board with three little ice creams in the flavour colours
    bw, bh, by = 84.0, 52.0, H + T + 52.0
    board = _rr(bw, bh, 6.0).translate((xc, by))
    cones_cs, scoops_cs = CS(), []
    for k in range(3):
        cx = xc + (k - 1) * 24.0
        cones_cs = cones_cs + CS([[(cx - 6.5, by + 2.0), (cx + 6.5, by + 2.0), (cx, by - 18.0)]]).offset(1.0, ROUND)
        scoops_cs.append(CS.circle(8.0, 32).translate((cx, by + 8.5)))
    menu = text2d.text_shape("MENU", makers.SMALL_FONT, 7.0)
    if not menu.is_empty():
        menu = makers.centred(makers.sturdy(menu, 1.0)).translate((xc, by + 20.5))
    wd.append((6, board, RAISE, "menu board"))
    wd.append((4, cones_cs, RAISE + 0.6, "menu cones"))
    for k in range(3):
        wd.append((k + 1, scoops_cs[k], RAISE + 0.6, "menu scoops"))
    if not menu.is_empty():
        wd.append((7, menu, RAISE + 0.6, "menu words"))
    wd.append((look.get("sign", 5), sign - (words.offset(0.01, ROUND) if not words.is_empty() else CS()), RAISE, "sign"))
    if not words.is_empty():
        wd.append((look.get("letters", 7), words, RAISE + 1.0, "name"))
    wd += decor
    wall_parts = _panel(wall, look.get("wall", 4), "shop front", wd)
    # ---------------------------------------------------------------- the awning (flat, as it sits: y from the shop front forward)
    n_st = int(look.get("stripes", 8))
    reach = D + 3.0
    aw = _rect(X0, -reach, X1, 0.0) + _scallops(CW, 0.0, CW / n_st / 2).translate((xc, -reach))   # one scallop per stripe
    aw = _tabbed(aw, [(x0, 0.0, x1, T) for x0, x1 in awn_tabs])
    for px, py in post_xy:
        aw = aw - CS.circle(pin_d / 2 + g, 32).translate((px, py))
    stripes_a, stripes_b = CS(), CS()
    for k in range(n_st):
        band = _rect(X0 + k * CW / n_st, -reach - 30, X0 + (k + 1) * CW / n_st, T + 1)
        if k % 2 == 0:
            stripes_a = stripes_a + band
        else:
            stripes_b = stripes_b + band
    awning_parts = [(look.get("awning_a", 5), makers.soft_extrude(aw ^ stripes_a, aw_t, 0.0, 0.8), "awning"),
                    (look.get("awning_b", 7), makers.soft_extrude(aw ^ stripes_b, aw_t, 0.0, 0.8), "awning stripes")]
    # ---------------------------------------------------------------- a side wall (drawn u from the shop front back, v up)
    HR, drop = eave - 8.0, 34.0                           # its top slopes down towards the back, like the roof would
    ret = CS([[(0, 0), (RETURN_D, 0), (RETURN_D, HR - drop), (0, HR)]]).offset(-3.0, ROUND).offset(3.0, ROUND, circular_segments=24)
    ret = _tabbed(ret, [(-TAB_OUT, z0, 0.0, z1) for z0, z1 in ret_z])
    band = _roof_line(look.get("roof_style", "scallops"), math.hypot(RETURN_D, drop) + 20, 0.0, 20.0)
    band = band.rotate(-math.degrees(math.atan2(drop, RETURN_D))).translate((RETURN_D / 2, HR - drop / 2))
    rd = [(look.get("roof", 7), band, RAISE, "roof line")]
    wy = HR - drop - 46.0
    sw = _rr(30.0, 40.0, 5.0).translate((RETURN_D / 2, wy))
    sw_frame = (sw.offset(3.0, ROUND) - sw) + _rect(RETURN_D / 2 - 1.5, wy - 20, RETURN_D / 2 + 1.5, wy + 20) + \
        _rect(RETURN_D / 2 - 15, wy - 1.5, RETURN_D / 2 + 15, wy + 1.5)
    rd += [(look.get("frames", 5), sw_frame, RAISE + 0.8, "window frames"), (look.get("panes", 7), sw - sw_frame, 0.4, "window panes")]
    return_parts = _panel(ret, look.get("wall", 4), "side wall", rd)
    return_left = [(sl, sol.mirror((1, 0, 0)), n) for sl, sol, n in return_parts]
    # ---------------------------------------------------------------- a post (stands up; a socket below, a pin on top)
    post_h, post_r = AWN - (H + T), 6.0
    half = CS.circle(post_r, 48) ^ _rect(-post_r - 1, 0, post_r + 1, post_r + 1)
    twist = 360.0 * post_h / 40.0
    pb = half.rotate(180).extrude(post_h, int(twist / 3.0) + 1, twist)   # fine steps, so the colours meet cleanly
    pa = M.cylinder(post_h, post_r - 0.05, post_r - 0.05, 48) - pb
    socket = M.cylinder(6.6, pin_d / 2 + g, pin_d / 2 + g, 32).translate((0, 0, -0.01))
    top_pin = M.cylinder(aw_t - 0.4, pin_d / 2, pin_d / 2 - 0.3, 32).translate((0, 0, post_h - 0.01))
    post_parts = [(look.get("post_a", 5), (pa - socket) + top_pin, "post"), (look.get("post_b", 7), pb - socket, "post stripe")]
    # ---------------------------------------------------------------- plates
    items = []

    def item(name_, parts, qty=1):
        items.append({"id": name_, "solids": [M.batch_boolean([p[1] for p in parts], manifold3d.OpType.Add)], "qty": qty,
                      "colored": [(p[0], p[1]) for p in parts]})
    item("Shop front", wall_parts)
    item("Counter front", front_parts)
    item("Counter top", top_parts)
    item("Counter side (right)", side_parts)
    item("Counter side (left)", left_parts)
    item("Awning", awning_parts)
    item("Side wall (right)", return_parts)
    item("Side wall (left)", return_left)
    item("Post", post_parts, 2)
    plates = project.pack(items, bed)
    made.plates = []
    for n, pl in enumerate(plates):
        objs = [{"name": c["name"], "parts": [(slot, sol, c["name"]) for slot, sol in c["colored"]]} for c in pl["colored"]]
        made.plates.append({"id": f"plate{n + 1}", "title": f"Plate {n + 1}", "objects": objs})
    made.solids = [part for pl in made.plates for o in pl["objects"] for part in o["parts"]]
    # ---------------------------------------------------------------- the picture: put together, with some goods in it
    shown = []
    upright = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0]], float)    # (x, y, z) -> (x, -z, y): face to the front
    for sl, sol, n in front_parts:
        shown.append((sl, sol.transform(upright).translate((0, yb, 0)), n))
    for sl, sol, n in wall_parts:
        shown.append((sl, sol.transform(upright).translate((0, T, 0)), n))
    right = np.array([[0, 0, 1, xr], [1, 0, 0, yb], [0, 1, 0, 0]], float)     # (u, v, w) -> (xr + w, yb + u, v)
    left = np.array([[0, 0, -1, xl + T], [-1, 0, 0, yb], [0, 1, 0, 0]], float)   # mirrored print: (u, v, w) -> (xl + T - w, yb - u, v)
    shown += [(sl, sol.transform(right), n) for sl, sol, n in side_parts]
    shown += [(sl, sol.transform(left), n) for sl, sol, n in left_parts]
    shown += [(sl, sol.translate((0, 0, H)), n) for sl, sol, n in top_parts]
    shown += [(sl, sol.translate((0, 0, AWN)), n) for sl, sol, n in awning_parts]
    shown += [(sl, sol.transform(np.array([[0, 0, 1, xrw], [1, 0, 0, T], [0, 1, 0, 0]], float)), n) for sl, sol, n in return_parts]
    shown += [(sl, sol.transform(np.array([[0, 0, -1, xlw + T], [-1, 0, 0, T], [0, 1, 0, 0]], float)), n) for sl, sol, n in return_left]
    for px, py in post_xy:
        shown += [(sl, sol.translate((px, py, H + T)), n) for sl, sol, n in post_parts]
    try:                                                   # some shop goods in it: cones with scoops, lollies on sticks
        th = shop_goods._themes()[theme["id"]]
        cone_solid, cone_h = shop_goods.cone(scoop_d)
        in_use = cone_solid.rotate((180, 0, 0)).translate((0, 0, cone_h))
        kinds = [("character", c) for c in th["characters"]] + [("drip", None)] * 3
        tip_z = H + T - sink
        for k, x in enumerate(cone_x):
            shown.append((4, in_use.translate((x, y_cone, tip_z)), "cone (shop goods)"))
            kind, ch = kinds[k % len(kinds)]
            for sl, sol, n in shop_goods.scoop(scoop_d, ch["dome"] if ch else 1 + k % 3, kind, ch, seed=k + 1):
                shown.append((sl, sol.translate((x, y_cone, tip_z + cone_h)), n + " (shop goods)"))
        for k, x in enumerate([stick_x[0], stick_x[-1]] if len(stick_x) > 1 else stick_x):
            kind = th["lollies"][k % len(th["lollies"])]
            lol = shop_goods.lolly(shop_goods.lolly_shape(kind), 56.0, th.get("lolly_slots", [1, 2])[k % 2], 7, g)
            lb = lol[0][1].bounding_box()
            st = shop_goods.stick().rotate((0, 0, 90))                         # along y, 3 mm thick, 17 mm up into its pocket
            sb = st.bounding_box()
            st = st.translate((-(sb[0] + sb[3]) / 2 + (lb[0] + lb[3]) / 2, lb[1] + 17.0 - sb[4], 1.5 - sb[2]))
            up = 22.0                                                          # stick showing above the counter top
            for sl, sol, n in lol + [(4, st, "stick")]:
                m = sol.transform(upright)
                shown.append((sl, m.translate((x - (lb[0] + lb[3]) / 2, y_stick + 3.0, H + T + up - lb[1])), n + " (shop goods)"))
    except Exception:                                      # noqa: BLE001 - the picture is a nice extra
        pass
    made.preview = shown
    made.view = 0.62
    made.palette = [c["hex"] for c in theme["palette"]]
    made.notes.append(f"A {theme['name']} ice-cream shop, {WW:g} mm wide and {HALL:g} mm tall: a counter with {n_cones} hole"
                      f"{'s' if n_cones != 1 else ''} for cones and {n_sticks} slot{'s' if n_sticks != 1 else ''} for lollies, a shop "
                      f"front with the sign \"{name}\", a door and a menu board, side walls, and a striped awning on two posts. It matches the "
                      "Ice-cream shop goods in the same theme (50 mm scoops, 56 mm lollies).")
    made.notes.append(f"Every panel prints flat, face up, with its decoration raised in other colours (colour changes at {T:g} mm); "
                      f"the posts print standing up. {len(plates)} plate{'s' if len(plates) != 1 else ''}, no supports. The shop "
                      "front is the biggest piece and needs most of a 256 mm bed.")
    made.notes.append("To build it: push the two side walls' tabs into the slots near the shop front's ends, from behind. Then "
                      "push the counter sides' front tabs into the counter front, and their back tabs into the shop front. "
                      "Drop the counter top onto all the tabs, with its back tabs in the shop front. Slide the awning's tabs into the "
                      "slots above the counter, and stand the posts on the pins at the counter's front corners, under the awning's "
                      f"holes. The slots are your {g:g} mm push fit, so it holds without glue; a dab of glue makes it permanent.")
    if any(p.get("too_big") for p in plates):
        made.warnings.append(f"The shop front ({WW:g} x {HALL:g} mm) is bigger than your printer's {bed[0]:g} x {bed[1]:g} mm bed. "
                             "Make the shop narrower, or use a bigger printer.")
    return made


def _join():
    from . import makers
    from .makers import F
    themes = _themes()
    makers.TEMPLATES["pretend_shop"] = {
        "title": "Pretend shop", "group": "Dollhouses and toys", "outputs": ["3d"], "build": pretend_shop, "needs_folder": True,
        "about": "An ice-cream shop to play in: a counter with holes the cones drop into and slots for lollies, a shop front with "
                 "your shop's name on the sign, a door and a menu board, and a striped scalloped awning on two posts. Flat panels "
                 "that slot together; it matches the Ice-cream shop goods.",
        "fields": [F("theme", "Theme", "choice", next(iter(themes)), options={k: t["name"] for k, t in themes.items()}),
                   F("name", "The shop's name (on the sign)", "text", ""),
                   F("font", "Font for the sign", "font", "Fredoka Bold"),
                   F("width", "Shop width", "mm", 230.0, min=200.0, max=236.0, step=2.0),
                   F("cone_holes", "Holes for cones", "number", 3, min=0, max=3, step=1),
                   F("stick_slots", "Slots for lollies", "number", 5, min=0, max=6, step=1)]}


_join()
