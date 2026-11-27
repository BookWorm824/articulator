"""Dollhouse furniture with drawers that really pull out (research/dollhouse-furniture-hot-now.md, 21 November 2026).

Sized for the dollhouse maker's rooms: animal figures about 7.5 cm tall (the most popular printed size), 1:24 or 1:12 dolls.
Every piece with drawers is built the way the best printed ones are:

  the case prints lying on its back (a flat back on the bed, shelves standing up, so nothing needs supports);
  each drawer is its own print, standing on its floor with its open top up, and slides in with no glue;
  the drawer's front is a little bigger than its opening, so it stops when it is pushed in; it pulls right out for play;
  gaps are in millimetres and never grow or shrink with the size: your push-fit gap plus 0.15 mm each side and over the
  top (0.30 mm to start), 0.2 mm underneath where it rides on the shelf, and 0.5 mm behind it;
  walls follow the research's table for each size (at 7.5 cm figures: case 1.6 mm, drawer sides 0.9, drawer floor 0.8);
  the pull is a finger groove, or a round knob printed on its own that pushes into a 1.8 mm hole (or a bit of 1.75 mm filament).

Anything standing up off a top (a tap, a mirror, a pillow) runs all the way to the back, so it sits on the bed when the
case prints on its back. Tables print upside down, chairs standing up.
The looks (colours, legs, fronts, pulls) were written by ChatGPT to match each house style: furniture_styles.json.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import manifold3d
import numpy as np

from . import doorpins, furniture_look as fl, makers
from .dollhouse import box, matrix, rect, union3
from .makers import CHECK, CHOICE, MM, SLOT, Made, when

M = manifold3d.Manifold
CS = manifold3d.CrossSection
GROUP = "Dollhouses and toys"
SCALE = {"critter": 1.0, "doll24": 0.75, "doll12": 1.5}       # 7.5 cm figures are about 1:18
SIZE_WORDS = {"critter": "animal figures about 7.5 cm tall", "doll24": "1:24 half-scale dolls", "doll12": "1:12 dolls"}
# case wall, shelf, drawer sides and back, drawer floor, drawer front, front past the opening, gap between two fronts
WALLS = {"doll24": (1.2, 1.2, 0.8, 0.6, 1.2, 0.8, 0.4),
         "critter": (1.6, 1.2, 0.9, 0.8, 1.6, 1.0, 0.5),
         "doll12": (2.0, 1.6, 1.2, 1.0, 2.0, 1.5, 0.6)}
FIT_EXTRA = {"tight": 0.05, "normal": 0.15, "loose": 0.30}    # on top of your push-fit gap: 0.20 / 0.30 / 0.45 mm to start
UNDER, BEHIND = 0.2, 0.5
PEG_D, PEG_HOLE, FILAMENT_HOLE = 1.6, 1.8, 1.9
STYLES_FILE = Path(__file__).with_name("furniture_styles.json")


def looks() -> list:
    try:
        return json.loads(STYLES_FILE.read_text(encoding="utf-8"))["looks"]
    except (OSError, ValueError, KeyError):
        return [{"house_id": "plain", "name": "Plain", "why": "", "body": {"name": "White", "hex": "#F2F2EE"},
                 "fronts": {"name": "Blue", "hex": "#3D9DD6"}, "top": {"name": "Brown", "hex": "#8A5A3B"},
                 "knobs": {"name": "Gold", "hex": "#C9A227"}, "bedding": {"name": "Pink", "hex": "#F2B8C6"},
                 "legs": "plinth", "fronts_style": "plain", "pull": "finger_groove"}]


def look(house_id):
    every = looks()
    return next((lk for lk in every if lk["house_id"] == house_id), every[0])


def fit():
    from . import calibrate
    return float(calibrate.current().get("fit", 0.15))


LEGACY = {"plinth": "plinth", "panel_sides": "panel_sides", "plain": "inset_plain", "framed": "recessed", "two_grooves": "beadboard",
          "round_knob": "knob", "finger_groove": "groove"}
FROM_LOOK = {"crisp_1mm": "crisp", "soft_2mm": "soft", "chunky_4mm": "chunky", "plinth_recessed": "plinth", "short_round_pegs": "legs_round",
             "tapered_splayed_pegs": "legs_tapered", "turned_pegs": "legs_turned", "panel_sides_arched": "panel_sides",
             "inset_recessed_panel": "recessed", "raised_bevel_panel": "raised", "arched_panel": "arched", "inset_plain": "inset_plain",
             "beadboard": "beadboard", "mushroom_knob": "knob", "pill_bar": "pill", "cup_pull": "cup", "finger_groove": "groove"}


class Kit:
    """Sizes for one maker run: the scale, the walls for that size and the gaps (never scaled), and the look's choices."""

    def __init__(self, s):
        who = s["who"]
        if who == "own":
            self.k = float(s["room_h"]) / 130.0
            who = "doll24" if self.k < 0.87 else "doll12" if self.k > 1.25 else "critter"
            self.fits = "your own figures"
        else:
            self.k = SCALE.get(who, 1.0)
            self.fits = SIZE_WORDS.get(who, SIZE_WORDS["critter"])
        self.case, self.shelf, self.side, self.floor, self.front, self.over, self.front_gap = WALLS[who]
        self.g = fit() + FIT_EXTRA.get(s["fit"], 0.15)
        lk = s["_look"]
        want = lk.get("wanted", {})

        def pick(key, want_key, default):
            if s.get(key, "style") != "style":
                return LEGACY.get(s[key], s[key])
            return FROM_LOOK.get(want.get(want_key), LEGACY.get(lk.get(key if key != "fronts" else "fronts_style"), default))
        self.edges = pick("edges", "furniture_edges", "soft")
        self.legs = pick("legs", "furniture_legs", "plinth")
        self.fronts = pick("fronts", "furniture_fronts_style", "recessed")
        self.pull = pick("pull", "furniture_pull", "knob")
        if self.edges == "chunky":
            self.case = max(self.case, round(2.4 * min(1.0, self.k) + 0.4 * max(0.0, self.k - 1.0), 2))
        self.r = min(fl.EDGES.get(self.edges, 2.0) * self.k, fl.max_radius(self.case))
        self.top_edge = want.get("furniture_top_edge", "rounded")
        self.crown = bool(want.get("crown", False))
        self.bedding = want.get("bedding_style", "plain_soft")
        self.headboard = want.get("headboard", "rounded_panel")
        self.over = max(self.over, 1.6 * self.k) if self.top_edge != "square_overhang" else self.over * 1.4


# ----------------------------------------------------------------------------
# A case of drawers
# ----------------------------------------------------------------------------
def cabinet(kit, W, D, H, columns, base=None, top=None, splash=0.0, legs=None, handles=False):
    """A piece with drawers, standing in the room: x across, y from the front (0) to the back, z up.
    columns: [(share of the width, [row kinds from the bottom])]; a row is a kind, or (kind, share of the height). Kinds: "d" a
    drawer, "o" open, "dl" / "dr" a door hinged on the left / right, "dd" a pair of doors.
    top: None, "sink", "hob" or "basin". Returns {"case": [(part, solid)], "drawers": [...], "doors": [...], "legs": [...]}.
    The case's corners are rounded (kit.r) and so are the edges round its front; it stands on a plinth set back, on side
    panels with an arch, or on legs that print on their own; tall pieces get a crown under the top."""
    k = kit.k
    ct, st = kit.case, kit.shelf
    legs = legs or kit.legs
    on_legs = legs.startswith("legs")
    if on_legs and (base is None or base < 5 * k):
        zb = min(12 * k, max(5 * k, 0.18 * H))
    else:
        zb = (4.0 * k) if base is None else base
    bottom = max(ct, fl.LEG_PEG_LEN + 0.9) if on_legs and zb > 0 else ct
    pins = doorpins.pins_for(k)
    top_len, bot_len, lift = pins
    over_door = top_len + 0.6 + 0.8          # plastic over a door, for its top pin's hole
    under_door = bot_len + 0.5               # and under it, for the bottom pin's
    is_door = lambda kind: kind in ("dl", "dr", "dd")                                    # noqa: E731
    rows_of = [[(r, 1.0) if isinstance(r, str) else (r[0], float(r[1])) for r in rows] for _, rows in columns]
    top_t = max(2.0, ct * 1.25, 2.2 * min(k, 1.2)) if top is None else max(3.0, 3.5 * k)
    crown_h = max(2.0, 2.6 * k) if kit.crown and H >= 70 * k and top is None else 0.0
    if any(is_door(rows[-1][0]) for rows in rows_of):
        top_t = max(top_t, over_door - crown_h)
    zt = H - top_t - crown_h
    ov = kit.over
    r = kit.r
    body = _on_face(fl.rounded(0, zb, W, zt, r), D, D)
    cuts, openings = [], []
    shares = [c[0] for c in columns]
    inner_w = W - 2 * ct - (len(columns) - 1) * st
    x = ct
    for (share, _), rows in zip(columns, rows_of):
        w = inner_w * share / sum(shares)
        gaps = []
        for i in range(len(rows) - 1):
            below, above = is_door(rows[i][0]), is_door(rows[i + 1][0])
            gaps.append(over_door + under_door - 0.4 if below and above else over_door if below else max(st, under_door) if above else st)
        inner_h = zt - (zb + bottom) - sum(gaps)
        z = zb + bottom
        for i, (kind, hs) in enumerate(rows):
            h = inner_h * hs / sum(f for _, f in rows)
            cuts.append(box(x, -1, z, x + w, D - ct, z + h))
            openings.append({"x0": x, "x1": x + w, "z0": z, "z1": z + h, "kind": kind,
                             "outer_l": x <= ct + 1e-6, "outer_r": x + w >= W - ct - 1e-6, "top": i == len(rows) - 1})
            z += h + (gaps[i] if i < len(gaps) else 0.0)
        x += w + st
    body = body - union3(cuts)
    # the edges round the front (and round each opening) rounded over, as the case prints: on its back, front face up
    body = _soften_front(body, D, min(1.0 * k, 0.45 + r * 0.2))
    if kit.top_edge == "bullnose_with_shadow_groove":                  # a thin shadow line under the top
        body = body - box(-1, -1, zt - 0.9, W + 1, 0.5, zt - 0.35)
    doors, door_cuts = [], []
    for o in openings:
        if is_door(o["kind"]):
            made = hang_doors(kit, o, pins, handle=handles)
            body = body - made["cut"] + made["stops"]
            door_cuts.append(made["cut"])
            doors += made["doors"]
    parts = [("body", body)]
    leg_parts = []
    if zb > 0:
        if legs == "panel_sides":
            arch_r = min(0.42 * D, zb * 2.2)
            panel = rect(0, 0, D, zb + 0.01) - (CS.circle(arch_r, 64).scale((1.0, zb * 0.7 / arch_r)).translate((D / 2, 0)))
            sides = [fl._along_x(panel, 0, ct), fl._along_x(panel, W - ct, W)]
            parts.append(("body", union3(sides + [box(ct - 0.01, D - ct, 0, W - ct + 0.01, D, zb + 0.01)])))
        elif on_legs:
            spots = fl.leg_spots(W, D, k)
            hole_d = fl.PEG_LEG_D + fl.LEG_HOLE_EXTRA
            body = body - union3([M.cylinder(fl.LEG_PEG_LEN + 0.4, hole_d / 2, hole_d / 2, 24).translate((sx, sy, zb - 0.01)) for sx, sy in spots])
            parts[0] = ("body", body)
            leg_parts = [{"kind": legs, "height": zb, "at": spot} for spot in spots]
        else:
            inset = max(1.5, 1.8 * k)
            plan = fl.rounded(inset, inset, W - inset, D + r + 2, min(r, inset)) ^ rect(inset - 1, inset - 1, W - inset + 1, D)
            parts.append(("body", plan.extrude(zb + 0.01)))
    # the top: overhanging, with rounded front corners and the edge the style wants; a crown under it on tall pieces
    plan = fl.rounded(-ov, -ov, W + ov, D + r + ov + 2, r + ov) ^ rect(-ov - 1, -ov - 1, W + ov + 1, D)
    zs = zt + crown_h
    slab = plan.extrude(top_t + 0.01).translate((0, 0, zs - 0.01))
    soft = {"rounded": min(0.9 * k, top_t * 0.35), "bullnose_with_shadow_groove": top_t * 0.48, "square_overhang": 0.0}.get(kit.top_edge, 0.6)
    if soft > 0.05:
        slab = _round_front(slab, -ov, -ov, W + ov, D, zs + top_t, soft)
    if crown_h:
        co = max(1.0, 1.2 * k)
        lower = (fl.rounded(0, 0, W, D + r + 2, r) ^ rect(-1, -1, W + 1, D)).extrude(0.01).translate((0, 0, zt - 0.01))
        upper = (fl.rounded(-co, -co, W + co, D + r + co + 2, r + co) ^ rect(-co - 1, -co - 1, W + co + 1, D)).extrude(0.01).translate((0, 0, zs))
        crown = M.batch_hull([lower, upper])
        if door_cuts:
            crown = crown - union3(door_cuts)
        parts.append(("top", crown))
    extras = []
    zt_top = zs                                    # where the worktop's underside is
    if top in ("sink", "basin"):
        bw, bd = (0.38 * W, 0.5 * D) if top == "sink" else (0.5 * W, 0.52 * D)
        cx, cy = (0.32 * W if top == "sink" else 0.5 * W), 0.45 * D
        shape = CS.square((bw, bd), True) if top == "sink" else CS.circle(0.5, 64).scale((bw, bd))
        # its front slopes at 45 degrees down towards the back, so it prints with the case on its back
        dep = top_t - 0.6
        rim = shape.translate((cx, cy)).extrude(0.01).translate((0, 0, zt_top + top_t))
        floor = (shape.translate((cx, cy + dep)) ^ shape.translate((cx, cy))).extrude(0.01).translate((0, 0, zt_top + 0.6))
        basin = M.batch_hull([rim, floor]) + shape.translate((cx, cy)).extrude(1.0).translate((0, 0, zt_top + top_t - 0.01))
        slab = slab - basin
        # a tap against the splashback: a post and a spout reaching out over the basin
        post = 1.6 * k
        y_back = D - (ct if splash else 0.0)
        extras.append(("knobs", box(cx - post / 2, y_back - post, zt_top + top_t - 0.01, cx + post / 2, y_back, zt_top + top_t + 7 * k)))
        extras.append(("knobs", box(cx - post / 2, cy + bd * 0.15, zt_top + top_t + 7 * k - post, cx + post / 2, y_back, zt_top + top_t + 7 * k)))
    elif top == "hob":
        rings = []
        for fx in (0.3, 0.7):
            for fy in (0.32, 0.68):
                rr = min(0.13 * W, 0.17 * D)
                rings.append((CS.circle(rr, 64) - CS.circle(rr - 0.8, 64)).translate((fx * W, fy * D)))
                rings.append((CS.circle(rr * 0.5, 48) - CS.circle(rr * 0.5 - 0.7, 48)).translate((fx * W, fy * D)))
        ring_cut = CS.batch_boolean(rings, manifold3d.OpType.Add).extrude(1.0).translate((0, 0, zt_top + top_t - 0.5))
        slab = slab - ring_cut
    if door_cuts:                                # a top pin's hole runs up into the top
        slab = slab - union3(door_cuts)
    parts.append(("top", slab))
    if splash:
        back = box(0, D - ct, zt_top + top_t - 0.01, W, D, zt_top + top_t + splash)
        parts.append(("top", back))
        if top == "basin":                       # a mirror on the splashback: a raised oval frame
            mh = splash * 0.6
            ring = CS.circle(0.5, 64).scale((0.4 * W, mh))
            ring = ring - ring.offset(-1.4 * k, manifold3d.JoinType.Round)
            extras.append(("knobs", _on_face(ring.translate((W / 2, zt_top + top_t + splash * 0.55)), D - ct, 0.8)))
    parts += extras
    drawers = [drawer(kit, o, D, zt) for o in openings if o["kind"] == "d"]
    return {"case": parts, "drawers": drawers, "doors": doors, "legs": leg_parts, "W": W, "D": D,
            "H": H + (splash if splash else 0), "zt": zt + crown_h, "top_t": top_t}


def _soften_front(solid, D, soft):
    """Round over every edge on a case's front face (and round its openings), as it prints: on its back, front up."""
    flat = solid.transform(on_back(D))
    flat = makers.round_top_auto(flat, soft)
    return flat.transform(_inverse(on_back(D)))


def _inverse(m):
    r, t = m[:, :3], m[:, 3]
    return np.hstack([r.T, (-r.T @ t).reshape(3, 1)])


def _face_to_front(y_face=0.0):
    """A front's own terms (u across, v up, w out of it) -> the room, for a front facing the room at y = y_face."""
    return matrix([(1, 0, 0), (0, 0, 1), (0, -1, 0)], (0, y_face, 0))


DOOR_FRONT = 0.4          # a door's outside face sits this far back from the case's front


def hang_doors(kit, o, pins, handle=False):
    """The door (or pair) for an opening: the doors in place, the pin holes and dimples to cut, and the stops to add."""
    top_len, bot_len, lift = pins
    t, g = kit.front, kit.g
    x0, x1, z0, z1 = o["x0"], o["x1"], o["z0"], o["z1"]
    yf = DOOR_FRONT
    h = (z1 - z0) - doorpins.UNDER - (lift + 0.2)
    sides = ["l", "r"] if o["kind"] == "dd" else [o["kind"][1]]
    w = (x1 - x0 - 3 * g) / 2 if o["kind"] == "dd" else (x1 - x0 - 2 * g)
    pull = None if handle else (kit.pull if kit.pull in ("groove", "knob", "filament") else None)
    cuts, stops, doors = [], [], []
    hd = doorpins.hole_d(t)
    for side in sides:
        flat, info = doorpins.leaf(rect(0, 0, w, h), t, pins, pull=pull, bump=o["kind"] != "dd", k=kit.k, handle=handle)
        # the door's front: a panel (sunk, raised, arched or beadboard), and a pill or cup pull, on its outside face (up as it prints)
        up = matrix([(1, 0, 0), (0, 1, 0), (0, 0, 1)], (0, 0, t))
        add, cut = (fl.M(), fl.M()) if handle else fl.panel_decor(t + 0.6, 0.0, info["x_free"], h, kit.fronts, kit.k)
        if not handle and kit.pull in ("pill", "cup"):
            px_, py_ = info["x_free"] - max(3.0, 3.6 * kit.k), info["bump_y"] + 0.08 * h
            padd, pcut, _ = fl.pull_parts(px_ - 5, py_ - 6 * kit.k, px_ + 5, py_ + 6 * kit.k, kit.pull, kit.k, t, horizontal=False)
            add, cut = union3([add, padd]), union3([cut, pcut])
        if not cut.is_empty():
            flat = flat - cut.transform(up)
        if not add.is_empty():
            flat = flat + add.transform(up)
        edge = x0 + g if side == "l" else x1 - g
        if side == "r":
            flat = flat.mirror((1, 0, 0))
        place = matrix([(1, 0, 0), (0, 0, 1), (0, -1, 0)], (edge, yf + t, z0 + doorpins.UNDER))
        px = edge + (t / 2 if side == "l" else -t / 2)
        py = yf + t / 2
        # the pin holes: the top one deep enough to lift the door off its bottom pin
        z_top = z0 + doorpins.UNDER + info["top"]
        cuts.append(M.cylinder(z_top + top_len + lift + 0.4 - (z_top - 0.5), hd / 2, hd / 2, 32).translate((px, py, z_top - 0.5)))
        cuts.append(M.cylinder(bot_len + 0.4 + 0.5, hd / 2, hd / 2, 32).translate((px, py, z0 + doorpins.UNDER - bot_len - 0.4)))
        if o["kind"] != "dd":                    # a dimple for the click bump, in the jamb on the free side
            xj = x1 if side == "l" else x0
            cuts.append(M.sphere(doorpins.DIMPLE, 24).translate((xj, py, z0 + doorpins.UNDER + info["bump_y"])))
            # and a stop strip behind the door's free edge (45 degrees, so it prints with the case on its back)
            ys = yf + t + 0.3
            sgn = -1 if side == "l" else 1
            tri = CS([[(xj, ys), (xj + sgn * doorpins.STOP, ys), (xj, ys + doorpins.STOP)]] if side == "r" else
                     [[(xj, ys), (xj, ys + doorpins.STOP), (xj + sgn * doorpins.STOP, ys)]])
            stops.append(tri.extrude(z1 - z0).translate((0, 0, z0)))
        pulled = None
        if info["pull_at"] is not None:
            lx, ly = info["pull_at"]
            pulled = (edge + (lx if side == "l" else -lx), z0 + doorpins.UNDER + ly)
        doors.append({"solid": flat, "place": place, "pivot": (px, py), "side": side, "size": (round(w, 2), round(h, 2), t),
                      "pull_at": pulled, "info": info})
    # a stop along the top, behind the doors: deep enough to catch a door lifted to its top pin
    ys = yf + t + 0.3
    deep = lift + 0.2 + doorpins.STOP
    top_tri = CS([[(ys, z1 + 0.01), (ys, z1 - deep), (ys + deep, z1 + 0.01)]])
    stops.append(_profile_x(top_tri, x0 - 0.01, x1 + 0.01))
    return {"cut": union3(cuts), "stops": union3(stops), "doors": doors}


def _round_front(solid, x0, y0, x1, y1, top, soft):
    """Round over a top's edges, except along the back (it lies on the printer's bed when the piece prints on its back)."""
    return makers.round_top(solid, rect(x0, y0, x1, y1 + 5.0), top, soft)


def _on_face(cs, y_face, height):
    """A flat shape in (x, z), standing out of the face y = y_face towards the front by `height`."""
    solid = cs.extrude(height)                       # (x, z_world, out)
    return solid.transform(matrix([(1, 0, 0), (0, 0, 1), (0, -1, 0)], (0, y_face, 0)))


def drawer(kit, o, D, zt):
    """One drawer for an opening, in its place (pushed in). Its front is set inside the frame, flush with the case's front,
    with an even gap round it; pushed in, it stops when its back meets the case's back."""
    g, ct = kit.g, kit.case
    x0, x1, z0, z1 = o["x0"] + g, o["x1"] - g, o["z0"] + UNDER, o["z1"] - g
    depth = D - ct - BEHIND
    s, fl_t = kit.side, kit.floor
    ft = max(kit.front, s)
    shell = box(x0, 0.0, z0, x1, depth, z1) - box(x0 + s, ft, z0 + fl_t, x1 - s, depth - s, z1 + 1)
    k = kit.k
    w, h = x1 - x0, z1 - z0
    face = _face_to_front(0.0)
    add, cut = fl.panel_decor(x0, z0, x1, z1, kit.fronts, k)
    padd, pcut, spots = fl.pull_parts(x0, z0, x1, z1, kit.pull, k, ft + 0.6)
    solid = shell
    adds, cuts = union3([add, padd]), union3([cut, pcut])     # (an empty shape can spoil a join, so only real ones)
    if not cuts.is_empty():                                   # panels first, then the pull on top of them
        solid = solid - cuts.transform(face)
    if not adds.is_empty():
        solid = solid + adds.transform(face)
    return {"solid": solid, "holes": spots if kit.pull == "knob" else [], "hole": spots[0] if spots else None, "depth": depth,
            "size": (round(w, 2), round(depth, 2), round(h, 2), kit.fronts, kit.pull)}


def knob(kit):
    """A mushroom knob that pushes into a hole in a front: printed on its broad face, peg up."""
    return fl.knob(kit, max(kit.front, kit.side) + 0.6)


# ----------------------------------------------------------------------------
# The pieces (sizes for 7.5 cm figures, times the scale)
# ----------------------------------------------------------------------------
def chest(kit):
    k = kit.k
    return {"title": "Chest of drawers", **cabinet(kit, 70 * k, 32 * k, 66 * k, [(1, ["d", "d", "d"])])}


def nightstand(kit):
    k = kit.k
    return {"title": "Nightstand", **cabinet(kit, 30 * k, 28 * k, 36 * k, [(1, ["o", "d"])])}


def sideboard(kit):
    k = kit.k
    return {"title": "Sideboard", **cabinet(kit, 90 * k, 30 * k, 40 * k, [(1, ["d", "d"]), (1, ["d", "d"]), (1, ["d", "d"])])}


def sink_unit(kit):
    k = kit.k
    return {"title": "Kitchen sink unit", **cabinet(kit, 60 * k, 32 * k, 38 * k, [(1, ["d", "d"]), (1, ["d", "d"])], top="sink", splash=10 * k)}


def hob_unit(kit):
    k = kit.k
    return {"title": "Kitchen hob unit", **cabinet(kit, 60 * k, 32 * k, 38 * k, [(1, ["d", "d"])], top="hob", splash=10 * k)}


def vanity(kit):
    k = kit.k
    return {"title": "Bathroom vanity", **cabinet(kit, 48 * k, 30 * k, 38 * k, [(1, ["d", "d"])], top="basin", splash=34 * k)}


def wardrobe(kit):
    """A wardrobe: a pair of doors over a drawer."""
    k = kit.k
    return {"title": "Wardrobe", **cabinet(kit, 56 * k, 34 * k, 108 * k, [(1, [("d", 0.22), ("dd", 0.78)])])}


def fridge(kit):
    """A fridge: a freezer door over the main door, both hinged on the right, with handles."""
    k = kit.k
    return {"title": "Fridge", **cabinet(kit, 36 * k, 32 * k, 92 * k, [(1, [("dr", 0.62), ("dr", 0.38)])], base=2.5 * k, handles=True)}


def coffee_table(kit):
    k = kit.k
    legs = kit.legs if kit.legs.startswith("legs") else "panel_sides"
    return {"title": "Coffee table", **cabinet(kit, 56 * k, 30 * k, 22 * k, [(1, ["d"])], base=7 * k, legs=legs)}


def desk(kit):
    """A desk: a pedestal of drawers on the right, a side panel on the left, a top over the knee space."""
    k = kit.k
    W, D, H = 76 * k, 34 * k, 40 * k
    ped = cabinet(kit, 26 * k, D, H, [(1, ["d", "d", "d"])], legs="plinth")
    shift = W - 26 * k
    parts = [(p, sol.translate((shift, 0, 0))) for p, sol in ped["case"] if p != "top"]
    top_t = ped["top_t"]
    zt = ped["zt"]
    ov = kit.over
    parts.append(("body", box(0, 0, 0, kit.case * 1.5, D, zt + 0.01)))                     # the left side panel
    parts.append(("body", box(kit.case * 1.5 - 0.01, D - kit.case, zt - 12 * k, shift + 0.01, D, zt + 0.01)))   # a modesty panel at the back
    parts.append(("top", _round_front(box(-ov, -ov, zt - 0.01, W + ov, D, zt + top_t), -ov, -ov, W + ov, D, zt + top_t, 0.6)))
    drawers = [{**d, "solid": d["solid"].translate((shift, 0, 0)), "hole": None if d["hole"] is None else (d["hole"][0] + shift, d["hole"][1]),
                "holes": [(hx + shift, hz) for hx, hz in d.get("holes", [])]} for d in ped["drawers"]]
    return {"title": "Desk", "case": parts, "drawers": drawers, "W": W, "D": D, "H": H, "zt": zt, "top_t": top_t}


def bed(kit):
    """A single bed with two drawers underneath, a soft mattress (quilted, tufted or plain), a turned-down sheet, a pill
    pillow, and a shaped headboard and footboard."""
    k = kit.k
    W, D = 100 * k, 48 * k
    frame = cabinet(kit, W, D, 19 * k, [(1, ["d"]), (1, ["d"])], base=3 * k)
    top = frame["zt"] + frame["top_t"]
    parts = list(frame["case"])
    hb, fb = 2.4 * k, 2.4 * k
    ov = kit.over
    parts.append(("body", _profile_x(fl.headboard_profile(kit.headboard, ov, D, top + 26 * k, k), -ov - hb, -ov + 0.1)))
    foot = kit.headboard if kit.headboard != "posts_with_finials" else "posts_with_finials"
    parts.append(("body", _profile_x(fl.headboard_profile(foot, ov, D, top + 9 * k, k), W + ov - 0.1, W + ov + fb)))
    mat_h = 4.4 * k
    parts.append(("bedding", fl.mattress(0.6, W - 0.6, 0.6, D, top - 0.01, mat_h, kit.bedding, k)))
    # the pillow at the head end, running to the back edge so it prints on the bed
    pw, ph = 16 * k, 3.6 * k
    parts.append(("bedding", fl.pillow(2 * k, 2 * k + pw, 3 * k, D, top + mat_h - 0.3, ph, k)))
    return {"title": "Bed with drawers", "case": parts, "drawers": frame["drawers"], "legs": frame["legs"], "W": W, "D": D,
            "H": top + 26 * k, "zt": frame["zt"], "top_t": frame["top_t"]}


def _profile_x(cs, x0, x1):
    """A shape drawn in (y, z), run along x from x0 to x1."""
    solid = cs.extrude(x1 - x0)                          # (y, z, x)
    return solid.transform(matrix([(0, 1, 0), (0, 0, 1), (1, 0, 0)], (x0, 0, 0)))


def _leg_kind(kit):
    return kit.legs if kit.legs.startswith("legs") else "legs_tapered"


def table(kit):
    """A table on round, tapered or turned legs, with rails under its top. It prints upside down, so its top's upper edges are
    bevelled at 45 degrees (they lie on the bed) and its lower edges rounded."""
    k = kit.k
    W, D, H = 60 * k, 40 * k, 40 * k
    top_t, ov = 2.4 * k, 2.0 * k
    zt = H - top_t
    r = max(1.5, kit.r + ov)
    plan = fl.rounded(-ov, -ov, W + ov, D + ov, r)
    slab = plan.extrude(top_t).translate((0, 0, zt))
    bevel = min(0.6, top_t * 0.25)
    slab = slab - (plan.extrude(bevel + 1).translate((0, 0, H - bevel)) - M.batch_hull([plan.offset(-bevel, fl.ROUND).extrude(0.01).translate((0, 0, H - 0.01)),
                                                                                         plan.extrude(0.01).translate((0, 0, H - bevel))]))
    inset = max(2.2, 2.4 * k)
    legs = [fl.leg(_leg_kind(kit), zt + 0.01, k * 1.1).translate((x, y, 0)) for x, y in fl.leg_spots(W, D, k, inset)]
    legs = [lg ^ box(-50, -50, -1, W + 50, D + 50, zt + 0.02) for lg in legs]           # (no pegs: they are part of the table)
    rails = [box(inset, inset - 0.8 * k, zt - 4 * k, W - inset, inset + 0.8 * k, zt + 0.01),
             box(inset, D - inset - 0.8 * k, zt - 4 * k, W - inset, D - inset + 0.8 * k, zt + 0.01),
             box(inset - 0.8 * k, inset, zt - 4 * k, inset + 0.8 * k, D - inset, zt + 0.01),
             box(W - inset - 0.8 * k, inset, zt - 4 * k, W - inset + 0.8 * k, D - inset, zt + 0.01)]
    parts = [("top", slab), ("body", union3(legs + rails))]
    return {"title": "Table", "case": parts, "drawers": [], "W": W, "D": D, "H": H, "print": "upside_down"}


def chair(kit):
    """A chair on legs to match, a soft-edged seat and a back with an arched top rail. It prints standing up."""
    k = kit.k
    S, seat_h, back_h = 24 * k, 24 * k, 26 * k
    leg_r, seat_t = 1.3 * k, 2.2 * k
    seat_plan = fl.rounded(0, 0, S, S, max(1.0, kit.r))
    seat = makers.round_top_auto(seat_plan.extrude(seat_t).translate((0, 0, seat_h - seat_t)), min(0.9, seat_t * 0.35))
    spots = [(leg_r + 0.6, leg_r + 0.6), (S - leg_r - 0.6, leg_r + 0.6), (leg_r + 0.6, S - leg_r - 0.6), (S - leg_r - 0.6, S - leg_r - 0.6)]
    legs = [fl.leg(_leg_kind(kit), seat_h - seat_t + 0.01, k * 0.75).translate((x, y, 0)) for x, y in spots]
    legs = [lg ^ box(-50, -50, -1, S + 50, S + 50, seat_h - seat_t + 0.02) for lg in legs]
    pw = 2.4 * k
    posts = [box(x - pw / 2, S - pw, seat_h - 0.01, x + pw / 2, S, seat_h + back_h * 0.86) for x in (spots[2][0], spots[3][0])]
    rail_prof = fl.rounded(spots[2][0] - pw / 2, seat_h + back_h * 0.62, spots[3][0] + pw / 2, seat_h + back_h, 3.5 * k)
    rail = _on_face(rail_prof, S, pw * 0.8)
    slat = box(spots[2][0], S - pw * 0.7, seat_h + back_h * 0.3, spots[3][0], S - 0.2 * k, seat_h + back_h * 0.3 + 2.6 * k)
    parts = [("top", seat), ("body", union3(legs + posts)), ("fronts", rail + slat)]
    return {"title": "Chair", "case": parts, "drawers": [], "W": S, "D": S, "H": seat_h + back_h, "print": "upright"}


PIECES = {"chest": chest, "nightstand": nightstand, "bed": bed, "wardrobe": wardrobe, "fridge": fridge, "sink": sink_unit, "hob": hob_unit, "sideboard": sideboard,
          "coffee": coffee_table, "desk": desk, "vanity": vanity, "table": table, "chair": chair}
PIECE_WORDS = {"chest": "Chest of drawers", "nightstand": "Nightstand", "bed": "Bed with drawers", "wardrobe": "Wardrobe with doors",
               "fridge": "Fridge with doors", "sink": "Kitchen sink unit",
               "hob": "Kitchen hob unit", "sideboard": "Sideboard", "coffee": "Coffee table with a drawer", "desk": "Desk",
               "vanity": "Bathroom vanity with a mirror", "table": "Table", "chair": "Chair"}
SETS = {"bedroom": ["bed", "nightstand", "chest", "wardrobe"], "kitchen": ["sink", "hob", "fridge", "table", "chair", "chair"],
        "living": ["sideboard", "coffee"], "study": ["desk", "chair"], "bathroom": ["vanity"]}
SET_WORDS = {"bedroom": "Bedroom: bed with drawers, nightstand, chest of drawers, wardrobe",
             "kitchen": "Kitchen: sink unit, hob unit, fridge, table and two chairs",
             "living": "Living room: sideboard and coffee table",
             "study": "Study: desk and chair",
             "bathroom": "Bathroom: vanity with a mirror"}


# ----------------------------------------------------------------------------
# Making it
# ----------------------------------------------------------------------------
def on_back(D):
    """Real (x, y, z) -> lying on its back: x, z, D - y (the back on the bed)."""
    return matrix([(1, 0, 0), (0, 0, -1), (0, 1, 0)], (0, 0, D))


def furniture(s, output, folder=None, bed=None):
    from . import project
    made = Made()
    printer = bed or (256.0, 256.0, 256.0)
    lk = look(s["style"])
    s = {**s, "_look": lk}
    kit = Kit(s)
    slot_of = {"body": s["body_slot"], "fronts": s["fronts_slot"], "top": s["top_slot"], "knobs": s["knob_slot"], "bedding": s["bedding_slot"]}
    which = SETS.get(s["piece"]) or [s["piece"]]
    built = [PIECES[p](kit) for p in which]
    shown, items = [], {}
    x = 0.0
    knobs_needed = 0
    for n, piece in enumerate(built):
        title = piece["title"]
        bbs = [sol.bounding_box() for _, sol in piece["case"]]
        lo_x = min(b[0] for b in bbs)
        dx = x - lo_x
        for part, sol in piece["case"]:
            shown.append((slot_of[part], sol.translate((dx, 0, 0)), title))
        for i, d in enumerate(piece["drawers"]):
            out = -0.45 * d["depth"] if i == len(piece["drawers"]) - 1 else 0.0       # the top drawer pulled half out, to show it works
            shown.append((slot_of["fronts"], d["solid"].translate((dx, out, 0)), f"{title}: drawer {i + 1}"))
            for hx, hz in d.get("holes", []):
                kn, head = knob(kit)
                placed = kn.transform(matrix([(1, 0, 0), (0, 0, -1), (0, 1, 0)], (0, 0, 0)))     # peg pointing back (+y)
                placed = placed.translate((hx + dx, -head + out, hz))
                shown.append((slot_of["knobs"], placed, f"{title}: knob {i + 1}"))
        for j, lg in enumerate(piece.get("legs", [])):
            solid = fl.leg(lg["kind"], lg["height"], kit.k).translate((lg["at"][0] + dx, lg["at"][1], 0))
            shown.append((slot_of["top"], solid, f"{title}: leg {j + 1}"))
        for i, dr in enumerate(piece.get("doors", [])):
            turn = None
            if i == 0:                               # the first door open, to show it works
                turn = doorpins.rot_about_z(-70 if dr["side"] == "l" else 70, *dr["pivot"])
            placed = dr["solid"].transform(dr["place"])
            if turn is not None:
                placed = placed.transform(turn)
            shown.append((slot_of["fronts"], placed.translate((dx, 0, 0)), f"{title}: door {i + 1}"))
            if dr["pull_at"] is not None and kit.pull == "knob" and not dr["info"].get("handle"):
                kn, head = knob(kit)
                kp = kn.transform(matrix([(1, 0, 0), (0, 0, -1), (0, 1, 0)], (0, 0, 0)))
                kp = kp.translate((dr["pull_at"][0], DOOR_FRONT - head, dr["pull_at"][1]))
                if turn is not None:
                    kp = kp.transform(turn)
                shown.append((slot_of["knobs"], kp.translate((dx, 0, 0)), f"{title}: door knob {i + 1}"))
        x = max(b[3] for b in bbs) + dx + 10 * kit.k
        # what prints
        key = (title, 0)
        if key in items:
            items[key]["qty"] += 1
        else:
            how = piece.get("print", "back")
            if how == "upside_down":
                to_print = matrix([(1, 0, 0), (0, -1, 0), (0, 0, -1)], (0, piece["D"], piece["H"]))
            elif how == "upright":
                to_print = matrix([(1, 0, 0), (0, 1, 0), (0, 0, 1)], (0, 0, 0))
            else:
                to_print = on_back(piece["D"])
            colored = [(slot_of[part], sol.transform(to_print)) for part, sol in piece["case"]]
            items[key] = {"id": title + (": case" if piece["drawers"] or piece.get("doors") else ""), "solids": [c for _, c in colored],
                          "colored": colored, "qty": 1}
            for dr in piece.get("doors", []):
                dkey = (title, "door", dr["size"], dr["side"])
                sol = dr["solid"]
                bb = sol.bounding_box()
                sol = sol.translate((-bb[0], -bb[1], -bb[2]))
                if dkey in items:
                    items[dkey]["qty"] += 1
                else:
                    items[dkey] = {"id": f"{title}: {'left' if dr['side'] == 'l' else 'right'}-hand door", "solids": [sol],
                                   "colored": [(slot_of["fronts"], sol)], "qty": 1}
            for i, d in enumerate(piece["drawers"]):
                dkey = (title, "drawer", d["size"])
                sol = d["solid"]
                bb = sol.bounding_box()
                sol = sol.translate((-bb[0], -bb[1], -bb[2]))
                if dkey in items:
                    items[dkey]["qty"] += 1
                else:
                    items[dkey] = {"id": f"{title}: drawer", "solids": [sol], "colored": [(slot_of["fronts"], sol)], "qty": 1}
        knobs_needed += sum(len(d.get("holes", [])) for d in piece["drawers"]) if kit.pull == "knob" else 0
        if piece.get("legs"):
            lg = piece["legs"][0]
            lkey = ("leg", lg["kind"], round(lg["height"], 2))
            solid = fl.leg(lg["kind"], lg["height"], kit.k)
            if lkey in items:
                items[lkey]["qty"] += len(piece["legs"])
            else:
                items[lkey] = {"id": f"Leg, {lg['height']:.0f} mm", "solids": [solid], "colored": [(slot_of["top"], solid)], "qty": len(piece["legs"])}
        knobs_needed += sum(1 for d in piece.get("doors", []) if d["pull_at"] is not None) if kit.pull == "knob" else 0
    # one name for each different drawer of a piece
    seen = {}
    for key, it in items.items():
        if len(key) >= 3 and key[1] in ("drawer", "door"):
            seen.setdefault(it["id"], []).append(it)
    for name, its in seen.items():
        if len(its) > 1:
            for n, it in enumerate(sorted(its, key=lambda i: -(i["solids"][0].bounding_box()[3] - i["solids"][0].bounding_box()[0]) *
                                          (i["solids"][0].bounding_box()[4] - i["solids"][0].bounding_box()[1])), 1):
                it["id"] = f"{name}, size {n}"
    if knobs_needed:
        kn, _ = knob(kit)
        items[("knob",)] = {"id": "Knob", "solids": [kn], "colored": [(slot_of["knobs"], kn)], "qty": knobs_needed}
    if s["fit_test"]:
        test_kit = kit
        t = cabinet(test_kit, 26 * min(kit.k, 1.0) + 4, 22, 20, [(1, ["d"])], base=0.0, legs="plinth")
        case = union3([sol for _, sol in t["case"]])
        items[("test", "case")] = {"id": "Fit test: case", "solids": [case.transform(on_back(22))],
                                   "colored": [(slot_of["body"], case.transform(on_back(22)))], "qty": 1}
        d = t["drawers"][0]["solid"]
        bb = d.bounding_box()
        d = d.translate((-bb[0], -bb[1], -bb[2]))
        items[("test", "drawer")] = {"id": "Fit test: drawer", "solids": [d], "colored": [(slot_of["fronts"], d)], "qty": 1}
    made.preview = shown
    plates = project.pack(list(items.values()), printer)
    made.plates = []
    for n, pl in enumerate(plates):
        objs = [{"name": c["name"], "parts": [(slot, sol, c["name"]) for slot, sol in c["colored"]]} for c in pl["colored"]]
        made.plates.append({"id": f"plate{n + 1}", "title": f"Plate {n + 1}", "objects": objs})
    made.solids = [part for pl in made.plates for o in pl["objects"] for part in o["parts"]]
    made.palette = palette(s, lk)
    made.view = 0.6
    if any(p.get("too_big") for p in plates):
        made.warnings.append(f"Some pieces are bigger than your printer's {printer[0]:g} x {printer[1]:g} mm bed. Pick a smaller size.")
    n_drawers = sum(len(p["drawers"]) for p in built)
    made.notes.append(f"{lk['name']} furniture for {kit.fits}: " + ", ".join(p["title"].lower() for p in built) +
                      f". {n_drawers} drawer{'s' if n_drawers != 1 else ''} that slide in and out" + (", each with a knob" if kit.pull == "knob" else "") + ".")
    made.notes.append(f"Each drawer is {kit.g:.2f} mm smaller than its opening at the sides and top, {UNDER:g} mm underneath and "
                      f"{BEHIND:g} mm short of the back (your push-fit gap plus {FIT_EXTRA.get(s['fit'], 0.15):.2f} mm). Those gaps stay "
                      "the same whatever size you pick." + (" Print the small fit test first: one drawer in a little case." if s["fit_test"] else ""))
    made.notes.append("Cases print lying on their backs and drawers standing on their floors, so nothing needs supports. "
                      "Each drawer's front sits inside the frame, flush with the case; pushed in, it stops at the case's back, and it "
                      "pulls right out for play." + (" Tables print upside down and chairs standing up." if any(p.get("print") for p in built) else ""))
    words = {"plinth": "on a plinth set back", "panel_sides": "on side panels with an arch", "legs_round": "on short round legs",
             "legs_tapered": "on tapered legs", "legs_turned": "on turned legs"}
    made.notes.append(f"The look: {kit.edges} rounded edges, tops that overhang, fronts set inside the frame"
                      + {"recessed": " with a sunk panel", "raised": " with a raised panel", "arched": " with an arched panel",
                         "beadboard": " in beadboard"}.get(kit.fronts, "") + f", standing {words.get(kit.legs, 'on its base')}"
                      + (", with a crown on tall pieces" if kit.crown else "") + ".")
    n_legs = sum(len(pc.get("legs", [])) for pc in built)
    if n_legs:
        made.notes.append(f"The {n_legs} legs print standing up, on their own; push each one's peg into a hole underneath.")
    if knobs_needed:
        made.notes.append(f"Push the {knobs_needed} little knobs into the holes in the drawer fronts (a drop of glue keeps them). "
                          "Or use short bits of 1.75 mm filament: choose 'A bit of filament' and the holes come out 1.9 mm.")
    if kit.pull == "filament":
        made.notes.append("Cut short bits of 1.75 mm filament and push one into the hole in each drawer front as its pull.")
    return made


def palette(s, lk):
    from . import colors
    out = [None] * 8
    for slot_key, look_key in (("body_slot", "body"), ("fronts_slot", "fronts"), ("top_slot", "top"), ("knob_slot", "knobs"),
                               ("bedding_slot", "bedding")):
        n = int(s[slot_key]) - 1
        if out[n] is None:
            out[n] = lk[look_key]["hex"].lower()
    return [c or colors.SLOT_COLORS[i] for i, c in enumerate(out)]


def _style_options():
    from .dollhouse import styles as houses
    names = {h["id"]: h["name"] for h in houses()}
    return {lk["house_id"]: f"{lk['name']} (for the {names.get(lk['house_id'], lk['house_id'])} house)" for lk in looks()}


TEMPLATES = {
    "dollhouse_furniture": {
        "title": "Dollhouse furniture", "group": GROUP, "outputs": ["3d"], "build": furniture, "needs_folder": True,
        "about": "Furniture with drawers that really pull out, sized for the dollhouse rooms: a bedroom, kitchen, living room, "
                 "study or bathroom set, or one piece at a time.",
        "fields": [
            CHOICE("piece", "Make", "bedroom", {**SET_WORDS, **{k: f"Just one: {v.lower()}" for k, v in PIECE_WORDS.items()}}),
            CHOICE("style", "Style", looks()[0]["house_id"], _style_options()),
            CHOICE("who", "Who it's for", "critter", {"critter": "Animal figures about 7.5 cm tall", "doll24": "1:24 half-scale dolls",
                                                       "doll12": "1:12 dolls", "own": "My own room height"}),
            when(MM("room_h", "Room height inside", 130, 60, 240), who=["own"]),
            CHOICE("pull", "Pulls", "style", {"style": "As the style has it", "knob": "Mushroom knobs (printed, push in)",
                                              "pill": "Pill bars", "cup": "Cup pulls", "groove": "A finger groove",
                                              "filament": "A bit of 1.75 mm filament"}),
            CHOICE("fronts", "Drawer and door fronts", "style", {"style": "As the style has it", "inset_plain": "Plain, set in the frame",
                                                                 "recessed": "A sunk panel", "raised": "A raised panel",
                                                                 "arched": "An arched panel", "beadboard": "Beadboard"}),
            CHOICE("legs", "Stands on", "style", {"style": "As the style has it", "plinth": "A plinth set back",
                                                  "panel_sides": "Side panels with an arch", "legs_round": "Short round legs",
                                                  "legs_tapered": "Tapered legs", "legs_turned": "Turned legs"}),
            CHOICE("edges", "Edges", "style", {"style": "As the style has it", "crisp": "Crisp", "soft": "Soft and rounded",
                                               "chunky": "Chunky and very round"}),
            CHOICE("fit", "How the drawers slide", "normal", {"tight": "Snug", "normal": "Normal", "loose": "Loose (if your printer runs tight)"}),
            CHECK("fit_test", "A small fit-test print (one drawer)", True),
            SLOT("body_slot", "Body colour", 1), SLOT("fronts_slot", "Drawer colour", 2), SLOT("top_slot", "Top colour", 3),
            SLOT("knob_slot", "Knob and tap colour", 4), SLOT("bedding_slot", "Bedding colour", 5),
        ]},
}


def _join_library():
    if GROUP not in makers.GROUPS:
        at = makers.GROUPS.index("Laser helpers") if "Laser helpers" in makers.GROUPS else len(makers.GROUPS)
        makers.GROUPS.insert(at, GROUP)
    makers.TEMPLATES.update(TEMPLATES)


_join_library()
