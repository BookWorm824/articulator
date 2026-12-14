"""Articulator - a mould box for silicone, from any model (the owner's reel, 27 November 2026).

How the reel's mould boxes work (studied frame by frame): the masters (candle shapes) are printed standing on one base
plate, as part of it; thin wall panels follow their outline about a centimetre out and stand on the plate inside a raised
lip; the panels meet at the pinch points between the shapes, with flanges held by binder clips; silicone is poured in
from the top to cover the masters; once set, the panels are unclipped and peeled off and the silicone lifts away as one
mould with a cup for each copy, ready to turn over and fill with wax, soap, plaster or resin.

Here it's our own version for any model you bring:
  base plate  the model(s) standing on it (one piece), a groove the walls sit in, and a lip round it; prints flat
  wall panels thin, upright strips that follow the model's outline with the silicone's thickness all round, split at the
              pinches between copies, each joint with flanges for binder clips (and a little tongue so they line up)
  the notes   how much silicone to mix (ml and grams), how to seal and pour, and how the mould comes out

The model's own flat bottom is the mould's opening (where it's filled from), so the model is flattened there first.

"Whole 3D shape" (two halves, Reel 45, 10 December 2026): for a shape with no flat side (a bear figure), the silicone is
poured in two halves that split round the model's middle (its widest part unless you choose a height):
  top frame, bottom frame   bottomless rounded boxes with a flange where they meet, clipped together; three loose pins
                            through the flanges (two on one side, one on the other) so they only go together one way
  parting plate             goes between the frames for the first pour; the model drops through a hole the shape of its
                            lower half; cone keys on top make dimples in the first half that the second half fills
  your model                printed whole, with a pour spout (a rod with a little funnel) at its top and thin air
                            vents up from its other high points (ears); the spout hangs from a holder bar that sits in
                            two notches on the top frame, so the model can't float or slide
  the notes                 silicone for each half (ml and grams), the order (first half, release agent, second half)
                            and how to take it apart.
"""
from __future__ import annotations

import math

import manifold3d
import numpy as np

from . import calibrate, makers, models, repair, text2d
from .makers import CHECK, CHOICE, MM, SLOT, F, Made, when

M = manifold3d.Manifold
CS = manifold3d.CrossSection
ADD = manifold3d.OpType.Add
ROUND = manifold3d.JoinType.Round
GROUP = "Finish a model"
COPIES = {"1": "One", "2": "Two, side by side", "4": "Four (2 x 2)", "6": "Six (3 x 2)"}
WALL_T = 2.0                 # the wall panels' own thickness
LIP_W, LIP_H = 3.0, 4.0      # the base plate's lip round the walls
GROOVE = 1.6                 # how deep the walls stand in the base plate
PLATE_T = 3.0                # the base plate under everything
FLANGE = 8.0                 # how far a joint's flanges stick out (room for a 19-25 mm binder clip)
SILICONE_G_ML = 1.1          # mould-making silicone (platinum, Shore A 10-30) weighs about this much per ml


def gap():
    return float(calibrate.current()["fit"])


def _sized(value, folder, size, by):
    solid = models.load(value, folder)
    b = solid.bounding_box()
    if by != "keep":
        dims = np.array([b[3] - b[0], b[4] - b[1], b[5] - b[2]])
        k = float(size) / (dims[2] if by == "height" else dims.max())
        solid = solid.scale((k, k, k))
    b = solid.bounding_box()
    return solid.translate((-(b[0] + b[3]) / 2, -(b[1] + b[4]) / 2, -b[2]))


def layout(sil, n, silicone):
    """Where each copy goes: in a row or a grid, close enough that their silicone joins into one mould (the
    walls of neighbouring cups overlap by about half the silicone's thickness, as in the reel)."""
    b = sil.bounds()
    w, d = b[2] - b[0], b[3] - b[1]
    sx, sy = w + 1.5 * silicone, d + 1.5 * silicone
    cols, rows = {1: (1, 1), 2: (2, 1), 4: (2, 2), 6: (3, 2)}[n]
    return [((c - (cols - 1) / 2) * sx, (r - (rows - 1) / 2) * sy) for r in range(rows) for c in range(cols)]


def _arc_split(ring_outline, centre, pieces, prefer):
    """Angles (degrees) round `centre` at which the wall is cut into `pieces`: at the outline's pinches where it has
    them (closest to the middle), else evenly."""
    pts = np.vstack([np.asarray(p) for p in ring_outline.to_polygons()])
    rel = pts - centre
    ang = np.degrees(np.arctan2(rel[:, 1], rel[:, 0])) % 360
    rad = np.hypot(rel[:, 0], rel[:, 1])
    if prefer and pieces > 1:
        bins = np.linspace(0, 360, 73)
        idx = np.digitize(ang, bins) - 1
        prof = np.array([rad[idx == k].min() if (idx == k).any() else np.inf for k in range(72)])
        mins = [k for k in range(72) if prof[k] <= prof[(k - 1) % 72] and prof[k] <= prof[(k + 1) % 72] and np.isfinite(prof[k])]
        mins.sort(key=lambda k: prof[k])
        chosen = []
        for k in mins:
            a = (bins[k] + bins[k + 1]) / 2
            if all(min(abs(a - c), 360 - abs(a - c)) > 360 / (pieces * 1.8) for c in chosen):
                chosen.append(a)
            if len(chosen) == pieces:
                break
        if len(chosen) == pieces:
            return sorted(chosen)
    return [45.0 + 360.0 * k / pieces for k in range(pieces)]


def mould_box(s, output, folder=None, bed=None):
    if s.get("kind") == "whole":
        return two_part(s, folder, bed)
    made = Made()
    try:
        master = _sized(s["model"], folder, float(s["size"]), s["size_by"])
    except (ValueError, repair.RepairFailed) as e:
        made.warnings.append(str(e))
        return made
    # the model's flat bottom becomes the mould's opening
    flat = float(s["flat"])
    if flat > 0:
        master = master.trim_by_plane((0, 0, 1), flat).translate((0, 0, -flat))
        master = sorted(master.decompose(), key=lambda p: -p.volume())[0]
    mb = master.bounding_box()
    tall = mb[5] - mb[2]
    t = float(s["silicone"])
    top = float(s["over"])
    sil = master.project()
    n = int(s["copies"])
    spots = layout(sil, n, t)
    copies = [master.translate((x, y, 0.0)) for x, y in spots]
    shadow = CS.batch_boolean([sil.translate((x, y)) for x, y in spots], ADD)
    inner = shadow.offset(t, ROUND, circular_segments=64)                     # the silicone's outline
    inner = inner.offset(-0.5 * t, ROUND).offset(0.5 * t, ROUND)               # no knife-thin slots between the cups
    ib = inner.bounds()
    frame = CS.square((ib[2] - ib[0] + 20, ib[3] - ib[1] + 20)).translate((ib[0] - 10, ib[1] - 10))
    for hole in (frame - inner).decompose():                                    # a gap left in the middle of the copies is filled
        hb = hole.bounds()
        if hb[0] > ib[0] - 5 and hb[1] > ib[1] - 5 and hb[2] < ib[2] + 5 and hb[3] < ib[3] + 5:
            inner = inner + hole.offset(0.05, ROUND)
    outer = inner.offset(WALL_T, ROUND, circular_segments=64)
    g = gap()
    H = tall + top                                                              # the silicone stands this tall
    wall_h = H + GROOVE + 3.0                                                   # (a little higher, so it doesn't spill)
    # the base plate: a flat plate, the masters standing on it, a groove for the walls, and a lip round them
    plate_cs = outer.offset(LIP_W + g, ROUND)
    plate = makers.soft_extrude(plate_cs, PLATE_T + LIP_H, 0.0, 1.0)
    well = inner.offset(-0.01, ROUND)
    plate = plate - makers.extrude(outer.offset(g, ROUND), LIP_H + 1.0, PLATE_T)        # the room for the walls...
    plate = plate + makers.extrude(well, GROOVE, PLATE_T)                               # ...with the floor raised inside them
    floor = PLATE_T + GROOVE                                                            # the silicone's bottom: the walls stand GROOVE deep below it
    masters = M.batch_boolean([c.translate((0, 0, floor - 0.01)) for c in copies], ADD)
    base = plate + masters
    # the walls: a thin ring, split into panels at the pinches; flanges at every joint for binder clips
    ring = outer - inner
    pieces = int(s["pieces"]) if s["pieces"] != "auto" else max(2, min(8, 2 * n if n > 1 else 2))
    c = np.array([0.0, 0.0])
    cuts = _arc_split(inner, c, pieces, prefer=n > 1)
    big = 2.0 * float(np.abs(np.array(outer.bounds())).max()) + 50.0
    panels, all_tabs = [], []
    joint_gap = 0.3 + g                                                          # (the panels meet with a hair of room, the clips close it)
    for k in range(pieces):
        a0, a1 = cuts[k], cuts[(k + 1) % pieces] + (360.0 if k == pieces - 1 else 0.0)
        steps = max(3, int((a1 - a0) / 4))
        pts = [(0.0, 0.0)] + [(big * math.cos(math.radians(a)), big * math.sin(math.radians(a))) for a in np.linspace(a0, a1, steps)]
        wedge = makers.poly(pts)
        half = joint_gap / 2
        for a, sign in ((a0, 1), (a1, -1)):                                      # trim back from each cut line by half the gap
            nx, ny = -math.sin(math.radians(a)) * sign, math.cos(math.radians(a)) * sign
            strip = makers.poly([(0, 0), (big * math.cos(math.radians(a)), big * math.sin(math.radians(a))),
                                 (big * math.cos(math.radians(a)) - nx * half, big * math.sin(math.radians(a)) - ny * half),
                                 (-nx * half, -ny * half)])
            wedge = wedge - strip
        cs = ring ^ wedge
        if cs.is_empty():
            continue
        cs = max(cs.decompose(), key=lambda p: p.area())
        tabs = CS()
        # a flange at each end: a tab sticking straight out from the wall, square to the cut line
        for a in (a0, a1):
            ux, uy = math.cos(math.radians(a)), math.sin(math.radians(a))
            edge = (cs ^ makers.poly([(0, 0), (big * math.cos(math.radians(a - 3)), big * math.sin(math.radians(a - 3))),
                                      (big * math.cos(math.radians(a + 3)), big * math.sin(math.radians(a + 3)))]))
            if edge.is_empty():
                continue
            pts_e = np.vstack([np.asarray(p) for p in edge.to_polygons()])
            r_out = float(np.max(pts_e @ np.array([ux, uy])))
            side = 1.0 if a == a0 else -1.0
            nx, ny = -uy * side, ux * side                                     # pointing into this panel
            base_pt = np.array([ux, uy]) * (r_out - WALL_T * 0.6)
            tab = makers.poly([tuple(base_pt + np.array([nx, ny]) * (joint_gap / 2)),
                               tuple(base_pt + np.array([ux, uy]) * (FLANGE + WALL_T * 0.6) + np.array([nx, ny]) * (joint_gap / 2)),
                               tuple(base_pt + np.array([ux, uy]) * (FLANGE + WALL_T * 0.6) + np.array([nx, ny]) * (joint_gap / 2 + 2.4)),
                               tuple(base_pt + np.array([nx, ny]) * (joint_gap / 2 + 2.4))])
            tabs = tabs + tab
        all_tabs.append(tabs)
        panels.append(makers.extrude(cs + tabs, wall_h, 0.0))
    # the base plate's lip has a notch where each flange stands, so the panels drop straight into their groove
    if all_tabs:
        notches = CS.batch_boolean([t_.offset(g + 0.2, ROUND) for t_ in all_tabs if not t_.is_empty()], ADD)
        base = base - makers.extrude(notches - inner, LIP_H + 1.0, PLATE_T)
    # the parts, laid out to print: the base plate flat, each panel standing up beside it
    made.add(int(s["base_slot"]), base, "base plate with the model" + ("s" if n > 1 else ""))
    pb = base.bounding_box()
    x = pb[3] + 12.0
    for k, p in enumerate(panels):
        b = p.bounding_box()
        made.add(int(s["wall_slot"]), p.translate((x - b[0], -(b[1] + b[4]) / 2, -b[2])), f"wall panel {k + 1}")
        x += (b[3] - b[0]) + 6.0
    # what it looks like put together, with the silicone shown
    silicone = makers.extrude(inner, H, floor) - masters
    walls_on = M.batch_boolean([p.translate((0, 0, PLATE_T)) for p in panels], ADD)
    made.preview = [(int(s["base_slot"]), base, "base plate"), (int(s["wall_slot"]), walls_on, "walls, clipped together")]
    if s["show_silicone"]:
        made.preview.append((8, silicone, "the silicone (poured, not printed)"))
    made.view = 0.6
    ml = silicone.volume() / 1000.0
    made.notes.append(f"A mould box for {n} cop{'ies' if n > 1 else 'y'} of your model ({mb[3] - mb[0]:.0f} x {mb[4] - mb[1]:.0f} x "
                      f"{tall:.0f} mm), with {t:g} mm of silicone round {'each' if n > 1 else 'it'} and {top:g} mm over the top.")
    made.notes.append(f"Mix about {ml * 1.1:.0f} ml of silicone ({ml * 1.1 * SILICONE_G_ML:.0f} g with 10% to spare): the space inside is "
                      f"{ml:.0f} ml. Use mould-making silicone (platinum cure, Shore A 10-30) for wax, soap, plaster or resin.")
    made.notes.append(f"Print the base plate flat ({'the models print on it' if n > 1 else 'the model prints on it'}; sand it smooth: the "
                      f"silicone copies every layer line) and the {len(panels)} wall panels standing up. No supports for the panels.")
    made.notes.append(f"Put it together: stand the panels in the groove, clip each joint's flanges with a binder clip (19-25 mm), seal "
                      "the bottom seam with a line of hot glue or plasticine, spray release agent, then pour slowly into one corner so "
                      "the silicone rises over the model without trapping air.")
    made.notes.append("When it has set (see the silicone's tin, often 4-24 hours), unclip and peel the panels off and lift the silicone "
                      "away. Turned over, the model's flat bottom is the opening you fill.")
    if pieces > 1 and n > 1:
        made.notes.append("The panels meet at the pinches between the copies, where they peel off most easily.")
    made.notes.append("Your model file isn't changed.")
    from .finishing import palette
    made.palette = palette([(s["base_slot"], "#D9D4CC"), (s["wall_slot"], "#6F98A8"), (8, "#F3EFE6")])
    return made


# ----------------------------------------------------------------------------
# A whole 3D shape: the mould in two halves (Reel 45)
# ----------------------------------------------------------------------------
KINDS = {"open": "Open top (one pour)", "whole": "Whole 3D shape (two halves)"}
SPLITS = {"widest": "At its widest part", "middle": "Half way up", "custom": "At a height I choose"}
FRAME_T = 2.4                # the frames' walls
FL_W, FL_T = 14.0, 4.0       # the flange round the frames where they meet: wide enough for a 6 mm pin and a binder clip
PART_T = 3.0                 # the parting plate
KEY_D, KEY_H = 10.0, 4.0     # cone keys on the parting plate: 10 mm across, 4 mm tall, 45 degree sides
PIN_D = 6.0                  # the loose pins through the flanges
VENT_D = 3.0                 # air vents (under 2 mm they clog)
BAR_T = 4.0                  # the holder bar the spout hangs from
SPILL = 3.0                  # the frames stand this much above the silicone, so it doesn't spill
CORNER = 6.0                 # the boxes' rounded corners (inside)


def widest_at(model, tall):
    """The height at which the model is widest (biggest cross-section), between 15% and 85% of its height; of the
    nearly-widest heights, the one nearest its middle."""
    zs = np.linspace(0.15 * tall, 0.85 * tall, 57)
    areas = np.array([model.slice(float(z)).area() for z in zs])
    near = zs[areas >= areas.max() * 0.98]
    return float(min(near, key=lambda z: abs(z - tall / 2)))


def _inside(cs, pts):
    """Which of the points (an N x 2 array) are inside the flat shape."""
    inside = np.zeros(len(pts), bool)
    x, y = pts[:, 0], pts[:, 1]
    for poly in cs.to_polygons():
        p = np.asarray(poly, float)
        q = np.roll(p, -1, axis=0)
        for (x1, y1), (x2, y2) in zip(p, q):
            if y1 == y2:
                continue
            inside ^= ((y1 > y) != (y2 > y)) & (x < (x2 - x1) * (y - y1) / (y2 - y1) + x1)
    return inside


def key_spots(room, most=4, apart=15.0):
    """Up to `most` places in `room` (the parting plane's free silicone), as far apart as they can be."""
    if room.is_empty():
        return []
    b = room.bounds()
    xs, ys = np.arange(b[0], b[2] + 0.01, 1.0), np.arange(b[1], b[3] + 0.01, 1.0)
    grid = np.array([(x, y) for x in xs for y in ys])
    if not len(grid):
        return []
    pts = grid[_inside(room, grid)]
    if not len(pts):
        return []
    c = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
    chosen = [pts[int(np.argmax(np.hypot(*(pts - c).T)))]]
    while len(chosen) < most:
        d = np.min([np.hypot(*(pts - q).T) for q in chosen], axis=0)
        k = int(np.argmax(d))
        if d[k] < apart:
            break
        chosen.append(pts[k])
    return [tuple(map(float, q)) for q in chosen]


def high_points(model, zp, avoid_xy, avoid_r, most=3):
    """The model's high points other than its top (ears, a raised hand): the tops of bumps that stand 3 mm or more above
    what's round them, above the split. Air would be trapped there when you cast, so each gets an air vent."""
    v = np.asarray(model.to_mesh().vert_properties)[:, :3]
    cell, R = 2.0, 4
    x0, y0 = v[:, 0].min(), v[:, 1].min()
    ix = ((v[:, 0] - x0) / cell).astype(int)
    iy = ((v[:, 1] - y0) / cell).astype(int)
    nx, ny = ix.max() + 1, iy.max() + 1
    hm = np.full((nx, ny), -np.inf)
    np.maximum.at(hm, (ix, iy), v[:, 2])
    P = np.pad(hm, R + 2, constant_values=-np.inf)

    def shifted(dx, dy):
        return P[R + 2 + dx:R + 2 + dx + nx, R + 2 + dy:R + 2 + dy + ny]

    wmax = np.max([shifted(dx, dy) for dx in range(-R, R + 1) for dy in range(-R, R + 1) if dx * dx + dy * dy <= R * R], axis=0)
    ring = [shifted(dx, dy) for dx in range(-R - 2, R + 3) for dy in range(-R - 2, R + 3)
            if (R + 0.5) ** 2 <= dx * dx + dy * dy <= (R + 2) ** 2]
    ring_low = np.min([np.where(np.isfinite(r), r, zp) for r in ring], axis=0)
    peaks = np.isfinite(hm) & (hm >= wmax) & (hm > zp + 5.0) & (hm - ring_low >= 3.0)
    found = []
    for i, j in sorted(zip(*np.nonzero(peaks)), key=lambda c: -hm[c]):
        mask = (ix == i) & (iy == j)
        k = np.flatnonzero(mask)[int(np.argmax(v[mask, 2]))]
        p = v[k]
        if math.hypot(p[0] - avoid_xy[0], p[1] - avoid_xy[1]) < avoid_r:
            continue
        if any(math.hypot(p[0] - q[0], p[1] - q[1]) < 12.0 for q in found):
            continue
        found.append((float(p[0]), float(p[1]), float(p[2])))
        if len(found) == most:
            break
    return found


def _pin(length):
    """A loose pin with its ends chamfered 0.5 mm (they find the hole, and print with no droop)."""
    r = PIN_D / 2
    return (M.cylinder(length - 1.0, r, r, 48).translate((0, 0, 0.5)) + M.cylinder(length, r - 0.5, r - 0.5, 48)).hull()


def two_part(s, folder=None, bed=None):
    made = Made()
    try:
        model = _sized(s["model"], folder, float(s["size"]), s["size_by"])
    except (ValueError, repair.RepairFailed) as e:
        made.warnings.append(str(e))
        return made
    mb = model.bounding_box()
    tall = mb[5] - mb[2]
    t, top, g = float(s["silicone"]), float(s["over"]), gap()
    # where the halves split
    if s["split"] == "middle":
        zp = tall / 2
    elif s["split"] == "custom":
        zp = min(max(float(s["split_mm"]), 0.1 * tall), 0.9 * tall)
    else:
        zp = widest_at(model, tall)
    zp = round(zp * 2) / 2
    H = tall + top                                                  # the silicone's top
    utop = H + SPILL + BAR_T                                        # the top frame's rim
    # the box: a rounded rectangle round the model with the silicone's thickness all round
    sil = model.project()
    sb = sil.bounds()
    cx, cy = (sb[0] + sb[2]) / 2, (sb[1] + sb[3]) / 2
    W, D = sb[2] - sb[0] + 2 * t, sb[3] - sb[1] + 2 * t
    inner = makers.rounded_rect(W, D, min(CORNER, t)).translate((cx, cy))
    outer = inner.offset(FRAME_T, ROUND, circular_segments=64)
    flange = inner.offset(FRAME_T + FL_W, ROUND, circular_segments=64)
    ring, fring = outer - inner, flange - inner
    # the pour spout at the model's top, with a little funnel where it comes out of the silicone
    v = np.asarray(model.to_mesh().vert_properties)[:, :3]
    sx, sy, sz = map(float, v[int(np.argmax(v[:, 2]))])
    sp = float(s["spout"])
    spout = M.cylinder(utop - (sz - 3.0), sp / 2, sp / 2, 48).translate((sx, sy, sz - 3.0))
    room_r = min(W / 2 - abs(sx - cx), D / 2 - abs(sy - cy)) - sp / 2 - 3.0
    flare = min(6.0, room_r, top + 1.0)
    if flare >= 1.0:
        spout = spout + M.cylinder(flare, sp / 2, sp / 2 + flare, 48).translate((sx, sy, H + 1.0 - flare))
    # air vents from its other high points, up through the silicone
    vents = []
    for vx, vy, vz in high_points(model, zp, (sx, sy), sp / 2 + flare + 8.0):
        rod = M.cylinder(H + 2.0 - (vz - 2.0), VENT_D / 2, VENT_D / 2, 24).translate((vx, vy, vz - 2.0))
        if (rod ^ model).volume() > 1.0:
            vents.append(rod)
    cast = M.batch_boolean([model, spout] + vents, ADD)
    # the parting plate: the model drops through a hole the shape of its lower half; cone keys on top
    below = model.trim_by_plane((0, 0, -1), -zp).project()
    hole = below.offset(g, ROUND)
    room = (inner.offset(-(KEY_D / 2 + 2.0), ROUND) - hole.offset(KEY_D / 2 + 2.0, ROUND))
    spots = key_spots(room)
    cones = M.batch_boolean([M.cylinder(KEY_H + 0.01, KEY_D / 2, KEY_D / 2 - KEY_H, 48).translate((x, y, zp - 0.01))
                             for x, y in spots], ADD) if spots else M()
    # the pins: two along one long side, one on the other, so the frames only go together one way
    d = FRAME_T + FL_W / 2
    if W >= D:
        a = max(W / 2 - CORNER - 2.0, PIN_D)
        pin_xy = [(cx - a, cy + D / 2 + d), (cx + a, cy + D / 2 + d), (cx + a, cy - D / 2 - d)]
    else:
        a = max(D / 2 - CORNER - 2.0, PIN_D)
        pin_xy = [(cx + W / 2 + d, cy - a), (cx + W / 2 + d, cy + a), (cx - W / 2 - d, cy + a)]
    pin_holes = CS.batch_boolean([makers.circle(PIN_D + 2 * g).translate(p) for p in pin_xy], ADD)
    # the bottom frame prints flange down and is turned over to use, so its holes are drawn turned over too
    turned_holes = CS.batch_boolean([makers.circle(PIN_D + 2 * g).translate((x, 2 * cy - y)) for x, y in pin_xy], ADD)
    # each part's name is cut into its flange, on the side with one pin, in the room between the corner and that pin
    lo, hi = -(max(W, D) / 2 - CORNER), a - PIN_D - 3.0

    def label(text, turned=False):
        cs = makers.centred(text2d.text_shape(text, "Arial Black", 5.0))
        if cs.is_empty():
            return cs
        b = cs.bounds()
        if b[2] - b[0] > hi - lo or b[3] - b[1] > FL_W - 5.0:
            return CS()                                                    # (no room on a very small box)
        along = (lo + hi) / 2
        if W >= D:
            x, y = cx + along, cy - D / 2 - d
        else:
            cs = cs.rotate(90.0)
            x, y = cx - W / 2 - d, cy + along
        return cs.translate((x, 2 * cy - y if turned else y))

    plate = makers.soft_extrude(flange, PART_T, zp - PART_T, 0.8)
    plate = plate - makers.extrude(hole + pin_holes, PART_T + 2.0, zp - PART_T - 1.0) + cones
    plate = plate - makers.extrude(label("PLATE"), 1.0, zp - 0.8)
    # the frames: bottomless rounded boxes, each with its flange where they meet (both print standing on the flange)
    top_frame = makers.soft_extrude(ring, utop - zp, 0.0, 0.8) + makers.extrude(fring, FL_T, 0.0)
    low_h = zp + t + SPILL
    bottom_frame = makers.soft_extrude(ring, low_h, 0.0, 0.8) + makers.extrude(fring, FL_T, 0.0)
    top_frame = top_frame - makers.extrude(pin_holes, FL_T + 2.0, -1.0) - makers.extrude(label("1 TOP"), 1.0, FL_T - 0.8)
    bottom_frame = (bottom_frame - makers.extrude(turned_holes, FL_T + 2.0, -1.0)
                    - makers.extrude(label("2 BOTTOM", turned=True), 1.0, FL_T - 0.8))
    # the holder bar across the top frame, in two notches, with a hole the spout drops through
    if W <= D:
        bar_w = max(16.0, sp + 8.0)
        notch = CS.square((W + FRAME_T + 2.0, bar_w + 2 * g), True).translate((cx, sy))
        bar_cs = CS.square((W + FRAME_T + 2.0, bar_w), True).translate((cx, sy))
    else:
        bar_w = max(16.0, sp + 8.0)
        notch = CS.square((bar_w + 2 * g, D + FRAME_T + 2.0), True).translate((sx, cy))
        bar_cs = CS.square((bar_w, D + FRAME_T + 2.0), True).translate((sx, cy))
    notch = notch ^ inner.offset(FRAME_T / 2, ROUND, circular_segments=64)
    bar_cs = (bar_cs ^ inner.offset(FRAME_T / 2 - g, ROUND, circular_segments=64)) - makers.circle(sp + 2 * g).translate((sx, sy))
    top_frame = top_frame - makers.extrude(notch, BAR_T + 1.0, utop - zp - BAR_T)
    bar = makers.soft_extrude(bar_cs, BAR_T, 0.0, 0.8)
    pin_len = 2 * FL_T + PART_T
    # put together (as for the first pour): bottom frame flange up, the plate on it, the top frame on the plate
    U = top_frame.translate((0, 0, zp))
    L = bottom_frame.translate((0, -cy, 0)).rotate((180.0, 0.0, 0.0)).translate((0, cy, zp - PART_T))   # (turned over)
    bar_on = bar.translate((0, 0, utop - BAR_T))
    pins_on = [_pin(pin_len).translate((x, y, zp - PART_T - FL_T)) for x, y in pin_xy]
    half1 = makers.extrude(inner, H - zp, zp) - cast - cones
    half2 = (makers.extrude(inner, zp + t, -t) + cones) - cast
    made.together = {"top frame": U, "bottom frame": L, "parting plate": plate, "holder bar": bar_on,
                     "pins": pins_on, "model": cast, "first half": half1, "second half": half2,
                     "split": zp, "keys": spots, "vents": len(vents), "silicone top": H}
    # the parts, laid out to print
    ms, ws, cs_ = int(s["base_slot"]), int(s["wall_slot"]), int(s["model_slot"])
    from . import project
    items = []
    for slot, solid, name in ((ws, top_frame, "top frame"), (ws, bottom_frame, "bottom frame"),
                              (ms, plate.translate((0, 0, -(zp - PART_T))), "parting plate"),
                              (ms, bar, "holder bar for the spout"),
                              *[(ms, _pin(pin_len), f"pin {k + 1}") for k in range(len(pin_xy))],
                              (cs_, cast, "your model, with its pour spout" + (" and air vents" if vents else ""))):
        b = solid.bounding_box()
        solid = solid.translate((-(b[0] + b[3]) / 2, -(b[1] + b[4]) / 2, -b[2]))
        items.append({"id": name, "solids": [solid], "qty": 1, "colored": [(slot, solid)]})
    # packed onto as few printer plates as fit (one long row ran past the bed)
    packed = project.pack(items, tuple(bed) if bed else (256.0, 256.0, 256.0))
    plates = [{"id": f"plate{k + 1}", "title": f"Plate {k + 1}",
               "objects": [{"name": c["name"], "parts": [(sl, so, c["name"]) for sl, so in c["colored"]]} for c in pl["colored"]]}
              for k, pl in enumerate(packed)]
    for pl in plates:
        for o in pl["objects"]:
            for sl, so, nm in o["parts"]:
                made.add(sl, so, nm)
    made.plates = plates if len(plates) > 1 else None
    # the picture: the bottom frame with the plate and the model in it, the top frame lifted off above
    lift = utop - zp + 15.0
    made.preview = [(ws, L, "bottom frame"), (ms, plate, "parting plate"), (cs_, cast, "your model"),
                    (ms, M.batch_boolean(pins_on, ADD), "pins"),
                    (ws, U.translate((0, 0, lift)), "top frame (lifted off)"), (ms, bar_on.translate((0, 0, lift)), "holder bar")]
    if s["show_silicone"]:
        made.preview.append((8, half1.translate((0, 0, lift)), "the first half of silicone (poured, not printed)"))
    made.view = 0.6
    # the notes
    ml1, ml2 = half1.volume() / 1000.0, half2.volume() / 1000.0
    where = {"widest": "at its widest part", "middle": "half way up", "custom": "where you chose"}[s["split"]]
    made.notes.append(f"A two-part mould box for your whole model ({mb[3] - mb[0]:.0f} x {mb[4] - mb[1]:.0f} x {tall:.0f} mm). "
                      f"The silicone splits {zp:g} mm up ({where}), with {t:g} mm round the model and {top:g} mm over the top.")
    made.notes.append(f"Silicone: the first (top) half takes about {ml1 * 1.1:.0f} ml ({ml1 * 1.1 * SILICONE_G_ML:.0f} g) and the "
                      f"second (bottom) half about {ml2 * 1.1:.0f} ml ({ml2 * 1.1 * SILICONE_G_ML:.0f} g), each with 10% to spare "
                      f"(the spaces are {ml1:.0f} ml and {ml2:.0f} ml). Mix each half just before you pour it. Use mould-making "
                      "silicone (platinum cure, Shore A 10-30).")
    made.notes.append(f"Print the two frames standing on their flanges, and the parting plate, the holder bar and the "
                      f"{len(pin_xy)} pins flat: no supports. Print your model standing up with its spout on top (it may need "
                      "supports under its own overhangs), then sand it smooth: the silicone copies every layer line.")
    made.notes.append("First half: stand the bottom frame on the table, flange up, and lay the parting plate on it. Drop your "
                      "model through the plate's hole and press plasticine into any gap round it, level with the plate. Put the "
                      f"top frame on, push the {len(pin_xy)} pins through the flanges (they only line up one way) and clip the "
                      "flanges together all round with binder clips (32 mm). Lay the holder bar in the top frame's two notches "
                      "with the spout through its hole, so the model hangs straight and can't float. Seal the outside seams with "
                      "hot glue or plasticine, then pour slowly into one corner, not onto the model, until the spout's little "
                      "funnel only just shows.")
    made.notes.append("Second half: when it has set (see the tin, often 4-24 hours), unclip, turn it all over, and lift off the "
                      "bottom frame and the parting plate; pick off the plasticine and leave the model in the silicone. Brush "
                      "or spray release agent all over the silicone (without it the second half sticks to the first for good). "
                      f"Put the bottom frame back on with the pins, clip it, and pour the second half until it is {SPILL:g} mm "
                      "below the rim.")
    made.notes.append("To take it apart: when set, unclip, pull the pins out, slide both frames off, and peel the two halves "
                      "apart at the line. Take the model out. The cone keys line the halves up again every time.")
    made.notes.append("To cast: put the halves together, hold them with the frames or rubber bands, and pour through the funnel "
                      "hole" + (f"; the air comes out of the {len(vents)} vent hole{'s' if len(vents) > 1 else ''}." if vents else ".")
                      + " Trim the spout" + (" and vent" if vents else "") + " stubs off each copy.")
    if not spots:
        made.notes.append("There was no room for keys round the model: give it more silicone round it so the halves line up.")
    if t < 12:
        made.notes.append("Tip: for a mould in two halves, 12-15 mm of silicone round the model keeps the halves from bending.")
    span_xy = flange.bounds()
    if max(span_xy[2] - span_xy[0], span_xy[3] - span_xy[1]) > 250 or utop - zp > 250 or low_h > 250:
        made.warnings.append("The box is bigger than a 256 mm printer bed: make the model smaller or the silicone thinner.")
    made.notes.append("Your model file isn't changed.")
    from .finishing import palette
    made.palette = palette([(ms, "#343A40"), (ws, "#F2C230"), (cs_, "#1976B9"), (8, "#F3EFE6")])
    return made


TEMPLATES = {
    "mould_box": {
        "title": "Mould box for silicone", "group": GROUP, "outputs": ["3d"], "build": mould_box, "needs_folder": True,
        "about": "Any model becomes a mould box: the model (one, two, four or six copies) printed on a base plate, and wall panels "
                 "that follow its shape and clip together. Pour in silicone, peel the walls off, and you have a mould for candles, "
                 "soap, plaster or resin. For a shape with no flat side, pick 'Whole 3D shape': a box in two halves with keys, "
                 "a pour hole and air vents. It says how much silicone to mix.",
        "fields": [F("model", "Your model (any STL, OBJ or the like)", "model", "sample:heart"),
                   CHOICE("size_by", "Size it by", "keep", {"keep": "Keep its size", "height": "Its height", "longest": "Its longest side"}),
                   when(MM("size", "Make it this big", 60, 10, 300, step=5), size_by=["height", "longest"]),
                   CHOICE("kind", "What kind of mould", "open", KINDS),
                   when(CHOICE("copies", "How many in one mould", "4", COPIES), kind=["open"]),
                   when(CHOICE("split", "Where the two halves split", "widest", SPLITS), kind=["whole"]),
                   when(MM("split_mm", "Split this high up the model", 30, 2, 300, step=1), kind=["whole"], split=["custom"]),
                   MM("silicone", "Silicone round it", 10, 5, 25, step=1),
                   MM("over", "Silicone over the top", 10, 4, 25, step=1),
                   when(MM("flat", "Flatten its bottom (the opening)", 1.0, 0, 20, step=0.5), kind=["open"]),
                   when(MM("spout", "Pour hole width", 10, 6, 20, step=1), kind=["whole"]),
                   when(CHOICE("pieces", "Wall panels", "auto", {"auto": "Split at the pinches", "2": "Two", "3": "Three", "4": "Four", "6": "Six"}), kind=["open"]),
                   CHECK("show_silicone", "Show the silicone in the picture", True),
                   SLOT("base_slot", "Base plate colour (the parting plate, bar and pins)", 1), SLOT("wall_slot", "Wall colour (the frames)", 2),
                   when(SLOT("model_slot", "Model colour", 3), kind=["whole"])]},
}


def _join_library():
    makers.TEMPLATES.update(TEMPLATES)
    if GROUP not in makers.GROUPS:
        makers.GROUPS.append(GROUP)


_join_library()
