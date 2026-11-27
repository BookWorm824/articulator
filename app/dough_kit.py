"""The dough tool kit (an idea tool, from the build list: items 2 and 20).

One theme, a whole kit for play dough (and kinetic sand):
  roller     a rolling pin with a pattern all round it, and two handles that snap onto its ends and spin
  stampers   round stampers, one piece each: a chunky knob to hold, a flared neck, and a raised picture on the face
  embosser   two patterned plates hinged like a book (printed flat, already joined): press dough between them
  press      a hinged press like tongs: two heads with a puffy hollow of the shape, so a ball of dough comes out as a 3D shape
  pieces     dress-up pieces with a pointed peg on the back that push into dough (eyes, buttons, hats, ears, stars)

Everything prints with no supports: stampers stand on their knob with a 45 degree flare, the hinges have six-sided knuckles,
the press's hinge stands on posts at the height where the two heads meet. Gaps come from your printer's calibration.
"""
from __future__ import annotations

import math

import manifold3d
import numpy as np
from scipy import ndimage

M = manifold3d.Manifold
CS = manifold3d.CrossSection
ROUND = manifold3d.JoinType.Round


# ----------------------------------------------------------------------------
# Motifs and patterns
# ----------------------------------------------------------------------------
def motif(kind, size):
    """A little picture as a flat shape, `size` mm across its longest side (the built-in pictures and relief pieces)."""
    from . import makers, relief
    if kind in ("heart", "star", "bow", "paw", "crown", "flower", "snowflake", "note"):
        cs = makers.picture(kind, 1.0)
    elif kind in relief.PIECES:
        cs = relief.PIECES[kind]()
    elif kind in relief.SHAPES:
        cs = relief._shape(dict(relief.LAYER_DEFAULT, shape=kind, width=1.0))
    else:
        cs = CS.circle(0.5, 64)
    cs = makers.centred(cs)
    k = size / max(makers.size_of(cs))
    return cs.scale((k, k))


def dome_tile(cs, step, depth, soft=0.6):
    """A repeating tile of heights (mm) with the motif raised `depth` mm in the middle of each step x step square, its edge
    rounded over by `soft` mm (so dough lets go). Returns h(u, v) for any u, v (it repeats)."""
    from . import makers
    n = 96
    pitch = step / n
    xs = (np.arange(n) + 0.5) * pitch - step / 2
    inside = makers._raster(cs, xs, xs)
    d = ndimage.distance_transform_edt(inside) * pitch
    tile = depth * np.sqrt(np.clip(1 - (1 - np.clip(d / max(soft, 1e-6), 0, 1)) ** 2, 0, 1))
    tile = ndimage.gaussian_filter(tile, 0.8)

    def h(u, v):
        iu = (np.mod(u, step) / pitch - 0.5)
        iv = (np.mod(v, step) / pitch - 0.5)
        return ndimage.map_coordinates(tile, [iv.ravel(), iu.ravel()], order=1, mode="grid-wrap").reshape(np.shape(u))
    return h


def pattern(kind, step, depth, offset_rows=True):
    """Heights h(u, v) in mm for a roller or plate: a built-in texture (scales, brick, weave, dots, waves, hex) or a motif
    repeated (staggered every other row)."""
    from . import relief_more
    if kind in relief_more.TEXTURES:
        return lambda u, v: relief_more.texture(kind, u, v, step) * depth
    tile = dome_tile(motif(kind, step * 0.72), step, depth)
    if not offset_rows:
        return tile
    return lambda u, v: tile(u + (np.floor(v / step) % 2) * step / 2, v)


# ----------------------------------------------------------------------------
# The rolling pin
# ----------------------------------------------------------------------------
def textured_tube(r_out, r_in, length, h, n_around=None, per_mm=4):
    """A tube (rolling pin) whose outside is lifted by h(u, v) mm: u round the outside (mm), v along it. The pattern
    is stretched a hair so it meets itself exactly all the way round."""
    n_u = n_around or max(96, int(2 * math.pi * r_out * per_mm))
    n_v = max(8, int(length * per_mm))
    a = np.linspace(0, 2 * math.pi, n_u, endpoint=False)
    v = np.linspace(0, length, n_v + 1)
    U, V = np.meshgrid(a * r_out, v)
    H = np.asarray(h(U, V), dtype=float)
    H[0, :] = H[-1, :] = 0.0                                  # plain ends, so the handles sit flat
    R = r_out + H
    outer = np.stack([R * np.cos(a)[None, :], R * np.sin(a)[None, :], V], axis=-1).reshape(-1, 3)
    inner = np.stack([np.broadcast_to(r_in * np.cos(a), (n_v + 1, n_u)), np.broadcast_to(r_in * np.sin(a), (n_v + 1, n_u)), V], axis=-1).reshape(-1, 3)
    verts = np.vstack([outer, inner])
    off = len(outer)
    faces = []
    for k in range(n_v):
        for i in range(n_u):
            j = (i + 1) % n_u
            a0, a1, b0, b1 = k * n_u + i, k * n_u + j, (k + 1) * n_u + i, (k + 1) * n_u + j
            faces += [(a0, a1, b1), (a0, b1, b0)]                                   # outside, facing out
            faces += [(off + a0, off + b1, off + a1), (off + a0, off + b0, off + b1)]   # the bore, facing in
    for i in range(n_u):                                      # the two end rings
        j = (i + 1) % n_u
        faces += [(i, off + i, off + j), (i, off + j, j)]
        t = n_v * n_u
        faces += [(t + i, t + j, off + t + j), (t + i, off + t + j, off + t + i)]
    mesh = manifold3d.Mesh(vert_properties=np.asarray(verts, dtype=np.float32), tri_verts=np.asarray(faces, dtype=np.uint32))
    solid = M(mesh)
    if solid.is_empty():
        raise ValueError("the roller couldn't be made")
    return solid


def roller_handle(bore, grip_d=30.0, grip_len=46.0, gap=0.4):
    """A handle that snaps into the roller's end and spins. Prints standing on the flat bottom of its bulb: the bulb rolls
    in to a waist, a scalloped collar, then a thick split peg with a small barb that clicks past the bore's mouth."""
    peg_r = bore / 2 - gap
    peg_len = 18.0
    bulb_h = grip_d * 0.55
    bulb = M.sphere(grip_d / 2, 96) ^ M.cube((grip_d * 2, grip_d * 2, grip_d)).translate((-grip_d, -grip_d, 0))   # the top half
    bulb = bulb.scale((1, 1, bulb_h / (grip_d / 2)))
    waist_r = grip_d * 0.38
    stem = M.cylinder(grip_len - bulb_h * 0.6, waist_r, waist_r * 1.18, 64).translate((0, 0, bulb_h * 0.6))
    collar_z = grip_len
    collar = scallop_circle(grip_d * 1.05, 10).extrude(4.0)
    collar = collar ^ M.cylinder(4.0, waist_r * 1.18, waist_r * 1.18 + 4.0, 96)          # (its underside at 45 degrees)
    collar = collar.translate((0, 0, collar_z))
    peg_z = collar_z + 4.0
    peg = M.cylinder(peg_len, peg_r, peg_r, 48).translate((0, 0, peg_z))
    barb = M.cylinder(1.4, peg_r, peg_r + 0.6, 48).translate((0, 0, peg_z + peg_len - 3.0)) + \
        M.cylinder(1.6, peg_r + 0.6, peg_r - 0.5, 48).translate((0, 0, peg_z + peg_len - 1.6))
    slot = M.cube((peg_r * 2 + 3, 1.4, peg_len - 5.0)).translate((-(peg_r * 2 + 3) / 2, -0.7, peg_z + 5.0 + 0.01))
    return bulb + stem + collar + peg + barb - slot


def roller(pattern_h, length=105.0, diameter=42.0, bore=14.0, relief=1.5):
    """The roller standing on its end: the patterned tube, a scalloped collar round each end (a little proud of the
    pattern, so it rolls on its collars over a slab and the pattern prints evenly), and chamfered mouths for the pegs."""
    tube = textured_tube(diameter / 2, bore / 2, length, pattern_h)
    collar_w = 5.0
    R2 = diameter / 2 + relief + 0.6
    ring = scallop_circle(2 * R2, 14).extrude(collar_w) - CS.circle(bore / 2, 64).extrude(collar_w)
    top = ring ^ M.cylinder(collar_w, diameter / 2 - 0.5, diameter / 2 - 0.5 + collar_w, 128)   # (its underside at 45 degrees)
    bottom = ring
    tube = tube + bottom + top.translate((0, 0, length - collar_w))
    mouth = M.cylinder(1.2, bore / 2 + 1.0, bore / 2, 48)
    tube = tube - mouth.translate((0, 0, -0.01)) - mouth.mirror((0, 0, 1)).translate((0, 0, length + 0.01))
    # a groove inside each end where the handle's barb clicks in (it is 16.4 mm in when the handle is pushed home), with
    # 45 degree edges so it prints inside the upright tube; the barb then turns freely in it and can't pull straight out
    r0, r1 = bore / 2, bore / 2 + 0.9
    groove = M.cylinder(0.9, r0, r1, 48) + M.cylinder(2.4, r1, r1, 48).translate((0, 0, 0.9)) + M.cylinder(0.9, r1, r0, 48).translate((0, 0, 3.3))
    for z in (BARB_IN - 2.1, length - BARB_IN - 2.1):
        tube = tube - groove.translate((0, 0, z))
    return tube


BARB_IN = 16.4            # how far into the roller the handle's barb sits when the handle is pushed home


# ----------------------------------------------------------------------------
# Stampers
# ----------------------------------------------------------------------------
def scallop_circle(d, bumps=12, depth=0.09):
    """A round outline with soft scallops round its edge (the kit's signature shape)."""
    r = d / 2
    a = np.linspace(0, 2 * math.pi, 240, endpoint=False)
    rr = r * (1 - depth / 2 + depth / 2 * np.cos(bumps * a))
    return CS([[(float(x), float(y)) for x, y in zip(rr * np.cos(a), rr * np.sin(a))]])


def stamper(face_cs, diameter=48.0, relief=1.8, knob_d=28.0, mirror=True):
    """A one-piece stamper standing on its knob: a flat-topped scalloped mushroom knob (the flat top is on the bed),
    a short neck, a 45 degree flare up to the round face, a 3 mm rounded rim and the raised picture (back to front, so its
    print in the dough reads the right way)."""
    R = diameter / 2
    neck_r = 7.5
    knob_h, shoulder = 8.0, (knob_d / 2 - neck_r)
    knob = scallop_circle(knob_d, 10).extrude(knob_h)
    knob = knob ^ M.cylinder(knob_h, knob_d / 2 - 2.5, knob_d / 2 + 5.5, 96)           # (a broad chamfer round the bed edge reads as a dome)
    taper = M.cylinder(shoulder, knob_d / 2 * 0.93, neck_r, 96).translate((0, 0, knob_h))   # the shoulder rolls in to the neck
    neck_h = 6.0
    neck = M.cylinder(neck_h, neck_r, neck_r, 64).translate((0, 0, knob_h + shoulder))
    z = knob_h + shoulder + neck_h
    flare = M.cylinder(R - neck_r, neck_r, R, 128).translate((0, 0, z))               # 45 degrees
    z += R - neck_r
    plate = M.cylinder(3.0, R, R, 128).translate((0, 0, z))
    z += 3.0
    rim = _rounded_relief(CS.circle(R, 128) - CS.circle(R - 3.0, 128), 2.0, soft=1.6).translate((0, 0, z - 0.01))
    face = face_cs.mirror((1, 0)) if mirror else face_cs
    face = face.offset(0.6, ROUND, 2.0, 32)                    # bolder strokes: dough fills in thin lines
    face = face ^ CS.circle(R - 5.0, 128)
    pic = _rounded_relief(face, relief, soft=0.6).translate((0, 0, z - 0.01))
    return knob + taper + neck + flare + plate + rim + pic


def _rounded_relief(cs, height, soft=0.8):
    """A flat shape raised `height` mm with its top edge rounded over (dough lets go of rounded edges)."""
    out = M()
    steps = 5
    soft = min(soft, height * 0.6)
    base_h = height - soft
    if base_h > 0:
        out = cs.extrude(base_h)
    for k in range(steps):
        t0, t1 = k / steps, (k + 1) / steps
        inset = soft * (1 - math.sqrt(1 - t1 * t1))
        layer = cs.offset(-inset, ROUND, 2.0, 32)
        if layer.is_empty():
            break
        out = out + layer.extrude(soft / steps + 0.001).translate((0, 0, base_h + t0 * soft))
    return out


# ----------------------------------------------------------------------------
# Hinges (six-sided knuckles, a pin held by the first part) at any height
# ----------------------------------------------------------------------------
def hinge(length, zc, knuckle=7.0, gap=0.3, n=5):
    """A hinge along x at height zc: ({'a': first part's knuckles, posts and pin}, {'b': the second part's}, clear),
    clear = how far from the hinge line each part's flat body must start."""
    Rk = knuckle / math.sqrt(3)
    rp = round(knuckle * 0.22, 2)
    s = (length - (n - 1) * gap) / n
    hexa = CS.circle(Rk, 6).rotate(90)
    a, b = M(), M()
    for i in range(n):
        x0 = -length / 2 + i * (s + gap)
        k = hexa.extrude(s).rotate((0, 90, 0)).translate((x0, 0, zc))
        post_h = zc - knuckle / 2
        post = M.cube((s, Rk, post_h + 0.5)).translate((x0, -Rk / 2, 0)) if post_h > 0 else M()
        if i % 2 == 0:
            a = a + k + post
        else:
            hole = M.cylinder(s + 1, rp + gap, rp + gap, 32).rotate((0, 90, 0)).translate((x0 - 0.5, 0, zc))
            b = b + (k - hole) + post
    a = a + M.cylinder(length, rp, rp, 32).rotate((0, 90, 0)).translate((-length / 2, 0, zc))
    return a, b, Rk + gap


# ----------------------------------------------------------------------------
# The embosser and the press
# ----------------------------------------------------------------------------
def heightfield_plate(outline, top_z, h, pitch=0.25):
    """A plate shaped like `outline`, top_z thick, with heights h(x, y) raised on top (cut to the outline)."""
    from . import relief
    b = outline.bounds()
    xs = np.arange(b[0] - pitch, b[2] + 2 * pitch, pitch)
    ys = np.arange(b[1] - pitch, b[3] + 2 * pitch, pitch)
    X, Y = np.meshgrid(xs, ys)
    Z = top_z + np.maximum(np.asarray(h(X, Y), dtype=float), 0)
    field = relief._heightfield(Z[::-1], pitch).translate((xs[0], ys[0], 0.0))
    return field ^ outline.extrude(float(Z.max()) + 1)


def embosser(pattern_h, size=70.0, thick=4.0, gap=0.3, margin=4.0, relief=1.5, dough=6.0):
    """Two square patterned plates joined by a hinge along one edge, lying open and flat. Close it like a book over a slab
    of dough and press. The hinge stands on posts half a dough-slab above the patterns, so when it is shut the two
    patterns face each other `dough` mm apart. Returns (first part, second part, the second part's 'moves')."""
    from . import makers
    knuckle = max(7.0, thick * 1.8)
    zc = thick + relief + dough / 2
    n = max(5, int(size / 11.0) | 1)                          # (knuckles about 10 mm long: the pin never spans far over nothing)
    a_k, b_k, clear = hinge(size, zc, knuckle, gap, n)
    plate = makers.rounded_rect(size, size, 10.0)
    inner = plate.offset(-margin, ROUND, 2.0, 32)
    pa = heightfield_plate(plate, thick, lambda X, Y: pattern_h(X, Y) * makers._raster(inner, X[0], Y[:, 0]))
    rim_h = zc - thick                                        # the rims meet when it shuts, holding the patterns a slab apart
    rim = (plate - plate.offset(-3.0, ROUND, 2.0, 32))
    pa = pa + _rounded_relief(rim, rim_h, soft=1.0).translate((0, 0, thick - 0.01))
    a = pa.translate((0, -(clear + size / 2), 0))
    b = pa.mirror((0, 1, 0)).translate((0, clear + size / 2, 0))
    tab = M.cube((size, clear + 1.0, thick)).translate((-size / 2, -(clear + 1.0), 0))
    rp = knuckle * 0.22
    y0 = 0.0 if zc - rp > thick + 0.5 else rp + gap + 0.6    # (only a low hinge's strip must stay clear of the pin)
    tab_b = M.cube((size, clear + 1.0 - y0, thick)).translate((-size / 2, y0, 0))
    a = a + a_k + _owned(tab, a_k, size, gap, first=True, n=n)
    b = b + b_k + _owned(tab_b, b_k, size, gap, first=False, n=n)
    moves = {"kind": "turn", "axis": [1.0, 0.0, 0.0], "at": [0.0, 0.0, round(zc, 2)], "lo": 0.0, "hi": 180.0}
    return a, b, moves


def _owned(tab, knuckles, length, gap, first, n=5):
    """The strip joining a part's body to its own knuckles only (not across the other part's knuckles)."""
    s = (length - (n - 1) * gap) / n
    keep = M()
    for i in range(n):
        if (i % 2 == 0) == first:
            x0 = -length / 2 + i * (s + gap)
            keep = keep + M.cube((s, 400, 400)).translate((x0, -200, -1))
    return tab ^ keep


def press(face_cs, depth=6.0, arm=70.0, gap=0.3, longest=240.0):
    """Hinged tongs whose two heads each hold half of a puffy shape as a hollow: squeeze a ball of dough between them and
    it comes out as a fat 3D shape. Printed open and flat, heads up. Returns (first part, second part, moves)."""
    from . import makers, relief
    w, l = makers.size_of(face_cs)
    if l > w:                                                 # a tall shape lies across the head, so the tongs stay short
        face_cs = face_cs.rotate(90)
        w, l = l, w
    head_d = max(w, l) + 16.0
    head = scallop_circle(head_d, 8, 0.12)                   # a round scalloped head (the kit's signature shape)
    arm = max(30.0, min(arm, longest / 2 - 6.0 - head_d))     # (6 mm: the hinge's own clearance)
    hh = depth + 4.0                                          # each head: the hollow, and 4 mm of floor under it
    knuckle = 8.0
    a_k, b_k, clear = hinge(26.0, hh, knuckle, gap)
    # the hollow: a puffy dome of the shape, pressed down into the head's top
    lay = relief.read_layers('[{"what": "shape", "profile": "puffy", "height": %f}]' % depth)
    dome, _, _, _ = relief.build(lay, "", given=[face_cs])
    cy = clear + arm + head_d / 2
    block = _rounded_relief(head, hh, soft=1.2)
    dome = dome.translate((-(dome.bounding_box()[0] + dome.bounding_box()[3]) / 2, -(dome.bounding_box()[1] + dome.bounding_box()[4]) / 2, 0))
    hollow = dome.mirror((0, 0, 1)).translate((0, 0, hh + 0.01))
    # a shallow groove round the hollow takes the spare dough (so the halves close and the shape comes out clean)
    ring = makers.centred(face_cs).offset(3.0, ROUND, 2.0, 48) - makers.centred(face_cs).offset(1.2, ROUND, 2.0, 48)
    hollow = hollow + ring.extrude(1.2).translate((0, 0, hh - 1.2 + 0.01))
    head_a = (block - hollow).translate((0, -cy, 0))
    head_b = (block - hollow.mirror((0, 1, 0))).translate((0, cy, 0))      # (mirrored, so the halves meet when it closes)
    arm_w = 22.0
    arm_t = round(min(8.0, hh - knuckle * 0.22 - gap - 0.6), 2)   # (the arms stay under the pin, so the halves never print joined)
    arm_a = makers.rounded_rect(arm_w, arm + 2, 3.0).extrude(arm_t).translate((0, -(clear + arm / 2), 0))
    arm_b = arm_a.mirror((0, 1, 0))
    # the hinge end: a block under each part's own knuckles, joined to its arm
    tab = M.cube((26.0, clear + 2.0, arm_t)).translate((-13.0, -(clear + 2.0), 0))
    a = head_a + arm_a + a_k + _owned(tab, a_k, 26.0, gap, first=True)
    b = head_b + arm_b + b_k + _owned(tab.mirror((0, 1, 0)), b_k, 26.0, gap, first=False)
    moves = {"kind": "turn", "axis": [1.0, 0.0, 0.0], "at": [0.0, 0.0, round(hh, 2)], "lo": 0.0, "hi": 180.0}
    return a, b, moves


# ----------------------------------------------------------------------------
# Peg-in pieces
# ----------------------------------------------------------------------------
def joined(face_cs):
    """A shape made of separate bits (a paw's toe pads) gets a rounded backing round them all, so it is one piece."""
    if len(face_cs.decompose()) <= 1:
        return face_cs
    return face_cs.hull().offset(2.0, ROUND, 2.0, 48)


def piece_outline(face_cs, peg_w=8.0, peg_len=11.0):
    """A dress-up piece's flat outline: its shape (on a backing if it is in bits) and the pointed tab out of its bottom edge."""
    from . import makers
    face_cs = joined(face_cs)
    b = face_cs.bounds()
    cx = (b[0] + b[2]) / 2
    cy = (b[1] + b[3]) / 2                                    # (the tab reaches into the middle, so it always joins on)
    stick = makers.poly([(cx - peg_w / 2, cy), (cx + peg_w / 2, cy), (cx + peg_w / 2, b[1] - peg_len + peg_w / 2),
                         (cx, b[1] - peg_len), (cx - peg_w / 2, b[1] - peg_len + peg_w / 2)])
    return face_cs + stick


def peg_piece(face_cs, thick=5.0, peg_w=8.0, peg_len=11.0, step=1.5):
    """A flat dress-up piece with a pointed tab sticking out from its bottom edge, in its own plane (so it prints flat,
    smooth face on the bed): push the tab into the dough. A raised inner step on top gives it a second level."""
    body = _rounded_relief(piece_outline(face_cs, peg_w, peg_len), thick, soft=1.2)
    inner = face_cs.offset(-2.5, ROUND, 2.0, 32) if len(face_cs.decompose()) <= 1 else face_cs    # (bits: the picture itself stands up)
    if not inner.is_empty() and inner.area() > 20:
        body = body + _rounded_relief(inner, step, soft=0.8).translate((0, 0, thick - 0.01))
    return body


def tray_layout(outlines, gap=1.0, spacing=3.0):
    """(cell size, tray width, tray depth, [the middle of each piece's well]) for the sorting tray."""
    from . import makers
    n = len(outlines)
    cols = 2 if n > 2 else n
    rows = math.ceil(n / cols)
    cell = max(50.0, max(max(makers.size_of(c)) for c in outlines) + 2 * gap + 8.0)
    tw, th = cols * cell + (cols - 1) * spacing, rows * cell + (rows - 1) * spacing
    return cell, tw, th, [(-tw / 2 + cell / 2 + (k % cols) * (cell + spacing), th / 2 - cell / 2 - (k // cols) * (cell + spacing)) for k in range(n)]


def tray(outlines, gap=1.0, depth=4.0, floor=2.0, wall=4.0, spacing=3.0):
    """A straight rounded tray with one rounded-square well per piece (two across when there are more than two) and the
    piece's own shaped pocket (tab and all) in each, with a finger notch, so every piece has its place."""
    from . import makers
    cell, tw, th, places = tray_layout(outlines, gap, spacing)
    out = _rounded_relief(makers.rounded_rect(tw + 2 * wall, th + 2 * wall, 10.0), floor + depth + 2.0, soft=1.5)
    for cs, (cx, cy) in zip(outlines, places):
        out = out - makers.rounded_rect(cell, cell, 8.0).translate((cx, cy)).extrude(2.01).translate((0, 0, floor + depth))
        c = makers.centred(cs)
        pocket = c.offset(gap, ROUND, 2.0, 32).translate((cx, cy))
        notch = CS.circle(6.0, 48).translate((cx + makers.size_of(c)[0] / 2, cy))
        out = out - (pocket + notch).extrude(depth + 0.01).translate((0, 0, floor))
    return out


# ----------------------------------------------------------------------------
# The maker: one theme, the whole kit
# ----------------------------------------------------------------------------
def _themes():
    """The kit's themes, written by ChatGPT (research/dough-kit-art-direction.json, copied into dough_themes.json)."""
    import json
    from pathlib import Path
    return {t["id"]: t for t in json.loads((Path(__file__).with_name("dough_themes.json")).read_text(encoding="utf-8"))["themes"]}


PIECE_MM = 46.0          # peg-in pieces are too big for the small-parts cylinder (31.7 mm across): this kit is for little ones


def piece_motif(kind):
    """A peg-in piece's shape, big enough that even its narrow side is wider than the small-parts cylinder (34 mm), up to
    64 mm long."""
    from . import makers
    cs = motif(kind, PIECE_MM)
    w, h = makers.size_of(cs)
    k = min(64.0 / max(w, h), max(1.0, 34.0 / max(min(w, h), 1e-6)))
    cs = cs.scale((k, k))
    from . import checks, repair
    for _ in range(6):                                        # a slim shape (a music note) grows until it can't go in
        if not checks.fits_cylinder(repair.from_manifold(peg_piece(cs))[0])["fits"] or max(makers.size_of(cs)) >= 80:
            break
        cs = cs.scale((1.12, 1.12))
    return cs


ROLES = {"roller": ("roller",), "handles": ("handle",), "stampers": ("stamper",), "press": ("press head", "press"), "arms": ("tong", "arm"),
         "embosser": ("embosser",), "pieces": ("piece",), "tray": ("tray",)}


def slots_for(theme):
    """Which filament (1-5, the theme's palette in order) each kind of part prints in, from what ChatGPT said each colour is for."""
    pal = theme["palette"]
    out = {}
    for role, words in ROLES.items():
        hit = next((n for n, c in enumerate(pal, 1) if any(w in c["use"].lower() for w in words)), None)
        out[role] = hit or {"roller": 1, "handles": 2, "stampers": 1, "press": 3, "arms": 2, "embosser": 4, "pieces": 1, "tray": len(pal)}[role]
    return out


def dough_maker(s, output, folder=None, bed=None):
    from . import calibrate, makers, project, text2d
    made = makers.Made()
    themes = _themes()
    theme = themes.get(s["theme"]) or next(iter(themes.values()))
    sl = slots_for(theme)
    bed = bed or (256.0, 256.0, 256.0)
    cal = calibrate.current()
    fit, axle, hinge_gap = float(cal["fit"]), float(cal["axle"]), max(0.3, float(cal["hinge"]))
    D = float(s["stamp_d"])
    items, shown = [], []

    def show(slot, sol, name, at=(0.0, 0.0, 0.0)):
        shown.append((slot, sol.translate(at), name))

    if s["roller"]:
        L = float(s["roller_len"])
        from . import relief_more
        step = 16.0 if theme["roller"] in relief_more.TEXTURES else 2 * math.pi * 21.0 / 4      # (pictures: 4 round, bold)
        rol = roller(pattern(theme["roller"], step, 1.6), length=L)
        hand = roller_handle(14.0, gap=axle)
        items.append({"id": "Roller", "solids": [rol], "qty": 1, "colored": [(sl["roller"], rol)]})
        items.append({"id": "Roller handle", "solids": [hand], "qty": 2, "colored": [(sl["handles"], hand)]})
        show(sl["roller"], rol.rotate((0, 90, 0)).translate((-L / 2, 0, 24.0)), "Roller", (0, 80, 0))
        hb = hand.bounding_box()
        peg_in = hb[5] - 22.0                                 # (the peg goes into the roller)
        for side in (-1, 1):
            h = hand.translate((0, 0, -peg_in)).rotate((0, -90 * side, 0))
            show(sl["handles"], h.translate((side * L / 2 if side > 0 else -L / 2, 80, 24.0)), "Roller handle")
    faces = []
    for k in (theme["stampers"][: int(s["stampers"])] if int(s["stampers"]) else []):
        faces.append((k, motif(k, D * 0.62)))
    if str(s.get("words") or "").strip():
        w = text2d.text_shape(str(s["words"])[:12], s["font"], D * 0.22)
        if not w.is_empty():
            k = (D - 12) / max(makers.size_of(w))
            faces.append(("words", makers.centred(w).scale((min(1.0, k), min(1.0, k)))))
    for n, (k, face) in enumerate(faces):
        st = stamper(face, diameter=D)
        items.append({"id": f"Stamper ({k})", "solids": [st], "qty": 1, "colored": [(sl["stampers"], st)]})
        face_on = st.rotate((80, 0, 0))                       # (shown tipped over, face towards you, like a product photo)
        fb = face_on.bounding_box()
        show(sl["stampers"], face_on.translate((0, 0, -fb[2])), "Stamper", (-(len(faces) - 1) * (D + 12) / 2 + n * (D + 12), 0, 0))
    made.moves = []
    if s["embosser"]:
        from . import cad_fits, relief_more
        es = float(s["plate"])
        estep = es / 3.2 if theme["embosser"] == "waves" else (14.0 if theme["embosser"] in relief_more.TEXTURES else es / 3.5)
        a, b, mv = embosser(pattern(theme["embosser"], estep, 2.0), size=es, gap=hinge_gap)
        both = a + b
        items.append({"id": "Embosser", "solids": [both], "qty": 1, "colored": [(sl["embosser"], both)]})
        half_open = a + cad_fits.moved(b, mv, 105)               # (shown half open, so both patterns show)
        show(sl["embosser"], half_open.rotate((0, 0, 90)), "Embosser", (-200, -60, 0))
        made.moves.append(("Embosser", a, b, mv))
    if s["press"]:
        size = float(s["press_size"])
        a, b, mv = press(motif(theme["press"], size), depth=size * 0.16, gap=hinge_gap, longest=min(bed[0], bed[1]) - 16)
        both = a + b
        items.append({"id": "Press", "solids": [both], "qty": 1, "colored": [(sl["press"], both)]})
        from . import cad_fits
        nearly = a + cad_fits.moved(b, mv, 172)                  # (shown nearly shut, the way it squeezes)
        show(sl["press"], nearly.rotate((0, 0, 90)), "Press", (0, -120, 0))
        made.moves.append(("Press", a, b, mv))
    piece_cs = [piece_motif(k) for k in theme["pieces"][: int(s["pieces"])]] if int(s["pieces"]) else []
    outlines = [piece_outline(cs) for cs in piece_cs]
    places = tray_layout(outlines, fit + 0.85)[3] if piece_cs else []
    tray_at = (230.0, -150.0)
    for n, cs in enumerate(piece_cs):
        pc = peg_piece(cs)
        items.append({"id": f"Peg piece {n + 1}", "solids": [pc], "qty": 1, "colored": [(sl["pieces"], pc)]})
        ob = outlines[n].bounds()
        mid = ((ob[0] + ob[2]) / 2, (ob[1] + ob[3]) / 2)
        if s["tray"]:                                         # (shown in their pockets in the tray)
            show(sl["pieces"], pc, "Peg piece", (tray_at[0] + places[n][0] - mid[0], tray_at[1] + places[n][1] - mid[1], 2.0))
        else:
            show(sl["pieces"], pc, "Peg piece", (tray_at[0] + (n % 2) * 70 - 35, tray_at[1] - (n // 2) * 70 + 35, 0))
    if s["tray"] and piece_cs:
        tr = tray(outlines, gap=fit + 0.85)
        items.append({"id": "Sorting tray", "solids": [tr], "qty": 1, "colored": [(sl["tray"], tr)]})
        show(sl["tray"], tr, "Tray", (tray_at[0], tray_at[1], 0))
    if not items:
        made.warnings.append("Tick at least one tool to make.")
        return made
    plates = project.pack(items, bed)
    made.plates = []
    for n, pl in enumerate(plates):
        objs = [{"name": c["name"], "parts": [(slot, sol, c["name"]) for slot, sol in c["colored"]]} for c in pl["colored"]]
        made.plates.append({"id": f"plate{n + 1}", "title": f"Plate {n + 1}", "objects": objs})
    made.solids = [part for pl in made.plates for o in pl["objects"] for part in o["parts"]]
    made.preview = shown
    made.view = 0.6
    made.palette = [c["hex"] for c in theme["palette"]]
    made.notes.append(f"{theme['name']}: {theme['hero']}")
    made.notes.append("Colours: " + "; ".join(f"filament {n} {c['name']} ({c['use'].rstrip('.')})" for n, c in enumerate(theme["palette"], 1)) + ".")
    made.notes.append(f"Everything prints with no supports, on {len(plates)} plate{'s' if len(plates) != 1 else ''}. Stampers stand on their "
                      "knobs; the roller stands on its end. Print the handles and hinges with 5 walls (PETG is tougher for the hinges); "
                      "0.12 mm layers make the pictures crisper.")
    if s["roller"]:
        made.notes.append(f"Push a handle into each end of the roller until it clicks; they spin ({axle:g} mm of gap, your wheels-and-axles number).")
    if s["embosser"] or s["press"]:
        made.notes.append("The embosser and the press print already hinged: wiggle them open once to free them. The embosser's rims meet "
                          "when it shuts, so the dough comes out an even 6 mm thick; the press's groove takes the spare dough.")
    made.notes.append("For play dough and kinetic sand. Wash in warm soapy water (not the dishwasher). Layer lines can hold dough, "
                      "so these are toys, not kitchen tools.")
    if any(p.get("too_big") for p in plates):
        made.warnings.append(f"Something is bigger than your printer's {bed[0]:g} x {bed[1]:g} mm bed. Make it smaller.")
    return made


def _join():
    from . import makers
    from .makers import F
    themes = _themes()
    makers.TEMPLATES["dough_kit"] = {
        "title": "Dough tool kit", "group": "Dollhouses and toys", "outputs": ["3d"], "build": dough_maker,
        "about": "A whole matching play-dough kit in one theme: a pattern rolling pin with snap-on handles, chunky stampers, a hinged "
                 "embosser, a hinged press that makes 3D shapes, peg-in pieces and a sorting tray. No supports needed.",
        "fields": [F("theme", "Theme", "choice", next(iter(themes)), options={k: t["name"] for k, t in themes.items()}),
                   F("roller", "A pattern rolling pin", "check", True),
                   F("roller_len", "Rolling pin length", "mm", 105.0, min=80.0, max=150.0, step=5.0),
                   F("stampers", "Stampers", "number", 4, min=0, max=5, step=1),
                   F("stamp_d", "Stamper size", "mm", 48.0, min=38.0, max=60.0, step=1.0),
                   F("words", "A stamper with a name or word (optional)", "text", ""),
                   F("font", "Font for the word", "font", "Fredoka Bold"),
                   F("embosser", "A hinged embosser", "check", True),
                   F("plate", "Embosser size", "mm", 66.0, min=50.0, max=110.0, step=5.0),
                   F("press", "A hinged press (makes 3D shapes)", "check", True),
                   F("press_size", "Press shape size", "mm", 44.0, min=30.0, max=70.0, step=2.0),
                   F("pieces", "Peg-in pieces", "number", 4, min=0, max=4, step=1),
                   F("tray", "A sorting tray for the pieces", "check", True)]}


_join()
