"""Ready-made parts for the shape board (CAD plan, stage C5).

Pick a part and type a few sizes; it drops onto the board as ordinary shapes, so anything can be changed afterwards.
Gaps for things that fit together come from your printer's calibration and never grow with the part.
"""
from __future__ import annotations

import math

from . import calibrate, design, text2d


def _shape(kind, size, at, **more):
    return {"shape": kind, "size": [round(float(x), 2) for x in size], "at": [round(float(x), 2) for x in at],
            "turn": 0.0, "hole": False, **more}


def _letters_that_fit(words, wanted, room):
    size = float(wanted)
    try:
        while size > 3 and (lambda b: b[2] - b[0])(text2d.text_shape(words, design.DEFAULT_FONT, size).bounds()) > room:
            size -= 0.5
    except Exception:
        pass
    return size


def base_with_name(v):
    w, d, h = v["width"], v["depth"], v["height"]
    words = v["words"] or "Name"
    letters = _letters_that_fit(words, min(12.0, d * 0.45), w - 8)
    return [_shape("box", (w, d, h), (0, 0, 0), round=min(2.0, h / 3), edge="round"),
            _shape("text", (letters, letters, 2.0), (0, 0, h - 0.5), text=words, font=design.DEFAULT_FONT)]


def sign(v):
    w, h = v["width"], v["height"]
    t = 3.0
    words = v["words"] or "Hello"
    letters = _letters_that_fit(words, min(h * 0.4, 30.0), w - 12)
    out = [_shape("box", (w, h, t), (0, 0, 0), round=1.0, edge="round"),
           _shape("text", (letters, letters, 1.6), (0, -h * 0.05, t - 0.4), text=words, font=design.DEFAULT_FONT)]
    if v["holes"]:
        for x in (-w / 2 + 7, w / 2 - 7):
            out.append(_shape("cylinder", (4, 4, t + 2), (x, h / 2 - 7, -1), hole=True))
    return out


def box_with_lid(v):
    w, d, h, wall = v["width"], v["depth"], v["height"], v["wall"]
    g = float(calibrate.current()["fit"])
    lid_t, lip = 2.0, 4.0
    out = [_shape("box", (w, d, h), (0, 0, 0), round=1.0, edge="round", id=1),
           _shape("box", (w - 2 * wall, d - 2 * wall, h), (0, 0, wall), hole=True, only=1, id=2)]   # (cuts the box only, so the
    x = w + 10                                                # lid can be put on to try the fit) the lid prints beside the box, lip up
    out.append(_shape("box", (w, d, lid_t), (x, 0, 0), apart=True, round=0.8, edge="round"))
    lip_w, lip_d = w - 2 * wall - 2 * g, d - 2 * wall - 2 * g
    out.append(_shape("box", (lip_w, lip_d, lip), (x, 0, lid_t - 0.4), apart=True))
    return out


def peg_and_hole(v):
    pd, pl = v["peg"], v["length"]
    block = max(pd + 10, 16.0)
    deep = pl / 2 + 0.5
    bh = deep + 3
    return [_shape("box", (block, block, bh), (0, 0, 0), round=1.0, edge="round"),
            _shape("cylinder", (pd, pd, deep + 1), (0, 0, bh - deep), hole=True, fit=True),
            _shape("cylinder", (pd, pd, pl), (block + pd / 2 + 8, 0, 0), apart=True, round=min(0.6, pd / 6), edge="bevel")]


def clip(v):
    rod, length, wall = v["rod"], v["length"], v["wall"]
    inner = rod - 0.4                                         # a little smaller than the rod, so it grips
    outer = inner + 2 * wall
    return [_shape("tube", (outer, outer, length), (0, 0, 0), wall=wall),
            _shape("box", (rod * 0.75, outer, length + 2), (0, -outer / 2, -1), hole=True)]


def wheel_and_axle(v):
    dia, thick, axle = v["diameter"], v["thickness"], v["axle"]
    spin = float(calibrate.current()["axle"])                # room to turn freely (your axle gap)
    hub = axle + 8
    out = [_shape("cylinder", (dia, dia, thick), (0, 0, 0), round=min(1.5, thick / 4), edge="round", id=1),
           _shape("cylinder", (hub, hub, thick + 3), (0, 0, 0), id=2),
           _shape("cylinder", (axle + 2 * spin, axle + 2 * spin, thick + 5), (0, 0, -1), hole=True, only=[1, 2], id=3)]   # (cuts the
    # wheel's disc and hub only, so the axle can be put through to try the fit)
    length = thick + 3 + 2 * 4
    out.append(_shape("cylinder", (axle, axle, length), (dia / 2 + axle + 10, 0, 0), apart=True))
    for n in range(2):                                        # end caps that push on to keep the wheel on
        x = dia / 2 + axle + 10 + (axle + 14) * (n + 1)
        out.append(_shape("cylinder", (axle + 6, axle + 6, 4), (x, 0, 0), apart=True, round=0.8, edge="round"))
        snug = round(axle - 2 * max(0.05, 0.25 - float(calibrate.current()["fit"])), 2)   # tighter than your push fit, so it grips
        out.append(_shape("cylinder", (snug, snug, 3.2), (x, 0, 0.8 + 0.01), hole=True))   # a snug blind hole
    return out


def jar(v):
    """A jar with a printed screw-on lid: a neck thread on the jar, the matching threaded hole in the lid (with a gap so it
    turns). The lid prints top-down beside the jar; both print with no support (the thread's sides slope at 45 degrees)."""
    from . import cad_extras
    D, H, wall, P = v["diameter"], v["height"], v["wall"], v["pitch"]
    neck = 12.0                                                # how tall the threaded neck is
    Dt = round(D - 2 * wall - 2, 2)                            # across the neck thread's tips
    root = Dt - 2 * 0.4 * P                                    # across its roots
    inside = round(root - 2 * 1.6, 2)                          # the opening (1.6 mm of neck wall under the thread)
    lid_x = round(D + 12, 2)
    body = round(D - 2 * wall, 2)                              # the inside of the jar: your wall all round
    z_top = round(H - wall, 2)                                 # the shoulder narrows at 45 degrees up to the opening (no support)
    z0 = round(z_top - (body - inside) / 2, 2)
    shoulder = [_shape("cylinder", (body, body, round(z0 - wall + 0.01, 2)), (0, 0, wall), hole=True),
                _shape("cone", (body, body, round(body / 2, 2)), (0, 0, z0), hole=True)] if body > inside and z0 > wall + 1 else []
    return [_shape("cylinder", (D, D, H), (0, 0, 0), round=1.5, edge="round"),
            _shape("thread", (Dt, Dt, neck), (0, 0, H - 0.5), pitch=P),
            *shoulder,
            _shape("cylinder", (inside, inside, H + neck), (0, 0, wall), hole=True),
            _shape("cylinder", (D, D, neck + 2.4), (lid_x, 0, 0), apart=True, round=1.0, edge="round"),
            _shape("thread", (Dt, Dt, neck + 1), (lid_x, 0, 2.4), hole=True, pitch=P)]


def nut_and_bolt(v):
    """A bolt with a six-sided head (and a hex-key socket under it) and a nut that screws onto it, both with printable
    45-degree threads. The bolt prints standing on its head, the nut flat beside it; the thread's room comes from your
    push fit (cad_extras.thread_gap), never from the size."""
    D, L, P = v["diameter"], v["length"], v["pitch"]
    hand = {"hand": "left"} if v["left"] else {}
    head = round(D * 1.6, 2)                                  # across the head's flats
    hh = round(max(4.0, D * 0.6), 2)                          # head height
    bevel = round(min(1.5, D * 0.1), 2)
    out = [_shape("hexagon", (head, head, hh), (0, 0, 0), round=bevel, edge="bevel", id=1),
           _shape("thread", (D, D, L), (0, 0, round(hh - 0.5, 2)), pitch=P, id=2, **hand)]
    if v["socket"]:                                           # a hex key turns it; the socket opens on the bed side
        key = round(D * 0.5, 2)
        out.append(_shape("hexagon", (key, key, round(hh * 0.6, 2)), (0, 0, -0.01), hole=True, only=1, id=3))
    if v["nut"]:
        x = round(head + 10, 2)
        nh = round(max(5.0, D * 0.8), 2)
        out += [_shape("hexagon", (head, head, nh), (x, 0, 0), round=bevel, edge="bevel", apart=True, id=4),
                _shape("thread", (D, D, round(nh + 1, 2)), (x, 0, -0.5), hole=True, pitch=P, only=4, id=5, **hand)]
    return out


def nut_and_bolt_note(v):
    return (f"The bolt prints standing on its head and the nut lies flat beside it, both with no support. The thread leaves "
            f"your printer's fit gap plus 0.15 mm all round, so the nut turns by hand"
            f"{'; it is left-handed, so it tightens anticlockwise' if v['left'] else ''}. A {v['diameter'] * 0.5:g} mm hex key fits the socket"
            f"{'' if v['socket'] else ' (turned off)'}.")


def _gap(kind):
    return float(calibrate.current()[kind])


def snap_box(v):
    """A box whose lid snaps on: springy hooks on the lid's lip click into windows in the box walls. The lid prints upside
    down beside the box; the hooks stand up from it, so nothing needs support."""
    W, D, H, wall = v["width"], v["depth"], v["height"], v["wall"]
    g = _gap("fit")
    lid_t, lip_h = 2.0, 6.0
    hw, t, L = 8.0, 1.6, min(12.0, H - 4)                     # the hooks: wide, thin enough to bend, long enough to spring
    c = round(max(0.8, min(2.5, t * 0.75)), 2)
    bh = 3 * c
    lip_w, lip_d = W - 2 * wall - 2 * g, D - 2 * wall - 2 * g
    x = round(W + 12, 2)
    out = [_shape("box", (W, D, H), (0, 0, 0), round=1.0, edge="round", id=1),
           _shape("box", (W - 2 * wall, D - 2 * wall, H), (0, 0, wall), hole=True, only=1, id=2),
           _shape("box", (W, D, lid_t), (x, 0, 0), apart=True, round=0.8, edge="round", id=3),
           _shape("box", (lip_w, lip_d, lip_h), (x, 0, lid_t - 0.4), apart=True, id=4)]
    nid = 5
    zwin = round(H - L + 0.5 - g, 2)                          # where the catch lands when the lid is on (the hooks start 0.5 mm into the lid)
    for side in (1, -1):
        y_face = side * lip_d / 2
        notch = t + c + 0.6
        out.append(_shape("box", (hw + 2, notch, lip_h + 1), (x, round(y_face - side * notch / 2, 2), lid_t), hole=True, only=4, id=nid)); nid += 1
        out.append(_shape("snap", (hw, t, L), (x, round(y_face, 2), lid_t - 0.5), apart=True, turn=0.0 if side > 0 else 180.0, id=nid)); nid += 1
        out.append(_shape("box", (hw + 2 * g, wall + 2, bh + 2 * g), (0, round(side * (D / 2 - wall / 2), 2), zwin), hole=True, only=1, id=nid)); nid += 1
    return out


def hinge(v):
    """A hinge that prints in one go, already put together: two leaves lying flat, their knuckles (hexagons, so they print
    without support) taking turns along a pin. The second leaf turns round the pin."""
    Lx, Ly, t = v["length"], v["leaf"], v["thickness"]
    Dk = max(6.0, t * 2.5)                                    # knuckles across their flats
    g = max(0.25, _gap("hinge"))
    rp = round(Dk * 0.22, 2)                                  # the pin
    Rk = Dk / 3 ** 0.5                                        # knuckles' corners
    n = max(5, math.ceil(Lx / 12) | 1)                       # knuckles about 12 mm long or less (an odd number), so the pin never
    s = (Lx - (n - 1) * g) / n                                #  spans far with nothing under it (it would sag and stick)
    zc = Dk / 2
    clear = round(Rk + g, 2)
    out, nid = [], 1
    ida = []
    out.append(_shape("box", (Lx, Ly, t), (0, round(-(clear + Ly / 2), 2), 0), id=nid)); ida.append(nid); nid += 1
    out.append(_shape("box", (Lx, Ly, t), (0, round(clear + Ly / 2, 2), 0), apart=True, id=nid)); nid += 1
    moves = {"kind": "turn", "axis": [1.0, 0.0, 0.0], "at": [0.0, 0.0, round(zc, 2)], "lo": -180.0, "hi": 180.0}
    out[-1]["moves"] = moves
    out.append(_shape("cylinder", (2 * rp, 2 * rp, Lx), (-Lx / 2, 0, round(zc, 2)), tilt=[90.0, 0.0], turn=90.0, id=nid)); nid += 1   # the pin
    for i in range(n):
        x0 = -Lx / 2 + i * (s + g)
        mine = i % 2 == 0                                     # knuckles 1, 3, 5 belong to the first leaf (and hold the pin)
        k = _shape("hexagon", (Dk, Dk, round(s, 2)), (round(x0, 2), 0, round(zc, 2)), tilt=[90.0, 0.0], turn=90.0, id=nid)
        if mine:                                              # the first leaf's tabs hold the pin; the second's stay clear of it
            tab = _shape("box", (round(s, 2), round(clear + 1, 2), t), (round(x0 + s / 2, 2), round(-(clear + 1) / 2, 2), 0), id=nid + 1)
        else:
            y0 = rp + g + 0.6
            tab = _shape("box", (round(s, 2), round(clear + 1 - y0, 2), t), (round(x0 + s / 2, 2), round((y0 + clear + 1) / 2, 2), 0), id=nid + 1)
        if not mine:
            k["apart"] = tab["apart"] = True
            k["moves"] = tab["moves"] = dict(moves)
            out += [k, tab, _shape("cylinder", (round(2 * (rp + g), 2), round(2 * (rp + g), 2), round(s + 1, 2)), (round(x0 - 0.5, 2), 0, round(zc, 2)),
                                   tilt=[90.0, 0.0], turn=90.0, hole=True, only=nid, id=nid + 2)]
            nid += 3
        else:
            out += [k, tab]
            nid += 2
    return out


def turner(v):
    """A turning joint that prints in one go: a core with a 45 degree ridge round it, inside a ring with a matching groove,
    so it turns but can't come apart. One arm comes off the ring, the other off the top of the core. The core and the
    groove are spun profiles, so nothing reaches below the bed; the arm over the ring keeps 0.4 mm above it (the first
    layer over a gap sags a little)."""
    r, H, arm = v["core"] / 2, v["thickness"], v["arm"]
    g = max(0.25, _gap("hinge"))
    ridge = round(max(0.8, min(1.6, r * 0.35, H / 2 - 0.8)), 2)
    Ro = round(r + ridge + g * 1.5 + 2.4, 2)
    zm = H / 2
    top = round(H + max(0.4, g + 0.15), 2)
    moves = {"kind": "turn", "axis": [0.0, 0.0, 1.0], "at": [0.0, 0.0, 0.0], "lo": -180.0, "hi": 180.0}
    k = 2 ** 0.5 - 1                                          # (a 45 degree side moved out by the gap)
    core_h = round(top + H, 2)
    core_pts = [[0, 0], [r, 0], [r, zm - ridge], [r + ridge, zm], [r, zm + ridge], [r, core_h], [0, core_h]]
    hole_pts = [[0, 0], [r + g, 0], [r + g, 1 + zm - ridge - k * g], [r + ridge + g * 2 ** 0.5, 1 + zm], [r + g, 1 + zm + ridge + k * g],
                [r + g, H + 2], [0, H + 2]]
    spin = lambda pts, z, **more: {"shape": "drawing", "mode": "spin", "points": [[round(x, 3), round(y, 3)] for x, y in pts],   # noqa: E731
                                   "size": [round(2 * max(p[0] for p in pts), 2), round(2 * max(p[0] for p in pts), 2), round(max(p[1] for p in pts), 2)],
                                   "at": [0.0, 0.0, z], "turn": 0.0, "hole": False, **more}
    out = [_shape("cylinder", (2 * Ro, 2 * Ro, H), (0, 0, 0), id=1),
           _shape("box", (arm, 2 * Ro * 0.7, H), (round(-Ro - arm / 2 + 1, 2), 0, 0), id=2),
           spin(hole_pts, -1.0, hole=True, only=1, id=3)]
    core = [spin(core_pts, 0.0, id=6),
            _shape("box", (round(Ro + g + 2, 2), round(2 * r, 2), H), (round((Ro + g + 2) / 2, 2), 0, top), id=9),
            _shape("box", (arm, round(2 * r, 2), core_h), (round(Ro + g + 2 + arm / 2 - 0.01, 2), 0, 0), id=10)]
    for c in core:
        c["apart"] = True
        c["moves"] = dict(moves)
    return out + core


def ball_socket(v):
    """A ball on a stem and a cup it snaps into (printed side by side, then pushed together). The cup's mouth is a little
    narrower than the ball (0.3 mm all round, whatever the size; bigger cups have four slits so the rim can spread), so it
    clicks in and stays, and swivels every way."""
    D = v["ball"]
    g = _gap("ball")
    R = D / 2
    wall = 2.4
    zc = round(wall + R + g, 2)
    squeeze = 0.3                                             # the mouth is 0.3 mm narrower than the ball all round, at every size
    mouth_h = round(((R + g) ** 2 - (R - squeeze) ** 2) ** 0.5, 2)
    cup_h = round(zc + mouth_h, 2)
    rs = round(R * 0.4, 2)
    collar = round(R * 2 ** 0.5, 2)                           # a 45 degree collar under the ball, so it prints without support
    x = round(D + 2 * wall + 12, 2)
    zb = round(3 + R * 0.7 + 1.5 + R, 2)                       # the ball's middle, on its stem and base
    return [_shape("cylinder", (round(D + 2 * wall, 2), round(D + 2 * wall, 2), cup_h), (0, 0, 0), round=0.8, edge="round", edges="bottom"),
            _shape("ball", (round(D + 2 * g, 2), round(D + 2 * g, 2), round(D + 2 * g, 2)), (0, 0, round(zc - R - g, 2)), hole=True),
            *([_shape("box", (round(wall + 2, 2), 1.2, round(cup_h - zc + 1, 2)), (sx * round(R + g + wall / 2, 2), 0, zc), hole=True)
               for sx in (-1, 1)] +
              [_shape("box", (1.2, round(wall + 2, 2), round(cup_h - zc + 1, 2)), (0, sy * round(R + g + wall / 2, 2), zc), hole=True)
               for sy in (-1, 1)] if D >= 12 else []),        # four slits so a big cup's rim can spread as the ball clicks in
            _shape("box", (D + 6, D + 6, 3), (x, 0, 0), apart=True, round=1.0, edge="round"),
            _shape("cylinder", (2 * rs, 2 * rs, round(zb, 2)), (x, 0, 2.5), apart=True),
            {**_shape("cone", (collar, collar, round(collar / 2, 2)), (x, 0, round(zb - R * 0.707 - collar / 2, 2)), apart=True), "flip": "z"},
            _shape("ball", (D, D, D), (x, 0, round(zb - R, 2)), apart=True)]


def slider(v):
    """A slider that prints in one go: a carriage round a six-sided rail (it can't lift off), with a stop at each end."""
    L, F = v["length"], v["rail"]
    g = max(0.25, _gap("hinge"))
    Rk = F / 3 ** 0.5
    gs = max(g, 0.4)                                          # (0.4 mm: the carriage's roof is printed over the rail)
    cw, ch, cl = round(2 * Rk + 4.8, 2), round(F + 2.4, 2), 20.0
    moves = {"kind": "slide", "axis": [1.0, 0.0, 0.0], "at": [0.0, 0.0, 0.0], "lo": -L, "hi": L}
    return [_shape("hexagon", (F, F, L), (-L / 2, 0, F / 2), tilt=[90.0, 0.0], turn=90.0, id=1),
            _shape("box", (4, round(cw + 2, 2), round(ch + 1, 2)), (round(-L / 2 + 2, 2), 0, 0), id=2),
            _shape("box", (4, round(cw + 2, 2), round(ch + 1, 2)), (round(L / 2 - 2, 2), 0, 0), id=3),
            {**_shape("box", (cl, cw, ch), (0, 0, 0), apart=True, round=0.6, edge="round", id=4), "moves": dict(moves)},
            _shape("hexagon", (round(F + 2 * gs, 2), round(F + 2 * gs, 2), cl + 2), (-cl / 2 - 1, 0, F / 2), tilt=[90.0, 0.0], turn=90.0, hole=True, only=4, id=5)]


# ----------------------------------------------------------------------------
# More ready-made parts: gears that mesh, a magnet pocket, a wall hook
# ----------------------------------------------------------------------------
GEAR_ANGLE = 20.0                                             # the slope of a tooth's side (the usual one for gears)
GEAR_POINTS = 440                                             # the most points a gear's outline may have (a drawing holds 500)


def gear_play():
    """The room between two meshing teeth, each side, in mm: your push fit plus 0.1 (0.25 with the book's 0.15), so printed
    teeth roll past each other instead of gripping. It never grows with the gear."""
    return round(max(0.2, _gap("fit") + 0.1), 3)


def gear_distance(teeth_a, teeth_b, tooth):
    """How far apart the middles of two meshing gears sit: half of all their teeth, times the tooth size."""
    return round(float(tooth) * (int(teeth_a) + int(teeth_b)) / 2.0, 3)


_GEARS = {}


def gear_points(teeth, tooth, play):
    """The outline of a spur gear, round its middle, as points (a gap between two teeth faces along +x).

    The teeth are cut the way real gears are: a straight-sided cutter tooth is rolled past the blank and whatever it
    sweeps is taken away, which leaves true involute sides (and, on small gears, the little undercut at the root that
    lets the other gear's tips pass). Each side is then trimmed by half of `play`, so two gears made this way, the
    standard distance apart, turn together with `play` mm between the teeth on each side."""
    import manifold3d
    CS = manifold3d.CrossSection
    z, m = int(teeth), float(tooth)
    key = (z, round(m, 3), round(float(play), 3))
    if key in _GEARS:
        return _GEARS[key]
    al = math.radians(GEAR_ANGLE)
    r, pitch, slope = m * z / 2.0, math.pi * m, math.tan(al)
    ra = r + m
    out = None
    # the outline is moved in by eps, then tidied to within eps (so it is never fatter than the true gear); gears with
    # many teeth start with a bigger eps, to fit in the points a drawing can hold
    for eps in [e for e in (0.015, 0.02, 0.03, 0.04, 0.06) if e >= (0.015 if z <= 16 else 0.02 if z <= 22 else 0.03)]:
        w0 = pitch / 4 + max(0.0, play / 2 - eps) / math.cos(al)
        lo, hi = -1.25 * m, 1.3 * m
        cutter = CS([[(r + lo, -(w0 + lo * slope)), (r + hi, -(w0 + hi * slope)), (r + hi, w0 + hi * slope), (r + lo, w0 + lo * slope)]])
        reach = math.sqrt(ra * ra - (r + lo) ** 2) + w0 + 0.5
        steps = int(math.ceil(reach / 0.08))
        swept = CS.batch_boolean([cutter.translate((0.0, reach * i / steps)).rotate(-math.degrees(reach * i / steps / r))
                                  for i in range(-steps, steps + 1)], manifold3d.OpType.Add).simplify(0.003)
        gaps = CS.batch_boolean([swept.rotate(360.0 * k / z) for k in range(z)], manifold3d.OpType.Add)
        gear = (CS.circle(ra, 720) - gaps).offset(-eps, manifold3d.JoinType.Round, 2.0, 32).simplify(eps)
        rings = gear.to_polygons()
        ring = max(rings, key=len)
        out = [[round(float(x), 2), round(float(y), 2)] for x, y in ring]
        out = [q for i, q in enumerate(out) if q != out[i - 1]]
        if len(out) <= GEAR_POINTS:
            break
    _GEARS[key] = out
    return out


def _drawing(points, height, at, **more):
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    return {"shape": "drawing", "mode": "pull", "points": [[round(float(x), 2), round(float(y), 2)] for x, y in points],
            "size": [round(max(xs) - min(xs), 2), round(max(ys) - min(ys), 2), round(float(height), 2)],
            "at": [round(float(v), 2) for v in at], "turn": 0.0, "hole": False, **more}


def _gear_sizes(v):
    za, zb = int(round(v["teeth_a"])), int(round(v["teeth_b"]))
    return za, zb, float(v["tooth"]), gear_distance(za, zb, v["tooth"])


def gears(v):
    """Two gears that mesh, lying flat side by side, and a plate with two pegs exactly the right distance apart: drop the
    gears on the pegs and they turn each other. The distance is cut into the plate."""
    za, zb, m, a = _gear_sizes(v)
    thick, axle = v["thickness"], v["axle"]
    spin = _gap("axle")                                       # room to turn freely on the peg (your axle gap)
    play = gear_play()
    ra, rb = m * za / 2 + m, m * zb / 2 + m
    hole = round(axle + 2 * spin, 2)
    xb = round(ra + rb + 6, 2)                                # the second gear lies beside the first
    out = [_drawing(gear_points(za, m, play), thick, (0, 0, 0), apart=True, id=1),
           _shape("cylinder", (hole, hole, thick + 2), (0, 0, -1), hole=True, only=1, id=2),
           _drawing(gear_points(zb, m, play), thick, (xb, 0, 0), apart=True, id=3),
           _shape("cylinder", (hole, hole, thick + 2), (xb, 0, -1), hole=True, only=3, id=4)]
    # the plate, in front of the gears: two pegs, each on a low step the gear rides on, and the distance cut into it
    step, step_h, plate_t = axle + 6, 1.2, 3.0
    words = f"{a:g} mm apart"
    W, D = round(a + step + 8, 2), round(step + 4 + 10, 2)
    py = round(-(max(ra, rb) + 8 + D / 2), 2)                 # the plate's middle
    px = round(xb / 2 - a / 2, 2)                             # the first peg
    peg_y = round(py + D / 2 - 2 - step / 2, 2)
    letters = _letters_that_fit(words, 5.0, W - 8)
    out.append(_shape("box", (W, D, plate_t), (round(xb / 2, 2), py, 0), round=1.0, edge="round", edges="upright", id=5))
    nid = 6
    for x in (px, round(px + a, 2)):
        out.append(_shape("cylinder", (step, step, step_h), (x, peg_y, plate_t - 0.01), id=nid)); nid += 1
        out.append(_shape("cylinder", (axle, axle, round(step_h + thick + 1.5, 2)), (x, peg_y, plate_t - 0.01),
                          round=min(0.6, axle / 6), edge="bevel", edges="top", id=nid)); nid += 1
    out.append(_shape("text", (letters, letters, 1.1), (round(xb / 2, 2), round(py - D / 2 + 6, 2), plate_t - 0.6), text=words,
                      font=design.DEFAULT_FONT, hole=True, only=5, id=nid))
    return out


def gears_note(v):
    za, zb, m, a = _gear_sizes(v)
    turns = f"{round(max(za, zb) / min(za, zb), 2):g}"
    small, big = ("first", "second") if za <= zb else ("second", "first")
    ratio = "They turn at the same speed." if za == zb else f"The {small} gear turns {turns} times for each turn of the {big} one."
    return (f"The pegs are {a:g} mm apart (middle to middle): that is where gears with {za} and {zb} teeth of size {m:g} mesh. "
            f"{ratio} Print the gears flat, then drop them on the pegs.")


MAGNET_POKE = 1.6                                             # a little hole under the magnet, to push it back out with a pin


def magnet_sizes(v):
    """(block across, block height, how high the pocket's floor is, how deep the pocket is) for a magnet pocket."""
    D, T = float(v["across"]), float(v["thick"])
    deep = round(T + 0.2, 2)                                  # a little deeper than the magnet, so it sits just below the face
    floor = 0.8 if v.get("closed") else 2.0
    height = round(floor + deep + (0.6 if v.get("closed") else 0.0), 2)
    return round(max(12.0, D + 7), 2), height, floor, deep


def magnet_pocket(v):
    """A small block with a pocket for a round magnet, sized with your push fit so the magnet presses in: open at the top,
    or closed in (pause the print, drop the magnet in, and the last layers cover it). Two blocks, to hold together.
    A little hole underneath lets a pin push the magnet back out (and means a closed pocket is never a sealed bubble,
    which the board's build would fill in)."""
    block, height, floor, deep = magnet_sizes(v)
    hole = round(v["across"] + 2 * _gap("fit"), 2)             # the magnet plus your push fit all round
    out, nid = [], 1
    for n in range(2 if v["two"] else 1):
        x = round(n * (block + 8), 2)
        out.append(_shape("box", (block, block, height), (x, 0, 0), round=1.0, edge="round", edges="upright", id=nid, **({"apart": True} if n else {})))
        out.append(_shape("cylinder", (hole, hole, deep + (0.0 if v["closed"] else 1.0)), (x, 0, floor), hole=True, only=nid, id=nid + 1))
        out.append(_shape("cylinder", (MAGNET_POKE, MAGNET_POKE, floor + 1.5), (x, 0, -1), hole=True, only=nid, id=nid + 2))
        nid += 3
    return out


def magnet_note(v):
    block, height, floor, deep = magnet_sizes(v)
    ends = " Check which way the magnets pull before you fix them in, so the two blocks hold together instead of pushing apart." if v["two"] else ""
    if v["closed"]:
        return (f"Pause the print when it is {floor + deep:g} mm tall, drop the magnet into its pocket, then carry on: the last layers "
                f"close it in. (A dab of glue stops the magnet jumping up to the nozzle.){ends}")
    return (f"Press the magnet into the pocket after printing; it sits just below the top face. The little hole underneath is for "
            f"pushing it back out with a pin.{ends}")


HOOK_SCREW = "M4"


def hook(v):
    """A wall hook with two countersunk screw holes. It prints lying on its side (the J shape is a drawing pulled up), so
    the layers run along the hook, the strong way, and nothing needs support."""
    wide, reach, t = v["width"], v["reach"], v["thickness"]
    lip = round(max(10.0, reach * 0.5), 2)                    # how far the tip comes back up
    y1 = round(lip + 12, 2)                                   # the screws sit above the tip, where a screwdriver reaches
    y2 = round(y1 + max(20.0, wide), 2)
    tall = round(y2 + 10, 2)
    pts = [(0, 0), (reach + t, 0), (reach + t, lip), (reach, lip), (reach, t), (t, t), (t, tall), (0, tall)]
    cx, cy = (reach + t) / 2, tall / 2
    out = [_drawing([(x - cx, y - cy) for x, y in pts], wide, (0, 0, 0), round=round(min(t * 0.4, 2.5), 2), id=1)]
    for n, y in enumerate((y1, y2)):                          # each screw goes in from the front of the back plate, towards the wall
        out.append({**_shape("screw", (6, 6, t), (round(-cx, 2), round(y - cy, 2), round(wide / 2, 2)), screw=HOOK_SCREW,
                             head="countersunk", hole=True, id=2 + n), "tilt": [0.0, 90.0]})
    return out


def hook_note(v):
    return (f"It prints lying on its side, the strong way for a hook. The two holes take {HOOK_SCREW} countersunk screws; "
            "click a hole on the board to change the screw.")


def _f(key, label, default, lo=None, hi=None, kind="mm", step=1):
    return {"key": key, "label": label, "kind": kind, "default": default, "min": lo, "max": hi, "step": step}


READY = {
    "base": {"title": "Base with a name", "about": "A rounded base with a name raised on it, to stand a model on.",
             "make": base_with_name,
             "fields": [_f("words", "Name", "Name", kind="text"), _f("width", "Width", 80, 20, 250), _f("depth", "Depth", 40, 15, 250),
                        _f("height", "Height", 6, 2, 40)]},
    "sign": {"title": "Sign", "about": "A flat sign with raised words and two holes to hang it by.", "make": sign,
             "fields": [_f("words", "Words", "Hello", kind="text"), _f("width", "Width", 120, 30, 250), _f("height", "Height", 50, 20, 250),
                        _f("holes", "Holes to hang it", True, kind="check")]},
    "box": {"title": "Box with a push-on lid", "about": "An open box and a lid with a lip that pushes in, using your printer's fit gap.",
            "make": box_with_lid,
            "fields": [_f("width", "Width", 60, 20, 200), _f("depth", "Depth", 40, 20, 200), _f("height", "Height", 30, 10, 150),
                       _f("wall", "Wall", 2, 1.2, 6, step=0.2)]},
    "peg": {"title": "Peg and hole", "about": "A block with a hole and a peg that fits it, with your printer's fit gap.",
            "make": peg_and_hole,
            "fields": [_f("peg", "Peg thickness", 6, 2, 30, step=0.5), _f("length", "Peg length", 12, 4, 60)]},
    "clip": {"title": "Clip", "about": "A C-shaped clip that snaps onto a rod or pipe of the size you type.", "make": clip,
             "fields": [_f("rod", "Rod thickness", 12, 3, 60, step=0.5), _f("length", "Clip length", 10, 3, 80), _f("wall", "Wall", 2.4, 1.2, 6, step=0.2)]},
    "wheel": {"title": "Wheel and axle", "about": "A wheel that turns on an axle, with two push-on end caps.", "make": wheel_and_axle,
              "fields": [_f("diameter", "Wheel across", 40, 15, 200), _f("thickness", "Wheel thickness", 8, 3, 40),
                         _f("axle", "Axle thickness", 5, 2, 20, step=0.5)]},
    "snapbox": {"title": "Box with a snap-on lid", "about": "A box whose lid clicks on: springy hooks on the lid click into windows in the walls.",
                "make": snap_box,
                "fields": [_f("width", "Width", 70, 40, 200), _f("depth", "Depth", 50, 30, 200), _f("height", "Height", 35, 18, 150),
                           _f("wall", "Wall", 2.4, 1.6, 6, step=0.2)]},
    "hinge": {"title": "Hinge (prints in one go)", "about": "Two leaves joined by knuckles and a pin, printed already put together. Wiggle it to see it turn.",
              "make": hinge,
              "fields": [_f("length", "Length", 40, 20, 200), _f("leaf", "Each leaf", 20, 8, 100), _f("thickness", "Thickness", 2.4, 1.6, 6, step=0.2)]},
    "turner": {"title": "Turning joint (prints in one go)", "about": "An arm that turns on another, round a core that can't come out. For arms, flaps and spinners.",
               "make": turner,
               "fields": [_f("core", "Core across", 10, 6, 40), _f("thickness", "Thickness", 6, 4, 20), _f("arm", "Arm length", 30, 10, 150)]},
    "ball": {"title": "Ball and socket", "about": "A ball on a stem and a cup it snaps into, printed side by side, then pushed together. It swivels every way.",
             "make": ball_socket,
             "fields": [_f("ball", "Ball across", 12, 6, 40)]},
    "slider": {"title": "Slider (prints in one go)", "about": "A carriage that slides along a six-sided rail, with a stop at each end.",
               "make": slider,
               "fields": [_f("length", "Rail length", 80, 40, 250), _f("rail", "Rail thickness", 8, 5, 20)]},
    "jar": {"title": "Jar with a screw lid", "about": "A round jar and a lid that screws on, with printable threads (the lid prints upside down beside it).",
            "make": jar,
            "fields": [_f("diameter", "Jar across", 60, 30, 200), _f("height", "Jar height", 50, 15, 200), _f("wall", "Wall", 2.4, 1.6, 6, step=0.2),
                       _f("pitch", "Thread pitch", 3, 2, 6, step=0.5)]},
    "gears": {"title": "Gears that mesh", "about": "Two gears that turn each other, and a plate with two pegs exactly the right distance apart. "
                       "The pegs sit half of all the teeth, times the tooth size, apart (12 and 20 teeth of size 2: 32 mm); it is cut into the plate.",
              "make": gears, "note": gears_note,
              "fields": [_f("teeth_a", "Teeth on the first gear", 12, 10, 30, kind="number"), _f("teeth_b", "Teeth on the second gear", 20, 10, 30, kind="number"),
                         _f("tooth", "Tooth size (2 = small, 3 = chunky)", 2, 2, 3, kind="number", step=0.5),
                         _f("thickness", "Gear thickness", 6, 3, 20), _f("axle", "Peg thickness", 6, 4, 12, step=0.5)]},
    "magnet": {"title": "Magnet pocket", "about": "A small block with a pocket a round magnet presses into, using your printer's fit gap. "
                         "Common magnets are 5 x 2, 6 x 2, 6 x 3, 8 x 3 and 10 x 3 mm. Closed in: pause the print 1 mm above the magnet's "
                         "thickness (3 mm up for a 2 mm magnet), drop the magnet in, and carry on.",
               "make": magnet_pocket, "note": magnet_note,
               "fields": [_f("across", "Magnet across", 6, 2, 30, step=0.5), _f("thick", "Magnet thickness", 2, 1, 10, step=0.5),
                          _f("closed", "Closed in (pause the print to drop the magnet in)", False, kind="check"),
                          _f("two", "Two blocks that hold together", True, kind="check")]},
    "bolt": {"title": "Nut and bolt", "about": "A bolt with a six-sided head and a nut that screws onto it, with printable threads. "
                     "Good for toys that come apart, wheels and stands.",
             "make": nut_and_bolt, "note": nut_and_bolt_note,
             "fields": [_f("diameter", "Thread across", 12, 8, 30), _f("length", "Bolt length (under the head)", 30, 10, 120),
                        _f("pitch", "Thread pitch", 2.5, 2, 5, step=0.5), _f("nut", "A nut too", True, kind="check"),
                        _f("socket", "A hex-key socket in the head", True, kind="check"),
                        _f("left", "Left-handed (tightens anticlockwise)", False, kind="check")]},
    "hook": {"title": "Wall hook", "about": "A hook for the wall with two countersunk screw holes. It prints lying on its side, the strong way, with no support.",
             "make": hook, "note": hook_note,
             "fields": [_f("width", "Width", 20, 10, 80), _f("reach", "How far it sticks out", 25, 10, 80), _f("thickness", "Thickness", 5, 3, 10, step=0.5)]},
}


def catalogue():
    return [{"id": k, "title": r["title"], "about": r["about"], "fields": r["fields"]} for k, r in READY.items()]


def _values(r, values):
    v = {}
    for f in r["fields"]:
        x = (values or {}).get(f["key"], f["default"])
        if f["kind"] == "text":
            v[f["key"]] = str(x if x is not None else f["default"])[:120]
        elif f["kind"] == "check":
            v[f["key"]] = bool(x) if not isinstance(x, str) else x.lower() in ("yes", "true", "on", "1")
        else:
            try:
                x = float(x)
                if x != x:                                    # (an empty box on the page arrives as not-a-number)
                    raise ValueError
            except (TypeError, ValueError):
                x = float(f["default"])
            v[f["key"]] = min(f["max"], max(f["min"], x))
    return v


def make(part_id, values):
    """The shapes of a ready-made part, standing round the middle of the bed. ValueError for an unknown part."""
    r = READY.get(str(part_id))
    if r is None:
        raise ValueError("I don't know that ready-made part.")
    return r["make"](_values(r, values))


def note(part_id, values):
    """Something worth saying about a part made with these sizes (how far apart the gears' pegs are, when to pause the
    print for a closed-in magnet), or '' if there is nothing to add."""
    r = READY.get(str(part_id))
    if r is None or not r.get("note"):
        return ""
    return r["note"](_values(r, values))
