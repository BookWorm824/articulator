"""Dollhouse maker: a stacking house of flat printed panels (research/dollhouses-hot-now.md, 21 November 2026).

Rooms stand side by side (1-3) and on top of each other (1-3 floors), open at the front for play. It is the way the most
popular printed houses go together:

  every floor is a plate with grooves; the walls drop into the grooves, and the next floor's plate drops onto the tops of
  the walls (it has grooves underneath too), so nothing needs glue and everything lifts apart again;
  each room has its own floor plate, so every piece fits the printer; the plates meet under the walls between rooms, and
  bow-tie keys pushed into pockets underneath the ground floor lock its plates together, which holds the whole house square;
  each column of rooms gets its own pointed roof (one print: both slopes and the back gable, printed standing on the
  gable, so no supports), or the top is a flat terrace with a railing;
  windows with frames and bars in a second colour, an arched front door, doorways between rooms, and ladders up through
  a hole in each floor (the ladder's feet drop into two sockets so it stands up by itself).

Gaps are your printer's push-fit gap plus a little (0.2 mm a side to start): they never grow with the size of the house.
The looks (colours, textures, window and door shapes) were written by ChatGPT as art director: dollhouse_styles.json.
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

import manifold3d
import numpy as np

from . import doorpins, house_details, makers
from .makers import CHECK, CHOICE, MM, SLOT, F, Made, when

M = manifold3d.Manifold
CS = manifold3d.CrossSection
GROUP = "Dollhouses and toys"

T = 4.0            # wall thickness, mm
FT = 7.0           # floor plate thickness
GD = 2.4           # groove depth (top and bottom of a plate)
LIP = 2.4          # plate left outside a groove
KD = 2.4           # key pocket depth, under the ground floor
SEAM = 0.15        # each room's plate stops this far short of the line between rooms
PITCH = 40.0       # roof pitch, degrees
FRAME, FRAME_UP = 3.0, 1.2      # window and door frames: this wide, standing this far out of the wall
BAR = 1.8          # window bars
TEX_D, TEX_W = 0.6, 0.8         # wall texture lines: depth and width
FLOOR_D, FLOOR_W = 0.4, 0.6     # floor lines

WHO = {   # room width (wall to wall, centre lines), depth (front to the back wall's centre), height inside, and what it fits
    "critter": (150.0, 140.0, 130.0, "animal figures about 7.5 cm tall"),
    "doll24": (125.0, 110.0, 115.0, "1:24 half-scale dolls"),
    "doll12": (232.0, 210.0, 225.0, "1:12 dolls"),
}
STYLES_FILE = Path(__file__).with_name("dollhouse_styles.json")


def styles() -> list:
    try:
        return json.loads(STYLES_FILE.read_text(encoding="utf-8"))["styles"]
    except (OSError, ValueError, KeyError):
        return [{"id": "plain", "name": "Plain", "for": "", "walls": {"name": "White", "hex": "#F2F2EE"},
                 "trim": {"name": "Blue", "hex": "#2A5BD7"}, "roof": {"name": "Red", "hex": "#B55239"},
                 "floor": {"name": "Brown", "hex": "#C49A6C"}, "outside": "plain", "floor_texture": "planks", "windows": "cross",
                 "door": "arched", "roof_shape": "pointed", "attic_window": "round"}]


def style(sid):
    every = styles()
    return next((s for s in every if s["id"] == sid), every[0])


def fit():
    from . import calibrate
    return float(calibrate.current().get("fit", 0.15))


# ----------------------------------------------------------------------------
# Small shape helpers
# ----------------------------------------------------------------------------
def rect(x0, y0, x1, y1):
    return CS.square((x1 - x0, y1 - y0)).translate((x0, y0))


def box(x0, y0, z0, x1, y1, z1):
    return M.cube((x1 - x0, y1 - y0, z1 - z0)).translate((x0, y0, z0))


def union2(shapes):
    shapes = [s for s in shapes if s is not None and not s.is_empty()]
    return CS.batch_boolean(shapes, manifold3d.OpType.Add) if shapes else CS()


def union3(solids):
    solids = [s for s in solids if s is not None and not s.is_empty()]
    return M.batch_boolean(solids, manifold3d.OpType.Add) if solids else M()


def matrix(cols, move):
    """A 3x4 move: the columns say where the part's own x, y and z axes point, then where its origin goes."""
    return np.hstack([np.array(cols, dtype=float).T, np.array(move, dtype=float).reshape(3, 1)])


def arch(cu, w, v0, h):
    """An arched opening, centred at u = cu, from v0 up to v0 + h."""
    r = w / 2
    if h <= r + 1:
        return rect(cu - r, v0, cu + r, v0 + h)
    return rect(cu - r, v0, cu + r, v0 + h - r) + CS.circle(r, 96).translate((cu, v0 + h - r))


# ----------------------------------------------------------------------------
# Sizes
# ----------------------------------------------------------------------------
class Sizes:
    def __init__(self, s):
        if s["who"] == "own":
            self.W, self.D, self.clear = float(s["room_w"]), float(s["room_d"]), float(s["room_h"])
            self.fits = "your own figures"
        else:
            self.W, self.D, self.clear, self.fits = WHO.get(s["who"], WHO["critter"])
        self.cols, self.floors = int(s["cols"]), int(s["floors"])
        self.g = fit() + 0.05                  # walls in grooves: a little looser than a push fit, so they slide in
        self.kg = fit()                        # keys in their pockets: a push fit
        self.panel = self.clear + 2 * GD       # a wall's height: the room plus a groove at each end
        self.storey = FT + self.clear          # floor to floor
        self.xs = [i * self.W for i in range(self.cols + 1)]
        self.y0 = -(self.g + LIP)                              # front edge of the plates
        self.y1 = self.D + T / 2 + self.g + LIP                # back edge
        self.wall_back = self.D + T / 2                        # the walls run from y = 0 to here
        self.door = (max(30.0, 0.36 * self.W), 0.72 * self.clear)
        self.window = (0.28 * self.W, 0.30 * self.clear, 0.36 * self.clear)      # width, height, sill above the floor
        self.hole = (min(48.0, 0.3 * self.W), min(48.0, 0.32 * self.D))           # ladder hole: across, front to back

    def tile_x(self, i):
        """The x range of room column i's floor plate."""
        x0 = self.xs[i] - T / 2 - self.g - LIP if i == 0 else self.xs[i] + SEAM
        x1 = self.xs[i + 1] + T / 2 + self.g + LIP if i == self.cols - 1 else self.xs[i + 1] - SEAM
        return x0, x1

    def z(self, k):
        """The bottom of storey k's floor plate."""
        return k * self.storey

    def ladder_hole(self, k):
        """The hole in the plate above storey k for its ladder, in room 1 (column 0): (x0, y0, x1, y1). Ladders swap between
        the back right and the back left corner floor by floor, so one ladder's top never meets the next ladder's feet."""
        hw, hd = self.hole
        y1 = self.D - T / 2 - self.g - 2.0
        if k % 2 == 0:
            x1 = self.xs[1] - T / 2 - self.g - 2.0
            return x1 - hw, y1 - hd, x1, y1
        x0 = self.xs[0] + T / 2 + self.g + 2.0
        return x0, y1 - hd, x0 + hw, y1


def choose(s, key, look_key):
    return s[key] if s[key] != "style" else s["_look"][look_key]


# ----------------------------------------------------------------------------
# What stands on each floor plate (feet in plan) and the wall panels themselves
# ----------------------------------------------------------------------------
def walls_of(z, s, k):
    """The wall panels of storey k: dicts with where each goes and what is cut into it."""
    out = []
    zb = z.z(k) + FT - GD
    ww, wh, sill = z.window
    windows = choose(s, "windows", "windows")
    door_kind = s["_look"]["door"]
    hole = z.ladder_hole(k)
    ladder_here = s["ladder"] and (k < z.floors - 1 or (k == z.floors - 1 and z.roof == "flat_terrace"))
    for i, x in enumerate(z.xs):
        outer = i in (0, z.cols)
        name = ("left outside wall" if i == 0 else "right outside wall") if outer else f"wall between rooms {i} and {i + 1}"
        L = z.wall_back
        if i == 0:
            cols, move = [(0, -1, 0), (0, 0, 1), (-1, 0, 0)], (x + T / 2, L, zb)      # u runs from the back to the front
            u_of = lambda y: L - y                                                      # noqa: E731
        else:
            cols, move = [(0, 1, 0), (0, 0, 1), (1, 0, 0)], (x - T / 2, 0.0, zb)
            u_of = lambda y: y                                                          # noqa: E731
        holes = []
        if outer and i == 0 and k == 0 and s["front_door"] in ("door", "doorway"):
            holes.append(("door_open" if s["front_door"] == "door" else "door", u_of(0.45 * z.D), door_kind))
        elif outer and windows != "none":
            holes.append(("window", u_of(0.5 * z.D), windows))
        elif not outer and s["doorways"]:
            holes.append(("doorway", u_of(0.42 * z.D), "arched"))
        col = 0 if i == 0 else (z.cols - 1 if i == z.cols else None)
        out.append({"id": f"side{i}_{k}", "name": f"{_floor_name(k)}: {name}", "kind": "side", "L": L, "H": z.panel,
                    "cols": cols, "move": move, "holes": holes, "outer": outer, "ground": k == 0,
                    "slot": wall_colour(z, s, col) if outer else s["wall_slot"], "swap": swapped(z, s, col)})
    for i in range(z.cols):
        xa, xb = z.xs[i] + T / 2 + z.g, z.xs[i + 1] - T / 2 - z.g
        L = xb - xa
        holes, shifted = [], None
        if windows != "none":
            cx = (xa + xb) / 2
            reach = (ww * 1.15 if windows == "round" else ww) / 2 + 4.5 * z.clear / 130 + 4.0
            shifted = None
            if i == 0 and ladder_here and cx + reach > hole[0] and cx - reach < hole[2]:     # keep the window clear of the ladder
                cx = (xa + hole[0]) / 2 if k % 2 == 0 else (hole[2] + xb) / 2
                shifted = "left" if k % 2 == 0 else "right"
            holes.append(("window", xb - cx, windows))
        out.append({"id": f"back{i}_{k}", "name": f"{_floor_name(k)}: back wall of room {i + 1}", "kind": "back", "L": L, "H": z.panel,
                    "shifted": shifted if windows != "none" else None,
                    "cols": [(-1, 0, 0), (0, 0, 1), (0, 1, 0)], "move": (xb, z.D - T / 2, zb), "holes": holes, "outer": True,
                    "ground": k == 0, "slot": wall_colour(z, s, i), "swap": swapped(z, s, i)})
    return out


def swapped(z, s, col):
    """Every other column of rooms in the accent colour, when the style alternates colours (a row of houses)."""
    return col is not None and col % 2 == 1 and s["_look"].get("column_variety") == "alternate_colours" and z.cols > 1


def wall_colour(z, s, col):
    return s["accent_slot"] if swapped(z, s, col) else s["wall_slot"]


def _floor_name(k):
    return ["Ground floor", "First floor", "Second floor", "Third floor"][k] if k < 4 else f"Floor {k + 1}"


def rails_of(z, s):
    """The terrace railing panels round a flat roof."""
    out = []
    k = z.floors
    zb = z.z(k) + FT - GD
    H = rail_height(z) + GD
    L = z.wall_back
    for i, x in ((0, z.xs[0]), (z.cols, z.xs[-1])):
        if i == 0:
            cols, move = [(0, -1, 0), (0, 0, 1), (-1, 0, 0)], (x + T / 2, L, zb)
        else:
            cols, move = [(0, 1, 0), (0, 0, 1), (1, 0, 0)], (x - T / 2, 0.0, zb)
        out.append({"id": f"rail_side{i}", "name": "Terrace railing, " + ("left" if i == 0 else "right"), "kind": "rail", "L": L, "H": H,
                    "cols": cols, "move": move, "holes": [], "outer": True, "slot": s["trim_slot"]})
    for i in range(z.cols):
        xa, xb = z.xs[i] + T / 2 + z.g, z.xs[i + 1] - T / 2 - z.g
        out.append({"id": f"rail_back{i}", "name": f"Terrace railing, back of room {i + 1}", "kind": "rail", "L": xb - xa, "H": H,
                    "cols": [(-1, 0, 0), (0, 0, 1), (0, 1, 0)], "move": (xb, z.D - T / 2, zb), "holes": [], "outer": True,
                    "slot": s["trim_slot"]})
        fa = xa if i == 0 else z.xs[i] + SEAM
        fb = xb if i == z.cols - 1 else z.xs[i + 1] - SEAM
        out.append({"id": f"rail_front{i}", "name": f"Terrace railing, front of room {i + 1}", "kind": "rail", "L": fb - fa, "H": H,
                    "cols": [(1, 0, 0), (0, 0, 1), (0, -1, 0)], "move": (fa, T, zb), "holes": [], "outer": True, "slot": s["trim_slot"]})
    return out


def rail_height(z):
    return max(22.0, 0.22 * z.clear)


def feet(panels):
    """Where a set of standing panels meet the plate under them: rectangles (x0, y0, x1, y1)."""
    out = []
    for p in panels:
        m = matrix(p["cols"], p["move"])
        a = m @ np.array([0, 0, 0, 1.0])
        b = m @ np.array([p["L"], 0, T, 1.0])
        out.append((min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])))
    return out


# ----------------------------------------------------------------------------
# Building one wall panel, lying the way it prints (outside face up)
# ----------------------------------------------------------------------------
def opening(z, kind, cu, shape):
    """An opening's cut and its window bars (trim colour, near the inside face, so the window looks deep).
    The frame, sill, lintel, shutters and window box come from house_details."""
    floor_v = GD
    if kind in ("door", "doorway", "door_open"):
        w, h = z.door
        cut = rect(cu - w / 2, floor_v, cu + w / 2, floor_v + h) if shape == "square" else arch(cu, w, floor_v, h)
        return cut, CS()
    w, h, sill = z.window
    v0 = floor_v + sill
    bars = []
    if shape == "round":
        d = min(w, h) * 1.15
        cut = CS.circle(d / 2, 96).translate((cu, v0 + h / 2))
        bars = [rect(cu - BAR / 2, v0 - d, cu + BAR / 2, v0 + d + h), rect(cu - d, v0 + h / 2 - BAR / 2, cu + d, v0 + h / 2 + BAR / 2)]
    elif shape == "arched":
        cut = arch(cu, w, v0, h * 1.25)
        bars = [rect(cu - BAR / 2, v0 - 1, cu + BAR / 2, v0 + h * 1.25 + 1), rect(cu - w, v0 + h * 0.45 - BAR / 2, cu + w, v0 + h * 0.45 + BAR / 2)]
    elif shape == "tall2":
        cut = rect(cu - w * 0.4, v0 - h * 0.15, cu + w * 0.4, v0 + h * 1.25)
        bars = [rect(cu - BAR / 2, v0 - h, cu + BAR / 2, v0 + h * 2)]
    else:
        cut = rect(cu - w / 2, v0, cu + w / 2, v0 + h)
        if shape == "cross":
            bars = [rect(cu - BAR / 2, v0 - 1, cu + BAR / 2, v0 + h + 1), rect(cu - w, v0 + h / 2 - BAR / 2, cu + w, v0 + h / 2 + BAR / 2)]
        elif shape == "six":
            bars = [rect(cu + dx - BAR / 2, v0 - 1, cu + dx + BAR / 2, v0 + h + 1) for dx in (-w / 6, w / 6)]
            bars.append(rect(cu - w, v0 + h / 2 - BAR / 2, cu + w, v0 + h / 2 + BAR / 2))
        elif shape == "grid":
            bars = [rect(cu + dx - BAR / 2, v0 - 1, cu + dx + BAR / 2, v0 + h + 1) for dx in (-w / 6, w / 6)]
            bars += [rect(cu - w, v0 + h * f - BAR / 2, cu + w, v0 + h * f + BAR / 2) for f in (1 / 3, 2 / 3)]
    return cut, union2(bars) ^ cut


def panel(z, p, look):
    """A wall or railing panel as it prints: (body, details, door). x along the panel, y up the wall, z through it (outside
    face on top). details: [(role, solid)], role "walls", "trim", "accent", "roof" or "floor"."""
    L, H = p["L"], p["H"]
    body2 = rect(0, 0, L, H)
    if p["kind"] == "rail":
        top = H - 4.0
        step = 9.0
        n = max(1, int((L - 6) // step))
        x0 = (L - n * step) / 2
        gaps = [rect(x0 + j * step + 2.2, GD + 3.0, x0 + (j + 1) * step - 2.2, top) for j in range(n)]
        body2 = body2 - union2(gaps)
        return makers.round_top_auto(body2.extrude(T), 0.5), [], None
    cuts, bars = [], []
    for kind, cu, shape in p["holes"]:
        cut, bar = opening(z, kind, cu, shape)
        cuts.append((kind, cut, shape))
        bars.append(bar)
    body2 = body2 - union2([c for _, c, _ in cuts])
    body = makers.round_top_auto(body2.extrude(T), 0.6)
    door = None
    for kind, cut, shape in cuts:
        if kind == "door_open":
            door = house_door(z, cut, (cut.bounds()[0] + cut.bounds()[2]) / 2)
            body = body - door["cut"] + door["lip"]
    details = [("trim", b.extrude(2.0)) for b in bars if not b.is_empty()]
    if p["outer"]:
        details += house_details.decorate(z, p, look, cuts, ground=p.get("ground", False))
    else:                                    # a wall between rooms: just a frame round its doorway, on one face
        for kind, cut, shape in cuts:
            frame = (cut.offset(FRAME, manifold3d.JoinType.Miter) - cut) - rect(cut.bounds()[0] - 50, -10, cut.bounds()[2] + 50, GD)
            details.append(("trim", makers.soft_extrude(frame, FRAME_UP, T - 0.01, soft=0.5)))
    return body, details, door


DOOR_IN = 0.6      # the front door's inside face sits this far out from the wall's inside face


def door_size(z):
    """The front door's thickness and its pins for this size of house."""
    k = z.clear / 130.0
    t = T - 2.0          # 2 mm: room inside the 4 mm wall for the pin hole's skin and a 1 mm stopping lip outside the door
    return t, doorpins.pins_for(k)


def house_door(z, cut, cu):
    """The front door that opens: hung in its doorway on pop-in pins (a lift-off hinge on the side towards the back), opening
    into the room, stopped by a lip round the doorway's outside edge. In the wall panel's own terms (x along it, y up,
    z through it, 0 the inside face). Returns the door lying flat, where it goes, its pivot, and the wall's cuts and lip."""
    from .doorpins import UNDER, STOP, along_y, hole_d, leaf
    t, pins = door_size(z)
    top_len, bot_len, lift = pins
    g = z.g + 0.1                                              # a door swings: a little looser than the walls in their grooves
    cb = cut.bounds()
    v_bottom = GD + UNDER
    shape = (cut.offset(-g, manifold3d.JoinType.Miter) ^ cut.translate((0, -(lift + 0.2 - g))).offset(-g, manifold3d.JoinType.Miter)
             ^ rect(cb[0] - 1, v_bottom, cb[2] + 1, cb[3] + 1))
    u_edge = shape.bounds()[0]
    # level the door's top beside the hinge: nothing near the top pin may be taller than the door is at the pin, or it would
    # swing up under the plastic that holds the pin
    hd = hole_d(t)
    low = (shape ^ rect(u_edge, cb[1] - 1, u_edge + 0.05, cb[3] + 1)).bounds()[3]
    shape = shape - rect(u_edge - 1, low, u_edge + t / 2 + hd / 2 + 2.5, cb[3] + 2)
    flat, info = leaf(shape.translate((-u_edge, -v_bottom)), t, pins, pull="house_knob", bump=True, k=z.clear / 130.0)
    flat = house_details.door_leaf_relief(flat, info, t, getattr(z, "look", {}).get("door_leaf", "panelled"), z.clear / 130.0)
    place = np.hstack([np.eye(3), np.array([[u_edge], [v_bottom], [DOOR_IN]])])
    pu, pw = u_edge + t / 2, DOOR_IN + t / 2
    hd = hole_d(t)
    v_top = v_bottom + info["top"]
    # on the room side the doorway is square above the door (away from the hinge pin), so an arched door's top swings clear
    # of the arch; the arch itself shows from outside, in the lip
    reveal = rect(pu + hd / 2 + 0.8, GD, cb[2], cb[3]) - CS() if cb[3] > GD else CS()
    reveal_cut = reveal.extrude(DOOR_IN + t + 0.3 + 1.0).translate((0, 0, -1.0))
    holes = [reveal_cut, along_y(CS.circle(hd / 2, 32).translate((pu, pw)), v_top - 0.5, v_top + top_len + lift + 0.4),
             along_y(CS.circle(hd / 2, 32).translate((pu, pw)), v_bottom - bot_len - 0.4, v_bottom + 0.5),
             M.sphere(doorpins.DIMPLE, 24).translate((cb[2], v_bottom + info["bump_y"], pw))]
    # the lip: round the doorway's outside edge (not the step), sloping out at 45 degrees so the wall prints face up
    w0 = DOOR_IN + t + 0.3
    lip, w = [], w0
    while w < T - 1e-6:
        step = min(0.1, T - w)
        sz = min(STOP, w - w0 + step)
        ring = (cut.offset(0.1, manifold3d.JoinType.Miter) - cut.offset(-sz, manifold3d.JoinType.Miter)) - rect(cb[0] - 1, cb[1] - 1, cb[2] + 1, v_bottom + 1.0)
        lip.append(ring.extrude(step + 0.01).translate((0, 0, w)))
        w += step
    return {"flat": flat, "place": place, "pivot": (pu, pw), "cut": union3(holes), "lip": union3(lip), "t": t, "info": info}


def turn_about_up(angle, pu, pw):
    """In a wall panel's terms: turn about an upright line through (x = pu, z = pw); a positive angle swings a door's free
    edge towards the inside (z below 0)."""
    c, s_ = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    return np.array([[c, 0, s_, pu - c * pu - s_ * pw], [0, 1, 0, 0], [-s_, 0, c, pw + s_ * pu - c * pw]], dtype=float)


# ----------------------------------------------------------------------------
# Floor plates
# ----------------------------------------------------------------------------
def bow_tie(scale=1.0):
    pts = [(-8, -5), (0, -3), (8, -5), (8, 5), (0, 3), (-8, 5)]
    return makers.poly([(x * scale, y * scale) for x, y in pts])


def key_spots(z):
    return [(z.xs[i], f * z.D) for i in range(1, z.cols) for f in (0.3, 0.7)]


def floor_lines(kind, x0, y0, x1, y1, W):
    if kind == "plain":
        return CS()
    lines = []
    if kind == "planks":
        step = min(14.0, max(6.0, W / 16))
        x = x0 + step
        while x < x1:
            lines.append(rect(x - FLOOR_W / 2, y0, x + FLOOR_W / 2, y1))
            x += step
        # the ends of the boards, staggered
        y, n = y0, 0
        board = step * 6
        while y < y1:
            xx = x0 + step * (n % 3)
            while xx < x1:
                lines.append(rect(xx, y - FLOOR_W / 2, xx + step, y + FLOOR_W / 2))
                xx += step * 3
            y, n = y + board / 2, n + 1
    else:
        step = min(16.0, max(8.0, W / 10))
        x = x0 + step
        while x < x1:
            lines.append(rect(x - FLOOR_W / 2, y0, x + FLOOR_W / 2, y1))
            x += step
        y = y0 + step
        while y < y1:
            lines.append(rect(x0, y - FLOOR_W / 2, x1, y + FLOOR_W / 2))
            y += step
    return union2(lines) ^ rect(x0, y0, x1, y1)


def plate(z, s, i, k, above, below, ladder_below, hole):
    """Room column i's floor plate at storey k, put where it goes in the house."""
    x0, x1 = z.tile_x(i)
    zb = z.z(k)
    zt = zb + FT
    body = box(x0, z.y0, zb, x1, z.y1, zt)
    # round over the outside top edges only (not where plates meet between rooms)
    ext0 = x0 - (6.0 if i > 0 else 0.0)
    ext1 = x1 + (6.0 if i < z.cols - 1 else 0.0)
    body = makers.round_top(body, rect(ext0, z.y0, ext1, z.y1), zt, 0.8)
    cuts = []
    area = rect(x0, z.y0, x1, z.y1)
    if above:
        grooves = union2([rect(a - z.g, b - z.g, c + z.g, d + z.g) for a, b, c, d in above])
        cuts.append(grooves.extrude(GD + 1).translate((0, 0, zt - GD)))
    else:
        grooves = CS()
    if below:
        under = union2([rect(a - z.g, b - z.g, c + z.g, d + z.g) for a, b, c, d in below])
        cuts.append(under.extrude(GD + 1).translate((0, 0, zb - 1)))
    floor_kind = choose(s, "floor_tex", "floor_texture")
    if k < z.floors and floor_kind != "plain":
        room = rect(z.xs[i] + T / 2 + z.g + 1.5, 1.5, z.xs[i + 1] - T / 2 - z.g - 1.5, z.D - T / 2 - z.g - 1.5)
        lines = floor_lines(floor_kind, *[float(v) for v in room.bounds()], z.W) - grooves.offset(1.0, manifold3d.JoinType.Miter)
        if not lines.is_empty():
            cuts.append(lines.extrude(FLOOR_D + 0.5).translate((0, 0, zt - FLOOR_D)))
    if k == 0:
        for kx, ky in key_spots(z):
            pocket = bow_tie().translate((kx, ky)) ^ area
            if not pocket.is_empty():
                cuts.append(pocket.extrude(KD + 1).translate((0, 0, zb - 1)))
    if hole is not None and i == 0:
        hx0, hy0, hx1, hy1 = hole
        cuts.append(box(hx0, hy0, zb - 1, hx1, hy1, zt + 1))
    if ladder_below is not None and i == 0:
        for sx0, sy0, sx1, sy1 in ladder_below:
            cuts.append(box(sx0 - z.g, sy0 - z.g, zt - 2.4, sx1 + z.g, sy1 + z.g, zt + 1))
    if cuts:
        body = body - union3(cuts)
    return body


# ----------------------------------------------------------------------------
# Pointed roofs and ladders
# ----------------------------------------------------------------------------
def roof_span(z, i):
    s = SEAM
    xl = z.xs[i] - T / 2 if i == 0 else z.xs[i] + s
    xr = z.xs[i + 1] + T / 2 if i == z.cols - 1 else z.xs[i + 1] - s
    return xl, xr


OVERHANG = {"small": (4.0, 3.0), "medium": (9.0, 6.0), "deep": (14.0, 10.0)}     # past the walls at the sides, and at the front
PITCHES = {"pointed": 40.0, "steep_pointed": 52.0, "low_pointed": 30.0}


def pitch_of(z, s, i):
    """Room column i's roof pitch: the style's, or, for a varied skyline, alternating low and steep."""
    look = s["_look"]
    if z.roof == "mixed_heights":
        return 32.0 if i % 2 == 0 else 50.0
    base = PITCHES.get(z.roof, PITCH)
    if look.get("column_variety") == "alternate_heights" and z.cols > 1 and i % 2 == 1:
        return min(58.0, base + 12.0)
    return base


def roof_lines(z, s, i):
    """Room column i's roof outline: where its eaves end at each side, its pitch, its fascia height and its ridge.
    Outside walls get the overhang; between rooms the roofs meet in a valley at the wall line."""
    xl, xr = roof_span(z, i)
    k = z.clear / 130.0
    ovs, ovf = (v * k for v in OVERHANG.get(s["_look"].get("roof_overhang", "medium"), OVERHANG["medium"]))
    p = math.radians(pitch_of(z, s, i))
    fh = T / math.cos(p) + 0.6                 # the eave's thick front edge (fascia)
    left = (xl - ovs, fh) if i == 0 else (xl, 0.0)
    right = (xr + ovs, fh) if i == z.cols - 1 else (xr, 0.0)
    # the two outer slope lines meet at the ridge
    t = math.tan(p)
    xm = (left[1] - right[1] + t * (left[0] + right[0])) / (2 * t)
    hgt = left[1] + (xm - left[0]) * t
    return {"xl": xl, "xr": xr, "left": left, "right": right, "p": p, "xm": xm, "hgt": hgt, "front": ovf, "k": k}


def tent(z, s, i):
    """Room column i's pointed roof, put where it goes: (body, printed, feet, height, colours). Both slopes, the back gable
    and the stepped shingle rows are one piece, printed standing on the gable; the front edge is a band of trim colour."""
    r = roof_lines(z, s, i)
    xl, xr, p, xm, hgt, k = r["xl"], r["xr"], r["p"], r["xm"], r["hgt"], r["k"]
    (lx, lh), (rx, rh) = r["left"], r["right"]
    th = T
    down = th / math.cos(p)
    outer = makers.poly([(lx, 0.0), (rx, 0.0), (rx, rh), (xm, hgt), (lx, lh)])
    inner = makers.poly([(lx - 50, lh - down - 50 * math.tan(p)), (xm, hgt - down), (rx + 50, rh - down - 50 * math.tan(p))]) ^ \
        rect(lx - 1, 0.0, rx + 1, hgt)
    shell = outer - inner
    # feet down into the attic plate's grooves at the side walls (kneewalls), as one with the slopes
    feet_x = [(xl, xl + th), (xr - th, xr)]
    kneewalls = union2([rect(a, -GD, b, hgt) ^ (outer + rect(a, -GD, b, 0.01)) for a, b in feet_x])
    # stepped shingle rows down each slope, and a rounded ridge
    kind = s["_look"].get("shingles", "square_rows")
    step_out = 1.3 * max(1.0, min(1.25, k))
    if kind in ("square_rows", "scalloped_rows"):
        row = (8.0 if kind == "square_rows" else 6.5) * k
        teeth = []
        for (ex, eh), sgn in (((lx, lh), -1), ((rx, rh), 1)):
            run = math.hypot(xm - ex, hgt - eh)
            ux, uz = (ex - xm) / run, (eh - hgt) / run              # down the slope
            nx, nz = sgn * math.sin(p), math.cos(p)                 # out of it
            d = row * 0.6
            end = run - 0.5 if eh > 0 else run - 4.0         # into a valley between rooms the rows stop short of the next roof
            while d + row <= end:
                sink = 0.08                                          # into the roof a little, so each row joins it
                a = (xm + ux * d - nx * sink, hgt + uz * d - nz * sink)
                b = (xm + ux * (d + row) - nx * sink, hgt + uz * (d + row) - nz * sink)
                c = (b[0] + nx * (step_out + sink), b[1] + nz * (step_out + sink))
                tri = [a, b, c] if sgn > 0 else [a, c, b]
                area = sum(tri[j][0] * tri[(j + 1) % 3][1] - tri[(j + 1) % 3][0] * tri[j][1] for j in range(3))
                teeth.append(CS([tri if area > 0 else tri[::-1]]))
                d += row
        shell = shell + union2(teeth)
    elif kind == "flat_tiles":
        notches = []
        step = max(7.0, z.W / 16)
        for (ex, eh) in ((lx, lh), (rx, rh)):
            run = math.hypot(xm - ex, hgt - eh)
            d = step
            while d < run - 3:
                cx, cz = xm + (ex - xm) * d / run, hgt + (eh - hgt) * d / run
                notches.append(CS.square((1.2, 1.2), True).rotate(45).translate((cx, cz)))
                d += step
        shell = shell - union2(notches)
    shell = shell + CS.circle(max(2.4, 3.0 * k), 32).translate((xm, hgt - 0.6))           # the ridge roll
    gable = (inner ^ rect(xl, 0.0, xr, hgt)) + rect(xl + th, -GD, xr - th, 0.01)
    look = s["_look"].get("attic_window", "none")
    top_in = hgt - down
    if look != "none" and top_in > 30:
        size = 0.36 * top_in
        cz = top_in * 0.46
        shape = {"round": makers.circle(size), "heart": makers.heart(size * 1.1, size),
                 "star": makers.star(size * 1.15, size * 1.1), "arched": arch(0, size * 0.75, -size * 0.55, size * 1.1)}[look]
        shape = shape.translate((xm, cz))
        if (shape.offset(3.0, manifold3d.JoinType.Round) - (inner ^ rect(xl, 0.0, xr, hgt))).is_empty():
            gable = gable - shape
    zt = z.z(z.floors) + FT
    L = z.wall_back
    front = r["front"]
    band = max(2.4, 3.0 * k)                    # the front edge, in the trim colour
    full = L + front
    printed = shell.extrude(full - band) + gable.extrude(T) + kneewalls.extrude(L)       # the feet only as long as the walls
    printed_band = shell.extrude(band).translate((0, 0, full - band))
    to_house = matrix([(1, 0, 0), (0, 0, 1), (0, -1, 0)], (0, L, zt))
    feet_r = [(xl, 0.0, xl + th, L), (xr - th, 0.0, xr, L), (xl + th, L - T, xr - th, L)]
    # everything under the roof's outside surface: a chimney is trimmed to sit on the shingles, not inside the attic
    fill = (outer + shell + rect(lx - 60, -500, rx + 60, 0.01)).extrude(full).transform(to_house)
    return {"body": printed.transform(to_house), "band": printed_band.transform(to_house), "printed": printed,
            "printed_band": printed_band, "feet": feet_r, "hgt": hgt, "lines": r, "to_house": to_house, "fill": fill}


def chimney(z, s, i, roof, side):
    """A chimney on room column i's roof (side -1: the left slope, 1: the right). It prints on its own, upside down on its cap,
    and plugs into a square hole in the roof with a peg. Returns (body, cap, peg in the roof's terms, hole to cut, printed)."""
    r = roof["lines"]
    k = r["k"]
    p = r["p"]
    (ex, eh) = r["left"] if side < 0 else r["right"]
    xm, hgt = r["xm"], r["hgt"]
    zt = z.z(z.floors) + FT
    cw = max(10.0, 14.0 * k)
    xc = xm + (ex - xm) * 0.5
    yc = z.wall_back * 0.62
    top = zt + hgt + max(10.0, 16.0 * k)
    low = zt + eh + (abs(xc - ex) - cw / 2 - 2) * math.tan(p) - 1.0
    body = box(xc - cw / 2, yc - cw / 2, low, xc + cw / 2, yc + cw / 2, top - 2.5 * k) - roof["fill"]
    cap = box(xc - cw / 2 - 1.6 * k, yc - cw / 2 - 1.6 * k, top - 2.5 * k - 0.01, xc + cw / 2 + 1.6 * k, yc + cw / 2 + 1.6 * k, top)
    cap = cap - box(xc - cw / 2 + 2.0 * k, yc - cw / 2 + 2.0 * k, top - 1.5 * k, xc + cw / 2 - 2.0 * k, yc + cw / 2 - 2.0 * k, top + 1)
    pw = max(4.0, 5.0 * k)
    z_in = zt + eh + (abs(xc - ex) - pw / 2 - 1) * math.tan(p) - T / math.cos(p) - 1.0
    surface = zt + eh + abs(xc - ex) * math.tan(p) + 1.5 * max(1.0, min(1.25, k))     # the shingles' outside, where the peg is
    peg = box(xc - pw / 2, yc - pw / 2, z_in, xc + pw / 2, yc + pw / 2, surface + 2.0)
    g = z.kg
    hole = box(xc - pw / 2 - g, yc - pw / 2 - g, z_in - 5, xc + pw / 2 + g, yc + pw / 2 + g, surface + 30)
    body = body + peg
    body = makers.drop_specks(body, 0.01 * body.volume())          # a sliver the shingles can leave beside the peg
    return body, cap, hole


def ladder(z, k):
    """The ladder from storey k up through the hole in the plate above, standing in the house: (body, sockets in plan)."""
    hx0, hy0, hx1, hy1 = z.ladder_hole(k)
    x0, x1 = hx0 + 3.0, hx1 - 3.0
    yb = hy1 - 0.8
    y0 = yb - T
    z_floor = z.z(k) + FT
    room = max(z.bed[0], z.bed[1]) - 10.0 - (z.clear + FT + 2.0)           # what the printer's bed leaves for the handrail
    top = z.z(k + 1) + FT + max(4.0, min(max(18.0, 0.22 * z.clear), room))
    rail = 5.0
    length = top - (z_floor - 2.0)
    w = x1 - x0
    shape = rect(0, 2.0, w, length)
    rungs_gap = max(10.0, z.clear / 9)
    holes = []
    v = 2.0 + rungs_gap * 0.6
    while v + rungs_gap < length - 3:
        holes.append(rect(rail, v + 4.0, w - rail, v + rungs_gap))
        v += rungs_gap
    if length - 4.0 - (v + 4.0) > 6:
        holes.append(rect(rail, v + 4.0, w - rail, length - 4.0))
    shape = shape - union2(holes) + rect(0, 0, rail, 2.0) + rect(w - rail, 0, w, 2.0)     # two feet for the sockets
    flat = makers.round_top_auto(shape.extrude(T), 0.5)
    # lying flat: x across, y up the ladder, z through it -> house: x, z, y
    house = flat.transform(matrix([(1, 0, 0), (0, 0, 1), (0, -1, 0)], (x0, yb, z_floor - 2.0)))
    sockets = [(x0, y0, x0 + rail, yb), (x1 - rail, y0, x1, yb)]
    return flat, house, sockets


# ----------------------------------------------------------------------------
# The whole house
# ----------------------------------------------------------------------------
def dollhouse(s, output, folder=None, bed=None):
    from . import project
    made = Made()
    bed = bed or (256.0, 256.0, 256.0)
    look = style(s["style"])
    s = {**s, "_look": look}
    z = Sizes(s)
    z.bed = bed
    z.roof = choose(s, "roof", "roof_shape")
    # the look with the page's own choices put in (what house_details builds from)
    eff = dict(look)
    eff["siding"] = choose(s, "outside", "outside")
    for key in ("shutters", "chimney"):
        eff[key] = choose(s, key, key)
    eff["window_boxes"] = look.get("window_boxes", False) if s["window_boxes"] == "style" else s["window_boxes"] == "yes"
    z.look = eff
    s["_look"] = eff
    shown, items = [], {}

    def add_item(key, title, colored_print, qty_name=None):
        """One printed part; identical parts are counted, not drawn again."""
        if key in items:
            items[key]["qty"] += 1
            if items[key]["id"] != title:          # the same part on the left and on the right
                items[key]["id"] = items[key]["id"].replace("Left outside wall", "Outside side wall").replace("Right outside wall", "Outside side wall")
            return
        items[key] = {"id": title, "solids": [c for _, c in colored_print if not c.is_empty()],
                      "colored": [(sl, c) for sl, c in colored_print if not c.is_empty()], "qty": 1}

    # walls, storey by storey, and what stands on each plate
    storeys = [walls_of(z, s, k) for k in range(z.floors)]
    cache = {}
    for k, walls in enumerate(storeys):
        for p in walls:
            sig = (p["kind"], round(p["L"], 2), round(p["H"], 2), tuple((h[0], round(h[1], 2), h[2]) for h in p["holes"]), p["outer"],
                   p.get("ground", False), p["slot"])
            if sig not in cache:
                cache[sig] = panel(z, p, eff)
            body, details, door = cache[sig]
            m = matrix(p["cols"], p["move"])
            roles = {"walls": p["slot"], "trim": s["trim_slot"], "roof": s["roof_slot"], "floor": s["floor_slot"],
                     "accent": s["wall_slot"] if p.get("swap") else s["accent_slot"]}
            shown.append((p["slot"], body.transform(m), p["name"]))
            for role, sol in details:
                shown.append((roles[role], sol.transform(m), p["name"] + " (detail)"))
            title = _wall_title(p)
            add_item(("wall",) + sig, title, [(p["slot"], body)] + [(roles[role], sol) for role, sol in details])
            if door is not None:                     # the front door, shown open into the room
                opened = door["flat"].transform(door["place"]).transform(turn_about_up(60, *door["pivot"]))
                shown.append((s["accent_slot"], opened.transform(m), "Front door"))
                fb = door["flat"].bounding_box()
                add_item(("front_door",), "Front door", [(s["accent_slot"], door["flat"].translate((-fb[0], -fb[1], -fb[2])))])
    top_feet, roof_parts = [], []
    if z.roof == "flat_terrace":
        rails = rails_of(z, s)
        for p in rails:
            sig = ("rail", round(p["L"], 2), round(p["H"], 2))
            if sig not in cache:
                cache[sig] = panel(z, p, eff)
            body, _, _ = cache[sig]
            shown.append((p["slot"], body.transform(matrix(p["cols"], p["move"])), p["name"]))
            add_item(sig, f"Terrace railing, {p['L']:.0f} mm long", [(p["slot"], body)])
        top_feet = feet(rails)
    else:
        wants = {"one": [(0, -1)], "two": [(0, -1), (z.cols - 1, 1)]}.get(eff.get("chimney", "none"), [])
        for i in range(z.cols):
            roof = tent(z, s, i)
            top_feet += roof["feet"]
            roof_parts.append(roof["hgt"])
            printed = roof["printed"]
            for col, side in wants:
                if col == i:
                    body, cap, hole = chimney(z, s, i, roof, side)
                    roof["body"] = roof["body"] - hole
                    printed = makers.drop_specks(printed - hole.transform(_inverse(roof["to_house"])))
                    shown += [(s["accent_slot"], body, f"Chimney on room {i + 1}"), (s["trim_slot"], cap, f"Chimney on room {i + 1}")]
                    flip = matrix([(1, 0, 0), (0, -1, 0), (0, 0, -1)], (0, 0, 0))          # upside down, on its cap
                    pb = (body + cap).transform(flip).bounding_box()
                    move = (-pb[0], -pb[1], -pb[2])
                    add_item(("chimney", i, side), "Chimney", [(s["accent_slot"], body.transform(flip).translate(move)),
                                                               (s["trim_slot"], cap.transform(flip).translate(move))])
            shown.append((s["roof_slot"], roof["body"], f"Roof over room {i + 1}"))
            shown.append((s["trim_slot"], roof["band"], f"Roof over room {i + 1}"))
            add_item(("roof", i, round(roof["hgt"], 2), any(c == i for c, _ in wants)), "Pointed roof",
                     [(s["roof_slot"], printed), (s["trim_slot"], roof["printed_band"])])
    # ladders: from each storey up to the next (and onto a terrace)
    ladders = {}
    if s["ladder"]:
        last = z.floors if z.roof == "flat_terrace" else z.floors - 1
        for k in range(last):
            flat, house, sockets = ladder(z, k)
            ladders[k] = sockets
            shown.append((s["trim_slot"], house, f"Ladder up from the {_floor_name(k).lower()}"))
            add_item(("ladder", round(flat.bounding_box()[4], 1)), "Ladder", [(s["trim_slot"], flat)])
    # floor plates
    for k in range(z.floors + 1):
        above = feet(storeys[k]) if k < z.floors else top_feet
        below = feet(storeys[k - 1]) if k > 0 else []
        hole = z.ladder_hole(k - 1) if (k - 1) in ladders else None
        for i in range(z.cols):
            body = plate(z, s, i, k, above, below, ladders.get(k), hole)
            name = (f"{_floor_name(k)} plate" if k < z.floors else ("Terrace floor" if z.roof == "flat_terrace" else "Attic floor")) + \
                (f", room {i + 1}" if z.cols > 1 else "")
            shown.append((s["floor_slot"], body, name))
            add_item(("plate", k, i), name, [(s["floor_slot"], body.translate((0, 0, -z.z(k))))])
    # keys
    spots = key_spots(z)
    if spots:
        key = bow_tie().offset(-z.kg, manifold3d.JoinType.Miter).extrude(KD - 0.3)
        for kx, ky in spots:
            shown.append((s["trim_slot"], key.translate((kx, ky, 0.0)), "Bow-tie key"))
        items[("key",)] = {"id": "Bow-tie key", "solids": [key], "colored": [(s["trim_slot"], key)], "qty": len(spots)}
    if s["fit_test"]:
        for n, (what, piece) in enumerate(fit_test(z)):
            slot = s["floor_slot"] if n == 0 else s["wall_slot"]
            items[("test", what)] = {"id": f"Fit test: {what}", "solids": [piece], "colored": [(slot, piece)], "qty": 1}
    # parts that differ but would share a name (roofs of different heights, walls in two colours): letter them
    by_name = {}
    for it in items.values():
        by_name.setdefault(it["id"], []).append(it)
    for name, its in by_name.items():
        if len(its) > 1:
            for n, it in enumerate(its):
                it["id"] = f"{name} ({'ABCDEFGHIJ'[n]})"
    made.preview = shown
    plates = project.pack(list(items.values()), bed)
    made.plates = []
    for n, pl in enumerate(plates):
        objs = [{"name": c["name"], "parts": [(slot, sol, c["name"]) for slot, sol in c["colored"]]} for c in pl["colored"]]
        made.plates.append({"id": f"plate{n + 1}", "title": f"Plate {n + 1}", "objects": objs})
    made.solids = [part for pl in made.plates for o in pl["objects"] for part in o["parts"]]
    made.palette = palette(s, look)
    made.view = 0.85
    if any(p.get("too_big") for p in plates):
        made.warnings.append(f"Some parts are bigger than your printer's {bed[0]:g} x {bed[1]:g} mm bed. Pick smaller rooms "
                             "(animal figures or 1:24) or a bigger printer.")
    tallest = max((sol.bounding_box()[5] - sol.bounding_box()[2] for _, sol, _ in made.solids), default=0)
    if tallest > bed[2]:
        made.warnings.append(f"The roofs print {tallest:.0f} mm tall, taller than your printer ({bed[2]:g} mm). Pick shallower rooms.")
    W_all = z.xs[-1] + T + 2 * (z.g + LIP)
    H_all = z.z(z.floors) + FT + (max(roof_parts) if roof_parts else rail_height(z))
    n_parts = sum(it["qty"] for it in items.values())
    made.notes.append(f"A {look['name']} house for {z.fits}: {z.cols} room{'s' if z.cols > 1 else ''} side by side, "
                      f"{z.floors} floor{'s' if z.floors > 1 else ''}, about {W_all:.0f} mm wide, {z.y1 - z.y0:.0f} mm deep and {H_all:.0f} mm tall. "
                      f"Each room is {z.W - T:.0f} mm wide inside and {z.clear:.0f} mm high. {n_parts} parts on {len(plates)} plate{'s' if len(plates) > 1 else ''}.")
    made.notes.append(f"The walls drop into grooves in the floor plates, with {z.g:.2f} mm of air each side (your push-fit gap plus 0.05 mm). "
                      "The next floor's plate drops onto the tops of the walls. Nothing needs glue, and it all lifts apart again. "
                      "That gap stays the same whatever size the house is." + (" Print the small fit test first." if s["fit_test"] else ""))
    if spots:
        made.notes.append(f"Push the {len(spots)} bow-tie keys into the pockets under the ground floor where the rooms' plates meet. "
                          f"They hold the house square ({z.kg:.2f} mm push fit). A dab of glue keeps them in for good.")
    made.notes.append("Walls print lying flat with the outside face up, so the inside faces come out smooth, ready for paper wallpaper. "
                      "Everything on the outside stands up from that face (raised siding, corner boards, window frames, sills, shutters, "
                      "window boxes, the door canopy), so nothing needs supports. Roofs print standing on their back gable, with their "
                      "overhang and stepped shingle rows; chimneys print upside down on their caps.")
    made.extra_files.append(("steps.txt", steps_text(z, s, look, items, bool(spots), bool(ladders)).encode("utf-8"), "how to put the house together"))
    return made


def _inverse(m):
    """The move that undoes a 3 x 4 move."""
    r = m[:, :3]
    t = m[:, 3]
    ri = r.T
    return np.hstack([ri, (-ri @ t).reshape(3, 1)])


def _wall_title(p):
    if p["kind"] == "back":
        what = "Back wall"
        if p.get("shifted"):
            return f"Back wall with the window to the {p['shifted']}"
    elif p["id"].startswith("side0_"):
        what = "Left outside wall"
    elif p["outer"]:
        what = "Right outside wall"
    else:
        what = "Wall between rooms"
    with_ = {"door": " with the front doorway", "door_open": " with the front doorway", "window": " with a window", "doorway": " with a doorway"}
    return what + "".join(with_[h[0]] for h in p["holes"][:1])


def palette(s, look):
    out = [None] * 8
    for slot_key, look_key in (("wall_slot", "walls"), ("floor_slot", "floor"), ("roof_slot", "roof"), ("trim_slot", "trim"),
                               ("accent_slot", "accent")):
        n = int(s[slot_key]) - 1
        if out[n] is None:
            out[n] = look[look_key]["hex"].lower()
    from . import colors
    return [c or colors.SLOT_COLORS[i] for i, c in enumerate(out)]


def fit_test(z):
    """A little test: a piece of floor plate with a groove and a key pocket, and a short piece of wall. Push the wall in."""
    g = z.g
    base = box(0, 0, 0, 44, 30, FT)
    base = base - box(10 - g, -1, FT - GD, 10 + T + g, 31, FT + 1)
    base = base - bow_tie().translate((32, 15)).extrude(KD + 1).translate((0, 0, -1))
    wall = makers.round_top_auto(box(0, 0, 0, 30, 24, T), 0.5)
    return [("floor piece", base), ("wall piece", wall)]


def steps_text(z, s, look, items, keys, ladders) -> str:
    parts = sorted(((it["qty"], it["id"]) for it in items.values()), key=lambda r: r[1])
    out = [f"DOLLHOUSE - {look['name']}: {z.cols} room{'s' if z.cols > 1 else ''} wide, {z.floors} floor{'s' if z.floors > 1 else ''}", "",
           "WHAT YOU PRINTED"]
    out += [f"  {q} x {name}" for q, name in parts]
    out += ["", "PUTTING IT TOGETHER (no glue needed)", ""]
    n = 1

    def step(text):
        nonlocal n
        out.append(f"{n}. {text}")
        n += 1
    if s["fit_test"]:
        step("Try the fit test first: push the little wall piece into the groove. It should slide in with a gentle push and not fall out "
             "when you turn it over. Too tight? Lower the push-fit gap in Calibrate and make the house again.")
    if keys:
        step("Lay the ground floor plates upside down, side by side in order (room 1 on the left, seen from the front). Push a bow-tie key "
             "into each pocket where two plates meet. Turn the floor the right way up.")
    else:
        step("Lay the ground floor plate on the table.")
    step("Stand the walls in the grooves: the side walls first (the left outside wall has the front door), then the back walls between "
         "them. Outside faces (the textured side) go outwards. Walls between rooms stand over the line where two plates meet."
         + (" The back wall with its window to one side goes in room 1, where a ladder goes up: the window keeps clear of the ladder."
            if any("window to the" in it["id"] for it in items.values()) else ""))
    if ladders:
        step("Stand the ladder with its two feet in the two small sockets near the back of room 1.")
    if s["front_door"] == "door":
        step("Hang the front door from inside the room, knob facing out: push its long top pin up into the hole over the doorway, "
             "swing its foot in and let it drop, so the short bottom pin sits in the hole in the step. It opens into the room and "
             "clicks shut. Lift it to take it off again.")
    for k in range(1, z.floors):
        step(f"Lower the {_floor_name(k).lower()} plates onto the tops of the walls, so every wall top goes into the groove underneath. "
             "Start at one end and work across. Then stand that floor's walls (and ladder) the same way.")
    if z.roof == "flat_terrace":
        step("Lower the terrace plates on top, then stand the railings in their grooves: sides, back, then front.")
    else:
        step("Lower the attic plates on top, then set each pointed roof over its room, with its feet in the grooves and the "
             "solid gable at the back.")
        if any(it["id"].startswith("Chimney") for it in items.values()):
            step("Push each chimney's square peg down into the square hole in its roof (a dab of glue keeps it there).")
    out += ["", "To take it apart, lift each layer straight up. Little figures can go in through the open front.", ""]
    return "\n".join(out)


# ----------------------------------------------------------------------------
# The page
# ----------------------------------------------------------------------------
def _style_options():
    return {st["id"]: st["name"] for st in styles()}


TEMPLATES = {
    "dollhouse": {
        "title": "Dollhouse", "group": GROUP, "outputs": ["3d"], "build": dollhouse, "needs_folder": True,
        "about": "A stacking dollhouse: rooms side by side and floors on top, walls that drop into grooved floors, pointed roofs "
                 "or a rooftop terrace, windows, doors and ladders. Goes together with no glue.",
        "fields": [
            CHOICE("style", "Style", styles()[0]["id"], _style_options()),
            CHOICE("who", "Who lives there", "critter", {"critter": "Animal figures about 7.5 cm tall (rooms 15 cm wide)",
                                                          "doll24": "1:24 half-scale dolls (rooms 12.5 cm wide)",
                                                          "doll12": "1:12 dolls (rooms 23 cm wide: needs a big printer)",
                                                          "own": "My own sizes"}),
            when(MM("room_w", "Room width", 150, 80, 240), who=["own"]),
            when(MM("room_d", "Room depth", 140, 80, 230), who=["own"]),
            when(MM("room_h", "Room height inside", 130, 60, 240), who=["own"]),
            F("cols", "Rooms side by side", "number", 2, min=1, max=3, step=1),
            F("floors", "Floors", "number", 2, min=1, max=3, step=1),
            CHOICE("roof", "Roof", "style", {"style": "As the style has it", "pointed": "Pointed roofs with an attic",
                                             "steep_pointed": "Steep pointed roofs", "low_pointed": "Low pointed roofs",
                                             "mixed_heights": "Pointed roofs, low and tall in turn",
                                             "flat_terrace": "Flat rooftop terrace with a railing"}),
            CHOICE("outside", "Outside walls", "style", {"style": "As the style has it", "clapboard": "Wooden boards (clapboard)",
                                                         "board_and_batten": "Boards with battens", "brick": "Brick", "stone": "Stone",
                                                         "half_timber": "Timber framing", "smooth_render": "Smooth"}),
            CHOICE("floor_tex", "Floors", "style", {"style": "As the style has it", "planks": "Wooden planks", "tiles": "Tiles", "plain": "Plain"}),
            CHOICE("windows", "Windows", "style", {"style": "As the style has it", "cross": "Four panes", "six": "Six panes",
                                                   "grid": "Nine panes", "arched": "Arched", "tall2": "Tall, two panes", "round": "Round",
                                                   "plain": "Plain opening", "none": "No windows"}),
            CHOICE("shutters", "Shutters", "style", {"style": "As the style has it", "louvred": "Louvred shutters",
                                                     "plank": "Plank shutters", "none": "No shutters"}),
            CHOICE("window_boxes", "Window boxes with flowers", "style", {"style": "As the style has it", "yes": "Yes", "no": "No"}),
            CHOICE("chimney", "Chimney", "style", {"style": "As the style has it", "one": "One", "two": "Two", "none": "None"}),
            CHOICE("front_door", "Front door (in the left wall)", "door", {"door": "A door that opens", "doorway": "Just a doorway",
                                                                       "none": "No front door"}),
            CHECK("doorways", "Doorways between rooms", True),
            CHECK("ladder", "Ladders up to each floor", True),
            CHECK("fit_test", "A small fit-test print", True),
            SLOT("wall_slot", "Wall colour", 1), SLOT("floor_slot", "Floor colour", 2),
            SLOT("roof_slot", "Roof colour", 3), SLOT("trim_slot", "Trim colour (frames, sills, corners)", 4),
            SLOT("accent_slot", "Accent colour (door, shutters, window boxes)", 5),
        ]},
}


def _join_library():
    if GROUP not in makers.GROUPS:
        at = makers.GROUPS.index("Laser helpers") if "Laser helpers" in makers.GROUPS else len(makers.GROUPS)
        makers.GROUPS.insert(at, GROUP)
    makers.TEMPLATES.update(TEMPLATES)


_join_library()
