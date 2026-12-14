"""Capsule advent house (Reel 44, Build list 55, 10 December 2026): a wide, shallow one-storey cottage that holds 12 (or 24)
round two-part capsules. Turn the wreath on the front one whole turn and exactly one capsule rolls out of the front door
onto the doormat. Our own design; the lesson from the reel is "turn to get a surprise, hidden behind a friendly front".

How it works (front view: x to the right, z up; y goes back into the house):

  the channel   the house is only one capsule deep. Between the front and the back walls is a channel a capsule wide
  ramps         ribs standing up off the inside of the back wall (they print straight up from the flat wall): zig-zag
                ledges sloping 5 degrees, each one dropping its capsules at its low end onto the ledge below, and the
                last one leading to the wheel
  the wheel     a round wheel with ONE pocket, a capsule deep, turning in a round housing (more ribs). It is keyed onto
                the axle; the wreath is keyed onto the axle's front end, so the wreath's bow at the top means the pocket
                is facing the last ramp. A capsule drops into the pocket there; the wheel's rim holds back the next one;
                half a turn on, the pocket opens onto the exit ramp and the capsule rolls out; the next turn brings the
                pocket back for the next one. One pocket, so one capsule a turn, whichever way it is turned
  the door      the exit ramp drops the capsule onto a wedge on the floor behind the front door, which tips it forwards
                out through the door onto the doormat (a little tray with a lip)
  the house     flat panels that slide down into slotted posts (four corner posts, and middle posts where a wall is two
                panels long), gable ends that sit on the corner posts, and roof panels that rest on the gables and the
                middle posts' sloping tops (lift the roof off to fill it)
  capsules      two-part balls: the lower half has a spigot that pushes into the upper half (a push fit from your
                printer's calibration); the day's number is inlaid flush in a small flat on the top

Every part prints flat with no supports and fits the 256 mm bed. Fits come from calibrate.current()["fit"] and never
scale. The rolling room round the capsules is a fixed design clearance. Brief and target picture:
research/advent-house-art-direction.md, look/_advent_house_target.png.
"""
from __future__ import annotations

import math

import manifold3d
import numpy as np

from . import makers
from .makers import CHECK, CHOICE, CS, FONT, TEXT, Made, extrude, when

M = manifold3d.Manifold
ROUND = manifold3d.JoinType.Round
MITER = manifold3d.JoinType.Miter
GROUP = "Dollhouses and toys"
SHOWN = "(shown inside, not printed here)"

# fixed sizes (mm): none of them scale with the house
T = 3.5            # wall, gable and roof panels
P = 12.0           # posts are P x P
SLOT_D = 5.0       # how far a panel goes into a post
PANEL_W = 238.0    # the longest wall panel (it fits the bed; the roof is split on its own)
ROOF_MAX = 238.0   # the longest roof panel
RIB = 3.0          # ramp ledges, the wheel's housing
SIDE_OFF = 3.0     # the gable ends stand this far outside the corner posts' middles
ROLL = 1.5         # rolling room round a capsule in the wheel's pocket (a design clearance, not a fit)
TURN = 1.0         # between the wheel and its housing
HUB_R = 9.0        # the wheel's hub round the axle
KEY = 9.0          # the axle: a 9 mm square with one corner cut off, so it only goes on one way
KEY_CUT = 3.0
SLOPE = math.radians(5.0)
TH_IN, TH_OUT = math.radians(153.0), math.radians(-20.0)    # where the last ramp meets the wheel, where it lets go
PITCH = math.radians(40.0)  # the roof
EAVE = 10.0        # roof overhang past the posts, along the slope
CLEAR = 3.0        # under a ledge, above the capsules on the ledge below
TRIM = 1.6         # raised trims on the front
MAT_Y = -(P - T) / 2 - 0.5   # the doormat starts just in front of the corner posts
WEDGE_TILT = math.radians(9.0)
INLAY = 0.6        # the capsules' numbers, inlaid flush
HW_MAX = 236.0     # the tallest wall (posts lie flat on the bed)
SLOTS = {"walls": 1, "roof": 2, "trims": 3, "wreath": 4, "bow": 5, "capsules": 6, "numbers": 7, "works": 8}

THEMES = {"christmas": "Christmas cottage (garlands and lights)", "gingerbread": "Gingerbread house (icing and gumdrops)",
          "snowy": "Snowy cabin (snow caps, icicles and logs)"}
DAYS = {"12": "12 days", "24": "24 days (small 4 cm capsules, a longer house)"}
SIZES = {"40": "Small capsules (4 cm)", "45": "Medium capsules (4.5 cm)", "50": "Big capsules (5 cm)"}


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------
def poly(pts):
    return makers.poly([(float(x), float(y)) for x, y in pts])


def rect(x0, y0, x1, y1):
    return poly([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])


def arch(x0, x1, y0, y1):
    """A soft arch: straight sides from y0, a round top reaching y1."""
    r = (x1 - x0) / 2
    return makers.union(rect(x0, y0, x1, y1 - r), CS.circle(r, 72).translate(((x0 + x1) / 2, y1 - r)))


def band_along(p0, u, t0, t1, off0, off1):
    """A strip beside the line p0 + t u (t from t0 to t1), between off0 and off1 to its left."""
    n = (-u[1], u[0])
    pts = [(p0[0] + t * u[0] + o * n[0], p0[1] + t * u[1] + o * n[1]) for t, o in ((t0, off0), (t1, off0), (t1, off1), (t0, off1))]
    return poly(pts)


def key_shape(grow=0.0):
    """The axle's section: a square with its top right corner cut off (it only fits one way round)."""
    a = KEY / 2
    c = KEY_CUT
    sq = poly([(-a, -a), (a, -a), (a, a - c), (a - c, a), (-a, a)])
    return sq.offset(grow, MITER) if grow else sq


def plate_soft(cs, t, soft=0.8, foot=0.4):
    """A flat part: a small 45 degree chamfer at the bed and a rounded top edge."""
    return extrude(cs.offset(-foot, ROUND), foot + 0.01) + makers.soft_extrude(cs, t - foot, foot, soft)


def front_place(m, y0):
    """A part drawn in the front view (x, z) and made upwards in w: placed so w goes towards the front (y = y0 - w)."""
    return m.rotate((90, 0, 0)).translate((0, y0, 0))


def back_place(m, y0):
    """The same, w going back (y = y0 + w)."""
    return m.rotate((90, 0, 0)).mirror((0, 1, 0)).translate((0, y0, 0))


def along_x(cs, x0, length):
    """A section drawn in (y, z) made `length` long along x from x0."""
    return extrude(cs, length).rotate((90, 0, 90)).translate((x0, 0, 0))


def on_bed(m):
    b = m.bounding_box()
    return m.translate((-(b[0] + b[3]) / 2, -(b[1] + b[4]) / 2, -b[2]))


def _lobed_ring(r_out, r_in, n, lobe):
    parts = []
    rm = (r_out + r_in) / 2
    for i in range(n):
        a = 2 * math.pi * i / n
        parts.append(CS.circle(lobe, 36).translate((rm * math.cos(a), rm * math.sin(a))))
    ring = CS.circle(r_out - lobe * 0.6, 96) - CS.circle(r_in + lobe * 0.6, 96)
    return makers.union(ring, *parts) - CS.circle(r_in, 96)


# ----------------------------------------------------------------------------
# The layout: where everything is, for a capsule size and a number of days
# ----------------------------------------------------------------------------
class Layout:
    def __init__(self, D, N, S):
        self.D, self.N, self.S = D, N, S
        R = self.R = D / 2
        self.d = HUB_R + R + ROLL                     # the capsule's middle in the pocket, from the axle
        self.Rr = self.d + R + ROLL                   # the wheel's rim
        self.Dch = D + (P - T) + 4.0                  # the channel: room for the posts that stand in it, and 2 mm a side
        self.TR = self.Dch - 2.0                      # the wheel, 1 mm off each wall
        self.pitch = PANEL_W + P - 2 * SLOT_D         # post to post
        self.X = [k * self.pitch for k in range(S + 1)]
        self.x_min = P / 2 + 0.6
        self.x_max = self.X[-1] - P / 2 - 0.6
        self.bay = D + 2 * ROLL + 8.0                 # (the wedge is 2 mm wider than the door each side, so it stays in)
        self.x_bay0 = self.x_max - self.bay
        self.Rh = self.Rr + TURN + RIB                # the housing's outside
        self.x_r = self.x_bay0 - self.Rh - 0.5
        self.wedge_f, self.wedge_b = 3.0, 3.0 + (self.Dch - 0.8) * math.tan(WEDGE_TILT)
        # the wheel's height: the housing clear of the table, and the exit ramp ending above the wedge
        # the wheel's height: its housing clear of the table, and a capsule leaving the pocket clear above the wedge
        u = (math.cos(TH_OUT), math.sin(TH_OUT))
        out = self.Rr + R + 1.0
        self.z0 = max(self.Rh + 2.0, self.wedge_b + 1.5 + R - out * u[1])
        self.exit = (self.x_r + out * u[0], self.z0 + out * u[1])     # where a capsule is when it is out of the wheel
        Lb = self.Rr + R + 0.5                          # the waiting capsule's middle, from the axle
        self.B = (self.x_r + Lb * math.cos(TH_IN), self.z0 + Lb * math.sin(TH_IN))
        a = math.radians(55.0)                          # it rests on the end of the last ramp, behind it and below
        self.C = (self.B[0] - R * math.cos(a), self.B[1] - R * math.sin(a))
        self.rows = []
        self._rows()

    # rows: (x_lo, x_hi, z_top at x_lo, slope sign: +1 rises to the right), capsule spots [(x, z)]
    def _z(self, row, x):
        x_lo, x_hi, z_lo, sgn = row
        return z_lo + sgn * (x - x_lo) * math.tan(SLOPE)

    def _rows(self):
        D, R = self.D, self.R
        step = D + 0.5
        tan = math.tan(SLOPE)
        # row 0: from the left wall down to the wheel
        z_left = self.C[1] + (self.C[0] - self.x_min) * tan
        row0 = (self.x_min, self.C[0], z_left, -1)
        spots0 = [self.B]
        x = self.B[0] - step
        while x - R >= self.x_min - 0.01:
            spots0.append((x, self._z(row0, x) + R / math.cos(SLOPE)))
            x -= step
        self.rows = [(row0, spots0)]
        have = len(spots0) - 1                          # (the first spot is the waiting one; the pocket holds one more)
        need = self.N - 1
        k = 1
        while have < need and k < 8:
            below, _ = self.rows[-1]
            gap = D + 2 * ROLL + 2.0
            if k % 2:                                   # drops at the left end, rises to the right
                x_lo, x_hi, sgn = self.x_min + gap, self.x_max, 1
            else:
                x_lo, x_hi, sgn = self.x_min, self.x_max - gap, -1
            xs = np.linspace(x_lo, x_hi, 240)
            low = []
            for xx in xs:
                need_z = -1e9
                if below[0] - 1 <= xx <= below[1] + 1:
                    need_z = self._z(below, xx) + D + CLEAR + RIB
                if k == 1:
                    if abs(xx - self.x_r) <= self.Rh + 1:
                        need_z = max(need_z, self.z0 + self.Rh + 2.0 + RIB)
                    if abs(xx - self.B[0]) <= R + 1:
                        need_z = max(need_z, self.B[1] + R + CLEAR + RIB)
                    if xx >= self.x_bay0 - 2:
                        need_z = max(need_z, self.wedge_b + D + 30.0)
                low.append(need_z - sgn * (xx - x_lo) * tan)
            z_lo = max(low)
            row = (x_lo, x_hi, z_lo, sgn)
            spots = []
            x = x_lo + R + 0.5 if sgn > 0 else x_hi - R - 0.5
            while (x + R <= x_hi + 0.01) if sgn > 0 else (x - R >= x_lo - 0.01):
                spots.append((x, self._z(row, x) + R / math.cos(SLOPE)))
                x += step * sgn
            left = need - have
            if len(spots) >= left:                      # the top row: only as long as it needs to be (and one spot to drop in)
                spots = spots[:left + 1]
                end = spots[-1][0] + sgn * (R + 2.0)
                row = (x_lo, end, z_lo, 1) if sgn > 0 else (end, x_hi, self._z(row, end), -1)
                if sgn < 0:
                    row = (end, x_hi, self._z((x_lo, x_hi, z_lo, sgn), end), -1)
            self.rows.append((row, spots))
            used = min(len(spots), left)
            have += used
            k += 1
        self.capacity = have + 1
        top_row, top_spots = self.rows[-1]
        if len(self.rows) > 1:
            top_spots = top_spots[:used]                # (the spare spot at the top is only where you drop them in)
        tops = [z + R for _, z in top_spots] + [self.z0 + self.Rh]
        ledge_top = max(self._z(top_row, top_row[0]), self._z(top_row, top_row[1]))
        centres = [z for _, z in top_spots]
        self.Hw = math.ceil(max(max(centres) + 4.0, max(tops) - 8.0, ledge_top + 4.0, self.z0 + self.Rh + 60.0))

    def fits(self):
        seam = self.X[-2] + P / 2 + 0.6 if self.S > 1 else -1e9
        return (self.capacity >= self.N and self.Hw <= HW_MAX and self.C[0] - seam >= 6.0
                and self.C[0] > self.x_min + 2 * self.D)

    # y positions
    @property
    def y_f(self):
        return T / 2

    @property
    def y_b(self):
        return T + self.Dch + T / 2

    @property
    def y_mid(self):
        return T + self.Dch / 2

    @property
    def y_eave(self):
        return self.y_f - P / 2, self.y_b + P / 2

    @property
    def wall_top(self):
        """The front and back walls reach up to the roof's underside (along their outside edge), so the roof rests on them."""
        return self.roof_z(0.0) - 0.1

    def roof_z(self, y):
        """The roof's underside at y (both slopes)."""
        ye0, ye1 = self.y_eave
        return self.Hw + min(y - ye0, ye1 - y) * math.tan(PITCH)


def layout_for(D, N):
    for S in range(1, 5):
        L = Layout(D, N, S)
        if L.fits():
            return L
    return L


# ----------------------------------------------------------------------------
# The wheel, its housing, the ramps
# ----------------------------------------------------------------------------
def pocket(L, angle):
    """The pocket in the wheel, opening towards `angle`: a U a capsule wide, its round end `d` from the axle."""
    u = (math.cos(angle), math.sin(angle))
    r = L.R + ROLL
    return CS.batch_hull([CS.circle(r, 72).translate((L.d * u[0], L.d * u[1])),
                          CS.circle(r, 72).translate(((L.Rr + L.R + 6) * u[0], (L.Rr + L.R + 6) * u[1]))])


def wheel_shape(L, fit, angle=TH_IN):
    """The wheel's outline round the axle: a disc with one pocket, hollowed (walls 3 mm, three spokes), the keyed hole."""
    disc = CS.circle(L.Rr, 192) - pocket(L, angle)
    voids = disc.offset(-3.0, ROUND) - CS.circle(HUB_R + 3.0, 64)
    for a in (angle + math.radians(100), angle + math.pi, angle - math.radians(100)):
        voids = voids - band_along((0, 0), (math.cos(a), math.sin(a)), 0, L.Rr + 5, -2.5, 2.5)
    voids = makers.union(*[v for v in voids.decompose() if v.area() > 40.0]) if not voids.is_empty() else voids
    shape = disc - voids - key_shape(fit)
    return shape


def housing_shape(L):
    """The ring round the wheel, open where capsules come in and go out."""
    ring = CS.circle(L.Rh, 192) - CS.circle(L.Rr + TURN, 192)
    r = L.R + ROLL + 0.5
    ui = (math.cos(TH_IN), math.sin(TH_IN))
    inlet = band_along((0, 0), ui, 0, L.Rr + 3 * L.R, -r, r)
    uo = (math.cos(TH_OUT), math.sin(TH_OUT))
    outlet = band_along((0, 0), uo, 0, L.Rr + 3 * L.R, -r, r + 12.0)
    return (ring - inlet - outlet).translate((L.x_r, L.z0))


def ramps_shape(L):
    """Every rib on the back wall: the ledges, the housing, the exit ramp. (Before the posts' room is cut away.)"""
    parts = [housing_shape(L)]
    for (x_lo, x_hi, z_lo, sgn), _ in L.rows:
        z_hi = z_lo + sgn * (x_hi - x_lo) * math.tan(SLOPE)
        parts.append(poly([(x_lo, z_lo), (x_hi, z_hi), (x_hi, z_hi - RIB), (x_lo, z_lo - RIB)]))
    parts.append(rect(L.C[0] - 5.0, 0.0, L.C[0] - 1.0, L.C[1] - 1.0))   # a post under the end of the last ramp, which holds the waiting capsule
    ribs = makers.union(*parts) - CS.circle(L.Rr + TURN, 192).translate((L.x_r, L.z0))
    for k in range(1, L.S):                                       # room for the middle posts standing in the channel
        ribs = ribs - rect(L.X[k] - P / 2 - 0.6, -10, L.X[k] + P / 2 + 0.6, 1000)
    return ribs - rect(-100, -100, L.x_min - 0.01, 1000) - rect(L.x_max + 0.01, -100, 2000, 1000) - rect(-100, L.Hw - 1.0, 2000, 2000)


# ----------------------------------------------------------------------------
# The front: windows, door, sign, trims for each theme
# ----------------------------------------------------------------------------
class Front:
    def __init__(self, L, theme, sign_text, font):
        self.L = L
        D = L.D
        self.Rw = min(0.85 * L.Rr, 56.0)                 # the hero: as big as fits beside the door
        # the door: a capsule-sized opening at the bottom, a door leaf above it under a soft arch
        self.door_x = (L.x_bay0 + L.x_max) / 2
        self.door_w = D + 2 * ROLL + 4.0
        self.door_h = L.wedge_f + D + 6.0
        self.arch_top = min(self.door_h + 0.85 * self.door_w + 14, L.Hw - 50)
        dx0, dx1 = self.door_x - self.door_w / 2, self.door_x + self.door_w / 2
        self.door_hole = rect(dx0, -5, dx1, self.door_h)
        self.door_leaf = arch(dx0, dx1, self.door_h + 3.0, self.arch_top) - rect(dx0 - 1, -5, dx1 + 1, self.door_h + 3.0)
        self.door_frame = arch(dx0 - 8, dx1 + 8, 0, self.arch_top + 8) - arch(dx0, dx1, -1, self.arch_top)
        # the sign over the wreath and door
        self.sign, self.words = CS(), CS()
        if sign_text.strip():
            from . import text2d
            sx0, sx1 = L.x_r - self.Rw, L.x_max - 4.0
            sz0 = max(L.z0 + self.Rw, self.arch_top + 7) + 10.0
            sz1 = min(sz0 + 34.0, L.Hw - 14.0)
            if sz1 - sz0 > 18:
                board = rect(sx0 + 10, sz0 + 4, sx1 - 10, sz1 - 4).offset(10, ROUND) ^ rect(sx0, sz0, sx1, sz1)
                h = (sz1 - sz0) * 0.55
                w = text2d.text_shape(" ".join(sign_text.split()), font, h)
                if not w.is_empty():
                    b = w.bounds()
                    k = min(1.0, (sx1 - sx0 - 10) / max(1e-6, b[2] - b[0]))
                    w = w.scale((k, k))
                    b = w.bounds()
                    self.words = w.translate(((sx0 + sx1) / 2 - (b[0] + b[2]) / 2, (sz0 + sz1) / 2 - (b[1] + b[3]) / 2))
                    self.letter_h = h * k
                self.sign = board
        # windows: where they show the capsules waiting on the lowest ramp
        self.windows = []
        ww, wh = min(72.0, D + 22.0), min(88.0, 2 * D - 4)   # (each pane stays smaller than a capsule)
        spans = []
        for k in range(L.S):
            a, b = L.X[k] + P / 2 + 10, L.X[k + 1] - P / 2 - 10
            if k == L.S - 1:
                b = min(b, L.x_r - self.Rw - 12)
            if b - a >= ww + 14:
                spans.append((a, b))
        row0, spots0 = L.rows[0]
        for a, b in spans:
            n = max(1, int((b - a - 12) // (ww + 14 + 8)))
            gapx = (b - a - n * (ww + 14)) / (n + 1)
            for i in range(n):
                cx = a + gapx * (i + 1) + (ww + 14) * i + (ww + 14) / 2
                cz = L._z(row0, min(max(cx, row0[0]), row0[1])) + L.R
                cz = min(max(cz, wh / 2 + 16), L.Hw - wh / 2 - 22)
                self.windows.append((cx, cz, ww, wh))
        self.theme = theme

    def holes(self):
        L = self.L
        out = [self.door_hole, CS.circle(KEY / math.sqrt(2) + 0.5, 48).translate((L.x_r, L.z0))]
        for cx, cz, ww, wh in self.windows:
            op = arch(cx - ww / 2, cx + ww / 2, cz - wh / 2, cz + wh / 2)
            bars = rect(cx - 3.5, cz - wh, cx + 3.5, cz + wh) + rect(cx - ww, cz - 3.5 - wh * 0.08, cx + ww, cz + 3.5 - wh * 0.08)
            out.append(op - bars)
        return makers.union(*out)

    def trims(self):
        """(cream trims, accent dots, wall-coloured raised bits, door leaf) as flat shapes in the front view."""
        L = self.L
        cream, dots, walls = [self.door_frame], [], []
        for cx, cz, ww, wh in self.windows:
            op = arch(cx - ww / 2, cx + ww / 2, cz - wh / 2, cz + wh / 2)
            if self.theme == "gingerbread":
                frame = _icing(op.offset(7, ROUND)) - op
            else:
                frame = op.offset(7, ROUND) - op
            cream.append(frame)
            cream.append(rect(cx - ww / 2 - 12, cz - wh / 2 - 13, cx + ww / 2 + 12, cz - wh / 2 - 5).offset(1.5, ROUND))
        if not self.sign.is_empty():
            cream.append(self.sign)
        top = L.Hw - 5.0                                  # (just under the roof's edge)
        keep_out = makers.union(CS.circle(self.Rw + 4, 96).translate((L.x_r, L.z0)), self.door_frame.offset(2, ROUND),
                                self.sign.offset(3, ROUND) if not self.sign.is_empty() else CS())
        spans = [(L.X[k] + P / 2 - SLOT_D + 3, L.X[k + 1] - P / 2 + SLOT_D - 3) for k in range(L.S)]
        if self.theme == "christmas":
            for a, b in spans:                            # rope swags under the eaves, a gold light at each join
                a, b = a + 4, b - 4
                n = max(2, round((b - a) / 70))
                w = (b - a) / n
                for i in range(n + 1):
                    dots.append(CS.circle(4.0, 32).translate((a + i * w, top - 12)))
                for i in range(n):
                    x0 = a + i * w
                    pts = [(x0 + w * t, top - 12 - 13 * math.sin(math.pi * t)) for t in np.linspace(0, 1, 25)]
                    cream.append(_stroke(pts, 3.0))
        elif self.theme == "gingerbread":
            for a, b in spans:                            # an icing band with round drips; gumdrops round the door
                band = rect(a, top - 9, b, top - 3)
                n = max(2, int((b - a) / 16))
                w = (b - a) / n
                drips = [CS.circle(5.0, 32).translate((a + w * (i + 0.5), top - 9)) for i in range(n)]
                cream.append(makers.union(band, *drips))
            fr = self.door_frame.bounds()
            for t in np.linspace(0.12, 0.88, 5):
                dots.append(CS.circle(4.5, 32).translate((fr[0] + 3.5, fr[1] + (fr[3] - fr[1]) * t * 0.8)))
                dots.append(CS.circle(4.5, 32).translate((fr[2] - 3.5, fr[1] + (fr[3] - fr[1]) * t * 0.8)))
        else:                                             # snow caps, an icicle strip, log lines
            for a, b in spans:
                n = max(3, int((b - a) / 14))
                w = (b - a) / n
                teeth = [poly([(a + w * i + 1.5, top - 6), (a + w * (i + 1) - 1.5, top - 6),
                               (a + w * (i + 0.5), top - 6 - (12 if i % 2 else 7))]).offset(1.0, ROUND) for i in range(n)]
                cream.append(makers.union(rect(a, top - 8, b, top - 2), *teeth))
            for cx, cz, ww, wh in self.windows:
                cap = rect(cx - ww / 2 - 12, cz + wh / 2 + 6, cx + ww / 2 + 12, cz + wh / 2 + 12).offset(3, ROUND)
                cream.append(cap + CS.circle(5, 32).translate((cx - ww / 4, cz + wh / 2 + 6)) + CS.circle(4, 32).translate((cx + ww / 5, cz + wh / 2 + 5)))
            win = makers.union(*[arch(cx - ww / 2, cx + ww / 2, cz - wh / 2, cz + wh / 2).offset(14, ROUND)
                                 for cx, cz, ww, wh in self.windows]) if self.windows else CS()
            for a, b in spans:
                z = 18.0
                while z < top - 30:
                    walls.append(rect(a + 2, z, b - 2, z + 3).offset(0.0) - win - keep_out.offset(4, ROUND))
                    z += 20.0
        base = [rect(a + 2, 0, b - 2, 10) for a, b in spans]          # a cream skirting board along the bottom
        db = self.door_frame.bounds()
        cream.append(makers.union(*base) - rect(db[0], -1, db[2], 12))
        cream = makers.union(*cream)
        leaf = self.door_leaf
        knob = CS.circle(6.0, 40).translate((self.door_x + self.door_w * 0.22, (self.door_h + self.arch_top) / 2 - 4))
        dots = makers.union(*dots, knob) - CS.circle(self.Rw + 3, 96).translate((L.x_r, L.z0))
        trims = cream - CS.circle(self.Rw + 3, 96).translate((L.x_r, L.z0)) - dots      # (lights and gumdrops sit on top of the trims)
        walls = makers.union(*walls) - trims - dots - leaf.offset(2.0, ROUND) if walls else CS()
        leaf = leaf - dots
        return trims, dots, walls, leaf


def _stroke(pts, w):
    segs = [CS.batch_hull([CS.circle(w / 2, 16).translate(a), CS.circle(w / 2, 16).translate(b)]) for a, b in zip(pts, pts[1:])]
    return makers.union(*segs)


def _icing(cs, r=3.5, step=9.0):
    """A shape with round icing bumps all along its outline."""
    bumps = []
    for p in cs.to_polygons():
        p = np.asarray(p, dtype=float)
        q = np.vstack([p, p[:1]])
        seg = np.hypot(*np.diff(q, axis=0).T)
        per = np.concatenate([[0], np.cumsum(seg)])
        for d in np.arange(0, per[-1], step):
            i = min(np.searchsorted(per, d, side="right") - 1, len(seg) - 1)
            t = (d - per[i]) / max(seg[i], 1e-9)
            x, y = q[i] + (q[i + 1] - q[i]) * t
            bumps.append(CS.circle(r, 24).translate((float(x), float(y))))
    return makers.union(cs, *bumps)


# ----------------------------------------------------------------------------
# The parts, each made the way up it prints
# ----------------------------------------------------------------------------
def panel_x(L, k):
    return L.X[k] + P / 2 - SLOT_D + 0.5, L.X[k + 1] - P / 2 + SLOT_D - 0.5


def back_panel(L, k, ribs):
    """A back wall panel lying on its outside, the ramps standing up off it."""
    x0, x1 = panel_x(L, k)
    wall = rect(x0, 0, x1, L.wall_top) - CS.circle(KEY / math.sqrt(2) + 0.5, 48).translate((L.x_r, L.z0))
    mine = ribs ^ rect(x0, -10, x1, L.Hw + 10)
    body = plate_soft(wall, T, soft=0.6)
    if not mine.is_empty():
        body = body + makers.soft_extrude(mine, L.Dch - 0.5 + 0.01, T - 0.01, 0.6)
    return body


def front_panel(L, k, fr, trims):
    """A front wall panel lying on its inside, the trims raised on top: (wall, trims, dots, raised wall bits, door leaf)."""
    x0, x1 = panel_x(L, k)
    clip = rect(L.X[k] + P / 2 + 0.6, 2, L.X[k + 1] - P / 2 - 0.6, L.Hw - 1.5)       # (clear of the posts)
    wall = rect(x0, 0, x1, L.wall_top) - fr.holes()
    body = plate_soft(wall, T, soft=0.6)
    out = [body]
    for cs in trims:
        cs = cs ^ clip ^ wall.offset(-0.01)
        out.append(makers.soft_extrude(cs, TRIM + 0.01, T - 0.01, 0.6) if not cs.is_empty() else M())
    return out


def gable(L, theme):
    """A gable end: a wall that slides into the corner posts, its triangle sitting on their tops. Drawn in (y, z)."""
    ye0, ye1 = L.y_eave
    ya, yb = L.y_f + P / 2 - SLOT_D + 0.5, L.y_b - P / 2 + SLOT_D - 0.5
    apex = L.roof_z(L.y_mid)
    shape = makers.union(rect(ya, 0.3, yb, L.Hw + 0.01), poly([(ye0, L.Hw), (ye1, L.Hw), (L.y_mid, apex)]))
    trim = CS()
    rc = (apex - L.Hw) * 0.42
    if rc > 9:
        c = CS.circle(rc, 64).translate((L.y_mid, L.Hw + (apex - L.Hw) * 0.42))
        trim = c - c.offset(-4.0, ROUND)
        if theme == "snowy":
            trim = c - c.offset(-4.0, ROUND) + rect(L.y_mid - 1.5, c.bounds()[1], L.y_mid + 1.5, c.bounds()[3]) ^ c
    return shape, trim


def post(L, kind, height, top_slope=None, side_x=0.0):
    """A post drawn standing up at (0, 0) with slots towards the sides in `kind` ('x+', 'x-', 'y+', 'y-'). The slots
    towards y (for a gable end) are `side_x` off the middle, so they never meet the slot for the front or back wall."""
    sw = T + 2 * L.slide
    c = 1.5
    h = P / 2
    sq = poly([(-h + c, -h), (h - c, -h), (h, -h + c), (h, h - c), (h - c, h), (-h + c, h), (-h, h - c), (-h, -h + c)])
    if len([k for k in kind if k[0] == "y"]):             # a corner post: a wider flat on its outside corner, to lie on
        ox = -1 if "x+" in kind else 1
        oy = -1 if "y+" in kind else 1
        e = 3.2
        sq = sq - poly([(ox * h, oy * (h - e)), (ox * (h - e), oy * h), (ox * (h + 5), oy * (h + 5))])
    for s in kind:
        if s == "x+":
            sq = sq - rect(h - SLOT_D, -sw / 2, h + 1, sw / 2)
        if s == "x-":
            sq = sq - rect(-h - 1, -sw / 2, -h + SLOT_D, sw / 2)
        if s == "y+":
            sq = sq - rect(side_x - sw / 2, h - SLOT_D, side_x + sw / 2, h + 1)
        if s == "y-":
            sq = sq - rect(side_x - sw / 2, -h - 1, side_x + sw / 2, -h + SLOT_D)
    body = extrude(sq, height)
    if top_slope is not None:                         # a middle post's top follows the roof (drawn in local y, z)
        body = body ^ along_x(top_slope, -50, 100)
    return body


def wedge(L):
    """The floor behind the door, tipping the capsule forwards. Drawn in (y, z) from the front wall's inside."""
    depth = L.Dch - 0.8
    sec = poly([(0, 0), (depth, 0), (depth, L.wedge_b), (0, L.wedge_f)])
    return sec, L.bay - 1.0


def porch(L, fr):
    """The doormat: a tray with a lip round three sides, its floor as high as the wedge's front edge."""
    w = fr.door_w + 22.0
    dep = L.D * 1.5
    base = rect(-w / 2, 0, w / 2, dep).offset(4, ROUND) ^ rect(-w, 0, w, dep + 10)
    lip = (rect(-w / 2, 0, w / 2, dep).offset(4, ROUND) - rect(-w / 2 + 6, -10, w / 2 - 6, dep - 6).offset(3, ROUND)) ^ rect(-w, 0, w, dep + 10)
    slats = makers.union(*[rect(x - 1.5, 4, x + 1.5, dep - 10) for x in np.arange(-w / 2 + 12, w / 2 - 10, 8.0)])
    mat = plate_soft(base, L.wedge_f, soft=0.6) + makers.soft_extrude(lip, 9.0, L.wedge_f - 0.01, 2.5)
    return mat + makers.soft_extrude(slats, 0.8 + 0.01, L.wedge_f - 0.01, 0.3), w, dep


def wreath(L, fr, fit):
    """The wreath, the knob that turns the wheel, lying on its back: (leaves, bow and lights, berries)."""
    Rw = fr.Rw
    r_in = Rw * 0.52
    ring = _lobed_ring(Rw, r_in, 14, Rw * 0.2)
    disc = CS.circle(r_in + 3.0, 96)                     # the board behind, the knob's middle
    leaves = makers.soft_extrude(ring, 10.0, 0, 2.0) + makers.soft_extrude(disc, 5.0, 0, 1.2)
    inside = ring.offset(-2.6, ROUND)                    # (what stands on the leaves stays on their flat, not the rounded edge)
    star = poly([((r_in * 0.62 if i % 2 == 0 else r_in * 0.3) * math.cos(math.pi / 2 + i * math.pi / 5),
                  (r_in * 0.62 if i % 2 == 0 else r_in * 0.3) * math.sin(math.pi / 2 + i * math.pi / 5)) for i in range(10)])
    star = star.offset(1.2, ROUND)
    # the bow at the top (so: bow up = the pocket facing the last ramp)
    yb = (Rw + r_in) / 2 + 2
    loop = CS.circle(1.0, 48).scale((Rw * 0.2, Rw * 0.13))
    bow = makers.union(loop.rotate(-18).translate((-Rw * 0.18, yb + 1)), loop.rotate(18).translate((Rw * 0.18, yb + 1)),
                       CS.circle(Rw * 0.08, 32).translate((0, yb)),
                       poly([(-3, yb), (3, yb), (-2 + Rw * 0.16, yb - Rw * 0.3), (-7 + Rw * 0.16, yb - Rw * 0.3)]),
                       poly([(-3, yb), (3, yb), (7 - Rw * 0.16, yb - Rw * 0.3), (2 - Rw * 0.16, yb - Rw * 0.3)]))
    bows = makers.soft_extrude(bow ^ inside, 2.5, 9.99, 1.0) + makers.soft_extrude(star, 3.5 + 0.01, 4.99, 1.0)
    berries = []
    rm = (Rw + r_in) / 2
    for a in (210, 250, 290, 330):
        ar = math.radians(a)
        for dx, dy in ((0, 0), (5.5, 2.5), (1.5, 6)):
            berries.append(CS.circle(3.2, 24).translate((rm * math.cos(ar) + dx - 2, rm * math.sin(ar) + dy - 3)))
    berry = makers.soft_extrude((makers.union(*berries) - bow.offset(0.6, ROUND)) ^ inside, 2.2, 9.99, 1.0)
    sock = extrude(key_shape(fit), 7.0, -0.01)
    return leaves - sock, bows - sock, berry


def capsule_profile_cavity(L, outer_r_at, z_from, z_top_wall):
    """The hollow inside a capsule half: as wide as it can be with 1.6 mm walls, its roof no flatter than 45 degrees."""
    zs = np.linspace(z_from, z_top_wall, 200)
    g = np.array([max(0.0, outer_r_at(z) - 1.6) for z in zs])
    c = g.copy()
    c[-1] = 0.0                                       # (it closes to a point at the top)
    for i in range(len(zs) - 2, -1, -1):              # c(z) <= c(z + dz) + 0.95 dz : never overhanging past 45 degrees
        c[i] = min(c[i], c[i + 1] + 0.95 * (zs[i + 1] - zs[i]))
    return zs, c


def capsule_half(L, fit, number=None, font="Fredoka Bold"):
    """One half of a capsule standing on its rim as it prints: half a ball (the number, if any, inlaid flush in its round
    top, so it still rolls), a socket in its rim for the joining ring and a hollow inside. Returns (half, number inlay)."""
    R = L.R
    r1, Rc = ring_sizes(L)
    prof = [(0.0, 0.0)] + [(R * math.cos(t), R * math.sin(t)) for t in np.linspace(0, math.pi / 2, 64)[:-1]] + [(0.0, R)]
    half = M.revolve(CS([prof]), 96)
    g = fit
    sock = [(0.0, -1.0), (R - 1.6 + g, -1.0), (R - 1.6 + g, 0.0), (r1 + g, 3.0), (r1 + g, 6.0 + g), (0.0, 6.0 + g)]
    half = half - M.revolve(CS([sock]), 96)

    def outer(z):
        return math.sqrt(max(0.0, R * R - z * z)) if z < R - INLAY - 1.6 else 0.0
    zs, c = capsule_profile_cavity(L, outer, 6.0 + g, R - INLAY)
    inner = [(min(Rc, cc), z) for z, cc in zip(zs, c) if cc > 0.05]
    if inner:
        cav = [(0.0, 5.9 + g), (Rc, 5.9 + g)] + inner + [(0.0, inner[-1][1])]
        half = half - M.revolve(CS([cav]), 96)
    inlay = M()
    if number:
        from . import text2d
        t = text2d.text_shape(str(number), font, R * 0.42)
        if not t.is_empty():
            b = t.bounds()
            k = min(1.0, (R * 0.62) / max(1e-6, b[2] - b[0]))
            t = t.scale((k, k))
            b = t.bounds()
            t = t.translate((-(b[0] + b[2]) / 2, -(b[1] + b[3]) / 2))
            shell = M.sphere(R, 96) - M.sphere(R - INLAY, 96)          # (flush with the round top: it still rolls)
            inlay = extrude(t, R + 1, 0.0) ^ shell ^ M.cylinder(R + 1, R, R, 96)
            half = half - inlay
    return half, inlay


def ring_sizes(L):
    """The joining ring's push-fit band radius, and the hollow's radius."""
    r1 = L.R - 1.6 - 3 * 0.85
    return r1, r1 - 1.6


def capsule_ring(L):
    """The ring that joins the two halves, standing as it prints: a push-fit band at each end, widening to a ridge in
    the middle (40 degree slopes) that sits in both halves' sockets."""
    R = L.R
    r1, Rc = ring_sizes(L)
    prof = [(Rc, 0.0), (r1, 0.0), (r1, 3.0), (R - 1.6, 6.0), (r1, 9.0), (r1, 12.0), (Rc, 12.0)]
    return M.revolve(CS([prof]), 96)


def capsule_parts(L, fit, number, font="Fredoka Bold"):
    """A whole capsule put together, its middle at (0, 0, 0): [(slot, solid)] for the picture."""
    top, inlay = capsule_half(L, fit, number, font)
    bottom, _ = capsule_half(L, fit)
    ring = capsule_ring(L).translate((0, 0, -6.0))
    return [(SLOTS["capsules"], top), (SLOTS["numbers"], inlay), (SLOTS["capsules"], bottom.mirror((0, 0, 1))),
            (SLOTS["works"], ring)]


def axle(L):
    """The keyed axle lying on a flat side: from inside the wreath to the back wall's outside."""
    length = 6.5 + 1.0 + T + L.Dch + T - 0.5     # (0.5 short of the bottom of the wreath's socket)
    sec = key_shape()
    bar = extrude(sec, length)
    c = 0.8
    bar = bar - (extrude(CS.square((KEY * 2, KEY * 2), True), c) - extrude(sec.offset(-c, MITER), c + 0.01)) \
        - (extrude(CS.square((KEY * 2, KEY * 2), True), c).translate((0, 0, length - c)) - extrude(sec.offset(-c, MITER), c + 0.01, length - c - 0.005))
    return bar, length


# ----------------------------------------------------------------------------
# The tool
# ----------------------------------------------------------------------------
def advent_house(s, output, folder=None, bed=None):
    from . import calibrate, project
    made = Made()
    bed = tuple(bed) if bed else (256.0, 256.0, 256.0)
    fit = float(calibrate.current()["fit"])
    N = int(s["days"])
    D = float(s["capsule_mm"]) if N == 12 else 40.0          # (24 big capsules don't fit a house that prints on the bed)
    theme = s["theme"]
    L = layout_for(D, N)
    L.slide = max(0.25, fit + 0.1)                # each side of a panel in a post's slot
    if not L.fits():
        made.warnings.append(f"{N} capsules of {D / 10:g} cm don't fit a house that prints on this bed. Choose smaller "
                             "capsules or 12 days.")
    sign_text = str(s["text"]) if s["sign"] else ""
    fr = Front(L, theme, sign_text, s["font"])
    if s["sign"] and sign_text.strip() and fr.words.is_empty():
        made.warnings.append("There is no room for the name over the door. Use a shorter name, or untick the sign.")
    elif s["sign"] and not sign_text.strip():
        made.warnings.append("Type the name for the sign over the door, or untick the sign.")
    if not fr.words.is_empty() and getattr(fr, "letter_h", 99) < 8:
        made.notes.append(f"The name came out {fr.letter_h:.0f} mm tall to fit the sign: a shorter name prints bolder.")

    ribs = ramps_shape(L)
    trims, dots, raised, leaf = fr.trims()
    words = fr.words
    y_out = 2 * T + L.Dch
    items, shown = [], []

    def add(name, parts, qty=1, show=None):
        parts = [(sl, p) for sl, p in parts if p is not None and not p.is_empty()]
        items.append({"id": name, "solids": [p for _, p in parts], "qty": qty, "colored": parts})

    # walls
    for k in range(L.S):
        bp = back_panel(L, k, ribs)
        add(f"Back wall {k + 1}" if L.S > 1 else "Back wall", [(SLOTS["works"], bp)])
        shown.append((SLOTS["works"], front_place(bp, y_out), "Back wall"))
        body, t1, t2, t3, t4 = front_panel(L, k, fr, [trims, dots, raised, leaf])
        x0, x1 = panel_x(L, k)
        w_k = words ^ rect(L.X[k] + P / 2 + 0.6, 0, L.X[k + 1] - P / 2 - 0.6, L.Hw) if not words.is_empty() else CS()
        t5 = makers.soft_letters(w_k, 0.8 + 0.01, T + TRIM - 0.01) if not w_k.is_empty() else M()   # (on the sign board)
        parts = [(SLOTS["walls"], body), (SLOTS["trims"], t1), (SLOTS["bow"], t2), (SLOTS["walls"], t3), (SLOTS["wreath"], t4),
                 (SLOTS["numbers"], t5)]
        add(f"Front wall {k + 1}" if L.S > 1 else "Front wall", parts)
        for sl, p in parts:
            if not p.is_empty():
                shown.append((sl, front_place(p, T), "Front wall"))
    # the gable ends
    gs, gt = gable(L, theme)
    g_body = plate_soft(gs, T, soft=0.6)
    g_trim = makers.soft_extrude(gt, TRIM + 0.01, T - 0.01, 0.6) if not gt.is_empty() else M()
    add("Gable end", [(SLOTS["walls"], g_body.rotate((0, 0, 45))), (SLOTS["trims"], g_trim.rotate((0, 0, 45)))], qty=2)   # (corner to corner)
    for side in (0, 1):
        for sl, p in ((SLOTS["walls"], g_body), (SLOTS["trims"], g_trim)):
            if p.is_empty():
                continue
            # local (y, z, w) -> the end wall at x = X0 (w going out to the left) or X_S (w going out to the right)
            q = p.translate((0, 0, -T / 2)).rotate((90, 0, 90))       # (y, z, w) -> (w, y, z)
            q = q.mirror((1, 0, 0)).translate((L.X[0] - SIDE_OFF, 0, 0)) if side == 0 else q.translate((L.X[-1] + SIDE_OFF, 0, 0))
            shown.append((sl, q, "Gable end"))
    # posts
    ye0, ye1 = L.y_eave
    corner = {"FL": ("x+", "y+"), "FR": ("x-", "y+"), "BL": ("x+", "y-"), "BR": ("x-", "y-")}
    c_post = {}
    for key, kinds in corner.items():
        c_post[key] = post(L, kinds, L.Hw, side_x=-SIDE_OFF if key[1] == "L" else SIDE_OFF)
    for key, (x, y) in {"FL": (L.X[0], L.y_f), "FR": (L.X[-1], L.y_f), "BL": (L.X[0], L.y_b), "BR": (L.X[-1], L.y_b)}.items():
        shown.append((SLOTS["trims"], c_post[key].translate((x, y, 0)), "Corner post"))
    # each corner post lies on its outside corner, both slots facing up at 45 degrees (no overhangs past 45)
    turn = {"FL": 45, "FR": -45, "BL": 135, "BR": -135}
    add("Corner post A (front left, back right)", [(SLOTS["trims"], c_post["FL"].rotate((0, 0, turn["FL"])).rotate((90, 0, 0)))], qty=2)
    add("Corner post B (front right, back left)", [(SLOTS["trims"], c_post["FR"].rotate((0, 0, turn["FR"])).rotate((90, 0, 0)))], qty=2)
    if L.S > 1:
        for side, y in (("front", L.y_f), ("back", L.y_b)):
            prof = poly([(-P, 0), (P, 0), (P, L.roof_z(y + P)), (-P, L.roof_z(y - P))])     # (its top under the roof)
            mp = post(L, ("x+", "x-"), L.Hw + 40, top_slope=prof)
            add(f"Middle post ({side})", [(SLOTS["trims"], mp.rotate((0, 90, 0)))], qty=L.S - 1)
            for k in range(1, L.S):
                shown.append((SLOTS["trims"], mp.translate((L.X[k], y, 0)), "Middle post"))
    # the roof: two slopes, each in as many equal panels as the bed needs (the same parts front and back)
    th = T
    L0 = (L.y_mid - (ye0 - EAVE * math.cos(PITCH))) / math.cos(PITCH)
    sec = poly([(0, 0), (L0, 0), (L0 + th * math.tan(PITCH), th), (0, th)])
    r0, r1 = L.X[0] - P / 2 - 4, L.X[-1] + P / 2 + 4
    n_roof = math.ceil((r1 - r0) / ROOF_MAX)
    L.n_roof = n_roof
    for k in range(n_roof):
        xa = r0 + (r1 - r0) * k / n_roof
        xb = r0 + (r1 - r0) * (k + 1) / n_roof
        slab = along_x(sec, 0, xb - xa)                      # local: x along, y up the slope, z thickness
        sh = []                                              # rows of rounded shingle tabs, every other row shifted
        y = 2.0
        row = 0
        while y + 16 < L0 - 3:
            off = 17.5 if row % 2 else 0.0
            for i in range(-1, int((xb - xa) / 35) + 2):
                x = off + 35 * i
                tab = (rect(x + 1.5, y, x + 33.5, y + 16).offset(-6, ROUND).offset(6, ROUND) + rect(x + 1.5, y + 10, x + 33.5, y + 16))
                tab = tab ^ rect(2, 0, xb - xa - 2, L0 - 3)
                if tab.area() > 30:
                    sh.append(tab)
            y += 18.0
            row += 1
        shingles = makers.union_solids([makers.soft_extrude(band, 1.2 + 0.01, th - 0.01, 0.5) for band in sh]) if sh else M()
        roof_part = slab + shingles if not shingles.is_empty() else slab
        if k == 0:                                           # (all the roof panels are the same)
            add("Roof panel", [(SLOTS["roof"], roof_part)], qty=2 * n_roof)
        y_e0, z_e0 = ye0 - EAVE * math.cos(PITCH), L.Hw - EAVE * math.sin(PITCH)
        placed = roof_part.rotate((math.degrees(PITCH), 0, 0)).translate((xa, y_e0, z_e0))
        shown.append((SLOTS["roof"], placed, "Roof"))
        shown.append((SLOTS["roof"], placed.mirror((0, 1, 0)).translate((0, 2 * L.y_mid, 0)), "Roof"))
    # the works: wheel, axle, wreath, wedge, doormat
    wsh = wheel_shape(L, fit)
    wheel = extrude(wsh, L.TR)
    add("Wheel", [(SLOTS["works"], wheel)])
    shown.append((SLOTS["works"], back_place(wheel.translate((L.x_r, L.z0, 0)), T + 1.0), "Wheel"))
    ax, ax_len = axle(L)
    add("Axle", [(SLOTS["works"], ax.rotate((0, 90, 0)))])
    shown.append((SLOTS["works"], back_place(ax.translate((L.x_r, L.z0, 0)), -1.0 - 6.5), "Axle"))
    lv, bw, br = wreath(L, fr, fit)
    add("Wreath", [(SLOTS["wreath"], lv), (SLOTS["bow"], bw), (SLOTS["walls"], br)])
    for sl, p in ((SLOTS["wreath"], lv), (SLOTS["bow"], bw), (SLOTS["walls"], br)):
        shown.append((sl, front_place(p.translate((L.x_r, L.z0, 0)), -1.0), "Wreath"))
    wsec, wlen = wedge(L)
    wd = along_x(wsec, 0, wlen)
    add("Door wedge", [(SLOTS["works"], wd)])
    shown.append((SLOTS["works"], wd.translate((L.x_bay0 + 0.5, T + 0.4, 0)), "Door wedge"))
    pc, pw, pdep = porch(L, fr)
    add("Doormat", [(SLOTS["trims"], pc)])
    shown.append((SLOTS["trims"], pc.mirror((0, 1, 0)).translate((fr.door_x, MAT_Y, 0)), "Doormat"))
    # capsules: two halves joined by a ring; the plain halves are all alike, each top has its own number
    font = "Fredoka Bold"
    plain, _ = capsule_half(L, fit)
    add("Capsule bottom", [(SLOTS["capsules"], plain)], qty=N)
    add("Capsule ring", [(SLOTS["works"], capsule_ring(L))], qty=N)
    tops = []
    for n in range(1, N + 1):
        up, inl = capsule_half(L, fit, n, font)
        tops.append((up, inl))
        add(f"Capsule top {n}", [(SLOTS["capsules"], up), (SLOTS["numbers"], inl)])
    if s["show_capsules"]:
        spots = [(fr.door_x, MAT_Y - pdep * 0.45, L.wedge_f + 0.8 + L.R, "porch")]   # (on the slats)
        pk = (L.x_r + L.d * math.cos(TH_IN), L.z0 + L.d * math.sin(TH_IN))
        spots.append((pk[0], L.y_mid, pk[1], "pocket"))
        queue = [p for _, sp in L.rows for p in sp]
        for x, z in queue[:N - 2]:
            spots.append((x, L.y_mid, z, "queue"))
        ring = capsule_ring(L).translate((0, 0, -6.0))
        for n, (x, y, z, where) in enumerate(spots[:N]):
            up, inl = tops[n]
            ball = [(SLOTS["capsules"], up), (SLOTS["numbers"], inl), (SLOTS["capsules"], plain.mirror((0, 0, 1))),
                    (SLOTS["works"], ring)]
            for sl, p in ball:
                if p.is_empty():
                    continue
                q = p.rotate((90, 0, 0)).translate((x, y, z))     # (its number facing the front)
                shown.append((sl, q, f"capsule {n + 1} {SHOWN}"))

    packed = project.pack(items, bed)
    made.plates = []
    for k, plate in enumerate(packed):
        objs = [{"name": c["name"], "parts": [(slot, sol, c["name"]) for slot, sol in c["colored"]]} for c in plate["colored"]]
        made.plates.append({"id": f"plate{k + 1}", "title": f"Plate {k + 1}", "objects": objs})
    made.solids = [part for pl in made.plates for o in pl["objects"] for part in o["parts"]]
    made.preview = shown
    made.view = 1.0
    made.layout = L
    made.front = fr
    if any(p.get("too_big") for p in packed):
        made.warnings.append(f"Something is bigger than your printer's {bed[0]:g} x {bed[1]:g} mm bed.")

    width = L.X[-1] + P
    made.notes.append(f"A {width / 10:.0f} cm wide, {(L.roof_z(L.y_mid) + T) / 10:.0f} cm tall house for {N} capsules of "
                      f"{D / 10:g} cm, {L.S} wall panel{'s' if L.S > 1 else ''} long. It is only {(ye1 - ye0) / 10:.0f} cm deep, "
                      "so it stands on a shelf.")
    made.notes.append("How it works: turn the wreath one whole turn (either way) and one capsule rolls out of the door onto "
                      "the doormat. Inside, a wheel with one pocket takes a capsule from the last ramp and lets it go half a "
                      "turn later; its rim holds the next one back.")
    made.notes.append("Putting it together: stand the four corner posts" + (" and the middle posts" if L.S > 1 else "") +
                      ", slide the back walls (ramps facing in) and the gable ends down into their slots, push the axle "
                      "through the back wall, slide the wheel onto it (the axle only fits one way), put the wedge on the "
                      "floor behind the door and slide the front walls down. Push the wreath onto the axle with the bow at "
                      "the top.")
    made.notes.append("Filling it: with the bow at the top, lift the roof off and drop the capsules in at the top ramp in "
                      "order, 1 first: each one rolls down to wait its turn. Put the roof back.")
    made.notes.append("Printing: everything lies flat as it comes, no supports. Walls, posts and roof with 3 walls and 15% infill. "
                      f"The panels have {L.slide:.2f} mm of play a side in the posts and the capsule halves push together "
                      f"with {fit:.2f} mm (both from your printer's push fit). Print one capsule and the wheel first and try "
                      "them in the housing before printing the rest.")
    made.notes.append("Capsules: the number is inlaid flush in the top (its own colour for the last layers). Lightly sand "
                      "the seam if a capsule doesn't roll smoothly. Each capsule is a top, a bottom and a ring that pushes into both. "
                      f"Small gifts only: the hollow is about {2 * ring_sizes(L)[1]:.0f} mm across.")
    made.notes.append(f"Size check: the capsules are {D:g} mm balls; small parts and capsules are for grown-ups to fill and "
                      "open with young children.")
    return made


def _join():
    makers.TEMPLATES["advent_house"] = {
        "title": "Capsule advent house", "group": GROUP, "outputs": ["3d"], "build": advent_house,
        "about": "A flat-pack Christmas cottage that holds 12 or 24 numbered ball capsules. Turn the wreath once and one "
                 "capsule rolls out of the front door onto the doormat. Windows show the capsules waiting inside, a name "
                 "goes over the door, and every part prints flat with no supports.",
        "fields": [CHOICE("theme", "The house", "christmas", THEMES),
                   CHOICE("days", "How many days", "12", DAYS),
                   when(CHOICE("capsule_mm", "Capsule size", "50", SIZES), days=["12"]),
                   CHECK("sign", "A name over the door", True),
                   when(TEXT("The Millers", "Name"), sign=[True]),
                   when(FONT("Lilita One"), sign=[True]),
                   CHECK("show_capsules", "Show the capsules inside (in the picture)", True)]}


_join()
