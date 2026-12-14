"""Play cash register (Post 48, Build list 59): a Pretend shop piece, in the shop's themes and colours.

  base      an open-fronted box printed standing, candy stripes inlaid down its sides, four pins on its corners. With the
            pop-open drawer it also holds a springy loop at the back (pushes the drawer out) and a long springy latch
            arm down the right side whose tooth drops into a notch in the drawer (both stand on the bed through slots in
            the floor, so they bend freely and print with no supports)
  drawer    slides in between the base's corner posts; round coin wells, one for each value with the value set into the
            floor, and a tray behind them for the play card. A big scoop to pull it by and the theme's picture on the front
  deck      a flat plate over the base (its edge shows as a band, scalloped along the front like the shop's awning). Low
            ridges on top hold the key mat up and little posts under each key stop it going too far
  key mat   every key on four thin springy arms (printed flat, they bend and spring back): 0-9, +, C and a tall TOTAL key
  cover     the keyboard's lid, printed upside down: square holes the keys come up through, a slot the card goes in, and
            a socket for the screen. It hides the springy arms
  plunger   (pop-open drawer) a little rod under the TOTAL key: pressing TOTAL pushes it down; its slope pushes the
            latch arm aside and the springy loop pushes the drawer open
  screen    a little screen on a stand with your number set into it (both sides), under a striped scalloped awning
  card      a play card that stands in the slot, and play coins with their value raised on one side and the theme's
            picture on the other (our own designs: no real money)

Every part prints flat or standing, with no supports, in four colours (the theme's body, accent, light and dark colours
from ChatGPT's brief: research/cash-register-art-direction.md). Fits come from your push fit and never scale.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import manifold3d
import numpy as np

from . import makers
from .makers import CHECK, CHOICE, F, extrude, when

M = manifold3d.Manifold
CS = manifold3d.CrossSection
ROUND = manifold3d.JoinType.Round
GROUP = "Dollhouses and toys"

# the four colours (filament slots) and which of the theme's palette colours they are (ChatGPT's brief)
BODY, ACCENT, LIGHT, DARK = 1, 2, 3, 4
COLOURS = {"christmas": (2, 5, 7, 6), "summer": (3, 5, 2, 6), "safari": (1, 3, 7, 6)}
MOTIF = {"christmas": "snowflake", "summer": "sun", "safari": "paw"}

# sizes (mm), never scaled
W, D = 210.0, 170.0          # the register's footprint
WALL, FLOOR = 3.0, 2.4       # the base's walls and floor
HB = 48.0                    # the base's height (the deck plate sits on it)
DP = 5.0                     # the deck plate's thickness (its edge is the accent band)
CH = 15.0                    # the room down each side between the drawer and the base's wall (corner posts, latch)
PF = 5.0                     # the drawer's front panel
DW = 2.0                     # the drawer's walls and floor
SLIDE = 0.25                 # added to the push fit for parts that slide (the drawer, the keys, the plunger)
PITCH, CAP, ARMS = 32.0, 22.0, 4.0     # key pitch, key cap, room round each cap for its springy arms
ARM_T, ARM_W, ARM_SLOT = 1.0, 1.6, 1.0  # the arms: thickness (they bend this way), width, and the slot beside them
MAT_T = 4.0                  # the key mat's frame
TRAVEL = 2.5                 # how far a key goes down
T_TOTAL = 4.0                # how far the TOTAL key goes down (it moves the latch)
HEAD = 2.5                   # the plunger's head
RIDGE = T_TOTAL + HEAD + 0.3  # the ridges on the deck plate that hold the key mat up
CT = 3.0                     # the cover's top
COVER_H = RIDGE + MAT_T + 0.2 + CT
CAP_UP = 6.0                 # how far the keys stand above the cover
PIN_D, PIN_UP = 6.0, 5.0     # the corner pins, and how far they go into the cover
BZ_POP, BZ_PULL = 24.0, 16.0  # the room behind a closed drawer (the springy loop lives here)
POP = 10.0                   # how far the loop pushes the drawer out
LEAF_T = 1.6                 # the latch arm
CARD = (54.0, 86.0, 3.0)     # the play card
SIZES = {"big": ("Big coins (38 mm, bigger than the small-parts size check)", 38.0),
         "medium": ("Medium coins (34 mm, only just bigger than the small-parts size check)", 34.0),
         "small": ("Small coins (27 mm, like real coins: they fit the small-parts size check)", 27.0)}
VALUES = (1, 2, 5, 10)
DRAWERS = {"pop": "Pops open when you press TOTAL (a springy latch)", "pull": "Pulls open by hand"}
FONT = "Fredoka Bold"


def _themes():
    from . import pretend_shop
    return pretend_shop._themes()


def palette(theme_id):
    """The four colours' hex, filament 1 first, and their names."""
    th = _themes()[theme_id]
    idx = COLOURS.get(theme_id, (1, 5, 7, 6))
    return [th["palette"][i - 1]["hex"] for i in idx], [th["palette"][i - 1]["name"] for i in idx]


# ----------------------------------------------------------------------------
# Little helpers
# ----------------------------------------------------------------------------
def rect(x0, y0, x1, y1):
    return CS.square((x1 - x0, y1 - y0)).translate((x0, y0))


def rrect(x0, y0, x1, y1, r):
    return makers.rounded_rect(x1 - x0, y1 - y0, r).translate(((x0 + x1) / 2, (y0 + y1) / 2))


def prism(cs, z0, z1):
    return extrude(cs, z1 - z0, z0)


def slab(cs, h, soft=1.0, chamfer=0.6):
    """A flat shape `h` tall standing on the bed: a small 45 degree chamfer at the bottom, rounded over at the top."""
    k = 3
    base = makers.union_solids([extrude(cs.offset(-(chamfer - chamfer * i / k), ROUND), chamfer / k + 0.01, chamfer * i / k)
                                for i in range(k)])
    return base + makers.soft_extrude(cs, h - chamfer, chamfer, soft)


def on_face(cs, depth, matrix):
    """A flat shape `depth` deep, turned onto a face by a 3 x 4 matrix (a proper turn, never a mirror)."""
    return extrude(cs, depth).transform(np.array(matrix, float))


def side_x(cs_yz, x0, depth):
    """A shape drawn in (y, z) set `depth` into x from x0 (x0 .. x0 + depth)."""
    return on_face(cs_yz, depth, [[0, 0, 1, x0], [1, 0, 0, 0], [0, 1, 0, 0]])


def front_y(cs_xz, y0, depth):
    """A shape drawn in (x, z) as seen from the front, set `depth` into y from y0 (y0 .. y0 + depth)."""
    return on_face(cs_xz.mirror((1.0, 0.0)), depth, [[-1, 0, 0, 0], [0, 0, 1, y0], [0, 1, 0, 0]])


def xz_prism(cs_xz, y0, y1):
    """A shape drawn in (x, z) stretched along y from y0 to y1."""
    return on_face(cs_xz.mirror((1.0, 0.0)), y1 - y0, [[-1, 0, 0, 0], [0, 0, 1, y0], [0, 1, 0, 0]])


def scallops(x0, x1, y, r, down=True):
    """A row of round scallops along a line (hanging below it, or standing above it)."""
    n = max(2, int(round((x1 - x0) / (2 * r))))
    r = (x1 - x0) / (2 * n)
    out = makers.union(*[CS.circle(r, 40).translate((x0 + r + 2 * r * k, y)) for k in range(n)])
    return out ^ (rect(x0, y - r - 0.01, x1, y + 0.01) if down else rect(x0, y - 0.01, x1, y + r + 0.01))


def words(text, mm, font=FONT):
    from . import text2d
    cs = text2d.text_shape(str(text), font, mm)
    return CS() if cs.is_empty() else makers.centred(makers.sturdy(cs, 0.9))


def fit_in(cs, w, h):
    """Made smaller (never bigger) to fit a w x h box."""
    if cs.is_empty():
        return cs
    sw, sh = makers.size_of(cs)
    k = min(1.0, w / max(sw, 1e-6), h / max(sh, 1e-6))
    return cs.scale((k, k))


def motif(kind, size):
    from . import dough_kit
    return makers.centred(dough_kit.motif(kind, size))


# ----------------------------------------------------------------------------
# Where things go (everything in mm; x across, y from the front (0) to the back (D), z up from the table)
# ----------------------------------------------------------------------------
class Layout:
    def __init__(self, fit, pop, coin_d):
        self.fit = fit
        self.slide = fit + SLIDE
        self.pop = pop
        self.x_wi = W / 2 - WALL                     # the base's walls, inside
        self.x_do = self.x_wi - CH                   # the drawer's sides, outside
        self.bz = BZ_POP if pop else BZ_PULL
        self.ld = D - WALL - self.bz                 # the closed drawer's back
        self.z_dp = HB + DP                          # the deck plate's top
        self.z_mat = self.z_dp + RIDGE               # the key mat's bottom
        self.z_cover = self.z_dp + COVER_H           # the cover's top
        # the posts in the base's corners (and the pins on them)
        self.post_x = (self.x_do + self.slide, self.x_wi)
        self.front_post = (0.0, 12.0)
        self.back_post = (D - WALL - 14.0, D - WALL)
        px = (self.post_x[0] + self.post_x[1]) / 2
        self.pins = [(sx * px, y) for sx in (-1, 1) for y in (6.0, D - WALL - 7.0)]
        # the keys: (label, x, y, half width, half depth)
        x3 = self.x_wi - 1.0 - 2.5 - (CAP / 2 + ARMS)   # the right column, its mat's border just inside the cover
        xs = [x3 - PITCH * (3 - c) for c in range(4)]
        y0 = 14.0 + 2.5 + CAP / 2 + ARMS
        ys = [y0 + PITCH * r for r in range(4)]          # row 0 at the front
        h = CAP / 2
        self.keys = [("7", xs[0], ys[3], h, h), ("8", xs[1], ys[3], h, h), ("9", xs[2], ys[3], h, h), ("C", xs[3], ys[3], h, h),
                     ("4", xs[0], ys[2], h, h), ("5", xs[1], ys[2], h, h), ("6", xs[2], ys[2], h, h), ("-", xs[3], ys[2], h, h),
                     ("1", xs[0], ys[1], h, h), ("2", xs[1], ys[1], h, h), ("3", xs[2], ys[1], h, h),
                     ("0", (xs[0] + xs[1]) / 2, ys[0], h + PITCH / 2, h), ("+", xs[2], ys[0], h, h),
                     ("TOTAL", xs[3], (ys[0] + ys[1]) / 2, h, h + PITCH / 2)]
        self.mat_box = (xs[0] - h - ARMS - 2.5, ys[0] - h - ARMS - 2.5, xs[3] + h + ARMS + 2.5, ys[3] + h + ARMS + 2.5)
        # the latch (pop-open drawer): the arm down the right side, its tooth, and the plunger above its tip
        self.xl = self.x_do + 1.0                    # the arm's inner face
        self.ltop = HB - 4.0                         # its top edge
        self.yp = ys[1]                              # the plunger, under the TOTAL key
        self.p_x0 = self.xl - 0.3                    # the plunger's rod, across
        self.p_x1 = self.xl + 5.7
        self.tooth_y = (self.yp - 4.0, self.yp + 4.0)
        self.tooth_z = (HB - 16.0, HB - 9.0)
        self.tooth_out = 1.0 + 1.8                   # how far the tooth reaches in (1.8 mm into the drawer's side)
        self.leaf_y0 = self.yp - 8.0                 # the arm's free end
        # the coins and the wells
        self.coin_d = coin_d
        self.well_r = coin_d / 2 + 1.5
        # the card slot, the screen's socket (on the cover's top, left of the keys)
        left = -self.x_wi
        mid = (left + self.mat_box[0]) / 2
        self.card_at = (mid, 44.0)
        self.screen_at = (mid + 16.0, D - WALL - 17.0)
        self.motif_at = (mid, 96.0)


# ----------------------------------------------------------------------------
# The parts, each made the way up it prints
# ----------------------------------------------------------------------------
def base(L):
    """The base standing as it prints. Returns [(slot, solid, name)]."""
    outline = rrect(-W / 2, 0, W / 2, D, 8.0)
    inner = rect(-L.x_wi, -20.0, L.x_wi, D - WALL)
    floor = slab(outline, FLOOR, soft=0.0)
    walls = makers.soft_extrude(outline - inner, HB - FLOOR + 0.01, FLOOR - 0.01, 1.2)
    posts = []
    for sx in (-1, 1):
        for y0, y1 in (L.front_post, L.back_post):
            cs = rrect(L.post_x[0], y0, L.post_x[1] + 2.0, y1, 1.5)
            if sx < 0:
                cs = cs.mirror((1.0, 0.0))
            posts.append(makers.soft_extrude(cs ^ outline, HB - FLOOR + 0.01, FLOOR - 0.01, 1.0))
    body = floor + walls + makers.union_solids(posts)
    for x, y in L.pins:                                   # pins, their tips eased in
        body = body + M.cylinder(DP + PIN_UP - 1.0, PIN_D / 2, PIN_D / 2, 40).translate((x, y, HB - 0.01)) \
            + M.cylinder(1.0, PIN_D / 2, PIN_D / 2 - 0.8, 40).translate((x, y, HB + DP + PIN_UP - 1.0 - 0.02))
    # candy stripes inlaid down both sides and across the back
    pills = makers.union(*[rrect(y - 5.0, 7.0, y + 5.0, HB - 7.0, 5.0)
                           for y in np.arange(18.0, D - 12.0, 22.0)])
    back = makers.union(*[rrect(x - 5.0, 7.0, x + 5.0, HB - 7.0, 5.0) for x in np.arange(-88.0, 89.0, 22.0)])
    stripes = side_x(pills, W / 2 - 1.0, 1.0) + side_x(pills, -W / 2, 1.0) + front_y(back, D - 1.0, 1.0)
    return [(BODY, body - stripes, "base"), (LIGHT, stripes ^ body, "stripes")]


def springs(L):
    """The springy loop at the back and the latch arm down the right side. They stand on the bed through slots in the
    floor and join the base only at their ends, so they bend freely. Returns (loop, arm with its tooth, the slots)."""
    # the loop: half an ellipse from the back wall, its middle POP mm in front of where the closed drawer's back is
    a, b = 30.0, L.bz + POP
    yb = D - WALL + 0.5
    th = np.linspace(0.0, math.pi, 90)
    outer = [(a * math.cos(t), yb - b * math.sin(t)) for t in th]
    inner = [((a - 1.0) * math.cos(t), yb - (b - 1.0) * math.sin(t)) for t in th[::-1]]
    band = makers.poly(outer + inner)
    loop = prism(band, 0.0, 12.0)
    loop_slot = (band.offset(1.0, ROUND) ^ rect(-60, 0, 60, D - WALL - 0.01))
    # the latch arm: from the right back post forward, its tooth reaching into the drawer's side
    y_anchor = L.back_post[0] + 0.01
    arm = prism(rect(L.xl, L.leaf_y0, L.xl + LEAF_T, y_anchor + 1.0), 0.0, L.ltop)
    t0, t1 = L.tooth_y
    out = L.tooth_out
    zt0, zt1 = L.tooth_z
    plan = makers.poly([(L.xl + 0.01, t0), (L.xl - out, t0 + out), (L.xl - out, t1), (L.xl + 0.01, t1)])
    side = makers.poly([(L.xl + 0.01, zt0 - out), (L.xl + 0.01, zt1), (L.xl - out, zt1), (L.xl - out, zt0)])
    tooth = prism(plan, zt0 - out, zt1) ^ xz_prism(side, t0 - 1.0, t1 + 1.0)
    arm_slot = rect(L.xl - 1.0, L.leaf_y0 - 1.0, L.xl + LEAF_T + 1.0, y_anchor)
    return loop, arm + tooth, loop_slot + arm_slot


def drawer(L, theme_id):
    """The drawer standing on its floor as it prints (y as when closed; z from its floor). [(slot, solid, name)]"""
    hd = HB - 0.8 - FLOOR                                  # the box
    hp = HB - 0.5 - FLOOR                                  # the front panel
    box_cs = rrect(-L.x_do, -0.01, L.x_do, L.ld, 3.0)
    box = slab(box_cs, hd, soft=0.8) - prism(box_cs.offset(-DW, ROUND), DW, hd + 1)
    panel_cs = rrect(-W / 2, -PF, W / 2, 0.0, 2.0)
    body = box + slab(panel_cs, hp, soft=1.5)
    # a big scoop to pull it by, from the top of the panel
    scoop = rrect(-22.5, hp - 14.0, 22.5, hp + 10.0, 7.0)
    body = body - xz_prism(scoop, -PF - 1, DW + 0.5)
    # coin wells (round walls), one per value, the value set into the floor inside each
    n = len(VALUES)
    ro = L.well_r + 1.6
    span = 2 * L.x_do - 2 * DW
    pitch = min(2 * ro + 2.0, span / n)
    xs = [(-(n - 1) / 2 + k) * pitch for k in range(n)]
    yc = ro + 0.6
    rings = makers.union(*[CS.circle(ro, 96).translate((x, yc)) - CS.circle(L.well_r, 96).translate((x, yc)) for x in xs])
    rings = rings ^ box_cs.offset(-0.5, ROUND)
    body = body + makers.soft_extrude(rings, 11.0, DW - 0.01, 0.6)
    yd = 2 * ro + 2.0                                      # a low wall between the coins and the tray behind
    body = body + makers.soft_extrude(rect(-L.x_do + 1, yd, L.x_do - 1, yd + 1.6), 14.0, DW - 0.01, 0.6)
    numbers = makers.union(*[fit_in(words(v, L.coin_d * 0.38), L.well_r * 1.3, L.coin_d * 0.4).translate((x, yc))
                             for x, v in zip(xs, VALUES)])
    num = prism(numbers, DW - 0.8, DW)
    # the notch the latch's tooth drops into (right side, from the top)
    if L.pop:
        t0, t1 = L.tooth_y
        nz = L.tooth_z[0] - L.tooth_out - 1.0 - FLOOR
        body = body - prism(rect(L.x_do - DW - 1.0, t0 - 1.5, L.x_do + 1.0, t1 + 0.3), nz, hd + 1)
    # the theme's picture on the front
    pic = fit_in(motif(MOTIF.get(theme_id, "star"), 24.0), 24.0, 23.0).translate((0.0, 14.0))
    inlay = front_y(pic, -PF, 1.0)
    return [(ACCENT, body - num - inlay, "drawer"), (LIGHT, num, "values"), (LIGHT, inlay, "picture")]


def deck(L):
    """The deck plate as it prints (z from its bottom). [(slot, solid, name)]"""
    outline = rrect(-W / 2, 0, W / 2, D, 8.0) + scallops(-W / 2 + 9.0, W / 2 - 9.0, 0.5, 7.0)
    plate = slab(outline, DP, soft=1.2)
    g = L.fit
    for x, y in L.pins:
        plate = plate - M.cylinder(DP + 2, PIN_D / 2 + g, PIN_D / 2 + g, 40).translate((x, y, -1))
    # ridges under the key mat's frame, posts under the keys (they stop them going too far)
    frame = mat_frame_cs(L)
    ridges = frame.offset(-0.3, ROUND)
    stops = CS()
    for label, x, y, hx, hy in L.keys:
        if label == "TOTAL" and L.pop:
            continue
        stops = stops + rrect(x - hx + 3, y - hy + 3, x + hx - 3, y + hy - 3, 2.0)
    if L.pop:
        hole = rect(L.p_x0 - L.slide, L.yp - 3 - L.slide, L.p_x1 + L.slide, L.yp + 3 + L.slide)
        plate = plate - prism(hole, -1, DP + 1)
        ridges = ridges - head_cs(L).offset(0.8, ROUND)
    plate = plate + makers.soft_extrude(ridges, RIDGE + 0.01, DP - 0.01, 0.4)
    plate = plate + makers.soft_extrude(stops, RIDGE - TRAVEL + 0.01, DP - 0.01, 0.6)
    return [(ACCENT, plate, "deck plate")]


def head_cs(L):
    """The plunger's head (under the TOTAL key), in plan."""
    xc = (L.p_x0 + L.p_x1) / 2
    return rect(xc - 6.0, L.yp - 3.0, xc + 6.0, L.yp + 3.0)


def key_open(x, y, hx, hy):
    return rrect(x - hx - ARMS, y - hy - ARMS, x + hx + ARMS, y + hy + ARMS, 1.5)


def mat_frame_cs(L):
    box = rrect(*L.mat_box, 4.0)
    for _, x, y, hx, hy in L.keys:
        box = box - key_open(x, y, hx, hy)
    return box


def arms(x, y, a, b):
    """Four springy arms round a key cap (half sizes a, b), pinwheel fashion: each runs along one side from the frame
    at one corner to the cap near the next corner, in the slot between them."""
    out = CS()
    s = ARMS
    for k, (ha, hp) in enumerate(((a, b), (b, a), (a, b), (b, a))):
        strip = rect(-ha - s - 0.5, -hp - ARM_SLOT - ARM_W, ha, -hp - ARM_SLOT)
        joint = rect(ha - 3.0, -hp - ARM_SLOT - ARM_W, ha, -hp + 0.5)
        out = out + (strip + joint).rotate(90.0 * k)
    return out.translate((x, y))


def key_mat(L, theme_id):
    """The key mat as it prints: the frame and the arms on the bed, the caps standing up. [(slot, solid, name)]"""
    frame = prism(mat_frame_cs(L), 0.0, MAT_T)
    springy = CS()
    caps_light, caps_accent, digits = [], [], []
    cap_h = (L.z_cover + CAP_UP) - L.z_mat
    for label, x, y, hx, hy in L.keys:
        springy = springy + arms(x, y, hx, hy)
        cs = rrect(x - hx, y - hy, x + hx, y + hy, 3.0)
        cap = makers.soft_extrude(cs, cap_h, 0.0, 1.6)
        (caps_accent if label == "TOTAL" else caps_light).append(cap)
        if label == "TOTAL":
            txt = fit_in(words("TOTAL", 7.5).rotate(90.0), 2 * hx - 7, 2 * hy - 10)
        else:
            txt = fit_in(words(label, 11.0), 2 * hx - 8, 2 * hy - 8)
        digits.append(makers.soft_extrude(txt.translate((x, y)), 1.0, cap_h - 0.01, 0.3))
    mat = frame + prism(springy, 0.0, ARM_T) + makers.union_solids(caps_light)
    return [(LIGHT, mat, "key mat"), (ACCENT, makers.union_solids(caps_accent), "TOTAL key"),
            (DARK, makers.union_solids(digits), "key numbers")]


def cover(L, theme_id):
    """The cover upside down as it prints: its top on the bed. Drawn in plan as seen from above, then turned over."""
    g = L.fit
    outline = rrect(-W / 2, 0, W / 2, D, 8.0)
    holes = makers.union(*[rrect(x - hx - L.slide, y - hy - L.slide, x + hx + L.slide, y + hy + L.slide, 3.0)
                           for _, x, y, hx, hy in L.keys])
    cx, cy = L.card_at
    cw, ct = CARD[0] + 2 * (g + 0.3), CARD[2] + 2 * (g + 0.25)
    card_slot = rect(cx - cw / 2, cy - ct / 2, cx + cw / 2, cy + ct / 2)
    sx, sy = L.screen_at
    tab = screen_tab(L)
    screen_slot = rect(sx - tab[0] / 2 - g, sy - tab[1] / 2 - g, sx + tab[0] / 2 + g, sy + tab[1] / 2 + g)
    inner_h = COVER_H - CT
    walls = outline - outline.offset(-3.0, ROUND)
    bosses = CS()
    for x, y in L.pins:                                   # a block round each pin's socket, out to the corner
        kx, ky = math.copysign(W / 2, x), (0.0 if y < D / 2 else D)
        bosses = bosses + rect(min(x - 5.5, kx), min(y - 5.5, ky), max(x + 5.5, kx), max(y + 5.5, ky))
    bosses = bosses ^ outline.offset(-1.0, ROUND)
    pockets = (card_slot.offset(1.6, ROUND) - card_slot) + (screen_slot.offset(1.6, ROUND) - screen_slot)
    top = slab(outline, CT + 0.01, soft=0.0, chamfer=1.2)
    body = top + prism(walls + bosses + pockets, CT, COVER_H)
    body = body - prism(holes + card_slot + screen_slot, -1, CT + 1)
    for x, y in L.pins:
        body = body - M.cylinder(PIN_UP + 0.5, PIN_D / 2 + g, PIN_D / 2 + g, 40).translate((x, y, COVER_H - PIN_UP - 0.5))
    # inlaid in its top: a frame round the card slot and the theme's picture (light)
    frame = rrect(cx - cw / 2 - 6, cy - 7, cx + cw / 2 + 6, cy + 7, 5.0) - rrect(cx - cw / 2 - 3.5, cy - 4.5, cx + cw / 2 + 3.5, cy + 4.5, 3.0)
    pic = fit_in(motif(MOTIF.get(theme_id, "star"), 30.0), 34.0, 30.0).translate(L.motif_at)
    inlay = prism((frame + pic), 0.0, 0.8)
    return [(BODY, body - inlay, "cover"), (LIGHT, inlay ^ body, "cover pictures")]   # (turned over by the caller)


def screen_tab(L):
    return 30.0, 6.0


def screen(L, text):
    """The screen panel lying flat as it prints, front face down. Drawn in (u, v) as seen from the front: u across, v up
    from the cover's top. [(slot, solid, name)] in (u, v, thickness) coordinates, u mirrored for the bed."""
    T = 6.0
    tw = screen_tab(L)[0]
    tab = rect(-tw / 2, -(COVER_H - 0.3), tw / 2, 0.5)
    neck = makers.poly([(-19, 0), (19, 0), (12, 20), (-12, 20)])
    body = rrect(-50, 18, 50, 66, 7.0)
    awning_top = makers.poly([(-54, 64)] + [(u, 74 + 4 * math.cos(u / 54 * math.pi / 2)) for u in np.linspace(54, -54, 30)] + [(54, 64)])
    awning = awning_top + scallops(-54, 54, 64.5, 12.0)
    outline = (neck + body + awning).offset(1.0, ROUND).offset(-1.0, ROUND) + tab
    panel = makers.soft_extrude(outline, T, 0.0, 1.0)
    # stripes across the awning, in the light colour (through the panel)
    n = 7
    bands = makers.union(*[rect(-54 + (2 * k + 1) * 108 / (2 * n + 1), 55, -54 + (2 * k + 2) * 108 / (2 * n + 1), 100) for k in range(n)])
    aw_region = (awning ^ outline)
    stripes = prism(bands ^ aw_region, -1, T + 1) ^ panel
    # the screen: a dark window inlaid in both faces, the number in it in the light colour
    win = rrect(-42, 24, 42, 57, 5.0)
    num = fit_in(words(text, 20.0), 76, 26).translate((0, 40.5)) if str(text).strip() else CS()
    # (drawn as seen from the front; the back's number is drawn mirrored so it reads right from behind)
    front_win = prism(win, -0.01, 0.8)
    back_win = prism(win, T - 0.8, T + 0.01)
    front_num = prism(num, -0.02, 0.8) if not num.is_empty() else M()
    back_num = prism(num.mirror((1.0, 0.0)), T - 0.8, T + 0.02) if not num.is_empty() else M()
    digits = (front_num + back_num) ^ panel
    window = ((front_win + back_win) ^ panel) - digits
    return [(ACCENT, panel - stripes - window - digits, "screen"), (LIGHT, stripes - window - digits, "awning stripes"),
            (DARK, window, "screen window"), (LIGHT, digits, "screen number")]


def plunger(L):
    """The plunger lying on its side as it prints: drawn in (x, z) as it stands, 6 mm thick."""
    z_head = L.z_dp + T_TOTAL
    xc = (L.p_x0 + L.p_x1) / 2
    head = rect(xc - 6.0, z_head, xc + 6.0, z_head + HEAD)
    zb = L.ltop                                           # the slope's lowest point, at the rod's inner side
    rod = makers.poly([(L.p_x0, zb), (L.p_x1, zb + (L.p_x1 - L.p_x0)), (L.p_x1, z_head + 0.01), (L.p_x0, z_head + 0.01)])
    return (head + rod)


def coin(value, d, theme_id):
    """A play coin lying flat: the value raised on top with a raised rim, the theme's picture set into its underside."""
    t = 3.0
    disc = slab(CS.circle(d / 2, 96), t, soft=0.8, chamfer=0.5)
    ring = CS.circle(d / 2 - 1.2, 96) - CS.circle(d / 2 - 3.4, 96)
    rim = makers.soft_extrude(ring, 0.8, t - 0.01, 0.4)
    num = fit_in(words(value, d * 0.42), d * 0.6, d * 0.5)
    raised = makers.soft_extrude(num, 1.0, t - 0.01, 0.4)
    pic = prism(fit_in(motif(MOTIF.get(theme_id, "star"), d * 0.55), d * 0.55, d * 0.55).mirror((1.0, 0.0)), -0.01, 0.6)
    return [(LIGHT, disc - pic, "coin"), (ACCENT, rim + raised, "coin value"), (ACCENT, pic ^ disc, "coin picture")]


def card(theme_id):
    """The play card lying flat: a chip and the theme's picture raised on its face."""
    w, h, t = CARD
    body = slab(rrect(-w / 2, -h / 2, w / 2, h / 2, 5.0), t, soft=0.6, chamfer=0.4)
    # (the bottom 20 mm goes into the slot, so it is kept plain)
    stripe = rrect(-w / 2 + 6, h / 2 - 12, w / 2 - 6, h / 2 - 6, 1.5)
    chip = rrect(-w / 2 + 8, h / 2 - 29, -w / 2 + 22, h / 2 - 18, 2.0)
    chip_lines = rect(-w / 2 + 8, h / 2 - 24.2, -w / 2 + 22, h / 2 - 22.8) + rect(-w / 2 + 14.3, h / 2 - 29, -w / 2 + 15.7, h / 2 - 18)
    pic = fit_in(motif(MOTIF.get(theme_id, "star"), 24.0), 24.0, 24.0).translate((8.0, -6.0))
    raised = [(ACCENT, makers.soft_extrude(chip - chip_lines, 0.8, t - 0.01, 0.3), "card chip"),
              (DARK, makers.soft_extrude(pic + stripe, 0.8, t - 0.01, 0.3), "card picture")]
    return [(LIGHT, body, "card")] + raised


# ----------------------------------------------------------------------------
# Putting it together
# ----------------------------------------------------------------------------
def build_parts(s, fit):
    """Every part as it prints, and where it goes. Returns (L, {name: (parts, to_use: function solid -> solid, qty)})."""
    theme_id = s["theme"]
    pop = s["drawer"] == "pop"
    coin_d = SIZES.get(s["coin_size"], SIZES["big"])[1]
    L = Layout(fit, pop, coin_d)
    out = {}
    # base (with the springs, if any)
    b = base(L)
    if pop:
        loop, arm, slots = springs(L)
        b = [(sl, (sol - prism(slots, -1, FLOOR + 0.5)) + (loop + arm if sl == BODY else M()), n) for sl, sol, n in b]
    out["Base"] = (b, lambda m: m, 1)
    out["Drawer"] = (drawer(L, theme_id), lambda m: m.translate((0, 0, FLOOR)), 1)
    out["Deck plate"] = (deck(L), lambda m: m.translate((0, 0, HB)), 1)
    out["Key mat"] = (key_mat(L, theme_id), lambda m: m.translate((0, 0, L.z_mat)), 1)
    # the cover: drawn in plan coordinates with its top at z = 0; it prints that way up and is turned over to use
    cv = cover(L, theme_id)
    flip = np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0]], float)          # half a turn about x (y -> -y, z -> -z)
    # (it prints as the drawing mirrored front to back; half a turn about x then gives the drawing with its top up)
    out["Cover"] = ([(sl, sol.mirror((0.0, 1.0, 0.0)), n) for sl, sol, n in cv],
                    lambda m, z=L.z_cover: m.transform(flip).translate((0, 0, z)), 1)
    if pop:
        pl = plunger(L)
        y0 = L.yp - 3.0
        # lying on its side: (x, z) drawn flat, 6 mm thick; standing: z_use = y_print, y_use = y0 + thickness
        lying = extrude(pl, 6.0)
        to_use = np.array([[1, 0, 0, 0], [0, 0, -1, y0 + 6.0], [0, 1, 0, 0]], float)     # (x, y, z) -> (x, y0 + 6 - z, y)
        out["Plunger"] = ([(ACCENT, lying, "plunger")], lambda m, t=to_use: m.transform(t), 1)
    if s["screen"]:
        sc = screen(L, s["screen_text"])
        sx, sy = L.screen_at
        # lying flat, front face down (the drawing mirrored for the bed), then stood up behind the keys
        stand = np.array([[-1, 0, 0, sx], [0, 0, 1, sy - 3.0], [0, 1, 0, L.z_cover]], float)   # (u, v, w) -> (sx - u, sy - 3 + w, z + v)
        laid = [(sl, sol.mirror((1.0, 0.0, 0.0)), n) for sl, sol, n in sc]
        out["Screen"] = (laid, lambda m, t=stand: m.transform(t), 1)
    if s["card"]:
        cx, cy = L.card_at
        stand = np.array([[1, 0, 0, cx], [0, 0, -1, cy + CARD[2] / 2], [0, 1, 0, L.z_dp + CARD[1] / 2]], float)
        out["Play card"] = (card(theme_id), lambda m, t=stand: m.transform(t), 1)
    n = int(s["coins"])
    for k, v in enumerate(VALUES):
        qty = len([j for j in range(n) if j % len(VALUES) == k])
        if qty:
            out[f"Coin {v}"] = (coin(v, coin_d, theme_id), None, qty)
    return L, out


def cash_register(s, output, folder=None, bed=None):
    from . import calibrate, checks, project, repair
    made = makers.Made()
    bed = tuple(bed) if bed else (256.0, 256.0, 256.0)
    fit = float(calibrate.current()["fit"])
    themes = _themes()
    theme_id = s["theme"] if s["theme"] in themes else next(iter(themes))
    s = dict(s, theme=theme_id)
    L, parts = build_parts(s, fit)

    items = []
    for name, (pp, _, qty) in parts.items():
        pp = [(sl, sol, n) for sl, sol, n in pp if not sol.is_empty()]
        lo = min(sol.bounding_box()[2] for _, sol, _ in pp)
        pp = [(sl, sol.translate((0, 0, -lo)), n) for sl, sol, n in pp]
        items.append({"id": name, "solids": [M.batch_boolean([p[1] for p in pp], manifold3d.OpType.Add)], "qty": qty,
                      "colored": [(p[0], p[1]) for p in pp]})
        parts[name] = (pp, parts[name][1], qty)
    packed = project.pack(items, bed)
    made.plates = []
    for k, pl in enumerate(packed):
        objs = [{"name": c["name"], "parts": [(slot, sol, c["name"]) for slot, sol in c["colored"]]} for c in pl["colored"]]
        made.plates.append({"id": f"plate{k + 1}", "title": f"Plate {k + 1}", "objects": objs})
    made.solids = [part for pl in made.plates for o in pl["objects"] for part in o["parts"]]
    if len(made.plates) == 1:
        made.plates = None

    # the picture: put together, the drawer pulled out with coins in their wells, the card in its slot, coins in front
    shown = []
    for name, (pp, to_use, qty) in parts.items():
        if to_use is None:
            continue
        for sl, sol, n in pp:
            m = to_use(sol)
            if name == "Drawer":
                m = m.translate((0, -OPEN, 0))
            shown.append((sl, m, name))
    coin_parts = [(v, parts[f"Coin {v}"][0]) for v in VALUES if f"Coin {v}" in parts]
    if coin_parts:
        n = len(VALUES)
        ro = L.well_r + 1.6
        pitch = min(2 * ro + 2.0, (2 * L.x_do - 2 * DW) / n)
        for k, (v, cp) in enumerate(coin_parts):
            x = (-(n - 1) / 2 + VALUES.index(v)) * pitch
            for j in range(2):                                    # two in the well
                for sl, sol, nm in cp:
                    shown.append((sl, sol.translate((x, ro + 0.6 - OPEN, FLOOR + DW + j * 4.2)), nm))
            for sl, sol, nm in cp:                                # and one on the table in front
                shown.append((sl, sol.translate((-60 + 42 * k, -OPEN - 40.0, 0.0)), nm))
    made.preview = shown
    made.view = 0.62
    made.palette, names = palette(theme_id)

    # the small-parts size check for the coins (the plunger's is in the notes)
    if coin_parts:
        c = M.batch_boolean([p[1] for p in coin_parts[0][1]], manifold3d.OpType.Add)
        r = checks.fits_cylinder(repair.from_manifold(c)[0])
        if r["fits"]:
            made.warnings.append(f"The {L.coin_d:g} mm coins are small enough to fit the small-parts cylinder ({checks.SMALL_ACROSS:g} mm "
                                 "across), the size used to judge choking hazards for children under 3. Choose big coins for little "
                                 "ones. (A size check only, not a safety test.)")
        elif r["nearly"]:
            made.notes.append(f"The {L.coin_d:g} mm coins only just miss the small-parts size check ({checks.SMALL_ACROSS:g} mm "
                              "across): big coins leave more room. (A size check only, not a safety test.)")
        else:
            made.notes.append(f"The {L.coin_d:g} mm coins are bigger than the small-parts size check ({checks.SMALL_ACROSS:g} mm "
                              "across). (A size check only, not a safety test.)")
    th = themes[theme_id]
    made.notes.append(f"A {th['name']} play cash register to go with the Pretend shop: number keys that press down and spring "
                      "back, a drawer with a well for each coin, " + ("that pops open when you press TOTAL, " if L.pop else "")
                      + ("a card slot with a play card, " if s["card"] else "") + ("a little screen, " if s["screen"] else "")
                      + f"and {int(s['coins'])} play coin{'s' if int(s['coins']) != 1 else ''} ({L.coin_d:g} mm). "
                      f"It is {W:g} x {D:g} mm.")
    made.notes.append("Colours: " + "; ".join(f"filament {k + 1} {nm}" for k, nm in enumerate(names)) + ". Four colours in all.")
    made.notes.append("How it prints, no supports: the base and the drawer standing up, the deck plate and the key mat flat, "
                      "the cover upside down (its top on the bed), the screen, card and coins flat"
                      + (", the plunger on its side." if L.pop else "."))
    made.notes.append("The keys spring back on thin arms printed into the key mat: print the key mat in PETG if you can (it "
                      "springs back for longer); PLA works for gentle hands. Little posts under each key stop it going too far.")
    made.notes.append("To put it together: slide the drawer in. "
                      + ("Drop the plunger, head up, into the square hole in the deck plate's right side (its slope faces the "
                         "middle). " if L.pop else "")
                      + "Put the deck plate on the base's four pins, lay the key mat on its ridges, and press the cover down over "
                      "the pins so the keys come up through their holes. "
                      + ("Push the screen's tab into the socket at the back. " if s["screen"] else "")
                      + f"The pins are your {fit:g} mm push fit, so it holds without glue (a dab of glue makes it permanent).")
    if L.pop:
        made.notes.append("The drawer: push it shut until it clicks. Press TOTAL and the plunger pushes the latch arm aside, so the "
                          f"springy loop at the back pushes the drawer about {POP:g} mm open; pull it the rest of the way. This "
                          "latch hasn't been test-printed yet: if it sticks, rub the tooth smooth, or choose \"Pulls open by hand\".")
        made.notes.append("The plunger is small and loose inside the register: it fits the small-parts size check, so this is for "
                          "children 3 and up with a grown-up. (A size check only, not a safety test.)")
    made.notes.append("Play money only: our own coins and card, nothing like real money.")
    if any(p.get("too_big") for p in packed):
        made.warnings.append(f"Something is bigger than your printer's {bed[0]:g} x {bed[1]:g} mm bed.")
    return made


OPEN = 70.0          # how far the drawer is pulled out in the picture


def _join():
    themes = _themes()
    makers.TEMPLATES["cash_register"] = {
        "title": "Play cash register", "group": GROUP, "outputs": ["3d"], "build": cash_register,
        "about": "A chunky play till for the Pretend shop: number keys that press down and spring back, a drawer that pops "
                 "open when you press TOTAL, coin wells for play coins, a card slot with a play card and a little screen "
                 "under a striped awning. Every part prints with no supports, in four colours.",
        "fields": [F("theme", "Theme", "choice", next(iter(themes)), options={k: t["name"] for k, t in themes.items()}),
                   CHOICE("drawer", "The drawer", "pop", DRAWERS),
                   F("coins", "Play coins", "number", 8, min=0, max=16, step=1),
                   CHOICE("coin_size", "Coin size", "big", {k: v[0] for k, v in SIZES.items()}),
                   CHECK("card", "A card slot and a play card", True),
                   CHECK("screen", "A little screen", True),
                   when(F("screen_text", "The number on the screen", "text", "5.00"), screen=[True])]}


_join()
