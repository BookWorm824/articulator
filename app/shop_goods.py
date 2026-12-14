"""The maker library: Shop goods (an ice-cream pretend-play set for children, given as a gift).

Dome scoops (plain, with a wavy drip and sprinkles, or characters with faces), waffle cones, a cone stand, flat lollies on
separate sticks, play coins in two values and bendy scoop tongs, in a theme (Christmas, Summer, Safari) whose palette and
characters ChatGPT wrote (research/shop-goods-art-direction.json -> shop_themes.json). From the owner's mood board
(research/ideas-from-reels.md, Post 35 and Build list 45).

Everything prints with no supports: scoops on their flat bottoms (the ball is cut where its sides lean 27 degrees, under the
45 degree limit), faces flush or as low bumps, ears and antlers as upright plates; cones rim-down; the stand upside down;
lollies, sticks, coins and tongs flat. Optional magnet pockets are sealed inside (the print pauses so you drop them in).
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
CUT = 0.45                     # the ball is cut flat this far (x its radius) below its middle: sides lean 27 degrees at the base
MAGNET_D, MAGNET_DEEP, SKIN = 6.4, 2.3, 0.6     # pockets for 6 x 2 mm magnets, sealed under 0.6 mm


def _themes():
    return {t["id"]: t for t in json.loads(Path(__file__).with_name("shop_themes.json").read_text(encoding="utf-8"))["themes"]}


# ---------------------------------------------------------------------------------------------------------------- helpers
def _aim(m, d):
    """Turn a solid built along +z so +z points along the unit vector d."""
    d = np.asarray(d, float) / np.linalg.norm(d)
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(z, d)
    s, c = np.linalg.norm(v), float(np.dot(z, d))
    if s < 1e-9:
        return m if c > 0 else m.rotate((180, 0, 0))
    k = v / s
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    R = np.eye(3) + s * K + (1 - c) * K @ K
    return m.transform(np.hstack([R, np.zeros((3, 1))]))


class Dome:
    """A scoop: a ball of radius r cut flat underneath, standing on z = 0."""

    def __init__(self, D):
        self.r = D / 2
        self.zc = CUT * self.r
        self.h = self.zc + self.r
        self.solid = M.sphere(self.r, 120).translate((0, 0, self.zc)) ^ M.cube((4 * self.r, 4 * self.r, self.h + 1)).translate(
            (-2 * self.r, -2 * self.r, 0))

    def point(self, frac_h, around=0.0):
        """The point on the surface at `frac_h` of the height, `around` degrees from straight in front (front is -y);
        returns (point, outward normal)."""
        z = max(0.0, min(self.h, frac_h * self.h))
        phi = math.asin(max(-1.0, min(1.0, (z - self.zc) / self.r)))
        a = math.radians(around)
        n = np.array([math.sin(a) * math.cos(phi), -math.cos(a) * math.cos(phi), math.sin(phi)])
        return np.array([0.0, 0.0, self.zc]) + n * self.r, n

    def patch(self, frac_h, around, d, depth=1.2):
        """A flush round patch of the surface (an eye, a cheek), `d` mm across, `depth` deep."""
        p, n = self.point(frac_h, around)
        cyl = _aim(M.cylinder(depth + 2.0, d / 2, d / 2, 40).translate((0, 0, -depth)), n).translate(tuple(p))
        return self.solid ^ cyl

    def bump(self, frac_h, around, w, h, raise_=1.2):
        """A low raised bump (a nose), `w` x `h` mm, standing `raise_` mm proud: a flattened ball sunk well into the surface,
        so its edge meets the dome gently and nothing hangs in the air."""
        p, n = self.point(frac_h, around)
        depth = 2.0 * raise_                                  # how far its middle sits below the surface
        egg = M.sphere(1.0, 48).scale((w / 2 * 1.25, h / 2 * 1.25, raise_ + depth))
        egg = _aim(egg.translate((0, 0, -depth)), n).translate(tuple(p))
        return egg - self.solid

    def above(self, frac_h, amp=0.0, waves=0):
        """The part of the dome above a line `frac_h` of the way up (wavy if `waves`): a cap, a drip, a hat."""
        return self.solid ^ _wavy_slab(self.r * 1.08, frac_h * self.h, self.h + 1.0, amp, waves, above=True)

    def below(self, frac_h, amp=0.0, waves=0):
        return self.solid ^ _wavy_slab(self.r * 1.08, frac_h * self.h, -1.0, amp, waves, above=False)


def _wavy_slab(R, z0, z_end, amp, waves, above=True, n=180):
    """A round slab from a wavy edge at height z0 (+- amp, `waves` times round) to the flat height z_end."""
    ang = np.linspace(0.0, 2 * math.pi, n, endpoint=False)
    zw = z0 + amp * np.cos(waves * ang) if waves else np.full(n, float(z0))
    ring_w = np.column_stack([R * np.cos(ang), R * np.sin(ang), zw])
    ring_f = np.column_stack([R * np.cos(ang), R * np.sin(ang), np.full(n, z_end)])
    verts = np.vstack([ring_w, ring_f, [[0.0, 0.0, z0]], [[0.0, 0.0, z_end]]])
    cw, cf = 2 * n, 2 * n + 1
    tris = []
    for i in range(n):
        j = (i + 1) % n
        tris += [[i, j, n + j], [i, n + j, n + i]]          # the side
        tris.append([cw, j, i])                              # the wavy face
        tris.append([cf, n + i, n + j])                      # the flat face
    tris = np.array(tris, dtype=np.uint32)
    if not above:                                            # (the slab below runs downwards: turn every face inside out)
        tris = tris[:, ::-1]
    m = M(manifold3d.Mesh(vert_properties=verts.astype(np.float32), tri_verts=tris))
    if m.is_empty() or m.volume() < 0:
        m = M(manifold3d.Mesh(vert_properties=verts.astype(np.float32), tri_verts=tris[:, ::-1].copy()))
    return m


def _plate(profile, thick):
    """An upright plate: a drawing in the (across, up) plane, `thick` mm deep front to back, centred."""
    return profile.extrude(thick).translate((0, 0, -thick / 2)).rotate((90, 0, 0))


def _capsule2(a, b, r):
    """A flat line with round ends, from a to b, `r` mm half-width."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    L = float(np.linalg.norm(d))
    if L < 1e-6:
        return CS.circle(r, 24).translate(tuple(a))
    ang = math.degrees(math.atan2(d[1], d[0]))
    body = CS.square((L, 2 * r)).translate((0, -r)).rotate(ang).translate(tuple(a))
    return body + CS.circle(r, 24).translate(tuple(a)) + CS.circle(r, 24).translate(tuple(b))


# ---------------------------------------------------------------------------------------------------------------- pieces
def scoop(D, flavour_slot, kind, ch=None, magnets=False, sprinkle_slot=7, accent_slot=5, seed=1):
    """One scoop: [(slot, solid, name)], standing on its flat bottom. kind: plain | drip | character."""
    dome = Dome(D)
    body = dome.solid
    parts = []

    def take(slot, sol, name):
        nonlocal body
        if sol is None or sol.is_empty():
            return
        body = body - sol
        parts.append((slot, sol, name))

    if kind == "drip":
        take(accent_slot, dome.above(0.62, 0.07 * dome.h, 7), "drip")
        rng = np.random.default_rng(seed)
        drip_top = []
        for _ in range(16):                                   # sprinkles on the drip, lying on the surface
            frac, a = rng.uniform(0.74, 0.96), rng.uniform(0, 360)
            p, n = dome.point(frac, a)
            t = np.cross(n, [0.0, 0.0, 1.0])
            if np.linalg.norm(t) < 1e-6:
                t = np.array([1.0, 0.0, 0.0])
            t = t / np.linalg.norm(t)
            spin = rng.uniform(0, math.pi)
            t = t * math.cos(spin) + np.cross(n, t) * math.sin(spin)
            a0, a1 = p + n * 0.05 - t * 1.6, p + n * 0.05 + t * 1.6
            caps = M.hull(M.batch_boolean([M.sphere(0.8, 16).translate(tuple(a0)), M.sphere(0.8, 16).translate(tuple(a1))],
                                          manifold3d.OpType.Add))
            drip_top.append(caps)
        spr = M.batch_boolean(drip_top, manifold3d.OpType.Add) - dome.solid
        parts.append((sprinkle_slot, spr, "sprinkles"))
    elif kind == "character" and ch:
        e = ch.get("eyes")
        if ch.get("cap"):
            cap = ch["cap"]
            take(cap["slot"], dome.above(cap["from"], 0.03 * dome.h, 8), "hat")
        if ch.get("band"):
            b = ch["band"]
            take(b["slot"], dome.below(b["to"], 0.05 * dome.h if b.get("scallops") else 0.0, b.get("scallops", 0)), "band")
        if ch.get("muzzle"):
            m = ch["muzzle"]
            take(m["slot"], dome.patch(0.5, 0, m["d"] * D, 1.0), "muzzle")
        if ch.get("side_ears"):
            for a in (-70, 70):
                take(ch["side_ears"]["slot"], dome.patch(0.5, a, 0.36 * D, 1.0), "ear")
        if ch.get("trunk"):
            t = ch["trunk"]
            strip = M.batch_boolean([dome.patch(f, 0, 0.13 * D, 1.0) for f in np.linspace(0.52, 0.2, 7)], manifold3d.OpType.Add)
            take(t["slot"], strip, "trunk")
        if e:
            for side in (-1, 1):
                ang = side * math.degrees(math.asin(min(0.9, e["spacing"] / 2 / math.cos(math.asin((e["height"] * dome.h - dome.zc) / dome.r)))))
                take(e["slot"], dome.patch(e["height"], ang, e["d"] * D), "eye")
        if ch.get("cheeks") and e:
            for side in (-1, 1):
                take(ch["cheeks"]["slot"], dome.patch(e["height"] - 0.14, side * 40, 0.1 * D, 0.8), "cheek")
        if ch.get("seeds"):
            for k in range(int(ch["seeds"]["n"])):
                a = -150 + k * (300 / max(1, ch["seeds"]["n"] - 1))
                if abs(a) < 45:
                    continue
                take(ch["seeds"]["slot"], dome.patch(0.42 + 0.12 * (k % 2), a, 0.06 * D, 0.8), "seed")
        if ch.get("nose"):
            nz = ch["nose"]
            frac = (e["height"] - 0.14) if e else 0.45
            parts.append((nz["slot"], dome.bump(frac, 0, nz["w"] * D, nz["h"] * D, 1.8), "nose"))
        if ch.get("cap") and ch["cap"].get("pom"):
            rp = 0.07 * D
            pom = M.sphere(rp, 32).translate((0, 0, dome.h - 0.5)) - dome.solid
            parts.append((ch["cap"]["pom"], pom, "bobble"))
        if ch.get("ears"):                                    # rounded ears standing on top, as upright plates
            w = ch["ears"]["w"] * D
            for side in (-1, 1):
                x = side * 0.36 * dome.r
                ztop = dome.zc + math.sqrt(max(0.0, dome.r ** 2 - x ** 2))
                prof = CS.circle(w / 2, 40).translate((0, w * 0.15)) ^ CS.square((w, w)).translate((-w / 2, -w * 0.2))
                ear = _plate(prof, 4.0).translate((x, -dome.r * 0.1, ztop - 2.0))
                parts.append((ch["ears"]["slot"], ear - dome.solid, "ear"))
        if ch.get("antlers"):                                 # chunky three-prong antlers standing on top
            for side in (-1, 1):
                x0 = side * 0.18 * dome.r
                base = (x0, 0.0)
                tip = (x0 + side * 13.0, 22.0)
                prong2 = (x0 + side * 8.5, 18.0)
                prof = (_capsule2(base, tip, 2.4) + _capsule2((x0 + side * 1.5, 7.0), (x0 - side * 3.5, 15.0), 2.1)
                        + _capsule2(prong2, (x0 + side * 6.0, 26.0), 2.0))
                pb = prof.bounds()
                ztop = dome.zc + math.sqrt(max(0.0, dome.r ** 2 - x0 ** 2))
                ant = _plate(prof.translate((0, -pb[1])), 4.0).translate((0, 0.0, ztop - 3.0))
                parts.append((ch["antlers"]["slot"], ant - dome.solid, "antler"))
    parts.insert(0, (flavour_slot, body, "scoop"))
    out = [(sl, _clean(sol), n) for sl, sol, n in parts if not sol.is_empty()]
    if magnets:                                               # a sealed pocket in the base (cut last, after the tidying)
        sl, sol, n = out[0]
        out[0] = (sl, sol - M.cylinder(MAGNET_DEEP, MAGNET_D / 2, MAGNET_D / 2, 40).translate((0, 0, SKIN)), n)
    return out


def _clean(sol):
    """Drop slivers with no volume that the cutting leaves behind."""
    bits = [b for b in sol.decompose() if b.volume() > 0.05]
    return M.compose(bits) if len(bits) > 1 else (bits[0] if bits else sol)


def cone(D, magnets=False):
    """A waffle cone, as it prints: rim down, tip up. Returns (solid, height)."""
    r_rim = 0.44 * D
    band, H = 8.0, 1.4 * D
    r1, r2 = r_rim - 0.8, 3.5
    rim = M.cylinder(band, r_rim, r_rim, 96)
    body = M.cylinder(H - band, r1, r2, 96).translate((0, 0, band - 0.01))
    solid = rim + body
    # the waffle: two sets of thin ribs spiralling opposite ways, following the cone in to its tip
    n, twist = 16, 100.0
    span = H - band - 8.0
    s_top = (r1 + (r2 - r1) * span / (H - band)) / r1
    bars = CS([[(r1 - 0.9 + dx, -0.9 + dy) for dx, dy in ((0, 0), (1.8, 0), (1.8, 1.8), (0, 1.8))]])   # (0.9 proud, inside the rim)
    ring = bars
    for k in range(1, n):
        ring = ring + bars.rotate(360.0 * k / n)
    ribs = M.batch_boolean([ring.extrude(span, 48, twist, (s_top, s_top)), ring.extrude(span, 48, -twist, (s_top, s_top))],
                           manifold3d.OpType.Add).translate((0, 0, band - 0.6))
    solid = solid + (ribs ^ M.cylinder(span + 2, r1 + 1.2, r2 + 1.2, 96).translate((0, 0, band)))
    if magnets:
        solid = solid - M.cylinder(MAGNET_DEEP, MAGNET_D / 2, MAGNET_D / 2, 40).translate((0, 0, SKIN))
    return solid, H


def cone_radius_at(D, from_tip):
    """How wide the cone is (radius) `from_tip` mm up from its tip."""
    r1, r2, band, H = 0.44 * D - 0.8, 3.5, 8.0, 1.4 * D
    t = max(0.0, min(1.0, from_tip / (H - band)))
    return r2 + (r1 - r2) * t


def cone_stand(D, n, fit, depth=None):
    """A bar the cones stand in, as it prints: upside down (top on the bed, legs up). Returns (solid, hole z from the tip)."""
    sink = depth or 0.6 * D                               # how far the cone's tip goes down through the bar
    r_hole = cone_radius_at(D, sink) + fit + 0.2
    pitch = 2 * 0.44 * D + 8.0
    L, W, T = n * pitch + 10.0, 0.88 * D + 16.0, 11.0
    leg_h = sink + 6.0
    top = CS.square((L, W), True)
    top = top.offset(-6.0, ROUND).offset(6.0, ROUND, circular_segments=32)
    from . import makers
    bar = makers.soft_extrude(top, T, 0.0, 1.2)
    holes = [M.cylinder(T + 2, r_hole, r_hole, 64).translate((-L / 2 + 5 + pitch * (k + 0.5), 0, -1)) for k in range(n)]
    bar = bar - M.batch_boolean(holes, manifold3d.OpType.Add)
    legs = []
    for side in (-1, 1):
        leg = CS.square((10.0, W - 4.0), True).offset(-2.0, ROUND).offset(2.0, ROUND, circular_segments=24)
        leg = CS.square((10.0, W - 8.0), True).offset(-2.0, ROUND).offset(2.0, ROUND, circular_segments=24)   # (in from the rounded edge)
        legs.append(makers.soft_extrude(leg, leg_h, T - 0.01, 1.0).translate((side * (L / 2 - 7.0), 0, 0)))
    return bar + M.batch_boolean(legs, manifold3d.OpType.Add), sink, pitch, leg_h + T


def lolly(shape, size, body_slot, line_slot, fit, thick=6.0):
    """A flat lolly with a raised piped line round its edge and a pocket underneath for its stick. [(slot, solid, name)]."""
    from . import makers
    cs = makers.centred(shape)
    k = size / max(makers.size_of(cs))
    cs = cs.scale((k, k))
    d = 1.0
    while len(cs.decompose()) > 1 and d < size * 0.3:     # a shape in pieces (a paw's toes) is joined into one lolly
        cs = cs.offset(d, ROUND, 2.0, 32).offset(-d, ROUND, 2.0, 32)
        d *= 1.5
    body = makers.soft_extrude(cs, thick, 0.0, 1.2)
    line = cs.offset(-4.0, ROUND)
    pipe = (line.offset(1.1, ROUND) - line.offset(-1.1, ROUND)) if not line.is_empty() else CS()
    parts = []
    if not pipe.is_empty():
        parts.append((line_slot, makers.soft_extrude(pipe, 1.0 + 0.01, thick - 0.01, 0.5), "piping"))
    # the stick's pocket: up from the bottom edge, in the middle of the thickness
    b = cs.bounds()
    sw, st = 6.0 + 2 * fit, 3.0 + 2 * fit
    pocket = M.cube((sw, 18.0 + 1.0, st)).translate((-sw / 2, b[1] - 1.0, (thick - st) / 2))
    body = body - pocket
    parts.insert(0, (body_slot, body, "lolly"))
    return parts


def stick():
    from . import makers
    return makers.soft_extrude(makers.rounded_rect(80.0, 6.0, 2.9), 3.0, 0.0, 0.8)


def coin(value, D, body_slot, rim_slot, num_slot, font="Fredoka Bold"):
    from . import makers, text2d
    t = 2.6
    disc = makers.soft_extrude(CS.circle(D / 2, 96), t, 0.0, 0.8)
    ring = CS.circle(D / 2 - 1.0, 96) - CS.circle(D / 2 - 3.4, 96)
    parts = [(body_slot, disc, "coin"), (rim_slot, makers.soft_extrude(ring, 0.9, t - 0.01, 0.4), "coin rim")]
    num = text2d.text_shape(str(value), font, D * 0.42)
    if not num.is_empty():
        parts.append((num_slot, makers.soft_extrude(makers.centred(num), 1.0, t - 0.01, 0.4), "value"))
    return parts


def tongs(open_w=64.0, length=120.0, thick=7.0):
    """Bendy scoop tongs, flat: a springy loop at the top and two arms with round cups that hold a scoop."""
    from . import makers
    w = 7.0
    R = 13.0
    loop = CS.circle(R + w / 2, 64) - CS.circle(R - w / 2, 64)
    loop = loop - CS.square((2 * R + w, R + w)).translate((-(R + w / 2), -(R + w)))
    arms = CS()
    tip_x = open_w / 2
    for side in (-1, 1):
        arms = arms + _capsule2((side * R, 0.0), (side * tip_x, -length), w / 2)
        pad = CS.circle(13.0, 48).translate((side * (tip_x - 6.0), -length - 8.0))           # a round paddle at each end
        arms = arms + pad
    shape = (loop + arms).offset(-0.8, ROUND).offset(0.8, ROUND, circular_segments=24)
    return makers.soft_extrude(shape, thick, 0.0, 1.5)


def lolly_shape(kind):
    """A lolly's outline (an existing picture, or a snowman made of two balls and a hat)."""
    from . import dough_kit
    if kind == "snowman":
        return (CS.circle(0.30, 64).translate((0, -0.18)) + CS.circle(0.22, 64).translate((0, 0.25))
                + CS.square((0.30, 0.06), True).translate((0, 0.45)) + CS.square((0.18, 0.16), True).translate((0, 0.55)))
    return dough_kit.motif(kind, 1.0)


# ---------------------------------------------------------------------------------------------------------------- the maker
def shop_goods(s, output, folder=None, bed=None):
    from . import calibrate, makers, project
    made = makers.Made()
    themes = _themes()
    theme = themes.get(s["theme"]) or next(iter(themes.values()))
    bed = bed or (256.0, 256.0, 256.0)
    fit = float(calibrate.current()["fit"])
    D = float(s["scoop_d"])
    magnets = bool(s["magnets"])
    items, shown = [], []

    def item(name, parts, qty=1):
        items.append({"id": name, "solids": [M.batch_boolean([p[1] for p in parts], manifold3d.OpType.Add)], "qty": qty,
                      "colored": [(p[0], p[1]) for p in parts]})

    def show(parts, at):
        for slot, sol, name in parts:
            shown.append((slot, sol.translate(at), name))

    n_sc, n_cones = int(s["scoops"]), int(s["cones"])
    kinds = []
    chars = theme["characters"] if s["characters"] else []
    for k in range(n_sc):
        if k < len(chars):
            kinds.append(("character", chars[k]))
        else:
            kinds.append(("drip" if s["drips"] else "plain", None))
    scoops = []
    own = [s.get("scoop_model_1"), s.get("scoop_model_2")] if s.get("characters_from") == "models" and s["characters"] else []
    for k, (kind, ch) in enumerate(kinds):
        if kind == "character" and k < len(own) and own[k]:   # your own character scoop, from a picture and Tripo or Meshy
            from . import finishing
            try:
                body = finishing.model_piece(own[k], folder, D, 1.1 * D)
            except Exception as e:                            # noqa: BLE001 - a model that can't be used is said plainly
                made.warnings.append(str(e))
                return made
            if magnets:
                body = body - M.cylinder(MAGNET_DEEP, MAGNET_D / 2, MAGNET_D / 2, 40).translate((0, 0, SKIN))
            parts = [(1 + (k % 3), body, "scoop")]
            name = f"Your character scoop {k + 1}"
        else:
            if kind == "character" and own:                   # (more characters than models: the rest are drips)
                kind, ch = ("drip" if s["drips"] else "plain"), None
            flavour = ch["dome"] if ch else 1 + (k % 3)
            parts = scoop(D, flavour, kind, ch, magnets, seed=k + 1)
            name = ch["name"] + " scoop" if ch else f"Scoop {k + 1}"
        item(name, parts)
        scoops.append(parts)
    cone_solid, cone_h = cone(D, magnets) if n_cones else (None, 0)
    if n_cones:
        item("Cone", [(4, cone_solid, "cone")], n_cones)
    stand = None
    if s["stand"] and n_cones:
        stand, sink, pitch, stand_h = cone_stand(D, min(n_cones, 4), fit)
        item("Cone stand", [(5, stand, "stand")])
    shapes = theme["lollies"][: int(s["lollies"])]
    lollies = []
    lolly_slots = theme.get("lolly_slots", [1, 2, 3, 1])
    for k, kind in enumerate(shapes):
        body_slot = lolly_slots[k % len(lolly_slots)]
        parts = lolly(lolly_shape(kind), 70.0, body_slot, 5 if body_slot == 7 else 7, fit)
        item(f"Lolly ({kind})", parts)
        lollies.append(parts)
    if shapes:
        item("Lolly stick", [(4, stick(), "stick")], len(shapes))
    coins = []
    for k in range(int(s["coins"])):
        coins.append(coin(1 if k % 2 == 0 else 5, 34.0, 4, 5, 7))
    if coins:
        item("Coin 1", coins[0], (len(coins) + 1) // 2)
        if len(coins) > 1:
            item("Coin 5", coins[1], len(coins) // 2)
    if s["tongs"]:
        item("Tongs", [(3, tongs(), "tongs")])
    if not items:
        made.warnings.append("Choose at least one thing to make.")
        return made
    plates = project.pack(items, bed)
    made.plates = []
    for n, pl in enumerate(plates):
        objs = [{"name": c["name"], "parts": [(slot, sol, c["name"]) for slot, sol in c["colored"]]} for c in pl["colored"]]
        made.plates.append({"id": f"plate{n + 1}", "title": f"Plate {n + 1}", "objects": objs})
    made.solids = [part for pl in made.plates for o in pl["objects"] for part in o["parts"]]

    # the picture: cones standing in the stand with scoops on top, lollies, coins and tongs in front
    if n_cones:
        in_use = cone_solid.rotate((180, 0, 0)).translate((0, 0, cone_h))       # tip down, rim up
        if stand is not None:
            st = stand.rotate((180, 0, 0))
            sb = st.bounding_box()
            st = st.translate((0, 0, -sb[2]))
            show([(5, st, "stand")], (0, 0, 0))
            top_z = st.bounding_box()[5]
            tip_z = top_z - sink
            xs = [-(min(n_cones, 4) * pitch + 10) / 2 + 5 + pitch * (k + 0.5) for k in range(min(n_cones, 4))]
        else:
            tip_z, xs = 0.0, [k * (D + 10) for k in range(n_cones)]
        for k, x in enumerate(xs):
            show([(4, in_use, "cone")], (x, 0, tip_z))
            if k < len(scoops):
                show(scoops[k], (x, 0, tip_z + cone_h))
    for k, parts in enumerate(scoops[len(xs) if n_cones else 0:]):
        show(parts, (-60 + k * (D + 10), D + 30, 0))
    y_front = -(0.88 * D + 14) / 2 - 50
    for k, parts in enumerate(lollies):
        lb = parts[0][1].bounding_box()
        stuck = stick().rotate((0, 0, 90))                                   # along y, 3 mm thick, centred
        sb = stuck.bounding_box()
        stuck = stuck.translate((-(sb[0] + sb[3]) / 2, lb[1] + 17.0 - sb[4], 1.5 - sb[2]))   # 17 mm up into its pocket
        show(parts + [(4, stuck, "stick")], (-110 + k * 70, y_front, 0))
    for k, parts in enumerate(coins[:4]):
        show(parts, (60 + (k % 2) * 40, y_front - 10 - (k // 2) * 40, 0))
    if s["tongs"]:
        show([(3, tongs().rotate((0, 0, 90)), "tongs")], (150, y_front - 20, 0))
    made.preview = shown
    made.view = 0.55
    made.palette = [c["hex"] for c in theme["palette"]]
    names = "; ".join(f"filament {n} {c['name']}" for n, c in enumerate(theme["palette"], 1))
    made.notes.append(f"{theme['name']} ice-cream shop: {len(kinds)} scoop{'s' if len(kinds) != 1 else ''}"
                      + (f" (the {' and '.join(c['name'].lower() for c in chars[:len(kinds)])} are characters)" if chars and kinds else "")
                      + f", {n_cones} cone{'s' if n_cones != 1 else ''}" + (" and a stand" if stand is not None else "")
                      + f", {len(shapes)} lollies on sticks, {len(coins)} coins and " + ("tongs." if s["tongs"] else "no tongs."))
    made.notes.append(f"Colours: {names}.")
    made.notes.append(f"Everything prints with no supports, on {len(plates)} plate{'s' if len(plates) != 1 else ''}: scoops on their flat "
                      "bottoms, cones rim-down, the stand upside down, lollies, sticks, coins and tongs flat. Faces and drips are "
                      "colours set into the surface (a multi-colour printer shows them; with one colour they are still neat shapes).")
    if s["tongs"]:
        made.notes.append("Print the tongs in PETG if you can: it springs back; PLA works for gentle hands.")
    if shapes:
        made.notes.append(f"Push a stick into the pocket under each lolly (your {fit:g} mm push fit; a dab of glue makes it permanent).")
    if magnets:
        made.notes.append(f"Magnet pockets ({MAGNET_D:g} x {MAGNET_DEEP:g} mm, for 6 x 2 mm magnets) are sealed inside scoops and cones: "
                          f"pause the print at {SKIN + MAGNET_DEEP:.1f} mm, drop the magnets in (scoops one way up, cones the other, "
                          "so they pull together), and carry on. Never glue magnets on the outside: swallowed magnets are dangerous.")
    made.notes.append("Pretend food for play only: not for eating from. Every loose piece is bigger than the small-parts size check "
                      "(a size check, not a safety test).")
    if any(p.get("too_big") for p in plates):
        made.warnings.append(f"Something is bigger than your printer's {bed[0]:g} x {bed[1]:g} mm bed. Make the scoops smaller.")
    return made


def _join():
    from . import chatgpt, makers
    from .makers import F, when
    themes = _themes()
    makers.TEMPLATES["shop_goods"] = {
        "title": "Ice-cream shop goods", "group": "Dollhouses and toys", "outputs": ["3d"], "build": shop_goods, "needs_folder": True,
        "picture_style": chatgpt.STYLES["character_scoop"],
        "about": "A pretend ice-cream shop set to give as a present: scoops that are characters (a snowman, a reindeer...) or "
                 "dripping with sprinkles, waffle cones and a stand, lollies on sticks, play coins and bendy tongs. No supports.",
        "fields": [F("theme", "Theme", "choice", next(iter(themes)), options={k: t["name"] for k, t in themes.items()}),
                   F("scoops", "Scoops", "number", 3, min=0, max=8, step=1),
                   F("characters", "The first scoops are characters", "check", True),
                   when(F("characters_from", "The characters are made from", "choice", "shapes",
                          options={"shapes": "Articulator's own shapes (the theme's characters)",
                                   "models": "Your models (ChatGPT draws them, Tripo or Meshy makes them)"}), characters=[True]),
                   when(F("picture", "A picture of a character scoop (ChatGPT draws it; Tripo or Meshy makes the model)", "picture",
                          "sample:bear", subject="a snowman with a carrot nose and a red scarf"), characters=[True], characters_from=["models"]),
                   when(F("scoop_model_1", "First character scoop (your model)", "model", "sample:bear"), characters=[True], characters_from=["models"]),
                   when(F("scoop_model_2", "Second character scoop (your model)", "model", "sample:piggy"), characters=[True], characters_from=["models"]),
                   F("drips", "The other scoops have a drip and sprinkles", "check", True),
                   F("scoop_d", "Scoop size", "mm", 50.0, min=40.0, max=70.0, step=1.0),
                   F("cones", "Cones", "number", 3, min=0, max=8, step=1),
                   F("stand", "A stand for the cones", "check", True),
                   F("lollies", "Lollies on sticks", "number", 2, min=0, max=4, step=1),
                   F("coins", "Play coins", "number", 6, min=0, max=12, step=1),
                   F("tongs", "Bendy scoop tongs", "check", True),
                   F("magnets", "Sealed magnet pockets (scoops click onto cones)", "check", False)]}


_join()
