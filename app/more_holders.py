"""More holders (the plan: articulator-plan-makers.md, Batch 9): gridwall bins and hooks, a hand cream topper, a shelf sitter.

Every fit uses your printer's calibrated push-fit gap, which never grows or shrinks with the size of the piece.
"""
from __future__ import annotations

import math

import manifold3d
import numpy as np

from . import makers
from .makers import CHECK, CHOICE, CS, FONT, MM, SLOT, TEXT, F, Made, extrude, union, when

M = manifold3d.Manifold
ROUND = manifold3d.JoinType.Round


def fit():
    from . import calibrate
    return float(calibrate.current().get("fit", 0.15))


def side_on(profile, width, x0=0.0):
    """A side view (y back, z up) made solid across x, from x0 to x0 + width."""
    s = profile.extrude(float(width))
    return s.transform(np.array([[0, 0, 1, x0], [1, 0, 0, 0], [0, 1, 0, 0]], float))


# ----------------------------------------------------------------------------
# Gridwall bins and hooks
# ----------------------------------------------------------------------------
GW_BACK = 7.0              # the gridwall bin's back: thick enough to hold the hooks' tongues
GW_TONGUE = (4.0, 20.0)    # a hook's tongue: thickness, length (it drops into a socket in the back)
GW_HOOK_W = 8.0            # how wide each hook is (it fits between two upright wires)


def over_wire(wire, t=4.5, reach_down=9.0):
    """The side view of a hook over a gridwall wire, as it hangs: a bar over the top of the wire and a finger down behind
    it. The wire's front touches u = 0 (the front of whatever hangs), its top is at v = 0. Returns (shape, wire box)."""
    c = fit() + 0.3
    u_in, u_out = c + wire + c, c + wire + c + t
    bar = makers.poly([(-t, c), (u_out, c), (u_out, c + t), (-t, c + t)])
    finger = makers.poly([(u_in, -wire - reach_down), (u_out, -wire - reach_down), (u_out, c + t), (u_in, c + t)])
    shape = union(bar, finger).offset(1.0, ROUND, circular_segments=24).offset(-1.0, ROUND, circular_segments=24)   # inside corner rounded
    return shape.offset(-0.8, ROUND).offset(0.8, ROUND, circular_segments=24), (0.0, -wire, c + wire + c, 0.0)


def gw_clip(wire, back_t):
    """A hook that drops into a socket in a bin's back and hangs over a gridwall wire. Side view (u towards the wall from
    the back's front face, v up from the back's top edge)."""
    tw, tl = GW_TONGUE
    u0 = (back_t - tw) / 2
    hook, _ = over_wire(wire)
    lift = 6.0 + wire                                 # the wire sits 6 mm above the bin's rim
    hook = hook.translate((back_t, lift))
    tongue = makers.poly([(u0, -tl), (u0 + tw, -tl), (u0 + tw, 0.16), (u0, 0.16)])
    riser = makers.poly([(u0, 0.15), (back_t, 0.15), (back_t, lift + 4.5 + fit() + 0.3), (u0, lift + 4.5 + fit() + 0.3)])   # (sits on the back's top)
    shape = union(tongue, riser, hook)
    return shape.offset(-0.6, ROUND).offset(0.6, ROUND, circular_segments=24)


def gridwall(s, output):
    made = Made()
    pitch, wire = s["pitch"], s["wire"]
    g = fit()
    if s["item"] == "bin":
        from . import hanging
        W, D, H, wall = s["width"], s["depth"], s["height"], s["wall"]
        body, low = hanging.bin_body(W, D, H, wall, 8.0, s["front"], 25.0)
        y_f = D / 2 - wall                           # the back's front face (inside the bin)
        back = makers.extrude(makers.rounded_rect(W, GW_BACK, 2.0), H).translate((0, y_f + GW_BACK / 2, 0))
        body = body + back
        # where the hooks go: in the middle of grid openings, as far apart as the bin allows
        k = 0
        while (k + 1) * pitch <= W - 2 * GW_HOOK_W:
            k += 1
        xs = [-k * pitch / 2, k * pitch / 2] if k >= 1 else [0.0]
        tw, tl = GW_TONGUE
        u0 = (GW_BACK - tw) / 2
        for x in xs:                                  # a socket in the back for each hook's tongue, open at the top
            body = body - M.cube((GW_HOOK_W + 2 * g, tw + 2 * g, tl + 1.0)).translate((x - GW_HOOK_W / 2 - g, y_f + u0 - g, H - tl - 0.5))
        made.add(s["slot"], body, "gridwall bin")
        if low > 14:                                  # a label tab on the front, below the low edge, in the accent colour
            made.add(s.get("hook_slot", 3), hanging.label_tab(W, D, low - 4.0, height=min(12.0, low * 0.3)), "label tab")
        clip = gw_clip(wire, GW_BACK)
        cb = clip.bounds()
        shown = list(made.solids)
        for n, x in enumerate(xs):
            flat = makers.extrude(clip.translate((-cb[0], -cb[1])), GW_HOOK_W)
            fb = flat.bounding_box()
            made.add(s.get("hook_slot", 3), flat.translate((W / 2 + 10 + n * (fb[3] - fb[0] + 6), -fb[4] / 2, 0)), f"hook {n + 1}")
            shown.append((s.get("hook_slot", 3), side_on(clip.translate((y_f, H)), GW_HOOK_W, x - GW_HOOK_W / 2), f"hook {n + 1} (in place)"))
        made.preview = shown
        made.view = 0.45
        where = f"{len(xs)} hooks {xs[-1] - xs[0]:g} mm apart" if len(xs) == 2 else "one hook in the middle"
        made.notes.append(f"Print the bin standing up and the {len(xs)} hook{'s' if len(xs) > 1 else ''} lying flat (strong along their "
                          f"length). Push each hook's tongue down into its socket in the back, then hang it over a gridwall wire "
                          f"{wire:g} mm thick ({where}): each hook goes between two upright wires, its finger down behind the wire.")
    else:
        L, plate_h, t = s["hook_len"], pitch + 12, 4.0
        d = 6.0
        hook, _ = over_wire(wire)
        back = makers.poly([(-t, -plate_h), (0, -plate_h), (0, 0.0 + fit() + 0.3 + 4.5), (-t, fit() + 0.3 + 4.5)])
        arm_z = -plate_h + 6
        arm = makers.poly([(-t - L, arm_z), (-t, arm_z), (-t, arm_z + d), (-t - L, arm_z + d)])
        tip = makers.poly([(-t - L, arm_z), (-t - L + d, arm_z), (-t - L + d, arm_z + d * 2.4), (-t - L, arm_z + d * 2.4)])
        brace = makers.poly([(-t, arm_z + d), (-t - d * 1.5, arm_z + d), (-t, arm_z + d * 2.5)])
        side = union(back, hook, arm, tip, brace)
        side = side.offset(-0.6, ROUND).offset(0.6, ROUND, circular_segments=24)
        b = side.bounds()
        made.add(s["slot"], extrude(side.translate((-b[0], -b[1])), s["hook_w"]), "gridwall hook")
        made.notes.append(f"A {L:g} mm hook. Its top drops over a gridwall wire {wire:g} mm thick, the finger down behind it, and its back "
                          "rests on the wire below. It prints lying on its side, so it's strong along its length and needs no supports.")
    return made


# ----------------------------------------------------------------------------
# Hand cream topper: a shape with a name that stands on the cap of a hand cream tube
# ----------------------------------------------------------------------------
TOPPER_SHAPES = {"heart": "Heart", "star": "Star", "circle": "Circle", "cloud": "Cloud", "flower": "Flower"}


def topper_shape(kind, w):
    if kind == "heart":
        return makers.heart(w, w * 0.92)
    if kind == "star":
        return makers.star(w, w, 5, 0.5).offset(-1, ROUND).offset(1, ROUND, circular_segments=24)
    if kind == "cloud":
        r = w / 4.4
        puffs = [(-w / 2 + r, -w * 0.08, r), (-w * 0.17, w * 0.06, r * 1.25), (w * 0.17, w * 0.08, r * 1.35), (w / 2 - r, -w * 0.06, r),
                 (0, -w * 0.12, r * 1.1)]
        return union(*[CS.circle(rr, 64).translate((x, y)) for x, y, rr in puffs])
    if kind == "flower":
        r = w / 4.4
        petals = [CS.circle(r, 48).translate((r * 1.15 * math.cos(a), r * 1.15 * math.sin(a))) for a in np.linspace(0, 2 * math.pi, 6, endpoint=False)]
        return union(CS.circle(r * 1.2, 48), *petals)
    return makers.circle(w)


def cream_topper(s, output):
    made = Made()
    g = fit()
    cw, cd, ch, wall, lid = s["cap_w"], s["cap_d"], s["cap_h"], s["wall"], 2.0
    inside = CS.circle(0.5, 96).scale((cw + 2 * g, cd + 2 * g))
    outside = inside.offset(wall, ROUND, circular_segments=96)
    t, tab_w = 3.0, min(10.0, cw * 0.4)
    slot = CS.square((tab_w + 2 * g, t + 2 * g), True)
    cover = extrude(outside, lid) + (extrude(outside, ch + lid) - extrude(inside, ch + lid, lid)) - extrude(slot, lid + 2, -1)
    made.add(s["slot"], cover, "cap cover")
    w = s["size"]
    shape = topper_shape(s["shape"], w)
    b = shape.bounds()
    shape = shape.translate((-(b[0] + b[2]) / 2, -b[1]))
    stem = (b[3] - b[1]) * 0.35                                # reaches up into the shape, even between a star's points
    tab = makers.rounded_rect(tab_w, lid + stem, 1.0).translate((0, (stem - lid) / 2)) ^ CS.square((tab_w + 2, stem + lid)).translate((-tab_w / 2 - 1, -lid))
    tab = union(tab, CS.square((tab_w, lid + 1.0)).translate((-tab_w / 2, -lid)))
    plate = union(shape, tab)
    x_at = (outside.bounds()[2]) + 8 + w / 2
    made.add(s["slot"], makers.soft_extrude(plate, t, 0.0, 0.6).translate((x_at, 0, 0)), "topper")
    if s["text"].strip():
        from .holders import words_on
        h = b[3] - b[1]
        cs = words_on(s["text"], s["font"], w * 0.66, h * 0.42, s["letter_mm"])
        if not cs.is_empty():
            cs = cs.translate((0, h * 0.48 if s["shape"] != "heart" else h * 0.55))
            made.add(s["text_slot"], makers.soft_extrude(cs ^ shape.offset(-1.0, ROUND), 0.8, t, 0.4).translate((x_at, 0, 0)), "name")
    made.notes.append(f"Two pieces. The cover pushes onto a cap {cw:g} x {cd:g} mm with your {g:.2f} mm push-fit gap, and prints upside down "
                      "(its top on the bed) so nothing hangs in the air. The topper prints flat; push its tab into the slot on top, "
                      "with a drop of glue if you like.")
    return made


# ----------------------------------------------------------------------------
# Shelf sitter: a name that sits on the edge of a shelf with its legs dangling down the front
# ----------------------------------------------------------------------------
def shelf_sitter(s, output):
    made = Made()
    letter, t = s["letter_mm"], s["thick"]
    text = makers.stacked(s["text"], s["font"], letter, letter * 0.12)
    if text.is_empty():
        made.warnings.append("Type a name first.")
        return made
    body = makers.blob(text, max(2.5, letter * 0.12))
    b = body.bounds()
    cx, ys = (b[0] + b[2]) / 2, b[1]
    seat_w = (b[2] - b[0]) * 0.8
    bar = makers.rounded_rect(seat_w, 6.0, 2.5).translate((cx, ys + 2.0))
    leg_w, L = max(5.0, letter * 0.28), s["legs"]
    legs, trim = [], []
    for side in (-1, 1):
        x = cx + side * max(leg_w * 1.3, letter * 0.62)
        leg = makers.rounded_rect(leg_w, L + 4, leg_w / 2).translate((x, ys - L / 2 + 2))
        # a little boot with its toe pointing outwards: a round heel and a round toe on a flat sole, and a cuff
        heel, toe = leg_w * 0.66, leg_w * 0.5
        sole = ys - L - heel
        foot = CS.batch_hull([CS.circle(heel, 64).translate((x, sole + heel)), CS.circle(toe, 64).translate((x + side * leg_w * 1.05, sole + toe))])
        foot = foot - CS.square((leg_w * 6, leg_w)).translate((x - leg_w * 3, sole - leg_w * 0.82))     # a flat sole
        cuff_y = sole + heel * 1.75
        cuff = makers.rounded_rect(leg_w * 1.5, leg_w * 0.62, leg_w * 0.28).translate((x, cuff_y))
        ankle = leg ^ CS.square((leg_w * 2, cuff_y - sole)).translate((x - leg_w, sole))
        boot = union(foot, cuff, ankle)
        legs.append(union(leg, boot))
        trim.append(boot)
        # stripy socks: bands across the leg above the boot
        band = leg_w * 0.55
        y = cuff_y + leg_w * 0.31 + band
        while y + band < ys - leg_w * 0.4 and len(trim) < 40:
            trim.append(leg ^ CS.square((leg_w * 2, band)).translate((x - leg_w, y)))
            y += band * 2
    # it prints face down, so everything is drawn mirrored to read the right way round from the front
    mirror = lambda cs: cs.scale((-1, 1))                       # noqa: E731
    front, text, trim = mirror(union(body, bar, *legs)), mirror(text), mirror(union(*trim))
    seat = extrude(mirror(CS.square((seat_w - 6, 3.0)).translate((cx - (seat_w - 6) / 2, ys + 0.5))), s["seat"], t - 0.01)
    if s["two_colour"]:
        dress = trim if s["boots"] else CS()
        made.add(s["slot"], extrude(front, t) - extrude(text, 0.6) - extrude(dress, 0.6) + seat, "sitter")
        made.add(s["text_slot"], extrude(text, 0.6), "name")
        made.add(s["text_slot"], extrude(dress, 0.6), "boots and socks")
    else:
        made.add(s["slot"], extrude(front, t) + seat, "sitter")
    made.view = "front"
    # the picture shows it standing as it sits on the shelf (the files keep it face down, the way it prints)
    stood = [(slot, sol.rotate((90, 0, 0)).rotate((0, 0, 180)), n) for slot, sol, n in made.solids]
    low = min(sol.bounding_box()[2] for _, sol, _ in stood)
    made.preview = [(slot, sol.translate((0, 0, -low)), n) for slot, sol, n in stood]
    made.notes.append(f"Stand it on the edge of a shelf: the seat goes back {s['seat']:g} mm over the shelf and the legs hang {L:g} mm down the front. "
                      "It prints lying on its face with the seat standing up, so no supports.")
    return made


TEMPLATES = {
    "gridwall": {
        "title": "Gridwall bins and hooks", "group": "Boxes and storage", "outputs": ["3d"], "build": gridwall,
        "about": "Bins and hooks for gridwall, the wire panels used for craft fair and shop displays: a bin with a sloped front and hooks that drop over the wire. Wires 3 inches (76.2 mm) apart is the usual grid.",
        "fields": [CHOICE("item", "Make", "bin", {"bin": "A bin", "hook": "A hook"}), MM("pitch", "Wire spacing", 76.2, 40, 160, step=0.1),
                   MM("wire", "Wire thickness", 6.0, 2, 12, step=0.1),
                   when(MM("width", "Bin width", 140, 30, 250), item=["bin"]), when(MM("depth", "Bin depth", 85, 20, 160), item=["bin"]),
                   when(MM("height", "Bin height", 80, 20, 200), item=["bin"]),
                   when(F("front", "Bin front height (%)", "number", 60, min=20, max=100, step=5), item=["bin"]),
                   when(MM("wall", "Wall thickness", 2, 1.2, 5, step=0.1), item=["bin"]),
                   when(MM("hook_len", "Hook length", 100, 30, 250), item=["hook"]), when(MM("hook_w", "Hook thickness", 8, 5, 16), item=["hook"]),
                   SLOT("slot", "Bin or hook colour", 3), when(SLOT("hook_slot", "The bin's hooks and label tab", 2), item=["bin"])]},
    "cream_topper": {
        "title": "Hand cream topper", "group": "Holders", "outputs": ["3d"], "build": cream_topper,
        "about": "A heart, star, cloud or flower with a name that stands on the cap of a hand cream or lip balm tube. Type the cap's size.",
        "fields": [MM("cap_w", "Cap width", 30, 8, 80, step=0.5), MM("cap_d", "Cap depth (the same as the width if it's round)", 30, 8, 80, step=0.5),
                   MM("cap_h", "How far down the cap it goes", 8, 3, 30), MM("wall", "Wall thickness", 1.6, 1.2, 4, step=0.1),
                   CHOICE("shape", "Topper", "heart", TOPPER_SHAPES), MM("size", "Topper size", 34, 15, 80),
                   TEXT("Mia", label="Name (optional)"), FONT("Fredoka Bold"), MM("letter_mm", "Biggest letters", 10, 4, 30),
                   SLOT("slot", "Filament", 2), SLOT("text_slot", "Name colour", 1)]},
    "shelf_sitter": {
        "title": "Shelf sitter", "group": "Ornaments, tags and gifts", "outputs": ["3d"], "build": shelf_sitter,
        "about": "A name that sits on the edge of a shelf with its legs dangling down the front.",
        "fields": [TEXT("Noah", label="Name"), FONT("Fredoka Bold"), MM("letter_mm", "Letter height", 30, 12, 80),
                   MM("legs", "Leg length", 40, 15, 120), MM("seat", "How far the seat goes back", 25, 10, 60), MM("thick", "Thickness", 5, 3, 12, step=0.5),
                   CHECK("two_colour", "Name in a second colour (set into the front)", True),
                   when(CHECK("boots", "Boots and stripy socks in the name's colour", True), two_colour=[True]),
                   SLOT("slot", "Filament", 1), SLOT("text_slot", "Name colour", 2)]},
}


def _join_library():
    makers.TEMPLATES.update(TEMPLATES)


_join_library()
