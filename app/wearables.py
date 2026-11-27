"""Batch 10 (the plan: articulator-plan-makers.md): texture on your own model, make a model wearable, and a tap wand.

Your model is never changed: these are new files. Loops, magnet pockets and ring sizes are real sizes in mm and never
grow or shrink with the model.
"""
from __future__ import annotations

import math

import manifold3d
import numpy as np

from . import makers, models
from .makers import CHECK, CHOICE, CS, FONT, MM, SLOT, TEXT, F, Made, extrude, union, when
from .textures import PATTERNS, _smooth, pattern

M = manifold3d.Manifold
ROUND = manifold3d.JoinType.Round
GROUP = "Workshop"
MOST_TRIANGLES = 700_000


def fit():
    from . import calibrate
    return float(calibrate.current().get("fit", 0.15))


SIZE_BY = {"keep": "Keep its size", "height": "By its height", "longest": "By its longest side"}


def sized(solid, s):
    b = solid.bounding_box()
    size = np.array([b[3] - b[0], b[4] - b[1], b[5] - b[2]])
    if s.get("size_by", "longest") != "keep":
        k = s["size"] / (size[2] if s.get("size_by") == "height" else size.max())
        solid = solid.scale((k, k, k))
    b = solid.bounding_box()
    return solid.translate((-(b[0] + b[3]) / 2, -(b[1] + b[4]) / 2, -b[2]))


# ----------------------------------------------------------------------------
# Texture on your own model
# ----------------------------------------------------------------------------
def vertex_normals(v, f):
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])          # length = twice the area, so big faces count more
    out = np.zeros_like(v)
    for k in range(3):
        np.add.at(out, f[:, k], n)
    return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-12)


def textured_model(solid, kind, cell, depth, inwards=False, plain_bottom=1.5):
    """The model with the pattern pushed out (or pressed in) all over it. The pattern is laid on from the three
    directions (front, side, top) and blended by which way each bit of surface faces, so it wraps round any shape.
    The bottom stays flat so it still stands on the bed."""
    area = solid.surface_area()
    edge = max(math.sqrt(area / (0.433 * MOST_TRIANGLES)), min(0.6, cell / 8))
    fine = solid.refine_to_length(edge)
    mesh = fine.to_mesh()
    v = np.asarray(mesh.vert_properties, float)[:, :3]
    f = np.asarray(mesh.tri_verts, np.int64)
    n = vertex_normals(v, f)
    w = np.abs(n) ** 4
    w /= w.sum(axis=1, keepdims=True)
    x, y, z = v[:, 0] / cell, v[:, 1] / cell, v[:, 2] / cell
    h = w[:, 0] * pattern(kind, y, z) + w[:, 1] * pattern(kind, x, z) + w[:, 2] * pattern(kind, x, y)
    h *= _smooth((v[:, 2] - plain_bottom) / 1.5)
    moved = v + n * (depth * h * (-1 if inwards else 1))[:, None]
    out = M(manifold3d.Mesh(vert_properties=moved.astype(np.float32), tri_verts=f.astype(np.uint32)))
    return out, edge


def model_texture(s, output, folder=None, bed=None):
    made = Made()
    try:
        solid = sized(models.load(s["model"], folder), s)
    except ValueError as e:
        made.warnings.append(str(e))
        return made
    out, edge = textured_model(solid, s["pattern"], s["cell"], s["depth"], s["way"] == "in")
    if out.is_empty() or out.status() != manifold3d.Error.NoError:
        made.warnings.append("The pattern didn't come out as a sealed solid on this model. Try a bigger pattern or less depth.")
        return made
    made.add(s["slot"], out, "textured model")
    b = out.bounding_box()
    made.notes.append(f"The {models.title_of(s['model'])} is now {b[3] - b[0]:.0f} x {b[4] - b[1]:.0f} x {b[5] - b[2]:.0f} mm with the pattern "
                      f"{'pressed in' if s['way'] == 'in' else 'standing out'} {s['depth']:g} mm. The bottom is left plain so it still stands flat.")
    if s["depth"] > edge * 4 or s["way"] == "in" and s["depth"] > 1.2:
        made.notes.append("In thin parts or tight corners of the model a deep pattern can poke through or fold over itself. "
                          "Look closely at the preview there, and use less depth if anything looks odd.")
    made.notes.append("Your model file isn't changed: this is a new file. Undersides that already needed supports still will.")
    return made


# ----------------------------------------------------------------------------
# Make it wearable: a model as a necklace charm, keyring, ring, pin badge or magnet
# ----------------------------------------------------------------------------
WEARS = {"necklace": "Necklace charm (a small loop)", "keyring": "Keyring or bag charm (a bigger loop)", "ring": "Ring",
         "pin": "Pin badge (a groove for a glue-on pin back)", "magnet": "Magnet (a pocket for a round magnet)"}
FACES = {"auto": "Let Articulator choose", "top": "Its top (it lies as it is)", "front": "Its front (a standing model is tipped onto its back)"}
RING_SIZES = {"14.9": "US 4 / UK H (14.9 mm)", "15.7": "US 5 / UK J (15.7 mm)", "16.5": "US 6 / UK L (16.5 mm)",
              "17.3": "US 7 / UK N (17.3 mm)", "18.1": "US 8 / UK P (18.1 mm)", "19.0": "US 9 / UK R (19.0 mm)",
              "19.8": "US 10 / UK T (19.8 mm)", "20.6": "US 11 / UK V (20.6 mm)", "21.4": "US 12 / UK Y (21.4 mm)",
              "22.2": "US 13 / UK Z+1 (22.2 mm)"}


def laid_down(solid, faces, flat):
    """The model turned so the side that shows faces up, with `flat` mm cut off underneath so its back is flat."""
    if faces == "auto":                                        # a standing figure is taller than it is deep: show its front
        b = solid.bounding_box()
        faces = "front" if (b[5] - b[2]) > (b[4] - b[1]) else "top"
    if faces == "front":
        solid = solid.rotate((-90, 0, 0))                       # its front (-y) now faces up
    b = solid.bounding_box()
    solid = solid.translate((-(b[0] + b[3]) / 2, -(b[1] + b[4]) / 2, -b[2]))
    if flat > 0:
        solid = solid.trim_by_plane((0, 0, 1), flat).translate((0, 0, -flat))
    return solid


def make_wearable(s, output, folder=None, bed=None):
    made = Made()
    try:
        solid = models.load(s["model"], folder)
    except ValueError as e:
        made.warnings.append(str(e))
        return made
    solid = laid_down(solid, s["faces"], 0.0)
    solid = sized(solid, {"size_by": "longest", "size": s["size"]})
    solid = laid_down(solid, "top", s["flat"])
    if solid.is_empty():
        made.warnings.append("Cutting the back flat took the whole model away. Flatten the back by less.")
        return made
    b = solid.bounding_box()
    t = b[5]
    g = fit()
    wear = s["wear"]
    if wear in ("necklace", "keyring"):
        hole = s["hole_d"] if wear == "necklace" else max(s["hole_d"], 5.0)
        wall = 2.0 if wear == "necklace" else 2.6
        loop_t = min(t, 3.0 if wear == "necklace" else 4.0)
        r, ring = hole / 2, hole / 2 + wall
        # the loop lies on the bed and joins the model where it touches the bed; its hole sits just clear of the
        # model's outline seen from above, so a chain goes through even when the model bulges out over the loop
        shadow, low = solid.project(), solid.slice(loop_t / 2)
        sb = shadow.bounds()
        cx = (sb[0] + sb[2]) / 2
        strip = shadow ^ CS.square((2 * ring, sb[3] - sb[1] + 2)).translate((cx - ring, sb[1] - 1))
        edge = strip.bounds()[3] if not strip.is_empty() else sb[3]
        y0 = (low.bounds()[1] + low.bounds()[3]) / 2 if not low.is_empty() else (sb[1] + sb[3]) / 2
        column = CS.square((2 * ring, edge + r / 2 + 0.6 - y0)).translate((cx - ring, y0))
        loop2d = makers.with_loop(union(low, column), "top", hole, wall=wall)
        thing = solid + extrude(loop2d, loop_t)
        thing = thing - M.cylinder(loop_t + 2, r, r, 48).translate((cx, edge + 0.6 + r, -1))
        made.add(s["slot"], thing, "charm")
        made.notes.append(f"A loop at the top with a {hole:g} mm hole, {loop_t:g} mm thick: "
                          + ("big enough for a chain or cord." if wear == "necklace" else "for a split ring or a bag clip."))
    elif wear == "ring":
        d_in = float(s["ring_size"])
        band_w, band_t = s["band_w"], 2.0
        r_out = d_in / 2 + band_t
        # the model stands up on the outside of the band, its top facing out (it prints with the ring lying flat)
        face_out = solid.rotate((90, 0, 0))                     # its top (+z) now faces -y, its flat back at y = 0
        fb = face_out.bounding_box()
        face_out = face_out.translate((-(fb[0] + fb[3]) / 2, -fb[4] - r_out + 0.8, -fb[2]))
        h = fb[5] - fb[2]
        band = M.cylinder(band_w, r_out, r_out, 128) - M.cylinder(band_w + 2, d_in / 2, d_in / 2, 128).translate((0, 0, -1))
        # the band and the model both stand on the bed, joined by a short block that reaches into the model's back
        sh = min(h, band_w + 3.0)
        seat = M.cube((min(fb[3] - fb[0], d_in) * 0.7, 2.4, sh), True).translate((0, -r_out - 0.3, sh / 2))
        thing = band + face_out + (seat - M.cylinder(h + 2, d_in / 2, d_in / 2, 128).translate((0, 0, -1)))
        made.add(s["slot"], thing, "ring")
        made.notes.append(f"A ring {d_in:g} mm across inside ({RING_SIZES.get(s['ring_size'], '')}), with the model on the front. "
                          "It prints lying flat, the model standing up on its edge. Smaller models (15 to 20 mm) look and wear best; "
                          "if the model's back is rounded, flatten it by a mm or two so it sits firmly on the band.")
    elif wear == "pin":
        pl, pw = s["pin_len"], 5.0
        depth = min(1.2, t - 1.2)
        if depth < 0.6 or pl > (b[3] - b[0]) - 2:
            made.warnings.append("The model is too small or thin for that pin back. Make it bigger, or use a shorter pin back.")
        groove = M.cube((pl + 2 * g + 0.4, pw + 2 * g + 0.4, depth + 0.01), True).translate((0, 0, depth / 2 - 0.005))
        made.add(s["slot"], solid - groove, "pin badge")
        made.notes.append(f"A groove {pl:g} mm long underneath for a bar pin back: glue the pin back into it. It prints back down, so the groove needs no supports.")
    else:
        md, mt = s["magnet_d"], s["magnet_t"]
        pocket = M.cylinder(mt + 0.2, md / 2 + 0.15, md / 2 + 0.15, 64).translate((0, 0, -0.01))
        inside = solid.slice(mt + 0.2 + 0.5)
        if t < mt + 1.2 or (CS.circle(md / 2 + 1.0, 64) - inside).area() > 0.5:
            made.warnings.append("The magnet doesn't fit inside the model with solid plastic round it. Make the model bigger or use a smaller magnet.")
        made.add(s["slot"], solid - pocket, "magnet")
        made.notes.append(f"A pocket underneath for a {md:g} x {mt:g} mm magnet: push it in with a dot of glue.")
    made.notes.append(f"The model is {b[3] - b[0]:.0f} x {b[4] - b[1]:.0f} mm and {t:.1f} mm thick; your model file isn't changed.")
    return made


# ----------------------------------------------------------------------------
# Tap wand: a wand with a tag or chip hidden in its head
# ----------------------------------------------------------------------------
WAND_HEADS = {"star": "Star", "heart": "Heart", "moon": "Moon", "circle": "Circle", "flower": "Flower"}


def wand_head(kind, w):
    if kind == "star":
        return makers.star(w, w, 5, 0.5).offset(-1.2, ROUND).offset(1.2, ROUND, circular_segments=24)
    if kind == "heart":
        return makers.heart(w, w * 0.92)
    if kind == "moon":
        return CS.circle(w / 2, 96) - CS.circle(w * 0.42, 96).translate((w * 0.3, w * 0.14))
    if kind == "flower":
        r = w / 4.4
        return union(CS.circle(r * 1.2, 48), *[CS.circle(r, 48).translate((r * 1.15 * math.cos(a), r * 1.15 * math.sin(a)))
                                                 for a in np.linspace(0, 2 * math.pi, 6, endpoint=False)])
    return CS.circle(w / 2, 96)


def tap_wand(s, output):
    made = Made()
    g = 0.2
    cw, ch, ct = s["chip_w"], s["chip_h"], s["chip_t"]
    t, L = s["thick"], s["length"]
    head = wand_head(s["head"], s["head_w"])
    hb = head.bounds()
    head = head.translate((-(hb[0] + hb[2]) / 2, -(hb[1] + hb[3]) / 2))
    chip = (CS.circle(0.5, 96).scale((cw + 2 * g, ch + 2 * g)) if s["chip_shape"] == "round"
            else makers.rounded_rect(cw + 2 * g, ch + 2 * g, 1.0))
    # the tag goes where the head is roomiest (a heart is widest above its middle)
    room = head.offset(-(max(cw, ch) / 2 + g + 1.6), ROUND)
    if not room.is_empty():
        big = max(room.decompose(), key=lambda q: q.area())
        rb = big.bounds()
        chip = chip.translate(((rb[0] + rb[2]) / 2, (rb[1] + rb[3]) / 2))
    if (chip - head.offset(-1.6, ROUND)).area() > 0.5:
        made.warnings.append("The tag doesn't fit inside that head with a rim round it. Make the head bigger.")
    stick_w = s["stick_w"]
    stick = makers.rounded_rect(stick_w, L, stick_w / 2).translate((0, -L / 2))
    grip = union(*[makers.rounded_rect(stick_w + 3, 3.0, 1.5).translate((0, -L + 12 + k * 7)) for k in range(4)])
    shape = union(head, stick, grip)
    body = extrude(shape, t)
    soft = t / 2 - 0.4                                          # round the top edges off a little so it feels nice in the hand
    body = body - (extrude(shape.offset(2, ROUND), soft * 0.6, t - soft * 0.6) - extrude(shape.offset(-soft * 0.6, ROUND), soft * 0.6, t - soft * 0.6)) \
        if soft > 1.0 else body
    pz = t - 0.6 - ct - 0.1
    if pz < 0.8:
        made.warnings.append("The wand is too thin for that tag with plastic under and over it. Make it thicker.")
    body = body - extrude(chip, ct + 0.1, pz)
    made.add(s["slot"], body, "wand")
    if s["text"].strip():
        from .holders import words_on
        words = words_on(s["text"], s["font"], stick_w * 0.75, L * 0.5, stick_w * 0.6)
        if not words.is_empty():
            words = words.rotate(90).translate((0, -L * 0.45))
            made.add(s["text_slot"], extrude(words, 0.8, t) if soft <= 1.0 else extrude(words, 0.8, t - 0.01), "name")
    made.notes.append(f"The tag goes inside the head: in your slicer, add a pause at {pz + ct + 0.1:.2f} mm, drop the tag or chip in "
                      "(the side that's read facing up), and carry on. The plastic over it is 0.6 mm thin so a reader can see it.")
    made.notes.append("This only makes the holder. If you use a payment chip, check with your bank or card provider first.")
    return made


TEMPLATES = {
    "model_texture": {
        "title": "Texture your own model", "group": GROUP, "outputs": ["3d"], "build": model_texture, "needs_folder": True,
        "about": "Put a pattern all over a model: diamonds, honeycomb, scales, bricks, weave and more, standing out or pressed in.",
        "fields": [F("model", "Model", "model", "sample:pebble"), CHOICE("size_by", "Size it by", "keep", SIZE_BY),
                   when(MM("size", "Make it this big", 60, 10, 300), size_by=["height", "longest"]),
                   CHOICE("pattern", "Pattern", "scales", PATTERNS), MM("cell", "Pattern size", 6, 2, 30, step=0.5),
                   MM("depth", "How deep", 0.8, 0.2, 3, step=0.1), CHOICE("way", "The pattern", "out", {"out": "Stands out", "in": "Is pressed in"}),
                   SLOT("slot", "Filament", 3)]},
    "make_wearable": {
        "title": "Make it wearable", "group": GROUP, "outputs": ["3d"], "build": make_wearable, "needs_folder": True,
        "about": "Turn a model into a necklace charm, keyring, ring, pin badge or magnet, at the size you want.",
        "fields": [F("model", "Model", "model", "sample:heart"), CHOICE("wear", "Make it a", "necklace", WEARS),
                   CHOICE("faces", "Which side shows", "auto", FACES), MM("size", "Longest side", 30, 8, 120),
                   MM("flat", "Flatten the back by", 0, 0, 20, step=0.5),
                   when(MM("hole_d", "Loop hole", 3, 1.5, 10, step=0.5), wear=["necklace", "keyring"]),
                   when(CHOICE("ring_size", "Ring size", "18.1", RING_SIZES), wear=["ring"]),
                   when(MM("band_w", "Band width", 6, 3, 14), wear=["ring"]),
                   when(MM("pin_len", "Pin back length", 20, 10, 40), wear=["pin"]),
                   when(MM("magnet_d", "Magnet width", 10, 3, 30, step=0.5), wear=["magnet"]),
                   when(MM("magnet_t", "Magnet thickness", 2, 1, 8, step=0.5), wear=["magnet"]),
                   SLOT("slot", "Filament", 2)]},
    "tap_wand": {
        "title": "Tap wand", "group": "Holders", "outputs": ["3d"], "build": tap_wand,
        "about": "A wand with a star, heart, moon or flower head and an NFC tag or chip hidden inside: tap it on a phone or reader.",
        "fields": [CHOICE("head", "Head", "heart", WAND_HEADS), MM("head_w", "Head size", 60, 25, 90), MM("length", "Stick length", 120, 50, 220),
                   MM("stick_w", "Stick width", 10, 6, 20), MM("thick", "Thickness", 6, 3.6, 12, step=0.2),
                   CHOICE("chip_shape", "Tag shape", "round", {"round": "Round", "rect": "Rectangle"}),
                   MM("chip_w", "Tag width", 25, 8, 60, step=0.5), MM("chip_h", "Tag height (the same for round tags)", 25, 5, 60, step=0.5),
                   MM("chip_t", "Tag thickness", 0.6, 0.2, 3, step=0.1),
                   TEXT("", label="Name on the stick (optional)"), FONT("Fredoka Bold"),
                   SLOT("slot", "Filament", 6), SLOT("text_slot", "Name colour", 1)]},
}


def _join_library():
    makers.TEMPLATES.update(TEMPLATES)


_join_library()
