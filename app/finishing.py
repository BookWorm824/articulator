"""Finishing steps for any AI model (group B of the training plan, 27 November 2026).

Every "AI for 3D printing" product the owner showed us works the same way: a picture, then Tripo or Meshy, then plain
geometry. The AI only makes the starting model; the geometry step makes it a product. These are those steps, for any
model you bring (or a built-in sample), all our own designs:

  portrait_magnet  the front half of a head on a name plaque (bar, bone, fish, heart, bow tie), magnets in the back
  fridge_magnets   accessory and message magnets to go with them: balloon, kite, speech bubble, thought cloud, star
  make_bauble      a ribbed cap with a loop on top of any head: a Christmas bauble
  money_box        hollowed, with a coin slot sized to your biggest coin and a twist-lock plug in the base
  edge_sitter      a seated figure that hooks over a monitor or shelf edge, balanced, in two parts that print with no supports
  low_poly         any model as big flat facets in 2-6 colours
  best_way_up      tries every way of lying it down and says how much of the print would be supports

Art direction: research/finishing-art-direction.md (from ChatGPT). Gaps are the printer's own push fit (Calibrate) in mm
and never grow or shrink with the model. Your own model file is never changed.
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
GROUP = "Finish a model"
ROUND = manifold3d.JoinType.Round
NAME_FONT = "Fredoka Bold"
MAGNETS = {"10x2": "Round magnets 10 x 2 mm", "10x3": "Round magnets 10 x 3 mm", "12x3": "Round magnets 12 x 3 mm"}
SEAL_SKIN = 0.6              # a sealed magnet pocket keeps this much plastic under the magnet (3 layers)
HEAD_FROM = {"head": "A head on its own", "figure": "A whole figure (I take its head)"}
HEAD_STYLE = ("A caricature head-and-neck bust only, front three-quarter view: one head with a short plain round neck, no hat, "
              "no shoulders, no body. Chunky, softly rounded shapes, hair as one solid sculpted mass, eyes as shallow simple shapes, "
              "a matte vinyl-toy look. One subject, centred, plain white background, soft even light, no text, no thin or floating parts.")
BODY_STYLE = ("A chunky chibi character body with NO head, seen from the front three-quarter: standing straight, the neck ends in a "
              "short, flat-topped round stump between level shoulders, arms close to the body (hands touching it or holding a prop "
              "against the chest), short sturdy legs and wide flat feet. One solid piece, thick simple shapes, smooth matte "
              "vinyl-toy surfaces, no thin or floating parts. One subject, centred, plain white background, soft even light, no text.")



# ready-made bodies for Head on a body: each fills the body picture's "Who or what" box (the rest of the prompt, BODY_STYLE
# or a ChatGPT look, keeps it a chunky headless body with a flat neck stump). Bodies come from pictures, never from code:
# the owner's rule "anything that doesn't look good code based, don't try". Props are held flat against the body.
BODY_SUBJECTS = {
    "chef": "a cheerful chef in a white double-breasted jacket and apron, holding a chunky rolling pin against the chest",
    "footballer": "a footballer in a striped shirt, shorts and long socks, a football held against the hip",
    "gardener": "a gardener in green dungarees and wellington boots, holding a small flower pot against the tummy",
    "santa": "Santa Claus's body in a red suit with white fur trim, a wide black belt and black boots, a round tummy",
    "elf": "a Christmas elf's body in a green tunic with a rounded hem, striped leggings and chunky round-toe boots",
    "astronaut": "an astronaut's body in a puffy white space suit with a chest panel, big gloves and moon boots",
    "superhero": "a superhero's body in a bold suit with a star on the chest and a short cape hanging flat down the back",
    "doctor": "a doctor in a short white coat over blue scrubs, holding a chunky medical bag against the chest",
    "firefighter": "a firefighter in a chunky yellow coat with reflective stripes and big boots",
    "bride": "a bride's body in a simple white dress with a full bell-shaped skirt down to the ground, a bouquet held against the chest",
    "groom": "a groom's body in a dark suit with a chunky bow tie and a flower in the buttonhole, both shallow raised shapes",
    "knight": "a knight's body in rounded, chunky armour with a shield held flat against one arm",
}


def gap():
    return float(calibrate.current()["fit"])


def palette(pairs):
    """The colours each filament stands for (filament 1 first): the given (slot, colour) pairs, the usual colours elsewhere."""
    from . import colors
    out = list(colors.SLOT_COLORS[:8])
    for slot, colour in pairs:
        out[int(slot) - 1] = colour
    return out


PLAQUE_COLOURS = {"bar": ("#4C9FB5", "#FFD447"), "bone": ("#F2E2C4", "#30343B"), "fish": ("#4C9FB5", "#FFD447"),
                  "heart": ("#E96B62", "#F2E2C4"), "bow_tie": ("#30343B", "#FFD447")}
FACE = "#F0E2C8"
EXTRA_COLOURS = {"balloon": "#63B7D6", "heart_balloon": "#D9586C", "kite": "#D9586C", "speech": "#F5EBD8", "thought": "#F5EBD8",
                 "star": "#F6C945"}
LOW_POLY = {2: ["#E8DDC5", "#315E63"], 3: ["#E8DDC5", "#B9684E", "#315E63"], 4: ["#E8DDC5", "#C9AA78", "#B9684E", "#315E63"],
            5: ["#E8DDC5", "#C9AA78", "#B9684E", "#315E63", "#272D33"],
            6: ["#E8DDC5", "#C9AA78", "#B9684E", "#8E5A4A", "#315E63", "#272D33"]}


def sized(value, folder, height):
    """The model at `height` mm tall, standing in the middle of the bed."""
    solid = models.load(value, folder)
    b = solid.bounding_box()
    k = float(height) / max(b[5] - b[2], 1e-6)
    solid = solid.scale((k, k, k))
    b = solid.bounding_box()
    return solid.translate((-(b[0] + b[3]) / 2, -(b[1] + b[4]) / 2, -b[2]))


def model_piece(value, folder, across, most_tall=None, flat=0.6):
    """A model from Tripo or Meshy as a toy piece: as wide as `across` mm (its longest side seen from above), no taller than
    `most_tall`, cut flat underneath, standing in the middle of the bed. Raises ValueError in plain words."""
    solid = models.load(value, folder)
    b = solid.bounding_box()
    k = float(across) / max(b[3] - b[0], b[4] - b[1], 1e-6)
    if most_tall:
        k = min(k, float(most_tall) / max(b[5] - b[2], 1e-6))
    solid = solid.scale((k, k, k))
    b = solid.bounding_box()
    return floored(solid.translate((-(b[0] + b[3]) / 2, -(b[1] + b[4]) / 2, -b[2])), flat)


# ready-made pictures for a piece made from a model (the subject is what the person types); kept with ChatGPT's styles
from .chatgpt import STYLES as _STYLES  # noqa: E402
PIECE_STYLE, SCOOP_STYLE, HAT_STYLE = _STYLES["game_piece"], _STYLES["character_scoop"], _STYLES["hat_model"]


def flexi_from_model(value, folder, length, joints_n, material="PLA"):
    """A flexi critter from your own model (drawn side on, lying flat, by ChatGPT; made by Tripo or Meshy): laid on its belly
    at `length` mm long, its underside shaved just enough for every foot to touch, and `joints_n` flexi joints placed along
    its spine (the same joints as Make my model move). Returns (pieces, notes); raises ValueError in plain words."""
    from . import flexi as flexi_joint, joints, spine
    solid = models.load(value, folder)
    b = solid.bounding_box()
    k = float(length) / max(b[3] - b[0], b[4] - b[1], 1e-6)
    solid = solid.scale((k, k, k))
    b = solid.bounding_box()
    solid = solid.translate((-(b[0] + b[3]) / 2, -(b[1] + b[4]) / 2, -b[2]))
    shave, n_feet, floating = repair.feet_shave(solid, 0.0)
    solid = floored(solid, max(0.4, shave))
    notes = [f"Its underside was shaved {max(0.4, shave):.1f} mm flat so it lies on the bed"
             + (f" ({floating} low part{'s' if floating != 1 else ''} still don't quite touch)." if floating else ".")]
    v, f = repair.from_manifold(solid)
    body = joints.Body(v, f)
    b = solid.bounding_box()
    placed, report = spine.place(solid, body, [b[3] - b[0], b[4] - b[1], b[5] - b[2]], int(joints_n), flexi_joint.MIN_THICK_MM,
                                 "auto", kind="flexi", min_wide=flexi_joint.MIN_WIDE_MM)
    for j in placed:
        j["type"] = "flexi"
    notes += report["notes"]
    if not placed:
        raise ValueError("I couldn't find room for any flexi joints along this model. A flexi critter should lie flat on its "
                         "belly in a straight line (the ready-made picture asks for that), at least about 7 mm thick.")
    pieces, infos, _ = joints.apply(solid, v, f, placed, calibrate.current(), material)
    built = [i for i in infos if i["ok"]]
    if not built:
        why = next((i["notes"][0] for i in infos if i["notes"]), "")
        raise ValueError("No flexi joint fits this model. " + why)
    notes += [n for i in infos for n in i["notes"] if n.startswith("Warning")][:4]
    notes.insert(0, f"{len(built)} flexi joint{'s' if len(built) != 1 else ''} along its body: {len(pieces)} pieces that print "
                    "locked together, flat, with no supports, and come off the bed already wiggling.")
    return pieces, notes


def floored(solid, depth=1.0):
    """Cut `depth` mm off the bottom so it stands on a flat face, and put it back down on the bed."""
    b = solid.bounding_box()
    cut = solid.trim_by_plane((0.0, 0.0, 1.0), b[2] + depth)
    bits = sorted(cut.decompose(), key=lambda p: -p.volume())
    cut = bits[0] if bits else cut
    return cut.translate((0.0, 0.0, -cut.bounding_box()[2]))


def magnet_size(key):
    d, t = (float(x) for x in key.split("x"))
    return d + 0.2, t + 0.2


def magnet_pocket(x, y, key, sealed):
    """A round pocket for a magnet in a flat back lying on the bed (z = 0)."""
    d, t = magnet_size(key)
    z0 = SEAL_SKIN if sealed else -0.01
    return M.cylinder(t + (0.0 if sealed else 0.01), d / 2, d / 2, 48).translate((x, y, z0))


def magnet_notes(made, key, n, sealed):
    d, t = (float(x) for x in key.split("x"))
    if sealed:
        made.notes.append(f"The {n} magnet pocket{'s are' if n != 1 else ' is'} sealed inside: pause the print at "
                          f"{SEAL_SKIN + t + 0.2:.1f} mm (the layer before the pockets get their roof), drop in {n} round "
                          f"{d:g} x {t:g} mm magnet{'s' if n != 1 else ''}, and carry on. They can't fall out of their pockets.")
    else:
        made.notes.append(f"Glue {n} round {d:g} x {t:g} mm magnet{'s' if n != 1 else ''} into the pocket{'s' if n != 1 else ''} in the back "
                          "with a drop of superglue. Check which way round they pull first.")
    made.notes.append("Loose magnets are a danger if swallowed: keep them, and anything they could come out of, away from young children.")


def fitted_text(text, font, room, most_mm, least_mm=4.0):
    """The words as big as they go (up to `most_mm` tall letters) while staying inside `room` (a 2D outline)."""
    size = float(most_mm)
    while size >= least_mm:
        cs = makers.centred(text2d.text_shape(str(text), font, size)) if str(text).strip() else CS()
        if cs.is_empty():
            return cs, size
        x, y, _ = biggest_circle(room)
        cs = cs.translate((x, y))
        if (cs - room).area() < 1e-3:
            return cs, size
        size *= 0.92
    return CS(), size


def thick_line(points, width):
    """A flat ribbon of `width` mm along a list of points (a string, a kite's tail)."""
    r = width / 2
    dots = [CS.circle(r, 24).translate((float(x), float(y))) for x, y in points]
    return CS.batch_boolean([CS.batch_hull([a, b]) for a, b in zip(dots, dots[1:])], ADD)


def soft(cs, t, z=0.0, edge=1.2):
    """A flat piece with its top edge rounded and its bottom edge chamfered (prints with no elephant's foot)."""
    cham = 0.5
    piece = makers.soft_extrude(cs, t - cham, z + cham, min(edge, t * 0.4))
    for k in range(3):                                      # a 45-degree chamfer, in three small steps
        ring = cs.offset(-cham * (1 - k / 3), ROUND)
        if not ring.is_empty():
            piece = piece + makers.extrude(ring, cham / 3 + 0.01, z + k * cham / 3)
    return piece


# ---------------------------------------------------------------------------------------------------------- plaques
PLAQUES = {"bar": "Bar (a pill shape)", "bone": "Bone", "fish": "Fish", "heart": "Heart", "bow_tie": "Bow tie"}


def plaque_outline(kind, w, h):
    """A name plaque `w` x `h` mm, centred on 0, 0."""
    c = lambda r, x, y: CS.circle(r, 64).translate((x, y))           # noqa: E731
    if kind == "bone":
        r = 0.27 * h
        cs = makers.rounded_rect(w - 2.4 * r, 0.52 * h, 0.1 * h)
        for sx in (1, -1):
            for sy in (1, -1):
                cs = cs + c(r, sx * (w / 2 - r), sy * 0.22 * h)
    elif kind == "fish":
        body = CS.circle(0.5, 96).scale((0.74 * w, h)).translate((-0.11 * w, 0))
        tail = CS.hull(makers.poly([(0.18 * w, 0.0), (0.5 * w, 0.42 * h), (0.42 * w, 0.0), (0.5 * w, -0.42 * h)]))
        notch = makers.poly([(0.5 * w + 1, 0.3 * h), (0.43 * w, 0.0), (0.5 * w + 1, -0.3 * h)])
        cs = body + (tail - notch)
        cs = cs + CS.circle(0.09 * h, 32).translate((-0.33 * w, 0.12 * h)) - CS.circle(0.05 * h, 32).translate((-0.33 * w, 0.12 * h))
    elif kind == "heart":
        cs = makers.heart(w * 0.82, h * 1.25)
    elif kind == "bow_tie":
        wing = lambda sx: CS.batch_hull([c(0.14 * h, sx * 0.06 * w, 0), c(0.22 * h, sx * (w / 2 - 0.22 * h), 0.27 * h),   # noqa: E731
                                         c(0.22 * h, sx * (w / 2 - 0.22 * h), -0.27 * h)])
        cs = wing(1) + wing(-1) + makers.rounded_rect(0.2 * w, 0.62 * h, 0.08 * h)
    else:
        cs = makers.rounded_rect(w, h, h / 2)
    cs = cs.offset(-1.0, ROUND).offset(1.0, ROUND, circular_segments=48)        # no sharp corners anywhere
    return makers.centred(cs)


def front_half(solid, keep, most_deep=None):
    """A standing model laid face up and cut so only its front `keep` share (0-1) is left: a flat back on the bed."""
    face_up = solid.rotate((-90.0, 0.0, 0.0))          # its front now points up, the top of its head away from you
    b = face_up.bounding_box()
    cut = b[5] - keep * (b[5] - b[2])
    half = face_up.trim_by_plane((0.0, 0.0, 1.0), cut)
    bits = sorted(half.decompose(), key=lambda p: -p.volume())
    half = bits[0].translate((0.0, 0.0, -cut))
    deep = half.bounding_box()[5]
    if most_deep and deep > most_deep:
        half = half.scale((1.0, 1.0, most_deep / deep))
    return half


def face_colours(face, s, folder, made):
    """The face (lying face up, flat back on the bed) split into the colours of the picture it was made from, the same
    way the big chain pendant does it: the picture is stretched over the face as seen from above, its biggest colour
    is the face itself and every other colour a skin `inlay` mm deep on top. Each colour gets a filament slot: the main
    one the head's slot, the rest the next slots the plaque and the name don't use.
    Returns (the face, [(slot, skin)], [(slot, colour)] or [] if the picture couldn't be used)."""
    from . import pendant
    from .pictures import worked_out
    b = face.bounding_box()
    size = max(b[3] - b[0], b[4] - b[1])
    pitch = max(0.25, size / 300)
    try:
        picture = worked_out(s, folder, made, size, int(s["colours"]))
        grid = pendant.top_heights(face, pitch)
        body, skins, main, match = pendant.coloured(face, picture, float(s["inlay"]), grid, pitch)
    except (ValueError, OSError, IndexError) as e:
        made.warnings.append(f"I couldn't colour the face from its picture ({e}), so it is one colour.")
        return face, [], []
    if match < 0.8:
        made.warnings.append(f"The picture and the face only line up {match * 100:.0f}%. For colours in the right places, use the very "
                             "picture the model was made from, with its front facing you.")
    head = int(s["head_slot"])
    free = [k for k in range(1, 9) if k not in (head, int(s["plaque_slot"]), int(s["name_slot"]))]
    slot_of = {main: head}                                  # (at most 6 colours, and 5 slots are always free)
    for (c, _), slot in zip(skins, free):
        slot_of[c] = slot
    colours = list(picture["palette"])
    return body, [(slot_of[c], part) for c, part in skins], [(slot, colours[c]) for c, slot in slot_of.items()]


def portrait_magnet(s, output, folder=None, bed=None):
    made = Made()
    try:
        head = sized(s["model"], folder, 100.0)
    except (ValueError, repair.RepairFailed) as e:
        made.warnings.append(str(e))
        return made
    w = float(s["width"])
    kind = s["plaque"]
    plaque_w, plaque_h = w / 0.6, max(30.0, 0.42 * w / 0.6 + 4)
    half = front_half(head, float(s["keep"]) / 100.0, float(s["deep"]) if s["flatter"] else None)
    hb = half.bounding_box()
    k = w / max(hb[3] - hb[0], 1e-6)
    half = half.scale((k, k, 1.0 if s["flatter"] else k))
    deep = half.bounding_box()[5]
    if not s["flatter"] and not 12.0 <= deep <= 20.0:
        half = half.scale((1.0, 1.0, float(np.clip(deep, 12.0, 20.0)) / deep))
    hb = half.bounding_box()
    outline = plaque_outline(kind, plaque_w, plaque_h)
    pb = outline.bounds()
    chin = pb[3] - 0.32 * (pb[3] - pb[1])                 # the head stands on the plaque's top third; the name goes below
    half = half.translate((-(hb[0] + hb[3]) / 2, chin - hb[1], 0.0))
    t = 6.0
    plaque = soft(outline, t, 0.0, 2.0)
    head_flat = half.project()
    room = outline.offset(-3.5, ROUND) - head_flat.offset(1.0, ROUND)
    room = room ^ CS.square((plaque_w, chin - pb[1] + 2.0)).translate((-plaque_w / 2, pb[1]))
    bits = sorted(room.decompose(), key=lambda p: -p.area()) if not room.is_empty() else []
    name, size = fitted_text(s["text"], s["font"], bits[0] if bits else room, 0.36 * plaque_h)
    if str(s["text"]).strip() and name.is_empty():
        made.warnings.append("The name doesn't fit on this plaque. Use fewer letters, or a wider head.")
    letters = makers.soft_letters(name, 1.2, t) if not name.is_empty() else M()
    # magnets in the back, under the plaque where there's room for them
    n = int(s["magnets"])
    pocket_d, pocket_t = magnet_size(s["magnet"])
    inside = outline.offset(-(pocket_d / 2 + 2.5), ROUND)
    ny = (pb[1] + pb[3]) / 2
    grid = [(x, y) for x in np.arange(pb[0], pb[2], 1.0) for y in np.arange(pb[1], pb[3], 1.0)
            if not (inside ^ CS.circle(0.2, 8).translate((float(x), float(y)))).is_empty()]
    spots = []
    if grid:
        g_ = np.array(grid)
        if n == 2:                                          # as far apart as they go, as level with the middle as they can be
            for side in (-1, 1):
                far = g_[np.argsort(side * g_[:, 0])[::-1][: max(1, len(g_) // 12)]]
                spots.append(tuple(far[np.argmin(np.abs(far[:, 1] - ny))]))
            if abs(spots[0][0] - spots[1][0]) < pocket_d + 2:
                spots = spots[:1]
        else:
            spots.append(tuple(g_[np.argmin(np.hypot(g_[:, 0], g_[:, 1] - ny))]))
    if len(spots) < n:
        made.warnings.append("There isn't room for every magnet pocket on this plaque; fewer were made.")
    for x, y in spots:
        plaque = plaque - magnet_pocket(x, y, s["magnet"], s["sealed"])
    plq, words = PLAQUE_COLOURS[kind]
    pairs = [(s["head_slot"], FACE), (s["plaque_slot"], plq), (s["name_slot"], words)]
    skins = []
    if s.get("colour"):                                     # the face in the picture's own colours, each a thin skin on top
        face, skins, picked = face_colours(half, s, folder, made)
        if picked:
            pairs = picked + pairs[1:]
    else:
        face = half
    made.add(int(s["head_slot"]), face - plaque, "the face")
    for slot, skin in skins:
        made.add(slot, skin - plaque, f"face colour {slot}")
    made.add(int(s["plaque_slot"]), plaque - letters, "plaque")
    made.add(int(s["name_slot"]), letters, "name")
    made.view = 0.35
    allb = np.array([p.bounding_box() for _, p, _ in made.solids])
    made.notes.append(f"A {PLAQUES[kind].split(' (')[0].lower()} plaque {allb[:, 3].max() - allb[:, 0].min():.0f} x "
                      f"{allb[:, 4].max() - allb[:, 1].min():.0f} mm with the front {s['keep']:g}% of your model on it, "
                      f"standing {allb[:, 5].max():.0f} mm off the fridge. It prints lying on its flat back, with no supports.")
    if not name.is_empty():
        made.notes.append(f"The name stands up 1.2 mm in its own colour, letters {size:.0f} mm tall.")
    magnet_notes(made, s["magnet"], len(spots), s["sealed"])
    if skins:
        made.notes.append(f"The face prints in {len(skins) + 1} colours from its picture: " + ", ".join(
            f"filament {slot}" for slot in sorted({int(s['head_slot'])} | {slot for slot, _ in skins})) +
            f". Each colour is a skin {float(s['inlay']):g} mm deep on the face, so the sides of raised parts show the face's main colour.")
    made.palette = palette(pairs)
    made.notes.append("Your model file isn't changed. For a face from a photo, the ChatGPT box above draws a caricature to turn "
                      "into a model with Tripo or Meshy.")
    return made


# ---------------------------------------------------------------------------------------------------------- fridge extras
EXTRAS = {"balloon": "Balloon on a curly string", "heart_balloon": "Heart balloon", "kite": "Kite with a tail",
          "speech": "Speech bubble", "thought": "Thought cloud", "star": "Star"}


def _wavy(x0, y0, x1, y1, waves, amp, n=80):
    pts = []
    for i in range(n + 1):
        u = i / n
        x, y = x0 + (x1 - x0) * u, y0 + (y1 - y0) * u
        nx, ny = -(y1 - y0), (x1 - x0)
        ln = math.hypot(nx, ny) or 1.0
        off = amp * math.sin(2 * math.pi * waves * u) * min(1.0, 4 * u)
        pts.append((x + off * nx / ln, y + off * ny / ln))
    return pts


def _star(r_out, r_in, n=5):
    pts = [((r_out if i % 2 == 0 else r_in) * math.sin(math.pi * i / n), (r_out if i % 2 == 0 else r_in) * math.cos(math.pi * i / n))
           for i in range(2 * n)]
    return makers.poly(pts)


def fridge_magnets(s, output, folder=None, bed=None):
    made = Made()
    size = float(s["size"])
    kind = s["shape"]
    side = 1.0 if s["side"] == "right" else -1.0
    _, pt = magnet_size(s["magnet"])
    t = max(4.5, pt + (SEAL_SKIN if s["sealed"] else 0.0) + 1.2)
    extra, raised, words_room = CS(), CS(), None
    if kind in ("balloon", "heart_balloon"):
        bw, bh = 0.6 * size, 0.62 * size
        body = (makers.heart(bw, bh) if kind == "heart_balloon" else makers.oval(bw, bh)).translate((0, size / 2 - bh / 2))
        knot_y = body.bounds()[1]
        knot = makers.poly([(-2.6, knot_y - 2.2), (2.6, knot_y - 2.2), (0.0, knot_y + 1.0)]).offset(0.6, ROUND)
        body = body + knot
        extra = thick_line(_wavy(0.0, knot_y - 2.0, side * 0.12 * size, -size / 2, 2.5, 0.06 * size), 2.2)
        shine = makers.oval(0.12 * bw, 0.2 * bh).rotate(-30 * side).translate((-side * 0.2 * bw, size / 2 - 0.32 * bh))
        raised = shine
    elif kind == "kite":
        kw, kh = 0.46 * size, 0.56 * size
        top = size / 2
        body = makers.poly([(0, top), (kw / 2, top - 0.38 * kh), (0, top - kh), (-kw / 2, top - 0.38 * kh)]).offset(-1.5, ROUND).offset(1.5, ROUND)
        raised = (thick_line([(0, top - 3), (0, top - kh + 3)], 2.0) + thick_line([(-kw / 2 + 3, top - 0.38 * kh), (kw / 2 - 3, top - 0.38 * kh)], 2.0)) ^ body.offset(-1.0, ROUND)
        tail_pts = _wavy(0.0, top - kh + 1.0, side * 0.15 * size, -size / 2 + 2, 1.5, 0.05 * size)
        extra = thick_line(tail_pts, 3.0)                    # one calm ribbon (the art director's review: no fiddly bows)
    elif kind == "speech":
        bw, bh = size, 0.6 * size
        body = makers.rounded_rect(bw, bh, 0.22 * bh).translate((0, 0.1 * size))
        b = body.bounds()
        tail = makers.poly([(side * 0.12 * bw, b[1] + 2), (side * 0.3 * bw, b[1] + 2), (side * 0.36 * bw, b[1] - 0.2 * bh)]).offset(0.8, ROUND)
        body = body + tail
        words_room = makers.rounded_rect(bw - 10, bh - 9, 0.15 * bh).translate((0, 0.1 * size))
    elif kind == "thought":
        bw, bh = size, 0.6 * size
        cy = 0.12 * size
        puffs = [(0, 0, 0.3), (-0.26, 0.04, 0.22), (0.26, 0.04, 0.22), (-0.14, 0.18, 0.2), (0.14, 0.18, 0.21), (-0.16, -0.12, 0.18),
                 (0.16, -0.12, 0.18)]
        body = CS.batch_boolean([CS.circle(r * bw, 64).translate((x * bw, cy + y * bw)) for x, y, r in puffs], ADD)
        b = body.bounds()
        trail = CS.circle(0.06 * bw, 48).translate((side * 0.28 * bw, b[1] - 0.04 * bw)) + CS.circle(0.04 * bw, 48).translate((side * 0.38 * bw, b[1] - 0.14 * bw))
        body = body + trail
        words_room = makers.oval(0.7 * bw, 0.42 * bw).translate((0, cy + 0.02 * bw))
    else:
        body = _star(size / 2, size / 4.4).offset(-1.8, ROUND).offset(1.8, ROUND)
        words_room = CS.circle(size / 4.4 - 2.0, 48)
    words = CS()
    if words_room is not None and str(s["text"]).strip():
        words, wsize = fitted_text(s["text"], s["font"], words_room, 0.22 * size)
        if words.is_empty():
            made.warnings.append("The words don't fit. Use fewer letters or a bigger magnet.")
    body = makers.centred(body) if kind not in ("balloon", "heart_balloon", "kite") else body
    piece = soft(body, t, 0.0, 1.6)
    strip = makers.soft_extrude(extra - body, 2.4, 0.0, 0.6) if not extra.is_empty() else M()
    # one magnet in the middle of the main shape (and one in a long string's end, so it lies flat)
    d, _ = magnet_size(s["magnet"])
    cx, cy, roomy = biggest_circle(body)                     # the roomiest spot of the main shape
    if roomy < d / 2 + 2.0:
        made.warnings.append("This shape is too small for the magnet. Make it bigger.")
    else:
        piece = piece - magnet_pocket(cx, cy, s["magnet"], s["sealed"])
    top_bits = (raised + words) if not (raised.is_empty() and words.is_empty()) else CS()
    letters = makers.soft_letters(top_bits ^ body.offset(-0.8, ROUND), 1.0, t) if not top_bits.is_empty() else M()
    made.add(int(s["body_slot"]), piece - letters, EXTRAS[kind].lower())
    made.add(int(s["line_slot"]), strip, "string" if kind != "kite" else "tail")
    made.add(int(s["line_slot"]), letters, "words" if not words.is_empty() else "detail")
    made.view = "top"
    made.notes.append(f"A {EXTRAS[kind].lower()} magnet about {size:g} mm, {t:g} mm thick, to go beside the family magnets. "
                      "It prints flat on its back with no supports.")
    if not strip.is_empty():
        made.notes.append("The string is a flat ribbon 2.2-2.5 mm wide that ends free, ready to sit by a figure's hand.")
    magnet_notes(made, s["magnet"], 1, s["sealed"])
    made.palette = palette([(s["body_slot"], EXTRA_COLOURS[kind]), (s["line_slot"], "#34383F")])
    return made


# ---------------------------------------------------------------------------------------------------------- bauble
def teardrop(r_hole, wall):
    """A hanging loop standing up in the x-z plane: a teardrop with its point up, so its inside rises at 45 degrees."""
    def drop(r):
        apex = r * math.sqrt(2.0)
        return CS.hull(CS.circle(r, 48) + CS.circle(0.05, 8).translate((0.0, apex)))
    ring = drop(r_hole + wall) - drop(r_hole)
    return ring


def bauble_cap(r, size=1.0):
    """A ribbed cap `r` mm in radius with a loop on top, sitting on z = 0 (its skirt goes down 2.5 mm below that)."""
    skirt, dome_h = 2.5, 0.75 * r
    profile = CS([[(0.0, -skirt), (r, -skirt), (r, 0.6), (0.92 * r, 1.4)] +
                  [(0.92 * r * math.cos(a), 1.4 + dome_h * math.sin(a)) for a in np.linspace(0.0, math.pi / 2, 12)[1:]]])
    cap = profile.revolve(72)
    for k in range(12):                                     # ribs: shallow round grooves round the skirt
        a = 2 * math.pi * k / 12
        cap = cap - M.cylinder(2.6 + skirt, 0.55, 0.55, 12).translate((r * math.cos(a), r * math.sin(a), -skirt - 0.1))
    hole = 2.5 * size
    loop = teardrop(hole, 2.2).extrude(2.6).translate((0.0, 0.0, -1.3)).rotate((90.0, 0.0, 0.0))
    lb = loop.bounding_box()
    loop = loop.translate((0.0, 0.0, 1.4 + dome_h - 0.8 - lb[2]))
    return cap + loop


def make_bauble(s, output, folder=None, bed=None):
    from . import extras
    made = Made()
    try:
        head = sized(s["model"], folder, 100.0)
    except (ValueError, repair.RepairFailed) as e:
        made.warnings.append(str(e))
        return made
    if s["from"] == "figure":
        head = sorted(extras.head_of(head)[0].decompose(), key=lambda p: -p.volume())[0]
    hb0 = head.bounding_box()
    k = float(s["height"]) / max(hb0[5] - hb0[2], 1e-6)
    head = head.scale((k, k, k))
    hb0 = head.bounding_box()
    head = head.translate((-(hb0[0] + hb0[3]) / 2, -(hb0[1] + hb0[4]) / 2, -hb0[2]))
    if float(s["tilt"]):
        head = head.rotate((float(s["tilt"]), 0.0, 0.0))
        b = head.bounding_box()
        head = head.translate((0.0, 0.0, -b[2]))
    head = floored(head, max(0.6, float(s["flat"])))
    crown = extras.crown_of(head)
    if crown is None:
        made.warnings.append("I couldn't find the top of this head. Try another model.")
        return made
    cx, cy = crown["at"][0], crown["at"][1]
    core = head ^ M.cylinder(500.0, 0.8, 0.8, 16).translate((cx, cy, -1.0))
    top = core.bounding_box()[5] if not core.is_empty() else head.bounding_box()[5]
    hb = head.bounding_box()
    r = float(np.clip(0.125 * (hb[3] - hb[0]), 6.0, 9.0)) * float(s["cap"]) / 100.0
    cap = bauble_cap(r).translate((cx, cy, top - 1.2))
    made.add(int(s["head_slot"]), head - cap, "head")
    made.add(int(s["cap_slot"]), cap, "bauble cap")
    made.palette = palette([(s["head_slot"], FACE), (s["cap_slot"], "#E3B341")])
    made.view = "front"
    made.notes.append(f"A bauble {head.bounding_box()[5] - head.bounding_box()[2] + 1.4 + 0.75 * r + 6:.0f} mm tall: your model with a ribbed cap "
                      f"{2 * r:.0f} mm across and a loop on top (a {5 * 1.0:g} mm hole for the ribbon or hook). The cap sinks into the head, so it "
                      "can't snap off, and is its own colour.")
    made.notes.append("Print it standing on its flat bottom. The loop's inside rises to a point, so it needs no support; an overhanging "
                      "chin may want a few tree supports.")
    return made


# ---------------------------------------------------------------------------------------------------------- money box
COINS = {"gbp2": ("£2 coin (28.4 mm)", 28.4, 2.5), "eur2": ("€2 coin (25.75 mm)", 25.75, 2.2),
         "usd25": ("US quarter (24.3 mm)", 24.26, 1.75), "aud2": ("Australian $2 (20.5 mm)", 20.5, 3.0),
         "own": ("My own coin", None, None)}


def cavity_of(solid, wall):
    """The inside of `solid`, `wall` mm in from its skin everywhere (None if there's no room)."""
    from scipy import ndimage
    from skimage import measure
    from . import printprep
    v, f = repair.from_manifold(solid)
    v = np.asarray(v, dtype=np.float64)
    longest = float(np.ptp(v, axis=0).max())
    pitch = max(longest / printprep.MOST_CELLS, wall / 5.0)
    grid, origin = repair._grid_solid(v, np.asarray(f), pitch)
    depth = ndimage.gaussian_filter(ndimage.distance_transform_edt(grid) * pitch, 0.7)
    if depth.max() <= wall + pitch:
        return None
    iv, jf, _, _ = measure.marching_cubes(depth, level=wall + 0.8 * pitch)
    try:
        inner = repair.to_manifold(iv * pitch + origin, np.asarray(jf, dtype=np.int64)[:, ::-1])
    except Exception:                                      # noqa: BLE001
        return None
    inner = inner ^ solid
    bits = sorted(inner.decompose(), key=lambda p: -p.volume())
    return bits[0] if bits and bits[0].volume() > 1.0 else None


def biggest_circle(cs):
    """The biggest circle inside a flat outline: (x, y, r)."""
    lo, hi = 0.0, 200.0
    for _ in range(18):
        mid = (lo + hi) / 2
        if cs.offset(-mid, ROUND).is_empty():
            hi = mid
        else:
            lo = mid
    core = cs.offset(-lo * 0.98, ROUND)
    b = core.bounds()
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, lo


def bayonet(D, floor, g, lugs=2):
    """The twist-lock: (the hole cut through the base and its collar inside, the collar added inside, the plug).
    Base at z = 0; `floor` is the base's thickness there. The plug pushes up through the hole, turns a quarter, and its
    lugs sit on the collar's top inside the box."""
    R = D / 2
    reach, lug_t, lug_w = 2.6, 2.0, math.radians(32.0)
    collar_top = max(floor, 4.5)
    collar = M.cylinder(collar_top, R + reach + 4.0, R + reach + 4.0, 96) - M.cylinder(collar_top + 2, R + g, R + g, 96).translate((0, 0, -1))
    # the hole: a 45-degree countersink at the bottom (the plug's rim sits flush in it), the bore, and a notch per lug
    sink = M.cylinder(1.6, R + 1.6 + g, R + g, 96).translate((0, 0, -0.001))
    hole = sink + M.cylinder(collar_top + 2.0, R + g, R + g, 96).translate((0, 0, -0.5))
    notch_cs = CS([[(0.0, 0.0)] + [((R + reach + g + 0.3) * math.cos(a), (R + reach + g + 0.3) * math.sin(a))
                                   for a in np.linspace(-lug_w / 2 - 0.08, lug_w / 2 + 0.08, 10)]])
    for k in range(lugs):
        hole = hole + notch_cs.extrude(collar_top + 2.0).translate((0, 0, -0.5)).rotate((0, 0, 360.0 * k / lugs))
    # stops on the collar top, so the lugs turn 80 degrees and no further
    stop_cs = CS([[(R + g + 0.3, -1.2), (R + reach + 3.0, -1.2), (R + reach + 3.0, 1.2), (R + g + 0.3, 1.2)]])
    stops = M.batch_boolean([stop_cs.extrude(lug_t + 0.6).translate((0, 0, collar_top)).rotate((0, 0, 360.0 * k / lugs + 16 + 80 + 4))
                             for k in range(lugs)], ADD)
    # the plug, as it sits in the box (its bottom flush with the base)
    plug = M.cylinder(1.6, R + 1.6, R, 96) + M.cylinder(collar_top + 0.5 + lug_t, R, R, 96)
    wedge = CS([[(0.0, 0.0)] + [((R + 10) * math.cos(a), (R + 10) * math.sin(a)) for a in np.linspace(-lug_w / 2, lug_w / 2, 10)]])
    lug_cs = (CS.circle(R + reach, 96) - CS.circle(R - 1.0, 96)) ^ wedge
    for k in range(lugs):
        plug = plug + lug_cs.extrude(lug_t).translate((0, 0, collar_top + 0.5)).rotate((0, 0, 360.0 * k / lugs))
    plug = plug - M.cylinder(collar_top + 4, R - 2.4, R - 2.4, 64).translate((0, 0, 2.0))         # a light cup, not a solid lump
    grip = M.cube((0.7 * D, 3.0, 2.4)).translate((-0.35 * D, -1.5, -0.01))                     # a coin or finger turns it
    plug = plug - grip
    return hole, collar + stops, plug, collar_top


def money_box(s, output, folder=None, bed=None):
    made = Made()
    try:
        solid = floored(sized(s["model"], folder, float(s["height"])), 1.0)
    except (ValueError, repair.RepairFailed) as e:
        made.warnings.append(str(e))
        return made
    name, coin_d, coin_t = COINS[s["coin"]]
    if coin_d is None:
        coin_d, coin_t, name = float(s["coin_d"]), float(s["coin_t"]), f"coins up to {float(s['coin_d']):g} mm"
    wall = float(s["wall"])
    cav = cavity_of(solid, wall)
    if cav is None:
        made.warnings.append(f"It is too thin to hollow with {wall:g} mm walls. Make it bigger or the walls thinner.")
        return made
    cb = cav.bounding_box()
    if min(cb[3] - cb[0], cb[4] - cb[1], cb[5] - cb[2]) < coin_d + 3:
        made.warnings.append(f"The inside is too small for a {coin_d:g} mm coin to fall in. Make it bigger.")
        return made
    # the plug: as big as the base allows, in the middle of the flattest part
    floor_cs = solid.slice(0.3)
    px, py, r_base = biggest_circle(floor_cs)
    D = float(np.clip(2 * (r_base - 2.6 - 4.5 - 1.5), 0.0, 45.0)) if s["plug"] == "auto" else float(s["plug"])
    if D < 22.0:
        made.warnings.append("The base is too small for a twist-lock plug. Make it bigger, or choose a model with a wider base.")
        return made
    g = max(0.35, gap() + 0.2)
    floor = float(cb[2])
    hole, collar, plug, collar_top = bayonet(D, floor, g)
    place = lambda m: m.translate((px, py, 0.0))                 # noqa: E731
    body = solid - cav + (place(collar) ^ solid)
    body = body - place(hole)
    # the coin slot: through the top, over the widest part of the inside
    L, W = coin_d + 2.5, coin_t + 1.5
    # the coin slot: on top (over the highest part of the inside wide enough for a coin: usually the head, as chubby
    # figure banks have it) or on the back (the rearmost spot of the widest part whose roof is level enough for the slot)
    from .joints import Body
    cv, cf = repair.from_manifold(cav)
    inside = Body(cv, cf)
    sx = sy = None
    if s["slot_at"] == "back":
        zs = np.linspace(cb[2] + 0.2 * (cb[5] - cb[2]), cb[2] + 0.7 * (cb[5] - cb[2]), 8)
        z_wide = max(zs, key=lambda z: biggest_circle(cav.slice(float(z)))[2])
        room = cav.slice(float(z_wide)).offset(-(L / 2 + 1.5), ROUND)
        if not room.is_empty():
            rb = room.bounds()
            spots = [(x, y) for y in np.arange(rb[3], rb[1], -2.0) for x in np.linspace((rb[0] + rb[2]) / 2 - 4, (rb[0] + rb[2]) / 2 + 4, 3)
                     if not (room ^ CS.circle(0.2, 8).translate((float(x), float(y)))).is_empty()]
            cy = biggest_circle(cav.slice(float(z_wide)))[1]
            behind = [(x, y) for x, y in spots if y >= cy + 0.25 * (rb[3] - cy)]
            best_up = -1.0
            for x, y in behind:                             # the highest roof in the back part that's level along the slot
                ends = np.array([(x - L / 2, y, z_wide), (x + L / 2, y, z_wide), (x, y, z_wide)])
                up = inside.reach(ends, np.tile([0.0, 0.0, 1.0], (3, 1)))
                if np.isfinite(up).all() and np.ptp(up) < 3.0 and up[2] > best_up:
                    sx, sy, best_up = float(x), float(y), float(up[2])
    if sx is None:
        zs = np.linspace(cb[2] + 0.55 * (cb[5] - cb[2]), cb[2] + 0.92 * (cb[5] - cb[2]), 10)
        best = None
        for z in zs:
            x, y, rr = biggest_circle(cav.slice(float(z)))
            if rr * 2 >= coin_t + 3 and (best is None or z > best[2]):
                best = (x, y, float(z), rr)
        if best is None:
            made.warnings.append("I couldn't find a place on top for the coin slot. Try another model.")
            return made
        sx, sy = best[0], best[1]
    probe = M.cylinder(500.0, 0.6, 0.6, 12).translate((sx, sy, -1.0))
    top = (solid ^ probe).bounding_box()[5]
    ceiling = (cav ^ probe).bounding_box()[5]
    slot_cs = makers.rounded_rect(L, W, W / 2)
    slot = slot_cs.extrude(top - ceiling + 4.0).translate((sx, sy, ceiling - 2.0))
    body = body - slot
    bits = sorted(body.decompose(), key=lambda p: -p.volume())
    body = bits[0]
    pb = plug.bounding_box()
    sb = body.bounding_box()
    plug_print = plug.rotate((180.0, 0.0, 0.0))
    ppb = plug_print.bounding_box()
    plug_print = plug_print.translate((sb[3] + 12.0 - ppb[0], -(ppb[1] + ppb[4]) / 2, -ppb[2]))
    made.add(int(s["body_slot"]), body, "money box")
    made.add(int(s["plug_slot"]), plug_print, "twist-lock plug")
    made.preview = [(int(s["body_slot"]), body, "money box"), (int(s["plug_slot"]), place(plug), "plug, in place")]
    made.palette = palette([(s["body_slot"], "#EADDBF"), (s["plug_slot"], "#3C9A96")])
    made.view = "front"
    made.notes.append(f"A money box {sb[3] - sb[0]:.0f} x {sb[4] - sb[1]:.0f} x {sb[5] - sb[2]:.0f} mm with {wall:g} mm walls, "
                      f"about {cav.volume() / 1000:.0f} cm3 inside. The coin slot on top is {L:.1f} x {W:.1f} mm, for {name}.")
    made.notes.append(f"The twist-lock plug in the base is {D:.0f} mm across: push it up into the hole, then turn it a quarter turn "
                      f"until it stops. To get the coins out, turn it back and pull. The air round it is {g:.2f} mm (your push fit plus a little).")
    made.notes.append("Print the box standing on its base and the plug upside down (its lugs on the bed), both with no supports. "
                      "The inside's roof may droop a little where nobody can see it.")
    made.notes.append("Your model file isn't changed.")
    return made


# ---------------------------------------------------------------------------------------------------------- edge sitter
SITTER_SIZES = {"40": "Small (40 mm tall)", "55": "Medium (55 mm tall)", "75": "Large (75 mm tall)"}
PLA_G_CM3 = 1.24 * 0.35      # a printed part with walls and 15-20% infill weighs about this much per cm3 of its shape


def seat_of(solid):
    """Where a seated figure sits: (the seat's height, the front edge of the seat: the backs of the knees, y). The figure
    faces -y. Behind the knees the lowest point is the bottom; in front the legs hang lower."""
    b = solid.bounding_box()
    ys = np.linspace(b[1] + 0.5, b[4] - 0.5, 60)
    lows = []
    for y in ys:
        strip = solid ^ M.cube((b[3] - b[0] + 2, 1.0, b[5] - b[2] + 2)).translate((b[0] - 1, y - 0.5, b[2] - 1))
        lows.append(strip.bounding_box()[2] if not strip.is_empty() else np.nan)
    lows = np.array(lows)
    ok = np.isfinite(lows)
    back = ys > np.nanmedian(ys[ok])
    seat = float(np.nanmin(np.where(back & ok, lows, np.nan)))
    hanging = ok & (lows < seat - 3.0)
    if not hanging.any():
        return seat, None
    knee = float(ys[hanging].max())                     # the furthest-back spot where legs still hang below the seat
    return seat, knee


def edge_sitter(s, output, folder=None, bed=None):
    made = Made()
    try:
        fig = sized(s["model"], folder, float(s["size"]))
    except (ValueError, repair.RepairFailed) as e:
        made.warnings.append(str(e))
        return made
    seat, knee = seat_of(fig)
    b = fig.bounding_box()
    if knee is None:
        made.warnings.append("This figure isn't sitting with its legs hanging down, so it can't hook over an edge. Choose a seated "
                             "figure (ChatGPT can draw one: 'sitting on a ledge, legs dangling').")
        return made
    knee += 0.6
    seat += 0.6
    tall = seat - b[2] + 20.0
    shelf = M.cube((b[3] - b[0] + 20, b[4] - knee + 20, tall)).translate((b[0] - 10, knee, seat - tall))
    hooked = fig - shelf
    top = hooked.trim_by_plane((0.0, 0.0, 1.0), seat)
    legs = hooked.trim_by_plane((0.0, 0.0, -1.0), -seat)
    leg_bits = [p for p in legs.decompose() if p.volume() > 5.0]
    # balance: the weight must sit behind the edge (over the shelf), or it tips forward
    import trimesh
    com_y = float(trimesh.Trimesh(*repair.from_manifold(hooked), process=False).center_mass[1])
    weight = sum(p.volume() for p in [top] + leg_bits) / 1000 * PLA_G_CM3
    tb = top.bounding_box()
    pocket = None
    if com_y < knee + 2.0 or s["weight"]:
        # a hidden pocket for a coin or steel balls, in the seat behind the edge (covered by the shelf when it sits)
        seat_cs = top.slice(seat + 0.3) - CS.square((400, 400)).translate((-200, knee - 400 + 4.0))
        if not seat_cs.is_empty():
            x, y, rr = biggest_circle(seat_cs)
            pr = min(11.0, rr - 1.6)
            if pr >= 6.0:
                deep = min(8.0, 0.6 * (tb[5] - seat))
                pocket = M.cylinder(deep, pr, pr, 64).translate((x, y, seat - 0.01))
                top = top - pocket
                made.notes.append(f"A hidden pocket {2 * pr:.0f} mm across and {deep:.0f} mm deep is in the seat, behind the edge: "
                                  "push in a coin or a few steel balls with a dab of glue, so the figure leans back onto the shelf.")
    if com_y < knee + 2.0:
        made.notes.append(f"Its weight sits {knee - com_y:.0f} mm in front of the edge, so on its own it would tip forward. "
                          + ("The pocket's weight fixes that." if pocket is not None else "Add a dab of blu-tack under the seat."))
    else:
        made.notes.append("Its weight sits behind the edge, over the shelf, so it won't tip forward.")
    # the legs print as their own part (cut face down), joined to the seat by pins
    pins, holes = [], M()
    pd, pl = 3.0, 5.0
    fit = gap()
    for p in leg_bits:
        cs = p.slice(seat - 0.3)
        if cs.is_empty():
            continue
        x, y, rr = biggest_circle(cs)
        if rr < pd / 2 + 1.0:
            continue
        holes = holes + M.cylinder(2 * pl + 1.0, pd / 2 + fit, pd / 2 + fit, 32).translate((x, y, seat - pl - 0.5))
        pins.append(M.cylinder(2 * pl, pd / 2, pd / 2, 32))
    top, legs_part = top - holes, (M.batch_boolean(leg_bits, ADD) if leg_bits else M()) - holes
    made.add(int(s["slot"]), top.translate((0.0, 0.0, -seat)), "figure (prints sitting on its seat)")
    if not legs_part.is_empty():
        lp = legs_part.rotate((180.0, 0.0, 0.0))
        lb = lp.bounding_box()
        made.add(int(s["slot"]), lp.translate((tb[3] + 10 - lb[0], 0.0, -lb[2])), "legs (print cut face down)")
    for n, pin in enumerate(pins):
        pin_flat = pin.rotate((0.0, 90.0, 0.0))
        pb_ = pin_flat.bounding_box()
        made.add(int(s["slot"]), pin_flat.translate((tb[0] - pb_[3] - 6, tb[1] + n * 6 - pb_[1], -pb_[2])), f"pin {n + 1}")
    made.preview = [(int(s["slot"]), hooked, "your figure, hooked over the edge"),
                    (8, M.cube((b[3] - b[0] + 30, 40, 18)).translate((b[0] - 15, knee + 0.3, seat - 18.3)), "the shelf or monitor (not printed)")]
    made.view = 0.8
    made.notes.append(f"A sitter {float(s['size']):g} mm tall (about {weight:.0f} g printed): its seat is flat and the backs of its knees "
                      "make a step, so it hooks over a monitor, shelf or mirror edge with its legs hanging in front.")
    made.notes.append(f"It's in two parts so both print with no supports: the figure sitting on its seat, and the legs upside down on their "
                      f"cut face. {len(pins)} pin{'s' if len(pins) != 1 else ''} {pd:g} mm thick line{'s' if len(pins) == 1 else ''} them up "
                      f"(holes {fit:g} mm bigger, your push fit); add a drop of glue.")
    made.notes.append("Your model file isn't changed.")
    return made


# ---------------------------------------------------------------------------------------------------------- low poly
def low_poly(s, output, folder=None, bed=None):
    made = Made()
    try:
        solid = floored(sized(s["model"], folder, float(s["height"])), 1.0)
    except (ValueError, repair.RepairFailed) as e:
        made.warnings.append(str(e))
        return made
    facet = float(s["facet"]) if s["facet_mm"] else float(np.clip(float(s["height"]) / 7.0, 6.0, 18.0))
    v, f = repair.from_manifold(solid)
    import trimesh
    mesh = trimesh.Trimesh(v, f, process=False)
    target = int(np.clip(mesh.area / (0.45 * facet * facet), 60, 3000))
    poly = None
    for tries in range(4):
        import fast_simplification                        # (pressed harder than the usual simplifier, to really reach big facets)
        dv, df = fast_simplification.simplify(np.ascontiguousarray(v, dtype=np.float32), np.ascontiguousarray(f, dtype=np.int32),
                                              target_count=target, agg=7)
        dv, df = np.asarray(dv, dtype=np.float64), np.asarray(df, dtype=np.int64)
        try:
            cand = repair.to_manifold(dv, df)
            if repair.manifold_ok(cand):
                poly = cand
                break
        except Exception:                                  # noqa: BLE001
            pass
        target = int(target * 1.4)
    if poly is None:
        made.warnings.append("I couldn't turn this model into big flat facets. Try a smaller facet size.")
        return made
    poly = floored(poly, 0.4)
    pv, pf = repair.from_manifold(poly)
    pm = trimesh.Trimesh(pv, pf, process=False)
    pm.merge_vertices()                                     # (so neighbouring facets know each other)
    n_col = int(s["colours"])
    # colour by the lie of the land, not facet by facet: each facet's upward-ness is averaged with its neighbours' a few
    # times, so the colours come in calm patches (the art direction: no confetti)
    nz = pm.face_normals[:, 2].copy()
    adj = pm.face_adjacency
    for _ in range(14):
        tot, cnt = nz.copy(), np.ones(len(nz))
        np.add.at(tot, adj[:, 0], nz[adj[:, 1]])
        np.add.at(tot, adj[:, 1], nz[adj[:, 0]])
        np.add.at(cnt, adj[:, 0], 1)
        np.add.at(cnt, adj[:, 1], 1)
        nz = tot / cnt
    # light facets face up, darker ones face down: the light falls from above (a few bands, one accent facet)
    edges = np.quantile(nz, np.linspace(0, 1, n_col + 1)[1:-1]) if n_col > 1 else []
    band = np.digitize(nz, edges)                            # 0 = facing down most ... n_col-1 = facing up most
    group = (n_col - 1) - band                               # colour 1 = the lightest
    if s["accent"]:
        b = pm.bounds
        aim = np.array([(b[0][0] + b[1][0]) / 2, b[0][1], b[0][2] + 0.78 * (b[1][2] - b[0][2])])
        front = pm.face_normals[:, 1] < -0.4
        big = pm.area_faces > np.median(pm.area_faces) * 0.8
        cand = np.nonzero(front & big)[0]
        if len(cand):
            acc = cand[np.argmin(np.linalg.norm(pm.triangles_center[cand] - aim, axis=1))]
            group[acc] = n_col                                # its own colour
    # each facet gets a thin layer of its colour under it: the visible faces are exact, the core is the main colour
    t = 1.2
    layers = {}
    for gi in np.unique(group):
        prisms = []
        for fi in np.nonzero(group == gi)[0]:
            tri = pm.triangles[fi]
            nrm = pm.face_normals[fi]
            inner = tri - nrm * t
            pts = np.vstack([tri + nrm * 0.6, inner])         # (reaching out past the skin: no paper-thin seams)
            try:
                prisms.append(M.hull_points(pts))
            except Exception:                              # noqa: BLE001
                continue
        if prisms:
            layers[int(gi)] = M.batch_boolean(prisms, ADD)
    used = M()
    order = sorted(layers, key=lambda k: -1 if k == n_col else k)
    core_slot = int(s["first_slot"]) + min(n_col - 1, 1)
    for gi in order:
        part = (layers[gi] ^ poly) - used
        used = used + layers[gi]
        slot = int(s["accent_slot"]) if gi == n_col else int(s["first_slot"]) + gi
        made.add(slot, part, "accent facet" if gi == n_col else f"colour {gi + 1}")
    made.add(core_slot, poly - used, "inside")
    made.palette = palette([(int(s["first_slot"]) + i, c) for i, c in enumerate(LOW_POLY[n_col]) if int(s["first_slot"]) + i <= 8]
                           + [(s["accent_slot"], "#E6B93F")])
    made.view = "front"
    made.notes.append(f"Your model as {len(pf)} flat facets (about {facet:.0f} mm each) in {n_col} colour{'s' if n_col != 1 else ''}"
                      + (" and one bright accent facet" if s["accent"] else "") + ": the lightest faces up, the darkest faces down, "
                      "as if lit from above. It prints standing on its flat bottom.")
    made.notes.append("Your model file isn't changed.")
    return made


# ---------------------------------------------------------------------------------------------------------- best way up
SUPPORT_SHARE = 0.35         # a support takes about this share of the plastic of a solid column of its size


def support_estimate(mesh):
    """How much support this mesh would need standing as it is: (support volume mm3, overhang area mm2)."""
    nz = mesh.face_normals[:, 2]
    zmin = mesh.bounds[0][2]
    c = mesh.triangles_center
    over = (nz < -math.cos(math.radians(45.0))) & (c[:, 2] > zmin + 0.4)
    area = mesh.area_faces[over] * -nz[over]                 # the area seen from below
    return float((area * (c[over, 2] - zmin)).sum() * SUPPORT_SHARE), float(area.sum())


def ways_up():
    """The directions to try as 'down': the six faces, the twelve edges and the eight corners."""
    out = []
    for x in (-1, 0, 1):
        for y in (-1, 0, 1):
            for z in (-1, 0, 1):
                if (x, y, z) != (0, 0, 0):
                    v = np.array([x, y, z], dtype=float)
                    out.append(v / np.linalg.norm(v))
    return out


def turn_to(down):
    """A rotation (3x3) that points `down` at -z."""
    down = np.asarray(down, dtype=float)
    target = np.array([0.0, 0.0, -1.0])
    c = float(down @ target)
    if c > 1 - 1e-9:
        return np.eye(3)
    if c < -1 + 1e-9:
        return np.diag([1.0, -1.0, -1.0])
    axis = np.cross(down, target)
    s_ = np.linalg.norm(axis)
    axis = axis / s_
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + K * s_ + K @ K * (1 - c)


def best_way_up(s, output, folder=None, bed=None):
    import trimesh
    made = Made()
    try:
        solid = sized(s["model"], folder, float(s["height"]))
    except (ValueError, repair.RepairFailed) as e:
        made.warnings.append(str(e))
        return made
    v, f = repair.from_manifold(solid)
    base = trimesh.Trimesh(v, f, process=False)
    vol = float(solid.volume())
    tried = []
    for d in ways_up():
        R = turn_to(d)
        m = trimesh.Trimesh(base.vertices @ R.T, base.faces, process=False)
        sup, area = support_estimate(m)
        model_plastic = vol * 0.35
        tried.append((sup / (sup + model_plastic), d, R))
    tried.sort(key=lambda t: t[0])
    as_is = next(t for t in tried if np.allclose(t[1], [0, 0, -1]))
    share, d, R = tried[0]
    turned = solid.transform(np.column_stack([R, np.zeros(3)]).tolist())
    tb = turned.bounding_box()
    turned = floored(turned.translate((-(tb[0] + tb[3]) / 2, -(tb[1] + tb[4]) / 2, -tb[2])), 0.5)    # a flat patch to stand on
    made.add(int(s["slot"]), turned, "your model, the best way up")
    made.view = "front"
    made.notes.append(f"Standing as it came, about {100 * as_is[0]:.0f}% of the print would be supports. Laid the best way (shown), about "
                      f"{100 * share:.0f}%.")
    others = [t for t in tried[1:] if not np.allclose(t[1], d)][:2]
    if others:
        made.notes.append("The next best ways: " + ", ".join(f"about {100 * t[0]:.0f}%" for t in others) + ".")
    if share > 0.12:
        made.notes.append("Even the best way needs a lot of supports. Cutting it in two (Model splitter, 'In two, where I choose', at the "
                          "neck or the waist) and printing each half on its cut face usually needs far fewer.")
    made.notes.append("These are estimates from the shape alone (overhangs steeper than 45 degrees and how high they are); your slicer "
                      "has the last word. Your model file isn't changed.")
    return made


# ---------------------------------------------------------------------------------------------------------- head on a body
def _below_neck(figure):
    """A figure without its head: everything below its neck (or, with no neck to see, the lower two thirds), cut flat."""
    from . import limbs
    neck = limbs.find_neck(figure)
    if neck is not None:
        axis, at = np.array(neck["axis"], dtype=float), np.array(neck["at"], dtype=float)
        body = figure.trim_by_plane(tuple(float(v) for v in -axis), -float(axis @ at))
        found = True
    else:
        b = figure.bounding_box()
        body = figure.trim_by_plane((0, 0, -1), -(b[2] + 0.66 * (b[5] - b[2])))
        found = False
    return sorted(body.decompose(), key=lambda p: -p.volume())[0], found


def head_on_body(s, output, folder=None, bed=None):
    from . import extras, necks
    made = Made()
    try:
        model = sized(s["model"], folder, 100.0)
        body = sized(s["body_model"], folder, 100.0)
    except (ValueError, repair.RepairFailed) as e:
        made.warnings.append(str(e))
        return made
    # the head: a head model, or the head of a whole figure; its neck cut flat
    if s["from"] == "figure":
        head, found = extras.head_of(model)
        head = sorted(head.decompose(), key=lambda p: -p.volume())[0]
        if not found:
            made.notes.append("I couldn't see a neck on the head's model, so I took the top third as the head.")
    else:
        head = model
    # the body: cut its head off (if it has one) or flatten the top of its neck stump
    if s["body_from"] == "figure":
        body, found = _below_neck(body)
        if not found:
            made.notes.append("I couldn't see a neck on the body's model, so I cut it two thirds of the way up.")
    else:
        bb = body.bounding_box()
        body = body.trim_by_plane((0, 0, -1), -(bb[5] - 0.04 * (bb[5] - bb[2])))
    body_h = float(s["height"])
    bb = body.bounding_box()
    k = body_h / max(bb[5] - bb[2], 1e-6)
    body = body.scale((k, k, k))
    bb = body.bounding_box()
    body = body.translate((-(bb[0] + bb[3]) / 2, -(bb[1] + bb[4]) / 2, -bb[2]))
    top = body.bounding_box()[5]
    head_h = 0.82 * body_h * float(s["head"]) / 100.0
    hb = head.bounding_box()
    k = head_h / max(hb[5] - hb[2], 1e-6)
    head = head.scale((k, k, k))
    hb = head.bounding_box()
    head = floored(head.translate((-(hb[0] + hb[3]) / 2, -(hb[1] + hb[4]) / 2, -hb[2])), max(0.6, 0.06 * head_h))
    # one standard size that leaves a wall in both necks
    fit = gap()
    hx, hy, h_r = biggest_circle(head.slice(0.3))
    bx, by, b_r = biggest_circle(body.slice(top - 0.3))
    size = s["size"]
    if size == "auto":
        size = necks.size_for(min(h_r, b_r), fit, 0.35 * body_h)
    elif necks.POSTS[size][0] / 2 + fit + necks.WALL > min(h_r, b_r):
        made.warnings.append(f"The neck is only {2 * min(h_r, b_r):.0f} mm across: a {necks.POST_WORDS[size].lower()} leaves too thin a "
                             "wall. Choose a smaller neck size, or make it bigger.")
    head = head - necks.post(size, fit=fit, turn=s["turn"]).translate((hx, hy, -0.01))
    body = body + necks.post(size, turn=s["turn"]).translate((bx, by, top - 0.01))
    made.add(int(s["body_slot"]), body, "body (prints standing up)")
    bb = body.bounding_box()
    hb = head.bounding_box()
    made.add(int(s["head_slot"]), head.translate((bb[3] + 10.0 - hb[0], 0.0, 0.0)), "head (prints on its neck)")
    on = head.translate((bx - hx, by - hy, top - 0.3))
    made.preview = [(int(s["body_slot"]), body, "body"), (int(s["head_slot"]), on, "head, on")]
    made.view = "front"
    made.notes.append(f"Your head on your body: {body_h:g} mm of body and a {head_h:.0f} mm head, {top + head_h:.0f} mm in all. Both "
                      "print standing up; an AI model may want a few tree supports under its arms or chin (try Best way up).")
    made.notes.append(f"Neck size: {necks.POST_WORDS[size]}. The head's socket is {fit:g} mm bigger than the post all round (your push "
                      f"fit), so the head pushes on and {'turns' if s['turn'] else 'stays facing forwards (the post has a flat side)'}. "
                      f"Any head with a {size} socket fits any {size} body made here, so one body can take many heads.")
    made.notes.append("Make both from pictures: the ChatGPT boxes above have ready prompts for a head and for a body with no head. "
                      "Your model files aren't changed.")
    return made


# ---------------------------------------------------------------------------------------------------------- the templates
MODEL = lambda default="sample:bear", label="Your model (from Tripo or Meshy)": F("model", label, "model", default)    # noqa: E731
PICTURE = lambda subject: F("picture", "A picture to make the model from (ChatGPT draws it; Tripo or Meshy makes the model)",   # noqa: E731
                           "picture", "sample:bear", subject=subject)
# each tool's own kind of picture for Tripo or Meshy, if ChatGPT hasn't written it looks (looks.json) yet
STYLE_FOR = {
    "portrait_magnet": HEAD_STYLE.replace("front three-quarter view", "straight-on front view"),
    "make_bauble": ("A round, chubby head only, front three-quarter view, with a short plain neck: big friendly eyes as shallow shapes, "
                    "hair (and any hat) as one solid mass, chunky softly rounded shapes, matte vinyl-toy look. One subject, centred, plain "
                    "white background, soft even light, no text, no thin or floating parts."),
    "money_box": ("A chubby character sitting on its own round bottom, compact like a piggy bank, front three-quarter view: round body, "
                  "short folded legs, arms close to the body, a big head joined firmly to the body. One solid piece, thick simple shapes, "
                  "matte vinyl-toy look, plain white background, soft even light, no text, no thin or floating parts."),
    "edge_sitter": ("A chubby cartoon figure sitting on a ledge, seen from the front three-quarter, its thighs level and its lower legs "
                    "hanging straight down over the edge, hands on its lap or holding something against its chest, a big head (about "
                    "45% of its height). One solid piece, thick simple shapes, matte vinyl-toy look, plain white background, soft even "
                    "light, no text, no thin or floating parts."),
}

TEMPLATES = {
    "head_on_body": {
        "title": "Head on a body", "group": GROUP, "outputs": ["3d"], "build": head_on_body, "needs_folder": True,
        "picture_style": HEAD_STYLE,
        "about": "Put any head on any body: both come from pictures (ChatGPT draws them, Tripo or Meshy makes the models), and "
                 "Articulator cuts the necks flat and adds a standard fitting in three sizes, so any head fits any body.",
        "fields": [F("picture", "The head's picture (ChatGPT draws it; Tripo or Meshy makes the model)", "picture", "sample:bear",
                     subject="a smiling boy with curly brown hair and freckles"),
                   MODEL("sample:pup", "The head (your model from Tripo or Meshy)"),
                   CHOICE("from", "The head's model is", "figure", HEAD_FROM),
                   F("body_picture", "The body's picture (no head)", "picture", "sample:bear",
                     subject=BODY_SUBJECTS["chef"], style=BODY_STYLE,
                     subjects={k.capitalize(): v for k, v in BODY_SUBJECTS.items()}),
                   F("body_model", "The body (your model from Tripo or Meshy)", "model", "sample:sitter"),
                   CHOICE("body_from", "The body's model is", "figure", {"figure": "A whole figure (I cut its head off)",
                                                                         "body": "A body with no head (I flatten its neck)"}),
                   MM("height", "Body height (without the head)", 55, 35, 150, step=5),
                   F("head", "Head size (%)", "number", 100, min=60, max=140, step=5),
                   CHOICE("size", "Neck size", "auto", {"auto": "To fit the necks", "S": "Small (6 mm post)", "M": "Medium (8 mm post)",
                                                        "L": "Large (11 mm post)"}),
                   CHECK("turn", "Let the head turn", False),
                   SLOT("head_slot", "Head colour", 1), SLOT("body_slot", "Body colour", 2)]},
    "portrait_magnet": {
        "title": "Portrait magnet", "group": GROUP, "outputs": ["3d"], "build": portrait_magnet, "needs_folder": True,
        "about": "The front half of a head (a person or a pet, from Tripo or Meshy) on a name plaque: a bar, a bone, a fish, a heart or "
                 "a bow tie, the face coloured from the picture it was made from. Magnets go in the back, sealed in if you like. "
                 "It prints flat with no supports.",
        "picture_style": STYLE_FOR["portrait_magnet"],
        "fields": [F("picture", "The picture (ChatGPT draws it; Tripo or Meshy makes the model; the face is coloured from it)", "picture",
                     "sample:bear_colour", subject="my golden labrador, a happy dog with floppy ears"),
                   MODEL(), CHECK("colour", "Colour the face from its picture", True),
                   when(F("colours", "Face colours", "number", 3, min=2, max=6, step=1), colour=[True]),
                   when(MM("inlay", "How deep the colours go", 1.2, 0.6, 3, step=0.2), colour=[True]),
                   CHOICE("plaque", "Plaque", "bone", PLAQUES),
                   makers.TEXT("Bart", "Name"), makers.FONT(NAME_FONT),
                   MM("width", "Head width", 42, 25, 80, step=1),
                   F("keep", "How much of the head to keep (% from the front)", "number", 50, min=30, max=70, step=5),
                   CHECK("flatter", "Squash it flatter", False),
                   when(MM("deep", "No deeper than", 12, 5, 25, step=1), flatter=[True]),
                   CHOICE("magnets", "Magnets", "2", {"1": "One", "2": "Two"}), CHOICE("magnet", "Magnet size", "10x2", MAGNETS),
                   CHECK("sealed", "Seal the magnets inside (pause the print)", False),
                   SLOT("head_slot", "Head colour", 1), SLOT("plaque_slot", "Plaque colour", 2), SLOT("name_slot", "Name colour", 3)]},
    "fridge_magnets": {
        "title": "Fridge family extras", "group": GROUP, "outputs": ["3d"], "build": fridge_magnets,
        "about": "Magnets to go with the family's portrait magnets: a balloon on a curly string, a heart balloon, a kite with a tail, "
                 "a speech bubble or thought cloud with a message, a star. Flat, no supports.",
        "fields": [CHOICE("shape", "Shape", "balloon", EXTRAS), makers.TEXT("Hi!", "Message (for bubbles, clouds and stars)"),
                   makers.FONT(NAME_FONT), MM("size", "Size", 60, 35, 110, step=5),
                   CHOICE("side", "The string or tail goes", "right", {"right": "To the right", "left": "To the left"}),
                   CHOICE("magnet", "Magnet size", "10x2", MAGNETS), CHECK("sealed", "Seal the magnet inside (pause the print)", False),
                   SLOT("body_slot", "Main colour", 1), SLOT("line_slot", "String, tail and words", 2)]},
    "make_bauble": {
        "title": "Make it a bauble", "group": GROUP, "outputs": ["3d"], "build": make_bauble, "needs_folder": True,
        "about": "A ribbed bauble cap with a hanging loop on top of any head, sunk in so it can't snap off, in its own colour. "
                 "Put a Santa hat or antlers on it first with Hat for a figure.",
        "picture_style": STYLE_FOR["make_bauble"],
        "fields": [PICTURE("a smiling girl with long brown hair"), MODEL("sample:pup"), CHOICE("from", "The model is", "figure", HEAD_FROM),
                   MM("height", "Height (without the cap)", 60, 30, 150, step=5),
                   F("cap", "Cap size (%)", "number", 100, min=60, max=150, step=10),
                   F("tilt", "Tip the head back (degrees)", "number", 0, min=-30, max=30, step=5),
                   MM("flat", "Flatten the bottom", 1.5, 0.5, 15, step=0.5),
                   SLOT("head_slot", "Head colour", 1), SLOT("cap_slot", "Cap colour", 2)]},
    "money_box": {
        "title": "Make it a money box", "group": GROUP, "outputs": ["3d"], "build": money_box, "needs_folder": True,
        "about": "Any model hollowed into a money box: a coin slot on top sized to your biggest coin, and a twist-lock plug in the base "
                 "so the coins come out. Two parts, no supports.",
        "picture_style": STYLE_FOR["money_box"],
        "fields": [PICTURE("a chubby pink piggy with a curly tail"), MODEL("sample:piggy"), MM("height", "Height", 120, 70, 250, step=5),
                   CHOICE("coin", "Biggest coin", "gbp2", {k: v[0] for k, v in COINS.items()}),
                   when(MM("coin_d", "Coin width", 28.4, 15, 45, step=0.1), coin=["own"]),
                   when(MM("coin_t", "Coin thickness", 2.5, 1, 5, step=0.1), coin=["own"]),
                   CHOICE("slot_at", "Coin slot", "top", {"top": "On top (the top of its head)", "back": "On its back"}),
                   MM("wall", "Wall thickness", 2.4, 1.6, 5, step=0.2),
                   CHOICE("plug", "Plug size", "auto", {"auto": "As big as the base allows", "30": "30 mm", "35": "35 mm", "40": "40 mm"}),
                   SLOT("body_slot", "Box colour", 1), SLOT("plug_slot", "Plug colour", 2)]},
    "edge_sitter": {
        "title": "Edge sitter", "group": GROUP, "outputs": ["3d"], "build": edge_sitter, "needs_folder": True,
        "about": "A sitting figure that hooks over the top of a monitor, a shelf or a mirror with its legs hanging in front: a flat seat, "
                 "a step behind the knees, a balance check with a hidden weight pocket, in parts that print with no supports.",
        "picture_style": STYLE_FOR["edge_sitter"],
        "fields": [PICTURE("a smiling grandma with grey curly hair and glasses, holding a red heart"),
                   MODEL("sample:sitter", "Your seated figure (from Tripo or Meshy)"),
                   CHOICE("size", "Size", "55", SITTER_SIZES), CHECK("weight", "Always add the weight pocket", False),
                   SLOT("slot", "Colour", 1)]},
    "low_poly": {
        "title": "Low-poly sculpture", "group": GROUP, "outputs": ["3d"], "build": low_poly, "needs_folder": True,
        "about": "Any model as big flat facets in 2 to 6 colours, the lightest facing up and the darkest facing down, with one bright "
                 "accent facet. Tidies a fuzzy AI model into a clean, modern piece.",
        "fields": [MODEL("sample:piggy"), MM("height", "Height", 100, 40, 250, step=5),
                   F("colours", "Colours", "number", 3, min=2, max=6, step=1), CHECK("accent", "One bright accent facet", True),
                   CHECK("facet_mm", "Choose the facet size myself", False),
                   when(MM("facet", "Facet size", 10, 4, 25, step=1), facet_mm=[True]),
                   SLOT("first_slot", "Lightest colour (the rest follow it)", 1), SLOT("accent_slot", "Accent colour", 8)]},
    "best_way_up": {
        "title": "Best way up (fewer supports)", "group": GROUP, "outputs": ["3d"], "build": best_way_up, "needs_folder": True,
        "about": "Tries every way of lying your model on the bed and shows the one that needs the fewest supports, with how much of "
                 "the print they'd be (like 24% against 2%).",
        "fields": [MODEL("sample:pup"), MM("height", "Height", 100, 20, 300, step=5), SLOT("slot", "Colour", 1)]},
}


def _join_library():
    makers.TEMPLATES.update(TEMPLATES)
    if GROUP not in makers.GROUPS:
        makers.GROUPS.append(GROUP)


_join_library()
