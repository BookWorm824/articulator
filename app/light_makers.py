"""Group C makers, part 1: pictures and light (training plan, 27 November 2026).

  line_picture    a photo as see-through wall art made only of lines: thick where it's dark, thin where it's light
  light_box       a secret light box: a line drawing in daylight; light it from behind and a hidden picture and words appear
  shadow_light    a stencil disc over a bought 60 mm LED puck throws a silhouette on the ceiling or wall, the name in front
  rib_sculpture   any model as thin standing ribs on a plaque, like a sliced sculpture, in two colours
  light_sign      a name or picture on a thin white face that glows, on a back box for an LED strip or puck

All flat or geometric pieces, so they're made by code (the owner's rule: only what looks good made that way). Art direction:
research/group-c-art-direction.md. Every piece prints flat with no supports; fits use the printer's own push fit.
"""
from __future__ import annotations

import math

import manifold3d
import numpy as np

from . import calibrate, makers, text2d
from .makers import CHECK, CHOICE, MM, SLOT, F, Made, when

M = manifold3d.Manifold
CS = manifold3d.CrossSection
ADD = manifold3d.OpType.Add
ROUND = manifold3d.JoinType.Round
GROUP = "Pictures and photos"
FONT = "Fredoka Bold"


def fit():
    return float(calibrate.current()["fit"])


def palette(pairs):
    from . import colors
    out = list(colors.SLOT_COLORS[:8])
    for slot, colour in pairs:
        out[int(slot) - 1] = colour
    return out


def outline(kind, size):
    """A frame or plaque outline `size` mm across, centred on 0, 0."""
    if kind == "circle":
        return CS.circle(size / 2, 128)
    if kind == "hexagon":
        return CS.circle(size / 2, 6).rotate(30.0)
    if kind == "heart":
        return makers.heart(size, size * 0.92)
    if kind == "shield":
        w, h = size, size * 1.1
        pts = [(-w / 2, h / 2), (w / 2, h / 2), (w / 2, h * 0.05), (w * 0.42, -h * 0.18), (0.0, -h / 2), (-w * 0.42, -h * 0.18),
               (-w / 2, h * 0.05)]
        return makers.poly(pts).offset(-4.0, ROUND).offset(4.0, ROUND, circular_segments=48)
    if kind == "arch":
        r = size / 2
        return makers.centred(CS.circle(r, 128) + CS.square((size, r)).translate((-r, -r)))
    if kind == "rounded":
        return makers.rounded_rect(size, size * 0.62, size * 0.12)
    return makers.rounded_rect(size, size, size * 0.06)


def grey(path, contrast=100.0, brightness=0.0, size=(400, 400)):
    """The picture as darkness 0 (white) to 1 (black), cropped to fill `size` (columns, rows), rows going up the page."""
    from PIL import Image, ImageOps
    from .lampshade import grey_picture
    im = grey_picture(path, contrast)
    im = ImageOps.fit(im, size, Image.LANCZOS)
    a = np.asarray(im, dtype=np.float32) / 255.0
    return np.clip(1.0 - a - brightness / 100.0, 0.0, 1.0)[::-1]


def sample(dark, x, y, box):
    """Darkness at points (x, y) inside the box (x0, y0, x1, y1)."""
    h, w = dark.shape
    cx = np.clip(((x - box[0]) / (box[2] - box[0]) * (w - 1)).astype(int), 0, w - 1)
    cy = np.clip(((y - box[1]) / (box[3] - box[1]) * (h - 1)).astype(int), 0, h - 1)
    return dark[cy, cx]


def keyhole_notch(x, y, w=7.0, h=6.0, deep=2.2):
    """A hanging notch in the back (the face lying on the bed is the back): a nail sits in its point."""
    tri = makers.poly([(x - w / 2, y - h / 2), (x + w / 2, y - h / 2), (x, y + h / 2)]).offset(0.8, ROUND)
    return makers.extrude(tri, deep + 0.01, -0.01)


def picture_path(s, folder, made, key="picture"):
    from . import puzzle
    path = puzzle.picture_path(s[key], folder)
    if path is None:
        made.warnings.append("I couldn't find the picture. Choose a picture again.")
        path = puzzle.SAMPLES / "reindeer.png"
    return path


# ---------------------------------------------------------------------------------------------------------- line picture
LINE_SHAPES = {"square": "Square", "circle": "Circle", "hexagon": "Hexagon", "heart": "Heart"}
LINE_STYLES = {"across": "Straight lines across", "diagonal": "Diagonal lines", "waves": "Waves", "rings": "Rings from the middle"}
LINE_THIN, LINE_THICK = 0.8, 2.4


def _band(pts, widths):
    """A ribbon along points with a width at each point."""
    pts = np.asarray(pts, dtype=float)
    d = np.gradient(pts, axis=0)
    n = np.column_stack([-d[:, 1], d[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1)[:, None], 1e-9)
    left = pts + n * (widths[:, None] / 2)
    right = pts - n * (widths[:, None] / 2)
    return makers.poly(list(map(tuple, left)) + list(map(tuple, right[::-1])))


def line_picture(s, output, folder=None, bed=None):
    made = Made()
    size = float(s["size"])
    shape = outline(s["shape"], size)
    frame_w = float(s["frame"])
    inner = shape.offset(-frame_w, ROUND)
    if inner.is_empty():
        made.warnings.append("The frame is too wide for this size.")
        return made
    b = inner.bounds()
    box = (b[0], b[1], b[2], b[3])
    dark = grey(picture_path(s, folder, made), float(s["contrast"]), float(s["brightness"]), (500, int(500 * (b[3] - b[1]) / (b[2] - b[0]))))
    pitch = float(s["spacing"])
    thick = min(LINE_THICK, pitch - 1.2)
    span = math.hypot(b[2] - b[0], b[3] - b[1]) / 2 + pitch
    step = 0.5
    bands = []
    style = s["style"]
    if style == "rings":
        k = 1
        while k * pitch < span:
            r = k * pitch
            n = max(48, int(2 * math.pi * r / step))
            a = np.linspace(0, 2 * math.pi, n, endpoint=False)
            for w_side in (0,):
                x, y = r * np.cos(a), r * np.sin(a)
                wd = LINE_THIN + (thick - LINE_THIN) * sample(dark, x, y, box)
                outer = makers.poly(list(zip(x + np.cos(a) * wd / 2, y + np.sin(a) * wd / 2)))
                inn = makers.poly(list(zip(x - np.cos(a) * wd / 2, y - np.sin(a) * wd / 2)))
                bands.append(outer - inn)
            k += 1
        bands.append(CS.circle(LINE_THIN + 0.4, 32))
        for k in range(6):                                     # spokes hold every ring to the frame
            a = math.pi * k / 3 + math.pi / 6
            bands.append(makers.poly([(0, -0.6), (span, -0.6), (span, 0.6), (0, 0.6)]).rotate(math.degrees(a)))
    else:
        turn = 45.0 if style == "diagonal" else 0.0
        t = np.arange(-span, span + step, step)
        k = -int(span / pitch)
        while k * pitch <= span:
            y0 = k * pitch
            yy = y0 + (0.28 * pitch * np.sin(2 * math.pi * t / (6 * pitch)) if style == "waves" else 0.0)
            c, sn = math.cos(math.radians(turn)), math.sin(math.radians(turn))
            x, y = t * c - yy * sn, t * sn + yy * c
            wd = LINE_THIN + (thick - LINE_THIN) * sample(dark, x, y, box)
            bands.append(_band(np.column_stack([x, y]), wd))
            k += 1
    lines = CS.batch_boolean(bands, ADD) ^ inner.offset(0.6, ROUND)
    frame = shape - inner
    t_frame, t_lines = 4.0, 2.6
    body = makers.soft_extrude(frame, t_frame, 0.0, 1.2) + makers.extrude(lines, t_lines, 0.0)
    fb = shape.bounds()
    for x in ((fb[0] + fb[2]) / 2 - 0.25 * size, (fb[0] + fb[2]) / 2 + 0.25 * size):
        top_y = _top_of(frame, x)
        if top_y is not None:
            body = body - keyhole_notch(x, top_y - frame_w / 2)
    bits = sorted(body.decompose(), key=lambda p: -p.volume())
    if len(bits) > 1:
        body = bits[0]
        made.notes.append(f"{len(bits) - 1} tiny loose bit{'s' if len(bits) > 2 else ''} that weren't joined to the frame were left out.")
    made.add(int(s["slot"]), body, "line picture")
    made.palette = palette([(s["slot"], "#25282A")])
    made.view = "top"
    made.notes.append(f"A {LINE_SHAPES[s['shape']].lower()} line picture {size:g} mm across: lines {pitch:g} mm apart, {LINE_THIN:g} mm wide "
                      f"in the light parts and up to {thick:g} mm in the dark parts, all joined to the frame. One colour; it prints "
                      "flat with no supports. Dark filament on a light wall (or light on dark) shows it best.")
    made.notes.append("Two little notches in the back of the frame hang it on two nails.")
    return made


def _top_of(cs, x):
    probe = cs ^ CS.square((2.0, 2000.0)).translate((x - 1.0, -1000.0))
    if probe.is_empty():
        return None
    return probe.bounds()[3]


# ---------------------------------------------------------------------------------------------------------- secret light box
BOX_SIZES = {"150": "15 cm", "200": "20 cm", "250": "25 cm"}
FACE_THIN, FACE_THICK = 0.8, 3.2
DRAW_T = 0.6
LED_W = 11.0


def hidden_picture(path, words, font, w_px, h_px):
    """The hidden picture with the words across its bottom, as darkness 0-1 (rows going up)."""
    from PIL import Image, ImageOps
    from .lampshade import grey_picture
    canvas = Image.new("L", (w_px, h_px), 255)
    if path is not None:
        pic = ImageOps.contain(grey_picture(path, 130), (int(w_px * 0.8), int(h_px * (0.62 if words else 0.8))), Image.LANCZOS)
        canvas.paste(pic, ((w_px - pic.width) // 2, int(h_px * 0.08)))
    if words:                                              # the words across the bottom, as big as they fit
        from .ball_lamp import words_picture
        wp = words_picture(words, font)
        if wp is not None:
            wp = ImageOps.contain(wp, (int(w_px * 0.86), int(h_px * 0.16)), Image.LANCZOS)
            canvas.paste(wp, ((w_px - wp.width) // 2, int(h_px * 0.8)))
    a = 1.0 - np.asarray(canvas, dtype=np.float32) / 255.0
    return a[::-1]


def light_box(s, output, folder=None, bed=None):
    from . import cutters, puzzle
    from .pictures import heightfield
    made = Made()
    S = float(s["size"])
    border, depth = 16.0, 34.0
    g = fit()
    # the front panel, printed face down: the drawing in dark filament first, white over it, the hidden picture as extra white
    front = picture_path(s, folder, made)
    try:
        drawing = cutters.read_drawing(front, S * 0.84, 1.2)["lines"]
    except Exception:                                     # noqa: BLE001 - a photo, not a drawing
        drawing = CS()
        made.warnings.append("The front picture should be a line drawing (black lines on white). ChatGPT's box can draw one.")
    # (the panel prints face down: everything on it is mirrored in the file, so it reads the right way from the front)
    drawing = makers.centred(drawing).mirror((1, 0)) if not drawing.is_empty() else drawing
    panel = makers.rounded_rect(S, S, 6.0)
    pitch = 0.5
    n = int(S / pitch)
    hpath = puzzle.picture_path(s["hidden"], folder) if s["hidden"] else None
    dark = hidden_picture(hpath, str(s["text"]).strip(), s["font"], n, n)
    from scipy import ndimage
    dark = ndimage.gaussian_filter(dark, 0.8)[:, ::-1]
    extra = (FACE_THICK - FACE_THIN) * np.clip(dark, 0, 1)
    relief = heightfield(extra[::-1].astype(np.float32), pitch, 0.0).translate((-S / 2, -S / 2, FACE_THIN - 0.01))
    white = makers.extrude(panel, FACE_THIN, 0.0) + (relief ^ makers.extrude(panel.offset(-0.2, ROUND), FACE_THICK + 1.0, 0.0))
    ink = makers.extrude(drawing ^ panel.offset(-1.0, ROUND), DRAW_T, 0.0)
    white = white - ink
    # the frame (printed front down): a lip in front of the panel, deep walls, a rebate at the back for the back plate
    outer = makers.rounded_rect(S + 2 * border, S + 2 * border, 9.0)
    window = makers.rounded_rect(S - 8.0, S - 8.0, 5.0)
    lip = 2.0
    frame = makers.soft_extrude(outer - window, lip, 0.0, 0.6) + makers.extrude(outer - makers.rounded_rect(S + 2 * g, S + 2 * g, 6.0),
                                                                            depth - lip, lip)
    back_t = 3.0
    rebate = makers.extrude(makers.rounded_rect(S + 8.0 + 2 * g, S + 8.0 + 2 * g, 7.0), back_t + 0.01, depth - back_t)
    frame = frame - rebate
    # the back plate: the LED strip in a zig-zag channel facing the panel, a notch for the cable
    plate = makers.rounded_rect(S + 8.0, S + 8.0, 7.0)
    back = makers.soft_extrude(plate, back_t + 3.0, 0.0, 0.8)
    rows = max(2, int((S - 20) / 40) + 1)
    path = []
    for k in range(rows):
        y = -S / 2 + 18 + k * (S - 36) / max(rows - 1, 1)
        xs = (-S / 2 + 18, S / 2 - 18) if k % 2 == 0 else (S / 2 - 18, -S / 2 + 18)
        path += [(xs[0], y), (xs[1], y)]
    chan = CS.batch_boolean([CS.batch_hull([CS.circle(LED_W / 2, 32).translate(a), CS.circle(LED_W / 2, 32).translate(b2)])
                             for a, b2 in zip(path, path[1:])], ADD)
    back = back - makers.extrude(chan, 3.01, back_t)
    notch = makers.extrude(makers.rounded_rect(12, 10, 2).translate((path[0][0] - 0, -S / 2 - 4)), back_t + 4, -0.5)
    back = back - notch
    frame = frame - makers.extrude(makers.rounded_rect(14, 12, 2).translate((path[0][0], -S / 2 - border / 2 - 2)), 8.0, depth - 7.5)
    made.add(int(s["frame_slot"]), frame, "frame (prints front down)")
    fb = frame.bounding_box()
    made.add(int(s["ink_slot"]), ink.translate((fb[3] + 10 + S / 2, 0, 0)), "drawing (the first layers of the panel)")
    made.add(int(s["panel_slot"]), white.translate((fb[3] + 10 + S / 2, 0, 0)), "panel (prints face down)")
    made.add(int(s["frame_slot"]), back.translate((0, fb[4] + 10 + S / 2 + 4, 0)), "back plate")
    # a test strip: five thicknesses, to see how your white filament glows
    steps = [FACE_THIN + (FACE_THICK - FACE_THIN) * k / 4 for k in range(5)]
    strip = M.batch_boolean([M.cube((12.0, 20.0, t_)).translate((k * 12.0, 0, 0)) for k, t_ in enumerate(steps)], ADD)
    made.add(int(s["panel_slot"]), strip.translate((fb[3] + 10, fb[4] + 20, 0)), "test strip")
    made.preview = [(int(s["frame_slot"]), frame, "frame"), (int(s["panel_slot"]), white.rotate((0, 180, 0)).translate((0, 0, lip + FACE_THICK)), "panel"),
                    (int(s["ink_slot"]), ink.rotate((0, 180, 0)).translate((0, 0, lip + FACE_THICK)), "drawing")]
    made.palette = palette([(s["panel_slot"], "#F7F6F0"), (s["ink_slot"], "#172A46"), (s["frame_slot"], "#168C91")])
    made.view = "top"
    made.notes.append(f"A {S / 10:g} cm secret light box: in daylight you see the drawing; with the light on behind it, the hidden "
                      f"picture{' and words' if str(s['text']).strip() else ''} glow through, because the white panel is {FACE_THIN:g} mm "
                      f"thin where it shines and up to {FACE_THICK:g} mm where it's dark.")
    made.notes.append(f"Print the panel face down in white, changing to the drawing's dark filament for the first {DRAW_T:g} mm "
                      "(or use the drawing part in a colour printer). The frame prints front down, the back plate flat. No supports.")
    made.notes.append(f"Lay an LED strip ({LED_W - 1:g} mm wide or narrower, USB powered) in the zig-zag channel of the back plate, out "
                      "through the notch, then push the back plate into the back of the frame.")
    made.notes.append("Print the test strip first in your white filament and hold it to a light: the hidden picture uses all five "
                      "thicknesses.")
    return made


# ---------------------------------------------------------------------------------------------------------- shadow light
def bridged(holes, disc, bar=1.2):
    """Cut `holes` out of `disc`, adding thin bars so no island of the disc falls out (the inside of an O, a rocket's
    window): each loose island gets a bar straight up and down to the rest."""
    stencil = disc - holes
    for _ in range(6):
        bits = sorted(stencil.decompose(), key=lambda p: -p.area())
        if len(bits) <= 1:
            break
        for island in bits[1:]:
            ib = island.bounds()
            cx = (ib[0] + ib[2]) / 2
            stencil = stencil + makers.poly([(cx - bar / 2, ib[1] - 30), (cx + bar / 2, ib[1] - 30),
                                             (cx + bar / 2, ib[3] + 30), (cx - bar / 2, ib[3] + 30)]) ^ disc
    return stencil


def _stars(r_out, n, seed=3):
    import random
    rnd = random.Random(seed)
    stars = []
    for k in range(n):
        a = 2 * math.pi * k / n + rnd.uniform(-0.2, 0.2)
        r = r_out * rnd.uniform(0.78, 0.92)
        size = rnd.uniform(1.6, 2.8)
        pts = [((size if i % 2 == 0 else size * 0.45) * math.sin(math.pi * i / 5), (size if i % 2 == 0 else size * 0.45) * math.cos(math.pi * i / 5))
               for i in range(10)]
        stars.append(makers.poly(pts).translate((r * math.cos(a), r * math.sin(a))))
    return CS.batch_boolean(stars, ADD)


def shadow_light(s, output, folder=None, bed=None):
    from . import cutters
    made = Made()
    g = fit()
    puck_d, puck_h = float(s["puck_d"]), float(s["puck_h"])
    disc_d = puck_d + 10.0
    disc_t = 1.6
    # the stencil: the picture's silhouette cut out, stars round it, islands bridged
    path = picture_path(s, folder, made)
    try:
        d = cutters.read_drawing(path, disc_d * 0.58, 1.2)
        shape = makers.centred(d["outline"] - d["lines"]) if s["detail"] else makers.centred(d["outline"])
    except Exception:                                     # noqa: BLE001
        shape = CS()
    if shape.is_empty():
        made.warnings.append("I couldn't find a shape in that picture. Use a picture with one bold shape on white.")
        return made
    holes = shape + (_stars(disc_d / 2 - 2.5, int(s["stars"])) if int(s["stars"]) else CS())
    disc = CS.circle(disc_d / 2, 128)
    stencil = bridged(holes, disc.offset(-1.0, ROUND)) + (disc - disc.offset(-1.0, ROUND))
    stencil_solid = makers.soft_extrude(stencil, disc_t, 0.0, 0.5)
    # the housing: the puck lies face up in a round pocket, a tube carries the light up to the stencil, which sits in a lip
    wall = 2.0
    tube_h = 18.0
    r_in = puck_d / 2 + g + 0.2
    R = r_in + wall + 3.0
    H = puck_h + tube_h + 3.0
    body = makers.soft_extrude(CS.circle(R, 128), H, 0.0, 2.0)
    body = body - M.cylinder(puck_h + 0.6 + 0.01, r_in, r_in, 96).translate((0, 0, 3.0 - 0.01))       # the puck's pocket
    body = body - M.cylinder(tube_h + 1.0, r_in - 0.5, disc_d / 2 - 2.0, 96).translate((0, 0, 3.0 + puck_h + 0.5))   # light tube, widening
    seat = disc_d / 2 + g + 0.3
    body = body - M.cylinder(disc_t + 0.3 + 0.01, seat, seat, 128).translate((0, 0, H - disc_t - 0.3))    # the stencil's seat
    body = body - makers.extrude(makers.rounded_rect(12, 9, 2).translate((0, R - 2)), puck_h + 0.5, 3.0)  # the cable's notch
    body = body - makers.extrude(CS.circle(4.5, 32).translate((0, -r_in + 3)), 4.0, -0.5)               # (push the puck out from below)
    # the name in front, on a curved plaque hugging the housing
    words = str(s["text"]).strip()
    name_part = M()
    if words:
        txt = makers.centred(text2d.text_shape(words, s["font"], 11.0))
        k = min(1.0, (2 * R * 1.05) / max(txt.bounds()[2] - txt.bounds()[0], 1e-6))
        txt = txt.scale((k, k))
        plaque_cs = makers.rounded_rect(txt.bounds()[2] - txt.bounds()[0] + 12, 18.0, 6.0)
        plaque = makers.soft_extrude(plaque_cs, 4.0, 0.0, 1.0).rotate((90, 0, 0)).translate((0, -R + 1.5, 9.0 + 3.0))
        name_part = makers.soft_letters(txt, 1.2, 4.0).rotate((90, 0, 0)).translate((0, -R + 1.5, 9.0 + 3.0))
        body = body + (plaque - M.cylinder(H + 2, R - 0.5, R - 0.5, 128).translate((0, 0, -1)))
    if s["mount"] == "wall":
        for x in (-R * 0.45, R * 0.45):
            body = body - keyhole_notch(x, 0.0)
    made.add(int(s["body_slot"]), body, "housing")
    if not name_part.is_empty():
        made.add(int(s["name_slot"]), name_part, "name")
    made.add(int(s["stencil_slot"]), stencil_solid.translate((R + disc_d / 2 + 10, 0, 0)), "stencil disc")
    made.preview = [(int(s["body_slot"]), body, "housing"), (int(s["stencil_slot"]), stencil_solid.translate((0, 0, H - disc_t)), "stencil")] + \
                   ([(int(s["name_slot"]), name_part, "name")] if not name_part.is_empty() else [])
    made.palette = palette([(s["body_slot"], "#3478C8"), (s["stencil_slot"], "#24272B"), (s["name_slot"], "#FF8A2A")])
    made.view = 0.55
    made.notes.append(f"A shadow light for a {puck_d:g} mm LED puck light ({puck_h:g} mm thick): lay the puck face up in the pocket, "
                      "cable out through the notch, and drop the stencil disc into the top. In a dark room it throws the shape "
                      + ("on the ceiling." if s["mount"] == "stand" else "across the room (hung on the wall by the two notches in its base)."))
    made.notes.append(f"Print the stencil in a dark colour so only the cut-outs let light through: {disc_d:g} mm across, {disc_t:g} mm "
                      "thick; thin bars hold any loose middle bits. Make more discs to swap the picture. No supports.")
    return made


# ---------------------------------------------------------------------------------------------------------- rib sculpture
def rib_sculpture(s, output, folder=None, bed=None):
    from . import finishing, models, pendant, repair
    made = Made()
    W = float(s["width"])
    try:
        solid = models.load(s["model"], folder)
    except (ValueError, repair.RepairFailed) as e:
        made.warnings.append(str(e))
        return made
    # seen from the front: the model's front as a height map
    face = solid.rotate((-90.0, 0.0, 0.0))
    b = face.bounding_box()
    k = W / max(b[3] - b[0], 1e-6)
    face = face.scale((k, k, k))
    b = face.bounding_box()
    face = face.translate((-(b[0] + b[3]) / 2, -(b[1] + b[4]) / 2, -b[2]))
    pitch = 0.5
    xs, ys, top = pendant.top_heights(face, pitch)
    D = float(s["depth"])
    top = top / max(top.max(), 1e-6) * D
    spacing, rib_t = float(s["spacing"]), float(s["rib"])
    plaque_t = 5.0
    ribs = []
    along_x = s["direction"] == "upright"
    n_lines = len(xs) if along_x else len(ys)
    coords = xs if along_x else ys
    pos = coords[0] + spacing
    while pos < coords[-1]:
        i = int(np.argmin(np.abs(coords - pos)))
        prof = top[:, i] if along_x else top[i, :]
        other = ys if along_x else xs
        # the rib's side view: heights along the line, only where the model is
        pts = []
        on = prof > 0.6
        start = None
        for j in range(len(prof) + 1):
            if j < len(prof) and on[j] and start is None:
                start = j
            if (j == len(prof) or not on[j]) and start is not None:
                seg = list(range(start, j))
                if len(seg) >= 3:
                    poly_pts = [(other[seg[0]], 0.0)] + [(other[q], 1.0 + prof[q]) for q in seg] + [(other[seg[-1]], 0.0)]
                    cs = makers.poly(poly_pts)
                    rib = cs.extrude(rib_t).translate((0, 0, -rib_t / 2))
                    rib = rib.rotate((90, 0, 90)).translate((pos, 0, 0)) if along_x else rib.rotate((90, 0, 0)).translate((0, pos, 0))
                    ribs.append(rib)
                start = None
        pos += spacing + rib_t
    if not ribs:
        made.warnings.append("I couldn't see the model from the front. Try another model.")
        return made
    ribs = M.batch_boolean(ribs, ADD).translate((0, 0, plaque_t - 0.01))
    rb = ribs.bounding_box()
    margin = 10.0
    size = max(rb[3] - rb[0], rb[4] - rb[1]) + 2 * margin
    plaque_cs = outline(s["plaque"], size)
    pb_ = plaque_cs.bounds()
    plaque_cs = plaque_cs.translate((-(pb_[0] + pb_[2]) / 2 + (rb[0] + rb[3]) / 2, -(pb_[1] + pb_[3]) / 2 + (rb[1] + rb[4]) / 2))
    plaque = makers.soft_extrude(plaque_cs, plaque_t, 0.0, 2.0)
    words = str(s["text"]).strip()
    letters = M()
    if words:
        room = plaque_cs.offset(-5, ROUND) ^ CS.square((size * 2, margin + 6)).translate((-size, plaque_cs.bounds()[1]))
        from .finishing import fitted_text
        txt, _ = fitted_text(words, s["font"], room, 9.0)
        if not txt.is_empty():
            letters = makers.soft_letters(txt, 1.0, plaque_t)
            ribs = ribs - makers.extrude(txt.offset(1.0, ROUND), 60, 0)
    cut = plaque_t + 1.0 + float(s["change"]) / 100.0 * D
    lower = ribs.trim_by_plane((0, 0, -1), -cut)
    upper = ribs.trim_by_plane((0, 0, 1), cut)
    made.add(int(s["plaque_slot"]), plaque - letters, "plaque")
    made.add(int(s["low_slot"]), lower, "ribs")
    made.add(int(s["high_slot"]), upper, "rib tops")
    if not letters.is_empty():
        made.add(int(s["high_slot"]), letters, "words")
    made.palette = palette([(s["plaque_slot"], "#202124"), (s["low_slot"], "#EEE9DC"), (s["high_slot"], "#C96445")])
    made.view = 0.5
    made.notes.append(f"Your model as {len(ribs.decompose())} standing ribs, {rib_t:g} mm thick and {spacing:g} mm apart, up to {D:g} mm tall, "
                      f"on a {size:.0f} mm plaque. Seen from the front it's the model; from the side, slices.")
    made.notes.append(f"It prints lying flat on the plaque, ribs standing up, with no supports. The colour changes {cut:.1f} mm up "
                      "(a colour printer does it by itself; or pause there and swap filament).")
    return made


# ---------------------------------------------------------------------------------------------------------- light-up sign
SIGN_SHAPES = {"round": "Round", "square": "Square", "rounded": "Rounded rectangle", "shield": "Shield"}


def light_sign(s, output, folder=None, bed=None):
    made = Made()
    g = fit()
    size = float(s["size"])
    kind = {"round": "circle", "square": "square", "rounded": "rounded", "shield": "shield"}[s["shape"]]
    shape = outline(kind, size)
    rim_w, face_t, depth, wall = 4.0, 1.0, 32.0, 2.0
    face_cs = shape.offset(-rim_w, ROUND)
    from .finishing import fitted_text
    txt, letter = fitted_text(str(s["text"]), s["font"], face_cs.offset(-6.0, ROUND), 0.32 * size)
    # the face, printed face down: white everywhere, the words in colour through its first layers so they glow in colour
    inlay_t = 0.6
    face = makers.extrude(face_cs.offset(-g, ROUND), face_t, 0.0)
    words = makers.extrude(txt.mirror((1, 0)), inlay_t, 0.0) if not txt.is_empty() else M()     # (mirrored: it prints face down)
    face = face - words
    # the box (printed back down): the back, walls, a rebate at the front for the face, a raised colour rim round it
    box = makers.soft_extrude(shape, depth, 0.0, 1.0) - makers.extrude(shape.offset(-rim_w - wall, ROUND), depth, 2.0)
    box = box - makers.extrude(face_cs, face_t + 0.01, depth - face_t)
    rim = makers.soft_extrude(shape - face_cs, 2.0, depth - 0.01, 0.8)
    # the light: a 60 mm puck in the middle of the back, or the strip round the inside wall; a cable hole either way
    if s["light"] == "puck":
        box = box + (makers.extrude(CS.circle(31.0 + 2.0 + g, 96) - CS.circle(31.0 + g, 96), 6.0, 2.0) ^ makers.extrude(shape.offset(-rim_w - wall, ROUND), 10, 0))
    sb = shape.bounds()
    box = box - M.cylinder(4.0, 3.5, 3.5, 32).rotate((90, 0, 0)).translate((0, sb[1] + 2 * wall, 9.0)).translate((0, 0, 0))
    box = box - M.cylinder(wall * 3 + 2, 3.5, 3.5, 32).rotate((90, 0, 0)).translate((0, sb[1] + wall * 2, 9.0))
    if s["mount"] == "wall":
        for x in (-size * 0.25, size * 0.25):
            box = box - keyhole_notch(x, size * 0.2)
    made.add(int(s["box_slot"]), box, "back box")
    made.add(int(s["rim_slot"]), rim, "rim")
    bb = box.bounding_box()
    made.add(int(s["face_slot"]), face.translate((bb[3] - bb[0] + 12, 0, 0)), "face (prints face down)")
    if not words.is_empty():
        made.add(int(s["text_slot"]), words.translate((bb[3] - bb[0] + 12, 0, 0)), "words")
    if s["mount"] == "stand":
        foot = makers.soft_extrude(makers.rounded_rect(size * 0.7, 40.0, 8.0), 6.0, 0.0, 1.5)
        slot = makers.extrude(makers.rounded_rect(size * 0.5 + 2 * g, depth * 0.0 + 6.0 + 2 * g, 1.0), 6.0, 2.0)
        made.add(int(s["box_slot"]), (foot - slot).translate((0, bb[1] - 40, 0)), "stand foot")
        made.notes.append("The stand foot has a slot: stand the box's bottom edge in it.")
    made.preview = [(int(s["box_slot"]), box, "box"), (int(s["rim_slot"]), rim, "rim"),
                    (int(s["face_slot"]), face.rotate((0, 180, 0)).translate((0, 0, depth)), "face")] + \
                   ([(int(s["text_slot"]), words.rotate((0, 180, 0)).translate((0, 0, depth)), "words")] if not words.is_empty() else [])
    made.palette = palette([(s["box_slot"], "#202225"), (s["rim_slot"], "#FF6A22"), (s["face_slot"], "#F8F7F1"), (s["text_slot"], "#6846C7")])
    made.view = "top"
    made.notes.append(f"A {SIGN_SHAPES[s['shape']].lower()} light-up sign {size:g} mm across: a {face_t:g} mm white face that glows, "
                      f"the words through its first {inlay_t:g} mm in colour (letters {letter:.0f} mm tall), a raised rim round it, "
                      f"on a {depth:g} mm deep box.")
    made.notes.append(("Stick a 60 mm LED puck light in the ring in the middle of the back" if s["light"] == "puck" else
                       "Run a USB LED strip round the inside of the wall") + ", cable out through the hole at the bottom, then push the "
                      "face into the front. Print the face face down (white, changing colour for the first layers), the box on its back. "
                      "No supports.")
    return made


# ---------------------------------------------------------------------------------------------------------- the templates
PIC = lambda default="sample:reindeer", label="Picture": F("picture", label, "picture", default)       # noqa: E731
TEMPLATES = {
    "line_picture": {
        "title": "Line picture", "group": GROUP, "outputs": ["3d"], "build": line_picture, "needs_folder": True,
        "picture_style": ("A clear, high-contrast photograph-style picture of one subject, large and centred, with a plain light "
                          "background and strong light and dark areas, no text."),
        "about": "A photo becomes see-through wall art made only of lines, thick where it's dark and thin where it's light, in a "
                 "frame. One colour, flat, no supports.",
        "fields": [PIC(), CHOICE("shape", "Frame", "circle", LINE_SHAPES), CHOICE("style", "Lines", "across", LINE_STYLES),
                   MM("size", "Size", 160, 100, 300, step=5), MM("spacing", "Line spacing", 4.0, 3.0, 6.0, step=0.5),
                   MM("frame", "Frame width", 10, 6, 16, step=1),
                   F("contrast", "Contrast (%)", "number", 140, min=50, max=250, step=10),
                   F("brightness", "Brightness", "number", 0, min=-40, max=40, step=5),
                   SLOT("slot", "Colour", 1)]},
    "light_box": {
        "title": "Secret light box", "group": GROUP, "outputs": ["3d"], "build": light_box, "needs_folder": True,
        "picture_style": ("A simple line drawing in thick, even black lines on plain white, one subject, no shading, no colour, no text."),
        "about": "A framed panel that shows a line drawing in daylight. Light it from behind and a hidden picture and words glow "
                 "through. Frame, panel, back plate with an LED strip channel, and a test strip.",
        "fields": [PIC("sample:bear", "The drawing you see in daylight"), F("hidden", "The hidden picture (shows when it's lit)", "picture", "sample:reindeer"),
                   makers.TEXT("Love you to the moon", "Hidden words"), makers.FONT(FONT),
                   CHOICE("size", "Size", "200", BOX_SIZES),
                   SLOT("panel_slot", "Panel (white)", 1), SLOT("ink_slot", "Drawing", 3), SLOT("frame_slot", "Frame and back", 2)]},
    "shadow_light": {
        "title": "Shadow light", "group": GROUP, "outputs": ["3d"], "build": shadow_light, "needs_folder": True,
        "picture_style": ("One bold, simple silhouette shape in solid black on plain white (like a rocket, a moon, a unicorn or a "
                          "dinosaur), chunky, no thin parts, no text."),
        "about": "A stencil disc over a bought 60 mm LED puck throws a silhouette on the ceiling, with stars round it and a name on "
                 "the front. Stands by the bed or hangs on the wall; make more discs to swap.",
        "fields": [PIC("sample:rocket", "The shape it throws"), CHECK("detail", "Show the picture's inside lines too", True),
                   F("stars", "Stars round it", "number", 12, min=0, max=24, step=1),
                   makers.TEXT("Leo", "Name on the front"), makers.FONT(FONT),
                   MM("puck_d", "Puck light width", 60, 40, 90, step=1), MM("puck_h", "Puck light thickness", 12, 6, 30, step=0.5),
                   CHOICE("mount", "It", "stand", {"stand": "Stands by the bed (shines on the ceiling)", "wall": "Hangs on the wall"}),
                   SLOT("body_slot", "Housing", 2), SLOT("stencil_slot", "Stencil (dark)", 3), SLOT("name_slot", "Name", 4)]},
    "rib_sculpture": {
        "title": "Rib sculpture", "group": GROUP, "outputs": ["3d"], "build": rib_sculpture, "needs_folder": True,
        "about": "Any model as thin standing ribs on a plaque, like a sliced sculpture: the model from the front, slices from the "
                 "side. Two colours, a line of words, flat with no supports.",
        "fields": [F("model", "The model (any STL, or one from Tripo or Meshy)", "model", "sample:bear"),
                   MM("width", "Width", 120, 60, 240, step=5), MM("depth", "Rib height", 18, 6, 35, step=1),
                   CHOICE("direction", "Ribs run", "upright", {"upright": "Up and down", "across": "Across"}),
                   MM("spacing", "Gap between ribs", 2.5, 1.5, 5.0, step=0.5), MM("rib", "Rib thickness", 1.2, 0.8, 2.0, step=0.1),
                   CHOICE("plaque", "Plaque", "rounded", {"rounded": "Rounded rectangle", "square": "Square", "arch": "Arch", "circle": "Circle"}),
                   makers.TEXT("", "Words under it (optional)"), makers.FONT(FONT),
                   F("change", "Colour change, % of the way up", "number", 60, min=10, max=95, step=5),
                   SLOT("plaque_slot", "Plaque", 3), SLOT("low_slot", "Ribs", 1), SLOT("high_slot", "Rib tops and words", 2)]},
    "light_sign": {
        "title": "Light-up sign", "group": GROUP, "outputs": ["3d"], "build": light_sign, "needs_folder": True,
        "about": "A name on a thin white face that glows in colour, a raised rim round it, on a back box for an LED strip or a "
                 "60 mm puck light. Round, square, rounded or a shield; on the wall or on a stand.",
        "fields": [makers.TEXT("Game Zone", "Words"), makers.FONT(FONT), CHOICE("shape", "Shape", "round", SIGN_SHAPES),
                   MM("size", "Size", 180, 100, 300, step=5),
                   CHOICE("light", "Light", "puck", {"puck": "A 60 mm puck light", "strip": "An LED strip"}),
                   CHOICE("mount", "Mount", "wall", {"wall": "On the wall", "stand": "On a stand"}),
                   SLOT("box_slot", "Box", 4), SLOT("rim_slot", "Rim", 5), SLOT("face_slot", "Face (white)", 1), SLOT("text_slot", "Words", 2)]},
}


def _join_library():
    makers.TEMPLATES.update(TEMPLATES)


_join_library()
