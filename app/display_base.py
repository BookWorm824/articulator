"""Lit display base (Build list 48): a quiet plinth to stand a printed figure on, lit from below by a battery LED light.

  plinth    a low stepped base: a wider foot (round, rounded square, hexagon or scalloped) with a soft rounded shoulder,
            and a drum set in from it. A 45 degree chamfer where it meets the bed, soft top edges. The step is the one
            edge detail; everything else stays plain, so the figure is the hero.
  light     a pocket open underneath, the size of your light plus your printer's push fit (never scaled): a battery
            puck light (you type its width and thickness) or an LED tea light. The light pushes in from below and ends
            level with the bottom, so it also just rests on the table. Above it the hole narrows at 45 degrees to a
            lip that stops the light coming up through, then opens to the top as a round window.
  top       a clear top disc (a thin separate disc for clear or white filament) that drops into a rebated rim, level
            with the top, with a fingernail nick at the back to lift it out; or an open ring.
  notch     a pointed arch through the back wall at the bottom: a wire goes out through it, and a fingertip goes in to
            push the light out.
  name      raised letters round the front of the drum in a second colour; their undersides are sloped, so they print
            with no supports.

Everything prints the way up it stands, with no supports. The design brief: research/display-base-art-direction.md.
"""
from __future__ import annotations

import io
import math

import manifold3d
import numpy as np

from . import makers
from .makers import CHECK, CHOICE, CS, MM, F, Made, extrude, when

M = manifold3d.Manifold
ROUND = manifold3d.JoinType.Round
ADD = manifold3d.OpType.Add
GROUP = "Holders"
BODY, WORDS, CLEAR, FIGURE = 1, 2, 3, 8
# the brief's colours, filament 1 first (used until the tool has its entry in palettes.json; then the Colours choice)
PALETTE = ["#3f4542", "#cbb99a", "#ded3bd", "#292d2b", "#ded3bd", "#78866b", "#806657", "#557579"]

SHAPES = {"round": "Round", "square": "Rounded square", "hexagon": "Hexagon", "scalloped": "Scalloped"}
LIGHTS = {"puck": "Puck light, about 60 mm (battery LED)", "tealight": "Tea light (LED)", "none": "No light"}
TOPS = {"disc": "Clear top disc to print in clear filament", "open": "Open ring"}
TEA_D = 38.5              # an LED tea light is 37 to 38.5 mm across
STEP = 4.0                # how far the drum is set in from the foot
SOFT = 1.5                # the drum's top edge
SOFT_FOOT = 1.2           # the foot's shoulder
CHAMFER = 0.8             # where it meets the bed
LIP = 3.0                 # how far the lip over the light comes in (it slopes at 45 degrees, so it is this tall too)
WINDOW = 1.0              # the straight part of the window above the lip
DISC_T = 2.0              # the clear disc (and the rebate it sits in)
SHELF = 4.0               # the ledge the disc rests on
SLACK = 0.4               # the pocket is this much deeper than the light, so the base stands on its own rim
NICK_R = 5.0              # the fingernail nick beside the disc
WALL = 4.0                # the least wall round the pocket (and the least top round the window or the nick)
NOTCH_W = 14.0            # the wire notch (a USB plug is about 12 mm wide)
PROUD, EMBED = 0.8, 0.8   # the letters stand this far out of the wall, and go this far into it
LETTER_LEAST = 4.0        # letters smaller than this don't print well, so the name is left off
FONT = "Poppins SemiBold"


# ----------------------------------------------------------------------------
# Shapes
# ----------------------------------------------------------------------------
def scallops(across):
    """A ring of round scallops that touch, `across` from tip to tip: (outline, how far in the dips are)."""
    R = across / 2
    n = max(8, int(round(2 * math.pi * R / 20.0)))
    s = math.sin(math.pi / n)
    b = 1.15 * s * R / (1 + 1.15 * s)                         # each scallop's radius: they overlap a little
    ring = [CS.circle(b, 64).translate(((R - b) * math.cos(2 * math.pi * k / n), (R - b) * math.sin(2 * math.pi * k / n)))
            for k in range(n)]
    cs = makers.union(CS.circle(R - b, 128), *ring)
    cs = cs.offset(1.0, ROUND, circular_segments=32).offset(-1.0, ROUND, circular_segments=32)     # soft dips
    dip = (R - b) * math.cos(math.pi / n) + math.sqrt(max(b * b - ((R - b) * s) ** 2, 0.0))
    return cs, dip


def outlines(shape, across):
    """(the foot's outline, the drum's outline, how far the drum's front face is from the middle, is that face flat)."""
    if shape == "square":
        foot = makers.rounded_rect(across, across, min(12.0, across * 0.14))
        return foot, foot.offset(-STEP, ROUND, circular_segments=64), across / 2 - STEP, True
    if shape == "hexagon":
        a = across / 2                                        # (a flat side faces the front)
        foot = CS.circle(a / math.cos(math.radians(30)), 6)
        foot = foot.offset(-4.0, ROUND, circular_segments=64).offset(4.0, ROUND, circular_segments=64)
        return foot, foot.offset(-STEP, ROUND, circular_segments=64), a - STEP, True
    if shape == "scalloped":
        foot, dip = scallops(across)
        r = dip - 2.0
        return foot, CS.circle(r, 160), r, False
    return CS.circle(across / 2, 160), CS.circle(across / 2 - STEP, 160), across / 2 - STEP, False


def face_width(shape, across):
    """How wide the flat front face of a square or hexagon drum is (between its rounded corners)."""
    if shape == "square":
        return across - 2 * STEP - 2 * max(0.0, min(12.0, across * 0.14) - STEP)
    return 2 * (across / 2 - STEP) * math.tan(math.radians(30)) - 4.0


def slab(cs, h, soft, chamfer=CHAMFER):
    """A flat shape `h` tall on the bed: a 45 degree chamfer at the bottom, rounded over at the top."""
    k = 4
    base = makers.union_solids([extrude(cs.offset(-(chamfer - chamfer * i / k), ROUND), chamfer / k + 0.01, chamfer * i / k)
                                for i in range(k)])
    return base + makers.soft_extrude(cs, h - chamfer, chamfer, soft)


def light_size(s):
    """(how wide, how tall) the light is, or None for no light."""
    if s["light"] == "puck":
        return float(s["light_d"]), float(s["light_t"])
    if s["light"] == "tealight":
        return TEA_D, float(s["tea_h"])
    return None


def sizes(s, fit):
    """Every size of the base, worked out from the choices: a dict. Clearances come from the push fit and never scale."""
    light = light_size(s)
    shape = s["shape"] if s["shape"] in SHAPES else "round"
    across = float(s["across"])
    z = {"shape": shape, "light": light, "top": s["top"] if light else "solid", "grown": False}
    if light:
        d, t = light
        z["rp"] = d / 2 + fit                                  # the pocket
        z["pocket_h"] = t + SLACK
        z["rw"] = z["rp"] - LIP                                # the window
        z["rr"] = z["rp"] + SHELF - LIP                        # the rebate the disc sits in
        z["H"] = z["pocket_h"] + LIP + WINDOW + DISC_T
        need = z["rr"] + NICK_R + 1.0 + 1.5 if z["top"] == "disc" else z["rp"] + WALL
        for _ in range(40):                                    # big enough for a wall round the light
            if outlines(shape, across)[2] >= need:
                break
            across += 2.0
            z["grown"] = True
    else:
        z["H"] = float(s["height"])
    z["across"] = across
    z["foot_h"] = min(8.0, max(4.0, 0.22 * z["H"]))
    z["foot"], z["drum"], z["face_r"], z["flat"] = outlines(shape, across)
    return z


# ----------------------------------------------------------------------------
# The parts
# ----------------------------------------------------------------------------
def notch_cut(z):
    """The wire notch through the back wall: straight sides, then a pointed roof at 45 degrees (no supports)."""
    half = NOTCH_W / 2
    straight = max(2.0, min(8.0, z["pocket_h"] - 1.0 - half))
    side = makers.poly([(-half, -1.0), (half, -1.0), (half, straight), (0.0, straight + half), (-half, straight)])
    far = z["across"]                                          # (well past the outside, whatever the shape)
    return side.extrude(far).rotate((90, 0, 0)).translate((0.0, far, 0.0))


def plinth(z, cable=True):
    """The base as it prints and stands (on the bed at z = 0, the front towards -y)."""
    H = z["H"]
    body = slab(z["foot"], z["foot_h"], SOFT_FOOT) + makers.soft_extrude(z["drum"], H - 0.5, 0.5, SOFT)
    if not z["light"]:
        return body
    ph, rp, rw = z["pocket_h"], z["rp"], z["rw"]
    cut = M.cylinder(ph + 1.0, rp, rp, 160).translate((0, 0, -1.0)) \
        + M.cylinder(LIP, rp, rw, 160).translate((0, 0, ph - 0.001)) \
        + M.cylinder(H, rw, rw, 160).translate((0, 0, ph + LIP - 0.01)) \
        + M.cylinder(CHAMFER, rp + CHAMFER, rp, 160).translate((0, 0, -0.001))            # an eased mouth underneath
    if z["top"] == "disc":
        cut = cut + M.cylinder(DISC_T + 1.0, z["rr"], z["rr"], 160).translate((0, 0, H - DISC_T))
        cut = cut + M.cylinder(DISC_T + 1.0, NICK_R, NICK_R, 48).translate((0, z["rr"] + 1.0, H - DISC_T))
    if cable:
        cut = cut + notch_cut(z)
    return body - cut


def disc(z, fit):
    """The clear top disc lying on the bed: the rebate's size less the push fit, a small chamfer underneath."""
    r = z["rr"] - fit
    return M.cylinder(0.4, r - 0.4, r, 160) + M.cylinder(DISC_T - 0.4, r, r, 160).translate((0, 0, 0.4))


def fitted_words(text, font, wide, tall, most):
    """The words as a flat shape no wider than `wide` and no taller than `tall`: (shape, letter height) or (empty, 0)."""
    from . import text2d
    text = " ".join(str(text or "").split())
    if not text:
        return CS(), 0.0
    mm = most
    for _ in range(4):
        try:
            cs = text2d.text_shape(text, font, mm)
        except Exception:                                     # (letters the font doesn't have)
            return CS(), 0.0
        if cs.is_empty():
            return CS(), 0.0
        w, h = makers.size_of(cs)
        k = min(1.0, wide / max(w, 1e-6), tall / max(h, 1e-6))
        if k > 0.995:
            break
        mm *= k * 0.99
    if mm < LETTER_LEAST:
        return CS(), mm
    return makers.centred(makers.sturdy(cs, 0.9)), mm


def raised_words(cs, z, mid_z):
    """Letters standing PROUD out of the drum's front and going EMBED into it. Each letter's underside slopes up and out
    (steeper than 45 degrees), so nothing hangs: built as thin sheets, each a little shorter underneath than the last."""
    if cs.is_empty():
        return M()
    n = 8
    d = PROUD / n
    sheets = [cs.extrude(EMBED + 0.01).translate((0, 0, -EMBED))]
    held = cs
    for k in range(1, n + 1):                                  # each sheet is the one before with 1.3 x its thickness
        held = held ^ held.translate((0.0, 1.3 * d))           # trimmed off every underside
        held = makers.union(*[p for p in held.decompose() if p.area() > 0.05])             # (no specks)
        if held.is_empty():
            break
        sheets.append(held.extrude(d + (0.01 if k < n else 0.0)).translate((0, 0, (k - 1) * d)))
    flat = M.batch_boolean(sheets, ADD)
    r = z["face_r"]
    if z["flat"]:                                              # x along the face, y up, z out -> standing on the front face
        m = np.array([[1, 0, 0, 0], [0, 0, -1, -r], [0, 1, 0, mid_z]], float)
        return flat.transform(m)
    flat = flat.refine_to_length(4.0)                       # (letters are small beside the drum: this is plenty)

    def bend(v):
        ang = v[:, 0] / r
        rad = r + v[:, 2]
        return np.column_stack([rad * np.sin(ang), -rad * np.cos(ang), v[:, 1] + mid_z])
    return flat.warp_batch(bend)


def stand_in(z):
    """Something to show standing on the base in the picture (never printed): a little cluster of crystals on a low foot."""
    H = z["H"]
    if z["top"] == "disc":                                     # (smaller than the disc, so the disc shows round it)
        r = 0.62 * z["rr"]
    elif z["top"] == "open":                                   # (wider than the window, or it would fall in)
        r = z["rw"] + 4.0
    else:
        r = 0.5 * z["face_r"]
    r = min(r, z["face_r"] - 2.0)

    def crystal(rad, tall, lean, turn, x, y):
        c = M.cylinder(tall, rad, rad * 0.86, 6) + M.cylinder(rad * 1.1, rad * 0.86, 0.0, 6).translate((0, 0, tall))
        return c.rotate((0, 0, 15)).rotate((0, lean, 0)).rotate((0, 0, turn)).translate((x, y, 0))
    k = r / 30.0
    group = [crystal(11 * k, 62 * k, 0, 0, 0, 2 * k), crystal(8 * k, 40 * k, 16, 20, 13 * k, -4 * k),
             crystal(7 * k, 32 * k, 18, 150, -13 * k, -3 * k), crystal(6 * k, 24 * k, 20, -95, 2 * k, -13 * k)]
    group = M.batch_boolean(group, ADD) ^ M.cylinder(200 * k, 100 * k, 100 * k, 8)        # (flat underneath)
    foot = makers.soft_extrude(CS.circle(r, 96), 3.0, 0.0, 1.0)
    return (foot + group.translate((0, 0, 2.0))).translate((0, 0, H + 0.02))


# ----------------------------------------------------------------------------
# A picture of how it looks with the light on
# ----------------------------------------------------------------------------
def lit_picture(shown, palette, view=0.55, width=560, height=390):
    """The base as it looks in a dim room with the light on: the same picture drawn twice (once in its colours, once with
    only the lit parts bright, to find where they are), then darkened, with a warm glow over the window and up the
    figure. A picture only, not a photo of a print."""
    from PIL import Image, ImageChops, ImageFilter
    usual = Image.open(io.BytesIO(makers.picture_of(shown, palette, view, width, height))).convert("RGBA")
    marks = ["#000000"] * 8
    marks[CLEAR - 1], marks[FIGURE - 1] = "#ffffff", "#ff0000"
    small = Image.open(io.BytesIO(makers.picture_of(shown, marks, view, width // 2, height // 2))).convert("RGBA")
    where = np.asarray(small.resize((width, height), Image.BILINEAR), float)       # (the same picture, so the same places)
    window = (where[..., 1] > 110) & (where[..., 3] > 200)
    figure = (where[..., 0] > 110) & (where[..., 1] < 90) & (where[..., 3] > 200)
    a = np.asarray(usual, float)
    solid = a[..., 3:4] / 255.0
    rgb = a[..., :3] * np.array([0.44, 0.40, 0.38])            # the room's light turned down
    warm, hot = np.array([255.0, 206, 138]), np.array([255.0, 244, 222])
    if figure.any():                                           # the figure glows from its foot upwards
        rows = np.nonzero(figure.any(axis=1))[0]
        top, bottom = rows.min(), rows.max()
        up = np.clip((bottom - np.arange(a.shape[0])) / max(bottom - top, 1), 0, 1)[:, None]
        glow = (1.0 - 0.55 * up ** 0.8) * figure
        grey = a[..., :3].mean(axis=2)
        lo_, hi_ = np.percentile(grey[figure], [3, 97])
        shade = np.clip((grey - lo_) / max(hi_ - lo_, 1.0), 0, 1)[..., None]       # (keep its facets)
        lit = warm[None, None, :] * (0.42 + 0.62 * shade)
        rgb = rgb * (1 - glow[..., None]) + np.clip(lit, 0, 255) * glow[..., None]
    rgb = np.where(window[..., None], hot[None, None, :], rgb)
    page = np.zeros(a.shape[:2] + (3,)) + np.array([17.0, 14, 13])
    page = page * (1 - solid) + rgb * solid
    # a soft halo round everything lit
    mask = Image.fromarray(((window * 1.0 + figure * 0.45).clip(0, 1) * 255).astype(np.uint8), "L")
    out = Image.fromarray(np.clip(page, 0, 255).astype(np.uint8), "RGB")
    for blur, strength in ((width * 0.012, 0.55), (width * 0.05, 0.5)):
        halo = mask.filter(ImageFilter.GaussianBlur(blur)).point(lambda v, k=strength: int(v * k))
        out = ImageChops.screen(out, Image.merge("RGB", [halo.point(lambda v, c=c: int(v * c / 255)) for c in (255, 205, 140)]))
    return out.convert("RGBA")


def as_file(picture):
    buf = io.BytesIO()
    picture.convert("RGB").save(buf, "PNG")
    return buf.getvalue()


# ----------------------------------------------------------------------------
# The tool
# ----------------------------------------------------------------------------
def display_base(s, output, folder=None, bed=None):
    from . import calibrate
    made = Made()
    bed = tuple(bed) if bed else (256.0, 256.0, 256.0)
    fit = float(calibrate.current()["fit"])                   # your push fit: never scaled
    z = sizes(s, fit)
    H, across = z["H"], z["across"]
    body = plinth(z, bool(s["cable"]))

    # the name round the front, between the step and the soft top edge
    lo, hi = z["foot_h"] + 1.5, H - SOFT - 0.8
    wide = face_width(z["shape"], across) - 4.0 if z["flat"] else z["face_r"] * math.radians(125)
    tall = hi - lo - 1.04                                     # (the sloped undersides need a little room)
    typed = " ".join(str(s["text"] or "").split())
    cs, letter = fitted_words(typed, s["font"], wide, tall, float(s["letter_mm"])) if tall > 0 else (CS(), 0.0)
    letters = raised_words(cs, z, (lo + hi) / 2)
    if not letters.is_empty():
        body = makers.drop_specks(body - letters, 0.05)
        if z["light"] and s["cable"]:
            letters = letters - notch_cut(z)
        letters = makers.drop_specks(letters, 0.05)

    made.add(BODY, body, "Base")
    made.add(WORDS, letters, "Name")
    shown = [(BODY, body, "Base")]
    if not letters.is_empty():
        shown.append((WORDS, letters, "Name"))
    lim = (bed[0] - 10.0, bed[1] - 10.0)
    b = z["foot"].bounds()
    wx, wy = b[2] - b[0], b[3] - b[1]
    two_plates = False
    if z["top"] == "disc":
        top = disc(z, fit)
        r = z["rr"] - fit
        shown.append((CLEAR, top.translate((0, 0, H - DISC_T)), "Clear top disc"))
        if wx + 2 * r + 6.0 <= lim[0]:
            made.add(CLEAR, top.translate((wx / 2 + r + 6.0, 0, 0)), "Clear top disc")
        elif wy + 2 * r + 6.0 <= lim[1]:                       # (no room beside it: in front of it)
            made.add(CLEAR, top.translate((0, -(wy / 2 + r + 6.0), 0)), "Clear top disc")
        else:                                                  # no room on the bed with the base: a plate of its own
            two_plates = True
            made.add(CLEAR, top, "Clear top disc")
            made.plates = [{"id": "base", "title": "The base", "objects": [{"name": "Base", "parts": [p for p in made.solids if p[0] != CLEAR]}]},
                           {"id": "disc", "title": "The clear top disc", "objects": [{"name": "Clear top disc", "parts": [(CLEAR, top, "Clear top disc")]}]}]
    if s["show_figure"]:
        shown.append((FIGURE, stand_in(z), "your figure (not printed)"))
    made.preview = shown
    made.view = 0.55
    if "palette" not in s:
        made.palette = list(PALETTE)

    # what to say
    if z["grown"]:
        made.warnings.append(f"The base was made {across:g} mm across (you asked for {float(s['across']):g}), so there is a wall "
                             "round the light. Choose a bigger size, or a smaller light.")
    if wx > lim[0] or wy > lim[1]:
        made.warnings.append(f"The base is {wx:.0f} x {wy:.0f} mm, bigger than your printer's {bed[0]:g} x {bed[1]:g} mm bed. "
                             "Choose a smaller size across.")
    if typed and letters.is_empty():
        made.warnings.append("There isn't room for the name (the letters would be too small to print). Use fewer letters, "
                             "or a taller light or base.")
    elif typed and letter < float(s["letter_mm"]) - 0.3:
        made.notes.append(f"The letters were made {letter:.1f} mm tall so the name fits the front.")

    if z["light"]:
        d, t = z["light"]
        if s["light"] == "puck":
            made.notes.append(f"What to buy: a battery LED puck light about {d:g} mm across and {t:g} mm thick (measure yours across "
                              "its widest part and type the sizes in). One with a remote control is the easiest: you never have "
                              "to lift the figure. Use a battery LED light, never a candle.")
        else:
            made.notes.append(f"What to buy: an LED tea light (about 38 mm across; this one is taken as {t:g} mm tall with its "
                              "flame: measure yours). Use a battery LED light, never a candle.")
        made.notes.append(f"The light pushes in from underneath. Its pocket is {2 * z['rp']:.1f} mm across and {z['pocket_h']:.1f} mm deep: "
                          f"your light plus your {fit:g} mm push fit, so it holds gently and ends level with the bottom. "
                          "Too tight? Type the width 0.5 mm bigger. Loose is fine too: the base just sits over the light.")
        if s["light"] == "puck":
            made.notes.append("To switch a press-on light: lift the base, press the light and put the base back over it"
                              + (", or lift the clear disc out and press the light through the round window" if z["top"] == "disc"
                                 else ", or press it through the round window") + ".")
        else:
            made.notes.append("To switch it: lift the base and slide the little switch under the tea light.")
        if s["cable"]:
            made.notes.append("The pointed notch at the back lets a wire out (for a light with a USB lead), and lets a fingertip in to "
                              "push the light out.")
        if z["top"] == "disc":
            made.notes.append(f"The clear top disc ({2 * (z['rr'] - fit):.1f} mm across, {DISC_T:g} mm thick) drops into the rim and sits "
                              "level with the top. Print it in clear or white filament so the light shows through; lift it out "
                              "with a fingernail at the little nick at the back.")
        else:
            made.notes.append(f"Open ring: the light shines straight up through a {2 * z['rw']:.0f} mm window, so the figure needs "
                              "a foot wider than that. Best for a figure printed in clear or pale filament.")
    else:
        made.notes.append(f"A plain base with no light, {H:g} mm tall.")
    colours = "Colours: the base in filament 1 (a dark, quiet colour lets the light and the figure stand out)"
    if not letters.is_empty():
        colours += ", the name in filament 2 (a light colour, so it reads)"
    if z["top"] == "disc":
        colours += ", the top disc in filament 3 (clear or white)"
    made.notes.append(colours + ".")
    made.notes.append("How it prints, no supports: the base the way up it stands"
                      + (", the disc flat on the bed next to it" if z["top"] == "disc" and not two_plates else
                         ", the disc flat on a plate of its own" if two_plates else "")
                      + (". The letters' undersides are sloped so they print cleanly; a 0.2 mm layer height keeps them crisp." if not letters.is_empty() else "."))
    made.notes.append(f"The base is {wx:.0f} x {wy:.0f} mm and {H:.1f} mm tall. Stand a figure up to about "
                      f"{2 * (z['face_r'] - SOFT):.0f} mm across on its flat top.")
    if z["light"]:
        made.home = lambda: lit_picture(shown, made.palette, width=420, height=290)
    return made


def _join():
    lit = ["puck", "tealight"]
    makers.TEMPLATES["display_base"] = {
        "title": "Lit display base", "group": GROUP, "outputs": ["3d"], "build": display_base, "needs_folder": True,
        "about": "A quiet stepped plinth to stand a printed figure on, lit from below by a battery LED puck light or tea light "
                 "that pushes in underneath. A clear top disc lets the light through, and a name stands out round the front in "
                 "a second colour. Prints with no supports.",
        "fields": [CHOICE("shape", "Shape", "round", SHAPES),
                   MM("across", "Size across", 100, 50, 240, step=1),
                   CHOICE("light", "The light", "puck", LIGHTS),
                   when(MM("light_d", "Your puck light: how wide across (measure yours)", 60, 30, 150), light=["puck"]),
                   when(MM("light_t", "Your puck light: how thick (measure yours)", 25, 10, 60), light=["puck"]),
                   when(MM("tea_h", "Your tea light: how tall with its flame (measure yours)", 36, 15, 70), light=["tealight"]),
                   when(CHOICE("top", "The top", "disc", TOPS), light=lit),
                   when(CHECK("cable", "A notch at the back for a wire (and a fingertip, to push the light out)", True), light=lit),
                   when(MM("height", "How tall", 22, 14, 80), light=["none"]),
                   F("text", "Name round the front (leave empty for none)", "text", "Our Hero"),
                   F("font", "Font", "font", FONT),
                   MM("letter_mm", "Letter height", 8, 4, 20),
                   CHECK("show_figure", "Show something standing on it (not printed)", True)]}


_join()
