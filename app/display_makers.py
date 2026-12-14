"""Group C makers, part 3: boxes and decorations (training plan, 27 November 2026).

  figure_box      a collector window box for a figure (toy-packaging look): a box, a front with a window, a title and a
                  number, a slot for a clear sheet, and a stand shaped to the figure's feet; standing or hanging
  card_box        a card collector box: bays for 1-4 stacks of cards, finger dips, a hinged lid with a name, and a
                  printable sheet of your own cards (PDF) from the project's pictures
  wreath_ornament a ring of leaves, holly, stars, snowflakes or hearts with berries and a bow, a name across the middle
  family_train    an engine and a carriage for each name, hooked together: hang them as a chain or stand them on a shelf

All flat or geometric pieces, so made by code; the figure itself comes from your model. Art direction:
research/group-c-art-direction.md. No supports anywhere.
"""
from __future__ import annotations

import io
import math
import random

import manifold3d
import numpy as np

from . import calibrate, makers, text2d
from .makers import CHECK, CHOICE, MM, SLOT, F, Made, when

M = manifold3d.Manifold
CS = manifold3d.CrossSection
ADD = manifold3d.OpType.Add
ROUND = manifold3d.JoinType.Round
GROUP = "Boxes and storage"
GIFTS = "Ornaments, tags and gifts"
FONT = "Fredoka Bold"


def fit():
    return float(calibrate.current()["fit"])


def palette(pairs):
    from .light_makers import palette as p
    return p(pairs)


def fitted(text, font, room, most, least=4.0):
    from .finishing import fitted_text
    return fitted_text(text, font, room, most, least)


# ---------------------------------------------------------------------------------------------------------- figure box
def figure_box(s, output, folder=None, bed=None):
    from . import finishing, repair
    made = Made()
    g = fit()
    try:
        fig = finishing.sized(s["model"], folder, float(s["tall"]))
    except (ValueError, repair.RepairFailed) as e:
        made.warnings.append(str(e))
        return made
    fb = fig.bounding_box()
    room = 8.0
    W = max(fb[3] - fb[0] + 2 * room, 70.0)
    D = max(fb[4] - fb[1] + 2 * room, 45.0)
    title_h = max(26.0, 0.18 * (fb[5] - fb[2]))
    H = fb[5] - fb[2] + 2 * room + title_h + 6.0
    wall, ledge, r = 3.0, 1.5, 6.0
    t, sheet = 3.0, 1.0
    # the box, printed lying on its back (open front up): a step round the opening holds a clear sheet and the front
    outer = makers.rounded_rect(W + 2 * wall, H + 2 * wall, r)
    inner = makers.rounded_rect(W, H, r - wall + 1)
    depth = D + wall
    box = makers.soft_extrude(outer, depth, 0.0, 0.8) - makers.extrude(inner, depth + 1, wall)
    step_cs = makers.rounded_rect(W + 2 * ledge, H + 2 * ledge, r - wall + 1 + ledge)
    box = box - makers.extrude(step_cs, t + sheet + 0.6, depth - (t + sheet + 0.5))
    if s["hang"]:                                           # a tab above the back with a hanging slot, like a shop's peg hook
        top = (H + 2 * wall) / 2
        tab = makers.rounded_rect(46.0, 30.0, 6.0).translate((0, top + 11.0))
        slot = CS.batch_hull([CS.circle(3.5, 32).translate((-9, top + 14)), CS.circle(3.5, 32).translate((9, top + 14))]) +             CS.circle(6.0, 48).translate((0, top + 14))
        box = box + makers.soft_extrude(tab - slot, wall, 0.0, 0.6)
    # the front, printed face up: a frame with a big window, a stepped title plaque and a numbered badge standing on it
    front_cs = makers.rounded_rect(W + 2 * ledge - 2 * g, H + 2 * ledge - 2 * g, r - wall + 1 + ledge - g)
    win_h = H - title_h - 2 * 8.0
    window = makers.rounded_rect(W - 2 * 8.0, win_h, 4.0).translate((0, -(H / 2) + 8.0 + win_h / 2))
    front = makers.soft_extrude(front_cs - window, t, 0.0, 0.8)
    plaque_cs = makers.rounded_rect(W - 10.0, title_h - 6.0, 5.0).translate((0, H / 2 - title_h / 2 - 1.0))
    plaque = makers.soft_extrude(plaque_cs, 1.6, t - 0.01, 0.6)
    title, size = fitted(str(s["text"]).strip(), s["font"], plaque_cs.offset(-3.5, ROUND), title_h * 0.42)
    words = makers.soft_letters(title, 1.0, t + 1.6) if not title.is_empty() else M()
    badge_c = (W / 2 - 6.0, -H / 2 + win_h + 8.0)
    badge = makers.soft_extrude(CS.circle(9.0, 64).translate(badge_c), 1.2, t - 0.01, 0.5)
    num, _ = fitted(f"No.{int(s['number'])}", s["font"], CS.circle(7.0, 48).translate(badge_c), 6.0, 2.5)
    num_s = makers.soft_letters(num, 0.8, t + 1.2) if not num.is_empty() else M()
    # the stand: a flat base with a seat shaped to the figure's feet
    feet = fig.slice(0.6)
    stand = makers.soft_extrude(makers.rounded_rect(W - 2 * g - 4, D - 2 * g - 4, 4.0), 4.0, 0.0, 1.0)
    if not feet.is_empty():
        stand = stand - makers.extrude(feet.offset(g + 0.3, ROUND), 2.2, 2.0)
    made.add(int(s["box_slot"]), box, "box (prints on its back)")
    bb = box.bounding_box()
    off = bb[3] - bb[0] + 14
    made.add(int(s["front_slot"]), front.translate((off, 0, 0)), "front (prints face up)")
    made.add(int(s["title_slot"]), (plaque + badge).translate((off, 0, 0)), "title plaque and badge")
    made.add(int(s["front_slot"]), (words + num_s).translate((off, 0, 0)), "title and number")
    made.add(int(s["box_slot"]), stand.translate((0, bb[1] - 14 - D / 2, 0)), "stand for the figure")
    lift = depth - (t + 0.5)
    made.preview = [(int(s["box_slot"]), box, "box"),
                    (int(s["front_slot"]), front.translate((0, 0, lift)), "front"),
                    (int(s["title_slot"]), (plaque + badge).translate((0, 0, lift)), "title plaque"),
                    (int(s["front_slot"]), (words + num_s).translate((0, 0, lift)), "title")]
    made.palette = palette([(s["box_slot"], "#F2EEE3"), (s["front_slot"], "#232426"), (s["title_slot"], "#D94A45")])
    made.view = "top"
    made.notes.append(f"A collector box {W + 2 * wall:.0f} x {H + 2 * wall:.0f} x {depth:.0f} mm for your figure ({fb[5] - fb[2]:.0f} mm tall): "
                      f"the box, a front with a window and a stepped title plaque with its edition number, and a stand shaped to the "
                      f"figure's feet." + (" A tab above the back hangs it on a shop peg or a nail." if s["hang"] else ""))
    made.notes.append(f"For the window, cut a clear sheet {W + 2 * ledge - 1:.0f} x {H + 2 * ledge - 1:.0f} mm from food packaging, lay it "
                      f"on the step round the box's opening, and press the front in on top ({g:g} mm fit). Everything prints flat, "
                      "no supports.")
    return made


# ---------------------------------------------------------------------------------------------------------- card box
CARDS = {"tcg": ("Trading cards (63 x 88 mm)", 63.0, 88.0), "sticker": ("Football stickers (50 x 70 mm)", 50.0, 70.0),
         "mini": ("Mini cards (41 x 63 mm)", 41.0, 63.0)}
CARD_T = 0.32


def card_sheet(folder, names, w, h, title):
    """A printable A4 page of cards made from the project's pictures: a coloured frame, the picture, a name and a number."""
    from PIL import Image, ImageDraw, ImageFont, ImageOps
    from . import puzzle
    dpi = 300
    mm = dpi / 25.4
    page = Image.new("RGB", (int(210 * mm), int(297 * mm)), "white")
    d = ImageDraw.Draw(page)
    pics = []
    if folder is not None:
        pdir = puzzle.pictures_dir(folder) if hasattr(puzzle, "pictures_dir") else None
        if pdir is None:
            from pathlib import Path
            pdir = Path(folder) / "pictures"
        if pdir.exists():
            pics = sorted(p for p in pdir.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"))
    if not pics:
        pics = [puzzle.SAMPLES / n for n in ("bear_colour.png", "reindeer.png", "rocket.png", "owl.png")]
    cols, rows = int(190 // (w + 4)), int(277 // (h + 4))
    try:
        font = ImageFont.truetype("arialbd.ttf", int(5 * mm))
        small = ImageFont.truetype("arialbd.ttf", int(3.2 * mm))
    except OSError:
        font = small = ImageFont.load_default()
    colours = ["#2878B8", "#348B57", "#F2B632", "#C94E74"]
    n = 0
    for r in range(rows):
        for c in range(cols):
            x0 = int((10 + c * (w + 4)) * mm)
            y0 = int((10 + r * (h + 4)) * mm)
            x1, y1 = x0 + int(w * mm), y0 + int(h * mm)
            col = colours[n % len(colours)]
            d.rounded_rectangle((x0, y0, x1, y1), radius=int(3 * mm), fill=col)
            inset = int(3 * mm)
            band = int(12 * mm)
            box = (x0 + inset, y0 + inset, x1 - inset, y1 - inset - band)
            pic = Image.open(pics[n % len(pics)]).convert("RGB")
            pic = ImageOps.fit(pic, (box[2] - box[0], box[3] - box[1]))
            page.paste(pic, box[:2])
            name = names[n % len(names)] if names else f"Card {n + 1}"
            d.text(((x0 + x1) / 2, y1 - inset - band / 2), name, fill="white", font=font, anchor="mm")
            d.ellipse((x1 - inset - int(9 * mm), y0 + inset - int(1 * mm), x1 - inset + int(1 * mm), y0 + inset + int(9 * mm)), fill="white")
            d.text((x1 - inset - int(4 * mm), y0 + inset + int(4 * mm)), str(n + 1), fill=col, font=small, anchor="mm")
            n += 1
    d.text((int(105 * mm), int(292 * mm)), f"{title} - cut along the coloured edges", fill="#555555", font=small, anchor="mm")
    buf = io.BytesIO()
    page.save(buf, "PDF", resolution=dpi)
    return buf.getvalue(), n


def card_box(s, output, folder=None, bed=None):
    from .more_boxes import hinged_parts
    made = Made()
    g = fit()
    name, cw, ch = CARDS[s["card"]]
    stacks = int(s["stacks"])
    n_cards = int(s["cards"])
    bay_w, bay_d = cw + 3.0, ch + 3.0
    div = 1.6
    iw = stacks * bay_w + (stacks - 1) * div
    ih = max(n_cards * CARD_T + 4.0, 14.0)
    hs = {"wall": 2.0, "width": iw, "depth": bay_d, "height": ih, "corner": 5.0, "text": str(s["text"]), "font": s["font"],
          "letter_mm": 16.0}
    box, lid, name_open, h, gm = hinged_parts(hs)
    bb = box.bounding_box()
    yc = (bb[1] + bb[4]) / 2
    floor = 2.0
    # dividers between the stacks, and a finger dip in the front wall of each bay to lift the cards out
    for k in range(1, stacks):
        x = -iw / 2 + k * bay_w + (k - 0.5) * div
        box = box + M.cube((div, bay_d, ih * 0.75)).translate((x - div / 2, -bay_d / 2 + yc, floor - 0.01))
    for k in range(stacks):
        x = -iw / 2 + bay_w / 2 + k * (bay_w + div)
        dip = M.cylinder(20, 11.0, 11.0, 64).rotate((90, 0, 0)).translate((x, bb[1] + 10, h + 2.0))
        box = box - dip
    made.add(int(s["box_slot"]), box, "box")
    made.add(int(s["lid_slot"]), lid, "lid")
    if not name_open.is_empty():
        made.add(int(s["text_slot"]), name_open, "name on the lid")
    names = [ln.strip() for ln in str(s["names"]).replace(",", "\n").splitlines() if ln.strip()]
    pdf, n = card_sheet(folder, names, cw, ch, str(s["text"]).strip() or "My cards")
    made.extra_files.append(("card sheet.pdf", pdf, f"a printable A4 sheet of {n} cards from this project's pictures"))
    made.palette = palette([(s["box_slot"], "#2878B8"), (s["lid_slot"], "#272B2F"), (s["text_slot"], "#F2B632")])
    made.view = 0.45
    made.notes.append(f"A card box for {stacks} stack{'s' if stacks != 1 else ''} of {name.split(' (')[0].lower()}, about {n_cards} cards "
                      f"each ({ih:.0f} mm deep), with dividers and a finger dip at the front of each stack. It prints open, in one go, "
                      f"its hinge already joined ({gm:.2f} mm gap); the lid prints upside down behind it, no supports.")
    made.notes.append(f"'card sheet.pdf' in the files is an A4 page of {n} cards made from this project's pictures (add pictures in the "
                      "picture box, or it uses the samples), each with a name and a number: print it on card and cut them out.")
    return made


# ---------------------------------------------------------------------------------------------------------- wreath
MOTIFS = {"leaf": "Leaves", "holly": "Holly", "star": "Stars", "snowflake": "Snowflakes", "heart": "Hearts"}


def motif(kind, size):
    if kind == "holly":
        pts = []
        for i in range(13):
            u = i / 12
            x = (u - 0.5) * size
            w = 0.3 * size * math.sin(math.pi * u) * (1.0 + (0.35 if i % 3 == 1 else 0.0))
            pts.append((x, w))
        pts += [(x, -y) for x, y in reversed(pts)]
        return makers.poly(pts).offset(-0.6, ROUND).offset(0.6, ROUND)
    if kind == "star":
        pts = [((size / 2 if i % 2 == 0 else size / 4.6) * math.sin(math.pi * i / 5), (size / 2 if i % 2 == 0 else size / 4.6) * math.cos(math.pi * i / 5))
               for i in range(10)]
        return makers.poly(pts).offset(-0.8, ROUND).offset(0.8, ROUND)
    if kind == "snowflake":
        arm = CS.batch_hull([CS.circle(1.2, 16), CS.circle(1.2, 16).translate((0, size / 2))])
        tw = CS.batch_hull([CS.circle(0.9, 16).translate((0, size * 0.28)), CS.circle(0.9, 16).translate((size * 0.14, size * 0.4))])
        one = arm + tw + tw.mirror((1, 0))
        return CS.batch_boolean([one.rotate(60 * k) for k in range(6)], ADD)
    if kind == "heart":
        return makers.heart(size * 0.85, size * 0.8)
    pts = [(math.cos(a) * size / 2, math.sin(a) * size * 0.22 * (1 if a < math.pi else 1)) for a in np.linspace(0, 2 * math.pi, 40, endpoint=False)]
    return makers.poly([(x, y * (1.0 - 0.25 * (x / (size / 2)))) for x, y in pts])


def bow(size):
    loop = CS.circle(0.5, 64).scale((size * 0.36, size * 0.24))
    hole = CS.circle(0.5, 64).scale((size * 0.18, size * 0.1))
    left = (loop - hole).translate((-size * 0.2, 0))
    tails = makers.poly([(-size * 0.06, 0), (-size * 0.26, -size * 0.4), (-size * 0.14, -size * 0.36), (0, -size * 0.06)])
    knot = makers.rounded_rect(size * 0.16, size * 0.18, size * 0.05)
    half = left + tails
    return (half + half.mirror((1, 0)) + knot).offset(-0.5, ROUND).offset(0.5, ROUND)


def berries(r):
    return CS.batch_boolean([CS.circle(r, 32).translate((r * 1.1 * math.cos(a), r * 1.1 * math.sin(a))) for a in (math.pi / 2, math.pi * 7 / 6, -math.pi / 6)], ADD)


def wreath_ornament(s, output):
    made = Made()
    D = float(s["size"])
    R = D / 2 - 9.0
    band = 12.0
    rnd = random.Random(int(s["seed"]))
    msize = band * 1.55
    ring = CS.circle(R + band / 2 - 2.0, 128) - CS.circle(R - band / 2 + 2.0, 128)
    n = int(2 * math.pi * R / (msize * 0.62))
    leaves = []
    for k in range(n):
        a = 2 * math.pi * k / n + rnd.uniform(-0.06, 0.06)
        rr = R + rnd.uniform(-band * 0.22, band * 0.22)
        m = motif(s["motif"], msize * rnd.uniform(0.85, 1.1)).rotate(math.degrees(a) + 90 + rnd.uniform(-35, 35))
        leaves.append(m.translate((rr * math.cos(a), rr * math.sin(a))))
    green = CS.batch_boolean(leaves + [ring], ADD)
    # berries in threes round the ring, a bow at the bottom, a loop at the top
    reds = []
    for k in range(int(s["berries"])):
        a = 2 * math.pi * (k + 0.5) / max(int(s["berries"]), 1) - math.pi / 2
        if abs(a + math.pi / 2) < 0.5:
            continue
        reds.append(berries(2.4).translate((R * math.cos(a), R * math.sin(a))))
    red = CS.batch_boolean(reds, ADD) if reds else CS()
    bow_cs = bow(D * 0.36).translate((0, -R - 2.0)) if s["bow"] else CS()
    loop = (CS.circle(5.0, 48) - CS.circle(2.6, 32)).translate((0, R + band / 2 + 1.5))
    # the name across the middle, joined to the ring at both ends by a bar
    words = str(s["text"]).strip()
    name_cs = CS()
    if words:
        room = makers.rounded_rect(2 * (R - band / 2) - 4, (R - band / 2) * 0.62, 4.0)
        name_cs, _ = fitted(words, s["font"], room, 18.0, 6.0)
        if not name_cs.is_empty():
            nb = name_cs.bounds()
            bar = makers.rounded_rect(2 * R, 3.0, 1.5).translate((0, (nb[1] + nb[3]) / 2 - (nb[3] - nb[1]) * 0.2))
            name_cs = name_cs + (bar ^ CS.circle(R, 128))
    t = 4.0
    base = makers.soft_extrude(green + loop, t, 0.0, 1.0)
    top_red = makers.soft_extrude((red ^ green) + bow_cs, 1.6, t - 0.01, 0.6) if not (red.is_empty() and bow_cs.is_empty()) else M()
    bow_base = makers.soft_extrude(bow_cs - green, t, 0.0, 1.0) if not bow_cs.is_empty() else M()
    name_s = makers.soft_extrude(name_cs, t, 0.0, 0.8) if not name_cs.is_empty() else M()
    made.add(int(s["leaf_slot"]), base, MOTIFS[s["motif"]].lower())
    made.add(int(s["berry_slot"]), top_red + bow_base, "berries and bow")
    made.add(int(s["name_slot"]), name_s - base, "name")
    made.palette = palette([(s["leaf_slot"], "#2F704F"), (s["berry_slot"], "#C8443E"), (s["name_slot"], "#F4F0E5")])
    made.view = "top"
    made.notes.append(f"A {D:g} mm wreath of {n} {MOTIFS[s['motif']].lower()}, each a little turned and sized so it looks handmade"
                      + (", with berries, a bow" if s["bow"] else ", with berries") + (" and the name across the middle." if words else ".")
                      + " It prints flat, no supports; a loop at the top takes a ribbon.")
    return made


# ---------------------------------------------------------------------------------------------------------- family train
def _wheel(r):
    return CS.circle(r, 48)


def train_piece(kind, name, font, L, Ht, t):
    """One piece of the train, flat, wheels on the bed line: (body CS, wheels CS, the name CS)."""
    wr = Ht * 0.16
    y0 = wr * 0.7                                            # the bottom of the body above the rail
    if kind == "engine":
        boiler = makers.rounded_rect(L * 0.62, Ht * 0.46, Ht * 0.2).translate((-L * 0.12, y0 + Ht * 0.3))
        cab = makers.rounded_rect(L * 0.34, Ht * 0.78, 3.0).translate((L * 0.31, y0 + Ht * 0.44))
        roof = makers.rounded_rect(L * 0.42, Ht * 0.1, 2.0).translate((L * 0.31, y0 + Ht * 0.86))
        chimney = makers.poly([(-L * 0.3, y0 + Ht * 0.5), (-L * 0.18, y0 + Ht * 0.5), (-L * 0.16, y0 + Ht * 0.86), (-L * 0.32, y0 + Ht * 0.86)])
        frame = makers.rounded_rect(L * 0.98, Ht * 0.16, 2.0).translate((0, y0 + Ht * 0.08))
        catcher = makers.poly([(-L * 0.49, y0), (-L * 0.42, y0 + Ht * 0.16), (-L * 0.42, y0)])
        body = boiler + cab + roof + chimney + frame + catcher
        window = makers.rounded_rect(L * 0.16, Ht * 0.22, 2.0).translate((L * 0.31, y0 + Ht * 0.6))
        body = body - window
        wheels = [(-L * 0.28, wr), (0.0, wr), (L * 0.3, wr * 1.25)]
    else:
        body = makers.rounded_rect(L * 0.94, Ht * 0.62, 4.0).translate((0, y0 + Ht * 0.38))
        roof = makers.rounded_rect(L, Ht * 0.12, 3.0).translate((0, y0 + Ht * 0.74))
        body = body + roof
        wheels = [(-L * 0.3, wr), (L * 0.3, wr)]
    wcs = CS.batch_boolean([_wheel(r).translate((x, r)) for x, r in wheels], ADD)
    hubs = CS.batch_boolean([_wheel(r * 0.42).translate((x, r)) for x, r in wheels], ADD)
    name_cs = CS()
    if name and kind != "engine":
        room = makers.rounded_rect(L * 0.82, Ht * 0.4, 3.0).translate((0, y0 + Ht * 0.38))
        name_cs, _ = fitted(name, font, room, Ht * 0.3, 4.0)
    elif name:
        room = makers.rounded_rect(L * 0.5, Ht * 0.26, 3.0).translate((-L * 0.12, y0 + Ht * 0.3))
        name_cs, _ = fitted(name, font, room, Ht * 0.2, 4.0)
    return body + wcs, hubs, name_cs, y0


def family_train(s, output):
    made = Made()
    names = [ln.strip() for ln in str(s["names"]).replace(",", "\n").splitlines() if ln.strip()][:8]
    L, Ht, t = float(s["length"]), float(s["length"]) * 0.56, 6.0
    pieces = [("engine", str(s["engine_name"]).strip())] + [("carriage", n) for n in names]
    x = 0.0
    hook_w = 4.0
    for k, (kind, name) in enumerate(pieces):
        body, hubs, name_cs, y0 = train_piece(kind, name, s["font"], L, Ht, t)
        b = body.bounds()
        cy = y0 + Ht * 0.1
        # couplings: an eye at the back of every piece but the last, a hook at the front of every carriage
        if k < len(pieces) - 1:
            eye = (CS.circle(4.6, 32) - CS.circle(2.3, 24)).translate((b[2] + 3.6, cy)) + makers.rounded_rect(10.0, hook_w, 1.0).translate((b[2] - 2.0, cy))
            body = body + eye
        if k > 0:
            stem = makers.rounded_rect(13.0, hook_w * 0.85, 1.0).translate((b[0] + 0.5, cy))
            hook = CS.batch_hull([CS.circle(1.6, 16).translate((b[0] - 5.5, cy)), CS.circle(1.6, 16).translate((b[0] - 5.5, cy + 5.5))])     # 3.2 mm wire: strong in PLA, loose in the 4.6 mm eye
            body = body + stem + hook
        body = body ^ CS.square((10 * L, 10 * L)).translate((-5 * L, 0))       # a flat bottom on the rail, so it stands up
        solid = makers.soft_extrude(body, t, 0.0, 1.0)
        hub_s = makers.soft_extrude(hubs, 1.2, t - 0.01, 0.4)
        name_s = makers.soft_letters(name_cs, 1.2, t) if not name_cs.is_empty() else M()
        made.add(int(s["engine_slot"] if kind == "engine" else s["car_slot"]), solid.translate((x, 0, 0)), f"{kind} {k}" if k else "engine")
        made.add(int(s["hub_slot"]), (hub_s + name_s).translate((x, 0, 0)), "wheels and name" if name else "wheels")
        x += (b[2] - b[0]) + 16.0
    made.palette = palette([(s["engine_slot"], "#20352C"), (s["car_slot"], "#2F704F"), (s["hub_slot"], "#F5BD3D")])
    made.view = "top"
    made.notes.append(f"A family train: an engine and {len(names)} carriage{'s' if len(names) != 1 else ''}, {L:g} mm long each, a name on "
                      "each carriage. Each piece's hook goes through the eye of the one in front: hang them in a line as an ornament or "
                      "stand them on a shelf on their flat bottoms. Flat prints, no supports.")
    return made


# ---------------------------------------------------------------------------------------------------------- the templates
TEMPLATES = {
    "figure_box": {
        "title": "Collector box for a figure", "group": GROUP, "outputs": ["3d"], "build": figure_box, "needs_folder": True,
        "about": "A toy-shop collector box sized to your figure: a front with a big window and a stepped title with an edition "
                 "number, a slot for a clear sheet, a stand shaped to its feet, standing or hanging.",
        "fields": [F("model", "Your figure (from Tripo or Meshy, or any model)", "model", "sample:pup"),
                   MM("tall", "Figure height", 100, 40, 220, step=5), makers.TEXT("Super Pup", "Title"), makers.FONT(FONT),
                   F("number", "Edition number", "number", 1, min=1, max=999, step=1), CHECK("hang", "A tab to hang it", False),
                   SLOT("box_slot", "Box", 1), SLOT("front_slot", "Front", 2), SLOT("title_slot", "Title plaque", 3)]},
    "card_box": {
        "title": "Card collector box", "group": GROUP, "outputs": ["3d"], "build": card_box, "needs_folder": True,
        "about": "A box for trading cards or football stickers: 1 to 4 stacks with dividers and finger dips, a hinged lid with a "
                 "name, printed in one go. Plus a printable sheet of your own cards from the project's pictures.",
        "fields": [CHOICE("card", "Cards", "tcg", {k: v[0] for k, v in CARDS.items()}),
                   F("stacks", "Stacks", "number", 2, min=1, max=4, step=1), F("cards", "Cards in each stack", "number", 60, min=10, max=200, step=10),
                   makers.TEXT("My cards", "Name on the lid"), makers.FONT(FONT),
                   F("names", "Names for the card sheet (one per line)", "lines", "Mum\nDad\nMia\nLeo"),
                   SLOT("box_slot", "Box", 1), SLOT("lid_slot", "Lid", 2), SLOT("text_slot", "Name", 3)]},
    "wreath_ornament": {
        "title": "Wreath ornament", "group": GIFTS, "outputs": ["3d"], "build": wreath_ornament,
        "about": "A wreath of leaves, holly, stars, snowflakes or hearts, each a little turned so it looks handmade, with berries, "
                 "a bow and a name across the middle. Flat, in three colours, with a loop for a ribbon.",
        "fields": [CHOICE("motif", "Made of", "holly", MOTIFS), MM("size", "Size", 120, 80, 200, step=5),
                   makers.TEXT("Noel", "Name in the middle"), makers.FONT(FONT),
                   F("berries", "Berry clusters", "number", 6, min=0, max=12, step=1), CHECK("bow", "A bow", True),
                   F("seed", "Shuffle the leaves", "number", 1, min=1, max=99, step=1),
                   SLOT("leaf_slot", "Leaves", 1), SLOT("berry_slot", "Berries and bow", 2), SLOT("name_slot", "Name", 3)]},
    "family_train": {
        "title": "Family train", "group": GIFTS, "outputs": ["3d"], "build": family_train,
        "about": "An engine and a carriage for each name, hooked together: hang them as a garland or ornament, or stand them on a "
                 "shelf. Flat pieces in three colours.",
        "fields": [F("names", "Names (one per line, a carriage each)", "lines", "Mum\nDad\nMia\nLeo"),
                   makers.TEXT("", "Name on the engine (optional)"), makers.FONT(FONT),
                   MM("length", "Length of each piece", 75, 55, 110, step=5),
                   SLOT("engine_slot", "Engine", 1), SLOT("car_slot", "Carriages", 2), SLOT("hub_slot", "Wheels and names", 3)]},
}
TEMPLATES["family_train"]["fields"][1] = dict(TEMPLATES["family_train"]["fields"][1], key="engine_name")


def _join_library():
    makers.TEMPLATES.update(TEMPLATES)


_join_library()
