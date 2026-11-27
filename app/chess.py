"""Chess set from your own models (22-23 November 2026). The owner's way for sets with characters in them: "I choose the
game, give the theme, chat gpt needs make individual images that I can use in tripo/meshy, then articulator refines".

1. You type a theme. ChatGPT plans the set (one art style for all six pieces, what each piece is, the colours, the box)
   and draws one clean picture of each piece, made for picture-to-3D: one figure, a plain background, chunky, no thin
   parts, standing straight on flat feet with no base of its own. The pictures are kept in the project's pictures folder.
2. You turn each picture into a model (on Tripo or Meshy yourself, or here through fal, which shows its price and asks first).
3. Articulator refines each model into a chess piece: the bottom trimmed flat, sized by piece (the king tallest, the pawn
   smallest) and never wider than a square, standing on a round base in its side's colour; a stand-in piece
   is used for any you haven't made yet. Then it makes the whole set: sixteen pieces a side in two colours, the board
   (cut to fit your printer, with dovetails) and a box for each side with a socket for every piece.

The board's dark squares stand 0.8 mm proud, so one colour change makes them. Gaps are your printer's push-fit gap plus a
little, and never grow with the size.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import manifold3d
import numpy as np

from . import gameset, makers, text2d
from .makers import CHECK, CHOICE, FONT, SLOT, F, Made

M = manifold3d.Manifold
CS = manifold3d.CrossSection
ROUND = manifold3d.JoinType.Round
GROUP = "Games and puzzles"
U = makers.union

PIECES = ["king", "queen", "bishop", "knight", "rook", "pawn"]
HEIGHT = {"king": 1.0, "queen": 0.9, "bishop": 0.78, "knight": 0.72, "rook": 0.64, "pawn": 0.55}     # of the king's height
BASE = {"king": 0.42, "queen": 0.41, "bishop": 0.37, "knight": 0.39, "rook": 0.38, "pawn": 0.33}      # base across, of the king's height
COUNT = {"king": 1, "queen": 1, "bishop": 2, "knight": 2, "rook": 2, "pawn": 8}
BACK_RANK = ["rook", "knight", "bishop", "queen", "king", "bishop", "knight", "rook"]
SIZES = {"small": (52.0, "Small: the king 52 mm tall"), "standard": (64.0, "Standard: the king 64 mm tall"),
         "large": (78.0, "Large: the king 78 mm tall (needs a big printer)")}
BASE_H = 5.0               # the round base every piece stands on
PLAN_FILE = "piece_plan.json"
DEFAULT_LOOK = {"set_name": "Classic", "theme": "classic", "style": "",
                "side_one": {"name": "Ivory", "hex": "#EDE6D3"}, "side_two": {"name": "Walnut", "hex": "#5B3A29"},
                "board_light": {"name": "Cream", "hex": "#F1E3C6"}, "board_dark": {"name": "Brown", "hex": "#8A5A3B"},
                "box": {"name": "Forest Green", "hex": "#2F5D46"}, "words": {"name": "Walnut", "hex": "#5B3A29"},
                "base": {"name": "Gold", "hex": "#C9A227"},
                "box_plan": "rounded", "box_style": "plain", "lid_edge": "rolled", "badge": "scalloped", "lid_motif": "star"}


# ----------------------------------------------------------------------------
# 1. The plan and the pictures (ChatGPT, through the Codex app: the owner's ChatGPT plan, no money)
# ----------------------------------------------------------------------------
def plan_path(folder):
    return Path(folder) / PLAN_FILE if folder else None


def load_plan(folder):
    p = plan_path(folder)
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p and p.exists() else None
    except (OSError, ValueError):
        return None


def plan_set(theme, folder):
    """Ask ChatGPT to plan a themed chess set; kept in the project and returned."""
    from . import chatgpt
    theme = " ".join(str(theme or "").split())[:160]
    if len(theme) < 3:
        raise ValueError("Type a theme first, for example: African safari animals.")
    colour = {"type": "object", "additionalProperties": False, "required": ["name", "hex"],
              "properties": {"name": {"type": "string"}, "hex": {"type": "string"}}}
    E = lambda *v: {"type": "string", "enum": list(v)}        # noqa: E731
    schema = {"type": "object", "additionalProperties": False,
              "required": ["set_name", "style", "style_rules", "piece_palette", "pieces", "side_one", "side_two", "board_light", "board_dark", "box", "words", "base",
                           "box_plan", "box_style", "lid_edge", "badge", "lid_motif"],
              "properties": {"set_name": {"type": "string"}, "style": {"type": "string"},
                             "style_rules": {"type": "array", "minItems": 4, "maxItems": 8, "items": {"type": "string"}},
                             "piece_palette": {"type": "array", "minItems": 2, "maxItems": 4, "items": {
                                 "type": "object", "additionalProperties": False, "required": ["name", "hex", "use"],
                                 "properties": {"name": {"type": "string"}, "hex": {"type": "string"}, "use": {"type": "string"}}}},
                             "pieces": {"type": "object", "additionalProperties": False, "required": PIECES,
                                        "properties": {p: {"type": "string"} for p in PIECES}},
                             "side_one": colour, "side_two": colour, "board_light": colour, "board_dark": colour, "box": colour,
                             "words": colour, "base": colour,
                             "box_plan": E("rounded", "tin", "crate", "rock", "planter"),
                             "box_style": E("plain", "planks", "stripes", "dots", "scallops"),
                             "lid_edge": E("rolled", "crimp", "bumpers", "scallops"),
                             "badge": E("rounded", "ticket", "scalloped", "tag", "shell", "leaf", "cloud"),
                             "lid_motif": E(*gameset.POOL)}}
    prompt = f"""You are the art director for a 3D-printed themed chess set that a hobby maker will sell on Etsy. Theme: "{theme}".
Each of the six pieces will be drawn as its own picture by an image model, then turned into a 3D model with a picture-to-3D
service (Tripo or Meshy), then printed in one colour per side on a home FDM printer, standing on a round base that is added
later. Plan the set as our OWN design (no brand names, no known characters):
- set_name: a short name for the set (2-3 words) for the box label.
- style: ONE paragraph describing the shared art style for all six pictures so they match (proportions, how cute or
  noble, how detailed, the sculpting style), written as instructions for an image model. Chunky, toylike, sturdy, with no
  thin parts that would snap when printed; every piece reads clearly as its chess role from its silhouette.
- style_rules: 4 to 8 short, concrete rules that keep all six pictures consistent with each other and on theme (for
  example how big heads are compared with bodies, what the eyes look like, how fur, feathers or bark are shown as carved
  texture, what the crowns or royal touches are made of, what never appears). They are added to every picture's words.
- piece_palette: 2 to 4 colours the pieces are painted in (an everyday name, the hex of a commonly sold PLA colour, and what
  it is used for, e.g. "fur", "manes and crowns", "eyes and noses"). Creatures are coloured like the real animals, using
  only these shared colours (one tan can be the lion's and the meerkat's fur), the same way on every piece, so they print
  with the same few filaments. Both sides use the same colours: the bases tell the sides apart. Each colour is a filament.
- pieces: for each of king, queen, bishop, knight, rook, pawn, what that piece is in this theme (a creature, character or
  object) and what makes its role obvious (the king tallest with a crown or crown-like feature, the queen elegant and
  nearly as tall, the bishop with a pointed or mitre-like top, the knight the theme's horse or a charging creature, the
  rook a tower or fortress-like shape, the pawn the smallest and simplest). One or two sentences each.
- colours (an everyday name and the hex of a commonly sold PLA colour): side_one and side_two (the two sides: each
  side's pieces stand on round bases in its colour, and they are also the board's light and dark squares, so a strong
  contrast, good-looking for this theme), board_light and board_dark (as side_one and side_two), box (the board's frame and the boxes), words
  (the box label's words, printed on a label badge in the board_light colour, so they must contrast with it), base (the
  pieces' round bases, if printed in a contrast colour).
- box_plan, box_style, lid_edge, badge, lid_motif: choices for the storage boxes that suit the theme."""
    got = chatgpt.ask_json(prompt, schema, timeout=900)
    got["theme"] = theme
    plan_path(folder).write_text(json.dumps(got, indent=2, ensure_ascii=False), encoding="utf-8")
    return got


# The rules every picture of a set follows, written here (not by ChatGPT) so they never drift from one piece to the next.
SET_RULES = ("STYLE RULES FOR EVERY PIECE OF THIS SET (the six pieces must look like one matching set): a smooth, matte, "
             "sculpted toy look, painted only in the set's palette (below), with the same colours used the same way on every "
             "piece: big flat areas of colour with clean edges, no gradients, no shading painted on, no tiny painted patterns "
             "(markings such as stripes or spots as a few bold colour areas, or as carved relief); the same cute rounded "
             "proportions and the same simple rounded eyes on every creature; the same soft, even level of detail. Camera: front three-quarter view "
             "from slightly above, the same lens on every piece. Light: soft studio light from the upper left. Background: "
             "plain light grey. Framing: the figure centred, filling about 80% of the picture's height, nothing cut off. "
             "Stay strictly within the theme and the piece's description: no extra props, no ground, no base, no text.")
PRINTABLE = ("Chunky, sturdy proportions: nothing thinner than a pencil, no loose or floating parts, arms and tails joined "
             "to the body. It stands directly on flat feet or a flat bottom, with NO base, plinth or ground under it (a base "
             "is added later). Made to be turned into a 3D model.")
ANCHOR = "king"               # drawn first; every other piece is drawn to match it


def picture_prompt(plan, piece, matching=False, fix=None):
    """The words for one piece's picture. `matching`: the anchor piece's picture is shown with them, to be matched."""
    what = f"the {piece.upper()} of a chess set themed '{plan.get('theme', '')}': {plan['pieces'][piece]}"
    if matching:
        head = (f"The attached picture is the {ANCHOR.upper()} from this same chess set. Draw a DIFFERENT piece of the same "
                f"set: {what} Match the attached picture exactly: the same art style, palette and way of colouring, surface "
                "finish, face and eye style, level of detail, proportions, camera angle, lighting, background and framing. "
                f"Copy the STYLE only, never the subject: do not give it the {ANCHOR}'s face, mane, crown, pose or body, "
                "unless its own description asks for them. This is a new figure, and it must read clearly as its own chess "
                "piece. ")
    else:
        head = f"Draw {what} "
    return (head + f"Set style: {plan.get('style', '')} " + " ".join(plan.get("style_rules", [])) + " " + SET_RULES + " "
            + palette_words(plan) + " "
            + PRINTABLE + (f" Fix this from the last picture: {fix}" if fix else ""))


def palette_words(plan):
    """The set's palette, for every picture's words (and the check's)."""
    cols = plan.get("piece_palette") or []
    if not cols:
        return "Palette: one plain warm off-white colour all over (no painted colours)."
    return ("Colour each creature like the real animal it is, using only this palette, the same way on every piece: "
            + "; ".join(f"{c.get('name', '')} {c.get('hex', '')} for {c.get('use', 'details')}" for c in cols) + ".")


def draw_piece(plan, piece, folder, fix=None):
    """Ask ChatGPT for the picture of one piece; kept in the project's pictures folder. Every piece but the king is drawn
    with the king's picture shown to ChatGPT, to match it. Returns its name there."""
    from . import chatgpt, puzzle
    if piece not in PIECES:
        raise ValueError("I don't know that chess piece.")
    anchor = pictures_of(folder).get(ANCHOR)
    ref = Path(folder) / "pictures" / anchor if anchor and piece != ANCHOR else None
    data = chatgpt.draw(picture_prompt(plan, piece, matching=ref is not None, fix=fix), start_from=ref)
    return puzzle.keep_picture(folder, f"chess {piece}", data)


def check_set(plan, folder):
    """Show ChatGPT every piece's picture at once and ask whether they look like one matching set that stays on its
    theme; it names any piece to draw again and how to fix it. Kept in the project and returned."""
    from . import chatgpt
    pics = pictures_of(folder)
    order = [p for p in PIECES if p in pics]
    if len(order) < 2:
        raise ValueError("Draw at least two pieces first.")
    E = lambda *v: {"type": "string", "enum": list(v)}        # noqa: E731
    item = {"type": "object", "additionalProperties": False, "required": ["piece", "problem", "fix"],
            "properties": {"piece": E(*PIECES), "problem": {"type": "string"}, "fix": {"type": "string"}}}
    schema = {"type": "object", "additionalProperties": False, "required": ["matching", "summary", "redraw"],
              "properties": {"matching": {"type": "boolean"}, "summary": {"type": "string"},
                             "redraw": {"type": "array", "items": item}}}
    lines = "\n".join(f"- picture {n + 1}: the {p}: {plan['pieces'][p]}" for n, p in enumerate(order))
    prompt = (f"You are the art director of a themed chess set (\"{plan.get('theme', '')}\", \"{plan.get('set_name', '')}\"). "
              f"The attached pictures are its pieces, in this order:\n{lines}\nThe set's style: {plan.get('style', '')}\n"
              f"{' '.join(plan.get('style_rules', []))}\n{SET_RULES}\n{palette_words(plan)}\n\n"
              "Do they look like ONE matching set, made by one sculptor? Check every piece against the others and against the "
              "rules: only the set's palette, used the same way on every piece, the same art style, face and eye style, proportions and level of "
              "detail, the same camera, lighting, background and framing; each stays within the theme and its own "
              "description, with no extra props, ground or base; each reads clearly as its chess role (the king tallest and "
              "most regal, the pawn smallest and simplest); each would make a good 3D model (one figure, nothing thin or "
              f"loose). The {ANCHOR} sets the style: when a piece differs, that piece is the one to draw again. matching: "
              "true only if no piece needs drawing again. summary: one or two plain sentences for the maker. redraw: each "
              "piece to draw again, what is wrong (plain words) and the fix (a short instruction for the redraw).")
    got = chatgpt.ask_json(prompt, schema, timeout=900, pictures=[Path(folder) / "pictures" / pics[p] for p in order])
    (Path(folder) / "piece_check.json").write_text(json.dumps(got, indent=2, ensure_ascii=False), encoding="utf-8")
    return got


def pictures_of(folder):
    """The newest picture kept for each piece: {piece: name}."""
    pics = Path(folder) / "pictures" if folder else None
    out = {}
    if not pics or not pics.exists():
        return out
    for f in sorted(pics.glob("chess *.png"), key=lambda f: f.stat().st_mtime):
        piece = f.stem.split()[1].split("_")[0] if len(f.stem.split()) > 1 else ""
        if piece in PIECES:
            out[piece] = f.name
    return out


# ----------------------------------------------------------------------------
# 2. Pieces: your models refined, or stand-ins
# ----------------------------------------------------------------------------
def _turned(profile, h):
    """A turned shape: profile is [(radius, height)] as fractions of h."""
    pts = [(max(0.0, r) * h, z * h) for r, z in profile]
    return M.revolve(CS([pts]), 64)


def stand_in(piece, h):
    """A plain, classic piece of height h (above its base), for any piece you haven't made a model of yet."""
    if piece == "pawn":
        body = _turned([(0, 0), (0.34, 0), (0.3, 0.1), (0.16, 0.28), (0.13, 0.55), (0.26, 0.6), (0.26, 0.64), (0.12, 0.66), (0, 0.66)], h)
        return body + M.sphere(0.21 * h, 48).translate((0, 0, 0.8 * h))
    if piece == "rook":
        body = _turned([(0, 0), (0.42, 0), (0.38, 0.12), (0.3, 0.25), (0.3, 0.78), (0.4, 0.82), (0.4, 1.0), (0, 1.0)], h)
        cut = M.cylinder(1.0 * h, 0.28 * h, 0.28 * h, 48).translate((0, 0, 0.9 * h))
        slots = [M.cube((0.9 * h, 0.12 * h, 0.2 * h), True).rotate((0, 0, a)).translate((0, 0, 1.0 * h)) for a in (0, 60, 120)]
        return body - cut - makers.union_solids(slots)
    if piece == "bishop":
        body = _turned([(0, 0), (0.36, 0), (0.3, 0.1), (0.15, 0.3), (0.12, 0.55), (0.24, 0.6), (0.24, 0.63), (0, 0.63)], h)
        mitre = M.sphere(1.0, 48).scale((0.2 * h, 0.2 * h, 0.27 * h)).translate((0, 0, 0.8 * h))
        slit = M.cube((0.5 * h, 0.06 * h, 0.3 * h), True).rotate((0, 35, 0)).translate((0.08 * h, 0, 0.9 * h))
        return body + (mitre - slit) + M.sphere(0.06 * h, 24).translate((0, 0, 1.06 * h - 0.06 * h))
    if piece == "queen":
        body = _turned([(0, 0), (0.38, 0), (0.32, 0.1), (0.15, 0.32), (0.12, 0.62), (0.26, 0.7), (0.3, 0.86), (0.1, 0.86), (0, 0.9)], h)
        balls = [M.sphere(0.06 * h, 20).translate((0.26 * h * math.cos(a), 0.26 * h * math.sin(a), 0.88 * h))
                 for a in np.linspace(0, 2 * math.pi, 8, endpoint=False)]
        return body + makers.union_solids(balls) + M.sphere(0.09 * h, 24).translate((0, 0, 0.93 * h))
    if piece == "king":
        body = _turned([(0, 0), (0.38, 0), (0.32, 0.1), (0.15, 0.32), (0.12, 0.62), (0.27, 0.68), (0.22, 0.8), (0, 0.82)], h)
        cross = M.cube((0.07 * h, 0.07 * h, 0.2 * h), True).translate((0, 0, 0.9 * h)) + M.cube((0.18 * h, 0.07 * h, 0.07 * h), True).translate((0, 0, 0.92 * h))
        return body + cross
    # knight: a horse's head and neck, cut from a flat profile and rounded, on a turned collar
    head = makers.poly([(-0.22, 0.0), (0.22, 0.0), (0.2, 0.25), (0.28, 0.5), (0.3, 0.62), (0.2, 0.78), (0.04, 0.98), (-0.06, 0.9),
                        (-0.1, 1.0), (-0.16, 0.86), (-0.3, 0.72), (-0.38, 0.62), (-0.36, 0.52), (-0.2, 0.52), (-0.1, 0.4), (-0.18, 0.2)])
    head = head.scale((h, h))
    solid = makers.soft_extrude(head, 0.3 * h, 0.0, 0.08 * h).translate((0, 0, -0.15 * h))
    solid = solid.transform(np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0]], dtype=float))      # stand the profile up
    collar = _turned([(0, 0), (0.36, 0), (0.3, 0.1), (0.22, 0.2), (0, 0.2)], h)
    return collar + solid


def refine(model, piece, king_h, square):
    """A piece from a model (or None for a stand-in): its bottom trimmed flat, sized for its role and never wider than a
    square allows, standing centred on its round base. Returns (base, body, base across, fit): fit(part) moves any part of
    the model (one of its colours) exactly as the body was moved (None for a stand-in)."""
    h_total = king_h * HEIGHT[piece]
    base_d = king_h * BASE[piece]
    h_body = h_total - BASE_H
    fit = None
    above_base = M.cube((1e4, 1e4, 1e4), True).translate((0, 0, BASE_H + 5e3))
    if model is None:
        body = stand_in(piece, 1.0)
        bb = body.bounding_box()
        k = h_body / (bb[5] - bb[2])
        kxy = min(k, (base_d - 1.0) / max(bb[3] - bb[0], bb[4] - bb[1]))       # a stand-in is never wider than its base
        body = body.scale((kxy, kxy, k))
    else:
        bb = model.bounding_box()
        tall = bb[5] - bb[2]
        keep = M.cube((1e4, 1e4, 1e4), True).translate((0, 0, bb[2] + 0.03 * tall + 5e3))           # the bottom 3% trimmed off
        trimmed = model ^ keep
        trimmed = makers.drop_specks(trimmed, 1.0)
        bb = trimmed.bounding_box()
        foot = trimmed.slice(bb[2] + 0.02 * (bb[5] - bb[2]))
        fb = foot.bounds() if not foot.is_empty() else (bb[0], bb[1], bb[3], bb[4])
        cx, cy = (fb[0] + fb[2]) / 2, (fb[1] + fb[3]) / 2                  # stood over the middle of where it touches the ground
        wide = max(abs(bb[0] - cx), abs(bb[3] - cx), abs(bb[1] - cy), abs(bb[4] - cy)) * 2
        k = min(h_body / (bb[5] - bb[2]), (square - 3.0) / max(wide, 1e-6))
        body = trimmed.translate((-cx, -cy, -bb[2])).scale((k, k, k))
        foot_w = max(fb[2] - fb[0], fb[3] - fb[1]) * k
        base_d = min(max(base_d, foot_w + 3.0), square - 4.0)              # a base wide enough for its feet
        move = (-cx, -cy, -bb[2])

        def fit(part):
            return ((part ^ keep).translate(move).scale((k, k, k)).translate((0, 0, BASE_H))) ^ above_base
    body = body.translate((0, 0, BASE_H))
    r = base_d / 2
    base = (M.batch_hull([M.cylinder(0.01, r - 0.6, r - 0.6, 96), M.cylinder(0.01, r, r, 96).translate((0, 0, 0.6))]) +
            makers.soft_extrude(CS.circle(r, 96), BASE_H - 0.6, 0.6, 1.2))
    body = body ^ above_base                                                                          # it starts on the base's top
    return base, makers.drop_specks(body, 0.5), base_d, fit


# ----------------------------------------------------------------------------
# 3. The board and the boxes
# ----------------------------------------------------------------------------
def board(square, font):
    """The board: light squares level, dark squares standing 0.8 mm proud, a raised frame round it with the files (a-h)
    and ranks (1-8) cut into it. Returns (light plate, dark squares, frame)."""
    T, b = 6.0, 14.0
    n = 8 * square
    plate = makers.extrude(makers.rounded_rect(n + 0.02, n + 0.02, 0.5), T)
    dark = U(*[makers.rounded_rect(square - 0.6, square - 0.6, 1.2).translate(((c - 3.5) * square, (r - 3.5) * square))
               for r in range(8) for c in range(8) if (r + c) % 2 == 0])
    dark_solid = makers.soft_extrude(dark, 0.8, T, 0.3)
    outer = makers.rounded_rect(n + 2 * b, n + 2 * b, 6.0)
    frame = makers.soft_extrude(outer, T + 1.6, 0.0, 1.0) - makers.extrude(makers.rounded_rect(n, n, 0.5), 20, -1)
    marks = []
    for i in range(8):
        for txt, x, y in ((chr(ord("a") + i), (i - 3.5) * square, -n / 2 - b / 2), (chr(ord("a") + i), (i - 3.5) * square, n / 2 + b / 2),
                          (str(i + 1), -n / 2 - b / 2, (i - 3.5) * square), (str(i + 1), n / 2 + b / 2, (i - 3.5) * square)):
            t = text2d.text_shape(txt, font, 5.5)
            if not t.is_empty():
                marks.append(makers.centred(t).translate((x, y)))
    if marks:
        frame = frame - makers.extrude(U(*marks), 2.0, T + 1.6 - 0.6)
    return plate, dark_solid, frame


def side_box(kit, words, sockets, pitch, king_h, pieces_r):
    """One side's box: a socket for each of its sixteen pieces (four by four), the look's box and lid around them."""
    cols, rows = 4, 4
    iw, idp = cols * pitch + 2.0, rows * pitch + 2.0
    block_h = 6.0
    ih = block_h + king_h - 4.5 + gameset.CLEAR
    lab = gameset.label(kit, words, iw + 2 * gameset.WALL - 8, idp + 2 * gameset.WALL - 8)
    box = gameset.box_and_lid(kit, iw, idp, ih, lab)
    body = box["body"] + makers.extrude(box["cavity"], block_h, gameset.FLOOR - 0.3)
    top = gameset.FLOOR + block_h - 0.3
    spots = []
    for i, (piece, r) in enumerate(zip(sockets, pieces_r)):
        c, rw = i % cols, i // cols
        x, y = (c - 1.5) * pitch, (1.5 - rw) * pitch
        spots.append((piece, x, y))
        body = body - makers.extrude(CS.circle(r + 0.6, 64).translate((x, y)), 10, top - 4.5)
    box["body"] = body
    return box, spots, top - 4.5


# ----------------------------------------------------------------------------
# The template
# ----------------------------------------------------------------------------
def _rgb(hexes):
    from . import colors
    return np.array([colors.from_hex(h) or (128, 128, 128) for h in hexes], dtype=np.float64)


def set_palette(plan, found, most=4):
    """The pieces' shared colours: the plan's palette if ChatGPT made one, or else picked from the models' own colours (the
    biggest first, skipping any too close to one already taken), at most `most`."""
    from . import colors
    planned = [c.get("hex", "") for c in (plan.get("piece_palette") or []) if colors.from_hex(c.get("hex", ""))]
    if planned:
        return planned[:most]
    out = []
    for hexes in found:
        for h in hexes:
            lab = colors._lab(_rgb([h]))[0]
            if all(np.linalg.norm(lab - colors._lab(_rgb([o]))[0]) > 18.0 for o in out) and len(out) < most:
                out.append(h)
    return out


def nearest(hexes, palette_hexes):
    """For each colour, the nearest of the palette's (by how different they look)."""
    from . import colors
    if not palette_hexes:
        return [0] * len(hexes)
    a, b = colors._lab(_rgb(hexes)), colors._lab(_rgb(palette_hexes))
    return [int(np.argmin(np.linalg.norm(b - x, axis=1))) for x in a]


def chess_set(s, output, folder=None, bed=None):
    from . import colour_worker, models, project
    made = Made()
    bed = bed or (256.0, 256.0, 256.0)
    plan = load_plan(folder) or {}
    look = {**DEFAULT_LOOK, **{k: v for k, v in plan.items() if k in DEFAULT_LOOK}}
    king_h = SIZES[s["size"]][0]
    sl = {key: int(s[key + "_slot"]) for key in ("side_one", "side_two", "box", "words")}
    own = s["colours"] == "own"
    # the pieces: each model refined, and (in its own colours) split into one solid per colour
    made_pieces, used, split_up, plain, split_cache = {}, {}, {}, [], {}
    square = round(max(BASE.values()) * king_h + 7.0, 1)
    for piece in PIECES:
        value = str(s.get(piece) or "").strip()
        model = None
        if value:
            try:
                model = models.load(value, folder)
                used[piece] = value
            except ValueError as e:
                made.warnings.append(f"The {piece}: {e} A stand-in is used for now.")
        base, body, base_d, fit = refine(model, piece, king_h, square)
        made_pieces[piece] = (base, [(None, body)], base_d)
        if own and model is not None:
            try:
                if value not in split_cache:                    # (in its own process: see colour_worker; once per model)
                    split_cache[value] = colour_worker.own_colours(value, folder, 6, 1.6)
                _, parts, hexes = split_cache[value]
                moved = [(c, makers.drop_specks(fit(part), 0.05)) for c, part in parts]
                split_up[piece] = ([(c, q) for c, q in moved if not q.is_empty()], hexes)
            except ValueError as e:
                plain.append(piece)
                made.warnings.append(f"The {piece}: {e} It prints in its side's colour.")
    piece_cols = set_palette(plan, [split_up[p][1] for p in PIECES if p in split_up]) if own else []
    first = int(s["piece_slot"])
    for piece, (parts, hexes) in split_up.items():
        to = nearest(hexes, piece_cols)
        by_slot = {}
        for c, q in parts:
            slot = first + to[c]
            by_slot[slot] = q if slot not in by_slot else by_slot[slot] + q
        base, _, base_d = made_pieces[piece]
        made_pieces[piece] = (base, sorted(by_slot.items()), base_d)

    def coloured(piece, side):
        base, parts, _ = made_pieces[piece]
        return [(sl[side], base)] + [(sl[side] if slot is None else slot, q) for slot, q in parts]

    items = []
    for side in ("side_one", "side_two"):
        for piece in PIECES:
            parts = coloured(piece, side)
            items.append({"id": f"{piece.capitalize()} ({look[side]['name']})", "solids": [q for _, q in parts], "qty": COUNT[piece],
                          "colored": parts})
    # the board, set up: its squares in the two sides' colours
    shown = []
    plate, dark, frame = board(square, s["font"])
    if s["board"]:
        items.append({"id": "Board", "solids": [plate, dark, frame], "qty": 1,
                      "colored": [(sl["side_one"], plate), (sl["side_two"], dark), (sl["box"], frame)]})
        shown += [(sl["side_one"], plate, "Board"), (sl["side_two"], dark, "Board"), (sl["box"], frame, "Board")]
    for side, ranks in (("side_one", (0, 1)), ("side_two", (7, 6))):
        for file_ in range(8):
            for rank, piece in ((ranks[0], BACK_RANK[file_]), (ranks[1], "pawn")):
                z = 6.0 + (0.8 if (rank + file_) % 2 == 0 else 0.0)
                turn = 180 if side == "side_two" else 0
                move = lambda q: q.rotate((0, 0, turn)).translate(((file_ - 3.5) * square, (rank - 3.5) * square, z))      # noqa: E731
                shown += [(slot, move(q), "Piece") for slot, q in coloured(piece, side)]
    # the boxes: one for each side
    if s["boxes"]:
        kit = SimpleNamespace(s={"box_plan": "style", "box_style": "style", "lid_motif": "style"}, look=look, font=s["font"])
        order = BACK_RANK + ["pawn"] * 8
        radii = [made_pieces[p][2] / 2 for p in order]
        pitch = 2 * max(radii) + 4.0
        x0 = 8 * square / 2 + 30
        for n, side in enumerate(("side_one", "side_two")):
            words = f"{look.get('set_name', 'Chess')}\n{look[side]['name']}"
            box, spots, floor_z = side_box(kit, words, order, pitch, king_h, radii)
            Wo, Do, H = box["outer"]
            role = {"accent": side, "tile": side, "pip": "side_two", "words": "words", "box": "box"}         # the box parts' colours
            lid_parts = [(sl["box"], box["lid"])] + [(sl[role.get(r_, "box")], q) for r_, q in box["lid_parts"]]
            box_parts = [(sl[role[r_]] if r_ in role else sl["box"], q) for r_, q in box["extras"] if not q.is_empty()]
            box_parts = [(sl["box"], box["body"])] + box_parts
            items.append({"id": f"Box ({look[side]['name']})", "solids": [q for _, q in box_parts], "qty": 1, "colored": box_parts})
            items.append({"id": f"Lid ({look[side]['name']})", "solids": [q for _, q in lid_parts], "qty": 1, "colored": lid_parts})
            at = (x0 + Wo / 2, (n - 0.5) * (Do + 14), 0)
            for slot, q in box_parts:
                shown.append((slot, q.translate(at), "Box"))
            if n == 1:                                          # the second box shown closed, its lid on
                for slot, q in lid_parts:
                    shown.append((slot, q.translate((at[0], at[1], H)), "Lid"))
            else:
                for piece, x, y in spots[:8]:
                    for slot, q in coloured(piece, side):
                        shown.append((slot, q.translate((at[0] + x, at[1] + y, floor_z)), "Piece"))
        made.notes.append(f"Two boxes, one for each side, each with a socket for every one of its sixteen pieces. Their lids "
                          f"sit on a thin collar ({gameset.fit_gap(0.1):.2f} mm of air each side).")
    plates = project.pack(items, bed)
    made.plates = []
    for n, pl in enumerate(plates):
        objs = [{"name": c["name"], "parts": [(slot, sol, c["name"]) for slot, sol in c["colored"]]} for c in pl["colored"]]
        made.plates.append({"id": f"plate{n + 1}", "title": f"Plate {n + 1}", "objects": objs})
    made.solids = [part for pl in made.plates for o in pl["objects"] for part in o["parts"]]
    made.preview = shown
    made.home_solids = [p for p in shown if p[2] in ("Board", "Piece") and p[1].bounding_box()[0] < 8 * square / 2 + 10]
    made.view = 0.55
    made.palette = palette(s, look, piece_cols)
    have = [p for p in PIECES if p in used]
    missing = [p for p in PIECES if p not in used]
    made.notes.append(f"A {look.get('set_name', 'chess')} set: the king is {king_h:.0f} mm tall and squares are {square:g} mm. "
                      + ("The pieces print in their own colours, and the base's colour shows the side "
                         f"({look['side_one']['name']} or {look['side_two']['name']}), like the board's squares. "
                         if own else "Each side prints in its own colour. ")
                      + (f"Made from your models: {', '.join(have)}. " if have else "")
                      + (f"Stand-ins (until you add your models): {', '.join(missing)}." if missing else ""))
    if own and piece_cols:
        made.notes.append(f"Filaments: {sl['side_one']} and {sl['side_two']} the two sides (bases and squares), {sl['box']} the frame and "
                          f"boxes, {sl['words']} the label words, and {first} to {first + len(piece_cols) - 1} the pieces' own colours "
                          "(shared by every piece, so the lion's tan and the meerkat's tan are one filament). Each colour goes 1.6 mm deep.")
    made.notes.append("Pieces made from your models usually need supports under arms, heads and tails: let your slicer add tree "
                      "supports. The board's dark squares stand 0.8 mm proud, so a colour change at that height makes them.")
    if not plan:
        made.notes.append("Type a theme in the box at the top and ChatGPT plans the set and draws the six pieces for you to turn into models.")
    return made


def palette(s, look, piece_cols=()):
    out = [None] * 8
    for key in ("side_one", "side_two", "box", "words"):
        n = int(s[key + "_slot"]) - 1
        if out[n] is None:
            out[n] = look[key]["hex"].lower()
    for i, h in enumerate(piece_cols):
        n = int(s["piece_slot"]) - 1 + i
        if 0 <= n < 8 and out[n] is None:
            out[n] = h.lower()
    from . import colors
    return [c or colors.SLOT_COLORS[i] for i, c in enumerate(out)]


TEMPLATES = {
    "chess_set": {
        "title": "Chess set from your models", "group": GROUP, "outputs": ["3d"], "build": chess_set, "needs_folder": True,
        "about": "Type a theme: ChatGPT plans the set and draws each piece for Tripo or Meshy. Bring the models back and "
                 "Articulator makes the whole chess set from them: pieces sized and on round bases in two colours, the board "
                 "and a box for each side.",
        "fields": [
            F("theme", "Theme (ChatGPT plans the set and draws the six pieces)", "piecepics", ""),
            *[F(p, f"The {p} (your model from Tripo or Meshy)", "model", "") for p in PIECES],
            CHOICE("size", "Size", "standard", {k: v[1] for k, v in SIZES.items()}),
            CHOICE("colours", "Colours", "own", {"own": "Pieces in their own colours; the bases show the side",
                                                   "side": "Each side in one colour"}),
            CHECK("board", "The board", True),
            CHECK("boxes", "A box for each side", True),
            FONT("Fredoka Bold"),
            SLOT("side_one_slot", "First side (its bases, the light squares)", 1),
            SLOT("side_two_slot", "Second side (its bases, the dark squares)", 2),
            SLOT("box_slot", "Board frame and boxes", 3), SLOT("words_slot", "Box label words", 4),
            SLOT("piece_slot", "The pieces' own colours start at", 5),
        ]},
}


def _join_library():
    makers.TEMPLATES.update(TEMPLATES)
    if "chess_set" in getattr(makers, "BIG_TOYS", ()):            # (loaded after the library: mark it a big toy here)
        makers._mark_big()


_join_library()
