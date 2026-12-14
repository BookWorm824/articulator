"""Story book lamp (group D, 4 December 2026): a hardback book standing up, whose front cover is a lithophane.

The book prints in one white filament. Its front cover is thin where it should glow and thick where it should be dark:
the picture in the middle, the title glowing in a band at the top and a name glowing in a band at the bottom, inside a
dark frame with a fine glowing line round the picture. The rest is a real-looking hardback: covers a little bigger
than the pages, a rounded spine with two raised bands, and fine page lines on the top and on the open side, which is
gently hollowed like a real book's.

Inside, the book is hollow and open underneath. The inside of its top slopes down to the back at 45 degrees, so it
prints standing up with no supports, and the whole front cover is still lit. It stands in a low base that hides a puck
light (battery or USB LED only). The base prints upside down, so it needs no supports either.

Everything is worked out on this computer; the picture is never sent anywhere.
"""
from __future__ import annotations

import math

import manifold3d
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from . import makers
from . import ball_lamp as lamp   # (the module, not its names: ball_lamp loads makers, which loads this file)
from .makers import CHECK, CHOICE, CS, MM, SLOT, F, Made, when

M = manifold3d.Manifold
ROUND = manifold3d.JoinType.Round
GROUP = "Pictures and photos"
STEP = 0.45            # how far apart the cover's thickness points are (mm)
BACK_T = 2.4           # the back cover and the page walls (mm): thick enough to stay fairly dark
WALL = 2.0
LIP = 2.5              # how far the covers stand out past the pages (mm)
RECESS = 3.0           # how deep the book stands in its base (mm)
STYLE = ("A storybook cover illustration of the subject, as a photo-realistic or painted picture with strong contrast between "
         "light and dark, the subject large and centred, a simple background, no words or lettering (it glows through the "
         "front cover of a book-shaped lamp; the title is added separately).")


# ----------------------------------------------------------------------------
# The front cover: how thick it is at every point
# ----------------------------------------------------------------------------
def _text_mask(text, font, xs, zs, box):
    """Where the words are, on the cover's grid: the words as big as fit in box (x0, z0, x1, z1), centred."""
    from . import text2d
    if not str(text).strip():
        return np.zeros((len(zs), len(xs)), dtype=bool)
    cs = text2d.text_shape(str(text).strip(), font, 20.0)
    if cs.is_empty():
        return np.zeros((len(zs), len(xs)), dtype=bool)
    w, h = makers.size_of(cs)
    x0, z0, x1, z1 = box
    k = min((x1 - x0) / w, (z1 - z0) / h)
    cs = makers.centred(cs).scale((k, k)).translate(((x0 + x1) / 2, (z0 + z1) / 2))
    return makers._raster(cs, xs, zs)


def layout(W, H):
    """Where things are on the front cover: the frame's width, the title band, the name band and the picture (each
    (x0, z0, x1, z1), z up from the bottom of the book)."""
    frame = max(5.0, 0.055 * W)
    band = max(10.0, 0.14 * H)
    low = RECESS + frame * 0.6                                 # (the bottom few mm stand in the base)
    title = (frame + 1.0, H - frame - band, W - frame - 1.0, H - frame)
    name = (frame + 1.0, low, W - frame - 1.0, low + band * 0.75)
    picture = (frame, name[3] + 2.5, W - frame, title[1] - 2.5)
    return frame, title, name, picture


def cover_thickness(W, H, picture, fit, title, name, font, thin, thick, contrast, line=True):
    """The front cover's thickness on a grid: (xs, zs, T[z, x]). Light parts thin (they glow), dark parts thick."""
    xs = np.arange(0.0, W + 1e-9, STEP)
    xs[-1] = W
    zs = np.arange(0.0, H + 1e-9, STEP)
    zs[-1] = H
    X, Z = np.meshgrid(xs, zs)
    T = np.full(X.shape, float(thick))                         # dark everywhere to start: the frame and the bands
    frame, tbox, nbox, pbox = layout(W, H)
    # the picture
    if picture is not None:
        from scipy import ndimage
        im = lamp._grey(picture, contrast)
        x0, z0, x1, z1 = pbox
        bw, bh = x1 - x0, z1 - z0
        w, h = im.size
        if fit == "whole":                                     # the whole picture, as big as fits, on a dark ground
            k = min(bw / w, bh / h)
            cw, ch = w * k, h * k
            x0, x1 = (pbox[0] + pbox[2]) / 2 - cw / 2, (pbox[0] + pbox[2]) / 2 + cw / 2
            z0, z1 = (pbox[1] + pbox[3]) / 2 - ch / 2, (pbox[1] + pbox[3]) / 2 + ch / 2
        else:                                                  # fills the space, its edges cropped
            want = bw / bh
            if w / h > want:
                nw = int(round(h * want))
                im = im.crop(((w - nw) // 2, 0, (w - nw) // 2 + nw, h))
            else:
                nh = int(round(w / want))
                im = im.crop((0, (h - nh) // 2, w, (h - nh) // 2 + nh))
        px = max(64, int((x1 - x0) / (STEP * 0.8)))
        im = im.resize((px, max(64, int(px * (z1 - z0) / (x1 - x0)))), Image.LANCZOS)
        grey = np.asarray(im, dtype=float) / 255.0
        rows, cols = grey.shape
        on = (X >= x0) & (X <= x1) & (Z >= z0) & (Z <= z1)
        g = ndimage.map_coordinates(grey, [(z1 - Z[on]) / (z1 - z0) * (rows - 1), (X[on] - x0) / (x1 - x0) * (cols - 1)],
                                    order=1, mode="nearest")
        T[on] = thin + (1 - g) * (thick - thin)
        if line:                                               # a fine glowing line round the picture, 1.5 mm out
            gap, lw = 1.5, 0.9
            ring = (X >= x0 - gap - lw) & (X <= x1 + gap + lw) & (Z >= z0 - gap - lw) & (Z <= z1 + gap + lw) \
                & ~((X > x0 - gap) & (X < x1 + gap) & (Z > z0 - gap) & (Z < z1 + gap))
            T[ring] = thin
    # the title and the name glow: thin letters in their dark bands
    for text, box in ((title, tbox), (name, nbox)):
        mask = _text_mask(text, font, xs, zs, box)
        if mask.any():                                         # a little bolder, so fine serifs still glow
            from scipy import ndimage
            mask = ndimage.binary_dilation(mask, iterations=1)
        T[mask] = thin
    # the cover stands up as it prints: where it gets thicker going up, it may only lean out 45 degrees (no ledges)
    for i in range(1, len(zs)):
        T[i] = np.minimum(T[i], T[i - 1] + (zs[i] - zs[i - 1]))
    return xs, zs, T


def slab(xs, zs, T, back):
    """The front cover as one sealed solid: its back face flat at y = back, its front face T[z, x] in front of that, so
    the thin parts (that glow) are sunk into the cover like carving and the thick parts are flush at y = 0."""
    nz, nx = T.shape
    X, Z = np.meshgrid(xs, zs)
    outer = np.stack([X, back - T, Z], axis=-1).reshape(-1, 3)
    inner = np.stack([X, np.full_like(X, back), Z], axis=-1).reshape(-1, 3)
    n = nz * nx
    idx = np.arange(n).reshape(nz, nx)
    a, b = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel()
    c, d = idx[1:, 1:].ravel(), idx[1:, :-1].ravel()
    faces = [np.column_stack([a, b, c]), np.column_stack([a, c, d]),               # the front, facing -y
             np.column_stack([a, c, b]) + n, np.column_stack([a, d, c]) + n]        # the back, facing +y
    loop = np.concatenate([idx[0, :], idx[1:, -1], idx[-1, -2::-1], idx[-2:0:-1, 0]])
    p, q = loop, np.roll(loop, -1)
    faces += [np.column_stack([q, p, p + n]), np.column_stack([q, p + n, q + n])]  # the four edges
    verts = np.vstack([outer, inner])
    tri = np.vstack(faces)
    solid = M(manifold3d.Mesh64(vert_properties=verts.astype(np.float64), tri_verts=tri.astype(np.uint64)))
    if solid.is_empty() or solid.status() != manifold3d.Error.NoError or solid.volume() < 0:
        solid = M(manifold3d.Mesh64(vert_properties=verts.astype(np.float64), tri_verts=tri[:, ::-1].astype(np.uint64)))
    return solid


# ----------------------------------------------------------------------------
# The book
# ----------------------------------------------------------------------------
def spine_shape(D, bulge):
    """The rounded spine seen from above: from the front cover's edge round to the back cover's, bulging out to the left."""
    pts = [(0.0, 0.0)] + [(-bulge * math.sin(math.pi * k / 24), D * k / 24) for k in range(1, 24)] + [(0.0, D)]
    return makers.poly(pts)


def fore_edge_x(W, y, y0, y1):
    """Where the pages' open side is at depth y: hollowed 1.2 mm in the middle, like a real book."""
    f = np.clip((y - y0) / max(y1 - y0, 1e-6), 0, 1)
    return W - LIP - 1.2 * np.sin(math.pi * f)


def book(W, H, D, cover, thick):
    """The whole book as it stands (and prints): x across (spine on the left at x = 0), y from the front cover (0) to
    the back, z up. `cover` is the front cover's solid. Returns (book, the hollow's outline from above)."""
    bulge = max(3.0, 0.16 * D)
    y0, y1 = thick, D - BACK_T                                # between the covers
    # from above: front cover board, back cover board, the pages between, the spine
    pages_pts = [(0.0, y0)] + [(float(fore_edge_x(W, y, y0, y1)), float(y)) for y in np.linspace(y0, y1, 25)] + [(0.0, y1)]
    pages = makers.poly(pages_pts)
    back = CS.square((W, BACK_T)).translate((0, D - BACK_T)).offset(-0.8, ROUND).offset(0.8, ROUND)
    spine = spine_shape(D, bulge)
    body = pages.extrude(H - LIP) + back.extrude(H) + spine.extrude(H)
    # the hollow: open underneath, its top sloping down to the back at 45 degrees (prints without supports)
    hollow_cs = CS.square((W - LIP - 1.2 - WALL - 2.0, y1 - y0 + 0.2)).translate((2.0, y0 - 0.2))
    top_front = H - LIP - WALL
    ya = y0 - 0.2
    side = makers.poly([(ya, -5.0), (y1, -5.0), (y1, top_front - (y1 - ya)), (ya, top_front)])   # its top slopes at 45 degrees
    hb = hollow_cs.bounds()
    hollow = side.extrude(hb[2] - hb[0]).rotate((90, 0, 90)).translate((hb[0], 0, 0))
    body = body - hollow
    # page lines: fine grooves on the top of the pages and down the open side
    grooves = []
    for y in np.arange(y0 + 1.2, y1 - 0.8, 1.6):
        grooves.append(M.cube((W - LIP - 0.5, 0.5, 0.8)).translate((0.5, y - 0.25, H - LIP - 0.4)))
        x = float(fore_edge_x(W, y, y0, y1))
        grooves.append(M.cube((0.8, 0.5, H - LIP - 1.0 - RECESS)).translate((x - 0.4, y - 0.25, RECESS)))
    body = body - M.batch_boolean(grooves, manifold3d.OpType.Add)
    # two raised bands across the spine, V-shaped so they print standing up
    off = spine.offset(1.4, ROUND, circular_segments=32) ^ CS.square((bulge + 3.0, D)).translate((-bulge - 3.0, 0.0))
    for zc in (H * 0.14, H * 0.86):
        thin_ = spine.extrude(0.01)
        wide = off.extrude(0.01)
        ridge = M.batch_hull([thin_.translate((0, 0, zc - 1.4)), wide.translate((0, 0, zc))]) \
            + M.batch_hull([wide.translate((0, 0, zc)), thin_.translate((0, 0, zc + 1.4))])
        body = body + ridge
    return body + cover, hollow_cs


def base_for(W, D, bulge, light_w, light_h, cable, fit):
    """A low base the book stands in, hollow underneath for a puck light (standing on the table under it), with an
    opening under the book's hollow. Returns (base as it stands, base as it prints: upside down)."""
    top_t = RECESS + 2.0
    height = light_h + 1.0 + top_t
    bw = max(W + bulge, light_w) + 18.0
    bd = max(D, light_w) + 18.0
    cx, cy = (W - bulge) / 2, D / 2
    plan = CS.square((bw, bd), True).offset(-4.0, ROUND).offset(4.0, ROUND, circular_segments=48).translate((cx, cy))
    solid = plan.extrude(height - 2.0) + M.batch_hull([plan.extrude(0.01).translate((0, 0, height - 2.01)),
                                                         plan.offset(-2.0, ROUND).extrude(0.01).translate((0, 0, height - 0.01))])
    inner = CS.square((bw - 6.0, bd - 6.0), True).translate((cx, cy))
    solid = solid - inner.extrude(light_h + 1.0)             # room round the light
    return solid, height, (cx, cy)


def story_book_lamp(s, output, folder=None, bed=None):
    from .pictures import picture_file
    made = Made()
    W, H, D = float(s["width"]), float(s["height"]), float(s["depth"])
    thin, thick = float(s["min_t"]), float(s["max_t"])
    path = picture_file(s, folder, made) if s["photo"] else None
    xs, zs, T = cover_thickness(W, H, path, s["fit"], s["title"], s["name"], s["font"], thin, thick, s["contrast"])
    cover = slab(xs, zs, T, thick)
    body, hollow_cs = book(W, H, D, cover, thick)
    bulge = max(3.0, 0.16 * D)
    fit = lamp.makers_fit()
    base, height, (cx, cy) = base_for(W, D, bulge, s["light_w"], s["light_h"], s["cable"], fit)
    # the book stands in a pocket in the base's top (a loose fit, so it lifts out), over an opening into the light
    foot = (CS.square((W, D)) + spine_shape(D, bulge)).offset(fit + 0.2, ROUND, circular_segments=32)
    base = base - foot.extrude(RECESS + 0.01).translate((0, 0, height - RECESS))
    # open under the book except a narrow ledge its walls stand on: the base prints upside down, so the pocket's ceiling
    # is only ever a short bridge (a wide spine or a big book would otherwise leave a big flat ceiling in the air)
    sole = (CS.square((W, D)) + spine_shape(D, bulge)).offset(-2.5, ROUND, circular_segments=32)
    base = base - (sole + hollow_cs.offset(-0.5, ROUND)).extrude(height).translate((0, 0, 0.5))
    if s["cable"]:
        bb = base.bounding_box()
        base = base - M.cube((12.0, (bb[4] - bb[1]) / 2 + 2.0, s["light_h"] * 0.6)).translate((cx - 6.0, cy, -0.01))
    # as it prints: the book standing, the base upside down beside it
    printed_base = base.rotate((180, 0, 0)).translate((0, 0, height))
    pb = printed_base.bounding_box()
    gap = 10.0
    made.add(s["slot"], body, "book")
    made.add(s["base_slot"], printed_base.translate((W + gap - pb[0] + 4.0, -(pb[1] + pb[4]) / 2 + D / 2, 0)), "base")
    made.preview = [(s["base_slot"], base, "base"), (s["slot"], body.translate((0, 0, height - RECESS)), "book")]
    made.view = "front"
    lit = lit_picture(xs, zs, T, W, H)
    made.home = lit
    made.extra_files.append(("how_it_looks_lit.png", lamp.as_file(lit), "How it looks with the light on (a picture)"))
    if bed and (max(W + bulge, D) > min(bed[0], bed[1]) or H > bed[2]):
        made.warnings.append(f"The book is {H:.0f} mm tall and {W:.0f} mm wide, bigger than your printer. Make it smaller.")
    if s["photo"] is False and not str(s["title"]).strip() and not str(s["name"]).strip():
        made.warnings.append("The cover has no picture and no words, so nothing will glow but the plain cover.")
    made.notes.append(f"The book is {W:.0f} mm wide, {H:.0f} mm tall and {D:.0f} mm thick. Print it standing up, in white filament, "
                      "with the walls filled in solid (100% infill) and fine layers. It needs no supports: inside, its top slopes.")
    made.notes.append(f"The front cover is the lamp: thin ({thin:g} mm) where it glows (the picture, the title, the name and a fine line round "
                      f"the picture), thick ({thick:g} mm) where it stays dark.")
    made.notes.append("The base prints upside down (no supports) and stands over the light: a battery or USB LED puck light "
                      f"up to {s['light_w']:g} mm wide and {s['light_h']:g} mm tall. Never a candle or a hot bulb.")
    made.notes.append("The Files step has a picture of how it should look lit. It is worked out from the thicknesses, not a photo of a print.")
    return made


def lit_picture(xs, zs, T, W, H, size=520):
    """The front cover as it looks in the dark with the light on, standing on its dark base."""
    light = np.exp(-(T - lamp.THINNEST) * 0.75) * 0.95
    rgb = np.stack([np.interp(light, lamp.GLOW[:, 0], lamp.GLOW[:, c]) for c in (1, 2, 3)], axis=-1)[::-1]
    im = Image.fromarray(rgb.astype(np.uint8), "RGB")
    scale = size / max(W, H)
    cw, ch = int(W * scale), int(H * scale)
    im = im.resize((cw, ch), Image.LANCZOS)
    spine = int(max(4, 0.06 * W * scale))
    base_h = int(0.13 * H * scale)
    page = Image.new("RGBA", (cw + spine + 2 * spine, ch + base_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(page)
    draw.rectangle([spine, 0, spine * 2, ch - 1], fill=(70, 34, 12, 255))       # the spine, faintly lit
    page.paste(im, (spine * 2, 0))
    draw.rounded_rectangle([0, ch - int(base_h * 0.25), page.size[0] - 1, ch + base_h - 1], radius=max(2, base_h // 4),
                           fill=(30, 26, 40, 255))
    return page.filter(ImageFilter.GaussianBlur(0.5))


TEMPLATES = {
    "story_book_lamp": {
        "title": "Story book lamp", "group": GROUP, "outputs": ["3d"], "build": story_book_lamp, "needs_folder": True,
        "picture_style": STYLE,
        "about": "A hardback book standing up, whose front cover glows with your picture, a title and a name when the light inside "
                 "is on: a lithophane, printed in one white filament, on a base that hides a puck light.",
        "fields": [F("title", "Title on the cover", "text", "A Magical Adventure"),
                   F("name", "Name at the bottom", "text", "starring Mia"),
                   F("font", "Font for the words", "font", "DM Serif Display"),
                   CHECK("photo", "A picture on the cover", True),
                   when(F("picture", "Picture", "picture", "sample:reindeer"), photo=[True]),
                   when(CHOICE("fit", "The picture", "fill", {"fill": "Fills the space (its edges may be cropped)", "whole": "Is shown whole"}),
                        photo=[True]),
                   MM("height", "Book height", 130, 80, 240), MM("width", "Book width", 100, 60, 200), MM("depth", "Book thickness", 36, 26, 80),
                   when(F("contrast", "Contrast (%)", "number", 120, min=50, max=250, step=10), photo=[True]),
                   MM("light_w", "Puck light width", 70, 20, 120), MM("light_h", "Puck light height", 25, 8, 60),
                   CHECK("cable", "A gap at the back of the base (for a lead)", True),
                   MM("min_t", "Thinnest (brightest)", 0.7, 0.6, 1.5, step=0.1), MM("max_t", "Thickest (darkest)", 2.8, 1.8, 4, step=0.1),
                   SLOT("slot", "Book colour (white)", 1), SLOT("base_slot", "Base colour", 3)]},
}


def _join_library():
    makers.TEMPLATES.update(TEMPLATES)


_join_library()
