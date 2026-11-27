"""The maker library, Batch 4: photo and picture tools (the plan: articulator-plan-makers.md).

Each starts from a picture: your own, a built-in sample, or one ChatGPT draws (the same picture panel as the puzzle maker).
The picture's outline and colours are worked out by the puzzle maker's engine (puzzle.analyse), all on this computer.
"""
from __future__ import annotations

import io
import math

import manifold3d
import numpy as np
from PIL import Image, ImageEnhance, ImageOps

from . import gifts, makers, puzzle, repair, text2d  # noqa: F401
from .makers import CS, CHECK, CHOICE, FONT, MM, SLOT, TEXT, F, Made, extrude, only, rounded_rect, size_of, union

GROUP = "Pictures and photos"
ROUND = manifold3d.JoinType.Round
M = manifold3d.Manifold
PICTURE = F("picture", "Picture", "picture", "sample:reindeer")


def picture_file(s, folder, made):
    path = puzzle.picture_path(s["picture"], folder)
    if path is None:
        made.warnings.append("I couldn't find the picture. Choose a picture again.")
        path = puzzle.SAMPLES / "reindeer.png"
    return path


def worked_out(s, folder, made, size, colours, shape="subject"):
    """The picture's outline and colour areas at `size` mm (longest side), from the puzzle maker's engine."""
    path = picture_file(s, folder, made)
    from . import drawing
    svg = drawing.drawing_for(path)
    if svg is not None:                                  # a drawing: use its exact shapes
        try:
            a = drawing.analyse(svg, float(size), int(colours), bool(s.get("no_white", False)))
            made.notes.extend(a["notes"])
            return a
        except ValueError as e:
            made.notes.append(str(e) + " Using its picture instead.")
    a = puzzle.analyse(str(path), path.stat().st_mtime, float(size), shape, int(colours), 1, False)
    made.notes.extend(n for n in a["notes"] if "pieces" not in n and "bits" not in n)
    return a


def backing_for(kind, outline, border):
    if kind == "outline":
        return outline.offset(border, ROUND, circular_segments=48).offset(-1, ROUND).offset(1, ROUND)
    w, h = size_of(outline)
    b = outline.bounds()
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    if kind == "circle":
        return makers.circle(math.hypot(w, h) * 0.86 + 2 * border).translate((cx, cy))
    if kind == "heart":
        return makers.heart((w + 2 * border) * 1.35, (h + 2 * border) * 1.4).translate((cx, cy - h * 0.08))
    if kind == "rounded":
        return rounded_rect(w + 2 * border + 4, h + 2 * border + 4, min(w, h) * 0.2).translate((cx, cy))
    return outline


# ----------------------------------------------------------------------------
# Picture keychain, charm, magnet, ornament, badge reel topper
# ----------------------------------------------------------------------------
ITEMS = {"keychain": "Keychain (loop on top)", "charm": "Charm (small hole)", "ornament": "Ornament (loop on top)", "magnet": "Magnet",
         "badge": "Badge reel topper", "straw": "Straw topper", "plain": "Just the picture"}


def picture_charm(s, output, folder=None, bed=None):
    made = Made()
    a = worked_out(s, folder, made, s["size"], s["colours"])
    outline, regions, palette = a["outline"], a["regions"], a["palette"]
    made.palette = palette
    base = backing_for(s["backing"], outline, s["border"])
    item = s["item"]
    if item in ("keychain", "ornament"):
        base = makers.with_loop(base, "top", s["hole_mm"])
    elif item == "charm":
        base = makers.with_loop(base, "top", min(s["hole_mm"], 3.0), wall=1.8)
    if output == "3d" and item == "straw":
        return straw_topper(made, s, a, base, outline, regions)
    if output == "3d":
        t, inlay = s["thick"], s["inlay"]
        if item == "magnet":
            t = max(t, s["magnet_t"] + 0.2 + 1.0)
        body = extrude(base, t)
        patches = []
        for c, reg in enumerate(regions):
            patch = puzzle._clean(reg ^ outline)
            if not patch.is_empty():
                patches.append((c + 1, patch))
        if patches:
            body = body - extrude(union(*[p for _, p in patches]), inlay + 1, t - inlay)
        if item == "magnet":
            body = body - extrude(CS.circle(s["magnet_d"] / 2 + 0.15, 64).translate(_middle(base)), s["magnet_t"] + 0.2 + 0.01, -0.01)
            made.notes.append(f"Push a {s['magnet_d']:g} x {s['magnet_t']:g} mm magnet into the pocket underneath.")
        if item == "badge":
            body = body - extrude(CS.circle(16.2, 64).translate(_middle(base)), 1.2 + 0.01, -0.01)
            made.notes.append("The round dip underneath fits the front of a standard badge reel (32 mm). Glue it on.")
        soften = makers.round_cutter(base, t, 0.6)                 # the top edge rounded over, colours and all
        made.add(s["base_slot"], body - soften if not soften.is_empty() else body, "back")
        for slot, patch in patches:
            colour = extrude(patch, inlay, t - inlay)
            made.add(slot, colour - soften if not soften.is_empty() else colour, f"colour {slot}")
        made.notes.append("The picture's colours print flush on top: " + ", ".join(f"filament {c + 1} {puzzle.colour_name(rgb)}"
                          for c, rgb in enumerate(a["rgb"])) + f"; the back is filament {s['base_slot']}.")
    else:
        made.cut(base)
        dark, lines = [], []
        for c, reg in enumerate(regions):
            patch = puzzle._clean(reg ^ outline)
            if patch.is_empty():
                continue
            (dark if np.mean(a["rgb"][c]) < 90 else lines).append(patch)
        if dark:
            made.cut(union(*dark), "engrave")
        for p in lines:
            made.cut(p, "score")
        if s["backing"] != "outline":
            made.cut(outline, "score")
    return made


def straw_topper(made, s, a, base, outline, regions):
    """The picture with a straw sleeve on its back. It prints face down (the colours on the bed, so the face is smooth),
    so the picture is made back to front here and reads the right way when it's turned over."""
    from . import calibrate
    from .marble import teardrop
    fit = float(calibrate.current().get("fit", 0.15))
    t, inlay = s["thick"], s["inlay"]
    base, outline = base.mirror((1, 0)), outline.mirror((1, 0))
    b = base.bounds()
    cx = (b[0] + b[2]) / 2
    r = s["straw_d"] / 2 + fit
    cw = 2 * r + 4.0                                  # the sleeve: 2 mm of plastic each side of the straw
    length = min(22.0, (b[3] - b[1]) * 0.55)
    sleeve = makers.rounded_rect(cw, length, 2.0).translate((cx, b[1] + length / 2))
    tall = max(t, 2 * r + 3.2)
    body = extrude(union(base, sleeve), t) + extrude(sleeve, tall - t, t)
    zc = tall / 2 + 0.3
    bore = extrude(teardrop(r), length - 3.0).transform(np.array([[1, 0, 0, cx], [0, 0, -1, b[1] + length - 3.0], [0, 1, 0, zc]], float))
    bore = bore + M.cylinder(3.0, r, r, 32).rotate((90, 0, 0)).translate((cx, b[1] + 1.0, zc))   # the open end, straight through the bottom edge
    body = body - bore
    patches = []
    for c, reg in enumerate(regions):
        patch = puzzle._clean(reg.mirror((1, 0)) ^ outline)
        if not patch.is_empty():
            patches.append((c + 1, patch))
    if patches:
        body = body - extrude(union(*[p for _, p in patches]), inlay + 0.01, -0.01)
    made.add(s["base_slot"], body, "back")
    for slot, patch in patches:
        made.add(slot, extrude(patch, inlay), f"colour {slot}")
    made.notes.append(f"Prints face down (the picture is on the bed, so it comes out smooth) with the straw sleeve on its back. It fits a "
                      f"{s['straw_d']:g} mm straw, pushed up from the bottom edge. Wash it by hand.")
    made.notes.append("The picture's colours: " + ", ".join(f"filament {c + 1} {puzzle.colour_name(rgb)}" for c, rgb in enumerate(a["rgb"]))
                      + f"; the back is filament {s['base_slot']}.")
    return made


def _middle(cs):
    b = cs.bounds()
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


# ----------------------------------------------------------------------------
# Cookie cutter: from a picture's outline, a shape, or a name
# ----------------------------------------------------------------------------
# the same shapes as the ornaments (gifts.SHAPES), listed here so this file can load before the gifts file has finished
COOKIE_FROM = {"picture": "The picture's outline", "name": "A name", "circle": "Circle", "bauble": "Bauble", "star": "Star", "heart": "Heart",
               "tree": "Christmas tree", "stocking": "Stocking", "mitten": "Mitten", "bell": "Bell", "house": "House", "snowflake": "Snowflake",
               "gingerbread": "Gingerbread person", "scalloped": "Scalloped circle", "evergreen": "Evergreen tree", "fir": "Fir tree", "snowman": "Snowman", "reindeer": "Reindeer",
               "angel": "Angel", "present": "Present", "santa_hat": "Santa hat"}


def cookie_cutter(s, output, folder=None, bed=None):
    made = Made()
    src = s["from"]
    if src == "picture":
        a = worked_out(s, folder, made, s["size"], 4)
        shape = a["outline"]
        inner = [puzzle._clean(r ^ shape.offset(-3, ROUND), thinnest=1.5) for r in a["regions"]] if s["details"] else []
    elif src == "name":
        cs, _ = text2d.joined(s["text"] or "Mia", s["font"], 20.0, dots="join", bar="auto")
        if cs.is_empty():
            made.warnings.append("Type a name first.")
            return made
        w, h = size_of(cs)
        k = s["size"] / max(w, h)
        letters = makers.centred(cs).scale((k, k))
        shape = makers.blob(letters, 2.0)
        inner = []
    else:
        shape, _ = gifts.shape_of(src, s["size"])
        inner = []
    shape = CS.compose([CS([max(shape.to_polygons(), key=lambda q: abs(CS([q]).area()))])]) if shape.to_polygons() else shape   # just the outside edge
    # a cutter prints edge up and is turned over to press, so it's made back to front: the cookie then reads the right way
    shape = shape.mirror((1, 0))
    inner = [p.mirror((1, 0)) for p in inner]
    wall, height, flange, flange_h = s["wall"], s["height"], s["flange"], s["flange_h"]
    blade = shape.offset(wall, ROUND, circular_segments=48) - shape
    lip = shape.offset(wall + flange, ROUND, circular_segments=48) - shape
    cutter = extrude(blade, height) + extrude(lip, flange_h)
    if inner:                                                # lower blades along the picture's colour lines: they press the details in
        lines = union(*[p.offset(wall / 2, ROUND) - p.offset(-wall / 2, ROUND) for p in inner if not p.is_empty()])
        lines = lines ^ shape.offset(-1.0, ROUND)
        if not lines.is_empty():
            braces = union(*[CS.square((wall * 1.5, size_of(shape)[1] * 1.2), True).rotate(a_).translate(_middle(shape)) for a_ in (0, 90)]) ^ shape
            cutter = cutter + extrude(lines, height - 3.0) + extrude(braces, flange_h + 2) + extrude(lines.offset(0.8, ROUND) ^ shape, flange_h)
            made.notes.append("Inside lines press the picture's details into the dough; they're 3 mm shorter than the cutting edge.")
    made.add(s["slot"], cutter, "cookie cutter")
    w, h = size_of(shape)
    if s["stamp"]:
        design = CS()
        if src == "picture" and a["regions"]:
            parts = [puzzle._clean(r ^ shape.mirror((1, 0)).offset(-3, ROUND), thinnest=1.5) for r in a["regions"]]
            design = union(*[q.mirror((1, 0)).offset(0.6, ROUND) - q.mirror((1, 0)).offset(-0.6, ROUND) for q in parts if not q.is_empty()])
        elif src == "name":
            design = letters.mirror((1, 0))
        if design.is_empty():
            made.notes.append("A stamp needs a picture or a name to press in, so none was made for this shape.")
        else:
            stamp_parts(made, s, shape, design, wall)
    made.notes.append(f"The cookie comes out {w:.0f} x {h:.0f} mm. Print it with the wide lip on the bed and the cutting edge up. "
                      "Use a food-safe filament, wash it before use, and keep it out of the dishwasher.")
    return made


STAMP_T, PEG_R = 3.5, 4.0


def stamp_parts(made, s, shape, design, wall):
    """A stamp that fits inside the cutter and presses the picture's lines or the name into the cookie, plus a knob that
    pushes into its back. Made back to front like the cutter, so the cookie reads the right way."""
    from . import calibrate
    fit = float(calibrate.current().get("fit", 0.15))
    plate_cs = shape.offset(-(fit + 0.6), ROUND)
    design = design ^ plate_cs.offset(-1.0, ROUND)
    w, h = size_of(shape)
    mid = _middle(shape)
    dx = w + 2 * (wall + s["flange"]) + 10
    plate = extrude(plate_cs, STAMP_T) - M.cylinder(2.0 + 0.01, PEG_R + fit, PEG_R + fit, 48).translate((mid[0], mid[1], -0.01))
    made.add(s["slot"], plate.translate((dx, 0, 0)), "stamp")
    made.add(s["slot"], extrude(design, 1.5, STAMP_T).translate((dx, 0, 0)), "stamp lines")
    knob = M.cylinder(4.0, 12, 12, 64) + M.cylinder(16.0, 6, 6, 48).translate((0, 0, 4.0)) +         M.cylinder(1.9, PEG_R, PEG_R, 48).translate((0, 0, 20.0))
    made.add(s["slot"], knob.translate((dx + w / 2 + 25, mid[1], 0)), "stamp knob")
    made.notes.append("The stamp fits inside the cutter: cut the cookie, then push the stamp down inside the cutter to press the "
                      "picture or name in. Push the knob into the hole on the stamp's back.")


# ----------------------------------------------------------------------------
# Lithophane (light shines through it) and picture relief (raised where the picture is dark)
# ----------------------------------------------------------------------------
LITHO_SHAPES = {"rectangle": "Rectangle", "rounded": "Rounded rectangle", "circle": "Circle", "heart": "Heart"}


def heightfield(heights, pitch, base=0.0):
    """A closed solid from a grid of heights (rows go down the picture): flat underneath, the heights on top."""
    ny, nx = heights.shape
    xs = np.arange(nx) * pitch
    ys = (ny - 1 - np.arange(ny)) * pitch
    X, Y = np.meshgrid(xs, ys)
    top = np.column_stack([X.ravel(), Y.ravel(), heights.ravel() + base])
    bottom = np.column_stack([X.ravel(), Y.ravel(), np.zeros(X.size)])
    verts = np.vstack([top, bottom])
    idx = np.arange(nx * ny).reshape(ny, nx)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    top_f = np.vstack([np.column_stack([a, c, b]), np.column_stack([b, c, d])])
    off = nx * ny
    bot_f = np.vstack([np.column_stack([a + off, b + off, c + off]), np.column_stack([b + off, d + off, c + off])])
    ring = np.concatenate([idx[0, :], idx[1:, -1], idx[-1, -2::-1], idx[-2:0:-1, 0]])
    side = []
    for i in range(len(ring)):
        p, q = ring[i], ring[(i + 1) % len(ring)]
        side.append((p, q, q + off))                         # the ring runs clockwise seen from above, so the walls face outwards
        side.append((p, q + off, p + off))
    faces = np.vstack([top_f, bot_f, np.array(side)])
    mesh = manifold3d.Mesh(vert_properties=verts.astype(np.float32), tri_verts=faces.astype(np.uint32))
    solid = M(mesh)
    if solid.is_empty() or solid.status() != manifold3d.Error.NoError:
        mesh = manifold3d.Mesh(vert_properties=verts.astype(np.float32), tri_verts=faces[:, ::-1].astype(np.uint32))
        solid = M(mesh)
    return solid


def lithophane(s, output, folder=None, bed=None):
    made = Made()
    path = picture_file(s, folder, made)
    im = ImageOps.exif_transpose(Image.open(path)).convert("L")
    im = ImageEnhance.Contrast(im).enhance(s["contrast"] / 100)
    W = s["size"]
    pitch = max(0.2, W / 420)
    aspect = im.height / im.width
    nx = max(16, int(W / pitch))
    ny = max(16, int(nx * aspect))
    im = im.resize((nx, ny), Image.LANCZOS)
    g = np.asarray(im, dtype=float) / 255.0
    lo, hi = s["min_t"], s["max_t"]
    litho = s["mode"] == "lithophane"
    heights = (lo + (1 - g) * (hi - lo)) if litho else (lo + (1 - g if not s["invert"] else g) * (hi - lo))
    width, height = (nx - 1) * pitch, (ny - 1) * pitch
    solid = heightfield(heights.astype(np.float32), pitch)
    solid = solid.translate((-width / 2, -height / 2, 0))
    kind = s["shape"]
    if kind != "rectangle":
        mask = {"rounded": rounded_rect(width, height, min(width, height) * 0.12), "circle": makers.circle(min(width, height)),
                "heart": makers.heart(width, height)}[kind]
    else:
        mask = CS.square((width, height), True)
    solid = solid ^ extrude(mask, hi + 1)
    if s["frame"] > 0:
        frame = mask.offset(s["frame"], ROUND) - mask.offset(-0.01, ROUND)
        solid = solid + extrude(frame, hi + 1.0)
    if s["hang"]:
        tab = makers.with_loop(mask.offset(s["frame"], ROUND), "top", 4.0) - mask.offset(s["frame"] - 0.5, ROUND)
        solid = solid + extrude(tab, hi + 1.0)
    if litho and s["curve"] > 0:                             # bend round like a lampshade: x becomes an angle
        ang = math.radians(s["curve"])
        R = width / ang

        def bend(v):
            x, y, z = v[:, 0], v[:, 1], v[:, 2]
            t = x / R
            r = R - z
            return np.column_stack([r * np.sin(t), y, R - r * np.cos(t)])
        solid = solid.refine_to_length(pitch * 4).warp_batch(lambda pts: bend(np.asarray(pts)))
        b = solid.bounding_box()
        solid = solid.rotate((90, 0, 0)).translate((0, 0, 0))
        b = solid.bounding_box()
        solid = solid.translate((-(b[0] + b[3]) / 2, -(b[1] + b[4]) / 2, -b[2]))
        made.notes.append("Curved like a lampshade; it prints standing up.")
    solid = solid.simplify(0.02)                             # flat areas merged (within 0.02 mm) so it's quick to show and slice
    made.add(s["slot"], solid, "lithophane" if litho else "relief")
    if litho:
        made.notes.append(f"Thin where the photo is light ({lo:g} mm), thick where it's dark ({hi:g} mm). Print it in white, standing up "
                          "for the finest detail, with 100% infill; hold it up to a light to see the photo.")
    else:
        made.notes.append(f"Raised where the picture is {'light' if s['invert'] else 'dark'}, from {lo:g} to {hi:g} mm.")
    return made


# ----------------------------------------------------------------------------
# Stained glass: the picture's colour areas as panes between dark "lead" lines (or cut out, like papel picado)
# ----------------------------------------------------------------------------
def stained_glass(s, output, folder=None, bed=None):
    made = Made()
    a = worked_out(s, folder, made, s["size"], s["colours"])
    outline, regions = a["outline"], a["regions"]
    made.palette = a["palette"]
    lead = s["lead"]
    whole = outline.offset(s["border"], ROUND)
    panes = []
    for c, reg in enumerate(regions):
        for part in (reg ^ outline).decompose():
            p = part.offset(-lead / 2, ROUND)
            if not p.is_empty() and p.area() > lead * lead * 2:
                panes.append((c, p))
    if s["hang"]:                                            # the loop goes on the outside edge before the panes are cut out
        whole = makers.with_loop(whole, "top", 4.0)
    frame = whole - union(*[p for _, p in panes])
    if output == "3d":
        made.add(s["lead_slot"], extrude(frame, s["lead_h"]), "lead")
        z = (s["lead_h"] - s["pane_t"]) / 2 if s["middle"] else 0.0
        for c, p in panes:
            made.add(c + 1, extrude(p, s["pane_t"], z), f"pane {c + 1}")
        made.notes.append("The panes print thin so light shines through: use translucent filament for them, and black for the lead lines.")
    else:
        made.cut(frame)
        made.notes.append("The frame is cut as one lattice, with every pane cut out (like papel picado). Glue coloured tissue paper, "
                          "film or thin acrylic behind it.")
    return made


# ----------------------------------------------------------------------------
# Laser only: photo engraving prep (a dithered picture ready to engrave)
# ----------------------------------------------------------------------------
def engrave_prep(s, output, folder=None, bed=None):
    made = Made()
    path = picture_file(s, folder, made)
    im = ImageOps.exif_transpose(Image.open(path)).convert("L")
    im = ImageEnhance.Brightness(im).enhance(s["brightness"] / 100)
    im = ImageEnhance.Contrast(im).enhance(s["contrast"] / 100)
    if s["invert"]:
        im = ImageOps.invert(im)
    W = s["width"]
    H = W * im.height / im.width
    dpi = float(s["dpi"])
    px_w, px_h = max(8, int(W / 25.4 * dpi)), max(8, int(H / 25.4 * dpi))
    im = im.resize((px_w, px_h), Image.LANCZOS)
    if s["method"] == "dither":
        out = im.convert("1", dither=Image.Dither.FLOYDSTEINBERG)
    elif s["method"] == "threshold":
        out = im.point(lambda v: 255 if v > 128 else 0, "1")
    else:
        out = im
    buf = io.BytesIO()
    out.save(buf, "PNG", dpi=(dpi, dpi))
    made.extra_files = [("engrave.png", buf.getvalue(), f"the picture to engrave, {W:.0f} x {H:.0f} mm at {dpi:g} DPI")]
    cut = {"rectangle": CS.square((W, H), True), "rounded": rounded_rect(W, H, min(W, H) * 0.1),
           "circle": makers.circle(min(W, H)), "none": CS.square((W, H), True)}[s["cut"]]
    made.cut(cut, "cut" if s["cut"] != "none" else "score")
    # to look at: the dark parts, roughly
    small = np.asarray(im.resize((max(8, int(W * 1.2)), max(8, int(H * 1.2)))), dtype=float) < 128
    from skimage import measure
    polys = [np.column_stack([c[:, 1] / 1.2 - W / 2, H / 2 - c[:, 0] / 1.2]) for c in measure.find_contours(np.pad(small, 1).astype(float), 0.5) if len(c) > 3]
    dark = CS(polys, manifold3d.FillRule.EvenOdd).translate((-1 / 1.2, 1 / 1.2)) ^ cut if polys else CS()
    made.preview = [(1, extrude(cut, 3.0), "wood")] + ([(2, extrude(dark, 0.15, 3.0), "engrave")] if not dark.is_empty() else [])
    made.notes.append(f"The engraving is a picture file (engrave.png, {dpi:g} DPI) beside the cut line. In LightBurn, import both: "
                      "the picture comes in at the right size; centre it inside the cut line, and engrave it in Image mode "
                      "with \"Pass-Through\" (it's already dithered).")
    if s["cut"] == "none":
        made.notes.append("The outline is a blue score line just to show where the picture goes; turn it off in LightBurn if you're "
                          "engraving onto something you already have.")
    return made


TEMPLATES = {
    "picture_charm": {
        "title": "Picture keychain or charm", "group": GROUP, "outputs": ["3d", "laser"], "build": picture_charm, "needs_folder": True,
        "about": "A picture cut out round its outline (or on a circle or heart), its colours printed on top: a keychain, charm, ornament, magnet, badge reel topper or straw topper.",
        "fields": [PICTURE, CHOICE("item", "Make it a", "keychain", ITEMS), MM("size", "Picture size (longest side)", 50, 15, 200),
                   F("colours", "Colours to print", "number", 5, min=2, max=8, step=1),
                   CHOICE("backing", "Backing", "outline", {"outline": "Follows the picture", "circle": "Circle", "heart": "Heart", "rounded": "Rounded rectangle"}),
                   MM("border", "Border round the picture", 2.5, 0, 15), MM("hole_mm", "Loop hole", 4, 2, 10),
                   only(MM("thick", "Thickness", 3, 1.6, 10), "3d"), only(MM("inlay", "How deep the colours go", 0.6, 0.4, 2, step=0.1), "3d"),
                   MM("magnet_d", "Magnet width", 10, 3, 30), MM("magnet_t", "Magnet thickness", 2, 0.5, 6),
                   makers.when(MM("straw_d", "Straw width", 7, 4, 14, step=0.5), item=["straw"]), SLOT("base_slot", "Back and border colour", 8)]},
    "cookie_cutter": {
        "title": "Cookie cutter", "group": GROUP, "outputs": ["3d"], "build": cookie_cutter, "needs_folder": True,
        "about": "A cookie cutter from a picture's outline, a name, or a shape (bauble, star, tree, stocking, gingerbread person…). Picture cutters can press in the details too, and picture or name cutters can come with a matching stamp.",
        "fields": [CHOICE("from", "Shape", "picture", COOKIE_FROM), PICTURE, TEXT("Mia", label="Name (for a name cutter)"), FONT("Pacifico"),
                   MM("size", "Cookie size (longest side)", 80, 30, 200), MM("height", "Cutting edge height", 14, 8, 30),
                   MM("wall", "Cutting edge thickness", 0.9, 0.6, 2, step=0.1), MM("flange", "Lip width (for pressing)", 4, 2, 10),
                   MM("flange_h", "Lip thickness", 1.6, 1, 4, step=0.1), CHECK("details", "Press in the picture's details too", False),
                   CHECK("stamp", "Also make a stamp that presses in the picture or name", False), SLOT("slot", "Filament", 2)]},
    "lithophane": {
        "title": "Lithophane and picture relief", "group": GROUP, "outputs": ["3d"], "build": lithophane, "needs_folder": True,
        "about": "A lithophane: a thin panel that shows your photo when light shines through it, flat or curved like a lampshade. Or a raised picture relief.",
        "fields": [PICTURE, CHOICE("mode", "Make", "lithophane", {"lithophane": "A lithophane (light shines through)", "relief": "A picture relief (raised)"}),
                   CHOICE("shape", "Shape", "rectangle", LITHO_SHAPES), MM("size", "Width", 100, 30, 250),
                   MM("min_t", "Thinnest", 0.8, 0.4, 3, step=0.1), MM("max_t", "Thickest", 3, 1.5, 8, step=0.1),
                   F("contrast", "Contrast (%)", "number", 110, min=50, max=200, step=5), MM("frame", "Frame round it", 3, 0, 15),
                   CHECK("hang", "A hanging loop", False), F("curve", "Curve it (degrees, lithophane)", "number", 0, min=0, max=180, step=10),
                   CHECK("invert", "Raise the light parts instead (relief)", False), SLOT("slot", "Filament", 1)]},
    "stained_glass": {
        "title": "Stained glass", "group": GROUP, "outputs": ["3d", "laser"], "build": stained_glass, "needs_folder": True,
        "about": "A picture as stained glass: coloured panes between dark lead lines (print the panes in translucent filament), or a cut-out lattice for the laser.",
        "fields": [PICTURE, MM("size", "Size (longest side)", 100, 40, 250), F("colours", "Colours", "number", 5, min=2, max=8, step=1),
                   MM("lead", "Lead line width", 2, 1, 6, step=0.2), MM("border", "Border round it", 3, 1, 15), CHECK("hang", "A hanging loop", True),
                   only(MM("lead_h", "Lead height", 3, 1.5, 8, step=0.1), "3d"), only(MM("pane_t", "Pane thickness", 0.8, 0.4, 3, step=0.1), "3d"),
                   only(CHECK("middle", "Panes in the middle of the lead (not on the bed)", False), "3d"), SLOT("lead_slot", "Lead colour", 3)]},
    "engrave_prep": {
        "title": "Photo engraving", "group": "Laser only", "outputs": ["laser"], "build": engrave_prep, "needs_folder": True,
        "about": "Gets a photo ready to engrave: sized, brightened, and dithered into dots, with a cut line round it. For wood, slate, leather or glass.",
        "fields": [PICTURE, MM("width", "Width", 100, 20, 600), F("dpi", "Dots per inch", "number", 254, min=100, max=600, step=1),
                   CHOICE("method", "Dots", "dither", {"dither": "Dithered (best for photos)", "threshold": "Black and white only", "grey": "Shades of grey"}),
                   F("brightness", "Brightness (%)", "number", 100, min=50, max=200, step=5), F("contrast", "Contrast (%)", "number", 120, min=50, max=250, step=5),
                   CHECK("invert", "Invert (for slate, glass or dark materials)", False),
                   CHOICE("cut", "Cut round it", "rectangle", {"rectangle": "A rectangle", "rounded": "A rounded rectangle", "circle": "A circle", "none": "Nothing (engrave on something you have)"})]},
}


def _join_library():
    makers.TEMPLATES.update(TEMPLATES)
    if GROUP not in makers.GROUPS:
        at = makers.GROUPS.index("Puzzles") + 1 if "Puzzles" in makers.GROUPS else len(makers.GROUPS)
        makers.GROUPS.insert(at, GROUP)


_join_library()
