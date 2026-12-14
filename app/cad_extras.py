"""More shapes for the shape board (CAD studio A5).

  screw       a hole for a screw: plain (it slides through), countersunk (a flat head sits flush), counterbored (a cap head
              sits below the top), self-tapping (the screw cuts its own thread in the plastic), or a heat-set insert
  thread      a printable screw thread: a threaded rod, or (as a hole) the threaded hole it screws into, with your printer's
              gap so the two turn; pitches big enough to print (jar lids use 3-4 mm)
  picture     a picture's outline (a drawing, a logo, a silhouette) raised or cut in, like text
  wrap        words or a picture bent round a cylinder or tube, standing out from it (or cut into it when made a hole)
  import      a drawing file (SVG or DXF) turned into drawing shapes on the board: each outline its own shape, holes as holes

Screws and their holes are exact CAD; threads, wrapped words and pictures are made as meshes (they come as STL only).
"""
from __future__ import annotations

import math

import manifold3d
import numpy as np

# metric screws: (clearance hole, head across, countersink head across, pilot hole for self-tapping, heat-set insert hole)
SCREWS = {
    "M2": (2.4, 3.8, 4.0, 1.7, 3.2), "M2.5": (2.9, 4.5, 5.0, 2.1, 3.6), "M3": (3.4, 5.6, 6.0, 2.6, 4.2),
    "M4": (4.5, 7.2, 8.0, 3.5, 5.6), "M5": (5.5, 8.7, 10.0, 4.3, 6.4), "M6": (6.6, 10.4, 12.0, 5.2, 8.0),
}
HEADS = ("plain", "countersunk", "cap", "tapping", "insert")
HEAD_WORDS = {"plain": "slides through", "countersunk": "countersunk (flat head flush)", "cap": "counterbored (cap head below the top)",
              "tapping": "self-tapping (the screw cuts its own thread)", "insert": "for a heat-set insert"}
THREAD_GAP = 0.3                       # mm all round between a printed thread and its printed hole
KINDS = ("screw", "thread", "picture")
PITCH_RANGE = (0.8, 10.0)
PICTURE_TYPES = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".svg", ".dxf")


def extra_fields(s, kind):
    """The A5 settings of a shape, cleaned: ({settings}, [what couldn't be read, in plain words])."""
    out, why = {}, []
    if kind == "screw":
        size = str(s.get("screw") or "M3").strip().upper()
        out["screw"] = size if size in SCREWS else "M3"
        if size not in SCREWS:
            why.append(f"'screw' should be one of {', '.join(SCREWS)}; I used M3.")
        head = str(s.get("head") or "plain").strip().lower()
        out["head"] = head if head in HEADS else "plain"
    if kind == "thread":
        p = s.get("pitch", 3)
        try:
            p = float(p)
        except (TypeError, ValueError):
            p = None
        if p is None or not PITCH_RANGE[0] <= p <= PITCH_RANGE[1]:
            why.append(f"'pitch' should be {PITCH_RANGE[0]:g} to {PITCH_RANGE[1]:g} mm; I used 3.")
            p = 3.0
        out["pitch"] = round(p, 2)
        if str(s.get("hand") or "").strip().lower() == "left":
            out["hand"] = "left"                            # turns the other way (screws on anticlockwise)
    if kind == "picture":
        name = str(s.get("picture") or "").strip()
        if name and "/" not in name and "\\" not in name and not name.startswith("."):
            out["picture"] = name[:120]
        else:
            why.append("a picture shape needs 'picture': the name of a picture in this project.")
    if kind in ("text", "picture") and s.get("wrap") not in (None, "", False):
        try:
            out["wrap"] = int(s["wrap"])
        except (TypeError, ValueError):
            why.append("'wrap' should be the id number of the cylinder or tube it wraps round.")
    return out, why


def place_mesh(m, s):
    """Flip, tip, turn and put a mesh (built standing round its own middle) where the shape goes."""
    flip = str(s.get("flip") or "")
    for axis, normal in (("x", (1, 0, 0)), ("y", (0, 1, 0))):
        if axis in flip:
            m = m.mirror(normal)
    if "z" in flip:
        bb = m.bounding_box()
        m = m.mirror((0, 0, 1)).translate((0, 0, bb[2] + bb[5]))
    rx, ry = (float(v) for v in (s.get("tilt") or [0.0, 0.0]))
    if rx or ry:
        m = m.rotate((rx, 0.0, 0.0)).rotate((0.0, ry, 0.0))
    return m.rotate((0.0, 0.0, float(s.get("turn") or 0))).translate(tuple(float(x) for x in s["at"]))


def mesh_part(s, folder=None, target=None):
    """A thread, a picture, or wrapped words/picture as a sealed mesh, in place."""
    if s.get("wrap") is not None and s["shape"] in ("text", "picture"):
        if not target or target["shape"] not in ("cylinder", "tube"):
            raise ValueError("it wraps round a shape that isn't a cylinder or tube any more")
        return wrapped(s, target, folder)
    if s["shape"] == "thread":
        return place_mesh(thread_solid(s["size"][0], s.get("pitch", 3), s["size"][2], inside=bool(s.get("hole")), gap=thread_gap(),
                                       left=s.get("hand") == "left"), s)
    if s["shape"] == "picture":
        return place_mesh(flat_outline(s, folder).extrude(float(s["size"][2])), s)
    raise ValueError(f"I can't make a {s['shape']} as a mesh.")


def screw_part(s):
    """A screw hole as an exact solid, standing on its base at the shape's place: the hole goes down from the top
    (size[2] deep), with its head recess at the top."""
    from build123d import Axis, Plane, Polygon, revolve
    size = s.get("screw") or "M3"
    clear, head, csink, pilot, insert = SCREWS.get(size, SCREWS["M3"])
    kind = s.get("head") or "plain"
    depth = float(s["size"][2])
    r = {"plain": clear, "countersunk": clear, "cap": clear, "tapping": pilot, "insert": insert}[kind] / 2
    prof = [(0.0, -0.01)]                                       # (radius, height) up the middle line, from the bottom
    top = depth + 0.5                                           # pokes out of the top so the hole opens cleanly
    if kind == "countersunk":
        R = csink / 2
        cone = max(0.1, R - r)                                  # 90 degree countersink
        prof += [(r, -0.01), (r, depth - cone), (R, depth), (R, top), (0.0, top)]
    elif kind == "cap":
        R, cb = head / 2 + 0.3, min(depth - 0.8, head * 0.9)
        prof += [(r, -0.01), (r, depth - cb), (R, depth - cb), (R, top), (0.0, top)]
    else:
        prof += [(r, -0.01), (r, top), (0.0, top)]
    return revolve(Plane.XZ * Polygon(*prof, align=None), Axis.Z)


def thread_gap():
    """Room all round between a printed thread and its printed hole: your measured push fit plus 0.15 mm (0.3 with the book's
    0.15), never under 0.25."""
    from . import calibrate
    return round(max(0.25, float(calibrate.current()["fit"]) + 0.15), 2)


def thread_solid(diameter, pitch, length, inside=False, gap=THREAD_GAP, segments=None, left=False):
    """A threaded rod (or, inside=True, the shape of the hole it screws into: grown by the gap) standing on the bed,
    diameter = across the thread's tips. Its sides slope at 45 degrees and its tips and roots are flat, so it prints upright.
    left=True makes a left-handed thread (it screws on anticlockwise); a rod and its hole must both be the same hand."""
    turn = 1.0 if left else -1.0
    D = float(diameter) + (2 * gap if inside else 0.0)
    P = max(0.8, float(pitch))
    L = float(length)
    depth = 0.4 * P                                             # 45 degree sides: they print without support
    Rmin = D / 2 - depth
    n_t = segments or max(48, min(160, int(D * 4)))
    n_z = max(8, int(math.ceil(L / (P / 12))))
    # the thread's outline across one pitch: flat tip, slope down, flat root, slope up (fractions of the pitch)

    def prof(t):
        t = t % 1.0
        if t < 0.1:
            return 1.0
        if t < 0.5:
            return 1.0 - (t - 0.1) / 0.4
        if t < 0.6:
            return 0.0
        return (t - 0.6) / 0.4
    th = np.linspace(0, 2 * np.pi, n_t, endpoint=False)
    zs = np.linspace(0, L, n_z + 1)
    verts = []
    for z in zs:
        for a in th:
            r = Rmin + depth * prof(z / P + turn * a / (2 * np.pi))
            if not inside and (z < 1e-9 or z > L - 1e-9):        # a rod's ends are eased in, so it starts into its hole
                r = min(r, Rmin + depth * 0.5)
            verts.append((r * math.cos(a), r * math.sin(a), z))
    faces = []
    for k in range(n_z):
        for i in range(n_t):
            a, b = k * n_t + i, k * n_t + (i + 1) % n_t
            c, d = (k + 1) * n_t + (i + 1) % n_t, (k + 1) * n_t + i
            faces += [(a, b, c), (a, c, d)]
    bot, top = len(verts), len(verts) + 1
    verts += [(0.0, 0.0, 0.0), (0.0, 0.0, L)]
    for i in range(n_t):
        faces.append((bot, (i + 1) % n_t, i))
        faces.append((top, n_z * n_t + i, n_z * n_t + (i + 1) % n_t))
    mesh = manifold3d.Mesh(vert_properties=np.asarray(verts, dtype=np.float32), tri_verts=np.asarray(faces, dtype=np.uint32))
    solid = manifold3d.Manifold(mesh)
    if solid.is_empty():
        raise ValueError("That thread couldn't be made. Try a bigger pitch or diameter.")
    return solid


def picture_outline(path, width):
    """A picture's outline as a flat shape `width` mm across, round its middle: dark parts of a PNG or JPG, or the
    shapes of an SVG drawing or a DXF/SVG laser file."""
    from pathlib import Path
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".svg":                                           # coloured areas: everything but white (white is a hole)
        from . import drawing
        cs = manifold3d.CrossSection()
        for rgb, area in drawing.layers(path.read_bytes()):
            if min(rgb) < 235:
                cs = cs + area
    elif ext == ".dxf":
        from . import laser_tools
        got = laser_tools.read(path)
        cs = got["cut"] if got["engrave"].is_empty() else got["cut"] + got["engrave"]
    else:
        from PIL import Image, ImageOps
        from scipy import ndimage
        from skimage import measure
        im = ImageOps.exif_transpose(Image.open(path)).convert("L")
        k = max(1, max(im.size) // 900)
        g = np.asarray(im)[::k, ::k]
        dark = g < 128
        if dark.mean() > 0.6:                                   # a light drawing on a dark background
            dark = ~dark
        dark = ndimage.binary_opening(dark, iterations=1)
        polys = []
        for c in measure.find_contours(np.pad(dark, 2).astype(float), 0.5):
            c = measure.approximate_polygon(c, 0.8)
            if len(c) >= 3:
                polys.append([(float(x - 2), float(-(y - 2))) for y, x in c])
        cs = manifold3d.CrossSection(polys, manifold3d.FillRule.EvenOdd) if polys else manifold3d.CrossSection()
    if cs.is_empty():
        raise ValueError("I couldn't find an outline in that picture. Use dark shapes on a light background.")
    b = cs.bounds()
    span = max(b[2] - b[0], 1e-6)
    k = float(width) / span
    return cs.translate((-(b[0] + b[2]) / 2, -(b[1] + b[3]) / 2)).scale((k, k))


def flat_outline(s, folder=None):
    """The flat outline of a text or picture shape, letters/picture size[0] mm (tall for text, across for a picture)."""
    from . import text2d
    from . import design
    if s["shape"] == "text":
        cs = text2d.text_shape(s.get("text") or design.DEFAULT_TEXT, s.get("font") or design.DEFAULT_FONT, float(s["size"][0]))
        if cs.is_empty():
            raise ValueError("The text has no letters in it. Type some words.")
        return cs
    return picture_outline(picture_path(s, folder), float(s["size"][0]))


def picture_path(s, folder=None):
    from pathlib import Path
    name = str(s.get("picture") or "")
    if not name or "/" in name or "\\" in name:
        raise ValueError("Pick a picture for this shape first.")
    for base in ([Path(folder), Path(folder) / "pictures"] if folder else []):
        if (base / name).exists():
            return base / name
    raise ValueError(f"I can't find the picture '{name}' in this project.")


def wrapped(s, target, folder=None):
    """Words or a picture bent round a cylinder or tube (target): standing out from it by size[2] mm (sunk in a little so it
    holds), or, for a hole, cut size[2] mm into it. The middle of the words faces the shape's 'turn' (0 = the front)."""
    cs = flat_outline(s, folder)
    t = float(s["size"][2])
    R = float(target["size"][0]) / 2
    cx, cy = float(target["at"][0]), float(target["at"][1])
    zc = float(s["at"][2])
    if s.get("hole"):
        inner, outer = R - t, R + 0.6
    else:
        inner, outer = R - 0.4, R + t
    solid = cs.extrude(outer - inner).refine_to_length(max(0.3, R / 40))
    turn = math.radians(float(s.get("turn") or 0))

    def bend(P):
        x, y, z = P[:, 0], P[:, 1], P[:, 2]
        a = turn + x / R
        r = inner + z
        return np.column_stack([cx + r * np.sin(a), cy - r * np.cos(a), zc + y])
    return solid.warp_batch(bend)


def import_shapes(path, width):
    """A drawing file (SVG or DXF) as drawing shapes for the board, `width` mm across: each outline its own shape (pulled up
    5 mm), each hole in it a hole shape. Returns [shape dicts]."""
    cs = picture_outline(path, width)
    out = []
    for piece in sorted(cs.decompose(), key=lambda q: -q.area()):
        rings = sorted(piece.to_polygons(), key=lambda r: -abs(_area(r)))
        for n, ring in enumerate(rings[:40]):
            pts = [(float(x), float(y)) for x, y in ring]
            if _area(pts) < 0:                                     # always drawn anticlockwise, so it pulls up, not down
                pts = pts[::-1]
            if len(pts) > 480:                                     # thinned to what a drawing can hold
                step = len(pts) / 480
                pts = [pts[int(i * step)] for i in range(480)]
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
            out.append({"shape": "drawing", "points": [[round(x - cx, 2), round(y - cy, 2)] for x, y in pts], "mode": "pull",
                        "size": [round(max(xs) - min(xs), 2), round(max(ys) - min(ys), 2), 6.0 if n else 5.0],
                        "at": [round(cx, 2), round(cy, 2), -0.5 if n else 0.0], "turn": 0.0, "hole": n > 0})   # holes poke through
        if len(out) >= 120:
            break
    return out


def _area(r):
    return 0.5 * sum(r[i][0] * r[(i + 1) % len(r)][1] - r[(i + 1) % len(r)][0] * r[i][1] for i in range(len(r)))
