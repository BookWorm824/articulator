"""Articulator - colours for a multi-colour printer.

A sculpted model arrives with a colour picture (a texture) or with colours on its points.
This module carries those colours onto the repaired model, reduces them to a few flat
colours, lets the owner change, merge and paint them, and splits the model into one solid
body for each colour, so that each body can be given its own filament.
"""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np

MAX_COLORS = 8               # an AMS holds four filaments, two of them eight
DEFAULT_COUNT = 4
SKIN_MM = 1.6                # how deep each colour goes into the model: four lines of a 0.4 mm nozzle
THIN_MM = 0.8                # a patch of colour narrower than this (two lines) won't show cleanly
SPECK_MM2 = 1.5              # patches smaller than this are folded into the colour round them
MOST_SAMPLES = 600_000       # colour readings kept from the original model
PICTURES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
# the colours used for slots when a project doesn't say: easy to tell apart on screen
SLOT_COLORS = ["#e8e4dc", "#c0392b", "#2c3e50", "#f1c40f", "#27ae60", "#2980b9", "#8e44ad", "#e67e22"]


def slot_field(key, label, value, help_text="", placeholder=None) -> dict:
    """A page setting for a filament number."""
    out = {"key": key, "label": label, "type": "number", "value": value, "min": 1, "max": MAX_COLORS, "step": 1, "help": help_text}
    if placeholder:
        out["placeholder"] = placeholder
    return out


def slot_given(given, key, words, optional=False):
    """A filament number typed on the page, checked: 1 to 8, or None if left empty and that is allowed."""
    value = given.get(key)
    if value in (None, ""):
        if optional:
            return None
        raise ValueError(f"{words} is missing.")
    try:
        n = int(float(value))
    except (TypeError, ValueError):
        raise ValueError("A filament number should be a whole number.") from None
    if not 1 <= n <= MAX_COLORS or float(value) != n:
        raise ValueError(f"{words} should be a whole number from 1 to {MAX_COLORS}.")
    return n


def merged_by_slot(colored):
    """Coloured bodies [(filament number, solid)] as one mesh: (points, triangles, the filament number of each point less one)."""
    from . import joints
    by = {}
    for slot, solid in colored:
        by.setdefault(int(slot), []).append(solid)
    order = sorted(by)
    v, f, owner = joints.merged([m for slot in order for m in by[slot]])
    which = np.array([slot - 1 for slot in order for _ in by[slot]], dtype=np.uint8)
    return v, f, which[owner]


def objects_for_3mf(prints):
    """Print items [{"name", "colored": [(filament number, solid)]}] as the objects threemf.write wants: one body per filament."""
    from . import joints
    out = []
    for item in prints:
        by = {}
        for slot, solid in item["colored"]:
            by.setdefault(int(slot), []).append(solid)
        parts = []
        for slot in sorted(by):
            v, f, _ = joints.merged(by[slot])
            parts.append({"name": f"filament {slot}", "slot": slot, "verts": v, "faces": f})
        out.append({"name": item["name"], "parts": parts})
    return out


class NoColors(Exception):
    """The model has no colours that can be read. The message says why, in plain English."""


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------
def to_hex(rgb) -> str:
    r, g, b = (int(round(float(x))) for x in rgb)
    return f"#{max(0, min(255, r)):02x}{max(0, min(255, g)):02x}{max(0, min(255, b)):02x}"


def from_hex(text):
    """'#aabbcc' (or 'aabbcc', or '#abc') as three numbers 0-255, or None if it isn't a colour."""
    t = str(text).strip().lstrip("#")
    if len(t) == 3:
        t = "".join(ch * 2 for ch in t)
    if len(t) != 6:
        return None
    try:
        return [int(t[i:i + 2], 16) for i in (0, 2, 4)]
    except ValueError:
        return None


def _lab(rgb):
    """sRGB 0-255 to CIE Lab, where equal distances look like equal differences to the eye."""
    c = np.asarray(rgb, dtype=np.float64) / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    xyz = c @ np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]]).T
    xyz = xyz / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16.0 / 116.0)
    return np.column_stack([116.0 * f[:, 1] - 16.0, 500.0 * (f[:, 0] - f[:, 1]), 200.0 * (f[:, 1] - f[:, 2])])


def face_areas(verts, faces):
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    return 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)


def _neighbours(faces):
    """For each triangle, the three triangles across its edges (-1 where there is none)."""
    n = len(faces)
    edges = np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    key = edges[:, 0].astype(np.int64) * (int(faces.max()) + 1) + edges[:, 1]
    order = np.argsort(key, kind="stable")
    k = key[order]
    same = k[1:] == k[:-1]
    out = np.full(3 * n, -1, dtype=np.int64)
    first, second = order[:-1][same], order[1:][same]
    out[first], out[second] = second // 3, first // 3
    return out.reshape(n, 3)


# ----------------------------------------------------------------------------
# Reading the colours that came with the model
# ----------------------------------------------------------------------------
def find_picture(model_file):
    """The colour picture that belongs to a model, if it sits next to it: the one its .mtl names, or one named like it."""
    model_file = Path(model_file)
    folder = model_file.parent
    for mtl in sorted(folder.glob("*.mtl")):
        try:
            for line in mtl.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.strip().lower().startswith("map_kd"):
                    named = folder / line.strip().split(None, 1)[1].strip().split("/")[-1].split("\\")[-1]
                    if named.exists():
                        return named
        except (OSError, IndexError):
            continue
    stem = model_file.stem.lower().replace("+", "_").replace(" ", "_")
    for f in sorted(folder.iterdir()):
        if f.suffix.lower() in PICTURES and f.stem.lower().replace("+", "_").replace(" ", "_").startswith(stem[:8]):
            return f
    return None


def _read_obj_colors(path: Path, picture):
    """Colour readings from an OBJ: (where, colour). From its picture where it has one and the file has picture
    coordinates; otherwise from colours written on its points."""
    lines = path.read_bytes().split(b"\n")
    v_lines = [l for l in lines if l[:2] == b"v "]
    vt_lines = [l for l in lines if l[:3] == b"vt "]
    f_lines = [l for l in lines if l[:2] == b"f "]
    del lines
    if not v_lines or not f_lines:
        raise NoColors("I couldn't read the shape in this file.")
    cols = len(v_lines[0].split())
    verts = np.loadtxt(io.BytesIO(b"\n".join(v_lines)), usecols=(1, 2, 3), dtype=np.float64, comments=None, ndmin=2)
    first = f_lines[0].split()[1:]
    corners = len(first)
    per_corner = len(first[0].replace(b"//", b"/0/").split(b"/"))
    if corners not in (3, 4):
        raise NoColors("This file mixes shapes I can't read colours from. Export it from Tripo as triangles.")
    text = b"\n".join(f_lines).replace(b"//", b"/0/").replace(b"/", b" ")
    del f_lines
    grid = np.loadtxt(io.BytesIO(text), dtype=np.int64, comments=None, ndmin=2,
                      usecols=[1 + i * per_corner + j for i in range(corners) for j in range(min(per_corner, 2))])
    del text
    grid = grid.reshape(len(grid), corners, min(per_corner, 2))
    vi = np.where(grid[:, :, 0] < 0, grid[:, :, 0] + len(verts), grid[:, :, 0] - 1)
    used = np.unique(vi)
    if picture is not None and vt_lines and per_corner >= 2:
        from PIL import Image
        uv = np.loadtxt(io.BytesIO(b"\n".join(vt_lines)), usecols=(1, 2), dtype=np.float64, comments=None, ndmin=2)
        ti = np.where(grid[:, :, 1] < 0, grid[:, :, 1] + len(uv), grid[:, :, 1] - 1)
        if ti.min() < 0 or ti.max() >= len(uv):
            raise NoColors("The picture coordinates in this file don't match its shape. Export it from Tripo again.")
        Image.MAX_IMAGE_PIXELS = None
        img = np.asarray(Image.open(picture).convert("RGB"))
        h, w = img.shape[:2]
        where = verts[vi].mean(axis=1)                       # the middle of each face...
        mid = uv[ti].mean(axis=1)                            # ...and the same spot on the picture
        px = np.clip(np.round((mid[:, 0] % 1.0) * (w - 1)).astype(np.int64), 0, w - 1)
        py = np.clip(np.round((1.0 - (mid[:, 1] % 1.0)) * (h - 1)).astype(np.int64), 0, h - 1)
        return where, img[py, px], used, verts
    if cols >= 7:                                            # v x y z r g b
        rgb = np.loadtxt(io.BytesIO(b"\n".join(v_lines)), usecols=(4, 5, 6), dtype=np.float64, comments=None, ndmin=2)
        if rgb.max() <= 1.0 + 1e-9:
            rgb = rgb * 255.0
        return verts[used], np.clip(np.round(rgb[used]), 0, 255).astype(np.uint8), used, verts
    if picture is None and vt_lines:
        raise NoColors("This model's colours are in a separate picture file (its texture) and I can't find it. "
                       "Add the picture that came with the model - usually a .jpg or .png with 'basecolor' in its name.")
    raise NoColors("This file has no colours in it: no colour picture and no colours on its points.")


def _read_other_colors(path: Path):
    """Colour readings from a PLY, GLB or STL, through the general loader."""
    import trimesh
    try:
        mesh = trimesh.load(str(path), force="mesh", process=False)
    except Exception:
        raise NoColors(f"I couldn't read '{path.name}'.") from None
    visual = getattr(mesh, "visual", None)
    kind = getattr(visual, "kind", None)
    if kind == "texture":
        try:
            visual = visual.to_color()
            kind = visual.kind
        except Exception:
            kind = None
    if kind != "vertex" or len(getattr(visual, "vertex_colors", [])) != len(mesh.vertices):
        raise NoColors("This file has no colours in it that I can read.")
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    rgb = np.asarray(visual.vertex_colors)[:, :3].astype(np.uint8)
    used = np.unique(np.asarray(mesh.faces))
    return verts[used], rgb[used], used, verts


def samples(model_file, picture=None, progress=lambda m: None):
    """Colour readings from the original model, in the same 'workshop units' the repaired shape uses
    (see repair.repair_shape): (points, colours). Kept in the project's cache folder, because reading a big model is slow."""
    from . import repair
    model_file = Path(model_file)
    picture = Path(picture) if picture else None
    stamp = [model_file.name, model_file.stat().st_size, model_file.stat().st_mtime_ns]
    if picture is not None:
        stamp += [picture.name, picture.stat().st_size, picture.stat().st_mtime_ns]
    cache = model_file.parent / ".cache" / f"colors-{hashlib.sha1(json.dumps(stamp).encode()).hexdigest()[:16]}.npz"
    if cache.exists():
        try:
            with np.load(cache, allow_pickle=False) as z:
                return z["points"].astype(np.float64), z["rgb"]
        except Exception:
            pass
    progress("Reading the model's colours…")
    if model_file.suffix.lower() == ".obj":
        where, rgb, used, verts = _read_obj_colors(model_file, picture)
    else:
        where, rgb, used, verts = _read_other_colors(model_file)
    ok = np.isfinite(verts[used]).all(axis=1)
    low = verts[used][ok].min(axis=0)
    span = float(np.ptp(verts[used][ok], axis=0).max())
    points = (where - low) * (repair.NORM / span)             # the same move and scale the repair makes
    keep = np.isfinite(points).all(axis=1)
    points, rgb = points[keep], np.asarray(rgb)[keep]
    if len(points) > MOST_SAMPLES:
        pick = np.random.default_rng(7).choice(len(points), MOST_SAMPLES, replace=False)
        points, rgb = points[pick], rgb[pick]
    if len(points) == 0:
        raise NoColors("This file has no colours in it that I can read.")
    cache.parent.mkdir(parents=True, exist_ok=True)
    for old in cache.parent.glob("colors-*.npz"):
        old.unlink(missing_ok=True)
    np.savez(cache, points=points.astype(np.float32), rgb=rgb.astype(np.uint8))
    return points, rgb.astype(np.uint8)


def face_colors(points, rgb, verts, faces, place):
    """The colour of each triangle of the repaired model: that of the nearest reading on the original.
    place: how the repair moved the shape - {"rot", "k", "shift"} from repair.finish."""
    from scipy.spatial import cKDTree
    moved = (points @ np.asarray(place["rot"]).T) * place["k"] + np.asarray(place["shift"])
    tree = cKDTree(moved)
    mids = verts[faces].mean(axis=1)
    _, nearest = tree.query(mids, k=3, workers=-1)
    return rgb[nearest].astype(np.float64).mean(axis=1)       # three readings, to smooth over picture noise


# ----------------------------------------------------------------------------
# Reducing to a few flat colours
# ----------------------------------------------------------------------------
def reduce(face_rgb, areas, count):
    """Group the triangles' colours into `count` flat colours. Returns (which colour each triangle gets, the colours).
    The colours are numbered from the one covering the most surface. The same input always gives the same answer."""
    count = max(1, min(MAX_COLORS, int(count)))
    lab = _lab(face_rgb)
    rng = np.random.default_rng(13)
    pick = rng.choice(len(lab), min(len(lab), 40_000), replace=False, p=areas / areas.sum())
    pts = lab[pick]
    # start from colours far apart from each other, then refine (k-means)
    centres = [pts[np.argmin(np.linalg.norm(pts - np.median(pts, axis=0), axis=1))]]
    while len(centres) < count:
        d = np.min([np.linalg.norm(pts - c, axis=1) for c in centres], axis=0)
        centres.append(pts[int(np.argmax(d))])
    centres = np.array(centres)
    for _ in range(40):
        near = np.argmin(((pts[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2), axis=1)
        moved = np.array([pts[near == k].mean(axis=0) if (near == k).any() else centres[k] for k in range(count)])
        if np.abs(moved - centres).max() < 0.05:
            centres = moved
            break
        centres = moved
    labels = np.empty(len(lab), dtype=np.int64)
    for start in range(0, len(lab), 200_000):
        block = lab[start:start + 200_000]
        labels[start:start + 200_000] = np.argmin(((block[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2), axis=1)
    cover = np.bincount(labels, weights=areas, minlength=count)
    order = np.argsort(-cover)
    order = order[cover[order] > 0]                           # a colour nothing ended up using is dropped
    rank = np.full(count, -1, dtype=np.int64)
    rank[order] = np.arange(len(order))
    labels = rank[labels]
    palette = np.array([np.average(face_rgb[labels == k], axis=0, weights=areas[labels == k]) for k in range(len(order))])
    return labels, palette


def tidy(labels, verts, faces, areas, passes=3):
    """Smooth the edges between colours and fold specks into the colour round them."""
    from . import repair
    near = _neighbours(faces)
    labels = labels.copy()
    for _ in range(passes):                                   # a triangle whose neighbours all disagree with it joins them
        nl = np.where(near >= 0, labels[np.maximum(near, 0)], -1)
        agree = (nl == labels[:, None]).sum(axis=1)
        a, b, c = nl[:, 0], nl[:, 1], nl[:, 2]
        major = np.where((a == b) | (a == c), a, np.where(b == c, b, -1))
        flip = (agree == 0) & (major >= 0)
        if not flip.any():
            break
        labels[flip] = major[flip]
    # connected patches of one colour; small ones take the colour they touch most
    for _ in range(2):
        same = (near >= 0) & (labels[np.maximum(near, 0)] == labels[:, None])
        rows = np.repeat(np.arange(len(faces)), 3)[same.ravel()]
        cols = near.ravel()[same.ravel()]
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        graph = coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(len(faces), len(faces)))
        n_patch, patch = connected_components(graph, directed=False)
        size = np.bincount(patch, weights=areas, minlength=n_patch)
        small = np.flatnonzero(size < SPECK_MM2)
        if len(small) == 0:
            break
        is_small = np.zeros(n_patch, dtype=bool)
        is_small[small] = True
        members = np.flatnonzero(is_small[patch])
        order = members[np.argsort(patch[members], kind="stable")]
        cuts = np.flatnonzero(np.diff(patch[order])) + 1
        changed = False
        for group in np.split(order, cuts):
            around = near[group].ravel()
            around = around[around >= 0]
            around = around[patch[around] != patch[group[0]]]
            if len(around):
                votes = np.bincount(labels[around], weights=areas[around])
                labels[group] = int(np.argmax(votes))
                changed = True
        if not changed:
            break
    del repair
    return labels


def apply_edits(labels, palette, change=None, merge=None):
    """Apply the owner's changes: `merge` {colour: the colour it becomes part of} and `change` {colour: new "#rrggbb"}.
    Colours are numbered from 1 here, as on the page. Returns (labels, palette, which first-pass colour each slot came from)."""
    n = len(palette)
    target = np.arange(n)
    for src, dst in (merge or {}).items():
        s, d = int(src) - 1, int(dst) - 1
        if 0 <= s < n and 0 <= d < n and s != d:
            target[s] = d
    for _ in range(n):                                        # a merged into b merged into c ends up in c
        target = target[target]
    palette = np.array(palette, dtype=np.float64)
    for src, colour in (change or {}).items():
        s = int(src) - 1
        rgb = from_hex(colour)
        if 0 <= s < n and rgb is not None:
            palette[s] = rgb
    kept = [k for k in range(n) if target[k] == k]
    slot_of = {k: i for i, k in enumerate(kept)}
    remap = np.array([slot_of[target[k]] for k in range(n)])
    return remap[labels], palette[kept], [k + 1 for k in kept]


def apply_paint(labels, mids, strokes, n_slots):
    """Brush strokes painted by hand: each is {"slot": 1-based, "r": radius in mm, "points": [[x, y, z], ...]}.
    Every triangle whose middle is within the radius of a stroke's points takes that stroke's colour."""
    if not strokes:
        return labels
    from scipy.spatial import cKDTree
    labels = labels.copy()
    tree = cKDTree(mids)
    for stroke in strokes:
        slot = int(stroke.get("slot", 0)) - 1
        if not 0 <= slot < n_slots:
            continue
        pts = np.asarray(stroke.get("points") or [], dtype=np.float64).reshape(-1, 3)
        for hit in tree.query_ball_point(pts, float(stroke.get("r", 2.0))):
            labels[hit] = slot
    return labels


def cover(labels, areas, n_slots):
    """The share of the surface each colour covers, in percent."""
    total = float(areas.sum()) or 1.0
    return [round(100.0 * float(areas[labels == k].sum()) / total, 1) for k in range(n_slots)]


# ----------------------------------------------------------------------------
# One solid body for each colour
# ----------------------------------------------------------------------------
def _skin(verts, faces, normals, mine, depth):
    """The patch of surface `mine` (a yes/no for each triangle) thickened inwards into a closed shell."""
    import manifold3d
    f = faces[mine]
    if len(f) == 0:
        return None
    used, inv = np.unique(f, return_inverse=True)
    f = inv.reshape(-1, 3)
    n = len(used)
    outer = verts[used]
    inner = outer - normals[used] * depth
    edges = f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    key = np.sort(edges, axis=1)
    key = key[:, 0].astype(np.int64) * n + key[:, 1]
    _, index, counts = np.unique(key, return_index=True, return_counts=True)
    rim = edges[index[counts == 1]]                           # edges with a triangle on one side only: the patch's rim
    a, b = rim[:, 0], rim[:, 1]
    walls = np.vstack([np.column_stack([b, a, a + n]), np.column_stack([b, a + n, b + n])])
    tris = np.vstack([f, f[:, ::-1] + n, walls])
    mesh = manifold3d.Mesh(vert_properties=np.vstack([outer, inner]).astype(np.float32), tri_verts=tris.astype(np.uint32))
    shell = manifold3d.Manifold(mesh)
    return shell if shell.status() == manifold3d.Error.NoError and not shell.is_empty() else None


def vertex_normals(verts, faces):
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    fn = np.cross(b - a, c - a)
    out = np.zeros_like(verts)
    for k in range(3):
        np.add.at(out, faces[:, k], fn)
    return out / (np.linalg.norm(out, axis=1)[:, None] + 1e-12)


def skins(verts, faces, labels, n_slots, base, depth=SKIN_MM):
    """A thickened shell for every colour except the base one: {slot: shell}. A colour whose shell can't be made is left out
    (its area then prints in the base colour); the caller reports that."""
    normals = vertex_normals(verts, faces)
    out = {}
    for k in range(n_slots):
        if k != base and (labels == k).any():
            shell = _skin(verts, faces, normals, labels == k, depth)
            if shell is not None:
                out[k] = shell
    return out


def split(solid, shells, n_slots, base):
    """Split one solid into a body for each colour: [body or None for each slot]. The base colour is whatever is left,
    so the bodies always add up to exactly the solid, with no gaps and no overlap."""
    bodies = [None] * n_slots
    taken = None
    box = solid.bounding_box()
    for k, shell in shells.items():
        sb = shell.bounding_box()
        if any(sb[i] > box[i + 3] or box[i] > sb[i + 3] for i in range(3)):
            continue
        piece = shell ^ solid
        if taken is not None:
            piece = piece - taken
        if piece.is_empty() or piece.volume() < 1e-4:
            continue
        bodies[k] = piece
        taken = piece if taken is None else taken + piece
    rest = solid if taken is None else solid - taken
    if not rest.is_empty() and rest.volume() > 1e-4:
        bodies[base] = rest
    return bodies


def thin_patches(labels, verts, faces, areas, n_slots, limit=THIN_MM):
    """Patches of colour too narrow to show: for each colour, how many separate patches are nowhere wider than `limit`.
    A patch's width is taken as twice the furthest any of its points is from the patch's rim."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    near = _neighbours(faces)
    same = (near >= 0) & (labels[np.maximum(near, 0)] == labels[:, None])
    rows = np.repeat(np.arange(len(faces)), 3)[same.ravel()]
    cols = near.ravel()[same.ravel()]
    graph = coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(len(faces), len(faces)))
    n_patch, patch = connected_components(graph, directed=False)
    if n_patch <= 1:
        return [0] * n_slots
    on_rim = (~same & (near >= 0)).any(axis=1)                # triangles touching another colour
    mids = verts[faces].mean(axis=1)
    rim_tree = cKDTree(mids[on_rim])
    reach, _ = rim_tree.query(mids)                           # how far each triangle is from the nearest change of colour
    widest = np.zeros(n_patch)
    np.maximum.at(widest, patch, reach)
    size = np.bincount(patch, weights=areas, minlength=n_patch)
    first = np.zeros(n_patch, dtype=np.int64)
    first[patch] = labels
    thin = (2.0 * widest < limit) & (size > 0)
    return [int((thin & (first == k)).sum()) for k in range(n_slots)]


# ----------------------------------------------------------------------------
# The whole colour stage for one model
# ----------------------------------------------------------------------------
def load_paint(file, height):
    """The strokes painted by hand, scaled to the model's present height: [{"color", "r", "points"}]."""
    if not file or not Path(file).exists():
        return []
    try:
        strokes = json.loads(Path(file).read_text(encoding="utf-8")).get("strokes", [])
    except (OSError, ValueError):
        return []
    out = []
    for s_ in strokes:
        k = height / float(s_.get("h") or height)
        out.append({"color": int(s_.get("color", 0)), "r": float(s_.get("r", 2.0)) * k,
                    "points": (np.asarray(s_.get("points") or [], dtype=np.float64).reshape(-1, 3) * k).tolist()})
    return out


def stage(part, done, pieces, progress=lambda m: None) -> dict:
    """Work out the colours of one repaired model and split every piece of it into a body for each colour.
    Never raises for a model without colours: the result then carries "error", a plain reason."""
    cfg = part["colors"]
    out = {"error": None, "count": cfg["count"], "depth": cfg["depth"], "picture": None, "slots": [], "auto": [], "strokes": 0, "plain": False}
    v, f = done["verts"], done["faces"]
    areas = face_areas(v, f)
    try:
        picture = cfg["picture"] or find_picture(part["file"])
        out["picture"] = picture.name if picture else None
        points, rgb = samples(part["file"], picture, progress)
    except NoColors as e:
        # a model with no colours of its own (clay, a plain STL): it starts all in the first colour, and the others are
        # there ready to be painted on by hand. Colours that should be there but can't be read (a missing colour
        # picture, a file that needs exporting again) are said instead, so they can be fixed.
        if "no colours in it" not in str(e):
            out["error"] = str(e)
            return out
        points = None
        out["plain"] = True
    if points is not None:
        progress("Working out the colours…")
        face_rgb = face_colors(points, rgb, v, f, done["place"])
        first, auto = reduce(face_rgb, areas, cfg["count"])
        first = tidy(first, v, f, areas)
    else:
        first = np.zeros(len(f), dtype=np.int64)
        auto = np.array([from_hex(c) for c in SLOT_COLORS[:max(1, min(MAX_COLORS, int(cfg["count"])))]], dtype=np.float64)
    labels, palette, kept = apply_edits(first, auto, cfg["change"], cfg["merge"])
    n = len(palette)
    slot_of = {a: i for i, a in enumerate(kept)}              # first-pass colour number -> slot (0-based)
    into = {}
    for a in range(1, len(auto) + 1):                         # where each first-pass colour ended up
        t = a
        for _ in range(len(auto)):
            t = cfg["merge"].get(t, t)
        into[a] = t if t in slot_of else a
    strokes = load_paint(cfg["paint"], part["height"])
    mids = v[f].mean(axis=1)
    painted = [{"slot": slot_of[into[s_["color"]]] + 1, "r": s_["r"], "points": s_["points"]} for s_ in strokes if s_["color"] in into]
    labels = apply_paint(labels, mids, painted, n)
    out["strokes"] = len(strokes)
    share = cover(labels, areas, n)
    first_share = cover(first, areas, len(auto))
    base = int(np.argmax(share))
    progress("Splitting the model into one body for each colour…")
    shells = skins(v, f, labels, n, base, cfg["depth"])
    thin = thin_patches(labels, v, f, areas, n)
    out["bodies"] = [split(piece, shells, n, base) for piece in pieces]
    out["labels"] = labels.astype(np.uint8)
    out["base"] = base
    out["slots"] = [{"n": k + 1, "color": to_hex(palette[k]), "cover": share[k], "thin": thin[k], "base": k == base, "from": kept[k],
                     "skin": k == base or k in shells} for k in range(n)]
    changed = {int(k): v_ for k, v_ in cfg["change"].items()}
    out["auto"] = [{"n": a, "color": changed.get(a) or to_hex(auto[a - 1]), "found": to_hex(auto[a - 1]), "cover": first_share[a - 1],
                    "into": into[a] if into[a] != a else None, "slot": slot_of[a] + 1 if a in slot_of else None} for a in range(1, len(auto) + 1)]
    return out


def check_items(result, pieces) -> list:
    """The checks on the colours, for the list on the page."""
    from . import checks, repair
    item = checks._item
    if result["error"]:
        return [item("warn", "Colours", f"The model is being printed in one colour: {result['error']}")]
    out = []
    slots = result["slots"]
    bodies = [b for per in result["bodies"] for b in per if b is not None]
    sealed = all(repair.manifold_ok(b) for b in bodies)
    whole = sum(float(m.volume()) for m in pieces)
    summed = sum(float(b.volume()) for b in bodies)
    exact = abs(whole - summed) <= max(1.0, 2e-4 * whole)
    used = [s for s in slots if any(per[s["n"] - 1] is not None for per in result["bodies"])]
    if sealed and exact:
        out.append(item("pass", "Colour bodies", f"The model is split into {checks._plural(len(used), 'colour')}, one solid body for each. Every body is sealed, and "
                                                 f"together they add up to exactly the model ({summed / 1000:.2f} cm3 against {whole / 1000:.2f} cm3), so they meet "
                                                 f"with no gaps and no overlap. Each colour goes {result['depth']:g} mm deep; the inside is "
                                                 f"colour {result['base'] + 1}."))
    else:
        out.append(item("warn", "Colour bodies", "The colour bodies did not come out right" + ("" if sealed else ": one is not a sealed solid")
                        + ("" if exact else f": together they make {summed / 1000:.2f} cm3 but the model is {whole / 1000:.2f} cm3")
                        + ". Tell Claude: this is a fault in the tool."))
    lost = [s["n"] for s in slots if not s["skin"]]
    if lost:
        out.append(item("warn", "Colours that could not be split", f"Colour {', '.join(str(n) for n in lost)} could not be made into a body of its own, "
                                                                   f"so its area prints in colour {result['base'] + 1}. Merging it into another colour, or painting over it, clears this."))
    thin = [(s["n"], s["thin"]) for s in slots if s["thin"]]
    if thin:
        total = sum(n for _, n in thin)
        out.append(item("warn", "Thin patches of colour", f"{total} {'patch' if total == 1 else 'patches'} of colour "
                                                          f"{'is' if total == 1 else 'are'} narrower than {THIN_MM:g} mm (two lines of a 0.4 mm nozzle) "
                                                          "and won't show cleanly. Paint over them, merge that colour into its neighbour, or use fewer colours.",
                        [f"colour {n}: {k} thin {'patch' if k == 1 else 'patches'}" for n, k in thin]))
    else:
        out.append(item("pass", "Thin patches of colour", f"No patch of colour is narrower than {THIN_MM:g} mm all the way across. "
                                                          "This looks at whole patches; a long patch with one thin end is not caught."))
    return out


def write_files(done, part, pieces, moves, out_dir, bed) -> dict:
    """Save the colour bodies: one 3MF for Bambu Studio with every body on its own filament, and an STL of each colour.
    moves: for a model that prints as separate parts, where each part sits on the plate ({part number: (x, y, z)}), else None."""
    import trimesh
    from . import joints, threemf
    result = done["colors"]
    stem = part["file"].stem
    slots = result["slots"]
    prints = []
    if moves is not None:
        for q in done["parts"]:
            prints.append((Path(q["file"]).stem, q["pieces"], moves[q["n"]]))
    else:
        prints.append((stem, list(range(len(pieces))), (0.0, 0.0, 0.0)))
    folder = Path(out_dir) / "colors"
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*_colour*.stl"):
        old.unlink(missing_ok=True)
    objects, stls = [], []
    for name, which, move in prints:
        parts = []
        for s_ in slots:
            mine = [result["bodies"][i][s_["n"] - 1] for i in which if result["bodies"][i][s_["n"] - 1] is not None]
            if not mine:
                continue
            v, f, _ = joints.merged([m.translate(tuple(float(x) for x in move)) for m in mine])
            parts.append({"name": f"colour {s_['n']} {s_['color']}", "slot": s_["n"], "verts": v, "faces": f})
            stl = folder / f"{name}_colour{s_['n']}.stl"
            trimesh.Trimesh(v, f, process=False).export(stl)
            stls.append(stl)
        objects.append({"name": name, "parts": parts})
    file = threemf.write(Path(out_dir) / f"{stem}_colors.3mf", objects, bed, title=stem)
    return {"file": file, "stls": stls, "folder": folder, "prints": len(objects)}
