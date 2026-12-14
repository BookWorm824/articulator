"""Your own models as the starting point for a maker tool (the model splitter).

A model can be:
  project:<project>/<file>_repaired.stl   one already finished in an Articulator project (sculpting and all)
  file:<name>.stl                          a file you added to this project (kept in its models folder, repaired)
  sample:tower                             a built-in sample

Every one comes in standing on the bed: Z up, middle at x = y = 0, in real millimetres.
Your own files are never changed: a repaired copy is what gets used.
"""
from __future__ import annotations

import math

import re
from pathlib import Path

import manifold3d
import numpy as np

from . import project, repair

CS = manifold3d.CrossSection
M = manifold3d.Manifold
SAMPLES = {"tower": "Sample: castle tower (30 cm tall)", "heart": "Sample: puffy heart (4 cm)", "pebble": "Sample: smooth pebble (6 cm)",
           "dino": "Sample: chunky dinosaur (20 cm long)", "bear": "Sample: chunky bear head (10 cm, like a head made in Tripo)",
           "pup": "Sample: standing puppy (10 cm tall, like a figure made in Tripo)",
           "rocks": "Sample: rocky ground (15 cm across, like a scene made in Tripo)",
           "sitter": "Sample: figure sitting on a ledge (10 cm, like a figure made in Tripo)",
           "piggy": "Sample: chubby sitting piggy (10 cm)",
           "lizard": "Sample: chunky lizard lying flat (like a flexi critter made in Tripo)"}
_NAME = r"[A-Za-z0-9_\- .()]+"
_cache = {}


def sample_tower():
    """A 30 cm castle tower: too tall for most printers, so it shows the splitter at work."""
    pts = [(0, 0), (54, 0), (54, 6), (48, 12), (45, 20), (45, 250), (56, 262), (56, 300), (0, 300)]
    body = CS([pts]).revolve(96)
    cutters = [M.cylinder(20, 46, 46, 96).translate((0, 0, 284))]                    # the walkway on top
    for k in range(8):                                                              # the gaps in the battlements
        cutters.append(M.cube((24, 16, 12), True).translate((52, 0, 296)).rotate((0, 0, k * 45)))
    for z, turn in ((150, 0), (210, 45)):                                          # arrow slits
        for k in range(4):
            cutters.append(M.cube((12, 6, 36), True).translate((45, 0, z)).rotate((0, 0, turn + k * 90)))
    door = M.cube((30, 30, 40), True).translate((0, -54, 20)) + M.cylinder(30, 15, 15, 48, True).rotate((90, 0, 0)).translate((0, -54, 40))
    cutters.append(door)
    return body - M.batch_boolean(cutters, manifold3d.OpType.Add)


def sample_heart():
    """A puffy heart charm, 40 mm wide, flat on the back with a rounded front."""
    from . import makers
    h, n = 7.0, 56
    flat = makers.heart(40, 37)
    layers = []
    for k in range(n):
        z = h * k / n
        inset = h - math.sqrt(max(0.0, h * h - (z + h / n) ** 2))
        ring = flat.offset(-inset, manifold3d.JoinType.Round, circular_segments=64)
        if not ring.is_empty():
            layers.append(ring.extrude(h / n + 0.001).translate((0, 0, z)))
    return M.batch_boolean(layers, manifold3d.OpType.Add)


def sample_pebble():
    """A smooth pebble, 60 x 45 x 30 mm, with a small flat underneath to stand on."""
    egg = M.sphere(1.0, 160).scale((30, 22.5, 16))
    return egg.trim_by_plane((0, 0, 1), -14).translate((0, 0, 14))


def sample_dino():
    """A chunky long-necked dinosaur, about 20 cm long and 13 cm tall, standing on four legs."""
    def blob(r, at, scale=(1, 1, 1)):
        return M.sphere(r, 64).scale(scale).translate(at)
    body = blob(1.0, (0, 0, 62), (55, 26, 28))
    neck = M.hull(blob(13, (38, 0, 74)) + blob(9, (66, 0, 112)))
    head = blob(1.0, (78, 0, 116), (17, 10, 10))
    tail = M.hull(blob(17, (-40, 0, 62)) + blob(4, (-108, 0, 44)))
    legs = [M.cylinder(48, 10, 9, 48).translate((x, y, 0)) for x in (-24, 26) for y in (-12, 12)]
    return M.batch_boolean([body, neck, head, tail] + legs, manifold3d.OpType.Add)


def sample_bear():
    """A chunky bear head, 10 cm wide, standing up and facing the front, the way a head made from a picture in Tripo
    arrives: puffed up from the sample line drawing, each part of the face a soft pillow with a groove along every line."""
    from scipy import ndimage
    from . import cutters, makers, puzzle
    from .pictures import heightfield
    d = cutters.read_drawing(puzzle.SAMPLES / "bear.png", 100.0, 1.6)
    outline, lines = d["outline"], d["lines"]
    pitch = 0.4
    b = outline.bounds()
    nx, ny = int((b[2] - b[0]) / pitch) + 7, int((b[3] - b[1]) / pitch) + 7
    xs = b[0] + (np.arange(nx) - 3) * pitch
    ys = b[1] + (np.arange(ny) - 3) * pitch
    inside = makers._raster(outline, xs, ys)
    soft = inside & ~makers._raster(lines, xs, ys)
    deep = ndimage.distance_transform_edt(soft) * pitch            # how far each spot is from an edge or a line
    whole = ndimage.distance_transform_edt(inside) * pitch
    puff = lambda dist, r: np.sqrt(np.clip(1 - (1 - np.minimum(dist, r) / r) ** 2, 0, 1))      # noqa: E731
    height = np.where(inside, 7.0 + 9.0 * puff(whole, 30.0) + 5.0 * puff(deep, 5.0), 0.0)
    height = ndimage.gaussian_filter(height, 1.2)
    height = np.where(inside, np.maximum(height, 4.0), 1.0)         # (a thin sheet everywhere, trimmed off below, keeps it one clean solid)
    solid = heightfield(height[::-1].astype(np.float32), pitch)
    solid = solid.translate((float(xs[0]), float(ys[0]), 0)) ^ outline.offset(-0.2, manifold3d.JoinType.Round).extrude(40.0)
    return solid.rotate((90, 0, 0))                             # standing up, its face to the front


def sample_pup():
    """A chunky puppy standing on four legs, 10 cm tall, facing the front (-y), the way a figure made in Tripo arrives:
    one sealed lump, its legs four separate columns under its belly."""
    def blob(r, at, scale=(1, 1, 1)):
        return M.sphere(r, 48).scale(scale).translate(at)

    def limb(*balls):
        return M.batch_hull([blob(r, at) for r, at in balls])
    parts = [blob(1.0, (0, 4, 45), (17, 30, 16)), blob(17, (0, -16, 47)),                       # body, chest
             limb((11, (0, -22, 56)), (10.5, (0, -31, 70))),                                    # neck
             blob(1.0, (0, -37, 81), (17, 18, 16)), blob(1.0, (0, -53, 75), (9.5, 11, 8)),      # head, muzzle
             blob(3.2, (0, -63, 77)),                                                           # nose
             limb((5, (0, 32, 52)), (4, (0, 40, 62)), (3, (0, 44, 72)))]                        # tail
    for x in (-1, 1):
        parts.append(limb((6.5, (x * 12, -31, 93)), (5.5, (x * 18, -29, 84)), (4.5, (x * 20, -30, 75))))      # ears
        for y in (-18, 24):
            parts.append(limb((8.5, (x * 10, y, 32)), (7, (x * 10, y, 9))))                     # legs
            parts.append(blob(1.0, (x * 10, y - 3, 5.5), (8, 10.5, 6)))                         # paws
    pup = M.batch_boolean(parts, manifold3d.OpType.Add).trim_by_plane((0, 0, 1), 1.2)
    b = pup.bounding_box()
    k = 100.0 / (b[5] - b[2])
    return pup.translate((0, 0, -b[2])).scale((k, k, k))


def sample_rocks():
    """A piece of rocky ground, 15 cm across and seen from the front (-y): a round base paved with stones, open at the
    front for a figure to stand on, with boulders behind and to the sides. A stand-in for a scene made in Tripo."""
    from scipy import ndimage
    from .pictures import heightfield
    pitch, R = 0.5, 75.0
    n = int(2 * R / pitch) + 12
    c = (np.arange(n) - (n - 1) / 2) * pitch
    X, Y = np.meshgrid(c, c)
    rng = np.random.default_rng(7)
    ang, rad = np.arctan2(Y, X), np.hypot(X, Y)
    edge = lambda a: R * (0.94 + 0.04 * np.sin(3 * a + 0.6) + 0.02 * np.sin(7 * a))             # noqa: E731  a round edge with a wobble
    inside = rad < edge(ang)
    dist = ndimage.distance_transform_edt(inside) * pitch
    base = 9.0 * np.sqrt(np.clip(1 - (1 - np.minimum(dist, 7.0) / 7.0) ** 2, 0, 1))            # a rounded rim
    stones = rng.uniform(-R, R, (52, 2))                                                       # paving: stones with grooves between
    near = np.sort(np.hypot(X[..., None] - stones[:, 0], Y[..., None] - stones[:, 1]), axis=2)
    base = base - 1.1 * np.clip(1 - (near[..., 1] - near[..., 0]) / 1.8, 0, 1) * (dist > 3)
    lumps = ndimage.gaussian_filter(rng.normal(size=X.shape), 7) * 60

    def rock(cx, cy, rx, ry, tall, lean=0.0):                 # a chunky boulder: steep sides, a broad top that tilts a little
        q = np.hypot((X - cx) / rx, (Y - cy) / ry)
        return tall * np.clip(1 - q ** 4, 0, 1) ** 0.6 * (1 + lean * (X - cx) / rx)
    rocks = np.maximum.reduce([rock(-36, 34, 27, 21, 34, 0.12), rock(40, 38, 21, 18, 24, -0.1), rock(-55, -6, 13, 12, 13, 0.1), rock(52, -20, 11, 13, 10),
                               rock(8, 52, 16, 12, 14, -0.08)])
    rocks = np.where(rocks > 0, rocks * (1 + 0.05 * lumps), 0.0)
    height = np.where(inside, np.maximum(base, np.where(rocks > 0.5, 7.0 + rocks, 0.0)), 0.0)
    height = ndimage.gaussian_filter(height, 0.9)
    height = np.where(inside, np.maximum(height, 2.0), 1.0)      # (a thin sheet everywhere, trimmed off below, keeps it one clean solid)
    solid = heightfield(height[::-1].astype(np.float32), pitch).translate((float(c[0]), float(c[0]), 0.0))
    around = np.linspace(-np.pi, np.pi, 361)[:-1]
    rim = CS([np.column_stack([edge(around) * np.cos(around), edge(around) * np.sin(around)])]).offset(-0.4, manifold3d.JoinType.Round)
    solid = solid ^ rim.extrude(80.0)                           # (a smooth edge, not the grid's little steps)
    return solid.trim_by_plane((0, 0, 1), 1.5).translate((0, 0, -1.5))


def _blob(r, at, scale=(1, 1, 1)):
    return M.sphere(r, 48).scale(scale).translate(at)


def _limb(*balls):
    return M.batch_hull([_blob(r, at) for r, at in balls])


def _standing(solid, tall=100.0, floor=None):
    if floor is not None:
        solid = solid.trim_by_plane((0, 0, 1), floor)
    b = solid.bounding_box()
    k = tall / (b[5] - b[2])
    return solid.translate((-(b[0] + b[3]) / 2, -(b[1] + b[4]) / 2, -b[2])).scale((k, k, k))


def sample_sitter():
    """A chunky figure sitting on a ledge, 10 cm tall, facing the front (-y): big head, hands on its lap, thighs level and
    its lower legs hanging straight down (the way a 'sitting on the edge' figure from Tripo arrives)."""
    parts = [_blob(1.0, (0, 6, 30), (14, 13, 9)), _blob(1.0, (0, 6, 44), (13, 10, 14)),           # seat, body
             _blob(1.0, (0, 3, 72), (20, 18, 19)), _blob(7, (0, 10, 88))]                        # head, a bun of hair
    for x in (-1, 1):
        parts.append(_limb((4.5, (x * 13, 5, 52)), (4.5, (x * 8, -7, 33))))                     # arms, hands on the lap
        parts.append(_limb((6.5, (x * 6.5, 4, 27)), (6.0, (x * 6.5, -13, 27))))                 # thighs, level
        parts.append(_limb((5.5, (x * 6.5, -13, 26)), (4.5, (x * 6.5, -15, 7))))                # shins, hanging
        parts.append(_blob(1.0, (x * 6.5, -19, 4.5), (5, 8, 4.5)))                              # feet
    return _standing(M.batch_boolean(parts, manifold3d.OpType.Add))


def sample_piggy():
    """A chubby sitting piggy, 10 cm tall, facing the front (-y), sitting on a wide round bottom: a money box's shape."""
    snout = M.cylinder(9.0, 9.0, 8.4, 64).rotate((90, 0, 0)).translate((0, -31, 48))
    nostrils = [M.sphere(2.0, 24).scale((1.0, 0.7, 1.3)).translate((x * 3.4, -40.2, 48)) for x in (-1, 1)]
    parts = [_blob(1.0, (0, 4, 24), (30, 30, 24)),                                            # body
             _blob(1.0, (0, -14, 52), (21, 19, 19)),                                          # head
             snout.translate((0, 0, 0)),
             _limb((4, (0, 33, 26)), (3, (4, 37, 32)), (2.5, (0, 38, 37)))]                   # curly tail
    for x in (-1, 1):
        ear = M.sphere(1.0, 32).scale((7.5, 2.6, 9.0)).rotate((-35, 0, x * 25)).translate((x * 13, -18, 69))
        parts.append(ear)                                                                    # floppy ears, folded forward
        parts.append(_limb((6.5, (x * 13, -16, 13)), (6.0, (x * 13, -17, 6))))               # front legs, short and straight
        parts.append(_blob(1.0, (x * 18, 12, 10), (9, 11, 8)))                               # back legs, folded
        parts.append(_blob(1.0, (x * 7.5, -31, 60), (2.2, 2.2, 2.2)))                        # eyes
    pig = M.batch_boolean(parts, manifold3d.OpType.Add) - M.batch_boolean(nostrils, manifold3d.OpType.Add)
    return _standing(pig, floor=6.0)


def sample_lizard():
    """A chunky lizard lying flat on its belly, 12 cm long, legs splayed out flat (the way a flexi critter from the ready-made
    picture arrives from Tripo)."""
    parts = [_blob(1.0, (0, 0, 6), (11, 9, 6)), _blob(1.0, (0, 14, 6), (12, 10, 6.5)), _blob(1.0, (0, 30, 6), (11, 9.5, 6.2)),
             _limb((9, (0, 30, 6)), (6, (0, 52, 5)), (3.5, (0, 72, 4)), (2.2, (4, 86, 3))),                   # body to tail
             _blob(1.0, (0, -16, 7), (10, 11, 7))]                                                          # head
    for x in (-1, 1):
        for y, lean in ((6, -1), (32, 1)):
            parts.append(_limb((3.6, (x * 8, y, 4)), (3.0, (x * 17, y + lean * 6, 3)), (2.6, (x * 21, y + lean * 3, 2.6))))
        parts.append(_blob(1.8, (x * 4.5, -22, 11)))                                                         # eyes
    return _standing(M.batch_boolean(parts, manifold3d.OpType.Add).trim_by_plane((0, 0, 1), 0.8), tall=12.0).scale((1, 1, 1))


BUILT = {"tower": sample_tower, "heart": sample_heart, "pebble": sample_pebble, "dino": sample_dino, "bear": sample_bear,
         "pup": sample_pup, "rocks": sample_rocks, "sitter": sample_sitter, "piggy": sample_piggy, "lizard": sample_lizard}


def _project_files():
    out = []
    if not project.PROJECTS.exists():
        return out
    for p in sorted(project.PROJECTS.iterdir()):
        if p.is_dir():
            for f in sorted(p.glob("*_repaired.stl")):
                out.append((p.name, f))
    return out


def choices(folder=None) -> list:
    """The models to pick from, for the page: [{"name", "title"}], your own first."""
    out = []
    mine = Path(folder) / "models" if folder else None
    if mine and mine.exists():
        for f in sorted(mine.glob("*.stl"), key=lambda f: -f.stat().st_mtime):
            out.append({"name": f"file:{f.name}", "title": f.stem.replace("_", " ")})
    for proj, f in _project_files():
        stem = f.stem[:-len("_repaired")].replace("_", " ")
        where = proj.replace("_", " ")
        out.append({"name": f"project:{proj}/{f.name}", "title": stem if stem == where else f"{stem} (in {where})"})
    for k, words in SAMPLES.items():
        out.append({"name": f"sample:{k}", "title": words})
    return out


def model_path(value, folder=None):
    """Where a model's file is, or None. Names are checked so nothing outside the projects can be reached."""
    v = str(value or "").strip()
    if v.startswith("project:"):
        m = re.fullmatch(r"([A-Za-z0-9_\-]+)/(" + _NAME + r"_repaired\.stl)", v[8:])
        if not m or m[2].startswith("."):
            return None
        p = project.PROJECTS / m[1] / m[2]
        return p if p.exists() else None
    if v.startswith("file:") and folder:
        name = v[5:]
        if not re.fullmatch(_NAME, name) or name.startswith(".") or not name.lower().endswith(".stl"):
            return None
        p = Path(folder) / "models" / name
        return p if p.exists() else None
    return None


def title_of(value) -> str:
    v = str(value or "")
    if v.startswith("sample:"):
        return SAMPLES.get(v[7:], "sample").replace("Sample: ", "").split(" (")[0]
    return Path(v.split("/")[-1].split(":")[-1]).stem.replace("_repaired", "").replace("_", " ")


SAMPLE_CACHE = Path(__file__).resolve().parent.parent / ".cache" / "samples"


def _sample_key():
    """What the built-in samples are made from: when any of it changes, they are made afresh."""
    import hashlib
    here = Path(__file__).resolve().parent
    h = hashlib.sha1(manifold3d.__name__.encode())
    for name in ("models.py", "cutters.py", "pictures.py", "puzzle.py"):
        h.update((here / name).read_bytes())
    for f in sorted((here / "puzzle_samples").glob("*.png")):
        h.update(f"{f.name}{f.stat().st_size}".encode())
    return h.hexdigest()[:16]


def _sample(name):
    """A built-in sample. Some take seconds to make (the bear is puffed up from a drawing), so each is kept on disk once
    made, and made afresh only when the code or pictures it comes from change."""
    path = SAMPLE_CACHE / f"{name}-{_sample_key()}.npz"
    if path.exists():
        try:
            with np.load(path, allow_pickle=False) as z:
                solid = repair.to_manifold(z["verts"].astype(np.float64), z["faces"].astype(np.int64))
            if repair.manifold_ok(solid):
                return solid
        except Exception:                                     # noqa: BLE001 - a damaged copy is just made again
            pass
    solid = BUILT[name]()
    try:
        SAMPLE_CACHE.mkdir(parents=True, exist_ok=True)
        for old in SAMPLE_CACHE.glob(f"{name}-*.npz"):
            old.unlink(missing_ok=True)
        verts, faces = repair.from_manifold(solid)
        np.savez(path, verts=verts.astype(np.float64), faces=faces.astype(np.int64))
    except OSError:
        pass
    return solid


def load(value, folder=None) -> M:
    """The model as a solid, standing on the bed. Plain-English ValueError if it can't be had."""
    v = str(value or "").strip()
    if v.startswith("sample:"):
        if v[7:] not in SAMPLES:
            raise ValueError("I don't have that sample. Pick another model.")
        if v not in _cache:
            solid = _sample(v[7:])
            b = solid.bounding_box()
            _cache[v] = (None, solid.translate((-(b[0] + b[3]) / 2, -(b[1] + b[4]) / 2, -b[2])))
        return _cache[v][1]
    p = model_path(v, folder)
    if p is None:
        raise ValueError("I couldn't find that model. Pick another one, or add your model file again.")
    key = (str(p), p.stat().st_mtime_ns)
    hit = _cache.get(v)
    if hit and hit[0] == key:
        return hit[1]
    verts, faces = repair.load_any(p)
    solid = repair.to_manifold(verts, faces)
    if not repair.manifold_ok(solid):
        raise ValueError("That model isn't a sealed solid. Open it in Articulator first (Home, then Make my model move) so it gets repaired.")
    b = solid.bounding_box()
    solid = solid.translate((-(b[0] + b[3]) / 2, -(b[1] + b[4]) / 2, -b[2]))
    _cache[v] = (key, solid)
    return solid


def keep_model(folder, file_name, data: bytes, progress=lambda m: None, keep_raw=False) -> str:
    """Keep a repaired copy of a model file in the project's models folder; returns the name to pick it by.
    Your file is never changed (this works on the copy that was sent). Never replaces a model already there.
    An STL keeps its own size (STL files are usually in millimetres); other files (Tripo's OBJ or GLB) come in
    100 mm across, like a new Articulator project."""
    ext = Path(str(file_name)).suffix.lower()
    if ext not in repair.SUPPORTED:
        raise ValueError("I can read OBJ, STL, GLB and PLY model files. Export one of those and try again.")
    stem = re.sub(r"[^A-Za-z0-9_\- ]+", "", Path(str(file_name)).stem).strip()[:40] or "model"
    mine = Path(folder) / "models"
    (mine / "originals").mkdir(parents=True, exist_ok=True)
    raw = mine / "originals" / f"{stem}{ext}"
    n = 2
    while raw.exists():
        raw, n = mine / "originals" / f"{stem}_{n}{ext}", n + 1
    raw.write_bytes(data)
    try:
        verts, faces = repair.load_any(raw)
        span = float(np.ptp(verts[np.unique(faces)], axis=0).max()) if len(faces) else 0.0
        progress("Repairing the model so it's a solid that can be cut…")
        shape = repair.repair_shape(verts, faces, None, progress)
    except repair.RepairFailed as e:
        if keep_raw:                                     # a model that was paid for is kept even when it can't be repaired
            raise ValueError(f"{e} The model as it came is kept in this project's models\\originals folder ({raw.name}), "
                             "so nothing is lost.") from None
        raw.unlink(missing_ok=True)
        raise ValueError(str(e)) from None
    up, front = repair.default_up_front(raw)
    v = shape["verts"] @ repair.orientation_matrix(up, front).T
    longest = float(np.ptp(v, axis=0).max())
    target = span if ext == ".stl" and 5.0 <= span <= 2000.0 else 100.0
    v = v * (target / longest)
    lo, hi = v.min(axis=0), v.max(axis=0)
    v = v - np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    import trimesh
    name, n = f"{stem}.stl", 2
    while (mine / name).exists():
        name, n = f"{stem}_{n}.stl", n + 1
    trimesh.Trimesh(v, shape["faces"], process=False).export(mine / name)
    return name


def size_words(solid) -> str:
    b = solid.bounding_box()
    w, d, h = (b[3] - b[0], b[4] - b[1], b[5] - b[2])
    inch = lambda mm: f"{mm / 25.4:.1f}"                                   # noqa: E731
    return f"{w:.0f} x {d:.0f} x {h:.0f} mm ({inch(w)} x {inch(d)} x {inch(h)} in) wide, deep and tall"

