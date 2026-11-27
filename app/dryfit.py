"""Articulator - dry fit: trying parts against each other in the computer before printing them.

Three kinds of check:
  will it fit   a model (or a whole kit) walked through a doorway and stood inside a building,
                carried through a wall's opening, or two parts of a kit tried as they sit
  door swing    every door in a kit opened step by step, looking for anything it hits
  pose test     every joint of a jointed model bent as far as it goes, looking for parts that hit
Every answer comes with the tightest gap in millimetres and the place where it is, so the page
can show it.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

STEP_MM = 1.5            # how far a model moves between tries when it is walked through a doorway
LIFT_MM = 0.5            # a model stands this far above a floor, so resting on the floor doesn't count as hitting it
TOUCH_MM3 = 0.05         # an overlap smaller than this is two faces resting on each other, not a collision
JOINT_TOUCH_MM3 = 2.0    # ...and at a joint's own cut, where the two faces are meant to meet at full bend
SEARCH_MM = 40.0         # gaps wider than this are reported as "more than 40 mm"
LIGHT_TRIS = 20000       # a big model is walked in a lighter copy first; close calls are checked on the real one
POSE_STEP = 5.0          # degrees between tries when finding where a bend first hits
DOOR_STEP = 10.0         # degrees between tries when opening a door
WORDS = {"x+": "to the right", "x-": "to the left", "y-": "forwards", "y+": "backwards", "z+": "upwards", "z-": "downwards"}

_loaded = {}


class CantCheck(Exception):
    """The check can't be done. The message says why, in plain English."""


# ----------------------------------------------------------------------------
# Small geometry helpers
# ----------------------------------------------------------------------------
def _box(m):
    return np.asarray(m.bounding_box(), dtype=float)


def _near(a_box, b_box, pad=0.0):
    return not any(a_box[k] > b_box[k + 3] + pad or b_box[k] > a_box[k + 3] + pad for k in range(3))


def _move(m, rot=None, shift=(0.0, 0.0, 0.0)):
    rot = np.eye(3) if rot is None else np.asarray(rot, dtype=float)
    return m.transform(np.hstack([rot, np.asarray(shift, dtype=float).reshape(3, 1)]))


def _turn(axis, degrees):
    """Rotation matrix about a direction through the origin."""
    a = np.asarray(axis, dtype=float)
    a = a / np.linalg.norm(a)
    t = math.radians(degrees)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(t) * k + (1 - math.cos(t)) * (k @ k)


def _about(m, axis, degrees, centre):
    rot = _turn(axis, degrees)
    c = np.asarray(centre, dtype=float)
    return _move(m, rot, c - rot @ c)


def overlap(a, b):
    return float((a ^ b).volume())


def gap(a, b, search=SEARCH_MM):
    return float(a.min_gap(b, search))


class Field:
    """One solid's surface, ready for fast distance readings: its corners plus points scattered over it every half millimetre."""
    SPACING = 0.5

    def __init__(self, solid=None, mesh=None, points=None):
        import trimesh
        from scipy.spatial import cKDTree
        from . import repair
        if mesh is None:
            v, f = repair.from_manifold(solid)
            mesh = trimesh.Trimesh(v, f, process=False)
        self.mesh = mesh
        if points is None:
            n = int(min(250_000, max(2_000, mesh.area / self.SPACING ** 2)))
            points = np.vstack([np.asarray(mesh.vertices), trimesh.sample.sample_surface_even(mesh, n, seed=3)[0]])
        self.points = points
        self.tree = cKDTree(points)

    def moved(self, at):
        """The same surface moved by `at` (cheap: the scattered points are moved, not made again)."""
        import trimesh
        shift = np.asarray(at, dtype=float)
        return Field(mesh=trimesh.Trimesh(self.mesh.vertices + shift, self.mesh.faces, process=False), points=self.points + shift)

    def rough(self, points, limit):
        """The distance from a set of points to this surface, read off the scattered points: never more than about half the
        spacing over the truth. Returns limit if nothing is that close."""
        d, _ = self.tree.query(points, distance_upper_bound=limit + 1.0, workers=-1)
        return float(min(d.min(), limit))

    def exact(self, points, limit):
        """The true distance from points to this surface: (distance, the point, the nearest spot on the surface), or (limit, None, None).
        Only the points that the scattered points say are nearly the closest are measured, against the triangles near them."""
        points = np.asarray(points, dtype=float)
        d, _ = self.tree.query(points, distance_upper_bound=limit + 1.0, workers=-1)
        near = np.flatnonzero(d < min(d.min() + self.SPACING + 0.05, limit + 1.0))
        if len(near) == 0:
            return limit, None, None
        pts = points[near][:4000]
        reach = float(d[near].max()) + 0.01
        lo, hi = pts.min(axis=0) - reach, pts.max(axis=0) + reach
        tri = np.asarray(self.mesh.triangles)
        keep = np.all((tri.max(axis=1) >= lo) & (tri.min(axis=1) <= hi), axis=1)
        tri = tri[keep]
        if len(tri) == 0:
            return limit, None, None
        best = (limit, None, None)
        for start in range(0, len(tri), max(1, 400_000 // len(pts))):
            block = tri[start:start + max(1, 400_000 // len(pts))]
            spot = _on_triangles(pts, block)                 # points x triangles x 3
            dist = np.linalg.norm(spot - pts[:, None, :], axis=2)
            i, j = np.unravel_index(int(np.argmin(dist)), dist.shape)
            if dist[i, j] < best[0]:
                best = (float(dist[i, j]), pts[i].tolist(), spot[i, j].tolist())
        return best


def _on_triangles(p, tri):
    """The nearest spot on each triangle to each point (the standard closest-point-on-triangle test, for every pair at once).
    p: (n, 3) points; tri: (m, 3, 3) triangles. Returns (n, m, 3)."""
    a, b, c = tri[None, :, 0], tri[None, :, 1], tri[None, :, 2]
    p = p[:, None, :]
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(-1), (ac * ap).sum(-1)
    bp = p - b
    d3, d4 = (ab * bp).sum(-1), (ac * bp).sum(-1)
    cp = p - c
    d5, d6 = (ab * cp).sum(-1), (ac * cp).sum(-1)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    tiny = 1e-30
    out = a + ab * np.clip(vb / (va + vb + vc + tiny), 0, 1)[..., None] + ac * np.clip(vc / (va + vb + vc + tiny), 0, 1)[..., None]   # inside the face
    # on an edge or at a corner, checked in the order the standard test uses (later rules win where they apply)
    ok = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    out = np.where(ok[..., None], a + ab * (d1 / (d1 - d3 + tiny))[..., None], out)
    ok = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    out = np.where(ok[..., None], a + ac * (d2 / (d2 - d6 + tiny))[..., None], out)
    ok = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
    out = np.where(ok[..., None], b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6) + tiny))[..., None], out)
    out = np.where(((d6 >= 0) & (d5 <= d6))[..., None], c, out)
    out = np.where(((d3 >= 0) & (d4 <= d3))[..., None], b, out)
    out = np.where(((d1 <= 0) & (d2 <= 0))[..., None], a, out)
    return out


def nearest(a, b, limit=SEARCH_MM, fa=None, fb=None):
    """How far apart two solids that don't overlap are, measured both ways: (distance, point on a, point on b)."""
    fa = fa or Field(a)
    fb = fb or Field(b)
    ba, bb = _box(a), _box(b)
    pa = fa.points[np.all((fa.points >= bb[:3] - limit) & (fa.points <= bb[3:] + limit), axis=1)]
    pb = fb.points[np.all((fb.points >= ba[:3] - limit) & (fb.points <= ba[3:] + limit), axis=1)]
    best = (limit, None, None)
    if len(pa):
        d, p, q = fb.exact(pa, limit)
        if p is not None and d < best[0]:
            best = (d, p, q)
    if len(pb):
        d, q, p = fa.exact(pb, best[0])
        if q is not None and d < best[0]:
            best = (d, p, q)
    return best


def closest(a, b):
    """The two nearest points of two solids that don't touch: [point on a, point on b], or [] if they are far apart."""
    _, p, q = nearest(a, b)
    return [p, q] if p is not None else []


def clash_point(a, b):
    """The middle of the place where two solids overlap."""
    box = _box(a ^ b)
    return ((box[:3] + box[3:]) / 2).tolist()


def _light(solid):
    from . import repair
    if solid.num_tri() <= LIGHT_TRIS * 1.3:
        return solid
    return repair._simplify_solid(solid, LIGHT_TRIS)


def _gap_words(mm):
    return f"more than {SEARCH_MM:g} mm" if mm >= SEARCH_MM - 1e-6 else f"{mm:.1f} mm" if mm >= 1 else f"{mm:.2f} mm"


# ----------------------------------------------------------------------------
# What there is to try
# ----------------------------------------------------------------------------
def load(name, current=None):
    """Everything the dry fit needs about one project, kept until its recipe (or the printer's calibration) changes.
    current: the open project's own (resolved, results), so it isn't built twice."""
    from . import calibrate, kits, project, recipe, repair
    path = project.recipe_path(name)
    if not path.exists():
        raise CantCheck(f"I can't find the project '{name}'.")
    stamp = (path.stat().st_mtime_ns, calibrate.FILE.stat().st_mtime_ns if calibrate.FILE.exists() else 0)
    hit = _loaded.get(name)
    if hit is not None and hit["stamp"] == stamp and current is None:
        return hit
    resolved, problems = recipe.read(path)
    if resolved is None or recipe.has_errors(problems):
        raise CantCheck(f"The recipe of '{name}' has a mistake in it. Open that project and fix it first.")
    out = {"name": name, "stamp": stamp, "resolved": resolved, "kind": "parts", "model": None, "results": None}
    meshes = [p for p in resolved["parts"] if p["type"] == "mesh"]
    if meshes:
        part = meshes[0]
        saved = part["file"].with_name(f"{part['file'].stem}_repaired.stl")
        if not saved.exists():
            raise CantCheck(f"'{name}' hasn't been repaired yet. Open it once so it gets built, then try again.")
        v, f = repair.load_any(saved)
        out.update(kind="model", model=repair.to_manifold(v, f), front=[0.0, -1.0], part=part["id"])
    else:
        if current is not None:
            out["resolved"], out["results"] = current
        else:
            try:
                built = project.build(path, write_files=False)
            except project.BuildStopped:
                raise CantCheck(f"'{name}' can't be built as it is. Open that project to see why.") from None
            out["resolved"], out["results"] = built["recipe"], built["parts"]
        spec = out["resolved"].get("kit")
        if spec:
            out["kind"] = "kit"
            out["spec"] = spec
            out["front"] = [1.0, 0.0] if spec["type"] in ("truck", "trailer") else [0.0, -1.0]
    if current is None:
        _loaded[name] = out
    return out


def items(current=None):
    """Everything the page can offer for the two boxes of "will this fit": [{"id", "label", "thing", "place"}].
    thing: it can be the thing being fitted. place: "into" (a kit with a doorway), "through" (a wall with an opening),
    "against" (a part of a kit, tried as it sits) or None."""
    from . import kits, panels, project, recipe
    out = []
    for name in project.list_projects():
        path = project.recipe_path(name)
        try:
            resolved, problems = recipe.read(path)
        except Exception:                                   # noqa: BLE001 - a broken project is simply not offered
            continue
        if resolved is None or recipe.has_errors(problems):
            continue
        meshes = [p for p in resolved["parts"] if p["type"] == "mesh"]
        if meshes:
            part = meshes[0]
            if part["file"].with_name(f"{part['file'].stem}_repaired.stl").exists():
                out.append({"id": name, "label": f"{name} (the model)", "thing": True, "place": None})
            continue
        spec = resolved.get("kit")
        if spec:
            title = kits.KITS[spec["type"]]["title"].lower()
            out.append({"id": name, "label": f"{name} (the whole {title})", "thing": True, "place": "into"})
        for p in resolved["parts"]:
            holes = [o for o in p.get("openings") or []]
            if p["type"] == "wall_panel" and holes:
                for n, o in enumerate(holes):
                    word = {"door": "doorway", "half_door": "doorway", "arch": "arch", "window": "window"}[o["type"]]
                    label = f"{name}: the {word} in {p['id']}" + (f" (opening {n + 1})" if len(holes) > 1 else "")
                    out.append({"id": f"{name}/{p['id']}/{n}", "label": label, "thing": False, "place": "through"})
            if spec and p.get("kit"):
                out.append({"id": f"{name}/{p['id']}", "label": f"{name}: {p['id']} as it sits in the kit", "thing": True, "place": "against"})
    return out


# ----------------------------------------------------------------------------
# A kit put together, with its doors open or shut
# ----------------------------------------------------------------------------
def kit_pieces(target, doors_open=False):
    """Every piece of a kit in its place: [(part id, piece number, solid)], doors open to just short of their stop if asked."""
    from . import kits, panels
    spec, results = target["spec"], target["results"]
    out = []
    for pid, moves in kits.placements(spec, results).items():
        r = results[pid]
        leaves = _leaves(r)
        for copy, move in enumerate(moves):
            for k, solid in enumerate(r["raw_solids"]):
                if doors_open and k in leaves:
                    solid = panels.opened(solid, leaves[k], leaves[k]["stop"] - 1.0)
                out.append((pid, (copy, k), solid.transform(move)))
    return out


def _leaves(result):
    """{piece number in raw_solids: the door's hinge entry} for a wall with doors (the wall itself is piece 0)."""
    out = {}
    for door in (result.get("dims") or {}).get("doors") or []:
        for k, e in enumerate(door["leaves"]):
            out[1 + door["first"] + k] = e
    return out


def rooms(target):
    """The rooms of a kit, in the same place as kit_pieces puts it."""
    from . import kits
    return kits.rooms(target["spec"], target["results"])


# ----------------------------------------------------------------------------
# Will it fit?
# ----------------------------------------------------------------------------
def cargo_of(thing):
    """The thing being fitted as one solid, and the way its front faces (x, y)."""
    if thing["kind"] == "model":
        return thing["model"], thing["front"]
    if thing["kind"] == "kit":
        import manifold3d
        solids = [s for _, _, s in kit_pieces(thing)]
        return manifold3d.Manifold.batch_boolean(solids, manifold3d.OpType.Add), thing["front"]
    raise CantCheck("Only a model or a whole kit can be fitted into something.")


def _face(solid, front, walk):
    """The solid turned so its front faces the way it walks, with the middle of its underside at the origin."""
    angle = math.degrees(math.atan2(walk[1], walk[0]) - math.atan2(front[1], front[0]))
    turned = _move(solid, _turn([0, 0, 1], angle))
    b = _box(turned)
    return _move(turned, None, (-(b[0] + b[3]) / 2, -(b[1] + b[4]) / 2, -b[2]))


_fields = {}


def _field(solid):
    """A Field for a solid, kept while that solid is in use (obstacles are tried at every step of a walk)."""
    key = id(solid)
    hit = _fields.get(key)
    if hit is None or hit[0] is not solid:
        if len(_fields) > 64:
            _fields.clear()
        hit = (solid, Field(solid))
        _fields[key] = hit
    return hit[1]


def walk(cargo, path, obstacles, floor_ids=(), progress=lambda m: None):
    """Move the cargo (underside middle at the origin) through each position in `path` and try it against every obstacle
    [(part id, solid)]. Stops at the first real collision. Returns {"hit", "tightest", "steps", "done"}.
    hit: None or {"part", "step", "where", "overlap"}; tightest: {"part", "step", "gap", "points"} (resting on a floor doesn't count).
    The gap is read roughly at every step on a lighter copy of the cargo, then measured exactly on the real one round the tightest step."""
    from . import repair
    light = _light(cargo)
    light_pts = repair.from_manifold(light)[0]
    boxes = [(pid, s, _box(s)) for pid, s in obstacles]
    rough = {"gap": SEARCH_MM, "step": None}
    hit = None
    for n, at in enumerate(path):
        if n % 10 == 0:
            progress(f"Trying it at step {n + 1} of {len(path)}…")
        moved = light.translate(tuple(float(x) for x in at))
        mb = _box(moved)
        for pid, solid, sb in boxes:
            if not _near(mb, sb, rough["gap"] + 1.0):
                continue
            v = overlap(moved, solid) if _near(mb, sb) else 0.0
            if v > TOUCH_MM3:                                # the light copy hits: make sure the real one does
                real = cargo.translate(tuple(float(x) for x in at))
                v = overlap(real, solid)
                if v > TOUCH_MM3:
                    hit = {"part": pid, "step": n, "where": clash_point(real, solid), "overlap": round(v, 2)}
                    break
            if pid in floor_ids:
                continue
            g = _field(solid).rough(light_pts + np.asarray(at, dtype=float), rough["gap"])
            if g < rough["gap"]:
                rough = {"gap": g, "step": n}
        if hit:
            break
    best = {"gap": SEARCH_MM, "part": None, "step": None, "points": []}
    if rough["step"] is not None:                            # measure exactly round the tightest step, on the real cargo
        base = Field(cargo)
        last = hit["step"] if hit else len(path)
        for n in range(max(0, rough["step"] - 2), min(last, rough["step"] + 3)):
            real = cargo.translate(tuple(float(x) for x in path[n]))
            here = base.moved(path[n])
            rb = _box(real)
            for pid, solid, sb in boxes:
                if pid in floor_ids or not _near(rb, sb, rough["gap"] + 1.5):
                    continue
                d, p, q = nearest(real, solid, best["gap"], here, _field(solid))
                if p is not None and d < best["gap"]:
                    best = {"gap": d, "part": pid, "step": n, "points": [p, q]}
    return {"hit": hit, "tightest": best, "steps": len(path), "done": hit["step"] if hit else len(path)}


def _path(door, hl, end_s, lateral, z):
    """Positions for the middle of the cargo's underside: up to the doorway from outside, through it to `end_s` along
    the way in, then `lateral` mm sideways."""
    c, w, depth = np.asarray(door["centre"], dtype=float), np.asarray(door["walk"], dtype=float), door["depth"]
    side = np.array([-w[1], w[0]])
    s0 = -hl - 2.0
    out = [np.append(c + w * s, z) for s in np.arange(s0, end_s, STEP_MM)] + [np.append(c + w * end_s, z)]
    if abs(lateral) > 0.1:
        for t in np.arange(STEP_MM, abs(lateral), STEP_MM):
            out.append(np.append(c + w * end_s + side * math.copysign(t, lateral), z))
        out.append(np.append(c + w * end_s + side * lateral, z))
    del depth
    return out


def fit(thing, place, opening=0, progress=lambda m: None) -> dict:
    """Will the thing fit into, or through, the place? Returns the answer with its numbers and what to show."""
    from . import panels
    cargo, front = cargo_of(thing)
    if place["kind"] == "kit":
        room = next((r for r in rooms(place) if r.get("door")), None)
        if room is None:
            raise CantCheck("That kit has no room with a doorway to go into.")
        door = room["door"]
        moving = _face(cargo, front, door["walk"])
        size = (_box(moving)[3:] - _box(moving)[:3]).tolist()
        w = np.asarray(door["walk"], dtype=float)
        hl = abs(size[0] * w[0]) / 2 + abs(size[1] * w[1]) / 2       # half its length along the way in
        centre = np.asarray(room["centre"], dtype=float)
        end_s = float((centre - door["centre"]) @ w)
        lateral = float((centre - door["centre"]) @ np.array([-w[1], w[0]]))
        z = room["floor"] + LIFT_MM
        progress("Opening the doors…")
        open_pieces = [(pid, s) for pid, _, s in kit_pieces(place, doors_open=True)]
        shut_pieces = [(pid, s) for pid, _, s in kit_pieces(place)]
        path = _path(door, hl, end_s, lateral, z)
        went = walk(moving, path, open_pieces, room["floor_ids"], progress)
        progress("Standing it inside with the doors shut…")
        inside = moving.translate((float(centre[0]), float(centre[1]), float(z)))
        stands = walk(moving, [path[-1]], shut_pieces, room["floor_ids"])
        verdict = went["hit"] is None and stands["hit"] is None
        out = {"kind": "into", "fits": verdict, "thing": thing["name"], "place": place["name"], "room": room["name"],
               "size": size, "walk": went, "inside": stands, "door": door}
        decisive = went if went["hit"] else stands if stands["hit"] else min((went, stands), key=lambda r: r["tightest"]["gap"])
        obstacles = open_pieces if decisive is went else shut_pieces
        at = path[decisive["hit"]["step"] if decisive["hit"] else (decisive["tightest"]["step"] or 0)] if decisive is went else path[-1]
        out.update(_scene(moving, at, obstacles, decisive, room["floor_ids"]))
        out["words"] = _words_into(out, thing, place, room)
        del inside
        return out
    if place["kind"] == "wall":
        r, o = place["result"], place["opening"]
        t, w_ = r["dims"]["thickness"], r["dims"]["width"]
        move = np.hstack([np.asarray(m, dtype=float) for m in (panels.matrix("front", t, w_, w_)[0],)] +
                         [np.asarray(panels.matrix("front", t, w_, w_)[1], dtype=float).reshape(3, 1)])
        leaves = _leaves(r)
        pieces = [(place["part"], (s if k not in leaves else panels.opened(s, leaves[k], leaves[k]["stop"] - 1.0)).transform(move))
                  for k, s in enumerate(r["raw_solids"])]
        (ox, oy), (ow, oh) = o["at"], o["size"]
        floor = oy if o["type"] == "window" else 0.0
        door = {"centre": [ox + ow / 2, 0.0], "walk": [0.0, 1.0], "depth": t}
        moving = _face(cargo, front, door["walk"])
        size = (_box(moving)[3:] - _box(moving)[:3]).tolist()
        path = _path(door, size[1] / 2, t + size[1] / 2 + 2.0, 0.0, floor + LIFT_MM)
        went = walk(moving, path, pieces, (), progress)
        out = {"kind": "through", "fits": went["hit"] is None, "thing": thing["name"], "place": place["name"], "size": size, "walk": went,
               "opening": {"type": o["type"], "width": ow, "height": oh, "floor": floor}}
        at = path[went["hit"]["step"] if went["hit"] else (went["tightest"]["step"] or 0)]
        out.update(_scene(moving, at, pieces, went, ()))
        out["words"] = _words_through(out, thing, place)
        return out
    raise CantCheck("Pick a kit with a doorway, or a wall with an opening, as the second one.")


def against(target, part_a, part_b) -> dict:
    """Two parts of one kit, tried as they sit when it is put together."""
    pieces = kit_pieces(target)
    a = [s for pid, _, s in pieces if pid == part_a]
    b = [s for pid, _, s in pieces if pid == part_b]
    if not a or not b:
        raise CantCheck("I can't find both of those parts in the kit put together.")
    best, clash = {"gap": SEARCH_MM, "points": []}, None
    for sa in a:
        for sb in b:
            if not _near(_box(sa), _box(sb), best["gap"]):
                continue
            v = overlap(sa, sb) if _near(_box(sa), _box(sb)) else 0.0
            if v > TOUCH_MM3 and (clash is None or v > clash["overlap"]):
                clash = {"overlap": round(v, 2), "where": clash_point(sa, sb)}
            d, p, q = nearest(sa, sb, best["gap"])
            if p is not None and d < best["gap"]:
                best = {"gap": d, "points": [p, q]}
    out = {"kind": "against", "fits": clash is None, "thing": part_a, "place": part_b, "gap": round(best["gap"], 3)}
    out.update(scene=[("place", s) for s in b] + [("thing", s) for s in a], marks=[clash["where"]] if clash else best["points"], culprit=None)
    if clash:
        out["words"] = f"No: {part_a} and {part_b} run into each other, by about {clash['overlap']:g} cubic mm, where the red mark is."
    elif best["gap"] < 0.02:
        out["words"] = (f"Yes: {part_a} and {part_b} rest against each other face to face, without running into each other. "
                        "That is how they are meant to sit.")
    else:
        out["words"] = f"Yes: {part_a} and {part_b} don't touch. The tightest gap between them is {_gap_words(best['gap'])}, shown by the red marks."
    return out


def _scene(moving, at, obstacles, result, floor_ids):
    """What the page shows: the place, the thing where it was decided, and the mark at the decisive spot."""
    real = moving.translate(tuple(float(x) for x in at))
    culprit = result["hit"]["part"] if result["hit"] else result["tightest"]["part"]
    marks = [result["hit"]["where"]] if result["hit"] else result["tightest"].get("points") or []
    return {"scene": [("culprit" if pid == culprit else "place", s) for pid, s in obstacles] + [("thing", real)], "marks": marks, "culprit": culprit}


def _words_into(out, thing, place, room):
    went, stands = out["walk"], out["inside"]
    what = thing["name"]
    where = f"the {room['name']}" if room["name"] else place["name"]
    d = out["door"]
    if went["hit"]:
        h = went["hit"]
        how = f"{what} goes in through the {d['words']} but hits {h['part']}" if h["step"] > 3 else f"{what} hits {h['part']} at the {d['words']}"
        alt = " It would have to be lowered in with the roof off." if place["spec"].get("roof", True) is not False else " It can go in through the open top."
        tail = "" if stands["hit"] else f" Once inside it would fit: standing in the middle there is {_gap_words(stands['tightest']['gap'])} to spare."
        return f"No: {how}, where the red mark is.{tail}{alt if not stands['hit'] else ''}"
    if stands["hit"]:
        return f"No: {what} gets through the {d['words']}, but standing inside {where} with the doors shut it runs into {stands['hit']['part']}, where the red mark is."
    t = min((went["tightest"], stands["tightest"]), key=lambda r: r["gap"])
    return (f"Yes: {what} goes in through the {d['words']} and stands inside {where} with the doors shut. The tightest gap on the way is "
            f"{_gap_words(t['gap'])}" + (f", to {t['part']}" if t["part"] else "") + ", shown by the red marks. "
            f"Going in through the doorway the tightest it gets is {_gap_words(went['tightest']['gap'])}; standing inside, "
            f"{_gap_words(stands['tightest']['gap'])}.")


def _words_through(out, thing, place):
    went, o = out["walk"], out["opening"]
    word = {"door": "doorway", "half_door": "doorway", "arch": "arch", "window": "window"}[o["type"]]
    if went["hit"]:
        return (f"No: {thing['name']} doesn't fit through the {word} ({o['width']:g} mm wide and {o['height']:g} mm high). "
                f"It hits {went['hit']['part']} where the red mark is.")
    return (f"Yes: {thing['name']} goes through the {word} ({o['width']:g} mm wide and {o['height']:g} mm high"
            + (", with the doors open" if out["walk"] and place["result"].get("doors") else "") +
            f"). The tightest gap on the way is {_gap_words(went['tightest']['gap'])}, shown by the red marks.")


def place_of(item_id, current=None):
    """The second box's choice, ready to fit something into: a kit, or one opening of one wall."""
    bits = item_id.split("/")
    target = load(bits[0], current(bits[0]) if current else None)
    if len(bits) == 1:
        if target["kind"] != "kit":
            raise CantCheck("Pick a kit with a doorway, or a wall with an opening, as the second one.")
        return target
    if len(bits) == 3:
        r = (target["results"] or {}).get(bits[1])
        if r is None or r["part"]["type"] != "wall_panel" or int(bits[2]) >= len(r["part"]["openings"]):
            raise CantCheck("I can't find that opening any more.")
        return {"kind": "wall", "name": f"{bits[0]}: {bits[1]}", "part": bits[1], "result": r, "opening": r["part"]["openings"][int(bits[2])]}
    raise CantCheck("Pick a kit with a doorway, or a wall with an opening, as the second one.")


def check(thing_id, place_id, current=None, progress=lambda m: None) -> dict:
    """The "will this fit" button: the thing and the place by their ids from items()."""
    if not thing_id or not place_id:
        raise CantCheck("Pick both things first.")
    a, b = thing_id.split("/"), place_id.split("/")
    if len(a) == 2 and len(b) == 2:
        if a[0] != b[0]:
            raise CantCheck("Two parts can only be tried as they sit when they belong to the same kit.")
        if a[1] == b[1]:
            raise CantCheck("Pick two different parts.")
        progress("Putting the kit together…")
        return against(load(a[0], current(a[0]) if current else None), a[1], b[1])
    if len(a) != 1:
        raise CantCheck("To fit something into a building or through a doorway, pick a model or a whole kit as the first one.")
    if a[0] == b[0]:
        raise CantCheck("Pick two different things.")
    progress("Getting both ready…")
    thing = load(a[0], current(a[0]) if current else None)
    return fit(thing, place_of(place_id, current), progress=progress)


# ----------------------------------------------------------------------------
# Doors swung through their whole arc, with the kit put together
# ----------------------------------------------------------------------------
def swing_doors(spec, results) -> list:
    """Open every door of a kit step by step and look for anything it hits (its own wall is checked on its own).
    Returns [{"door", "part", "hit": None or {"part", "angle", "where"}, "stop"}]."""
    from . import kits, panels
    target = {"spec": spec, "results": results}
    placed = kit_pieces(target)
    boxes = [(pid, key, s, _box(s)) for pid, key, s in placed]
    out = []
    for pid, moves in kits.placements(spec, results).items():
        r = results[pid]
        leaves = _leaves(r)
        names = {1 + d["first"] + k: d["id"] + (f" ({'lower' if k == 0 else 'upper'} half)" if len(d["leaves"]) > 1 else "")
                 for d in (r.get("dims") or {}).get("doors") or [] for k in range(len(d["leaves"]))}
        for copy, move in enumerate(moves):
            for k, e in leaves.items():
                found = None
                angles = list(np.arange(DOOR_STEP, e["stop"], DOOR_STEP)) + [e["stop"] - 1.0]
                for angle in angles:
                    swung = panels.opened(r["raw_solids"][k], e, float(angle)).transform(move)
                    sb = _box(swung)
                    for opid, (ocopy, ok), s, ob in boxes:
                        if opid == pid and ocopy == copy and ok in (0, k):
                            continue                         # its own wall, and itself
                        if _near(sb, ob) and overlap(swung, s) > TOUCH_MM3:
                            found = {"part": opid, "angle": float(angle), "where": clash_point(swung, s)}
                            break
                    if found:
                        break
                out.append({"door": names.get(k, pid), "part": pid, "hit": found, "stop": e["stop"]})
    return out


def door_items(swings) -> list:
    """The door swing test as an item for a checks list."""
    from . import checks
    if not swings:
        return []
    hits = [s for s in swings if s["hit"]]
    if hits:
        return [checks._item("warn", "Doors swing clear", f"With the kit put together, {checks._plural(len(hits), 'door')} "
                                                          f"{'hits' if len(hits) == 1 else 'hit'} another part on the way open.",
                             [f"{s['door']} hits {s['hit']['part']} at about {s['hit']['angle']:.0f} degrees" for s in hits])]
    stop = swings[0]["stop"]
    which = "the door" if len(swings) == 1 else "both doors" if len(swings) == 2 else f"all {len(swings)} doors"
    return [checks._item("pass", "Doors swing clear", f"With the kit put together in the computer, {which} "
                                                      f"{'was' if len(swings) == 1 else 'were'} opened step by step to {stop:g} degrees, and "
                                                      + ("it touches no other part" if len(swings) == 1 else "neither touches any other part" if len(swings) == 2
                                                         else "none of them touches any other part") + " on the way.")]


# ----------------------------------------------------------------------------
# Every joint bent as far as it goes
# ----------------------------------------------------------------------------
def _sides(n_pieces, joints_info, which):
    """The pieces on the ball side of one joint, found by following every other joint: a set, or None if they form a loop."""
    links = {}
    for j in joints_info:
        if j is which or not j.get("ok") or None in (j.get("pieces") or [None]):
            continue
        a, b = j["pieces"]
        links.setdefault(a, set()).add(b)
        links.setdefault(b, set()).add(a)
    socket, ball = which["pieces"]
    seen, todo = {ball}, [ball]
    while todo:
        for nxt in links.get(todo.pop(), ()):
            if nxt not in seen:
                seen.add(nxt)
                todo.append(nxt)
    return None if socket in seen else seen


def _direction_word(move):
    k = int(np.argmax(np.abs(move)))
    return WORDS[("x", "y", "z")[k] + ("+" if move[k] > 0 else "-")]


def poses(pieces, joints_info, progress=lambda m: None) -> list:
    """Bend every joint as far as it may go in eight directions and look for parts that hit each other.
    pieces: the model's pieces as solids; joints_info: the joints as built. Returns one entry per joint:
    {"joint", "swing", "moving", "hits": [{"towards", "angle", "pieces", "where"}], "worst": the pose to show}."""
    from .joints import frame
    out = []
    usable = [j for j in joints_info if j.get("ok") and j.get("centre") and None not in (j.get("pieces") or [None])]
    for n, j in enumerate(usable, 1):
        progress(f"Bending joint {n} of {len(usable)} ({j['id']})…")
        side = _sides(len(pieces), joints_info, j)
        if side is None:
            out.append({"joint": j["id"], "swing": j["swing"], "moving": [], "hits": [], "loop": True, "worst": None})
            continue
        rest = set(range(len(pieces))) - side
        flipped = False
        if sum(pieces[i].volume() for i in side) > sum(pieces[i].volume() for i in rest):
            side, rest = rest, side                          # bend the smaller end: it is the same bend, seen from the other side
            flipped = True
        own = set(j["pieces"])
        centre, axis = np.asarray(j["centre"], dtype=float), np.asarray(j["axis"], dtype=float)
        f = frame(axis)
        mid = np.mean([np.mean(np.reshape(_box(pieces[i]), (2, 3)), axis=0) for i in side], axis=0)
        fixed = [(i, pieces[i], _box(pieces[i])) for i in rest]
        hits, worst = [], None

        def clash(degrees, turn_axis):
            for i in side:
                moved = _about(pieces[i], turn_axis, degrees, centre)
                mb = _box(moved)
                for k, other, ob in fixed:
                    if not _near(mb, ob):
                        continue
                    v = overlap(moved, other)
                    limit = JOINT_TOUCH_MM3 if {i, k} == own else TOUCH_MM3
                    if v > limit:
                        return {"pieces": [int(i), int(k)], "where": clash_point(moved, other), "overlap": round(v, 2)}
            return None

        if j.get("hinge") and j.get("one_way"):              # a knee or elbow folds one way only (the other is its stop)
            turn_axes = [np.asarray(j["hinge"], dtype=float) * (-1.0 if flipped else 1.0)]
        elif j.get("hinge"):                                 # a flexi joint bends one way and back
            turn_axes = [np.asarray(j["hinge"], dtype=float), -np.asarray(j["hinge"], dtype=float)]
        else:
            turn_axes = [f[:, 0] * math.cos(math.radians(45 * d)) + f[:, 1] * math.sin(math.radians(45 * d)) for d in range(8)]
        for turn_axis in turn_axes:
            if clash(j["swing"], turn_axis) is None:
                continue
            first = None
            for degrees in np.arange(POSE_STEP, j["swing"] + 1e-6, POSE_STEP):
                first = clash(float(degrees), turn_axis)
                if first:
                    first["angle"] = float(degrees)
                    break
            if first is None:
                first = clash(j["swing"], turn_axis)
                first["angle"] = float(j["swing"])
            movement = _turn(turn_axis, j["swing"]) @ (mid - centre) - (mid - centre)
            first["towards"] = _direction_word(movement)
            first["turn_axis"] = turn_axis.tolist()
            hits.append(first)
        if hits:
            worst = min(hits, key=lambda h: h["angle"])
        else:                                                # nothing hits: show it bent as far as it goes, the first way
            worst = {"angle": float(j["swing"]), "turn_axis": [float(x) for x in turn_axes[0]], "pieces": [], "where": None, "towards": None}
        out.append({"joint": j["id"], "swing": j["swing"], "moving": sorted(int(i) for i in side), "hits": hits, "worst": worst,
                    "centre": centre.tolist(), "loop": False, "hinge": bool(j.get("hinge")), "one_way": bool(j.get("one_way"))})
    return out


def pose_items(results) -> list:
    """The pose test as items for a checks list."""
    from . import checks
    if not results:
        return [checks._item("pass", "Pose test", "There are no joints to bend yet.")]
    out = []
    for r in results:
        if r["loop"]:
            out.append(checks._item("warn", f"Pose test: {r['joint']}", "This joint is part of a loop of joints, so it can't bend on its own. I didn't test it."))
        elif r["hits"]:
            worst = r["worst"]
            out.append(checks._item("warn", f"Pose test: {r['joint']}",
                                    f"Bent {worst['towards']}, part of the model hits another part at about {worst['angle']:.0f} degrees, before the joint's "
                                    f"{r['swing']:g} degree limit. That is where the red mark is.",
                                    [f"bent {h['towards']}: hits at about {h['angle']:.0f} degrees" for h in r["hits"]]))
        else:
            out.append(checks._item("pass", f"Pose test: {r['joint']}", f"Bent {r['swing']:g} degrees " + ("the way it folds" if r.get("one_way") else "each way" if r.get("hinge") else "in eight directions")
                                    + " in the computer, nothing hits anything."))
    return out


def pose_scene(pieces, result):
    """The model with one joint bent the way that was decided (its worst way): [(role, solid)] and the marks."""
    worst = result["worst"]
    centre = result["centre"]
    side = set(result["moving"])
    scene = []
    for i, p in enumerate(pieces):
        if i in side:
            scene.append(("thing", _about(p, worst["turn_axis"], worst["angle"], centre)))
        else:
            scene.append(("culprit" if worst["pieces"] and i in worst["pieces"] else "place", p))
    return scene, ([worst["where"]] if worst.get("where") else [])


# ----------------------------------------------------------------------------
# Moving it by hand: the person drags a head, leg or tail round its joint and sees where it bumps
# ----------------------------------------------------------------------------
def pose_sides(pieces, joints_info) -> dict:
    """For every joint that can bend on its own: {joint id: the pieces that move when it bends}, always the smaller end.
    The smaller ends of a tree of joints are nested or apart, never half-overlapping, so bends can be stacked."""
    out = {}
    for j in joints_info:
        if not j.get("ok") or not j.get("centre") or None in (j.get("pieces") or [None]):
            continue
        side = _sides(len(pieces), joints_info, j)
        if side is None:
            continue
        rest = set(range(len(pieces))) - side
        if sum(pieces[i].volume() for i in side) > sum(pieces[i].volume() for i in rest):
            side = rest
        out[j["id"]] = sorted(int(i) for i in side)
    return out


def pose_place(n_pieces, joints_info, sides, turns) -> list:
    """Where each piece ends up for a pose. turns: {joint id: 3x3 rotation about the joint's centre}.
    Returns one 3x4 matrix per piece. The joint nearest a piece turns it first, then the joints further in."""
    by_id = {j["id"]: j for j in joints_info}
    order = sorted((jid for jid in turns if jid in sides and jid in by_id), key=lambda jid: len(sides[jid]))
    out = []
    for i in range(n_pieces):
        m = np.hstack([np.eye(3), np.zeros((3, 1))])
        for jid in order:                                  # smallest end first: the joint closest to this piece
            if i not in sides[jid]:
                continue
            rot = np.asarray(turns[jid], dtype=float).reshape(3, 3)
            c = np.asarray(by_id[jid]["centre"], dtype=float)
            step = np.hstack([rot, (c - rot @ c).reshape(3, 1)])
            m = np.vstack([step, [0, 0, 0, 1]]) @ np.vstack([m, [0, 0, 0, 1]])
            m = m[:3]
        out.append(m)
    return out


def pose_check(pieces, joints_info, sides, turns, light=None) -> dict:
    """Bend the model into a pose and look for pieces that run into each other.
    Returns {"hits": [{"pieces": [i, k], "where": [x, y, z]}]}. `light` is a lighter copy of every piece, for quick looks while dragging."""
    use = light or pieces
    place = pose_place(len(use), joints_info, sides, turns)
    own = [set(j["pieces"]) for j in joints_info if j.get("ok") and None not in (j.get("pieces") or [None])]
    moved = [use[i] if np.allclose(place[i], np.hstack([np.eye(3), np.zeros((3, 1))])) else use[i].transform(place[i])
             for i in range(len(use))]
    boxes = [_box(m) for m in moved]
    hits = []
    for i in range(len(use)):
        for k in range(i + 1, len(use)):
            if np.allclose(place[i], place[k], atol=1e-6):
                continue                                   # moved together: they sit as they were built
            if not _near(boxes[i], boxes[k]):
                continue
            v = overlap(moved[i], moved[k])
            limit = JOINT_TOUCH_MM3 if {i, k} in own else TOUCH_MM3
            if light is not None and limit == TOUCH_MM3:
                limit = 0.5                                # the lighter copy is a little rougher
            if v > limit:
                hits.append({"pieces": [i, k], "where": clash_point(moved[i], moved[k]), "overlap": round(v, 2)})
    return {"hits": hits}
