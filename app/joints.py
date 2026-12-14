"""Articulator - putting joints into a repaired mesh.

Two jobs:
  locate()   you click a spot on the skin -> find the middle of the body there and the
             direction to cut (the cut that makes the smallest slice through the body)
  apply()    cut the body at each joint and fit the CAD-built mechanism into the two halves
"""
from __future__ import annotations

import math

import numpy as np
import manifold3d

from . import cad, calibrate, repair

MIN_BALL_MM = 4.0            # never make a ball smaller than this
MIN_WALL_MM = 1.6            # wall needed around a socket
PETG_EXTRA = calibrate.PETG_EXTRA   # PETG needs this much more gap per side than PLA (0.08 mm)
RAYS = 32                    # feelers sent out around the body to measure it
ROOM_MM = 4.5                # a segment must be this much longer than its ball: wall + neck root + gap
THIN_WALL_MM = 2.0           # on a thin limb the body wall is the snap socket's spring: about this thick flexes without cracking
MAX_EXTRA_GAP = 0.10         # more air gap than the calibrated number + this only weakens a joint


# ----------------------------------------------------------------------------
# Measuring the body
# ----------------------------------------------------------------------------
class Body:
    """A repaired mesh with a fast way to ask 'how far is the skin from here, in this direction?'"""

    def __init__(self, verts, faces):
        self.verts, self.faces = verts, faces
        self.mesh, self.caster = repair._ray_caster(verts, faces)

    def reach(self, origins, dirs):
        """Distance from each origin to the skin along each direction (inf if nothing is hit)."""
        dist = np.full(len(origins), np.inf)
        loc, ray, _ = self.caster.intersects_location(origins, dirs, multiple_hits=False)
        if len(ray):
            dist[ray] = np.linalg.norm(loc - origins[ray], axis=1)
        return dist

    def inside(self, point):
        """True if the point is inside the solid: every feeler sent out must hit skin from the inside."""
        dirs = _sphere_dirs(14)
        origins = np.repeat(np.asarray(point, dtype=float)[None], len(dirs), axis=0)
        loc, ray, tri = self.caster.intersects_location(origins, dirs, multiple_hits=False)
        if len(ray) < len(dirs):
            return False
        facing = np.einsum("ij,ij->i", np.asarray(self.mesh.face_normals)[tri], dirs[ray])
        return bool((facing > 0).mean() > 0.8)


def frame(axis):
    """Three directions at right angles, the third being `axis`. Columns of the returned 3x3."""
    z = np.asarray(axis, dtype=float)
    z = z / np.linalg.norm(z)
    helper = np.array([1.0, 0, 0]) if abs(z[0]) < 0.9 else np.array([0, 1.0, 0])
    x = np.cross(helper, z)
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])


def _sphere_dirs(n, half=False):
    """Evenly spread directions over a ball (or the upper half of one)."""
    i = np.arange(n) + 0.5
    z = 1 - i / n if half else 1 - 2 * i / n
    r = np.sqrt(np.clip(1 - z * z, 0, 1))
    phi = i * np.pi * (3 - np.sqrt(5))
    return np.column_stack([r * np.cos(phi), r * np.sin(phi), z])


def slice_radii(body: Body, centre, axis):
    """Send feelers out from `centre` in the flat slice at right angles to `axis`.
    Returns (distances to the skin, the points where they hit)."""
    f = frame(axis)
    ang = np.arange(RAYS) * 2 * np.pi / RAYS
    dirs = np.outer(np.cos(ang), f[:, 0]) + np.outer(np.sin(ang), f[:, 1])
    origins = np.repeat(np.asarray(centre, dtype=float)[None], RAYS, axis=0)
    dist = body.reach(origins, dirs)
    return dist, origins + dirs * np.where(np.isfinite(dist), dist, 0)[:, None]


def _slice_centre(points, f, centre):
    """Middle of the slice outline (area-weighted, so a lopsided outline doesn't pull it off)."""
    rel = points - centre
    x, y = rel @ f[:, 0], rel @ f[:, 1]
    x2, y2 = np.roll(x, -1), np.roll(y, -1)
    cross = x * y2 - x2 * y
    area = cross.sum() / 2
    if abs(area) < 1e-9:
        return centre
    cx = ((x + x2) * cross).sum() / (6 * area)
    cy = ((y + y2) * cross).sum() / (6 * area)
    return centre + f[:, 0] * cx + f[:, 1] * cy


def locate(body: Body, point, normal=None):
    """From a clicked spot on the skin, find where the joint goes.
    Returns {"at": centre of the body there (mm), "axis": direction to cut, "r_min", "r_max"} or raises ValueError."""
    point = np.asarray(point, dtype=float)
    if normal is None:
        from scipy.spatial import cKDTree
        _, i = cKDTree(body.verts).query(point)
        normal = np.asarray(body.mesh.vertex_normals)[i]
    normal = np.array(normal, dtype=float)
    normal /= np.linalg.norm(normal) + 1e-12
    through = body.reach((point - normal * 0.02)[None], (-normal)[None])[0]
    if not np.isfinite(through):
        raise ValueError("I couldn't find the inside of the model at that spot. Try clicking a little to one side.")
    centre = point - normal * (through / 2)

    candidates = _sphere_dirs(400, half=True)
    axis, dist, hits = None, None, None
    for _ in range(4):
        # try every candidate cut direction and keep the one giving the smallest slice through the body
        best = np.inf
        for cand in candidates:
            d, h = slice_radii(body, centre, cand)
            if not np.isfinite(d).all():
                continue
            area = float((d ** 2).mean())
            if area < best:
                best, axis, dist, hits = area, cand, d, h
        if axis is None:
            raise ValueError("That spot isn't inside a part of the model I can cut through. Try a different spot.")
        centre = _slice_centre(hits, frame(axis), centre)
        # next round: search only close to the best direction, more finely
        f = frame(axis)
        near = _sphere_dirs(120, half=True)
        near = near[near[:, 2] > 0.94]
        candidates = np.vstack([axis[None], near @ f.T])
    dist, _ = slice_radii(body, centre, axis)
    if not np.isfinite(dist).all():
        raise ValueError("That spot isn't inside a part of the model I can cut through. Try a different spot.")
    return {"at": centre, "axis": axis / np.linalg.norm(axis), "r_min": float(dist.min()), "r_max": float(dist.max())}


# ----------------------------------------------------------------------------
# Cutting and fitting
# ----------------------------------------------------------------------------
def _holds(piece: manifold3d.Manifold, point) -> bool:
    probe = manifold3d.Manifold.sphere(0.12, 12).translate(tuple(float(x) for x in point))
    return (piece ^ probe).volume() > 1e-7


def _wall_around_socket(piece, centre, axis, dims):
    """Thinnest wall between the socket hollow and the outside of the piece it is cut into (mm).
    The knife-edge lip around the mouth is part of the design and is not counted."""
    verts, faces = repair.from_manifold(piece)
    body = Body(verts, faces)
    dirs = _sphere_dirs(600)
    socket_r = dims["socket_d"] / 2
    half_gap, flat_r = dims["gap"] / 2, dims.get("lip_r", dims["flat_r"])
    slope = dims.get("lean", np.tan(np.radians(dims["swing"] / 2)))
    starts = centre + dirs * (socket_r + 0.02)
    local_z = (starts - centre) @ axis + dims["centre_z"]
    keep = local_z < -half_gap - 0.05                      # ignore feelers that start in the mouth opening
    starts, dirs = starts[keep], dirs[keep]
    if not len(starts):
        return 0.0
    loc, ray, tri = body.caster.intersects_location(starts, dirs, multiple_hits=False)
    wall = np.zeros(len(starts))                           # no hit = the hollow pokes out through the skin
    if len(ray):
        d = np.linalg.norm(loc - starts[ray], axis=1)
        facing = np.einsum("ij,ij->i", np.asarray(body.mesh.face_normals)[tri], dirs[ray])
        d[facing < 0] = 0.0                                # started outside the solid
        # where did the feeler come out? If on the cut face itself, that is the lip - skip it
        rel = loc - centre
        z = rel @ axis + dims["centre_z"]
        r = np.linalg.norm(rel - np.outer(rel @ axis, axis), axis=1)
        face_z = -half_gap - np.clip(r - flat_r, 0, None) * slope
        on_face = z > face_z - 0.08
        wall[ray] = np.where(on_face, np.inf, d)
    return float(wall.min())


def apply(solid: manifold3d.Manifold, verts, faces, joints, calibration, material="PLA", progress=lambda m: None):
    """Cut `solid` at every joint and fit the mechanisms.

    joints: list of dicts with id, type, at (mm), axis (or None = find it), d (or None = auto),
            clearance (or None = calibrated), gap, swing, flip.
    Returns (pieces, infos, shapes):
      pieces  list of separate solids (the toy's segments, interlocked but not touching)
      infos   one dict per joint: sizes used, wall thickness, plain-English notes, ok yes/no
      shapes  {joint id: BallJoint} - the exact CAD solids, in each joint's own frame, for STEP export
    """
    from mechanisms import all_mechanisms
    known = all_mechanisms()
    body = Body(verts, faces)
    pieces = [solid]
    infos, shapes = [], {}
    joints = _expand_belts(body, joints)
    centres = [np.asarray(j["at"], dtype=float) for j in joints]
    for n, j in enumerate(joints, 1):
        progress(f"Building joint {n} of {len(joints)}…")
        info = {"id": j["id"], "type": j["type"], "ok": False, "notes": [], "line": j.get("line"),
                "auto": bool(j.get("auto")), "number": j.get("number"), "label": j.get("label")}
        infos.append(info)
        if j.get("belt"):
            info["belt"] = j["belt"]
        if j.get("_belt_note"):
            info["notes"].append(j["_belt_note"])
        if j.get("_fail"):
            info["notes"].append(j["_fail"])
            continue
        if j["type"] in ("spring", "bobble"):               # one piece that bends: a springy middle, or a wobbly head
            _one_piece_joint(j, info, solid, body, pieces, calibration.get("ball", known["ball"].DEFAULTS["clearance"]), material)
            continue
        if j["type"] == "flexi":                            # the pin-in-a-hood joint for flat critters
            _flexi_joint(j, info, solid, body, pieces, centres, n, calibration.get("ball", known["ball"].DEFAULTS["clearance"]), material)
            continue
        if j["type"] == "hinge":                            # a knee or elbow: bends one way, with a stop
            _hinge_joint(j, info, body, pieces, calibration.get("ball", known["ball"].DEFAULTS["clearance"]), material)
            continue
        mech = known.get({"dome": "ball", "belt": "snap" if j.get("_snap") else "ball"}.get(j["type"], j["type"]))
        if mech is None:
            info["notes"].append(f"The joint type '{j['type']}' isn't built yet.")
            continue
        at = np.asarray(j["at"], dtype=float)
        if not body.inside(at):
            info["notes"].append("This joint's position is not inside the model, so I skipped it. Delete it and click the model to place it again.")
            continue
        if j.get("axis") is None:
            try:
                found = _locate_from_inside(body, at)
            except ValueError as e:
                info["notes"].append(str(e))
                continue
            at, axis = found["at"], found["axis"]
        else:
            axis = np.asarray(j["axis"], dtype=float)
            axis = axis / np.linalg.norm(axis)
        dist, _ = slice_radii(body, at, axis)
        if not np.isfinite(dist).all():
            info["notes"].append("I couldn't measure the body at this joint, so I skipped it.")
            continue
        r_min, r_max = float(dist.min()), float(dist.max())
        narrowest = 2 * r_min

        usual = calibration.get("ball", mech.DEFAULTS["clearance"])
        clearance = j.get("clearance")
        if clearance is None:
            clearance = usual
        elif clearance > usual + MAX_EXTRA_GAP + 1e-9:
            info["notes"].append(f"Warning: an air gap of {clearance:g} mm is more than {MAX_EXTRA_GAP:g} mm over your printer's "
                                 f"number ({usual:g} mm). A bigger gap doesn't let a joint bend further - it only makes it weaker and floppier.")
        if material == "PETG":
            clearance += PETG_EXTRA
        auto_d = max(MIN_BALL_MM, round(0.5 * narrowest, 1))        # about half the narrowest width, never under 4 mm
        if j["type"] == "dome":                                     # the dome flexi: the biggest ball the body allows
            from . import morejoints
            auto_d = max(MIN_BALL_MM, morejoints.dome_ball(narrowest, clearance, MIN_WALL_MM))
        others = [float(np.linalg.norm(c - centres[n - 1])) for i, c in enumerate(centres) if i != n - 1]
        nearest = min(others) if others else np.inf
        if j["type"] == "belt":                                     # the balls sit in the chest and hips, not in the belt
            nearest = np.inf
            auto_d = max(MIN_BALL_MM, round(0.35 * narrowest, 1))
        if not j.get("d") and nearest - ROOM_MM < auto_d:           # a short segment can't hold a big ball
            auto_d = max(MIN_BALL_MM, round(nearest - ROOM_MM, 1))
            if nearest - ROOM_MM < MIN_BALL_MM:
                info["notes"].append(f"Warning: the next joint is only {nearest:.0f} mm away. That is too close for both to have "
                                     "proper walls - use fewer joints or move one.")
            else:
                info["notes"].append(f"The ball is kept to {auto_d:g} mm so it fits in the short segment (the next joint is {nearest:.0f} mm away).")
        snap = j["type"] == "snap" or (j["type"] == "belt" and bool(j.get("_snap")))
        extra_params = {}
        if snap and clearance <= 0.05 + (PETG_EXTRA if material == "PETG" else 0.0):
            info["notes"].append("Tight fit: there is no air round the ball, so the springy socket grips it and the joint holds a pose. "
                                 "If it is too stiff to push together, choose Normal.")
        if snap:
            # a snap socket is a springy cup standing in a groove: the body must be wide enough for all of that
            need = mech.room_needed(clearance)
            if not j.get("d") and narrowest - need >= MIN_BALL_MM and narrowest - need < auto_d:
                auto_d = round(narrowest - need - 0.05, 1)
                info["notes"].append(f"The ball is kept to {auto_d:g} mm to leave room for the springy socket around it.")
            elif not j.get("d") and narrowest - need < MIN_BALL_MM:
                # no room for the groove: the body wall is the spring, so keep it thin enough to flex (about 2 mm)
                thin = round(narrowest - 2 * clearance - 2 * THIN_WALL_MM, 1)
                slim = round(narrowest - 2 * clearance - 2 * MIN_WALL_MM - 0.05, 1)
                auto_d = max(MIN_BALL_MM, min(max(auto_d, thin), slim, round(nearest - ROOM_MM, 1) if nearest < np.inf else slim))
        ball_d = float(j["d"]) if j.get("d") else auto_d
        if snap:
            groove = narrowest >= ball_d + mech.room_needed(clearance)
            extra_params["moat"] = groove
            if not groove:                                  # too thin for the groove: the body wall itself is the spring
                extra_params["cup_wall"] = max(0.8, narrowest / 2 - ball_d / 2 - clearance)
                info["notes"].append("The body is thin here, so the socket's slits run through to the outside and the body wall itself springs open.")
        if j.get("lip") is not None:
            extra_params["mouth_offset"] = float(j["lip"]) / 100
        params = {**mech.DEFAULTS, "ball_d": ball_d, "clearance": float(clearance),
                  "gap": float(j.get("gap") or mech.DEFAULTS["gap"]),
                  "swing": float(mech.DEFAULTS["swing"] if j.get("swing") is None else j["swing"]),
                  "cut_radius": r_max * 1.15 + 1.5, **extra_params}

        which = next((i for i, p in enumerate(pieces) if _holds(p, at)), None)
        if which is None:
            info["notes"].append("This joint lands in a gap made by another joint. Move it further away.")
            continue

        cut_a = cut_b = extra = joint = None
        try:
            for _ in range(4):
                joint = mech.build(**params)
                half = joint.dims["gap"] / 2 + 0.35
                slab = cad.to_manifold(joint.gap_cutter, (frame(axis), at))
                parts = (pieces[which] - slab).decompose()
                a = next((p for p in parts if _holds(p, at - axis * half)), None)
                b = next((p for p in parts if _holds(p, at + axis * half)), None)
                if a is not None and b is not None and a is not b:
                    cut_a, cut_b = a, b
                    extra = [p for p in parts if p is not a and p is not b]
                    break
                params["cut_radius"] *= 1.4                # the cut didn't go all the way through: widen it
            if cut_a is not None and any(p.volume() >= 2.0 for p in extra):
                # the cut reaches out and slices off a hand, horn or tail nearby: shrink its reach until it doesn't
                for shrink in (r_max * 1.05 + 0.8, r_max + 0.4):
                    if shrink >= params["cut_radius"]:
                        continue
                    trial = mech.build(**dict(params, cut_radius=shrink))
                    slab = cad.to_manifold(trial.gap_cutter, (frame(axis), at))
                    parts = (pieces[which] - slab).decompose()
                    a = next((p for p in parts if _holds(p, at - axis * half)), None)
                    b = next((p for p in parts if _holds(p, at + axis * half)), None)
                    more = [p for p in parts if p is not a and p is not b]
                    if a is not None and b is not None and a is not b and \
                            sum(p.volume() >= 2.0 for p in more) < sum(p.volume() >= 2.0 for p in extra):
                        cut_a, cut_b, extra, joint, params["cut_radius"] = a, b, more, trial, shrink
                        info["notes"].append("The cut was kept close to the body here, so it doesn't slice off anything nearby.")
                        if not any(p.volume() >= 2.0 for p in more):
                            break
        except ValueError as e:
            info["notes"].append(str(e))
            continue
        if cut_a is None:
            info["notes"].append("A cut here doesn't split the model into two separate pieces. Pick a narrower spot, "
                                 "like the middle of a neck, leg or tail.")
            continue

        # the socket goes in the bigger piece (more room for walls) unless the recipe says flip;
        # a belt's sockets go in the chest and the hips, so the belt carries both balls
        if j.get("_socket_at") is not None:
            want_b = float((np.asarray(j["_socket_at"], dtype=float) - at) @ axis) > 0
        else:
            want_b = cut_b.volume() > cut_a.volume()
        if want_b != bool(j.get("flip")):
            axis = -axis
            cut_a, cut_b = cut_b, cut_a
            # the cut's two faces differ (the socket side stays flat round the mouth, the ball side leans from the neck):
            # cut again the right way round, or the socket would get the leaning face and a thinner lip
            slab = cad.to_manifold(joint.gap_cutter, (frame(axis), at))
            parts = (pieces[which] - slab).decompose()
            a2 = next((p for p in parts if _holds(p, at - axis * half)), None)
            b2 = next((p for p in parts if _holds(p, at + axis * half)), None)
            if a2 is not None and b2 is not None and a2 is not b2:
                cut_a, cut_b = a2, b2
                extra = [p for p in parts if p is not a2 and p is not b2]
        place = (frame(axis), at)
        dims = joint.dims
        socket_piece = cut_a - cad.to_manifold(joint.socket_cutter, place)
        ball_piece = cut_b + cad.to_manifold(joint.stud, place)
        pointed = False
        if not snap:                                        # a socket lying on its side gets a pointed roof, so it doesn't sag onto the ball
            roof = _pointed_roof(body, at + axis * dims["centre_z"], axis, dims, cut_a)
            if roof is not None:
                socket_piece, pointed = socket_piece - roof, True
        if snap:                                            # the slits can nick slivers off the skin: drop them
            bits = sorted(socket_piece.decompose(), key=lambda b: -b.volume())
            if len(bits) > 1:
                socket_piece = bits[0]
                if any(b.volume() >= 2.0 for b in bits[1:]):
                    info["notes"].append("Warning: the socket's slits cut a piece of the body loose here. Try a fatter spot or a smaller ball.")
        if not (repair.manifold_ok(socket_piece) and repair.manifold_ok(ball_piece)):
            info["notes"].append("The joint could not be built cleanly at this spot. Try a slightly different position.")
            continue
        tight_snap = snap and clearance <= 0.05 + (PETG_EXTRA if material == "PETG" else 0.0)
        if (socket_piece ^ ball_piece).volume() > 1e-3 and not tight_snap:   # (a tight snap joint's ball is meant to touch: they print apart)
            info["notes"].append("Warning: the ball touches the socket somewhere - they may print fused.")

        crumbs = [p for p in extra if p.volume() < 2.0]
        chunks = [p for p in extra if p.volume() >= 2.0]
        if chunks:
            info["notes"].append(f"Warning: the cut also sliced off {len(chunks)} extra piece{'s' if len(chunks) != 1 else ''} "
                                 "of the model nearby. Check the picture - you may want to move the joint.")
        pieces[which:which + 1] = [socket_piece, ball_piece] + chunks

        socket_centre = at + axis * dims["centre_z"]
        if snap and dims["moat"]:
            wall = dims["cup_wall"]
            outer = narrowest / 2 - dims["cup_d"] / 2 - dims["moat_w"]
            if outer < mech.DEFAULTS["outer_wall"] - 0.05:
                info["notes"].append(f"Warning: only {max(outer, 0):.1f} mm of body is left outside the socket's groove "
                                     f"(it should be at least {mech.DEFAULTS['outer_wall']} mm). Use a smaller ball or a fatter spot.")
        elif snap:
            wall = narrowest / 2 - dims["socket_d"] / 2
        else:
            wall = _wall_around_socket(cut_a, socket_centre, axis, dims)
        if snap and dims["stretch"] > mech.SAFE_STRETCH:
            info["notes"].append(f"Warning: the socket's fingers have to bend about {dims['stretch']:.1f}% to let this ball in, and PLA starts "
                                 f"to crack around {mech.SAFE_STRETCH:g}%. It may break the first time. A bigger ball, a smaller lip, or PETG is safer.")
        if wall < MIN_WALL_MM and not (snap and dims["moat"]):
            best_d = max(0.0, narrowest - 2 * MIN_WALL_MM - 2 * clearance)
            hint = (f"A ball of {best_d:.1f} mm or smaller would leave enough wall." if best_d >= MIN_BALL_MM
                    else "The body is too thin here for any ball joint with proper walls - try a fatter spot.")
            info["notes"].append(f"Warning: the wall around the socket is only {wall:.1f} mm at its thinnest "
                                 f"(it should be at least {MIN_WALL_MM} mm). {hint}")
        if ball_d < MIN_BALL_MM:
            info["notes"].append(f"Warning: a {ball_d:g} mm ball is under the {MIN_BALL_MM:g} mm minimum and may be too weak.")
        if dims["swing"] < params["swing"] - 0.01:
            info["notes"].append(f"The joint can only bend {dims['swing']:.0f} degrees each way (the neck meets the mouth edge), "
                                 f"not the {params['swing']:g} asked for.")
        if crumbs:
            info["notes"].append("A few tiny crumbs left by the cut were thrown away.")

        shapes[j.get("_shape_id", j["id"])] = joint
        if j.get("_shape_id"):
            info["shape_id"] = j["_shape_id"]
        side = min((frame(axis)[:, 0], frame(axis)[:, 1]), key=lambda v: abs(float(v[2])))     # (sideways: a pointed roof is above)
        info["_probe"] = (socket_centre, socket_centre + side * (dims["socket_d"] / 2 + min(0.6, dims.get("cup_wall", 1.2) / 2)))
        info.update({
            "snap": snap, "squeeze": round(dims.get("squeeze", dims["captive_overlap"]), 2),
            "stretch": round(dims.get("stretch", 0.0), 1), "groove": bool(dims.get("moat", False)),
            "lip": round(100 * (1 - dims["mouth_d"] / dims["ball_d"]), 1),
            "ok": True, "at": [round(float(x), 2) for x in at], "axis": [round(float(x), 4) for x in axis],
            "centre": [round(float(x), 3) for x in socket_centre],      # the middle of the ball: the point the joint turns about
            "ball_d": round(ball_d, 2), "ball_auto": not j.get("d"), "clearance": round(float(clearance), 3),
            "socket_d": round(dims["socket_d"], 2), "mouth_d": round(dims["mouth_d"], 2), "neck_d": round(dims["neck_d"], 2),
            "gap": round(dims["gap"], 2), "swing": round(dims["swing"], 1), "wall": round(wall, 2),
            "body_width": round(narrowest, 1), "flip": bool(j.get("flip")), "pointed_roof": pointed,
            "socket_volume": round(socket_piece.volume() / 1000, 2), "ball_volume": round(ball_piece.volume() / 1000, 2),
        })
    # which finished piece carries each joint's socket, and which its ball
    for info in infos:
        probe = info.pop("_probe", None)
        if probe is None:
            continue
        ball = next((i for i, p in enumerate(pieces) if _holds(p, probe[0])), None)
        socket = next((i for i, p in enumerate(pieces) if i != ball and _holds(p, probe[1])), None)
        info["pieces"] = [socket, ball]
    return pieces, infos, shapes


def shoulder_hinge_spot(body, at, axis, solid=None):
    """A shoulder is a ball joint where the arm meets the body (it swings and spins) and, a little way down the arm, a
    hinge that lifts the arm out to the side. Given the ball joint's spot, find the hinge's: far enough down the arm for
    the ball's neck and the hinge's knuckles not to meet. The distance is measured through the arm itself (cut off at
    the ball, in a grid of little cubes), so an arm that turns a corner at the shoulder is followed round it.
    Returns (at, axis pointing down the arm) or raises ValueError in plain words."""
    from scipy import ndimage
    import trimesh
    at = np.asarray(at, dtype=float)
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    if axis @ (at - np.asarray(body.mesh.centroid, dtype=float)) < 0:
        axis = -axis                                         # down the arm, away from the body
    short = ValueError("The arm is too short below the shoulder for the hinge that lifts it out, so I put in the ball joint only.")
    dist, _ = slice_radii(body, at, axis)
    if not np.isfinite(dist).all():
        raise ValueError("I couldn't measure the arm at the shoulder, so I left out the hinge that lifts it.")
    narrowest = 2 * float(dist.min())
    ball = max(MIN_BALL_MM, round(0.5 * narrowest, 1))
    down = max(ball + ROOM_MM + 0.5, 0.45 * narrowest + 4.5)
    if solid is None:
        solid = repair.to_manifold(body.verts, body.faces)
    reach = float(dist.max()) * 1.15 + 1.5
    cut = manifold3d.Manifold.cylinder(0.8, reach, reach, 48).translate((0.0, 0.0, -0.4)).transform(np.column_stack([frame(axis), at]))
    arm = next((p for p in (solid - cut).decompose() if _holds(p, at + axis * 1.0)), None)
    if arm is None or arm.volume() > 0.5 * solid.volume():
        raise short
    v, f = repair.from_manifold(arm)
    pitch = max(0.5, narrowest / 14.0)
    grid = trimesh.voxel.creation.voxelize(trimesh.Trimesh(v, f, process=False), pitch).fill()
    filled = grid.matrix.astype(bool)
    pts = grid.points
    rel = pts - at
    off = np.linalg.norm(rel - np.outer(rel @ axis, axis), axis=1)
    seeds = pts[(np.abs(rel @ axis - 0.4) < 1.5 * pitch) & (off <= reach)]     # just the cut face, not elsewhere on its plane
    if not len(seeds):
        raise short
    front = np.zeros_like(filled)
    front[tuple(grid.points_to_indices(seeds).T)] = True
    front &= filled
    far = np.full(filled.shape, np.inf)
    far[front] = 0.0
    seen, step = front.copy(), 0
    while front.any() and step * pitch < down + 4.0:         # spread through the arm one little cube at a time
        step += 1
        front = ndimage.binary_dilation(front) & filled & ~seen
        far[front] = step * pitch
        seen |= front
    idx = grid.points_to_indices(pts)
    d_of = far[tuple(idx.T)]

    def band(lo_mm, hi_mm):
        sel = pts[(d_of >= lo_mm) & (d_of <= hi_mm)]
        return sel.mean(axis=0) if len(sel) >= 3 else None

    spot, ahead, behind = band(down - pitch, down + pitch), band(down + 1.5, down + 3.0), band(down - 3.0, down - 1.5)
    if spot is None or ahead is None or behind is None or not body.inside(spot):
        raise short
    along = ahead - behind
    along = along / np.linalg.norm(along)
    return spot, along


def _hinge_joint(j, info, body, pieces, usual, material):
    """Build one knee or elbow hinge (see hinge.py) into the piece it lands in. Fills in `info`."""
    from . import hinge
    at = np.asarray(j["at"], dtype=float)
    if not body.inside(at):
        info["notes"].append("This joint's position is not inside the model, so I skipped it. Delete it and click the model to place it again.")
        return
    if j.get("axis") is None:
        try:
            found = _locate_from_inside(body, at)
        except ValueError as e:
            info["notes"].append(str(e))
            return
        at, axis = found["at"], found["axis"]
    else:
        axis = np.asarray(j["axis"], dtype=float)
        axis = axis / np.linalg.norm(axis)
    clearance = usual if j.get("clearance") is None else float(j["clearance"])
    if j.get("clearance") is not None and clearance > usual + MAX_EXTRA_GAP + 1e-9:
        info["notes"].append(f"Warning: an air gap of {clearance:g} mm is more than {MAX_EXTRA_GAP:g} mm over your printer's "
                             f"number ({usual:g} mm). A bigger gap doesn't let a joint bend further - it only makes it weaker and floppier.")
    if material == "PETG":
        clearance += PETG_EXTRA
    which = next((i for i, p in enumerate(pieces) if _holds(p, at)), None)
    if which is None:
        info["notes"].append("This joint lands in a gap made by another joint. Move it further away.")
        return
    # the upper part keeps the outer knuckles and stays still: the side towards the middle of the model (the thigh above a
    # knee, the upper arm above an elbow, the shoulder above the hinge that lifts the arm out), unless the recipe says flip
    middle = np.asarray(body.mesh.centroid, dtype=float)
    toward = float(axis @ (middle - at))
    if abs(toward) > 0.5:
        if toward > 0:
            axis = -axis
    else:                                                # level with the middle: the bigger piece, like a ball joint's socket
        probe_cut = pieces[which] - manifold3d.Manifold.cube((400.0, 400.0, 0.6)).translate((-200.0, -200.0, -0.3)).transform(
            np.column_stack([frame(axis), at]))
        sides = probe_cut.decompose()
        ahead = next((p for p in sides if _holds(p, at + axis * 0.8)), None)
        behind = next((p for p in sides if _holds(p, at - axis * 0.8)), None)
        if ahead is not None and behind is not None and ahead is not behind and ahead.volume() > behind.volume():
            axis = -axis
    out = (at - middle) * np.array([1.0, 1.0, 0.0])           # away from the middle, level with the bed (a shoulder lifts that way)
    bend = hinge.DEFAULT_BEND if j.get("swing") is None else float(j["swing"])
    try:
        upper, lower, f, notes = hinge.build(pieces[which], body, at, axis, clearance, bend=bend, bends=j.get("bends") or "back",
                                             pin_d=j.get("d"), gap=float(j.get("gap") or 0.6), flip=bool(j.get("flip")), out=out)
    except ValueError as e:
        info["notes"].append(str(e))
        return
    if not (repair.manifold_ok(upper) and repair.manifold_ok(lower)):
        info["notes"].append("The hinge could not be built cleanly at this spot. Try a slightly different position.")
        return
    if (upper ^ lower).volume() > 1e-3:
        info["notes"].append("Warning: the knuckles touch somewhere - they may print fused.")
    chunks = [p for p in f["extra"] if p.volume() >= 2.0]
    if chunks:
        info["notes"].append(f"Warning: the cut also sliced off {len(chunks)} extra piece{'s' if len(chunks) != 1 else ''} "
                             "of the model nearby. Check the picture - you may want to move the joint.")
    pieces[which:which + 1] = [upper, lower] + chunks
    info["notes"] += notes
    if f["lost"] > 0.25 * upper.volume():
        info["notes"].append("Warning: a lot of the upper part was cut away to let it fold this far. A smaller bend keeps more of it.")
    info["_probe"] = (f["lower_point"], f["upper_point"])
    info.update({
        "snap": False, "squeeze": 0.0, "stretch": 0.0, "groove": False, "lip": 0.0,
        "ok": True, "at": [round(float(v), 2) for v in at], "axis": [round(float(v), 4) for v in f["z"]],
        "centre": [round(float(v), 3) for v in f["pin"]], "hinge": [round(float(v), 4) for v in f["x"]], "one_way": True,
        "bends": j.get("bends") or "back",
        "ball_d": round(2 * f["cone"], 2), "ball_auto": not j.get("d"), "clearance": round(float(clearance), 3), "air": round(f["clearance"], 3),
        "socket_d": round(2 * f["knuckle"], 2), "mouth_d": 0.0, "neck_d": round(f["mid"], 2),
        "gap": round(f["gap"], 2), "swing": round(f["bend"], 1), "wall": round(f["side"], 2),
        "body_width": round(min(f["across"], f["through"]), 1), "across": round(f["across"], 1), "through": round(f["through"], 1),
        "flip": bool(j.get("flip")), "pointed_roof": False, "pin_d": round(2 * f["cone"], 2), "knuckle_d": round(2 * f["knuckle"], 2),
        "middle_knuckle": round(f["mid"], 2), "outer_knuckle": round(f["side"], 2),
        "socket_volume": round(upper.volume() / 1000, 2), "ball_volume": round(lower.volume() / 1000, 2),
    })


def _flexi_joint(j, info, solid, body, pieces, centres, n, usual, material):
    """Build one flexi joint (see flexi.py) into the piece it lands in. Fills in `info`; leaves it not ok with a note
    saying why if it can't be built."""
    from . import flexi
    at = np.asarray(j["at"], dtype=float)
    if not body.inside(at):
        info["notes"].append("This joint's position is not inside the model, so I skipped it. Delete it and click the model to place it again.")
        return
    if j.get("axis") is None:
        try:
            found = _locate_from_inside(body, at)
        except ValueError as e:
            info["notes"].append(str(e))
            return
        at, axis = found["at"], found["axis"]
    else:
        axis = np.asarray(j["axis"], dtype=float)
        axis = axis / np.linalg.norm(axis)
    clearance = j.get("clearance")
    if clearance is None:
        clearance = usual
    elif clearance > usual + MAX_EXTRA_GAP + 1e-9:
        info["notes"].append(f"Warning: an air gap of {clearance:g} mm is more than {MAX_EXTRA_GAP:g} mm over your printer's "
                             f"number ({usual:g} mm). A bigger gap doesn't let a joint bend further - it only makes it weaker and floppier.")
    if material == "PETG":
        clearance += PETG_EXTRA
    which = next((i for i, p in enumerate(pieces) if _holds(p, at)), None)
    if which is None:
        info["notes"].append("This joint lands in a gap made by another joint. Move it further away.")
        return
    swing = flexi.DEFAULT_SWING if j.get("swing") is None else float(j["swing"])
    try:
        closed = j.get("belly") == "closed"
        back, front, f, notes = flexi.build(pieces[which], body, at, axis, clearance, gap=float(j.get("gap") or 0.8), swing=swing,
                                            pin_d=j.get("d"), bed=float(solid.bounding_box()[2]), flip=bool(j.get("flip")),
                                            floor=flexi.FLOOR_MM if closed else 0.0)
    except ValueError as e:
        info["notes"].append(str(e))
        return
    if not (repair.manifold_ok(back) and repair.manifold_ok(front)):
        info["notes"].append("The joint could not be built cleanly at this spot. Try a slightly different position.")
        return
    if (back ^ front).volume() > 1e-3:
        info["notes"].append("Warning: the tongue touches the hood somewhere - they may print fused.")
    chunks = [p for p in f["extra"] if p.volume() >= 2.0]
    if chunks:
        info["notes"].append(f"Warning: the cut also sliced off {len(chunks)} extra piece{'s' if len(chunks) != 1 else ''} "
                             "of the model nearby. Check the picture - you may want to move the joint.")
    pieces[which:which + 1] = [back, front] + chunks
    info["notes"] += notes
    if f["open_sides"]:
        info["notes"].append("Warning: the body is too narrow here for the hood to keep its side walls, so it is open at the sides "
                             "and its roof may droop while printing. A wider spot is better.")
    elif f["swing"] < swing - 0.5:
        info["notes"].append(f"It bends {f['swing']:.0f} degrees each way here, not {swing:g}: the hood's side walls need the room "
                             "in this narrow body.")
    others = [float(np.linalg.norm(c - centres[n - 1])) for i, c in enumerate(centres) if i != n - 1]
    need = f["hood_r"] + f["eye_r"] + f["gap"] + 1.5
    if others and min(others) < need:
        info["notes"].append(f"Warning: the next joint is only {min(others):.0f} mm away; a flexi joint this size needs about "
                             f"{need:.0f} mm of body. Use fewer joints or move one.")
    if f["roof"] < flexi.ROOF_MM + 0.4:
        info["notes"].append(f"The hood's roof is only {f['roof']:.1f} mm thick here.")
    info["_probe"] = (f["tongue_point"], f["pin_point"])
    axis = f["axis"]
    info.update({
        "snap": False, "squeeze": 0.0, "stretch": 0.0, "groove": False, "lip": 0.0,
        "ok": True, "at": [round(float(x), 2) for x in at], "axis": [round(float(x), 4) for x in axis],
        "centre": [round(float(x), 3) for x in f["centre"]], "hinge": [0.0, 0.0, 1.0],
        "ball_d": round(2 * f["pin_r"], 2), "ball_auto": not j.get("d"), "clearance": round(float(clearance), 3),
        "socket_d": round(2 * (f["eye_r"] + f["clearance"]), 2), "mouth_d": round(2 * f["neck"], 2), "neck_d": round(2 * f["neck"], 2),
        "gap": round(f["gap"], 2), "swing": round(f["swing"], 1), "wall": round(max(0.0, f["side_wall"]), 2),
        "body_width": round(f["width"], 1), "body_height": round(f["height"], 1), "flip": bool(j.get("flip")), "pointed_roof": False,
        "pin_d": round(2 * f["pin_r"], 2), "tongue": round(f["tongue"], 2), "roof": round(float(f["roof"]), 2),
        "roof_span": round(f["roof_span"], 1), "hood_r": round(f["hood_r"], 2), "air": round(f["clearance"], 3),
        "belly": "closed" if f.get("floor") else "open",
        "socket_volume": round(back.volume() / 1000, 2), "ball_volume": round(front.volume() / 1000, 2),
    })


def _pointed_roof(body, centre, axis, dims, piece=None):
    """For a captive ball joint lying on its side: a cone over the socket's round hollow, so its roof rises at 45 degrees
    to a point (a teardrop) instead of curving over flat, which sags onto the ball while printing and can fuse it (the
    tutorials point the roof, or stand the joint up). The cone stays behind the mouth, so the lip that keeps the ball in
    is untouched, and below the body's skin by a proper wall; where there isn't room it is cut lower or left off.
    Returns the extra hollow, or None."""
    axis = np.asarray(axis, dtype=float)
    up = np.array([0.0, 0.0, 1.0])
    if abs(float(axis @ up)) > 0.87:                         # standing up (within 30 degrees): its roof is the socket's own end
        return None
    r = dims["socket_d"] / 2
    reach = float(body.reach(np.asarray(centre, dtype=float)[None], up[None])[0])
    top = min(r * math.sqrt(2.0), reach - MIN_WALL_MM)       # where the point would be, or as high as the wall allows
    base = r / math.sqrt(2.0)                                # the cone touches the ball's hollow at 45 degrees
    if not np.isfinite(top) or top < base + 0.4:
        return None
    cone = manifold3d.Manifold.cylinder(r * math.sqrt(2.0) - base, base, 0.0, 48).translate((0.0, 0.0, base))
    cone = cone.trim_by_plane((0.0, 0.0, -1.0), -top)        # cut lower where the wall above would be too thin
    cone = cone.translate(tuple(float(v) for v in centre))
    keep = dims["depth"] - 0.6                               # how far towards the mouth it may reach (the lip is past that)
    cone = cone.trim_by_plane(tuple(float(v) for v in -axis), -(float(axis @ np.asarray(centre)) + keep))
    if cone.is_empty() or cone.volume() < 0.5:
        return None
    if piece is not None and (cone - piece).volume() > 0.05:
        return None                                           # it would break through the skin: leave the roof round
    return cone


def _expand_belts(body, joints):
    """A belt joint is built as two ball joints, at the top and bottom edges of the belt, whose sockets are in the chest
    and the hips: the belt becomes its own short piece carrying both balls. Both keep the belt's id (so its card and its
    recipe line still work), with "belt": "top" or "bottom"."""
    from . import morejoints
    out = []
    for j in joints:
        if j.get("type") != "belt":
            out.append(j)
            continue
        at = np.asarray(j["at"], dtype=float)
        try:
            if j.get("axis") is None:
                found = _locate_from_inside(body, at)
                at, axis = found["at"], found["axis"]
                # the belt itself fools the smallest-slice search (a wide band tips it): a figure stands up or lies down,
                # so the cut goes square to the nearest of up, front-to-back or side-to-side
                main = int(np.argmax(np.abs(axis)))
                if abs(axis[main]) > math.cos(math.radians(40.0)):
                    axis = np.eye(3)[main]
            else:
                axis = np.asarray(j["axis"], dtype=float)
                axis = axis / np.linalg.norm(axis)
            dist, _ = slice_radii(body, at, axis)
            if not np.isfinite(dist).all():
                raise ValueError("I couldn't measure the body at this joint, so I skipped it.")
            b, t, found_it = morejoints.belt_band(body, at, axis, 2 * float(np.median(dist)))
        except ValueError as e:
            out.append({**j, "_fail": str(e)})
            continue
        note = (f"I found the belt: a band {t - b:.0f} mm tall." if found_it else
                f"I didn't find a belt edge here, so I made a band {t - b:.0f} mm tall round the click. Move it onto the belt if there is one.")
        if not j.get("_snap") and abs(float(axis[2])) > 0.7:
            note += (" The figure stands up, so the belt's cuts are level and, printed in one go, the part above each one would sag. "
                     "For a standing figure choose 'Snap-together parts' under How it prints.")
        for edge, off, beyond in (("top", t, t + 6.0), ("bottom", b, b - 6.0)):
            out.append({**j, "type": "belt", "belt": edge, "at": [float(x) for x in at + axis * off], "axis": [float(x) for x in axis],
                        "_socket_at": [float(x) for x in at + axis * beyond], "_shape_id": f"{j['id']}_{edge}",
                        "_belt_note": note if edge == "top" else None})
    return out


def _one_piece_joint(j, info, solid, body, pieces, usual, material):
    """A spring (a springy zig-zag middle) or a bobble head (a head on a thin post). Both stay one piece."""
    from . import morejoints
    at = np.asarray(j["at"], dtype=float)
    if not body.inside(at):
        info["notes"].append("This joint's position is not inside the model, so I skipped it. Delete it and click the model to place it again.")
        return
    try:
        if j.get("axis") is None:
            found = _locate_from_inside(body, at)
            at, axis = found["at"], found["axis"]
        else:
            axis = np.asarray(j["axis"], dtype=float)
            axis = axis / np.linalg.norm(axis)
    except ValueError as e:
        info["notes"].append(str(e))
        return
    clearance = usual if j.get("clearance") is None else float(j["clearance"])
    if material == "PETG":
        clearance += PETG_EXTRA
    which = next((i for i, p in enumerate(pieces) if _holds(p, at)), None)
    if which is None:
        info["notes"].append("This joint lands in a gap made by another joint. Move it further away.")
        return
    try:
        if j["type"] == "spring":
            out, f, notes = morejoints.spring(pieces[which], body, at, axis, clearance, beam=j.get("d"),
                                              bed=float(solid.bounding_box()[2]))
        else:
            out, f, notes = morejoints.bobble(pieces[which], body, at, axis, clearance, gap=j.get("gap"), post_d=j.get("d"),
                                              flip=bool(j.get("flip")))
    except ValueError as e:
        info["notes"].append(str(e))
        return
    if not repair.manifold_ok(out):
        info["notes"].append("The joint could not be built cleanly at this spot. Try a slightly different position.")
        return
    pieces[which] = out
    info["notes"] += notes
    a = f["axis"]
    info.update({"ok": True, "snap": False, "at": [round(float(x), 2) for x in at], "axis": [round(float(x), 4) for x in a],
                 "centre": [round(float(x), 3) for x in f["centre"]], "clearance": round(float(clearance), 3),
                 "ball_auto": not j.get("d"), "flip": bool(j.get("flip")), "pointed_roof": False, "lip": 0.0,
                 "squeeze": 0.0, "stretch": 0.0, "groove": False, "swing": 0.0, "gap": 0.0, "wall": 0.0,
                 "ball_d": 0.0, "socket_d": 0.0, "mouth_d": 0.0, "neck_d": 0.0})
    if j["type"] == "spring":
        info.update({"slots": f["slots"], "beam": round(f["beam"], 2), "slot": round(f["slot"], 2), "span": round(f["span"], 1),
                     "body_width": round(f["width"], 1), "body_height": round(f["height"], 1), "swing": round(f["bend"], 0),
                     "ball_d": round(f["beam"], 2), "air": round(f["slot"], 2)})
    else:
        info.update({"post_d": round(f["post_d"], 2), "post_len": round(f["post_len"], 1), "gap": round(f["gap"], 2),
                     "swing": round(f["wobble"], 0), "body_width": round(f["width"], 1), "ball_d": round(f["post_d"], 2),
                     "air": round(f["gap"], 2)})


TOUCH_SHARE = 0.6        # the touch test: parts closer than this share of the joint's air gap may print fused
TOUCH_SAMPLES = 2500


def touch_test(pieces, infos):
    """The "touch test" (from the training videos: make one half see-through and look for grey where parts touch): round
    each print-in-place joint, find spots where its two moving parts come closer than most of the joint's air gap, so they
    could print fused. Adds "touch" (up to 40 points, mm) and a plain warning to each joint that has any."""
    import trimesh
    meshes = {}

    def mesh(i):
        if i not in meshes:
            v, f = repair.from_manifold(pieces[i])
            meshes[i] = trimesh.Trimesh(v, f, process=False)
        return meshes[i]
    for info in infos:
        a, b = info.get("pieces") or (None, None)
        if not info.get("ok") or info.get("snap") or a is None or b is None:
            continue
        air = float(info.get("air") or info.get("clearance") or 0.15)
        near_mm = max(0.08, TOUCH_SHARE * air)
        centre = np.asarray(info.get("centre") or info.get("at"), dtype=float)
        reach = max(6.0, 0.75 * float(info.get("body_width") or 10.0) + 4.0)
        ma = mesh(a)
        keep = np.linalg.norm(ma.triangles_center - centre, axis=1) < reach
        if not keep.any():
            continue
        if pieces[a].min_gap(pieces[b], near_mm + 0.01) >= near_mm:
            continue                                          # the exact nearest distance is fine: nothing to show
        crop = ma.submesh([np.nonzero(keep)[0]], append=True)
        pts, _ = trimesh.sample.sample_surface(crop, TOUCH_SAMPLES, seed=1)
        mb = mesh(b)
        tri = mb.triangles[np.linalg.norm(mb.triangles_center - centre, axis=1) < reach + 2.0]
        if not len(tri):
            continue
        from scipy.spatial import cKDTree
        k = min(8, len(tri))
        _, near = cKDTree(tri.mean(axis=1)).query(pts, k=k)  # the few closest triangles of the other part, then exact distances
        near = near.reshape(len(pts), k)
        best = np.full(len(pts), np.inf)
        for c in range(k):
            q = trimesh.triangles.closest_point(tri[near[:, c]], pts)
            best = np.minimum(best, np.linalg.norm(q - pts, axis=1))
        close = pts[best < near_mm]
        if len(close):
            info["touch"] = [[round(float(x), 2) for x in p] for p in close[:: max(1, len(close) // 40)][:40]]
            info["notes"].append(f"Warning: the touch test found spots where the two parts are closer than {near_mm:.2f} mm "
                                 "(red dots in the picture). They may print fused there: a bigger air gap or moving the joint helps.")


def parts(pieces, infos):
    """Sort the pieces into the parts that get printed. Pieces held together by a captive (print-in-place)
    joint are one part; a snap joint is where two parts are pushed together after printing.
    Returns a list of parts, each a list of piece numbers, and adds "parts": [socket part, ball part] to every joint."""
    boss = list(range(len(pieces)))

    def find(i):
        while boss[i] != i:
            boss[i] = boss[boss[i]]
            i = boss[i]
        return i

    for info in infos:
        a, b = info.get("pieces") or (None, None)
        if info["ok"] and not info.get("snap") and a is not None and b is not None:
            boss[find(a)] = find(b)
    roots = sorted({find(i) for i in range(len(pieces))})

    def middle(root):
        boxes = np.array([pieces[i].bounding_box() for i in range(len(pieces)) if find(i) == root])
        return tuple(np.round((boxes[:, :3].min(axis=0) + boxes[:, 3:].max(axis=0)) / 2, 1)[[1, 0, 2]])   # front to back first

    roots.sort(key=middle)
    number = {root: n for n, root in enumerate(roots)}
    out = [[i for i in range(len(pieces)) if find(i) == root] for root in roots]
    for info in infos:
        a, b = info.get("pieces") or (None, None)
        info["parts"] = [number[find(a)] if a is not None else None, number[find(b)] if b is not None else None]
    return out


def _locate_from_inside(body: Body, at):
    """Like locate(), but starting from a point already inside the body (a hand-written recipe with no axis)."""
    dirs = _sphere_dirs(60)
    dist = body.reach(np.repeat(at[None], len(dirs), axis=0), dirs)
    i = int(np.argmin(dist))
    return locate(body, at + dirs[i] * dist[i], normal=dirs[i])


def merged(pieces):
    """All pieces as one mesh, with a number per point saying which piece it belongs to (for colouring)."""
    vs, fs, owner, base = [], [], [], 0
    for i, p in enumerate(pieces):
        v, f = repair.from_manifold(p)
        vs.append(v)
        fs.append(f + base)
        owner.append(np.full(len(v), i, dtype=np.uint8))
        base += len(v)
    return np.vstack(vs), np.vstack(fs), np.concatenate(owner)


def best_spot(solid, verts, faces, found, calibration, material="PLA", joint_type="ball", progress=lambda m: None, steps=(0, 2, -2, 4, -4, 6, -6, 8, -8)):
    """A guided joint ("make the head turn"): try the clicked spot and a few spots either side of it along the cut,
    and keep the closest one that builds cleanly. Beginners can't be expected to find the one spot where a floppy ear
    or a chin doesn't hold the head on. Returns (at, axis, words): words say what was moved, or None if the click was fine."""
    body = Body(verts, faces)
    at0, axis0 = np.asarray(found["at"], dtype=float), np.asarray(found["axis"], dtype=float)
    best = None
    for n, k in enumerate(steps, 1):
        progress(f"Finding the best spot for the joint ({n} of {len(steps)})…")
        start = at0 + axis0 * k
        if not body.inside(start):
            continue
        try:
            spot = found if k == 0 else _locate_from_inside(body, start)
        except ValueError:
            continue
        j = {"id": "try", "type": joint_type, "at": list(map(float, spot["at"])), "axis": list(map(float, spot["axis"])),
             "d": None, "clearance": None, "gap": None, "swing": None, "flip": False}
        try:
            _, infos, _ = apply(solid, verts, faces, [j], calibration, material)
        except Exception:                                   # noqa: BLE001 - a spot that can't be built is just skipped
            continue
        info = infos[0]
        if not info["ok"]:
            continue
        warnings = sum(1 for t in info["notes"] if t.startswith("Warning"))
        score = (warnings, abs(k))
        if best is None or score < best[0]:
            best = (score, spot, k)
        if warnings == 0:
            break                                           # the nearest clean spot: no need to look further
    if best is None:
        return None, None, None
    (_, k0), spot, k = best[0], best[1], best[2]
    words = None
    if k != 0:
        words = f"The spot you clicked wouldn't split cleanly, so I moved the joint {abs(k):g} mm along to where it does."
    return np.asarray(spot["at"]), np.asarray(spot["axis"]), words
