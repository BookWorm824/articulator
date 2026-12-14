"""Cookie roller (Reel 42, the owner's ask, 5 December 2026): a rolling pin with the pictures you choose sunk into it, so
one roll over the dough leaves the pictures raised on every cookie, and plain cutters to match.

  roller    a tube with up to four pictures (or your own drawing) in rows all round it, every other row moved along half a
            step, the repeat worked out so it meets itself round the roller with no seam. The pictures are mirrored, so
            the cookies read the right way round. Sunk 1.5 mm with 45 degree sides, so the dough lets go and it prints
            standing on its end with no supports.
  rings     push-on rings for the plain ends that hold the roller a set height off the table, so the dough comes out the
            same thickness everywhere (4, 6, 8 or 10 mm, or all four). They hold by your printer's push fit.
  handles   optional: the dough kit's snap-on handles that spin.
  cutters   plain cutters to match (a fluted round, a heart, a star, a soft square), and one in the shape of each picture.

The design brief (ChatGPT's art direction) is in research/cookie-roller-art-direction.md.
"""
from __future__ import annotations

import math

import manifold3d
import numpy as np
from scipy import ndimage

from . import makers
from .makers import CHECK, CHOICE, CS, MM, F, Made, when

M = manifold3d.Manifold
ROUND = manifold3d.JoinType.Round
GROUP = "Pictures and photos"

PITCH = 0.2            # the pattern is worked out on a grid this fine (mm)
BORE = 14.0            # the hole through the roller: the dough kit's handles snap into it
RING_W = 10.0          # how wide each thickness ring is (mm)
CHAMFER = 1.0          # the 45 degree edge round each end of the roller (rings slide on over it)
SLOTS = {"roller": 1, "rings": 2, "cutters": 3, "handles": 4, "dough": 8}

PICS = {"tree": "Christmas tree", "gingerbread": "Gingerbread person", "snowflake": "Snowflake", "star": "Star",
        "heart": "Heart", "present": "Present", "snowman": "Snowman", "bauble": "Bauble", "stocking": "Stocking",
        "mitten": "Mitten", "bell": "Bell", "reindeer": "Reindeer", "angel": "Angel", "santa_hat": "Santa hat",
        "house": "House", "flower": "Flower", "leaf": "Leaf", "butterfly": "Butterfly", "sun": "Sun", "moon": "Moon",
        "rainbow": "Rainbow", "balloon": "Balloon", "cat": "Cat", "paw": "Paw", "bow": "Bow", "crown": "Crown",
        "note": "Music note"}
RINGS = {"none": "No rings", "4": "4 mm (thin, crisp cookies)", "6": "6 mm (the usual)", "8": "8 mm (thick, soft cookies)",
         "10": "10 mm", "all": "A set of all four (4, 6, 8 and 10 mm)"}


# ----------------------------------------------------------------------------
# The pictures
# ----------------------------------------------------------------------------
def motif(kind, size):
    """A picture as one flat shape, `size` mm on its longest side, centred, its top at +y."""
    from . import gifts, relief
    if kind in makers.PICTURES and kind not in ("none", "snowflake"):     # (the ornament's snowflake is bolder: it reads in dough)
        cs = makers.picture(kind, 1.0)
    elif kind in relief.PIECES:
        cs = relief.PIECES[kind]()
    elif kind in gifts.SHAPES:                                   # (an ornament's outline, without its hanging hole)
        cs = gifts.shape_of(kind, 10.0)[0]
        outer = [p for p in cs.to_polygons() if _signed_area(p) > 0]
        cs = CS.batch_boolean([CS([p]) for p in outer], manifold3d.OpType.Add) if outer else cs
    else:
        cs = CS.circle(0.5, 64)
    cs = makers.centred(cs)
    k = size / max(max(makers.size_of(cs)), 1e-6)
    cs = cs.scale((k, k))
    # thin arms (a snowflake's) are thickened to about 3 mm, so they sink deep enough to show in dough
    per = sum(float(np.sum(np.hypot(*(np.roll(np.asarray(p), -1, 0) - np.asarray(p)).T))) for p in cs.to_polygons())
    width = 2 * cs.area() / max(per, 1e-6)
    if width < 3.2:
        cs = cs.offset(min(0.8, (3.2 - width) / 2), ROUND, circular_segments=24)
    return cs


def _signed_area(p):
    p = np.asarray(p)
    return 0.5 * float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))


def _drawing(s, folder, made, size):
    """Your own drawing as (outline, lines), or None."""
    from . import cutters
    from .pictures import picture_file
    path = picture_file(s, folder, made)
    try:
        d = cutters.read_drawing(path, size, 1.2, True)
    except ValueError as e:
        made.warnings.append(str(e))
        return None
    if d["outline"].is_empty():
        made.warnings.append("I couldn't find an outline in your drawing.")
        return None
    return d["outline"], d["lines"] ^ d["outline"].offset(-0.6, ROUND)


def layout(D, L, pic_mm, count, band, brick=True):
    """How the pictures go round a roller D mm across with L mm between its plain ends... worked out so the repeat meets
    itself: returns (around: how many pictures round it, the step round it, the step along it, rows, picture size)."""
    C = math.pi * D
    gap = max(4.0, 0.18 * pic_mm)
    best = None
    for n in range(2, 40):
        tile = C / n
        size = min(pic_mm, tile - gap)
        if size < 6:
            break
        score = abs(math.log(tile / (pic_mm + gap))) + (0 if n % count == 0 else 0.35)   # (a whole number of each picture round it: no seam)
        if best is None or score < best[0]:
            best = (score, n, tile, size)
    _, n, tile, size = best
    step_v = size + gap * (0.6 if brick else 1.0)                  # (rows moved along half a step can sit a little closer)
    rows = max(0, int((L - 2 * band + gap * 0.6) // step_v))
    return n, tile, step_v, rows, size


def depth_map(D, rows, n, tile, step_v, size, kinds, depth, brick=True, own=None):
    """The pattern flat, as the dough will show it (not mirrored): how far each spot is sunk (mm), on a grid PITCH apart
    whose columns go round the roller (u) and rows along it (v). Each picture's top points round the roller. Its sides
    slope at 45 degrees, so it lets go of the dough and prints standing up. Returns (depths, u pitch, v pitch)."""
    C = math.pi * D
    nu = max(8, int(round(C / PITCH)))
    pu = C / nu
    PL = rows * step_v
    nv = max(4, int(round(PL / PITCH)))
    pv = PL / nv
    inside = np.zeros((nv, nu), dtype=bool)
    lines = np.zeros((nv, nu), dtype=bool)
    stamps = {}
    win_u, win_v = int(math.ceil(tile / pu)) + 4, int(math.ceil(step_v / pv)) + 4
    xs = (np.arange(win_u) - win_u / 2 + 0.5) * pu
    ys = (np.arange(win_v) - win_v / 2 + 0.5) * pv
    for kind in set(kinds):
        if kind == "own" and own is not None:                    # (the drawing's lines moved and sized with its outline)
            b0 = own[0].bounds()
            k = size / max(max(makers.size_of(own[0])), 1e-6)
            outline, inner = [cs.translate((-(b0[0] + b0[2]) / 2, -(b0[1] + b0[3]) / 2)).scale((k, k)) for cs in own]
        else:
            outline, inner = motif(kind, size), CS()
        turn = lambda cs: cs.rotate(-90.0)                       # noqa: E731  (the picture's top points round the roller)
        stamps[kind] = (makers._raster(turn(outline), xs, ys), makers._raster(turn(inner), xs, ys) if not inner.is_empty() else None)
    count = len(kinds)
    for j in range(rows):
        vc = (j + 0.5) * step_v
        shift = (j % 2) * tile / 2 if brick else 0.0
        for i in range(n):
            kind = kinds[(i + j) % count]
            fill, inner = stamps[kind]
            uc = (i + 0.5) * tile + shift
            iu = (np.arange(win_u) + int(round(uc / pu - win_u / 2))) % nu
            iv = np.arange(win_v) + int(round(vc / pv - win_v / 2))
            ok = (iv >= 0) & (iv < nv)
            sub = np.ix_(iv[ok], iu)
            inside[sub] |= fill[ok]
            if inner is not None:
                lines[sub] |= inner[ok]
    solid = inside & ~lines
    pad = int(math.ceil(depth / min(pu, pv))) + 3
    big = np.pad(solid, ((pad, pad), (pad, pad)), mode="wrap")   # (round the roller it wraps; along it, the ends are plain anyway)
    big[:pad, :] = False
    big[-pad:, :] = False
    dist = ndimage.distance_transform_edt(big, sampling=(pv, pu))[pad:-pad, pad:-pad]
    dep = np.minimum(depth, dist)                                # 45 degree sides, then flat at the full depth
    dep = ndimage.gaussian_filter(dep, 0.6, mode="wrap")
    return dep, pu, pv


# ----------------------------------------------------------------------------
# The roller, the rings
# ----------------------------------------------------------------------------
def tube(D, L, v0, dep, pu, pv, per_mm=3.0):
    """The roller standing on its end, solid round a bore: its outside sunk by `dep` (mirrored, as the roller must be to
    print the dough the right way round) between v0 and v0 + the pattern's length, plain bands at the ends with a 45
    degree edge."""
    r = D / 2
    nv_p, nu_p = dep.shape
    PL = nv_p * pv
    n_u = max(96, int(math.pi * D * per_mm))
    a = np.linspace(0, 2 * math.pi, n_u, endpoint=False)
    u = a * r
    vs = [0.0, CHAMFER]
    if v0 - 0.5 > CHAMFER + 0.5:
        vs.append(v0 - 0.5)
    vs += list(np.linspace(v0, v0 + PL, max(2, int(PL * per_mm)) + 1))
    if v0 + PL + 0.5 < L - CHAMFER - 0.5:
        vs.append(v0 + PL + 0.5)
    vs += [L - CHAMFER, L]
    vs = np.array(sorted(set(round(v, 4) for v in vs)))
    R = np.full((len(vs), n_u), r)
    sel = (vs >= v0) & (vs <= v0 + PL)
    if sel.any():
        vl = PL - (vs[sel] - v0)                                    # (mirrored along the roller: the dough is the mirror image)
        UU, VV = np.meshgrid(u / pu - 0.5, vl / pv - 0.5)
        R[sel] = r - ndimage.map_coordinates(dep, [VV.ravel(), UU.ravel()], order=1, mode="grid-wrap").reshape(UU.shape)
    R[0, :] = R[-1, :] = r - CHAMFER
    verts = np.stack([R * np.cos(a)[None, :], R * np.sin(a)[None, :], np.broadcast_to(vs[:, None], R.shape)], axis=-1).reshape(-1, 3)
    nvv = len(vs)
    bot, top = len(verts), len(verts) + 1
    verts = np.vstack([verts, [[0, 0, 0], [0, 0, L]]])
    faces = []
    k = np.arange(nvv - 1)[:, None]
    i = np.arange(n_u)[None, :]
    j = (i + 1) % n_u
    a0, a1, b0, b1 = k * n_u + i, k * n_u + j, (k + 1) * n_u + i, (k + 1) * n_u + j
    faces = np.concatenate([np.stack([a0, a1, b1], -1).reshape(-1, 3), np.stack([a0, b1, b0], -1).reshape(-1, 3)])
    i, j = np.arange(n_u), (np.arange(n_u) + 1) % n_u
    t = (nvv - 1) * n_u
    caps = np.concatenate([np.stack([np.full(n_u, bot), j, i], -1), np.stack([np.full(n_u, top), t + i, t + j], -1)])
    mesh = manifold3d.Mesh(vert_properties=np.asarray(verts, dtype=np.float32), tri_verts=np.asarray(np.vstack([faces, caps]), dtype=np.uint32))
    solid = M(mesh)
    if solid.is_empty():
        raise ValueError("the roller couldn't be made")
    bore = M.cylinder(L + 2, BORE / 2, BORE / 2, 64).translate((0, 0, -1))
    mouth = M.cylinder(1.2, BORE / 2 + 1.0, BORE / 2, 64)
    return solid - bore - mouth.translate((0, 0, -0.01)) - mouth.mirror((0, 0, 1)).translate((0, 0, L + 0.01))


def handle_grooves(roller, L):
    """The grooves inside each end where the dough kit's snap-on handles click in."""
    from . import dough_kit
    r0, r1 = BORE / 2, BORE / 2 + 0.9
    groove = M.cylinder(0.9, r0, r1, 48) + M.cylinder(2.4, r1, r1, 48).translate((0, 0, 0.9)) + M.cylinder(0.9, r1, r0, 48).translate((0, 0, 3.3))
    for z in (dough_kit.BARB_IN - 2.1, L - dough_kit.BARB_IN - 2.1):
        roller = roller - groove.translate((0, 0, z))
    return roller


def ring(D, thick, fit, w=RING_W):
    """A thickness ring lying flat: it pushes onto the roller's plain end (your push fit) and stands `thick` mm proud of
    the roller, so the roller rides on the rings and the dough comes out that thick. Its outside is a plain round (it
    rolls on the table) with a soft top edge and a 45 degree bottom edge; the hole has an easy start on both sides."""
    ri, ro = D / 2 + fit, D / 2 + thick
    c, e = 0.8, 0.5
    prof = [(ri + e, 0.0), (ro - c, 0.0), (ro, c)]
    for t in np.linspace(0, math.pi / 2, 7)[1:]:                  # (the top edge rounded over)
        prof.append((ro - c + c * math.cos(t), w - c + c * math.sin(t)))
    prof += [(ri + e, w), (ri, w - e), (ri, e)]
    return M.revolve(CS([prof]), 128)


# ----------------------------------------------------------------------------
# The cutters
# ----------------------------------------------------------------------------
def cutter_outline(kind, size):
    from . import dough_kit, gifts
    if kind == "round":
        return dough_kit.scallop_circle(size, 16, 0.07)
    if kind == "heart":
        cs = gifts.shape_of("heart", size)[0]
    elif kind == "star":
        cs = makers.star(size, size, 5, 0.5).offset(-1.2, ROUND).offset(1.2, ROUND)    # (soft points: dough lets go)
    elif kind == "square":
        cs = makers.rounded_rect(size * 0.88, size * 0.88, size * 0.16)
    else:
        cs = motif(kind, size).offset(-1.5, ROUND).offset(1.5, ROUND)
    cs = makers.centred(cs)
    k = size / max(max(makers.size_of(cs)), 1e-6)
    cs = cs.scale((k, k))
    return CS.compose([CS([max(cs.to_polygons(), key=lambda q: abs(CS([q]).area()))])])     # (one outline, no holes)


def make_cutter(outline, thick):
    from . import cutters
    m = cutters.MATERIALS["cookies"]
    s = {"thick": thick, "make": "cutter", "hole": False, "hole_mm": 3.0, "material": "cookies", "handle": False}
    back, standing, _, _ = cutters.one_cutter(s, m, outline, CS(), Made())
    return back + standing


# ----------------------------------------------------------------------------
# The tool
# ----------------------------------------------------------------------------
def cookie_roller(s, output, folder=None, bed=None):
    from . import calibrate, dough_kit, project
    made = Made()
    bed = tuple(bed) if bed else (256.0, 256.0, 256.0)
    tall = bed[2] if len(bed) > 2 else 256.0
    cal = calibrate.current()
    fit, axle = float(cal["fit"]), float(cal["axle"])
    D, L, depth = float(s["diameter"]), float(s["length"]), float(s["depth"])
    kinds = [s[k] for k in ("pic1", "pic2", "pic3", "pic4") if s[k] != "none"]
    own = None
    if s["own"]:
        own = _drawing(s, folder, made, float(s["pic_mm"]))
        if own is not None:
            kinds.append("own")
    if not kinds:
        kinds = ["heart"]
        made.warnings.append("Choose at least one picture (a heart is shown for now).")
    rings = [] if s["rings"] == "none" else ([4.0, 6.0, 8.0, 10.0] if s["rings"] == "all" else [float(s["rings"])])
    band = (RING_W + 2.0) if rings else 4.0
    n, tile, step_v, rows, size = layout(D, L, float(s["pic_mm"]), len(kinds), band, s["brick"])
    if rows < 1:
        made.warnings.append("The roller is too short for a row of pictures. Make it longer or the pictures smaller.")
        return made
    if size < float(s["pic_mm"]) - 1.5:
        made.notes.append(f"The pictures came out {size:.0f} mm (not {float(s['pic_mm']):g}) so a whole number fit round the roller.")
    if size < 14:
        made.warnings.append(f"The pictures are only {size:.0f} mm across, which won't read well in dough. Make the roller fatter "
                             "or choose fewer pictures.")
    dep, pu, pv = depth_map(D, rows, n, tile, step_v, size, kinds, depth, s["brick"], own)
    PL = dep.shape[0] * pv
    v0 = (L - PL) / 2
    rol = tube(D, L, v0, dep, pu, pv)
    if s["handles"]:
        rol = handle_grooves(rol, L)
    items, shown, called = [], [], {}
    items.append({"id": "Roller", "solids": [rol], "qty": 1, "colored": [(SLOTS["roller"], rol)]})

    # what it looks like: the roller lying on its rings behind a slab of dough it has rolled, cutters in front
    lift = (max(rings) if rings else 0.0)
    rz = D / 2 + (rings[1] if len(rings) > 1 else lift)
    ry = 40.0 + D / 2
    lying = rol.rotate((0, 90, 0)).rotate((180, 0, 0)).translate((-L / 2, ry, rz))
    shown.append((SLOTS["roller"], lying, "Roller"))
    for t in rings:
        rg = ring(D, t, fit)
        items.append({"id": f"Ring {t:g} mm", "solids": [rg], "qty": 2, "colored": [(SLOTS["rings"], rg)]})
    if rings:
        t = rings[1] if len(rings) > 1 else rings[0]
        rg = ring(D, t, fit)
        for side in (-1, 1):                                      # (shown on the ends, the roller riding on them)
            on = rg.rotate((0, 90 * side, 0)).translate((side * (L / 2 - 1.0), ry, rz))
            shown.append((SLOTS["rings"], on, "Ring"))
    if s["handles"]:
        hand = dough_kit.roller_handle(BORE, gap=axle)
        items.append({"id": "Roller handle", "solids": [hand], "qty": 2, "colored": [(SLOTS["handles"], hand)]})
        hb = hand.bounding_box()
        peg_in = hb[5] - 22.0
        for side in (-1, 1):
            h = hand.translate((0, 0, -peg_in)).rotate((0, -90 * side, 0))
            shown.append((SLOTS["handles"], h.translate((side * L / 2, ry, rz)), "Roller handle"))
    T = rings[1] if len(rings) > 1 else (rings[0] if rings else 6.0)
    slab = _dough(dep, pu, pv, PL, T, depth)
    if slab is not None:
        shown.append((SLOTS["dough"], slab, "rolled dough (not printed)"))
    cuts = [k for k in ("round", "heart", "star", "square") if s[f"cut_{k}"]]
    if s["cut_pictures"]:
        cuts += [k for k in kinds if k != "own"]
    cm = float(s["cutter_mm"])
    per_row = 4                                                   # (shown in rows of four in front of the dough)
    for c, k in enumerate(cuts):
        cut = make_cutter(cutter_outline(k, cm), T)
        name = f"Cutter ({PICS.get(k, k).lower() if k not in ('round', 'square') else {'round': 'fluted round', 'square': 'soft square'}[k]})"
        items.append({"id": name, "solids": [cut], "qty": 1, "colored": [(SLOTS["cutters"], cut)]})
        row, col = divmod(c, per_row)
        in_row = min(per_row, len(cuts) - row * per_row)
        x = (col - (in_row - 1) / 2) * (cm + 12)
        shown.append((SLOTS["cutters"], cut.translate((x, -math.pi * D - 30 - cm / 2 - row * (cm + 14), 0)), name))
    if s["own"] and own is not None and s["cut_pictures"]:
        cut = make_cutter(own[0].scale((cm / max(makers.size_of(own[0])),) * 2), T)
        items.append({"id": "Cutter (your drawing)", "solids": [cut], "qty": 1, "colored": [(SLOTS["cutters"], cut)]})

    plates = project.pack(items, (bed[0], bed[1], tall))
    made.plates = []
    for k, pl in enumerate(plates):
        objs = [{"name": c["name"], "parts": [(slot, sol, c["name"]) for slot, sol in c["colored"]]} for c in pl["colored"]]
        made.plates.append({"id": f"plate{k + 1}", "title": f"Plate {k + 1}", "objects": objs})
    made.solids = [part for pl in made.plates for o in pl["objects"] for part in o["parts"]]
    if len(made.plates) == 1:
        made.plates = None
    made.preview = shown
    made.view = 0.55
    if L > tall - 2:
        made.warnings.append(f"The roller is {L:g} mm long, taller than your printer can print ({tall:g} mm). Make it shorter.")
    if any(p.get("too_big") for p in plates):
        made.warnings.append(f"Something is bigger than your printer's {bed[0]:g} x {bed[1]:g} mm bed. Make it smaller.")

    made.notes.append(f"{n} pictures round the roller, {rows} rows, each picture about {size:.0f} mm, sunk {depth:g} mm. They're "
                      "mirrored on the roller so the cookies read the right way round.")
    made.notes.append("Print the roller standing on its end, no supports; 0.12-0.16 mm layers make the pictures crisper. "
                      + (f"{len(plates)} plates." if len(plates) > 1 else ""))
    if rings:
        made.notes.append("Push a ring onto each end of the roller (they hold by your push fit). The roller rides on the rings, so "
                          f"the dough comes out {', '.join(f'{t:g}' for t in rings)} mm thick, the same everywhere."
                          if len(rings) == 1 else "Push a pair of rings onto the ends for the thickness you want (4, 6, 8 or 10 mm): "
                          "the roller rides on them, so the dough comes out that thick everywhere.")
    if s["handles"]:
        made.notes.append(f"Push a handle into each end until it clicks; they spin ({axle:g} mm of gap, your wheels-and-axles number).")
    made.notes.append("For the crispest pictures: dough with no baking powder or soda, chilled for 30-60 minutes; flour the roller "
                      "well and roll once, firmly, without going back and forth; chill the cut cookies for 10-30 minutes before baking.")
    made.notes.append("Wash by hand in warm soapy water, not the dishwasher (PLA softens at about 55-60 C). Printed layer lines "
                      "can hold dough and germs: many bakers use PETG or roll through cling film, and replace worn pieces.")
    return made


def _dough(dep, pu, pv, PL, T, depth):
    """A slab of dough as it comes out from under the roller (for the picture only): one turn of the roller long, the
    pictures standing up from it, the right way round."""
    from . import dough_kit
    nv_p, nu_p = dep.shape
    C = nu_p * pu
    W = PL + 12.0
    outline = makers.rounded_rect(W, C, 8.0)
    outline = makers.centred(outline).translate((0.0, -C / 2 - 6.0))
    raised = depth * 0.85

    def h(X, Y):                                                  # x along the roller, y round it: a turn, not a mirror
        v = PL / 2 - X
        u = np.mod(Y + C + 6.0 + C / 2, C)
        out = ndimage.map_coordinates(dep, [np.ravel(v / pv - 0.5), np.ravel(u / pu - 0.5)], order=1, mode="nearest").reshape(np.shape(X))
        return np.where((v >= 0) & (v <= PL), out / max(depth, 1e-6) * raised, 0.0)
    try:
        return dough_kit.heightfield_plate(outline, T, h, pitch=0.4)
    except Exception:
        return None


def _join():
    makers.TEMPLATES["cookie_roller"] = {
        "title": "Cookie roller", "group": GROUP, "outputs": ["3d"], "build": cookie_roller, "needs_folder": True,
        "about": "A rolling pin with the pictures you choose sunk all round it: roll once over the dough and every cookie comes "
                 "out with the pictures raised. Push-on rings set the dough's thickness, and plain cutters match it. Prints with "
                 "no supports.",
        "fields": [CHOICE("pic1", "First picture", "tree", PICS),
                   CHOICE("pic2", "Second picture", "gingerbread", {"none": "None", **PICS}),
                   CHOICE("pic3", "Third picture", "snowflake", {"none": "None", **PICS}),
                   CHOICE("pic4", "Fourth picture", "none", {"none": "None", **PICS}),
                   CHECK("own", "Add my own drawing too", False),
                   when(F("picture", "My drawing (black lines on white)", "picture", "sample:bear"), own=[True]),
                   MM("pic_mm", "Picture size", 22, 16, 34),
                   CHECK("brick", "Move every other row along half a step (no lines of pictures)", True),
                   CHOICE("rings", "Thickness rings for the ends", "6", RINGS),
                   CHECK("handles", "Handles that spin (snap into the ends)", False),
                   CHECK("cut_round", "A fluted round cutter", True),
                   CHECK("cut_heart", "A heart cutter", True),
                   CHECK("cut_star", "A star cutter", False),
                   CHECK("cut_square", "A soft square cutter", False),
                   CHECK("cut_pictures", "A cutter shaped like each picture", False),
                   MM("cutter_mm", "Cutter size", 60, 35, 100),
                   MM("diameter", "Roller thickness (across)", 50, 36, 70),
                   MM("length", "Roller length", 150, 70, 240, step=5),
                   MM("depth", "How deep the pictures are sunk", 1.5, 1.0, 2.5, step=0.1)]}


_join()
