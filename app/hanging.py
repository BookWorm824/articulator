"""A well-made hanging bin body, shared by the pegboard and gridwall tools (review item E, weakest tools batch 2).

Rounded corners, a rolled lip, a 0.4 mm bottom chamfer, a front that drops low with sides sloping up to the back, a curved
finger scoop inside the front so small things slide out, slim ribs on the sides, and a label tab on the front in the
accent colour. Everything prints standing up as it hangs, with no supports (the label tab's underside slopes at 45 degrees).
"""
from __future__ import annotations

import math

import manifold3d

from . import makers
from .makers import CS

M = manifold3d.Manifold
ROUND = manifold3d.JoinType.Round


def _chamfered(plan, height, bottom=0.4):
    return M.hull(M.batch_boolean([plan.offset(-bottom, ROUND).extrude(0.01), plan.extrude(height - bottom).translate((0, 0, bottom))],
                                  manifold3d.OpType.Add))


def bin_body(W, D, H, wall=2.0, corner=8.0, front_pct=60.0, rake=25.0, floor=2.0, ribs=True):
    """The bin, centred left to right, its front at y = -D/2 and its back at y = +D/2, standing on z = 0.
    `front_pct`: how high the front is (% of the height); `rake`: how far the sides lean back from upright where they
    slope down to the low front (degrees)."""
    corner = max(1.0, min(corner, W / 2 - 0.5, D / 2 - 0.5))
    outer = makers.rounded_rect(W, D, corner)
    inner = outer.offset(-wall, ROUND)
    body = makers.soft_extrude(outer - inner, H, 0.0, min(1.0, wall * 0.45)) + makers.extrude(outer, floor)   # a rolled lip
    body = body ^ _chamfered(outer, H + 1)
    # a curved finger scoop inside the front, so small things slide out instead of hiding in the corner
    r = min(12.0, D * 0.25, H * 0.4)
    yf = -D / 2 + wall
    fill = CS.square((r, r)).translate((yf, floor)) - CS.circle(r, 48).translate((yf + r, floor + r))
    scoop = _yz(fill, W - 2 * wall - 0.02) ^ makers.extrude(inner.offset(0.01, ROUND), H)
    body = body + scoop
    rib_parts = []
    if ribs:                                          # slim upright ribs on both sides, along the straight part of each side
        n = max(2, int((D - 2 * corner) // 7.0))
        for k in range(n):
            y = -D / 2 + corner + (k + 0.5) * (D - 2 * corner) / n
            for side in (-1, 1):
                rib = M.cube((0.9, 1.6, H - 4.0)).translate((0, -0.8, 0)).translate((W / 2 - 0.1 if side > 0 else -W / 2 - 0.8, y, 0))
                rib_parts.append(rib)
        body = body + M.batch_boolean(rib_parts, manifold3d.OpType.Add)
    low = H * max(0.0, min(front_pct, 100.0)) / 100.0
    if low < H - 0.5:                                 # the low front: the sides slope from the front's height up to full height
        run = (H - low) * math.tan(math.radians(max(5.0, min(rake, 60.0))))
        prof = makers.poly([(-D / 2 - 2, low), (-D / 2 + wall + 1.0, low), (-D / 2 + wall + 1.0 + run, H + 0.01),
                            (-D / 2 + wall + 1.0 + run, H + 3), (-D / 2 - 2, H + 3)])
        body = body - _yz(prof, W + 4)
    return body, low


def _yz(cs, length):
    # extrude along z, then turn so the drawing's x becomes y, its y becomes z, and the extrusion runs along x
    m = cs.extrude(length).translate((0, 0, -length / 2))
    return m.transform([[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0]])


def label_tab(W, D, z_top, width=None, height=10.0, out=1.2):
    """A label tab on the front face, its top at `z_top`, with a 45 degree underside so it prints standing."""
    width = width or min(40.0, W * 0.35)
    z0, y0 = z_top - height, -D / 2 + 0.01
    return M.hull(M.batch_boolean([M.cube((width, 0.01, height)).translate((-width / 2, y0 - 0.01, z0)),
                                   M.cube((width, out, height - out)).translate((-width / 2, y0 - out, z0 + out))],
                                  manifold3d.OpType.Add))
