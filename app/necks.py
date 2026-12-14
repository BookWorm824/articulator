"""Articulator - the standard neck fitting that lets any head go on any body (group B1, 27 November 2026).

A head gets a socket in its flat neck and a body gets the matching post on its flat neck top, in one of three sizes. The
heads and bodies themselves come from pictures (ChatGPT draws them, Tripo or Meshy makes the models); Articulator only
adds this fitting, so any head fits any body of the same size. The socket is the printer's own push fit bigger than the
post all round, and like every gap it never grows or shrinks with the model.
"""
from __future__ import annotations

import manifold3d

M = manifold3d.Manifold
CS = manifold3d.CrossSection
POSTS = {"S": (6.0, 5.0), "M": (8.0, 6.0), "L": (11.0, 8.0)}       # neck post: thickness and length (mm)
POST_WORDS = {"S": "Small (6 mm post)", "M": "Medium (8 mm post)", "L": "Large (11 mm post)"}
FLAT = 0.18                  # the post's flat side (stops the head spinning) cuts this share of its thickness off
WALL = 1.6                   # plastic left round a socket


def post(size, fit=0.0, turn=False):
    """The neck post (on the body) or, with `fit` > 0, the socket in the head: standing on z = 0 at x = y = 0."""
    d, length = POSTS[size]
    r = d / 2 + fit
    shape = CS.circle(r, 48)
    if not turn:                                         # a flat side at the front, so the head stays facing forwards
        shape = shape ^ CS.square((2 * r + 2, 2 * r + 2)).translate((-r - 1, -r + FLAT * d))
    solid = shape.extrude(length + (0.6 if fit else 0.0))
    if fit:                                              # the socket's roof rises to a point, so it prints with no support
        solid = solid + M.cylinder(r, r, 0.05, 48).translate((0.0, 0.0, length + 0.6))
    else:                                                # a little chamfer on top, so it slides in easily
        solid = solid - (M.cylinder(0.8, r + 2, r + 2, 48) - M.cylinder(0.8, r, r - 0.8, 48)).translate((0, 0, length - 0.8))
    return solid


def size_for(radius, fit, most_d=None):
    """The biggest standard size whose socket (or post) leaves a proper wall in a neck `radius` mm round."""
    for size in ("L", "M", "S"):
        d = POSTS[size][0]
        if d / 2 + fit + WALL <= radius and (most_d is None or d <= most_d):
            return size
    return "S"
