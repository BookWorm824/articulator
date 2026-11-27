"""Colour sets for the tools (review item E1).

Six named filament palettes written by ChatGPT (research/palettes-chatgpt.json): each is 8 colours in filament order, a
neutral body first (about 70% of a print), then a secondary (about 20%) and one bright accent (about 10%), then colours of
the same family for tools that need more. Every tool that doesn't take its colours from a picture starts with the set that
suits who it is for, and the owner can pick another under "Colours".
"""
from __future__ import annotations

import json
from pathlib import Path

_DATA = json.loads((Path(__file__).resolve().parent / "palettes.json").read_text(encoding="utf-8"))
PALETTES = {p["id"]: p for p in _DATA["palettes"]}
DEFAULTS = _DATA["defaults"]
ROLES = _DATA.get("roles", {})          # each tool's filaments, most of the print first (measured on its starting design)
TWEAKS = _DATA.get("tweaks", {})        # ChatGPT's fixes after seeing the pictures: a filament's colour, or a one-colour print's
FALLBACK = "playful_pop"


def options():
    """{id: "Name (who it suits)"} for a choice field, in a fixed order."""
    return {pid: f"{p['name']}: {p['about'][0].lower() + p['about'][1:].rstrip('.')}" for pid, p in PALETTES.items()}


def default_for(tool_id):
    return DEFAULTS.get(tool_id, FALLBACK)


def colours(palette_id):
    """The 8 filament colours (hex) of a set; the tool's fallback set for an unknown name."""
    return list((PALETTES.get(palette_id) or PALETTES[FALLBACK])["colours"])


def colours_for(tool_id, palette_id):
    """The 8 filament colours for one tool: the filament covering most of its print gets the set's neutral body colour,
    the next the secondary, then the accent, and so on (so the 70 / 20 / 10 balance holds whichever numbers the tool uses).
    A tool printed in one colour gets the set's own signature colour instead of plain neutral."""
    p = PALETTES.get(palette_id) or PALETTES[FALLBACK]
    pal = list(p["colours"])
    order = [s for s in ROLES.get(tool_id, []) if 1 <= s <= 8]
    out = [None] * 8
    tw = TWEAKS.get(tool_id, {})
    if len(order) == 1:
        solo = tw.get("solo", p.get("solo", 1))
        out[order[0] - 1] = pal[solo]
        rest = [c for i, c in enumerate(pal) if i != solo]
    else:
        for i, slot in enumerate(order[:8]):
            out[slot - 1] = pal[i]
        rest = pal[len(order):]
    for i in range(8):                                  # filaments the starting design doesn't use: the set's other colours
        if out[i] is None:
            out[i] = rest.pop(0) if rest else pal[i]
    for slot, k in tw.get("slots", {}).items():
        out[int(slot) - 1] = pal[int(k)]
    return out


def names(palette_id):
    return list((PALETTES.get(palette_id) or PALETTES[FALLBACK])["names"])
