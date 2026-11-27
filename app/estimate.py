"""Articulator - a rough idea of how much filament a print takes.

The outside of every part is printed solid (two walls of a 0.4 mm nozzle, and the same on top and underneath); the inside is
filled at the slicer's usual 15%. This is a guide for planning, not the slicer's own figure.
"""
from __future__ import annotations

DENSITY = {"PLA": 1.24, "PETG": 1.27}       # grams per cubic centimetre
SHELL_MM = 0.84                              # two walls of a 0.4 mm nozzle
INFILL = 0.15


def grams(solids, material="PLA"):
    """About how many grams of filament these solids take."""
    total = 0.0
    for sol in solids:
        if sol is None or sol.is_empty():
            continue
        v = sol.volume()
        shell = min(v, sol.surface_area() * SHELL_MM)
        total += shell + INFILL * (v - shell)
    return total / 1000.0 * DENSITY.get(material, 1.24)


GRAMS_PER_HOUR = 14.0                        # a typical 0.4 mm nozzle at 0.2 mm layers, with its travel and slowdowns


def hours(solids, material="PLA"):
    """A rough idea of how long it takes to print (your slicer's figure is better)."""
    return grams(solids, material) / GRAMS_PER_HOUR


def time_words(solids, material="PLA"):
    h = hours(solids, material)
    m = max(5, int(round(h * 60 / 5.0)) * 5)
    return f"About {m} minutes to print" if m < 60 else f"About {m // 60} h {m % 60:02d} min to print"


def words(solids, material="PLA"):
    g = grams(solids, material)
    if g < 1:
        return "Filament: less than a gram."
    shown = f"{g:.0f}" if g < 100 else f"{round(g, -1):.0f}"
    metres = g / (DENSITY.get(material, 1.24) * 3.1416 * (1.75 / 20) ** 2 * 100)
    return (f"Filament: about {shown} g ({metres:.1f} m of 1.75 mm {material}), with 15% infill and two walls. "
            "Your slicer gives the exact figure.")
