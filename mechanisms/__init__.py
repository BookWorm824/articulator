"""Articulator mechanisms.

One file per mechanism. Each file holds:
  KEYWORD    the word used for it in a recipe
  NOTE       one plain-English paragraph: what it is and when to use it
  DEFAULTS   every parameter with its default value
  a build function made of build123d CAD code
  self_test  builds it once and checks it is a valid, working solid

To add a mechanism, drop a new file in this folder. Nothing else needs editing.
"""
from __future__ import annotations

import importlib
import pkgutil


def all_mechanisms():
    """Every mechanism file in this folder, by its recipe keyword."""
    found = {}
    for info in pkgutil.iter_modules(__path__):
        module = importlib.import_module(f"{__name__}.{info.name}")
        if hasattr(module, "KEYWORD") and hasattr(module, "self_test"):
            found[module.KEYWORD] = module
    return found


def self_test_all():
    """Run every mechanism's self-test. Returns a list of (keyword, passed, message)."""
    results = []
    for keyword, module in sorted(all_mechanisms().items()):
        try:
            results.append((keyword, True, module.self_test() or "ok"))
        except Exception as e:                      # noqa: BLE001 - report, don't crash
            results.append((keyword, False, f"{type(e).__name__}: {e}"))
    return results
