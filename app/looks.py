"""Looks: the art styles each tool asks ChatGPT to draw in.

Every tool that takes a picture has its own looks, aimed at who it is for: a toddler's puzzle and a teenager's chain
pendant are not drawn the same way. A tool usually has two to four looks to choose from in its ChatGPT box.

The looks are written by ChatGPT (see design()), from research into what sells and from the things a printed or cut
picture must have to work (a cutter needs closed black lines, a lithophane needs strong light and dark). They are kept
in looks.json beside this file, so they can be read, changed and improved without touching the code.

A tool with no looks written yet falls back to its one built-in style (a tool's own picture_style, or chatgpt.STYLES).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

FILE = Path(__file__).resolve().parent / "looks.json"
_cache = {"stamp": None, "data": {}}


def _all() -> dict:
    """Every tool's looks: {tool id: {"audience": text, "looks": [{"id", "name", "for", "prompt"}]}}."""
    try:
        stamp = FILE.stat().st_mtime_ns
    except OSError:
        return {}
    if _cache["stamp"] != stamp:
        try:
            _cache["data"] = json.loads(FILE.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            _cache["data"] = {}
        _cache["stamp"] = stamp
    return _cache["data"]


def key_for(template, field="picture"):
    """Where a picture box's looks are kept: the tool's id for its picture box, "tool.field" for any other one."""
    return template if field in ("", "picture", None) else f"{template}.{field}"


def _fallback(tool):
    from . import chatgpt, makers
    if "." in tool:                                          # a second picture box: its field may carry a style of its own
        tid, key = tool.split(".", 1)
        f = next((f for f in makers.TEMPLATES.get(tid, {}).get("fields", []) if f.get("key") == key), {})
        return f.get("style") or makers.TEMPLATES.get(tid, {}).get("picture_style")
    return makers.TEMPLATES.get(tool, {}).get("picture_style") or chatgpt.STYLES.get(tool)


def for_tool(tool) -> list:
    """The looks to choose from for a tool: [{"id", "name", "for", "prompt"}], the usual one first. Empty if the tool
    has neither looks nor a built-in style (then ChatGPT gets the puzzle style, as before)."""
    entry = _all().get(tool) or {}
    found = [dict(look) for look in entry.get("looks", []) if look.get("id") and look.get("prompt")]
    if found:
        return found
    own = _fallback(tool)
    return [{"id": "standard", "name": "Standard", "for": "", "prompt": own}] if own else []


def audience(tool) -> str:
    return (_all().get(tool) or {}).get("audience", "")


def prompt_for(tool, look_id=None):
    """The style words for a tool and one of its looks (the first look if none is given or it is unknown), or None."""
    found = for_tool(tool)
    if not found:
        return None
    pick = next((look for look in found if look["id"] == look_id), found[0])
    return pick["prompt"]


# ----------------------------------------------------------------------------
# Writing the looks: ChatGPT is the designer
# ----------------------------------------------------------------------------
# What a picture must have for each tool to make something good from it. These are the maker's rules, not taste: every
# look ChatGPT writes for a tool keeps them.
NEEDS = {
    "picture_puzzle": "One subject, whole and centred, on a plain white background. Big simple shapes with a thick dark outline "
                      "round every part, 4 or 5 flat colours, no shading, no gradients, no thin lines or tiny details (every part "
                      "becomes a puzzle piece or a colour area at about 15 to 25 cm).",
    "picture_charm": "One chunky subject, whole and centred, on a plain white background. A clear outer silhouette with no thin "
                     "sticking-out parts, 3 or 4 flat colours, no shading or gradients, no details thinner than about 1 mm at "
                     "4 to 6 cm across (it is printed in colour layers).",
    "cookie_cutter": "Thick, even black lines on plain white, no colour or fill. One closed outer outline (that is the cutter) "
                     "and only a few bold inside lines (they become the stamp), no tiny islands or lines closer together than "
                     "about 3 mm at 8 cm across.",
    "drawn_cutter": "Thick, even black lines on plain white, no colour, no fill, no shading. One closed outer outline and a few "
                    "bold inside lines, nothing thin, tiny or crowded (it is traced into a clay or cookie cutter about 5 to 8 cm).",
    "lithophane": "A photograph or photo-realistic picture with strong contrast between light and dark, the subject large and "
                  "filling most of the frame, a simple background, sharp focus, no text (it becomes thick and thin plastic "
                  "that shows the picture when lit from behind).",
    "lampshade": "A photograph or photo-realistic picture, wide rather than tall, with strong contrast between light and dark, "
                 "the subject large, a simple background, no text (it wraps round a lampshade and glows when lit).",
    "ball_lamp": "A photograph or photo-realistic picture with strong contrast between light and dark, the subject large and "
                 "centred, a plain or dark background, no small text (it glows through the front of a sports-ball lamp).",
    "story_book_lamp": "A storybook cover picture, taller than it is wide, with strong contrast between light and dark, the "
                       "subject large and centred, a simple background, sharp clear shapes, no words or lettering anywhere (it "
                       "becomes thick and thin white plastic on the front cover of a book-shaped lamp and glows when lit; the "
                       "title is added separately).",
    "engrave_prep":"A photograph or photo-realistic picture with strong contrast, the subject large and sharp, a simple "
                    "background, no text (it is laser engraved into wood in one colour).",
    "stained_glass": "Bold dark lead lines of even thickness dividing the picture into closed shapes, each shape one flat colour, "
                     "no shading, no tiny pieces, the whole design inside one simple outline on a plain white background, no text.",
    "layered_picture": "4 or 5 flat colours as large, simple shapes that stack from back to front like layers of card or wood, "
                       "no outlines, no shading or gradients, no thin or tiny parts, on a plain white background, no text.",
    "big_pendant": "One head only (no body, no chain, no bail), seen straight from the front, whole and centred on a plain "
                   "white background, as a render of a finished matte multicolour 3D print: a deep, sculpted head with fur, "
                   "mane, hair or feathers cut into wide, deep grooves (no thin whiskers or loose hair strands), horns and "
                   "beards as thick solid shapes, 2 to 4 solid colours painted by area, soft light that shows the depth, no "
                   "outlines, no text, no logos. It is turned into a 3D model by a picture-to-3D service, then printed about "
                   "15 cm tall.",
    "flapping_creature": "A parts sheet, not a scene: on the LEFT the creature's body seen exactly from the side, facing right, "
                         "with NO wings; on the RIGHT, apart from it, ONE wing laid flat and upright with its tip at the top "
                         "and a straight, wide edge along its bottom where it joins the body, about as tall as the body is "
                         "long. Thick dark outline round both parts, 4 or 5 flat colours, no shading, plain white background, "
                         "no text, no labels.",
}
TITLES = {}


SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["audience", "looks"],
    "properties": {
        "audience": {"type": "string"},
        "looks": {"type": "array", "minItems": 2, "maxItems": 4, "items": {
            "type": "object", "additionalProperties": False, "required": ["name", "for", "prompt"],
            "properties": {"name": {"type": "string"}, "for": {"type": "string"}, "prompt": {"type": "string"}}}},
    },
}


def brief_for(tool, title, about, needs, research):
    """What ChatGPT is asked, as art director, to write a tool's looks."""
    return (
        "You are the art director for a small business that sells 3D-printed and laser-cut products. Each product is made "
        "from a picture that an image generator draws from your style instructions. Write the looks for ONE product.\n\n"
        f"PRODUCT: {title}\nWHAT IT IS: {about}\n\n"
        f"WHAT THE PICTURE MUST HAVE SO THE PRODUCT CAN BE MADE FROM IT (never break these):\n{needs}\n\n"
        f"RESEARCH INTO WHO BUYS IT AND WHAT SELLS (from Etsy, Reddit, Facebook groups, maker sites):\n{research}\n\n"
        "Write:\n"
        "- audience: one plain sentence saying who buys it.\n"
        "- looks: 2 to 4 clearly different art styles aimed at that audience, the one most likely to sell first. Each has:\n"
        "  name: 1 to 3 everyday words a non-designer understands (for example 'Fierce', 'Cute and soft', 'Bold and bright').\n"
        "  for: a few words on who or what it suits (for example 'teens, sports fans').\n"
        "  prompt: the style instructions given to the image generator after the subject, 50 to 110 words, in plain visual "
        "words: view and composition, shapes, line, colour palette and how many colours, level of detail, mood and facial "
        "expression, background. Include every must-have above in your own words, and say what to avoid. Do not name the "
        "subject (the customer chooses it), and do not name real brands, artists, or characters.\n"
        "The looks must look clearly different from each other, and none may look cheap.")


def design(tool, title, about, needs, research, progress=lambda m: None, keep=False) -> dict:
    """Ask ChatGPT (through the Codex app) to write a tool's looks, and keep them in looks.json. Returns the entry.
    With keep=True the new looks come first and the tool's earlier looks stay after them as more options (up to 7).
    Raises ValueError with a plain sentence if ChatGPT can't be reached."""
    from . import chatgpt
    progress(f"ChatGPT is writing the looks for the {title.lower()}…")
    got = chatgpt.ask_json(brief_for(tool, title, about, needs, research), SCHEMA)
    old = [dict(lk) for lk in (_all().get(tool) or {}).get("looks", [])] if keep else []
    looks, used = [], {lk["id"] for lk in old}
    for look in got.get("looks", [])[:4]:
        base = re.sub(r"[^a-z0-9]+", "_", str(look.get("name", "")).lower()).strip("_") or "look"
        lid, n = base, 2
        while lid in used:
            lid, n = f"{base}_{n}", n + 1
        used.add(lid)
        looks.append({"id": lid, "name": str(look["name"]).strip(), "for": str(look.get("for", "")).strip(),
                      "prompt": " ".join(str(look["prompt"]).split())})
    if len(looks) < 2:
        raise ValueError("ChatGPT didn't write the looks this time. Try again.")
    entry = {"audience": str(got.get("audience", "")).strip(), "looks": (looks + old)[:7]}
    data = dict(_all())
    data[tool] = entry
    FILE.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return entry
