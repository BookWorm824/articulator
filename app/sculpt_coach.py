"""The sculpting coach in the Sculpt studio: it plans a sculpt step by step with Articulator's own tools, answers
questions ("why is my clay lumpy?") and looks at the sculpt to say the one thing to do next.

What it knows is in `sculpt_lessons.json`, written in our own words from studying a beginner sculpting course the owner
picked (a playlist of Nomad Sculpt crash courses, December 2026: the order to work in, techniques, fixes, getting a
sculpt ready to print, and step plans for cute characters). Nothing from the videos themselves is kept.

Who answers, best first:
  1. ChatGPT through the Codex CLI (`chatgpt.ask_json`), when it is connected: uses the owner's ChatGPT plan, no money;
  2. a local model through Ollama on this computer (qwen3 for words, qwen3-vl for pictures), when it is running: offline;
  3. nobody: the coach still works from the lessons alone (the closest step plan, and the lessons that match the words).
Every step names a real Sculpt studio control (`TOOLS`), so the page can show where it is; an AI answer naming any other
tool has that part dropped.
"""
from __future__ import annotations

import base64
import json
import re
import urllib.error
import urllib.request
from functools import lru_cache
from pathlib import Path

LESSONS_FILE = Path(__file__).with_name("sculpt_lessons.json")
OLLAMA = "http://127.0.0.1:11434"

# Every control the coach may point to: key -> (what the page does to show it, the name on screen).
TOOLS = {
    # brushes (Brushes tab)
    **{f"brush:{k}": ({"mode": "brush", "tool": k}, n) for k, n in {
        "build": "Build up", "carve": "Carve", "smooth": "Smooth", "pull": "Grab", "flatten": "Flatten", "pinch": "Sharpen",
        "inflate": "Puff up", "crease": "Groove", "layer": "Even layer", "raise": "Raise softly", "fill": "Fill dips",
        "shave": "Shave bumps", "drag": "Drag", "nudge": "Nudge", "elastic": "Stretchy grab", "polish": "Polish",
        "relax": "Tidy", "stamp": "Stamp", "mask": "Protect parts (Paint)"}.items()},
    # pieces of clay (Pieces tab)
    **{f"piece:{k}": ({"mode": "pieces", "piece": k}, n) for k, n in {
        "ball": "Ball", "egg": "Egg", "block": "Block", "cylinder": "Cylinder", "capsule": "Capsule", "cone": "Cone", "ring": "Ring",
        "tube": "Tube", "text": "Letters"}.items()},
    # the other tabs
    "mode:slice": ({"mode": "slice"}, "Slice"), "mode:shape": ({"mode": "shape"}, "Shapes"), "mode:trim": ({"mode": "trim"}, "Trim"),
    # where to look from
    **{f"look:{k}": ({"look": k}, f"Look from: {k.title()}") for k in ("front", "side", "back", "top", "angle")},
    # settings and buttons
    "set:mirror": ({"show": "mirror"}, "Mirror (left–right)"), "set:repeat": ({"show": "repeat"}, "Repeat round the middle"),
    "set:detail": ({"show": "detail"}, "Fine detail"), "set:feel": ({"show": "feel"}, "Brush feel"),
    "set:size": ({"show": "size"}, "Brush size and strength"), "set:steady": ({"show": "steady"}, "Steady lines"),
    "set:front_only": ({"show": "front_only"}, "Only the side I can see"), "set:touch_only": ({"show": "touch_only"}, "Only the part I touch"),
    "act:even": ({"show": "even"}, "Even out the clay"), "act:layers": ({"show": "layers"}, "Layers"),
    "act:look": ({"show": "clay_look"}, "Clay look / Shade the creases"), "act:picture": ({"show": "picture"}, "A picture to sculpt from"),
    "act:mask_piece": ({"show": "mask_piece"}, "Make a separate piece"), "act:undo": ({"show": "undo"}, "Undo"),
    "act:save": ({"show": "save"}, "Save my sculpting"),
    "print:hollow": ({"show": "hollow"}, "Hollow it"), "print:smooth": ({"show": "print_smooth"}, "Smooth the skin"),
    "print:check": ({"show": "check"}, "Check step"),
}


def tool_names() -> str:
    return "; ".join(f"{k} = {n}" for k, (_, n) in TOOLS.items())


def tool_info(key):
    """{"key", "name", "go"} for a known control, else None."""
    t = TOOLS.get(str(key or "").strip())
    return {"key": key, "name": t[1], "go": t[0]} if t else None


@lru_cache(maxsize=1)
def lessons() -> dict:
    try:
        return json.loads(LESSONS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"workflow": [], "lessons": [], "problems": [], "recipes": []}


# ---------- finding what fits, with no AI ----------

_WORD = re.compile(r"[a-z]+")
_SKIP = set("a an and the i my me it is to of in on for with how do does what why can you this that be at or my get make "
            "want like so too from have has its im dont doesnt".split())


def _words(text) -> set:
    out = set()
    for w in _WORD.findall(str(text or "").lower()):
        if w in _SKIP or len(w) < 3:
            continue
        out.add(w[:-1] if w.endswith("s") and len(w) > 4 else w)   # plurals match the single word
    return out


def _score(item, ws) -> float:
    keys = _words(" ".join(item.get("keywords", [])))
    text = _words(" ".join(str(item.get(f, "")) for f in ("title", "problem", "for", "why")))
    return 3 * len(ws & keys) + len(ws & text)


def find(text, k=3) -> dict:
    """The lessons, problems and step plans that best fit some words (no AI)."""
    ws, L = _words(text), lessons()
    pick = lambda items: [i for s, i in sorted(((_score(i, ws), i) for i in items), key=lambda x: -x[0]) if s > 0][:k]
    return {"lessons": pick(L.get("lessons", [])), "problems": pick(L.get("problems", [])), "recipes": pick(L.get("recipes", []))}


def _with_tools(steps) -> list:
    """Steps as the page wants them: title, how, check, and the control to show (dropped if it isn't a real one)."""
    out = []
    for s in steps or []:
        if not isinstance(s, dict) or not str(s.get("title") or s.get("how") or "").strip():
            continue
        out.append({"title": str(s.get("title") or "").strip()[:120], "how": str(s.get("how") or "").strip()[:600],
                    "check": str(s.get("check") or "").strip()[:240],
                    "tools": [t for t in (tool_info(x) for x in (s.get("tools") or [])[:3]) if t]})
    return out


def recipe_plan(subject) -> dict:
    """The built-in step plan closest to the subject (a chubby animal, a chibi person...), or the general one."""
    L = lessons()
    got = find(subject, 1)["recipes"]
    r = got[0] if got else next((x for x in L.get("recipes", []) if x.get("id") == "general"), None) or {"title": "", "steps": []}
    return {"title": r.get("title", ""), "start": r.get("start", "ball"), "steps": _with_tools(r.get("steps")),
            "by": "lessons", "note": "" if got else "There isn't a step plan for that exactly, so here is the general one."}


# ---------- who answers ----------

def _ollama_models() -> list:
    try:
        with urllib.request.urlopen(OLLAMA + "/api/tags", timeout=2) as r:
            return [m["name"] for m in json.load(r).get("models", [])]
    except (OSError, ValueError, KeyError):
        return []


def _ollama_pick(picture: bool):
    have = _ollama_models()
    want = (("qwen3-vl:8b-instruct", "qwen3-vl:8b", "qwen3-vl:4b-instruct", "qwen2.5vl:7b") if picture
            else ("qwen3:8b", "qwen3.5:9b", "qwen2.5:7b", "qwen3.5:4b", "qwen3-vl:8b-instruct"))
    return next((m for m in want if m in have), None)


def helper(picture=False) -> str:
    """'chatgpt', 'local' or '' (just the lessons)."""
    try:
        from . import chatgpt
        if chatgpt.status().get("ok"):
            return "chatgpt"
    except Exception:  # noqa: BLE001  (no Codex, or it didn't answer: try the next)
        pass
    return "local" if _ollama_pick(picture) else ""


def _ollama_json(prompt, schema, picture=None, timeout=240) -> dict:
    model = _ollama_pick(bool(picture))
    if not model:
        raise ValueError("The local AI isn't running.")
    msg = {"role": "user", "content": prompt}
    if picture:
        pics = picture if isinstance(picture, (list, tuple)) else [picture]
        msg["images"] = [base64.b64encode(Path(q).read_bytes()).decode() for q in pics]
    body = json.dumps({"model": model, "messages": [msg], "format": schema, "stream": False, "think": False,
                       "options": {"temperature": 0.3}}).encode()
    req = urllib.request.Request(OLLAMA + "/api/chat", data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            text = json.load(r)["message"]["content"]
        return json.loads(text[text.index("{"):text.rindex("}") + 1])
    except (OSError, ValueError, KeyError):
        raise ValueError("The local AI didn't answer this time. Try again.") from None


def _ask(prompt, schema, picture=None, who=None) -> tuple[dict, str]:
    who = who or helper(bool(picture))
    if who == "chatgpt":
        from . import chatgpt
        pics = list(picture) if isinstance(picture, (list, tuple)) else ([picture] if picture else [])
        return chatgpt.ask_json(prompt, schema, timeout=300, pictures=pics), "chatgpt"
    if who == "local":
        return _ollama_json(prompt, schema, picture), "local"
    raise ValueError("no helper")


STEP = {"type": "object", "additionalProperties": False, "required": ["title", "how", "check", "tools"],
        "properties": {"title": {"type": "string"}, "how": {"type": "string"}, "check": {"type": "string"},
                       "tools": {"type": "array", "items": {"type": "string"}}}}
PLAN_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["title", "start", "steps"],
               "properties": {"title": {"type": "string"}, "start": {"type": "string", "enum": ["ball", "egg", "block"]},
                              "steps": {"type": "array", "items": STEP}}}
ANSWER_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["answer", "steps"],
                 "properties": {"answer": {"type": "string"}, "steps": {"type": "array", "items": STEP}}}
LOOK_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["good", "next"],
               "properties": {"good": {"type": "string"}, "next": STEP}}

RULES = ("You are the friendly sculpting coach inside Articulator, a beginner's app for making toys to 3D print. The person "
         "is a beginner, not an artist: short, plain, everyday sentences, no jargon, one action per step. Use ONLY these "
         "Sculpt studio controls, by their keys, in each step's tools list (the key before '='): " + "{tools}" + ". "
         "Sizes are in millimetres. Keep toys chunky and printable: nothing thinner than about 2 mm that sticks out, a flat "
         "base so it stands, details at least 0.8 mm. Never say a toy is safe or certified.")


def _digest(subject_or_question) -> str:
    """What the coach knows that fits, kept short for the prompt: the order to work in and the closest lessons."""
    L, got = lessons(), find(subject_or_question, 4)
    flow = " / ".join(f"{w.get('stage')}: {w.get('why', '')}" for w in L.get("workflow", []))
    parts = [f"The order to work in: {flow}"]
    for les in got["lessons"] + got["problems"]:
        parts.append(f"- {les.get('title') or les.get('problem')}: " + " ".join(les.get("how") or les.get("fix") or []))
    for r in got["recipes"][:1]:
        parts.append(f"A step plan for {r.get('title')}: " + " | ".join(f"{s.get('title')}: {s.get('how')}" for s in r.get("steps", [])))
    return "\n".join(parts)[:9000]


def plan(subject, use_ai=True) -> dict:
    """A step plan for sculpting `subject`: tailored by ChatGPT or the local AI when one is there, else the built-in one."""
    subject = re.sub(r"\s+", " ", str(subject or "")).strip()[:160]
    if not subject:
        raise ValueError("Type what you'd like to sculpt, like “a chubby cat” or “a cupcake with a face”.")
    if use_ai and helper():
        prompt = (RULES.format(tools=tool_names()) + f"\n\nThey want to sculpt: {subject}.\nWhat you know:\n{_digest(subject)}\n\n"
                  "Write a step plan of 8 to 14 steps from a lump of clay to ready to print, in the order to work in "
                  "(big shapes from pieces first, join and even out, then shape, then small details, then a flat base and "
                  "checks). Each step: a short title, how to do it (one or two sentences, with sizes in mm for a toy about "
                  "60 mm tall), what to check (and from which view), and the controls it uses.")
        try:
            got, who = _ask(prompt, PLAN_SCHEMA)
            steps = _with_tools(got.get("steps"))
            if len(steps) >= 4:
                return {"title": str(got.get("title") or subject)[:120], "start": got.get("start", "ball"), "steps": steps,
                        "by": who, "note": ""}
        except ValueError:
            pass
    return recipe_plan(subject)


def ask(question, subject="", step="", use_ai=True) -> dict:
    """An answer to a question, with steps that name the controls."""
    question = str(question or "").strip()[:500]
    if not question:
        raise ValueError("Type a question, like “why is my clay lumpy?”.")
    if use_ai and helper():
        prompt = (RULES.format(tools=tool_names()) + f"\n\nThey are sculpting: {subject or 'something'}"
                  + (f" (on the step: {step})" if step else "") + f".\nTheir question: {question}\nWhat you know:\n"
                  f"{_digest(question + ' ' + subject)}\n\nAnswer in two or three plain sentences, then up to 4 steps.")
        try:
            got, who = _ask(prompt, ANSWER_SCHEMA)
            return {"answer": str(got.get("answer", "")).strip()[:1200], "steps": _with_tools(got.get("steps"))[:4], "by": who}
        except ValueError:
            pass
    got = find(question + " " + subject, 2)
    hits = got["problems"] + got["lessons"]
    if not hits:
        return {"answer": "I don't have a lesson for that yet. Try other words, like “lumpy”, “join pieces”, “eyes” or "
                          "“flat base”.", "steps": [], "by": "lessons"}
    top = hits[0]
    steps = _with_tools([{"title": h.get("title") or h.get("problem"), "how": " ".join(h.get("how") or h.get("fix") or []),
                          "check": h.get("mistake", ""), "tools": h.get("tools", [])} for h in hits[:3]])
    return {"answer": top.get("why") or top.get("for") or "", "steps": steps, "by": "lessons"}


def look(picture, subject="", step="") -> dict:
    """Look at a picture of the sculpt and say what is going well and the one thing to do next (needs an AI)."""
    if not helper(picture=True):
        raise ValueError("Looking at your sculpt needs ChatGPT (connect it in Settings) or the local AI running. "
                         "The step plan and questions still work without them.")
    prompt = (RULES.format(tools=tool_names()) + f"\n\nThis is a picture of their sculpt so far. They are sculpting: "
              f"{subject or 'a toy'}" + (f", on the step: {step}" if step else "") + ".\nWhat you know:\n"
              f"{_digest(subject + ' ' + step)}\n\nSay one kind, specific thing that is going well, then the single most useful "
              "next step (shapes and proportions before small details).")
    got, who = _ask(prompt, LOOK_SCHEMA, picture=picture)
    nxt = _with_tools([got.get("next")])
    return {"good": str(got.get("good", "")).strip()[:400], "next": nxt[0] if nxt else None, "by": who}


# ---------------------------------------------------------------- the coach's own hand: sculpting by itself
# The AI sees pictures of the sculpt (front, side, angle) and the sizes, and answers with a few moves; the page does them
# with the real Sculpt studio tools, each one a step the person can undo. Nothing here touches files.
DAB_TOOLS = ["build", "carve", "smooth", "flatten", "pinch", "inflate", "crease", "layer", "raise", "fill", "shave", "polish", "relax"]
PIECE_KINDS = ["ball", "egg", "block", "cylinder", "capsule", "cone", "ring"]
VIEWS = ["front", "side", "back", "top"]
_N = {"type": ["number", "null"]}
_XYZ = {"type": ["array", "null"], "items": {"type": "number"}}
MOVE = {"type": "object", "additionalProperties": False,
        "required": ["do", "kind", "tool", "view", "at", "size", "turn", "path", "move", "brush", "strength", "mirror", "why"],
        "properties": {
            "do": {"type": "string", "enum": ["piece", "tube", "brush", "grab", "resize", "mirror", "join", "smooth_all", "blend"]},
            "kind": {"type": ["string", "null"], "enum": PIECE_KINDS + [None]},
            "tool": {"type": ["string", "null"], "enum": DAB_TOOLS + [None]},
            "view": {"type": ["string", "null"], "enum": VIEWS + [None]},
            "at": _XYZ, "size": _XYZ, "turn": _XYZ, "move": _XYZ,
            "path": {"type": ["array", "null"], "items": {"type": "array", "items": {"type": "number"}}},
            "brush": _N, "strength": _N,
            "mirror": {"type": ["array", "null"], "items": {"type": "string", "enum": ["x", "y", "z"]}},
            "why": {"type": "string"}}}
SCULPT_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["say", "moves", "done"],
                 "properties": {"say": {"type": "string"}, "moves": {"type": "array", "items": MOVE},
                                "done": {"type": "boolean"}}}

HAND_RULES = """You are sculpting it yourself, with the Sculpt studio's tools, while the person watches.
Measurements are millimetres. x runs left to right as seen from the front (negative is the toy's right side, on the
left of the front picture), y runs from the front (negative) to the back (positive), z is up; the floor is the lowest z.
Picture 1 is from the front (x across, z up). Picture 2 is from the side, looking from +x (y across with the toy's front on
the left, z up). Picture 3 is from an angle above the front right.
Moves you can make (fill the fields a move uses, null for the rest):
- piece: add a joined lump of clay. kind (ball, egg, block, cylinder, capsule = a pill for arms and legs, cone, ring), at = its middle [x,y,z], size =
  [width, depth, height], turn = degrees about [x,y,z] or null. With the left-right mirror on, a piece off the middle
  gets a mirror twin by itself (make one ear, get two). It is placed on the nearest skin, sunk about 40% in, so give
  `at` where it should sit on the surface (eyes on the face, not in front of it).
- tube: a rope of clay through path points [[x,y,z],...] (2 to 8), brush = its thickness. Good for arms, legs, tails, smiles.
- brush: stroke a brush over the surface. tool (build, carve, smooth, flatten, pinch=sharpen, inflate=puff up,
  crease=groove, layer, raise, fill, shave, polish, relax=tidy), view = which side you press from (front, side, back,
  top), path = points [[across, up],...] in that picture's mm (front/back: [x,z]; side: [y,z]; top: [x,y]), 1 to 12
  points, brush = radius in mm (1 to 15), strength 0.1 to 1. Each point is pressed straight in from that side onto the
  first clay it meets. Mirrors that are on copy the stroke.
- grab: pull clay. view and path[0] say where to take hold (as for brush), move = [dx,dy,dz] mm, brush = how wide (2-20).
- resize: make the starting clay (not pieces) size = [width, depth, height] mm, its bottom staying on the floor.
- mirror: turn mirrors on; mirror = the axes to have on, e.g. ["x"] for left-right (the usual), [] for none.
- smooth_all: gently smooth the whole model at once, which blends every seam where joined parts meet. strength 0.1
  (a touch) to 1 (soft and rounded); it softens details too, so use it after joining, before details.
- blend: smooth exactly where two parts meet. path = points [[x,y,z],...] on or near the seam (1 to 8), brush = radius
  (2 to 15), strength 0.2 to 0.8. Better than a brush from a side for seams you can't see straight on.
- join: join every piece into the clay (it saves the sculpting). Pieces stay separate lumps until joined, so join before
  smoothing or blending where pieces meet; after joining, the pieces list is empty and it is all one clay.
"pictures" in the clay's numbers says which mm range each straight-on picture shows (left edge to right edge, bottom
to top), so measure from those. Build big shapes from pieces: their sizes and places are exact numbers, so they come out
right. Use the starting clay as the biggest part (resize it), and add the other parts as pieces that sink into it by about a
third of their size, never hidden inside it. Grab only for small pulls, moving no more than the grab's width. Use brushes for
smoothing seams and adding details, with gentle strength (0.2 to 0.5). Never undo good work with big pulls.
The bottom is made flat by a stand or by slicing: never brush the floor edge from the top (it roughs it up).
Work like a sculptor: big shapes first, then smoothing where pieces meet, then details. Keep it
chunky and printable: parts 3 mm or thicker, a flat base, details at least 0.8 mm deep. Make 1 to 8 moves this turn, look
at the result next turn and correct it. Set done to true only when the pictures show this step is finished."""


def _num(v, lo, hi, default=None):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    return default if f != f else max(lo, min(hi, f))


def _vec(v, n, lo, hi):
    if not isinstance(v, (list, tuple)) or len(v) < n:
        return None
    out = [_num(x, lo, hi) for x in v[:n]]
    return None if None in out else out


def clean_moves(moves, reach=200.0) -> list:
    """Only moves the page can do, with every number kept in range (an AI can write anything)."""
    out = []
    for m in (moves or [])[:8]:
        if not isinstance(m, dict):
            continue
        do, why = m.get("do"), str(m.get("why") or "")[:160]
        if do == "piece" and m.get("kind") in PIECE_KINDS:
            at, size = _vec(m.get("at"), 3, -reach, reach), _vec(m.get("size"), 3, 1, 150)
            if at and size:
                out.append({"do": do, "kind": m["kind"], "at": at, "size": size, "turn": _vec(m.get("turn"), 3, -360, 360), "why": why})
        elif do == "tube":
            pts = [q for q in (_vec(p, 3, -reach, reach) for p in (m.get("path") or [])[:8]) if q]
            if len(pts) >= 2:
                out.append({"do": do, "path": pts, "brush": _num(m.get("brush"), 2, 30, 6), "why": why})
        elif do in ("brush", "grab") and m.get("view") in VIEWS:
            pts = [q for q in (_vec(p, 2, -reach, reach) for p in (m.get("path") or [])[:12]) if q]
            if not pts:
                continue
            if do == "brush" and m.get("tool") in DAB_TOOLS:
                out.append({"do": do, "tool": m["tool"], "view": m["view"], "path": pts, "brush": _num(m.get("brush"), 1, 15, 4),
                            "strength": _num(m.get("strength"), 0.05, 1, 0.5), "why": why})
            elif do == "grab":
                mv, width = _vec(m.get("move"), 3, -60, 60), _num(m.get("brush"), 2, 20, 8)
                length = sum(c * c for c in mv) ** 0.5 if mv else 0
                if mv and length > width:                       # a pull longer than the grab is wide tears the shape
                    mv = [c * width / length for c in mv]
                if mv:
                    out.append({"do": do, "view": m["view"], "path": pts[:1], "move": mv, "brush": _num(m.get("brush"), 2, 20, 8), "why": why})
        elif do == "resize":
            size = _vec(m.get("size"), 3, 5, 200)
            if size:
                out.append({"do": do, "size": size, "why": why})
        elif do == "join":
            out.append({"do": do, "why": why})
        elif do == "smooth_all":
            out.append({"do": do, "strength": _num(m.get("strength"), 0.05, 1, 0.4), "why": why})
        elif do == "blend":
            pts = [q for q in (_vec(p, 3, -reach, reach) for p in (m.get("path") or [])[:8]) if q]
            if pts:
                out.append({"do": do, "path": pts, "brush": _num(m.get("brush"), 2, 15, 6), "strength": _num(m.get("strength"), 0.05, 1, 0.5), "why": why})
        elif do == "mirror" and isinstance(m.get("mirror"), list):
            out.append({"do": do, "mirror": [a for a in dict.fromkeys(m["mirror"]) if a in ("x", "y", "z")], "why": why})
    return out


def sculpt_turn(pictures, subject="", step=None, state=None, history=(), target=None) -> dict:
    """One turn of the coach sculpting by itself: look at the pictures, say what it will do, and give the moves."""
    if not helper(picture=True):
        raise ValueError("Sculpting by itself needs ChatGPT (connect it in Settings) or the local AI running. "
                         "The step plan and questions still work without them.")
    step = step if isinstance(step, dict) else {"title": str(step or "")}
    st = json.dumps(state or {}, ensure_ascii=False)[:3000]
    done_before = "; ".join(str(h)[:160] for h in list(history)[-12:])
    prompt = (HAND_RULES + f"\n\nThe toy: {subject or 'a toy'}, about 60 mm tall unless the step says otherwise.\n"
              f"The step to do now: {step.get('title', '')}: {step.get('how', '')} (check: {step.get('check', '')}).\n"
              f"The clay now (mm): {st}\n" + (f"Moves already made on this step: {done_before}\n" if done_before else "")
              + (f"Picture {len(pictures) + 1} is how the finished toy should look (front on the left, side on the right): "
                 "compare your clay with it and move towards it.\n" if target else "")
              + f"What you know about sculpting:\n{_digest(subject + ' ' + step.get('title', ''))}\n\n"
              "Say in one short plain sentence what you'll do, then give the moves.")
    got, who = _ask(prompt, SCULPT_SCHEMA, picture=list(pictures) + ([target] if target else []))
    reach = 200.0
    return {"say": str(got.get("say", "")).strip()[:300], "moves": clean_moves(got.get("moves"), reach),
            "done": bool(got.get("done")), "by": who}


# ---------------------------------------------------------------- the whole toy planned at once (a blueprint)
# Working one step at a time, the coach stacked lumps with no overall shape. Now, before any detail, it plans every big
# part in one go (sizes and places in mm, like a sculptor's armature), the parts are checked so each one sinks into what
# it joins by about a third (never floating, never buried), and the page builds them all, joins them and blends the seams.
PART = {"type": "object", "additionalProperties": False, "required": ["name", "kind", "at", "size", "turn", "ends", "twin"],
        "properties": {"name": {"type": "string"}, "kind": {"type": "string", "enum": PIECE_KINDS},
                       "at": {"type": "array", "items": {"type": "number"}}, "size": {"type": "array", "items": {"type": "number"}},
                       "turn": {"type": ["array", "null"], "items": {"type": "number"}},
                       "ends": {"type": ["array", "null"], "items": {"type": "array", "items": {"type": "number"}}},
                       "twin": {"type": "boolean"}}}
TUBE = {"type": "object", "additionalProperties": False, "required": ["name", "path", "thickness", "taper", "twin"],
        "properties": {"name": {"type": "string"}, "path": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
                       "thickness": {"type": "number"}, "taper": {"type": "boolean"}, "twin": {"type": "boolean"}}}
BLUEPRINT_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["say", "body", "parts", "tubes", "covers"],
                    "properties": {"say": {"type": "string"},
                                   "body": {"type": "object", "additionalProperties": False, "required": ["at", "size"],
                                            "properties": {"at": {"type": "array", "items": {"type": "number"}},
                                                           "size": {"type": "array", "items": {"type": "number"}}}},
                                   "parts": {"type": "array", "items": PART}, "tubes": {"type": "array", "items": TUBE},
                                   "covers": {"type": "array", "items": {"type": "integer"}}}}

BLUEPRINT_RULES = """Plan the whole toy's big shapes at once, as a sculptor blocks out a figure before any detail.
Millimetres. The floor is z = 0, the toy stands round x = 0, y = 0. x is left to right as seen from the front (negative is
the toy's right side), y runs from the front (negative) to the back (positive), z is up.
- body: the starting clay becomes the biggest single mass (an oval): at = its middle [x,y,z], size = [width, depth, height].
- parts: the other big masses, each one kind (ball, egg = narrower at the top, block, cylinder, capsule = a pill for arms,
  legs and necks, cone, ring), at = its middle, size = [width, depth, height], turn = degrees about [x,y,z] or null (a
  capsule lying along x is turn [0,90,0]; along y is [90,0,0]). For long parts (arms, legs, ears, horns, a neck) give
  ends = [[x,y,z] where it starts, [x,y,z] where its tip is] instead: the part then runs between them (its length is
  their distance, size gives its width and depth), and at and turn are ignored. Otherwise ends is null. twin = true to get a mirror copy on the other side (x
  becomes -x). Paired things (ears, eyes, arms, legs, feet, cheeks) are given once on the toy's LEFT side (x > 0) with twin
  true; single things (head, body, nose, a tail, a hat) have twin false.
- tubes: ropes of clay through 2 to 6 points (tails, curled arms, a smile is NOT a tube: leave smiles for later),
  thickness in mm, taper true if it should thin towards the end, twin as for parts (a tail is ONE tube: twin false).
  The first point is where it grows out of the toy.
- covers: the numbers (counting from 0) of the plan's steps this blueprint finishes (the big shapes and joining them).
How it should look: a chunky, appealing toy, not a stack of balls. Proportions: decide them on purpose (a cute animal has
a big head, about 40 to 50 percent of the height, a short body and short thick limbs). Every part sinks into the part it
joins by about a third of its own size, overlapping at an angle the way a real joint meets; nothing floats, nothing is
hidden inside another part. Limbs are capsules or eggs, not balls. Ears are flattened (thin in y), set on the head, and big enough to read: each
about a third of the head's width (cat and fox ears are cones; bear and mouse ears are balls).
Leave eyes, mouth, nose, fur and small details for later steps. Every part at least 3 mm thick, the bottom flat or
standing on feet, nothing overhanging far without support. 3 to 14 parts in all (twins not counted)."""


def _part_r(p):
    return [max(0.5, s / 2) for s in p["size"]]


def _rot(turn):
    """The turn (degrees about x, y, z, applied as the page does: three.js Euler 'XYZ') as a 3x3 matrix."""
    import math
    if not turn:
        return ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    a, b, c = (math.radians(v) for v in turn)
    ca, sa, cb, sb, cc, sc = math.cos(a), math.sin(a), math.cos(b), math.sin(b), math.cos(c), math.sin(c)
    return ((cb * cc, -cb * sc, sb),
            (ca * sc + sa * sb * cc, ca * cc - sa * sb * sc, -sa * cb),
            (sa * sc - ca * sb * cc, sa * cc + ca * sb * sc, ca * cb))


def _inside(pt, p):
    """How far inside an oval part a point is: under 1 is inside (the part's turn counts)."""
    r, c, m = _part_r(p), p["at"], _rot(p.get("turn"))
    d = [pt[k] - c[k] for k in range(3)]
    loc = [sum(m[i][k] * d[i] for i in range(3)) for k in range(3)]          # into the part's own frame (m transposed)
    return sum((loc[k] / r[k]) ** 2 for k in range(3)) ** 0.5


def _skin_points(p, n=160):
    """Points spread over a part's skin (a Fibonacci spiral), turned as the part is."""
    import math
    r, c, m, out = _part_r(p), p["at"], _rot(p.get("turn")), []
    for i in range(n):
        z = 1 - 2 * (i + 0.5) / n
        rho, a = (1 - z * z) ** 0.5, i * math.pi * (3 - 5 ** 0.5)
        loc = (rho * math.cos(a) * r[0], rho * math.sin(a) * r[1], z * r[2])
        out.append([c[k] + sum(m[k][j] * loc[j] for j in range(3)) for k in range(3)])
    return out


def _turn_to(d):
    """The turn (degrees, Euler 'XYZ') that points a part's up (+z) along direction d."""
    import math
    n = math.sqrt(sum(v * v for v in d)) or 1.0
    d = [v / n for v in d]
    axis, cos = [-d[1], d[0], 0.0], d[2]                     # z x d
    s = math.sqrt(axis[0] ** 2 + axis[1] ** 2)
    if s < 1e-9:
        return None if cos > 0 else [180.0, 0.0, 0.0]
    x, y, z = axis[0] / s, axis[1] / s, 0.0
    ang = math.atan2(s, cos)
    c, sn, t = math.cos(ang), math.sin(ang), 1 - math.cos(ang)
    m = [[t * x * x + c, t * x * y - sn * z, t * x * z + sn * y],
         [t * x * y + sn * z, t * y * y + c, t * y * z - sn * x],
         [t * x * z - sn * y, t * y * z + sn * x, t * z * z + c]]
    b = math.asin(max(-1.0, min(1.0, m[0][2])))
    if abs(m[0][2]) < 0.9999999:
        a, g = math.atan2(-m[1][2], m[2][2]), math.atan2(-m[0][1], m[0][0])
    else:
        a, g = math.atan2(m[2][1], m[1][1]), 0.0
    return [round(math.degrees(v), 3) for v in (a, b, g)]


def _sunk(p, others):
    """The share of a part's skin that is inside the parts it should join (0 floating, 1 buried)."""
    if not others:
        return 0.3
    pts = _skin_points(p)
    return sum(1 for q in pts if any(_inside(q, o) < 1 for o in others)) / len(pts)


def _has_twin(p):
    return bool(p.get("twin", True)) and abs(p["at"][0]) > p["size"][0] * 0.4


def _twin(p):
    return {**p, "at": [-p["at"][0], p["at"][1], p["at"][2]], "name": p.get("name", "") + " (mirror)"}


def settle_parts(body, parts, low=0.12, high=0.45):
    """Move each part so it sinks into the other parts (the body and all the rest, wherever they are) by about a third:
    a floating part slides towards the nearest one, a buried part slides out of the body. A part resting on the floor
    (a stand, feet) only slides sideways. Returns the moved parts and plain notes of what was moved."""
    parts = [{**p, "at": list(p["at"])} for p in parts]
    start = [list(p["at"]) for p in parts]
    notes, drop = [], set()

    def others(j):
        out = [body]
        for i, q in enumerate(parts):
            if i != j and i not in drop:
                out.append(q)
                if _has_twin(q):                               # its mirror twin is there too
                    out.append(_twin(q))
        return out

    for _ in range(2):                                      # twice, so parts placed early can settle against later ones
        for j, p in enumerate(parts):
            if j in drop:
                continue
            floor = abs(p["at"][2] - p["size"][2] / 2) < 1.0
            aim = None
            for _ in range(80):
                round_ = others(j)
                share = _sunk(p, round_)
                if aim is None and low <= share <= high:
                    break
                aim = aim or ("in" if share < low else "out")
                if (aim == "in" and share >= 0.22) or (aim == "out" and share <= 0.38):
                    break
                near = min(round_, key=lambda o: _inside(p["at"], o)) if aim == "in" else body
                way = [near["at"][k] - p["at"][k] for k in range(3)]
                if floor:
                    way[2] = 0.0
                dist = sum(v * v for v in way) ** 0.5
                if dist < 0.01:                              # right on another part's middle: it comes out upwards
                    if floor:
                        break
                    way, dist = [0.0, 0.0, -1.0], 1.0
                step = min(dist, max(_part_r(p))) * 0.08 if aim == "in" else max(_part_r(p)) * 0.12
                p["at"] = [p["at"][i] + way[i] / dist * step * (1 if aim == "in" else -1) for i in range(3)]
            else:
                if _sunk(p, others(j)) > high:               # still buried: it would only be lost inside, so leave it out
                    drop.add(j)
    for j, p in enumerate(parts):
        name = p.get("name") or p["kind"]
        if j in drop:
            notes.append(f"left out {name}: it was hidden inside")
        elif any(abs(a - b) > 0.5 for a, b in zip(p["at"], start[j])):
            notes.append(f"moved {name} so it joins properly")
    return [p for j, p in enumerate(parts) if j not in drop], notes


def seams(body, parts, tubes=(), per=6):
    """Points along each join between two parts (where one part's skin passes into another), for blending them in."""
    import math
    every = [body] + list(parts) + [_twin(p) for p in parts if _has_twin(p)]
    out = []
    for i, p in enumerate(every[1:], 1):
        if p["at"][0] < -0.01 and p.get("name", "").endswith("(mirror)"):
            continue                                        # the mirror copies the blend onto the twin by itself
        rest = every[:i] + every[i + 1:]
        edge = [q for q in _skin_points(p, 240) if any(0.9 < _inside(q, o) < 1.12 for o in rest)]
        if not edge:
            continue
        r = min(_part_r(p))
        picked = edge[:: max(1, len(edge) // per)][:per]
        out.append({"name": p.get("name", ""), "path": [[round(v, 2) for v in q] for q in picked],
                    "radius": round(max(2.0, min(12.0, r * 0.6)), 2)})
    for t in tubes:                                         # where a tube's root goes into the clay
        out.append({"name": t.get("name", ""), "path": [[round(v, 2) for v in t["path"][0]]],
                    "radius": round(max(2.0, min(12.0, t["thickness"])), 2)})
    _ = math
    return out


def clean_blueprint(got) -> dict:
    """Only real parts with sensible numbers, settled so they join; the toy kept on the floor."""
    body = got.get("body") if isinstance(got.get("body"), dict) else {}
    bsize, bat = _vec(body.get("size"), 3, 6, 160), _vec(body.get("at"), 3, -150, 200)
    if not bsize:
        raise ValueError("The plan for the big shapes didn't come back right. Press it again.")
    bat = bat or [0.0, 0.0, bsize[2] / 2]
    parts = []
    for p in (got.get("parts") or [])[:16]:
        if isinstance(p, dict) and p.get("kind") in PIECE_KINDS:
            at, size, turn = _vec(p.get("at"), 3, -150, 200), _vec(p.get("size"), 3, 3, 150), _vec(p.get("turn"), 3, -360, 360)
            ends = [q for q in (_vec(e, 3, -150, 200) for e in (p.get("ends") or [])[:2]) if q] if isinstance(p.get("ends"), list) else []
            if size and len(ends) == 2:                     # runs from one end to the other
                d = [ends[1][k] - ends[0][k] for k in range(3)]
                length = sum(v * v for v in d) ** 0.5
                if length >= 3:
                    at, turn = [(ends[0][k] + ends[1][k]) / 2 for k in range(3)], _turn_to(d)
                    size = [size[0], size[1], min(150.0, length)]
            if at and size:
                parts.append({"name": str(p.get("name") or p["kind"])[:40], "kind": p["kind"], "at": at, "size": size,
                              "turn": turn, "twin": bool(p.get("twin", True))})
    body = {"at": bat, "size": bsize}
    parts, notes = settle_parts(body, parts)
    tubes = []
    for t in (got.get("tubes") or [])[:6]:
        if not isinstance(t, dict):
            continue
        pts = [q for q in (_vec(x, 3, -150, 200) for x in (t.get("path") or [])[:6]) if q]
        thick = _num(t.get("thickness"), 3, 30, 6)
        if len(pts) < 2:
            continue
        everything = [body] + parts + [_twin(p) for p in parts if _has_twin(p)]
        near = min(everything, key=lambda o: _inside(pts[0], o))
        if _inside(pts[0], near) > 0.85:                    # the tube's root must be in the clay, not in the air
            c, f = near["at"], 0.85 / _inside(pts[0], near)
            goal = [c[k] + (pts[0][k] - c[k]) * f for k in range(3)]
            shift = [goal[k] - pts[0][k] for k in range(3)]
            pts = [[q[k] + shift[k] for k in range(3)] for q in pts]
            notes.append(f"moved {t.get('name') or 'a tube'} so it starts in the clay")
        tubes.append({"name": str(t.get("name") or "tube")[:40], "path": pts, "thickness": thick, "taper": bool(t.get("taper")),
                      "twin": bool(t.get("twin", False))})
    # the lowest clay sits on the floor
    lows = [body["at"][2] - body["size"][2] / 2] + [p["at"][2] - p["size"][2] / 2 for p in parts] \
        + [q[2] - t["thickness"] / 2 for t in tubes for q in t["path"]]
    lift = -min(lows)
    if abs(lift) > 0.01:
        body["at"][2] += lift
        for p in parts:
            p["at"][2] += lift
        for t in tubes:
            t["path"] = [[q[0], q[1], q[2] + lift] for q in t["path"]]
    covers = sorted({int(c) for c in (got.get("covers") or []) if isinstance(c, (int, float)) and 0 <= c < 40})
    return {"say": str(got.get("say", "")).strip()[:300], "body": body, "parts": parts, "tubes": tubes, "covers": covers,
            "seams": seams(body, parts, tubes), "notes": notes}


def blueprint(subject, steps=(), pictures=(), height=60, previous=None, views=(), frames=None) -> dict:
    """Plan every big shape of the toy at once (`pictures`: a target picture to match, if there is one). With `previous`
    (the blueprint as built) and `views` (pictures of it built: front, side, angle), it corrects that blueprint instead."""
    if not helper(picture=bool(pictures)) and not helper():
        raise ValueError("Sculpting by itself needs ChatGPT (connect it in Settings) or the local AI running.")
    plan = "\n".join(f"{i}. {s.get('title', '')}: {s.get('how', '')}" for i, s in enumerate(steps) if isinstance(s, dict))[:2500]
    prompt = (BLUEPRINT_RULES + f"\n\nThe toy: {subject or 'a toy'}, about {height} mm tall.\n"
              + ("Picture 1 is how the finished toy should look (the front on the left, the side on the right): match its "
                 "proportions and parts.\n" if pictures else "")
              + f"The plan's steps:\n{plan}\n\nWhat you know about sculpting:\n{_digest(subject + ' block out proportions')}\n\n")
    if previous and views:
        first = len(pictures) + 1
        prev = {k: previous.get(k) for k in ("body", "parts", "tubes", "covers")}
        prompt += (f"You already planned this blueprint and it has been built: {json.dumps(prev, ensure_ascii=False)[:5000]}\n"
                   f"Pictures {first} to {first + len(views) - 1} show it built: straight from the front (x across, z up), straight "
                   "from the side (y across with the front on the left, z up), and from an angle. The straight pictures show "
                   f"these mm ranges (same numbers as the blueprint): {json.dumps(frames or {})}.\n"
                   + ("Compare it with picture 1 part by part: the head's size against the body, where the ears sit and how big "
                      "they are, the limbs' length and angle, anything missing or extra. " if pictures else
                      "Look at it as a sculptor: proportions, anything floating, missing or out of place. ")
                   + "Then give the corrected blueprint in the same form (all the parts again, fixed). Keep what is right.\n"
                   "Say in one short plain sentence what you changed, then give the blueprint.")
    else:
        prompt += "Say in one short plain sentence what you'll build, then give the blueprint."
    got, who = _ask(prompt, BLUEPRINT_SCHEMA, picture=(list(pictures) + list(views)) or None)
    return {**clean_blueprint(got), "by": who}


def target_prompt(subject) -> str:
    return ("A reference sheet for a sculptor: the SAME toy shown twice side by side, on the left straight from the front, on "
            "the right straight from its right side, same size and height in both. It is a smooth unpainted light-grey clay "
            "sculpture with chunky rounded shapes, soft blended joins, a flat base, no thin parts, simple appealing "
            f"proportions, even soft studio light, plain white background, no text, no shadows on the background. The toy: {subject}.")
