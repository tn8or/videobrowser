"""Claude writes the reels' texts and picks their looks.

``videobrowser reels --claude`` sends one request for the whole run: a strip
of ``FRAMES`` frames per clip, reel by reel. One request, so that Claude can
keep the reels apart from each other. Back comes a ``captions.Text`` per reel:
the caption, maybe a punchline, a text to post it with, and the look.

Captions used before are kept in ``OUT/reels/tekster.json`` and sent along, so
a new run does not tell the same jokes. The key is the judge's
(``judge.make_client``).
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

from videobrowser.captions import CAPTIONS, GRADES, LOOKS, PLACES, Text
from videobrowser.cuts import Piece
from videobrowser.judge import make_client

MODEL = "claude-opus-5-5"
# USD per million tokens (input, output), 2026-11 list prices.
PRICE = (4.00, 20.00)
MAX_TOKENS = 16000
FRAMES = 3
FRAME_HEIGHT = 480
USED_FILE = "tekster.json"
USED_MAX = 80

SYSTEM = (
    "You write the on-screen text for short vertical videos (Instagram Reels) from a hobby rider's motorcycle "
    "track days. The rider is an amateur, filming with GoPros on the bike, and posts as himself, in English.\n\n"
    "His voice: dry, warm, self-deprecating, understated British-flavoured English. He is the butt of the joke, "
    "never the other riders. Plain words, short sentences. This line is his own and sets the tone: "
    "\"Completely happy spending stupid amounts of money being a bit slower than average at my hobby\". "
    "No hype, no motivational lines, no clichés about adrenaline or living life, no questions to the viewer, "
    "no exclamation marks, no emojis, no em dashes.\n\n"
    "You see each reel as its clips in order, each clip as one strip of frames, first to last. Work out what "
    "happens. Some cameras look back: when you see another bike's front wheel and the rider's visor, they are "
    "behind him, and if they grow and slide out of the picture they have overtaken him. When you see their back, they are "
    "ahead. The text must be true of every clip in its reel, so when you are not sure who passes whom, write "
    "something that holds either way. Never state facts you cannot see (place, speed, lap times, names, results, "
    "what bike it is), never invent what he did before or after (evenings of editing, buying or fitting things, "
    "what somebody told him), never mention a rider's number or looks, and never joke about a crash or a fall.\n\n"
    "For each reel:\n"
    "caption: on screen the whole time. At most 14 words, fewer is better. It should make a stranger smile "
    "without knowing anything about motorcycles.\n"
    "punchline: usually empty. At most 8 words, shown under the caption three seconds in, when the joke is "
    "better with a pause. About one reel in three.\n"
    "post: the text posted with the video, one to three short sentences that add something and do not repeat "
    "the caption, then a blank line and 4 to 6 general lower-case track day hashtags, no brands.\n"
    "look: the lettering. outline: plain white. label: black on white plates. loud: big capitals, for very short "
    "texts. story: white italic serif, for wry lines. typed: typewriter on dark plates, deadpan.\n"
    "place: low (on the tarmac, the normal choice), or high when the lower part is busy and the sky is empty.\n"
    "grade: the colours. natural, vivid, warm, cold, or mono (black and white).\n"
    "The reels are posted one after another on the same profile: give each its own idea, its own sentence shape "
    "and its own look, and spread the looks and grades. At most one reel in five is mono."
)


def schema(names: list[str]) -> dict:
    props = {
        "name": {"type": "string", "enum": names},
        "caption": {"type": "string"}, "punchline": {"type": "string"}, "post": {"type": "string"},
        "look": {"type": "string", "enum": list(LOOKS)},
        "place": {"type": "string", "enum": list(PLACES)},
        "grade": {"type": "string", "enum": list(GRADES)},
    }
    reel = {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}
    return {
        "type": "object", "properties": {"reels": {"type": "array", "items": reel}},
        "required": ["reels"], "additionalProperties": False,
    }


def strip(piece: Piece) -> bytes:
    """``FRAMES`` frames spread over *piece*, side by side, as a jpeg."""
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(str(piece.path))
    frames = []
    try:
        for i in range(FRAMES):
            cap.set(cv2.CAP_PROP_POS_MSEC, (piece.start + piece.duration * (i + 0.5) / FRAMES) * 1000)
            ok, image = cap.read()
            if ok:
                h, w = image.shape[:2]
                frames.append(cv2.resize(image, (round(w * FRAME_HEIGHT / h), FRAME_HEIGHT), interpolation=cv2.INTER_AREA))
    finally:
        cap.release()
    if not frames:
        raise RuntimeError(f"cannot read {piece.path}")
    ok, jpg = cv2.imencode(".jpg", np.hstack(frames), [cv2.IMWRITE_JPEG_QUALITY, 80])
    return jpg.tobytes()


def request(reels, used: list[str], own: list[str] | None = None) -> dict:
    """The request for *reels* (``reels.Reel``). *own*: captions already
    decided, the reels taking turns; only the rest is then asked for."""
    content: list[dict] = []
    for i, reel in enumerate(reels):
        line = f"Reel {reel.name}, {len(reel.clips)} clips, {reel.duration:.0f} s"
        if own:
            line += f". Its caption is fixed, repeat it as it is and leave the punchline empty: {own[i % len(own)]}"
        content.append({"type": "text", "text": line})
        for c in reel.clips:
            data = base64.b64encode(strip(c.piece)).decode("ascii")
            content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}})
    avoid = [*(t for texts in CAPTIONS.values() for t in texts), *used]
    content.append({
        "type": "text",
        "text": "Already used, so do not reuse these or their jokes:\n" + "\n".join(f"- {t}" for t in avoid)
        + "\n\nWrite the text for every reel above.",
    })
    return {
        "model": MODEL,
        "max_tokens": MAX_TOKENS,
        "system": SYSTEM,
        "messages": [{"role": "user", "content": content}],
        "output_config": {
            "effort": "medium", "format": {"type": "json_schema", "schema": schema([r.name for r in reels])},
        },
        # A frame the safety check turns down is tried on another model.
        "betas": ["server-side-fallback-2026-07-01"],
        "fallbacks": "default",
    }


def parse(response, names: list[str]) -> dict[str, Text]:
    if response.stop_reason != "end_turn":
        raise RuntimeError(f"Claude wrote no texts ({response.stop_reason})")
    answer = json.loads(next(b.text for b in response.content if b.type == "text"))
    out = {}
    for r in answer["reels"]:
        fields = {k: v.strip() for k, v in r.items() if k != "name"}
        if fields["caption"]:
            out[r["name"]] = Text(**fields)
    if missing := [n for n in names if n not in out]:
        raise RuntimeError(f"Claude wrote no text for {', '.join(missing)}")
    return out


def used_captions(folder: Path) -> list[str]:
    path = folder / USED_FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []


def remember(folder: Path, captions: list[str]) -> None:
    kept = [c for c in used_captions(folder) if c not in captions] + captions
    (folder / USED_FILE).write_text(json.dumps(kept[-USED_MAX:], indent=1, ensure_ascii=False), encoding="utf-8")


def write(reels, used: list[str], own: list[str] | None = None, client=None, log=print) -> dict[str, Text]:
    """A text per reel name. Raises RuntimeError when there is none to have."""
    client = client or make_client()
    import anthropic

    try:
        response = client.beta.messages.create(**request(reels, used, own))
    except anthropic.APIError as exc:
        raise RuntimeError(f"Claude API: {exc}") from exc
    cost = (response.usage.input_tokens * PRICE[0] + response.usage.output_tokens * PRICE[1]) / 1e6
    log(f"Claude wrote the texts for ${cost:.2f}")
    texts = parse(response, [r.name for r in reels])
    for i, r in enumerate(reels):
        if own:
            texts[r.name].caption, texts[r.name].punchline = own[i % len(own)], ""
    return texts
