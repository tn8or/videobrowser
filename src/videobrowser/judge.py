"""The clip judge: Claude looks at a few frames of each moment.

``videobrowser judge`` takes ``FRAMES`` frames spread over the file a
moment was cut to (the short or vertical the rating page plays), at most
``SIDE`` pixels on the long side, and asks a Claude model (``claude-haiku-5-5``
by default, ``--model claude-sonnet-5-5`` for a sharper eye) what happens in
it: a score from 0 to 10 and a few fixed yes/no labels (``LABELS``), plus a
one-line reason for the rating page.

The answers live in their own table in the ratings database
(``judgments``), keyed by moment, model and ``PROMPT_VERSION``, so a moment
is judged once per model and prompt and a rescan (which rewrites a moment's
features) does not lose them. ``learn.py`` merges them into a moment's
features when it reads them (``attach``): ``judge_score`` and one input per
label. A moment nobody judged counts as an average one there.

The prompt knows nothing of the votes, so the judge stays an outside
opinion and the day-held-out check of the learned score stays honest.

``--dry-run`` reads the frames and prints what the run would cost, with no
key and without the ``anthropic`` package (optional extra ``judge``). The
key comes from ``ANTHROPIC_API_KEY`` or, failing that, the file
``~/.videobrowser/anthropic_key``.
"""

from __future__ import annotations

import base64
import json
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_MODEL = "claude-haiku-5-5"
MODELS = ("claude-haiku-5-5", "claude-sonnet-5-5")
# Bump when the prompt or the labels change: older answers are then not
# used and the moments are judged again.
PROMPT_VERSION = 1
FRAMES = 4
SIDE = 640
JPEG_QUALITY = 80
MAX_TOKENS = 4000
EFFORT = "low"
WORKERS = 4
# USD per million tokens (input, output), 2026-11 list prices.
PRICES = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.00, 10.00)}
# Answer size with low effort thinking (110-170 seen), for the estimate.
EST_OUTPUT_TOKENS = 150
PROMPT_TOKENS = 700
# (input, output) tokens the budget sets aside for a call that has not
# answered yet, a little over the most seen (2289, 570).
RESERVE_TOKENS = (2500, 600)
KEY_FILE = Path.home() / ".videobrowser" / "anthropic_key"
KIND_ORDER = ("short", "vertical", "horizontal")

KINDS = (
    "overtaking", "being_overtaken", "following_close", "group_battle", "cornering_lean",
    "slide_or_wobble", "crash_or_off_track", "kerb_action", "straight_nothing_happening",
    "empty_track", "pit_or_paddock", "unclear",
)
# label -> question. Fixed beforehand (not picked by trying them against
# the votes): what a track-day rider's highlight reel turns on.
LABELS: dict[str, str] = {
    "rider_close": "another rider is close to the camera bike (a few bike lengths or less) in at least one frame",
    "overtake": "a pass happens or is clearly under way: the camera bike passes a rider or is passed",
    "deep_lean": "the camera bike or a rider in view leans deep into a corner, knee near or on the ground",
    "incident": "a crash, a slide, a run wide onto kerb, grass or gravel, or another rider going off",
    "nothing_happening": "nothing to watch: an empty straight, the pit lane, the paddock or a parked bike",
}
# Inputs for learn.py: the score (0..1) and one 0/1 per label.
FEATURES = ("judge_score", *(f"judge_{name}" for name in LABELS))

SYSTEM = (
    "You judge short clips from motorcycle track days, filmed by GoPros on the rider's own bike "
    "(front or rear facing) and turned into highlight clips. You see a few frames spread evenly over "
    "one clip, in order, each marked with its time in the clip. Judge what happens across the clip, "
    "not one frame: a rider growing or shrinking between frames means closing in or dropping back.\n\n"
    "score: 0 to 10, how much a track-day rider would want this clip in a highlight reel. "
    "0-2: nothing happens (empty track, straight, pit lane, paddock, a blurry or blocked picture). "
    "3-5: ordinary riding, a rider far ahead, a corner alone. "
    "6-8: close riding, a pass, a group, a deep lean with someone near. "
    "9-10: a clear overtake or a battle up close, a crash or a big moment.\n"
    "kind: the one word that best names the clip.\n"
    "Each yes/no label is true only when the frames show it.\n"
    "reason: one short sentence on what you see that sets the score."
)


def schema() -> dict:
    """The JSON schema of an answer (structured output)."""
    props: dict = {
        "score": {"type": "integer", "description": "0 to 10"},
        "kind": {"type": "string", "enum": list(KINDS)},
        **{name: {"type": "boolean", "description": text} for name, text in LABELS.items()},
        "reason": {"type": "string"},
    }
    return {
        "type": "object", "properties": props,
        "required": ["score", "kind", *LABELS, "reason"], "additionalProperties": False,
    }


TABLE = """
CREATE TABLE IF NOT EXISTS judgments (
    clip_key TEXT NOT NULL,
    model TEXT NOT NULL,
    prompt_version INTEGER NOT NULL,
    -- The file the frames came from, and their times in it (s).
    source TEXT,
    frames TEXT,
    -- The answer (JSON, see judge.schema); NULL when it failed or was refused.
    answer TEXT,
    error TEXT,
    input_tokens INTEGER,
    output_tokens INTEGER,
    judged_at TEXT NOT NULL,
    PRIMARY KEY (clip_key, model, prompt_version)
);
"""


def ensure_table(conn: sqlite3.Connection) -> None:
    conn.executescript(TABLE)


# --- frames ----------------------------------------------------------------


def frame_times(duration: float, n: int = FRAMES) -> list[float]:
    """*n* times evenly inside a clip of *duration* seconds (midpoints of
    equal slices, so no black first or last frame)."""
    if duration <= 0:
        return [0.0]
    return [round(duration * (i + 0.5) / n, 2) for i in range(n)]


def read_frames(path: Path, n: int = FRAMES, side: int = SIDE) -> tuple[list[tuple[float, bytes, int, int]], float]:
    """([(time, jpeg, width, height)], duration) of *n* frames of *path*."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"cannot open {path}")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
        duration = count / fps if fps > 0 else 0.0
        out = []
        for t in frame_times(duration, n):
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
            ok, image = cap.read()
            if not ok:
                continue
            h, w = image.shape[:2]
            scale = min(1.0, side / max(h, w))
            if scale < 1.0:
                image = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
            ok, jpg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            if ok:
                out.append((t, jpg.tobytes(), image.shape[1], image.shape[0]))
        return out, duration
    finally:
        cap.release()


def image_tokens(width: int, height: int) -> int:
    """Roughly what an image costs in input tokens."""
    return max(1, round(width * height / 750))


# --- the call ----------------------------------------------------------------


def api_key() -> str | None:
    key = os.environ.get("ANTHROPIC_API_KEY")
    if key:
        return key.strip()
    if KEY_FILE.is_file():
        text = KEY_FILE.read_text(encoding="utf-8").strip()
        return text or None
    return None


def make_client():
    """An ``anthropic.Anthropic`` client; raises RuntimeError with what to do
    when the package or the key is missing."""
    try:
        import anthropic
    except ImportError as exc:
        raise RuntimeError('the anthropic package is not installed: pip install -e ".[judge]"') from exc
    key = api_key()
    if key:
        return anthropic.Anthropic(api_key=key)
    if os.environ.get("ANTHROPIC_AUTH_TOKEN") or os.environ.get("ANTHROPIC_PROFILE"):
        return anthropic.Anthropic()
    raise RuntimeError(f"no API key: set ANTHROPIC_API_KEY or put the key in {KEY_FILE}")


def request(model: str, frames: list[tuple[float, bytes, int, int]], theme: str | None = None) -> dict:
    """The Messages API request for one moment."""
    content: list[dict] = []
    for t, jpg, _, _ in frames:
        content.append({"type": "text", "text": f"Frame at {t:.1f} s:"})
        content.append(
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.b64encode(jpg).decode("ascii")}}
        )
    content.append({"type": "text", "text": "Judge this clip."})
    return {
        "model": model,
        "max_tokens": MAX_TOKENS,
        "system": SYSTEM,
        "messages": [{"role": "user", "content": content}],
        "output_config": {"effort": EFFORT, "format": {"type": "json_schema", "schema": schema()}},
    }


def parse(response) -> tuple[dict | None, str | None]:
    """(answer, None) or (None, why not) from a Messages API response."""
    if response.stop_reason == "refusal":
        return None, "refused"
    if response.stop_reason == "max_tokens":
        return None, "cut off (max_tokens)"
    text = next((b.text for b in response.content if getattr(b, "type", None) == "text"), None)
    if not text:
        return None, f"no answer ({response.stop_reason})"
    try:
        answer = json.loads(text)
    except json.JSONDecodeError:
        return None, "answer was not JSON"
    answer["score"] = max(0, min(10, int(answer.get("score", 0))))
    return answer, None


# --- what to judge ------------------------------------------------------------


@dataclass
class Todo:
    key: str
    theme: str | None
    path: Path
    voted: bool


def best_file(rows: list[tuple[str, str]]) -> Path | None:
    """Of a moment's (kind, path) files, the first that exists of the kind
    the rating page shows first."""
    for kind in KIND_ORDER:
        for k, p in sorted(rows):
            if k == kind and Path(p).is_file():
                return Path(p)
    for _, p in sorted(rows):
        if Path(p).is_file():
            return Path(p)
    return None


def todo(db, model: str, voted_only: bool = False, days: list[str] | None = None, force: bool = False) -> tuple[list[Todo], int]:
    """(moments to judge with *model*, moments with no file on this machine).
    Voted moments first, so a run that is stopped early has judged the ones
    training needs."""
    ensure_table(db.conn)
    done = {
        r[0] for r in db.conn.execute(
            "SELECT clip_key FROM judgments WHERE model = ? AND prompt_version = ? AND answer IS NOT NULL",
            (model, PROMPT_VERSION),
        )
    }
    voted = {
        r[0] for r in db.conn.execute(
            """
            SELECT clip_key FROM (
                SELECT clip_key, vote, inherited_from, ROW_NUMBER() OVER (
                    PARTITION BY clip_key ORDER BY voted_at DESC, id DESC) AS n FROM votes
            ) WHERE n = 1 AND vote != 0 AND inherited_from IS NULL
            """
        )
    }
    files: dict[str, list[tuple[str, str]]] = {}
    for r in db.conn.execute("SELECT clip_key, kind, path FROM clip_files WHERE machine_id = ?", (db.machine_id,)):
        files.setdefault(r[0], []).append((r[1], r[2]))
    out, missing = [], 0
    for r in db.conn.execute("SELECT clip_key, theme, date_label FROM clips ORDER BY date_label, utc_start"):
        key = r[0]
        if days and r[2] not in days:
            continue
        if voted_only and key not in voted:
            continue
        if key in done and not force:
            continue
        path = best_file(files.get(key, []))
        if path is None:
            missing += 1
            continue
        out.append(Todo(key, r[1], path, key in voted))
    out.sort(key=lambda t: not t.voted)
    return out, missing


def estimate(items: list[Todo], model: str, sample: int = 5) -> dict:
    """What judging *items* would cost, from the frame sizes of a few."""
    sizes = []
    for item in items[:sample]:
        try:
            frames, _ = read_frames(item.path)
        except OSError:
            continue
        if frames:
            sizes.append(sum(image_tokens(w, h) for _, _, w, h in frames))
    per_images = sum(sizes) / len(sizes) if sizes else FRAMES * image_tokens(SIDE, SIDE * 9 // 16)
    per_in = per_images + PROMPT_TOKENS
    price_in, price_out = PRICES.get(model, PRICES["claude-sonnet-5-5"])
    usd = len(items) * (per_in * price_in + EST_OUTPUT_TOKENS * price_out) / 1e6
    return {
        "moments": len(items), "model": model, "input_tokens_each": round(per_in),
        "output_tokens_each": EST_OUTPUT_TOKENS, "usd": round(usd, 2),
    }


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def judge_one(client, model: str, item: Todo) -> tuple:
    """The judgments row for *item* (errors stored, not raised)."""
    frames, error, answer, tin, tout = [], None, None, None, None
    try:
        frames, _ = read_frames(item.path)
        if not frames:
            raise OSError("no frames read")
        response = client.messages.create(**request(model, frames, item.theme))
        tin, tout = response.usage.input_tokens, response.usage.output_tokens
        answer, error = parse(response)
    except Exception as exc:  # one bad file or call must not stop the run
        error = f"{type(exc).__name__}: {exc}"[:500]
    return (
        item.key, model, PROMPT_VERSION, str(item.path), json.dumps([t for t, *_ in frames]),
        json.dumps(answer, sort_keys=True) if answer is not None else None, error, tin, tout, _now(),
    )


def run(db, client, model: str, items: list[Todo], workers: int = WORKERS, budget_usd: float | None = None, log=print) -> dict:
    """Judge *items*, storing each answer as it comes. A call is only
    started when *budget_usd* has room for it and for every call still
    running, each at ``RESERVE_TOKENS`` (or the dearest so far)."""
    ensure_table(db.conn)
    price_in, price_out = PRICES.get(model, PRICES["claude-sonnet-5-5"])
    spent = 0.0
    reserve = (RESERVE_TOKENS[0] * price_in + RESERVE_TOKENS[1] * price_out) / 1e6
    done = failed = 0
    tokens_in = tokens_out = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        pending = iter(items)
        futures = []

        def fill() -> None:
            while len(futures) < max(1, workers) * 4:
                if budget_usd is not None and spent + (len(futures) + 1) * reserve > budget_usd:
                    return
                item = next(pending, None)
                if item is None:
                    return
                futures.append(pool.submit(judge_one, client, model, item))

        fill()
        while futures:
            row = futures.pop(0).result()
            db.conn.execute(
                # A failed try (--force) never replaces an answer we have.
                "INSERT INTO judgments(clip_key, model, prompt_version, source, frames, answer, error, "
                "input_tokens, output_tokens, judged_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(clip_key, model, prompt_version) DO UPDATE SET source = excluded.source, "
                "frames = excluded.frames, answer = excluded.answer, error = excluded.error, "
                "input_tokens = excluded.input_tokens, output_tokens = excluded.output_tokens, "
                "judged_at = excluded.judged_at WHERE excluded.answer IS NOT NULL OR judgments.answer IS NULL",
                row,
            )
            db.conn.commit()
            tokens_in += row[7] or 0
            tokens_out += row[8] or 0
            spent = (tokens_in * price_in + tokens_out * price_out) / 1e6
            reserve = max(reserve, ((row[7] or 0) * price_in + (row[8] or 0) * price_out) / 1e6)
            if row[5] is not None:
                done += 1
            else:
                failed += 1
                log(f"judge: {row[0]} failed: {row[6]}")
            if (done + failed) % 25 == 0:
                log(f"judge: {done + failed}/{len(items)} done, ${spent:.3f} so far")
            fill()
    if done + failed < len(items):
        log(f"judge: stopped at the ${budget_usd:g} budget, {len(items) - done - failed} moment(s) left")
    return {"judged": done, "failed": failed, "input_tokens": tokens_in, "output_tokens": tokens_out, "usd": round(spent, 4)}


# --- reading the answers back ----------------------------------------------


def answers(conn: sqlite3.Connection, model: str | None = None) -> dict[str, dict]:
    """clip_key -> answer of the current prompt. *model*: that model's
    answers; None: the model in use (``model_in_use``). One model only:
    two models score on their own scales, so mixing them would make "which
    model judged it" an input."""
    try:
        rows = conn.execute(
            "SELECT clip_key, model, answer FROM judgments WHERE prompt_version = ? AND answer IS NOT NULL",
            (PROMPT_VERSION,),
        ).fetchall()
    except sqlite3.OperationalError:  # no judgments table yet
        return {}
    if model is None:
        counts: dict[str, int] = {}
        for _, m, _ in rows:
            counts[m] = counts.get(m, 0) + 1
        model = model_in_use(counts)
    return {key: {**json.loads(text), "model": m} for key, m, text in rows if m == model}


def model_in_use(counts: dict[str, int]) -> str | None:
    """The model whose answers count: the one that judged the most moments,
    the later in ``MODELS`` (Sonnet) on a tie."""
    if not counts:
        return None
    rank = {m: i for i, m in enumerate(MODELS)}
    return max(counts, key=lambda m: (counts[m], rank.get(m, -1)))


def features_of(answer: dict) -> dict[str, float]:
    """learn.py's inputs from an answer."""
    out = {"judge_score": float(answer.get("score", 0)) / 10.0}
    for name in LABELS:
        out[f"judge_{name}"] = 1.0 if answer.get(name) else 0.0
    return out


def attach(features: dict, answer: dict | None) -> dict:
    """*features* with the judge's inputs added (unchanged without an answer)."""
    if not answer:
        return features
    return {**features, **features_of(answer)}


# --- does it help? -----------------------------------------------------------


def evaluate(db, model: str | None = None) -> list[str]:
    """Lines on how well the answers predict the votes: the raw score's AUC
    within each day (no training at all), each label's, and the learned
    score's day-held-out AUC with and without the judge, on the same votes."""
    import numpy as np

    from videobrowser import learn

    judged = answers(db.conn, model)
    feats, y, w, days, tags = learn.training_rows(db, model)
    pairs = learn.comparison_set(db, model)
    has = np.array([bool(f.get("judge_score") is not None) for f in feats])
    lines = [f"{int(has.sum())} of {len(y)} voted moments judged ({len(judged)} moments in all)"]
    if has.sum() >= 10:
        d = np.array(days)
        score = np.array([f.get("judge_score", 0.0) for f in feats])
        auc = learn._within_day_auc(y[has], score[has], d[has])
        lines.append(f"judge score alone, AUC within days: {auc:.3f}" if auc is not None else "judge score alone: too few")
        for name in LABELS:
            v = np.array([f.get(f"judge_{name}", 0.0) for f in feats])
            a = learn._within_day_auc(y[has], v[has], d[has])
            share = v[has].mean()
            lines.append(f"  {name}: yes on {share:.0%}, AUC within days {a:.3f}" if a is not None else f"  {name}: too few")
    old = learn.USE_JUDGE
    try:
        for use in (False, True):
            learn.USE_JUDGE = use
            cv = learn.cross_validate(feats, y, w, days, pairs=pairs, tags=tags)
            lines.append(
                f"learned score {'with' if use else 'without'} the judge: AUC on unseen days {cv.get('cv_auc')}, "
                f"accuracy {cv.get('cv_accuracy')}"
            )
        if 10 <= has.sum() < len(y):
            idx = np.flatnonzero(has)
            sub = lambda xs: [xs[i] for i in idx]  # noqa: E731
            for use in (False, True):
                learn.USE_JUDGE = use
                cv = learn.cross_validate(sub(feats), y[idx], w[idx], sub(days), pairs=pairs, tags=sub(tags))
                lines.append(
                    f"  judged moments only, {'with' if use else 'without'}: AUC on unseen days {cv.get('cv_auc')}"
                )
    finally:
        learn.USE_JUDGE = old
    return lines
