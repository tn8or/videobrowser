"""``videobrowser rate``: a local page for voting on the cut moments.

A small web server on this machine (``127.0.0.1`` by default) serves one
page plus the moments' video files straight from disk, and opens the
browser. It needs no network and loads nothing from the internet. Votes and
tags go to the ratings database (``ratings.py``).

On the page: ↑/K up, ↓/J down, 0 clears, →/space next, ← back, 1-9 toggle
the quick tags, which can also be clicked with the mouse. The tag "not
together" says a moment's cameras do not belong together (wrong sync), and
the next ``shorts`` run leaves the other camera out. By default it
goes in rounds of 15 unrated moments, mostly from the days with the fewest
up/down votes so far (the score is learned within days), spread across each
day's score and shown in random order, leaving out what the clip judge
scored 0 or 1 and preferring moments it and the learned score disagree on; then the score is re-weighed
from the votes (``learn.py``) and the next round drawn. Stopping the server re-weighs once more.

"A vs B" shows two moments of one day side by side: ← the left one is
better, → the right one, ↓ or = they are as good, space skips. The pairs are
the ones the model is least sure how to order (``draw_pairs``): close
scores, and pictures unlike any voted moment's. The answers go to the
ratings database (``ratings.compare``) and train the score with the votes.

Only files the ratings database lists for this machine are served, and only
by their place in a moment's file list, so the page cannot be used to read
other files. POSTs must be JSON, which a page on another site cannot send
here without the browser asking first.
"""

from __future__ import annotations

import hashlib
import json
import mimetypes
import random
import re
import sqlite3
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from videobrowser.ratings import (
    BAD_PICTURE,
    CRASH_SEEN,
    NOT_TOGETHER,
    PADDOCK,
    UPSIDE_DOWN,
    WRONG_CAMERA,
    WRONG_THEME,
    RatingsDB,
)

DEFAULT_PORT = 8765
# ``NOT_TOGETHER``: the moment's cameras do not show the same seconds (wrong
# sync); the next ``shorts`` run leaves the other camera out. "wrong theme":
# the detector named it wrong (e.g. catching up while the others pull away),
# which the up/down vote on the clip itself says nothing about.
# ``UPSIDE_DOWN``: the next ``shorts`` run turns that recording round.
DEFAULT_TAGS = (
    "great", "boring", PADDOCK, WRONG_CAMERA, BAD_PICTURE, NOT_TOGETHER, WRONG_THEME, UPSIDE_DOWN, CRASH_SEEN
)
# Which files show a moment, best first: a short's pieces show every camera.
KIND_ORDER = ("short", "vertical", "horizontal")
ORDERS = ("rounds", "time", "score", "uncertain", "tags")
# A round of A-vs-B pairs, then the score is re-weighed.
PAIR_ROUND = 10
# Pairs drawn per moment's neighbours in its day's score order.
PAIR_REACH = 3
# How much "unlike anything voted" counts against a close score: a pair whose
# pictures are new is worth asking about even if the scores are further apart.
NOVELTY_WEIGHT = 0.5
# A round: this many unrated moments, drawn at random across the score
# (one from each equal band of it) and shown in random order. After each
# round the score is re-weighed (``reweigh``) and the next round drawn with it.
ROUND_SIZE = 15
# Rounds leave out moments the clip judge gave at most this many points of
# ten: none of the first 26 of them got an up vote. Time, score and
# uncertain order still show them.
SKIP_JUDGED = 1
# Each of a round's picks is the one of this many random moments that Claude
# and the learned score disagree on most: there your vote settles something.
DISAGREE_FROM = 3
SMALL_DAY = 8  # moments (rated or not) a day needs to count in full when drawing a round
# Two moments on one recording show the same footage when they overlap by
# at least this share of the shorter one. Lower than ``themes.dedupe``'s
# half: that keeps two 6 s action windows 3 s apart, and a kneepuck at the
# file's start beside the next one, which are the same pictures to rate.
SAME_FOOTAGE_OVERLAP = 0.3
CHUNK = 1 << 20
# How much of a file ``_identity`` reads. Size and mtime are not enough: a
# camera card stores times in 2 s steps, and this machine's clock only moves
# a timestamp every few milliseconds, so two different clips of one length
# written together share both. Copies made with ``copy2`` keep the bytes.
_SAMPLE = 65536
# (path, size, mtime_ns) -> identity, so a vote does not re-read every file.
_identity_cache: dict[tuple, tuple] = {}
_REWEIGH_LOCK = threading.Lock()


def list_moments(
    db: RatingsDB,
    day: str | None = None,
    theme: str | None = None,
    unrated: bool = False,
    order: str = "time",
    under: Path | None = None,
) -> list[dict]:
    """Moments with at least one file on this machine that still exists,
    each with its latest vote, tags and the files to show."""
    rows = db.conn.execute(
        """
        SELECT c.*, v.vote AS vote, v.tags AS tags FROM clips c
        LEFT JOIN (
            SELECT clip_key, vote, tags, ROW_NUMBER() OVER (
                PARTITION BY clip_key ORDER BY voted_at DESC, id DESC
            ) AS n FROM votes
        ) v ON v.clip_key = c.clip_key AND v.n = 1
        """
    ).fetchall()
    files: dict[str, list[tuple[str, str, float | None, str | None]]] = {}
    for f in db.conn.execute(
        "SELECT clip_key, kind, path, start, recording_id FROM clip_files WHERE machine_id = ? ORDER BY path",
        (db.machine_id,),
    ):
        files.setdefault(f["clip_key"], []).append((f["kind"], f["path"], f["start"], f["recording_id"]))
    under = under.resolve() if under is not None else None
    tagset = _tagset(db)
    copied = db.copies()
    from videobrowser.judge import answers as judge_answers

    judged = judge_answers(db.conn)
    out = []
    for row in rows:
        if row["recording_id"] in copied:  # the same footage is shown from its original
            continue
        if day and row["date_label"] != day:
            continue
        vote = row["vote"] or 0
        shown = _shown_files(files.get(row["clip_key"], []), under)
        if not shown:
            continue
        out.append(
            {
                "_same": {_identity(f[1]) for _, f in shown},
                "key": row["clip_key"],
                "day": row["date_label"],
                "recording": row["recording_id"],
                "theme": row["theme"],
                "camera": row["camera"],
                "t_start": row["t_start"],
                "t_end": row["t_end"],
                "utc_start": row["utc_start"],
                "score": row["heuristic_score"],
                "model_score": row["model_score"],
                "why": json.loads(row["why"] or "[]") if "why" in row.keys() else [],
                "features": json.loads(row["features"] or "{}"),
                "vote": vote,
                "tags": json.loads(row["tags"] or "[]"),
                "explore": any(str(w).startswith("explore:") for w in json.loads(row["why"] or "[]")),
                "guess": _guess(tagset, row["features"]),
                "judge": _judge_view(judged.get(row["clip_key"])),
                "files": [
                    {
                        "n": i, "kind": kind, "name": Path(path).name, "start": start,
                        "recording": file_recording(row, Path(path).name, rid),
                    }
                    for i, (kind, path, start, rid) in shown
                ],
            }
        )
    # Grouped before the theme and unrated filters: a group counts as rated
    # once any of its moments is, whichever way that vote came in.
    out = group_same_footage(out)
    if theme:
        out = [m for m in out if theme in m["themes"]]
    if unrated:
        out = [m for m in out if m["vote"] == 0]
    if order == "score":
        out.sort(key=lambda m: (-(m["score"] or 0.0), m["day"], m["utc_start"]))
    elif order == "uncertain":
        # Moments the model is least sure of teach it most; without a model
        # yet, plain time order.
        out.sort(
            key=lambda m: (
                abs(m["model_score"] - 0.5) if m["model_score"] is not None else 1.0,
                m["day"],
                m["utc_start"],
            )
        )
    else:
        out.sort(key=lambda m: (m["day"], m["utc_start"], m["theme"]))
    return out


_text_model = None


def _text_vector(text: str):
    """*text* in the pictures' space, the model loaded on the first search
    (None without the pictures extra)."""
    global _text_model
    if _text_model is None:
        from videobrowser.pictures import DEFAULT_MODEL, load_model
        from videobrowser.pipeline import pick_device

        _text_model = load_model(DEFAULT_MODEL, pick_device("auto")) or False
    return _text_model.encode_text([text])[0] if _text_model else None


def _tagset(db: RatingsDB):
    """The quick-tag models of the learned score in use (``tags.py``), None
    before there are any."""
    from videobrowser.learn import current

    try:
        found = current(db)
    except (ValueError, KeyError, sqlite3.Error):
        return None
    return found[1].tagset if found else None


def _judge_view(answer: dict | None) -> dict | None:
    """What the clip judge (``judge.py``) said, for the page."""
    if not answer:
        return None
    from videobrowser.judge import LABELS

    return {
        "score": answer.get("score"), "kind": answer.get("kind"), "reason": answer.get("reason"),
        "model": answer.get("model"), "labels": [n.replace("_", " ") for n in LABELS if answer.get(n)],
    }


def _guess(tagset, features: str | None) -> dict[str, float]:
    """{tag: probability} the picture gives a moment, the likely ones only
    (``tags.SHOW_FROM``), most likely first."""
    from videobrowser.tags import SHOW_FROM

    if tagset is None:
        return {}
    probs = tagset.predict(json.loads(features or "{}"))
    return dict(sorted(((t, p) for t, p in probs.items() if p >= SHOW_FROM), key=lambda tp: -tp[1]))


def _identity(path: str) -> tuple[int, int, str]:
    """Size, mtime and a sample of the bytes. The same for every copy
    ``copy2`` made of one scan clip, and not for two different clips that
    happen to share a size and a timestamp."""
    st = Path(path).stat()
    key = (path, st.st_size, st.st_mtime_ns)
    cached = _identity_cache.get(key)
    if cached is not None:
        return cached
    ident = (st.st_size, st.st_mtime_ns, _byte_sample(path, st.st_size))
    _identity_cache[key] = ident
    return ident


def _byte_sample(path: str, size: int) -> str:
    """A hash of the start and end of *path*. Cheap next to a video, and
    enough to tell two clips apart."""
    with open(path, "rb") as f:
        head = f.read(_SAMPLE)
        tail = b""
        if size > _SAMPLE:
            f.seek(size - _SAMPLE)
            tail = f.read(_SAMPLE)
    return hashlib.sha1(head + tail).hexdigest()


def _same_footage(a: dict, b: dict) -> bool:
    """Whether *a* and *b* show the same footage: they share a file (the
    same scan clip copied into two shorts), or they lie on the same
    recording and overlap by ``SAME_FOOTAGE_OVERLAP`` of the shorter one."""
    if a["day"] != b["day"]:
        return False
    if a["_same"] & b["_same"]:
        return True
    if a["recording"] != b["recording"]:
        return False
    inter = min(a["t_end"], b["t_end"]) - max(a["t_start"], b["t_start"])
    return inter > 0 and inter >= SAME_FOOTAGE_OVERLAP * min(a["t_end"] - a["t_start"], b["t_end"] - b["t_start"])


def group_same_footage(moments: list[dict]) -> list[dict]:
    """One entry per piece of footage. A moment can be cut under several
    themes (a kneepuck inside a duel), as a short and as vertical and
    landscape clips, and a short copies the whole scan clip for each moment
    in it, so several moments a few seconds apart show the same file. The
    page shows each such group once: the member with the most cameras, then
    the best score, with the others' keys in ``also`` (a vote goes to all of
    them) and every theme in ``themes``."""
    parent = list(range(len(moments)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    by_day: dict[str, list[int]] = {}
    for i, m in enumerate(moments):
        by_day.setdefault(m["day"], []).append(i)
    for idx in by_day.values():
        for n, i in enumerate(idx):
            for j in idx[n + 1 :]:
                if find(i) != find(j) and _same_footage(moments[i], moments[j]):
                    parent[find(j)] = find(i)
    groups: dict[int, list[dict]] = {}
    for i, m in enumerate(moments):
        groups.setdefault(find(i), []).append(m)
    out = []
    for members in groups.values():
        best = max(members, key=lambda m: (len(m["files"]), _score(m), -m["utc_start"]))
        rest = sorted((m for m in members if m is not best), key=lambda m: m["utc_start"])
        shown = {k: v for k, v in best.items() if k != "_same"}
        shown["also"] = [m["key"] for m in rest]
        shown["themes"] = list(dict.fromkeys([best["theme"], *(m["theme"] for m in rest)]))
        shown["also_at"] = [f"{m['theme']} @ {m['t_start']:.0f} s" for m in rest]
        if shown["vote"] == 0:  # a vote on any of them is a vote on the footage
            voted = next((m for m in rest if m["vote"] != 0), None)
            if voted is not None:
                shown["vote"], shown["tags"] = voted["vote"], voted["tags"]
        out.append(shown)
    return out


def same_footage_keys(db: RatingsDB, key: str, under: Path | None = None) -> list[str]:
    """The other moments ``list_moments`` shows as the same footage as
    *key* (with the same *under* as the page), worked out here and not
    taken from the page."""
    for m in list_moments(db, under=under):
        if key == m["key"] or key in m["also"]:
            return [k for k in (m["key"], *m["also"]) if k != key]
    return []


def _score(m: dict) -> float:
    """What the pipeline thinks of a moment: the learned score once there is
    one, else the hand-tuned one."""
    if m["model_score"] is not None:
        return float(m["model_score"])
    return float(m["score"] or 0.0)


def worth_asking(m: dict) -> bool:
    """False for a moment the clip judge scored so low that a vote on it
    says little. Our own crashes and off-track moments are always asked."""
    from videobrowser.learn import NEVER_SKIP

    score = (m.get("judge") or {}).get("score")
    return score is None or score > SKIP_JUDGED or bool(NEVER_SKIP & set(m.get("themes") or [m.get("theme")]))


def disagreement(m: dict) -> float:
    """How far Claude's score and the learned one are apart, 0..1 (0 when
    either is missing)."""
    score = (m.get("judge") or {}).get("score")
    if score is None or m["model_score"] is None:
        return 0.0
    return abs(score / 10.0 - float(m["model_score"]))


def day_votes(moments: list[dict]) -> dict[str, tuple[int, int]]:
    """{day: (ups, downs)} among the rated *moments* (grouped, so the same
    footage counts once)."""
    out: dict[str, list[int]] = {}
    for m in moments:
        counts = out.setdefault(m["day"], [0, 0])
        if m["vote"] > 0:
            counts[0] += 1
        elif m["vote"] < 0:
            counts[1] += 1
    return {d: (u, n) for d, (u, n) in out.items()}


def _allocate(by_day: dict[str, list[int]], votes: dict[str, tuple[int, int]], size: int,
              rng: random.Random) -> dict[str, int]:
    """How many of a round's *size* slots each day gets. What teaches the
    score most is an up and a down vote on the same day (it is ranked
    within days), so a day's need is 1 / (1 + the smaller of its ups and
    downs so far + half what it already got this round): unrated days first,
    then the ones with the fewest pairs, no day taking the whole round."""
    left = {d: len(idx) for d, idx in by_day.items()}
    got = {d: 0 for d in by_day}
    for _ in range(min(size, sum(left.values()))):
        def need(d: str) -> float:
            u, n = votes.get(d, (0, 0))
            # A day too small to make up/down pairs from counts for less.
            size_ = min(1.0, (len(by_day[d]) + u + n) / SMALL_DAY)
            return size_ * rng.uniform(0.85, 1.15) / (1 + min(u, n) + 0.5 * got[d])
        day = max((d for d in left if left[d] > got[d]), key=need)
        got[day] += 1
    return {d: k for d, k in got.items() if k}


def draw_round(
    moments: list[dict],
    size: int = ROUND_SIZE,
    rng: random.Random | None = None,
    votes: dict[str, tuple[int, int]] | None = None,
) -> list[dict]:
    """The next round from *moments* (the unrated ones). *votes*: {day: (ups,
    downs)} so far (``day_votes``). The round goes to the days where a vote
    teaches the score most (``_allocate``); within a day it spans that day's
    score, one moment from each equal band of it, so it does not pick the
    same kind each time: of ``DISAGREE_FROM`` random ones, the one Claude and
    the learned score disagree on most (``disagreement``). A day with far more downs than ups draws
    from its better-scoring part, and the other way round, since the rarer
    kind is what it lacks. Shuffled. Each is marked with its ``bucket``
    (high, medium or low: the third of the whole score it came from) and a
    ``why`` of its day."""
    rng = rng or random.Random()
    ranked = sorted(moments, key=lambda m: (-_score(m), m["day"], m["utc_start"], m["key"]))
    n = len(ranked)
    if not n:
        return []
    votes = votes or {}
    by_day: dict[str, list[int]] = {}
    for i, m in enumerate(ranked):
        by_day.setdefault(m["day"], []).append(i)

    def bucket(i: int) -> str:
        at = i / (n - 1) if n > 1 else 0.0
        return "high" if at < 1 / 3 else "low" if at > 2 / 3 else "medium"

    out = []
    for day, k in _allocate(by_day, votes, size, rng).items():
        idx = by_day[day]  # best score first
        u, d = votes.get(day, (0, 0))
        part = max(k, -(-len(idx) * 3 // 5))  # three fifths, at least k
        if d > 3 * u and len(idx) > k:
            idx, lack = idx[:part], "needs ups"
        elif u > 3 * d and len(idx) > k:
            idx, lack = idx[-part:], "needs downs"
        else:
            lack = ""
        m_ = len(idx)
        bands = [idx[b * m_ // k : (b + 1) * m_ // k] for b in range(k)] if m_ > k else [[i] for i in idx]
        picks = [
            max(rng.sample(band, min(DISAGREE_FROM, len(band))), key=lambda i: disagreement(ranked[i]))
            for band in bands
        ]
        label = f"{day}: {u} up, {d} down" + (f" ({lack})" if lack else "")
        out += [{**ranked[i], "bucket": bucket(i), "day_note": label} for i in picks]
    rng.shuffle(out)
    return out


def novelty(moments: list[dict]) -> dict[str, float]:
    """{key: how unlike its picture is to every voted moment's}, 1 minus the
    highest cosine similarity, for the moments with a picture
    (``pictures.py``). Empty without voted pictures."""
    import numpy as np

    from videobrowser.pictures import model_in_use, unit, unpack
    from videobrowser.tags import picture_model

    pictured = [m for m in moments if (m.get("features") or {}).get("picture")]
    # One embedding space: the picture model most voted moments came from;
    # vectors of another model are not compared, even at the same length.
    model = model_in_use({m["key"]: picture_model(m["features"]) for m in pictured if m["vote"] != 0})
    if model is None:
        return {}
    vecs = {m["key"]: unit(unpack(m["features"]["picture"])) for m in pictured if picture_model(m["features"]) == model}
    voted = [vecs[m["key"]] for m in pictured if m["vote"] != 0 and m["key"] in vecs]
    sizes = [v.shape[0] for v in voted]
    size = max(set(sizes), key=lambda n: (sizes.count(n), n))
    known = np.stack([v for v in voted if v.shape[0] == size])
    return {
        key: float(np.clip(1.0 - (known @ v).max(), 0.0, 1.0)) for key, v in vecs.items() if v.shape[0] == size
    }


def compared_pairs(db: RatingsDB) -> set[frozenset]:
    """The pairs of moments compared so far, either way round."""
    return {frozenset((r["a"], r["b"])) for r in db.conn.execute("SELECT a, b FROM comparisons")}


def draw_pairs(
    moments: list[dict],
    compared: set[frozenset] | None = None,
    size: int = PAIR_ROUND,
    rng: random.Random | None = None,
) -> list[dict]:
    """The next A-vs-B round from *moments* (``list_moments``, rated or
    not): pairs from one day (the score ranks within days) whose order the
    model is least sure of. A pair's priority is its score gap less
    ``NOVELTY_WEIGHT`` times how unlike voted pictures the two look
    (``novelty``); each moment is in at most one pair, and which one is on
    the left is random. Left out: pairs already in *compared*, pairs the
    votes already order (one up, one down), and two moments at the same
    time of the day (the same seconds, e.g. one recording copied into two
    folders, or the other camera). Each pair is ``{"a", "b", "gap",
    "novelty"}``."""
    rng = rng or random.Random()
    compared = compared or set()
    new = novelty(moments)
    by_day: dict[str, list[dict]] = {}
    for m in moments:
        by_day.setdefault(m["day"], []).append(m)
    candidates = []
    for ms in by_day.values():
        ms.sort(key=lambda m: (_score(m), m["key"]))
        for i, a in enumerate(ms):
            for b in ms[i + 1 : i + 1 + PAIR_REACH]:
                keys_a, keys_b = {a["key"], *a.get("also", [])}, {b["key"], *b.get("also", [])}
                if any(frozenset((x, y)) in compared for x in keys_a for y in keys_b):
                    continue
                if a["vote"] * b["vote"] < 0 or _same_time(a, b):
                    continue
                gap = abs(_score(a) - _score(b))
                nov = (new.get(a["key"], 0.0) + new.get(b["key"], 0.0)) / 2
                candidates.append((gap - NOVELTY_WEIGHT * nov + rng.uniform(0, 0.01), gap, nov, a, b))
    candidates.sort(key=lambda c: c[0])
    used: set[str] = set()
    out = []
    for _, gap, nov, a, b in candidates:
        if a["key"] in used or b["key"] in used:
            continue
        used.update((a["key"], b["key"]))
        if rng.random() < 0.5:
            a, b = b, a
        out.append({"a": a, "b": b, "gap": round(gap, 3), "novelty": round(nov, 3)})
        if len(out) >= size:
            break
    rng.shuffle(out)
    return out


def _same_time(a: dict, b: dict) -> bool:
    """Whether *a* and *b* overlap on the day's clock."""
    if a.get("utc_start") is None or b.get("utc_start") is None:
        return False
    a_end = a["utc_start"] + (a.get("t_end", 0.0) - a.get("t_start", 0.0))
    b_end = b["utc_start"] + (b.get("t_end", 0.0) - b.get("t_start", 0.0))
    return min(a_end, b_end) > max(a["utc_start"], b["utc_start"])


def reweigh(db: RatingsDB) -> str:
    """Re-weigh the score from the votes so far (``learn.train``), between
    rounds; returns what was done."""
    from videobrowser.learn import MIN_VOTES, blend_weight, train

    result = train(db)
    if result is None:
        return f"not enough votes to learn from yet (needs {MIN_VOTES}, some up and some down)"
    kind = "unseen days" if result.get("cv_by") == "day" else "random votes, too few days to tell"
    auc = f", AUC {result['cv_auc']:.2f} on {kind}" if result.get("cv_auc") is not None else ""
    return (
        f"model v{result['version']} from {result['n']} votes ({result['up']} up, {result['down']} down{auc})"
        + (f" and {result['labels']} of Claude's scores on moments without a vote" if result.get("labels") else "")
        + (f" and {result['pairs']} A-vs-B pair(s)" if result.get("pairs") else "")
        + (
            f", {result['cv_pair_accuracy']:.0%} of {result['cv_pairs']} held-out pairs in the right order"
            if result.get("cv_pairs") else ""
        )
        + "; "
        f"counts {blend_weight(result['n'], result):.0%} against the hand-tuned score"
    )


def _shown_files(files: list[tuple], under: Path | None) -> list[tuple[int, tuple]]:
    """(index into *files*, (kind, path)) of the files to show: those of the
    best kind present that still exist (and lie under *under*)."""
    present = [
        (i, f)
        for i, f in enumerate(files)
        if Path(f[1]).is_file() and (under is None or under in Path(f[1]).resolve().parents)
    ]
    for kind in KIND_ORDER:
        picked = [(i, f) for i, f in present if f[0] == kind]
        if picked:
            return _distinct(picked)
    return _distinct(present)


def _piece_key(f: tuple) -> tuple | None:
    """A short piece cut from the source, by what it shows: its name without
    the place in its short (``04_`` / ``04b_``), its start on the day's
    clock and the recording when known. None for files without a start."""
    start = f[2] if len(f) > 2 else None
    if start is None:
        return None
    shows = f[3] if len(f) > 3 else None  # two cameras' pieces can share a name and start
    return (re.sub(r"^\d{2}[a-h]?_", "", Path(f[1]).name), round(float(start), 2), shows)


def _distinct(files: list[tuple[int, tuple]]) -> list[tuple[int, tuple]]:
    """*files* without copies of the same clip: a moment that lands in two
    shorts (an action short and a theme short) has the same scan clip copied
    into both. ``_identity`` matches that copy and not another clip that
    only shares its size and timestamp. A piece no scan clip covered is cut
    anew for each short (another file, another timestamp), so pieces also
    count as the same when their name and start are (``_piece_key``)."""
    seen: set = set()
    out = []
    for i, f in files:
        same = _identity(f[1])
        piece = _piece_key(f)
        if same in seen or (piece is not None and piece in seen):
            continue
        seen.add(same)
        if piece is not None:
            seen.add(piece)
        out.append((i, f))
    return out


_PIECE = re.compile(r"^\d{2}([a-h])_")
_EXTRA_ANGLE = re.compile(r"^extra angle: \w+ camera (.+)$")


def file_recording(clip, name: str, stored: str | None = None) -> str | None:
    """The recording a moment's file shows: as ``shorts`` stored it, else
    read from a short piece's name (``01a_...`` is the moment's first
    recording, ``01b_...`` the extra angle its "why" names). None when it
    cannot be told."""
    if stored:
        return stored
    m = _PIECE.match(name)
    if m is None:
        return clip["recording_id"] if "_" + clip["recording_id"] + "_" in name else None
    if m.group(1) == "a":
        return clip["recording_id"]
    angles = [
        a.group(1) for w in json.loads(clip["why"] or "[]") if (a := _EXTRA_ANGLE.match(str(w)))
    ]
    return angles[0] if m.group(1) == "b" and len(angles) == 1 else None


def scan_dir_for(path: Path) -> Path | None:
    """The scan output directory a moment's file lies in (holding scan.sqlite)."""
    for parent in path.resolve().parents:
        if (parent / "scan.sqlite").is_file():
            return parent
    return None


def sync_nudge(db: RatingsDB, key: str, n: int, seconds: float, ref: int | None, under: Path | None) -> dict:
    """Store a hand-set start for the recording file *n* of moment *key*
    shows: *seconds* later than the files were cut with, kept relative to
    the recording of file *ref* (``sync_nudge.nudge``)."""
    from videobrowser.sync_nudge import nudge

    clip = db.conn.execute("SELECT * FROM clips WHERE clip_key = ?", (key,)).fetchone()
    if clip is None:
        raise KeyError("no such moment")
    rows = db.conn.execute(
        "SELECT path, recording_id FROM clip_files WHERE clip_key = ? AND machine_id = ? ORDER BY path",
        (key, db.machine_id),
    ).fetchall()

    def rec(i: int) -> str | None:
        if not 0 <= i < len(rows):
            return None
        return file_recording(clip, Path(rows[i]["path"]).name, rows[i]["recording_id"])

    rid = rec(n)
    if rid is None:
        raise ValueError("cannot tell which recording that file shows; run shorts again")
    out = scan_dir_for(Path(rows[n]["path"])) or under
    if out is None or not (out / "scan.sqlite").is_file():
        raise ValueError("no scan.sqlite above the file: start rate with -o SCAN_DIR")
    to = rec(ref) if ref is not None else None
    done = nudge(out, clip["date_label"], rid, seconds, relative_to=to, from_shown=True)
    return {"recording": rid, "day": clip["date_label"], **done}


def moment_file(db: RatingsDB, key: str, n: int) -> Path | None:
    """The *n*-th of this machine's files for *key* (as ``list_moments``
    numbers them), None when there is no such file."""
    rows = db.conn.execute(
        "SELECT path FROM clip_files WHERE clip_key = ? AND machine_id = ? ORDER BY path",
        (key, db.machine_id),
    ).fetchall()
    if not 0 <= n < len(rows):
        return None
    path = Path(rows[n]["path"])
    return path if path.is_file() else None


def facets(db: RatingsDB, tags: list[str]) -> dict:
    used: set[str] = set()
    for (raw,) in db.conn.execute("SELECT DISTINCT tags FROM votes"):
        used.update(json.loads(raw or "[]"))
    return {
        "days": [r[0] for r in db.conn.execute("SELECT DISTINCT date_label FROM clips ORDER BY 1")],
        "themes": [r[0] for r in db.conn.execute("SELECT DISTINCT theme FROM clips ORDER BY 1")],
        "tags": list(dict.fromkeys([*tags, *sorted(used)])),
        "stats": db.stats(),
    }


class _Handler(BaseHTTPRequestHandler):
    server_version = "videobrowser-rate"
    db_path: Path | None = None
    tags: list[str] = list(DEFAULT_TAGS)
    under: Path | None = None
    local_only = True
    # A-vs-B pairs skipped with space while this server runs: not asked again.
    skipped: set[frozenset] = set()

    def log_message(self, fmt, *args):  # keep the terminal quiet
        pass

    def _db(self) -> RatingsDB:
        return RatingsDB.open(self.db_path)

    def _send_json(self, data, status=HTTPStatus.OK) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _host_ok(self) -> bool:
        """Bound to this machine only: refuse other Host names, so a web
        page cannot reach the server through a name it controls."""
        if not self.local_only:
            return True
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]").lower()
        return host in ("127.0.0.1", "localhost", "::1")

    def do_GET(self):  # noqa: N802
        if not self._host_ok():
            self.send_error(HTTPStatus.FORBIDDEN)
            return
        url = urlparse(self.path)
        q = {k: v[-1] for k, v in parse_qs(url.query).items()}
        try:
            if url.path == "/":
                body = PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif url.path == "/api/facets":
                db = self._db()
                try:
                    self._send_json(facets(db, self.tags))
                finally:
                    db.close()
            elif url.path == "/api/pairs":
                db = self._db()
                try:
                    found = list_moments(db, day=q.get("day") or None, theme=q.get("theme") or None, under=self.under)
                    found = [m for m in found if worth_asking(m)]
                    self._send_json(draw_pairs(found, compared_pairs(db) | self.skipped))
                finally:
                    db.close()
            elif url.path == "/api/search":
                db = self._db()
                try:
                    text = (q.get("q") or "").strip()[:200]
                    found = list_moments(db, day=q.get("day") or None, theme=q.get("theme") or None, under=self.under)
                    if not text:
                        self._send_json(found)
                    else:
                        from videobrowser.search import rank_moments

                        vec = _text_vector(text)
                        self._send_json(rank_moments(found, vec)[:100] if vec is not None else [])
                finally:
                    db.close()
            elif url.path == "/api/moments":
                db = self._db()
                try:
                    order = q.get("order", "rounds")
                    if order not in ORDERS:
                        order = "rounds"
                    everything = list_moments(db, under=self.under) if order == "rounds" else []
                    found = list_moments(
                        db,
                        day=q.get("day") or None,
                        theme=q.get("theme") or None,
                        unrated=order in ("rounds", "tags") or q.get("unrated") == "1",
                        order="time" if order in ("rounds", "tags") else order,
                        under=self.under,
                    )
                    if order in ("rounds", "tags"):
                        found = [m for m in found if worth_asking(m)]
                    if order == "tags":
                        from videobrowser.learn import training_rows
                        from videobrowser.tags import tag_round

                        feats, _y, _w, _days, tags = training_rows(db)
                        self._send_json(tag_round(found, feats, tags))
                    else:
                        self._send_json(
                            draw_round(found, votes=day_votes(everything)) if order == "rounds" else found
                        )
                finally:
                    db.close()
            elif m := re.fullmatch(r"/file/([0-9a-f]{1,64})/(\d+)", url.path):
                db = self._db()
                try:
                    path = moment_file(db, m.group(1), int(m.group(2)))
                finally:
                    db.close()
                if path is None:
                    self.send_error(HTTPStatus.NOT_FOUND)
                else:
                    self._send_file(path)
            else:
                self.send_error(HTTPStatus.NOT_FOUND)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except sqlite3.Error as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def do_POST(self):  # noqa: N802
        if not self._host_ok():
            self.send_error(HTTPStatus.FORBIDDEN)
            return
        route = urlparse(self.path).path
        if route not in ("/api/vote", "/api/reweigh", "/api/compare", "/api/skip", "/api/sync-nudge"):
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        if not (self.headers.get("Content-Type") or "").startswith("application/json"):
            self.send_error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
            return
        if route == "/api/reweigh":
            db = self._db()
            try:
                # One at a time: a second click (or tab) waits for the first.
                with _REWEIGH_LOCK:
                    done = reweigh(db)
                self._send_json({"ok": True, "done": done, "stats": db.stats()})
            except sqlite3.Error as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
            finally:
                db.close()
            return
        if route == "/api/compare":
            self._compare()
            return
        if route == "/api/sync-nudge":
            self._sync_nudge()
            return
        if route == "/api/skip":
            try:
                length = min(int(self.headers.get("Content-Length") or 0), 65536)
                data = json.loads(self.rfile.read(length) or b"{}")
                self.skipped.add(frozenset((str(data["a"]), str(data["b"]))))
            except (ValueError, KeyError, TypeError):
                self._send_json({"error": "need a and b"}, HTTPStatus.BAD_REQUEST)
                return
            self._send_json({"ok": True})
            return
        try:
            length = min(int(self.headers.get("Content-Length") or 0), 65536)
            data = json.loads(self.rfile.read(length) or b"{}")
            key, vote = str(data["key"]), int(data["vote"])
            tags = [str(t)[:40] for t in data.get("tags", [])][:20]
        except (ValueError, KeyError, TypeError):
            self._send_json({"error": "need key, vote and tags"}, HTTPStatus.BAD_REQUEST)
            return
        db = self._db()
        try:
            keys = db.vote(key, vote, tags, also=same_footage_keys(db, key, self.under))
            self._send_json({"ok": True, "keys": keys, "stats": db.stats()})
        except KeyError:
            self._send_json({"error": "no such moment"}, HTTPStatus.NOT_FOUND)
        except ValueError as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except sqlite3.Error as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
        finally:
            db.close()

    def _sync_nudge(self) -> None:
        try:
            length = min(int(self.headers.get("Content-Length") or 0), 65536)
            data = json.loads(self.rfile.read(length) or b"{}")
            key, n, seconds = str(data["key"]), int(data["n"]), float(data["seconds"])
            ref = int(data["ref"]) if data.get("ref") is not None else None
            if not abs(seconds) <= 600:
                raise ValueError
        except (ValueError, KeyError, TypeError):
            self._send_json({"error": "need key, n and seconds"}, HTTPStatus.BAD_REQUEST)
            return
        db = self._db()
        try:
            self._send_json({"ok": True, **sync_nudge(db, key, n, seconds, ref, self.under)})
        except KeyError as exc:
            self._send_json({"error": str(exc.args[0])}, HTTPStatus.NOT_FOUND)
        except ValueError as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except sqlite3.Error as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
        finally:
            db.close()

    def _compare(self) -> None:
        try:
            length = min(int(self.headers.get("Content-Length") or 0), 65536)
            data = json.loads(self.rfile.read(length) or b"{}")
            a, b, result = str(data["a"]), str(data["b"]), int(data["result"])
        except (ValueError, KeyError, TypeError):
            self._send_json({"error": "need a, b and result"}, HTTPStatus.BAD_REQUEST)
            return
        db = self._db()
        try:
            db.compare(a, b, result)
            self._send_json({"ok": True, "stats": db.stats()})
        except KeyError:
            self._send_json({"error": "no such moment"}, HTTPStatus.NOT_FOUND)
        except ValueError as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except sqlite3.Error as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
        finally:
            db.close()

    def _send_file(self, path: Path) -> None:
        """The file, with byte ranges: Safari will not play a video
        without them, and seeking needs them everywhere."""
        size = path.stat().st_size
        start, end = 0, size - 1
        ranged = False
        header = self.headers.get("Range")
        if header and (m := re.fullmatch(r"bytes=(\d*)-(\d*)", header.strip())):
            if m.group(1):
                start = int(m.group(1))
                if m.group(2):
                    end = min(int(m.group(2)), size - 1)
            elif m.group(2):  # the last N bytes
                start = max(0, size - int(m.group(2)))
            ranged = True
            if start > end or start >= size:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
        self.send_response(HTTPStatus.PARTIAL_CONTENT if ranged else HTTPStatus.OK)
        self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "video/mp4")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if ranged:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        with path.open("rb") as f:
            f.seek(start)
            left = end - start + 1
            try:
                while left > 0:
                    chunk = f.read(min(CHUNK, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
            except ConnectionError:
                # The browser dropped the stream (next clip, a seek): nothing to report.
                # Covers WinError 10053, ConnectionResetError and BrokenPipeError.
                self.close_connection = True


def make_server(
    host: str = "127.0.0.1",
    port: int = DEFAULT_PORT,
    db_path: Path | None = None,
    tags: list[str] | None = None,
    under: Path | None = None,
) -> ThreadingHTTPServer:
    """The rating server, not yet serving. Port 0 picks a free one; a busy
    *port* falls back to a free one."""
    handler = type(
        "RateHandler",
        (_Handler,),
        {
            "db_path": db_path,
            "tags": list(dict.fromkeys([*DEFAULT_TAGS, *(tags or [])])),
            "under": under,
            "local_only": host in ("127.0.0.1", "localhost", "::1"),
            "skipped": set(),
        },
    )
    RatingsDB.open(db_path).close()  # create the file before the first request
    try:
        return ThreadingHTTPServer((host, port), handler)
    except OSError:
        if port == 0:
            raise
        return ThreadingHTTPServer((host, 0), handler)


def serve(
    host: str = "127.0.0.1",
    port: int = DEFAULT_PORT,
    db_path: Path | None = None,
    tags: list[str] | None = None,
    under: Path | None = None,
    open_browser: bool = True,
) -> None:
    from videobrowser.sync_ratings import sync_if_configured

    sync_if_configured(db_path)
    server = make_server(host, port, db_path, tags, under)
    shown = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    url = f"http://{shown}:{server.server_address[1]}/"
    print(f"rate: {url}  (Ctrl+C stops)")
    if open_browser:
        threading.Timer(0.3, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        sync_if_configured(db_path)
        db = RatingsDB.open(db_path)
        try:
            print(f"rate: {reweigh(db)}")
        finally:
            db.close()


PAGE = r"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Rate moments</title>
<style>
:root{--bg:#111;--panel:#1c1c1c;--fg:#eee;--dim:#999;--line:#333;--up:#2e9d57;--down:#c8443a;--accent:#d9a42b}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.4 system-ui,sans-serif}
header{display:flex;flex-wrap:wrap;gap:8px;align-items:center;padding:10px 16px;border-bottom:1px solid var(--line)}
header h1{font-size:16px;margin:0 12px 0 0}
select,button,label{font:inherit;color:var(--fg)}
select,button{background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:5px 9px}
button{cursor:pointer}
#stats{margin-left:auto;color:var(--dim)}
main{display:grid;grid-template-columns:1fr 320px;gap:16px;padding:16px}
@media (max-width:900px){main{grid-template-columns:1fr}}
#syncbox{margin:10px 0;padding:8px;border:1px solid var(--line);border-radius:6px}
#syncbox .row{display:flex;flex-wrap:wrap;gap:4px;align-items:center;margin-top:6px}
#syncbox button{padding:3px 7px}
#videos{display:flex;gap:10px;justify-content:center;align-items:flex-start;min-height:60vh}
video{max-height:78vh;max-width:100%;background:#000;border-radius:8px}
#videos.many video{max-width:calc(50% - 5px)}
aside{background:var(--panel);border-radius:8px;padding:14px}
.big{display:flex;gap:8px;margin:10px 0}
.big button{flex:1;font-size:18px;padding:10px}
#up.on{background:var(--up);border-color:var(--up)}
#down.on{background:var(--down);border-color:var(--down)}
#tags{display:flex;flex-wrap:wrap;gap:6px;margin:10px 0}
#tags button.on{background:var(--accent);border-color:var(--accent);color:#111}
.dim{color:var(--dim)}
ul{padding-left:18px;margin:6px 0}
kbd{background:#000;border:1px solid var(--line);border-radius:4px;padding:0 4px;font-size:12px}
#empty,#roundend{padding:40px;text-align:center;color:var(--dim)}
#roundend button{font-size:18px;padding:10px 16px}
.bucket{border-radius:4px;padding:1px 6px;font-size:12px;color:#111;background:var(--accent)}
.side{flex:1;display:flex;flex-direction:column;align-items:center;gap:6px;min-width:0}
.side video{max-width:100%}
.side .lab{font-size:15px}
#pairbtns{display:none}
body.pairs #pairbtns{display:flex}
body.pairs #votebtns,body.pairs #navbtns,body.pairs #tags{display:none}
</style>
<header>
  <h1>Rate moments</h1>
  <select id="day"><option value="">All days</option></select>
  <select id="theme"><option value="">All themes</option></select>
  <select id="order">
    <option value="rounds">Rounds: 15 where a vote teaches most</option>
    <option value="time">Time order</option>
    <option value="score">Best score first</option>
    <option value="uncertain">Most uncertain first</option>
    <option value="tags">Tag rounds: 15 the tag models are least sure of (great, bad picture, ...)</option>
    <option value="pairs">A vs B: which is better (pairs the model is least sure of)</option>
  </select>
  <label><input type="checkbox" id="unrated" checked> Unrated only</label>
  <input id="search" type="search" placeholder="Search the pictures, e.g. rider in the gravel" size="34"
    title="Describe what the picture shows; Enter searches, empty goes back">
  <span id="stats"></span>
</header>
<main>
  <div><div id="videos"></div><div id="empty" hidden>Nothing to rate here.</div>
    <div id="roundend" hidden><p>Round done.</p><button id="again">Re-weigh and draw the next round →</button>
      <p class="dim" id="reweighed"></p></div></div>
  <aside>
    <div><b id="title"></b> <span class="dim" id="pos"></span></div>
    <div class="dim" id="sub"></div>
    <div class="big" id="pairbtns">
      <button id="pickA" title="Left is better (←)">← Left</button>
      <button id="pickEq" title="As good (↓ or =)">= Equal</button>
      <button id="pickB" title="Right is better (→)">Right →</button>
    </div>
    <div class="big" id="votebtns">
      <button id="down" title="Down (↓ or J)">👎 Down</button>
      <button id="up" title="Up (↑ or K)">👍 Up</button>
    </div>
    <div class="big" id="navbtns">
      <button id="prev" title="Back (←)">← Back</button>
      <button id="next" title="Next (→ or space)">Next →</button>
    </div>
    <div id="tags"></div>
    <div id="syncbox" hidden></div>
    <div class="dim">Why it was picked</div>
    <ul id="why"></ul>
    <p class="dim"><kbd>↑</kbd>/<kbd>K</kbd> up · <kbd>↓</kbd>/<kbd>J</kbd> down · <kbd>0</kbd> clear ·
      <kbd>→</kbd>/<kbd>space</kbd> next · <kbd>←</kbd> back · <kbd>1</kbd>-<kbd>9</kbd> tags<br>
      A vs B: <kbd>←</kbd> left better · <kbd>→</kbd> right better · <kbd>↓</kbd>/<kbd>=</kbd> equal · <kbd>space</kbd> skip</p>
    <p class="dim" id="session"></p>
  </aside>
</main>
<script>
const $ = id => document.getElementById(id);
let list = [], i = 0, tags = [], sessionVotes = 0, round = 0;
const rounds = () => ['rounds', 'tags'].includes($('order').value) || pairMode();
const pairMode = () => $('order').value === 'pairs';

async function getJSON(url) { const r = await fetch(url); return r.json(); }

async function init() {
  const f = await getJSON('/api/facets');
  for (const d of f.days) $('day').add(new Option(d, d));
  for (const t of f.themes) $('theme').add(new Option(t, t));
  tags = f.tags;
  showStats(f.stats);
  for (const id of ['day', 'theme', 'order', 'unrated']) $(id).onchange = load;
  $('search').onkeydown = e => { if (e.key === 'Enter') { e.preventDefault(); load(); e.target.blur(); } };
  $('up').onclick = () => vote(1);
  $('down').onclick = () => vote(-1);
  $('next').onclick = () => go(1);
  $('prev').onclick = () => go(-1);
  $('again').onclick = nextRound;
  $('pickA').onclick = () => pick(1);
  $('pickB').onclick = () => pick(-1);
  $('pickEq').onclick = () => pick(0);
  await load();
}

let loading = 0;
async function load() {
  const p = new URLSearchParams({day: $('day').value, theme: $('theme').value,
    order: $('order').value, unrated: $('unrated').checked ? '1' : ''});
  const mine = ++loading;
  const text = $('search').value.trim();
  document.body.classList.toggle('pairs', pairMode());
  if (text) { p.set('q', text); $('stats').textContent = 'searching...'; }
  const got = await getJSON((text ? '/api/search?' : pairMode() ? '/api/pairs?' : '/api/moments?') + p);
  if (mine !== loading) return;  // the choice changed while this one loaded
  list = got;
  if (text) $('stats').textContent = `${list.length} moment(s) for "${text}", best match first`;
  i = 0;
  $('unrated').disabled = rounds();
  $('roundend').hidden = true;
  if (rounds()) round++;
  show();
}

async function nextRound() {
  if ($('again').disabled) return;  // already re-weighing
  $('again').disabled = true;
  // Training takes a few seconds: say so, so the page does not look stuck.
  const began = performance.now();
  const say = () => { $('reweighed').textContent =
    `Re-weighing the score from your votes… ${((performance.now() - began) / 1000).toFixed(0)} s`; };
  say();
  const timer = setInterval(say, 500);
  try {
    const r = await fetch('/api/reweigh', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: '{}'});
    const data = await r.json();
    if (data.stats) showStats(data.stats);
    $('reweighed').textContent = data.done || data.error || '';
  } catch (e) {
    $('reweighed').textContent = `Re-weighing failed (${e}); drawing the next round with the old score`;
  } finally {
    clearInterval(timer);
    $('again').disabled = false;
  }
  await load();
}

function endOfRound() {
  $('videos').innerHTML = '';
  $('roundend').hidden = false;
}

function showStats(s) {
  $('stats').textContent = `${s.moments} moments · ${s.up} up · ${s.down} down` +
    (s.pairs ? ` · ${s.pairs} pairs` : '');
}

// A vs B: one video per side (the moment's first file), the right one muted.
function showPair() {
  $('syncbox').hidden = true;
  cancelAnimationFrame(syncRaf);
  const box = $('videos');
  box.innerHTML = '';
  box.classList.remove('many');
  $('empty').hidden = list.length > 0;
  $('why').innerHTML = '';
  if (!list.length) { $('syncbox').hidden = true; $('title').textContent = ''; $('pos').textContent = ''; $('sub').textContent = ''; return; }
  const p = list[i];
  [['a', '← left'], ['b', 'right →']].forEach(([side, label], k) => {
    const m = p[side], col = document.createElement('div');
    col.className = 'side';
    const lab = document.createElement('div');
    lab.className = 'lab';
    const score = m.model_score != null ? ` · model ${(m.model_score * 100).toFixed(0)}%` : '';
    lab.textContent = `${label}: ${(m.themes || [m.theme]).join(' + ')}${score}`;
    const v = document.createElement('video');
    v.src = `/file/${m.key}/${m.files[0].n}`; v.autoplay = true; v.loop = true; v.muted = k === 1;
    v.controls = true; v.playsInline = true; v.title = m.files[0].name;
    col.append(lab, v);
    box.appendChild(col);
    v.play().catch(() => { v.muted = true; v.play().catch(() => {}); });
    const li = document.createElement('li');
    li.textContent = `${label}: ${m.day} · ${m.recording} @ ${m.t_start.toFixed(0)} s` +
      (m.why.length ? ` · ${m.why.join('; ')}` : '');
    $('why').appendChild(li);
  });
  $('title').textContent = 'Which is better?';
  $('pos').textContent = `round ${round}: ${i + 1} of ${list.length}`;
  $('sub').textContent = `score gap ${(p.gap * 100).toFixed(0)} points` +
    (p.novelty ? ` · unlike voted pictures ${(p.novelty * 100).toFixed(0)}%` : '');
}

async function pick(result) {
  if (!pairMode() || !list.length || !$('roundend').hidden) return;
  const p = list[i];
  const r = await fetch('/api/compare', {method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({a: p.a.key, b: p.b.key, result})});
  const data = await r.json();
  if (data.stats) showStats(data.stats);
  sessionVotes++;
  $('session').textContent = `${sessionVotes} answer(s) this session`;
  go(1);
}

// Space: next pair; the server leaves this one out of later rounds.
async function skipPair() {
  if (!pairMode() || !list.length || !$('roundend').hidden) return;
  const p = list[i];
  await fetch('/api/skip', {method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({a: p.a.key, b: p.b.key})});
  go(1);
}

// A moment's cameras filmed the same seconds from different sides (an
// overtake: the rear camera sees the rider come, the front one sees them go).
// With each file's start on the day clock they play in step on one clock that
// loops over all of them; a camera shows its first or last frame while the
// others run. Seeking one video moves the shared clock.
let syncRaf = 0;
// Seconds each camera is moved by the sync nudge buttons (0 for the first).
let nudges = [];
function syncPlay(videos, starts) {
  cancelAnimationFrame(syncRaf);
  // Read every frame, so a nudge shows at once.
  let lag = [];
  const lags = () => {
    const at = starts.map((s, k) => s + (nudges[k] || 0));
    const base = Math.min(...at);
    lag = at.map(s => s - base);
  };
  lags();
  let t0 = performance.now(), ours = 0;
  const span = () => Math.max(...videos.map((v, k) => lag[k] + (v.duration || 0)));
  videos.forEach((v, k) => {
    v.loop = false;
    v.addEventListener('seeking', () => {
      if (ours > 0) { ours--; return; }
      t0 = performance.now() - (v.currentTime + lag[k]) * 1000;  // the viewer scrubbed
    });
  });
  const set = (v, t) => { ours++; v.currentTime = t; };
  const tick = () => {
    lags();
    const total = span();
    if (total > 0) {
      const clock = ((performance.now() - t0) / 1000) % total;
      videos.forEach((v, k) => {
        const local = clock - lag[k], dur = v.duration || 0;
        if (local >= 0 && local < dur) {
          if (Math.abs(v.currentTime - local) > 0.3) set(v, local);
          // A clip reaches its end up to the drift allowance (0.3 s) before
          // the shared clock does. play() on an ended video seeks to 0, and
          // that seek is not one of ours, so it is read as the viewer
          // scrubbing: the clock jumps back and every camera restarts. Hold
          // the last frame instead; cameras still inside their span keep going.
          else if (!v.ended && v.paused) v.play().catch(() => { v.muted = true; v.play().catch(() => {}); });
        } else {
          if (!v.paused) v.pause();
          const edge = local < 0 ? 0 : Math.max(0, dur - 0.05);
          if (Math.abs(v.currentTime - edge) > 0.1) set(v, edge);
        }
      });
    }
    syncRaf = requestAnimationFrame(tick);
  };
  syncRaf = requestAnimationFrame(tick);
}

function show() {
  if (pairMode()) { showPair(); return; }
  cancelAnimationFrame(syncRaf);
  const box = $('videos');
  box.innerHTML = '';
  $('empty').hidden = list.length > 0;
  if (!list.length) { $('title').textContent = ''; $('pos').textContent = ''; $('sub').textContent = '';
    $('why').innerHTML = ''; $('tags').innerHTML = ''; return; }
  const m = list[i];
  box.classList.toggle('many', m.files.length > 1);
  for (const f of m.files) {
    const v = document.createElement('video');
    v.src = `/file/${m.key}/${f.n}`; v.autoplay = true; v.loop = true; v.muted = m.files.length > 1 && f !== m.files[0];
    v.controls = true; v.playsInline = true; v.title = f.name;
    box.appendChild(v);
    // Browsers may refuse to autoplay with sound before the first key press.
    v.play().catch(() => { v.muted = true; v.play().catch(() => {}); });
  }
  const starts = m.files.map(f => f.start);
  nudges = m.files.map(() => 0);
  if (m.files.length > 1 && starts.every(s => s != null))
    syncPlay([...box.querySelectorAll('video')], starts);
  showSyncBox(m);
  $('title').innerHTML = '';
  if (m.bucket) { const b = document.createElement('span'); b.className = 'bucket';
    b.textContent = `${m.bucket}`; $('title').append(b, ' '); }
  if (m.day_note) { const b = document.createElement('span'); b.className = 'bucket';
    b.textContent = m.day_note; $('title').append(b, ' '); }
  if (m.ask) { const b = document.createElement('span'); b.className = 'bucket';
    b.title = 'The picture model for this tag is least sure here: tag it (1-9) if it is, vote either way';
    b.textContent = `${m.ask}? ${(m.ask_p * 100).toFixed(0)}%`; $('title').append(b, ' '); }
  if (m.explore) { const b = document.createElement('span'); b.className = 'bucket';
    b.title = 'Kept although the learned score rates it low, so it can learn from your vote';
    b.textContent = 'explore'; $('title').append(b, ' '); }
  $('title').append(`${(m.themes || [m.theme]).join(' + ')} · ${m.camera || ''}`);
  $('pos').textContent = (rounds() ? `round ${round}: ` : '') + `${i + 1} of ${list.length}`;
  const score = m.model_score != null ? `model ${(m.model_score * 100).toFixed(0)}%` :
    (m.score != null ? `score ${m.score.toFixed(2)}` : '');
  $('sub').textContent = `${m.day} · ${m.recording} @ ${m.t_start.toFixed(0)} s · ${score}` +
    (m.also_at && m.also_at.length ? ` · same footage: ${m.also_at.join(', ')}` : '') +
    (m.search != null ? ` · search match ${m.search.toFixed(3)}` : '');
  $('why').innerHTML = '';
  for (const w of m.why) { const li = document.createElement('li'); li.textContent = w; $('why').appendChild(li); }
  if (!m.why.length) $('why').innerHTML = '<li class="dim">not recorded</li>';
  // What the picture alone suggests (tag models learned from your quick tags).
  for (const [t, p] of Object.entries(m.guess || {})) {
    const li = document.createElement('li');
    li.textContent = `probably ${t} ${(p * 100).toFixed(0)}% (picture)`;
    $('why').appendChild(li);
  }
  // What Claude saw in a few frames of the clip (videobrowser judge).
  if (m.judge) {
    const li = document.createElement('li');
    const j = m.judge;
    li.textContent = `Claude: ${j.score}/10 ${(j.kind || '').replace(/_/g, ' ')}` +
      (j.labels && j.labels.length ? ` (${j.labels.join(', ')})` : '') + (j.reason ? ` · ${j.reason}` : '');
    li.title = j.model || '';
    $('why').appendChild(li);
  }
  // The speed the pace check went by, and where it came from (camera GPS,
  // RaceBox, or none), so a wrong RaceBox placement shows against the video.
  const fe = m.features || {};
  if (fe.pace_from || fe.speed_kmh != null) {
    const li = document.createElement('li');
    const range = fe.speed_min != null && fe.speed_max != null
      ? ` (${fe.speed_min.toFixed(0)}-${fe.speed_max.toFixed(0)} km/h in the moment)` : '';
    li.textContent = `pace: ${fe.pace || '?'} · ${fe.pace_from || `${fe.speed_kmh.toFixed(0)} km/h`}${range}`;
    $('why').appendChild(li);
  }
  $('up').classList.toggle('on', m.vote > 0);
  $('down').classList.toggle('on', m.vote < 0);
  $('tags').innerHTML = '';
  tags.forEach((t, n) => {
    const b = document.createElement('button');
    b.textContent = (n < 9 ? `${n + 1} ` : '') + t;
    b.classList.toggle('on', m.tags.includes(t));
    if (t === 'not together') b.title = "The cameras don't show the same seconds: the next shorts run leaves the other camera out";
    b.onclick = () => toggleTag(t);
    $('tags').appendChild(b);
  });
}

// Nudge buttons: move a camera against the first one until they line up,
// then save it as that recording's start (``sync_overrides``) for the next
// shorts run. The pieces here are 25 fps.
const FRAME = 0.04;
function showSyncBox(m) {
  const box = $('syncbox');
  box.innerHTML = '';
  const files = m.files;
  const movable = files.map((f, k) => k).filter(k => k > 0 && files[k].recording);
  if (files.length < 2 || !files.every(f => f.start != null) || !movable.length) { box.hidden = true; return; }
  box.hidden = false;
  const head = document.createElement('div');
  head.className = 'dim';
  head.textContent = 'Out of sync? Move a camera until they line up, then save';
  box.appendChild(head);
  for (const k of movable) {
    const f = files[k];
    const row = document.createElement('div'); row.className = 'row';
    const name = document.createElement('span'); name.textContent = f.recording;
    const value = document.createElement('b');
    const note = document.createElement('div'); note.className = 'dim';
    const render = () => { value.textContent = `${nudges[k] >= 0 ? '+' : ''}${nudges[k].toFixed(2)} s`; };
    const step = d => { nudges[k] = Math.round((nudges[k] + d) * 1000) / 1000; render(); note.textContent = ''; };
    row.append(name);
    for (const [label, d, tip] of [['−1 s', -1, 'Show it 1 s earlier'], ['−0.1', -0.1, ''], ['−1 fr', -FRAME, 'One frame earlier'],
                                   ['+1 fr', FRAME, 'One frame later'], ['+0.1', 0.1, ''], ['+1 s', 1, 'Show it 1 s later']]) {
      const b = document.createElement('button'); b.textContent = label; if (tip) b.title = tip;
      b.onclick = () => step(d); row.appendChild(b);
    }
    row.appendChild(value);
    const reset = document.createElement('button'); reset.textContent = 'reset';
    reset.onclick = () => { nudges[k] = 0; render(); note.textContent = ''; };
    const saveBtn = document.createElement('button'); saveBtn.textContent = 'save';
    saveBtn.title = 'Use this for the recording from the next shorts run on';
    saveBtn.onclick = async () => {
      saveBtn.disabled = true;
      try {
        const r = await fetch('/api/sync-nudge', {method: 'POST', headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({key: m.key, n: f.n, seconds: nudges[k], ref: files[0].recording ? files[0].n : null})});
        const data = await r.json();
        note.textContent = data.error ? `not saved: ${data.error}` :
          `saved: ${data.recording} ${(data.after - data.before) >= 0 ? '+' : ''}${(data.after - data.before).toFixed(2)} s` +
          (data.relative_to ? ` (kept against ${data.relative_to})` : '') + '; run shorts again to cut with it';
      } catch (e) { note.textContent = `not saved: ${e}`; }
      saveBtn.disabled = false;
    };
    row.append(reset, saveBtn);
    render();
    box.append(row, note);
  }
}

async function save(m) {
  const r = await fetch('/api/vote', {method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({key: m.key, vote: m.vote, tags: m.tags})});
  const data = await r.json();
  if (data.stats) showStats(data.stats);
  // The same footage in the other outputs got the vote too: with "unrated
  // only", those need no rating any more.
  const also = new Set((data.keys || []).slice(1));
  if (also.size) {
    for (const o of list) if (also.has(o.key)) { o.vote = m.vote; o.tags = [...m.tags]; }
    if ($('unrated').checked || rounds()) {
      const cur = list[i];
      list = list.filter(o => o === cur || !also.has(o.key));
      i = list.indexOf(cur);
    }
  }
}

async function vote(v) {
  if (!list.length) return;
  const m = list[i];
  m.vote = m.vote === v ? 0 : v;
  sessionVotes++;
  $('session').textContent = `${sessionVotes} vote(s) this session`;
  await save(m);
  show();
  if (m.vote !== 0) setTimeout(() => go(1), 250);
}

async function toggleTag(t) {
  if (!list.length) return;
  const m = list[i];
  m.tags = m.tags.includes(t) ? m.tags.filter(x => x !== t) : [...m.tags, t];
  await save(m);
  show();
}

function go(d) {
  if (!list.length) return;
  if (rounds() && d > 0 && i === list.length - 1) { endOfRound(); return; }
  $('roundend').hidden = true;
  i = Math.max(0, Math.min(list.length - 1, i + d));
  show();
}

document.addEventListener('keydown', e => {
  if (e.target.tagName === 'SELECT' || e.target.tagName === 'INPUT' || e.metaKey || e.ctrlKey || e.altKey) return;
  const k = e.key;
  if (!$('roundend').hidden && (k === 'Enter' || k === 'ArrowRight' || k === ' ')) { e.preventDefault(); nextRound(); return; }
  if (pairMode()) {
    if (k === 'ArrowLeft') pick(1);
    else if (k === 'ArrowRight') pick(-1);
    else if (k === 'ArrowDown' || k === '=') pick(0);
    else if (k === ' ') skipPair();
    else return;
    e.preventDefault();
    return;
  }
  if (k === 'ArrowUp' || k === 'k') vote(1);
  else if (k === 'ArrowDown' || k === 'j') vote(-1);
  else if (k === '0' && list.length) { list[i].vote = 0; save(list[i]).then(show); }
  else if (k === 'ArrowRight' || k === ' ') go(1);
  else if (k === 'ArrowLeft') go(-1);
  else if (/^[1-9]$/.test(k) && tags[+k - 1]) toggleTag(tags[+k - 1]);
  else return;
  e.preventDefault();
});

init();
</script>
</html>
"""
