"""The same footage in several folders, found from the pictures.

The same GoPro recording often sits in more than one place: the card dump
(``trackday/``, ``inputclips/``) and Final Cut's copies of it
(``Final Cut Original Media/<day> (1)/``, ``(2)``, ...). Final Cut re-wraps
the files, so their sizes differ and ``gopro.drop_duplicates`` cannot see
they are the same; a copy may also be cut shorter. Scanned twice, the same
seconds give two sets of moments, double the work and two votes.

The picture vectors (``pictures.py``, one a second) tell: for ``SAMPLES``
seconds spread over a recording, the best-matching second of another
recording of the same day is looked up. When at least ``AGREE`` of them
match (cosine ``MIN_SIM`` or more) at one and the same offset (within
``TOL_S``), the first recording's footage is inside the second's: a copy.
Two cameras filming the same seconds never match like that, nor does one
camera on another lap.

``videobrowser copies -o OUT`` finds them, stores them in ``scan.sqlite``
(table ``copies``) and in the ratings database, and lists the folders that
hold nothing but copies. It deletes nothing. After that ``scan`` skips the
copies, ``shorts`` leaves them out, the rating page hides their moments, and
a vote on a copy's moment is passed on to the same seconds of the recording
it copies (as an inherited vote, so it is trained on once).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SAMPLES = 40
MIN_SIM = 0.97
AGREE = 0.8
TOL_S = 1.5
# How a recording's start is known, best first: the copy kept is the one
# best placed in time.
SOURCE_RANK = {"gps": 0, "racebox-line": 1, "racebox-motion": 2, "clock": 3}


@dataclass
class Copy:
    """*recording* holds the footage of *canonical* from *offset* seconds
    on (its t is the canonical's t - offset); *share* of the samples agreed."""

    recording: str
    canonical: str
    offset: float
    share: float


def _vectors(db, rid: str, model: str | None) -> tuple[np.ndarray, np.ndarray] | None:
    rows = db.conn.execute(
        "SELECT p.t, p.vec FROM pictures p "
        + ("JOIN picture_runs m ON m.recording_id = p.recording_id AND m.model = ? " if model else "")
        + "WHERE p.recording_id = ? ORDER BY p.t",
        ((model, rid) if model else (rid,)),
    ).fetchall()
    if len(rows) < 10:
        return None
    t = np.array([r[0] for r in rows], dtype=float)
    v = np.stack([np.frombuffer(r[1], dtype="<f2").astype(np.float32) for r in rows])
    v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
    return t, v


def inside(a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray]) -> tuple[float, float]:
    """(offset, share): where *a*'s seconds sit in *b* (b's t = a's t +
    offset) and the share of ``SAMPLES`` seconds of *a* that match there."""
    ta, va = a
    tb, vb = b
    if va.shape[1] != vb.shape[1]:
        return 0.0, 0.0
    idx = np.unique(np.linspace(0, len(ta) - 1, min(SAMPLES, len(ta))).round().astype(int))
    sim = va[idx] @ vb.T
    best = sim.argmax(axis=1)
    good = sim[np.arange(len(idx)), best] >= MIN_SIM
    if not good.any():
        return 0.0, 0.0
    shifts = tb[best] - ta[idx]
    offset = float(np.median(shifts[good]))
    agree = good & (np.abs(shifts - offset) <= TOL_S)
    return offset, float(agree.sum()) / len(idx)


def _rank(meta: dict) -> tuple:
    """Which of two copies to keep: best placed in time, then the longest,
    then a camera's own file over a Final Cut re-wrap."""
    path = json.loads(meta["chapters"])[0]["path"] if meta.get("chapters") else ""
    return (
        SOURCE_RANK.get(meta.get("start_source") or "clock", 3),
        -float(meta.get("duration") or 0.0),
        "final cut" in path.lower(),
        meta["recording_id"],
    )


def find_copies(db) -> list[Copy]:
    """Every recording whose footage another recording of the same day
    holds, with the one it copies (``Copy``). Chains are followed to the
    one recording that is kept."""
    from videobrowser.pictures import model_in_use

    model = model_in_use(db.picture_models())
    metas = {m["recording_id"]: dict(m) for m in db.recording_metas()}
    by_day: dict[str, list[str]] = {}
    for rid, m in metas.items():
        by_day.setdefault(m["date_label"], []).append(rid)
    found: dict[str, Copy] = {}
    for rids in by_day.values():
        vecs = {rid: v for rid in rids if (v := _vectors(db, rid, model)) is not None}
        order = sorted(vecs, key=lambda r: _rank(metas[r]))
        for i, keep in enumerate(order):
            if keep in found:
                continue
            for other in order[i + 1 :]:
                if other in found:
                    continue
                offset, share = inside(vecs[other], vecs[keep])
                if share >= AGREE:
                    found[other] = Copy(other, keep, offset, round(share, 3))
    return list(found.values())


def copy_folders(db, copies: list[Copy]) -> list[tuple[str, int, int]]:
    """(folder, recordings, of them copies) for every folder with copies;
    a folder where both counts are equal holds nothing else."""
    copied = {c.recording for c in copies}
    folders: dict[str, list[int]] = {}
    for m in db.recording_metas():
        chapters = json.loads(m["chapters"])
        if not chapters:
            continue
        folder = str(Path(chapters[0]["path"].replace("\\", "/")).parent)
        counts = folders.setdefault(folder, [0, 0])
        counts[0] += 1
        counts[1] += m["recording_id"] in copied
    return sorted((f, n, c) for f, (n, c) in folders.items() if c)
