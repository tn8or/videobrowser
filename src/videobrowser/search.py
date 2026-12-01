"""Find footage by describing it: ``videobrowser search "a rider sliding into the gravel"``.

The CLIP model that embeds the pictures (``pictures.py``) also embeds text
into the same space, so a description can be compared with every stored
second of footage. ``search_seconds`` ranks the seconds of the picture
model in use; ``search`` turns the best ones into hits, one per stretch of
footage (``GAP_S``), each with the moment of the ratings database it falls
in when there is one. The rating page's search box ranks its moments by
their mean picture vector the same way (``rank_moments``).

CLIP compares a phrase with a picture, so a plain description of what is
in the picture works best ("two motorcycles side by side in a corner"),
not what it means ("a good overtake").
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Two hits in one recording closer than this are one stretch of footage.
GAP_S = 8.0


@dataclass
class Hit:
    score: float
    recording_id: str
    t: float
    date_label: str
    moment: dict | None = None  # clip_key, theme, t_start, t_end, vote


def search_seconds(scan_db, text_vec: np.ndarray, model: str | None, top: int = 200, dates=None) -> list[tuple]:
    """(similarity, recording, t) of the *top* stored seconds most like
    *text_vec*, from the picture model *model* only, on *dates* if given."""
    metas = {m["recording_id"]: m["date_label"] for m in scan_db.recording_metas()}
    copied = scan_db.copies() if hasattr(scan_db, "copies") else {}
    sql = "SELECT p.recording_id, p.t, p.vec FROM pictures p"
    args: tuple = ()
    if model:
        sql += " JOIN picture_runs m ON m.recording_id = p.recording_id WHERE m.model = ?"
        args = (model,)
    best: list[tuple] = []
    batch_rid, batch_t, batch_v = [], [], []

    def flush() -> None:
        if not batch_v:
            return
        v = np.stack(batch_v)
        v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
        sims = v @ text_vec
        for i in np.argsort(-sims)[:top]:
            best.append((float(sims[i]), batch_rid[i], float(batch_t[i])))
        best.sort(key=lambda h: -h[0])
        del best[top:]
        batch_rid.clear(), batch_t.clear(), batch_v.clear()

    for rid, t, vec in scan_db.conn.execute(sql, args):
        if rid in copied or (dates and metas.get(rid) not in dates):
            continue
        v = np.frombuffer(vec, dtype="<f2").astype(np.float32)
        if v.shape[0] != text_vec.shape[0]:
            continue
        batch_rid.append(rid)
        batch_t.append(t)
        batch_v.append(v)
        if len(batch_v) >= 50_000:
            flush()
    flush()
    return best


def search(scan_db, ratings_db, text_vec: np.ndarray, model: str | None, top: int = 20, dates=None) -> list[Hit]:
    """The *top* stretches of footage most like *text_vec*, best first."""
    metas = {m["recording_id"]: m["date_label"] for m in scan_db.recording_metas()}
    hits: list[Hit] = []
    for score, rid, t in search_seconds(scan_db, text_vec, model, top=top * 20, dates=dates):
        if any(h.recording_id == rid and abs(h.t - t) < GAP_S for h in hits):
            continue
        hits.append(Hit(round(score, 3), rid, t, metas.get(rid, "?")))
        if len(hits) >= top:
            break
    if ratings_db is not None:
        for h in hits:
            row = ratings_db.conn.execute(
                "SELECT clip_key, theme, t_start, t_end FROM clips WHERE recording_id = ? AND t_start <= ? AND t_end >= ? "
                "ORDER BY t_end - t_start LIMIT 1",
                (h.recording_id, h.t, h.t),
            ).fetchone()
            if row is not None:
                vote = ratings_db.latest_vote(row["clip_key"])
                h.moment = {
                    "key": row["clip_key"], "theme": row["theme"], "t_start": row["t_start"],
                    "t_end": row["t_end"], "vote": vote["vote"] if vote else 0,
                }
    return hits


def rank_moments(moments: list[dict], text_vec: np.ndarray) -> list[dict]:
    """*moments* (``rate.list_moments``) with a picture, most like
    *text_vec* first, each with its ``search`` similarity."""
    from videobrowser.pictures import unit, unpack

    out = []
    for m in moments:
        pic = (m.get("features") or {}).get("picture")
        if not pic:
            continue
        v = unit(unpack(pic))
        if v.shape[0] != text_vec.shape[0]:
            continue
        out.append({**m, "search": round(float(v @ text_vec), 3)})
    out.sort(key=lambda m: -m["search"])
    return out
