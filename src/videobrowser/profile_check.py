"""Does each recording's camera profile fit what its pictures show?

The scan guesses each recording's mount (``profiles.py``: cockpit, side,
rear, ground, ...) from a few frames. A wrong guess costs moments: a cockpit
camera taken for "ground" gets no mask over its own dash and handlebars. The
pictures (``pictures.py``, one a second) say more, over the whole recording:
``look_cockpit``, the share that goes to "the dashboard and handlebars of a
motorcycle filling the view", averaged over the seconds on track
(``look_track`` at least 0.5; in the paddock neither description fits).

On the first 103 recordings that average was 0.25 (median) for those called
cockpit and 0.14 for "ground", so it does not tell every mount apart; but
every recording not called cockpit at ``COCKPIT_FROM`` or more that was
looked at (4 of 4) was an onboard camera with the dash in view. Those are
the clear cases this reports. Which way up a picture is cannot be told from
the stored vectors: CLIP's "upside-down photo" share was high for upright
footage too, so it is not used.

``videobrowser profiles -o OUT`` lists the mismatches and with
``--write-map FILE`` writes a camera map for ``scan --map FILE --force`` that
keeps each recording's rotation ("cockpit@180").
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

COCKPIT_FROM = 0.45
ON_TRACK = 0.5
# Fewer seconds on track than this: too little to judge.
MIN_SECONDS = 60


@dataclass
class Mismatch:
    recording_id: str
    date_label: str
    profile: str
    rotation: int
    cockpit: float
    suggest: str  # "cockpit@<rotation>": for a camera map
    why: str


def judge(profile: str, rotation: int, cockpit: float) -> tuple[str, str] | None:
    """(suggested map entry, why) when the pictures clearly disagree with
    *profile*, None otherwise."""
    if profile != "cockpit" and cockpit >= COCKPIT_FROM:
        return f"cockpit@{rotation}", f"the dash is in view on track ({cockpit:.0%}) but the profile is {profile}"
    return None


def check(db) -> tuple[list[Mismatch], list[dict]]:
    """(mismatches, one row per recording judged) for the recordings with
    pictures of the model in use, copies and overlays left out."""
    from videobrowser.pictures import model_in_use

    model = model_in_use(db.picture_models())
    copied = db.copies() if hasattr(db, "copies") else {}
    rows, out = [], []
    for meta in db.recording_metas():
        rid = meta["recording_id"]
        if rid in copied:
            continue
        looks = [
            json.loads(lk)
            for (lk,) in db.conn.execute(
                "SELECT p.looks FROM pictures p JOIN picture_runs m ON m.recording_id = p.recording_id "
                "WHERE p.recording_id = ? AND m.model = ?",
                (rid, model),
            )
        ]
        on_track = [lk.get("look_cockpit", 0.0) for lk in looks if lk.get("look_track", 0.0) >= ON_TRACK]
        if len(on_track) < MIN_SECONDS:
            continue
        cockpit = round(float(np.mean(on_track)), 3)
        row = {
            "recording_id": rid, "date_label": meta["date_label"], "profile": meta["profile"],
            "rotation": int(meta["rotation"]), "cockpit": cockpit, "seconds_on_track": len(on_track),
        }
        rows.append(row)
        verdict = judge(row["profile"], row["rotation"], cockpit)
        if verdict is not None:
            out.append(Mismatch(rid, row["date_label"], row["profile"], row["rotation"], cockpit, *verdict))
    return out, rows


def camera_map(mismatches: list[Mismatch], extra: dict[str, str] | None = None) -> dict:
    """A ``--map`` file (``profiles.CameraMap``) giving each mismatch the
    profile the pictures suggest, plus *extra* entries."""
    return {"recordings": {**{m.recording_id: m.suggest for m in mismatches}, **(extra or {})}}
