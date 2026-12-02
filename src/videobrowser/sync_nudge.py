"""Place a recording on the day's clock by hand (``videobrowser sync-nudge``
and the nudge buttons on the rating page).

The automatic sync (``sync.py``) gets most cameras to the frame, but a
camera whose GPS start is further off than the audio search reaches, or
whose engine sound is drowned by wind, stays seconds out. A nudge moves
that recording's start by some seconds and stores the result in
``sync_overrides`` (scan.sqlite); the next ``shorts`` run uses it instead of
the automatic sync. Given the camera it was lined up against, the start is
kept relative to that one, so the pair stays together if its sync changes.
"""

from __future__ import annotations

import json
from pathlib import Path

from videobrowser.db import ScanDB


def shown_starts(out_dir: Path, date_label: str, db: ScanDB | None = None) -> dict[str, float]:
    """Each recording's start as the last ``shorts`` run placed it (what its
    files were cut with), else as the scan found it."""
    starts: dict[str, float] = {}
    if db is not None:
        for row in db.recording_metas():
            if row["date_label"] == date_label and row["start_utc"] is not None:
                starts[row["recording_id"]] = float(row["start_utc"])
    moments = out_dir / "shorts" / date_label / "moments.json"
    if moments.is_file():
        try:
            cameras = json.loads(moments.read_text(encoding="utf-8")).get("cameras", {})
        except (OSError, ValueError):
            cameras = {}
        for rid, cam in cameras.items():
            if cam.get("start_utc") is not None:
                starts[rid] = float(cam["start_utc"])
    return starts


def nudge(
    out_dir: Path,
    date_label: str,
    recording_id: str,
    seconds: float,
    relative_to: str | None = None,
    from_shown: bool = False,
) -> dict:
    """Move *recording_id*'s start *seconds* later (negative: earlier) and
    store it. The base is its hand-set start when there is one, else where
    the last ``shorts`` run put it; *from_shown* always starts from the
    latter (the rating page: its files were cut with that start). Returns
    {before, after, relative_to, relative_s}."""
    db = ScanDB.open(out_dir / "scan.sqlite")
    try:
        shown = shown_starts(out_dir, date_label, db)
        if recording_id not in shown:
            raise KeyError(f"{recording_id} has no start on {date_label}")
        current = {} if from_shown else db.sync_overrides(date_label)

        def start_of(rid: str) -> float:
            return float(current[rid]["start_utc"]) if rid in current else shown[rid]

        before = start_of(recording_id)
        after = before + float(seconds)
        rel = None
        if relative_to and relative_to != recording_id:
            if relative_to not in shown:
                raise KeyError(f"{relative_to} has no start on {date_label}")
            rel = after - start_of(relative_to)
        else:
            relative_to = None
        db.set_sync_override(date_label, recording_id, after, relative_to, rel)
        return {"before": before, "after": after, "relative_to": relative_to, "relative_s": rel}
    finally:
        db.close()


def clear(out_dir: Path, date_label: str, recording_id: str) -> bool:
    db = ScanDB.open(out_dir / "scan.sqlite")
    try:
        return db.clear_sync_override(date_label, recording_id)
    finally:
        db.close()
