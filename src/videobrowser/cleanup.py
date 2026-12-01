"""What could go from ``scan.sqlite``: a list, nothing is deleted.

Two kinds of rows are left over from earlier scans:

- **overlays**: RaceBox's data overlay rendered for Final Cut (ProRes 4444
  with an alpha channel, "RaceBox Track Sessionon ..."). Scan skips them now
  (``probe.has_alpha``), but recordings scanned before still have rows,
  above all their picture vectors;
- **old "unknown" rows**: recordings once scanned without a date that were
  scanned again on their real day (the same file found there), so their
  "unknown" rows are a stale second copy.

``videobrowser cleanup -o OUT --dry-run`` lists both, with how many rows
each has per table. Deleting is left to the person: there is no option for
it yet.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

# Tables keyed by recording_id, counted per recording.
TABLES = ("recordings", "recording_meta", "events", "motion", "vehicles", "tracks", "clips", "riding", "action",
          "bridges", "pictures", "picture_runs", "copies")


@dataclass
class Stale:
    recording_id: str
    date_label: str
    kind: str  # "overlay" or "old unknown"
    why: str
    rows: dict = field(default_factory=dict)


def _rows(db, rid: str) -> dict[str, int]:
    have = {r[0] for r in db.conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    out = {}
    for table in TABLES:
        if table not in have:
            continue
        cols = {r[1] for r in db.conn.execute(f"PRAGMA table_info({table})")}
        if "recording_id" not in cols:
            continue
        n = db.conn.execute(f"SELECT COUNT(*) FROM {table} WHERE recording_id = ?", (rid,)).fetchone()[0]
        if n:
            out[table] = n
    return out


def find_stale(db, is_overlay=None) -> list[Stale]:
    """Overlay recordings (*is_overlay*: path -> bool, by default the file's
    alpha channel) and "unknown" recordings whose file was scanned again on
    a real day."""
    if is_overlay is None:
        from videobrowser.probe import ProbeError, probe

        def is_overlay(path: Path) -> bool:
            try:
                return probe(path).has_alpha
            except (ProbeError, OSError):
                return False

    metas = list(db.recording_metas())
    dated_files: dict[str, str] = {}
    for m in metas:
        if m["date_label"] == "unknown":
            continue
        for ch in json.loads(m["chapters"]):
            dated_files[Path(ch["path"].replace("\\", "/")).name.lower()] = m["recording_id"]
    out = []
    for m in metas:
        chapters = json.loads(m["chapters"])
        if not chapters:
            continue
        first = Path(chapters[0]["path"].replace("\\", "/"))
        if is_overlay(Path(chapters[0]["path"])):
            out.append(Stale(m["recording_id"], m["date_label"], "overlay", "picture has an alpha channel"))
        elif m["date_label"] == "unknown" and first.name.lower() in dated_files:
            out.append(Stale(m["recording_id"], m["date_label"], "old unknown",
                             f"the same file is scanned on its day as {dated_files[first.name.lower()]}"))
    for s in out:
        s.rows = _rows(db, s.recording_id)
    return out
