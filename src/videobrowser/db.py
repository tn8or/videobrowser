from __future__ import annotations

import sqlite3
from dataclasses import dataclass
import json
from datetime import datetime, timezone
from pathlib import Path


SCHEMA = """
CREATE TABLE IF NOT EXISTS recordings (
    recording_id TEXT PRIMARY KEY,
    profile TEXT NOT NULL,
    duration REAL NOT NULL,
    processed INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS files (
    path TEXT PRIMARY KEY,
    recording_id TEXT NOT NULL,
    chapter INTEGER NOT NULL,
    duration REAL NOT NULL,
    processed INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    recording_id TEXT NOT NULL,
    type TEXT NOT NULL,
    t_start REAL NOT NULL,
    t_end REAL NOT NULL,
    score REAL NOT NULL,
    track_id TEXT,
    clip_path TEXT,
    extra TEXT
);

-- Per-recording facts the ``shorts`` stage needs without re-scanning.
CREATE TABLE IF NOT EXISTS recording_meta (
    recording_id TEXT PRIMARY KEY,
    profile TEXT NOT NULL,
    rotation INTEGER NOT NULL DEFAULT 0,
    start_utc REAL,
    date_label TEXT NOT NULL,
    duration REAL NOT NULL,
    chapters TEXT NOT NULL
);

-- Scene motion per second (JSON [[t, motion], ...]): tells the shorts when
-- the bike stands still on footage without GPS.
CREATE TABLE IF NOT EXISTS motion (
    recording_id TEXT PRIMARY KEY,
    samples TEXT NOT NULL
);

-- Share of frames per second with a car, van or truck in view (JSON
-- [[t, share], ...]): tells the shorts when the bike is in the paddock.
CREATE TABLE IF NOT EXISTS vehicles (
    recording_id TEXT PRIMARY KEY,
    samples TEXT NOT NULL
);

-- Share of frames per second where the camera rides on a moving bike
-- (JSON [[t, share], ...], ``motion.MountWatch``): tells the shorts track
-- from paddock on footage without GPS. No row: the recording showed no part
-- of a bike that stays put (helmet camera, camera in the hand).
CREATE TABLE IF NOT EXISTS riding (
    recording_id TEXT PRIMARY KEY,
    samples TEXT NOT NULL
);

-- Every time (s, recording time) the camera rode under a bridge over the
-- track (JSON [t, ...], ``bridge.py``), for recordings without GPS searched
-- whole for them: the shorts tell track from paddock by them.
CREATE TABLE IF NOT EXISTS bridges (
    recording_id TEXT PRIMARY KEY,
    passes TEXT NOT NULL
);

-- What there is to see per second (JSON [[t, riders, kerb], ...],
-- ``action.py``): the most other riders in one frame and the share of frames
-- with a kerb close by. Shorts need one of them in view.
CREATE TABLE IF NOT EXISTS action (
    recording_id TEXT PRIMARY KEY,
    samples TEXT NOT NULL
);

-- Rider boxes inside the clip windows (JSON [[track_id, t, x1, y1, x2, y2,
-- frame_w, frame_h], ...]): what the vertical crop follows, without
-- re-running the detector.
-- "front"/"rear" set by hand for every recording whose id contains camera
-- (e.g. "GX"); wins over the scene-flow reading.
CREATE TABLE IF NOT EXISTS facing_overrides (
    camera TEXT PRIMARY KEY,
    facing TEXT NOT NULL
);

-- A recording's start on the day's clock, set by hand (``sync-nudge`` or
-- the rating page's nudge buttons): used instead of the automatic sync.
-- With relative_to, the start is that recording's start plus relative_s,
-- so the pair stays together if the other camera's sync changes;
-- start_utc is used when relative_to is not on the day.
CREATE TABLE IF NOT EXISTS sync_overrides (
    date_label TEXT NOT NULL,
    recording_id TEXT NOT NULL,
    start_utc REAL NOT NULL,
    relative_to TEXT,
    relative_s REAL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (date_label, recording_id)
);

CREATE TABLE IF NOT EXISTS tracks (
    recording_id TEXT PRIMARY KEY,
    points TEXT NOT NULL
);

-- One image embedding a second (``pictures.py``): float16 vector and the
-- ``LOOKS`` shares as JSON. ``picture_runs`` marks a recording as done with
-- a model, also when it had no frames.
CREATE TABLE IF NOT EXISTS pictures (
    recording_id TEXT NOT NULL,
    t REAL NOT NULL,
    vec BLOB NOT NULL,
    looks TEXT NOT NULL,
    PRIMARY KEY (recording_id, t)
);

CREATE TABLE IF NOT EXISTS picture_runs (
    recording_id TEXT PRIMARY KEY,
    model TEXT NOT NULL
);

-- Recordings that hold another one's footage (``copies.py``): scan and
-- shorts leave them out. canonical t = this recording's t + offset.
CREATE TABLE IF NOT EXISTS copies (
    recording_id TEXT PRIMARY KEY,
    canonical TEXT NOT NULL,
    offset REAL NOT NULL,
    share REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS clips (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    recording_id TEXT NOT NULL,
    t_start REAL NOT NULL,
    t_end REAL NOT NULL,
    types TEXT NOT NULL,
    score REAL NOT NULL,
    clip_path TEXT,
    vertical_path TEXT
);
"""


@dataclass
class ScanDB:
    path: Path
    conn: sqlite3.Connection

    @classmethod
    def open(cls, path: Path) -> ScanDB:
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(path, timeout=30.0)
        conn.execute("PRAGMA busy_timeout=30000;")
        conn.row_factory = sqlite3.Row
        conn.executescript(SCHEMA)
        columns = {row[1] for row in conn.execute("PRAGMA table_info(recording_meta)")}
        if "start_source" not in columns:
            # How start_utc was found: "gps", "racebox-motion" or "clock".
            conn.execute("ALTER TABLE recording_meta ADD COLUMN start_source TEXT")
        if "facing" not in columns:
            # "front"/"rear" from scene flow; NULL falls back to the profile.
            conn.execute("ALTER TABLE recording_meta ADD COLUMN facing TEXT")
        conn.execute(
            "CREATE TABLE IF NOT EXISTS scans (id INTEGER PRIMARY KEY, started_at TEXT, note TEXT)"
        )
        conn.execute(
            "INSERT INTO scans(started_at, note) VALUES (?, ?)",
            (datetime.now(timezone.utc).isoformat(), path.name),
        )
        conn.commit()
        return cls(path=path, conn=conn)

    def close(self) -> None:
        self.conn.close()

    def is_processed(self, recording_id: str) -> bool:
        row = self.conn.execute(
            "SELECT processed FROM recordings WHERE recording_id = ?",
            (recording_id,),
        ).fetchone()
        return bool(row and row["processed"])

    def mark_recording(self, recording_id: str, profile: str, duration: float, processed: bool) -> None:
        self.conn.execute(
            """
            INSERT INTO recordings(recording_id, profile, duration, processed, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(recording_id) DO UPDATE SET
                profile=excluded.profile,
                duration=excluded.duration,
                processed=excluded.processed,
                updated_at=excluded.updated_at
            """,
            (
                recording_id,
                profile,
                duration,
                int(processed),
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        self.conn.commit()

    def replace_events(self, recording_id: str, events: list[tuple]) -> None:
        self.conn.execute("DELETE FROM events WHERE recording_id = ?", (recording_id,))
        self.conn.executemany(
            """
            INSERT INTO events(recording_id, type, t_start, t_end, score, track_id, clip_path, extra)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            events,
        )
        self.conn.commit()

    def save_recording_meta(
        self,
        recording_id: str,
        profile: str,
        rotation: int,
        start_utc: float | None,
        date_label: str,
        duration: float,
        chapters: list[dict],
        start_source: str | None = None,
        facing: str | None = None,
    ) -> None:
        """*chapters*: ``[{"path", "offset", "duration"}, ...]`` in recording order.

        *start_source*: how *start_utc* was found ("gps", "racebox-motion"
        or "clock"); overlays go only on the first two. *facing*: "front"
        or "rear" when scene flow told, else None (the profile decides).
        """
        self.conn.execute(
            """
            INSERT INTO recording_meta(
                recording_id, profile, rotation, start_utc, date_label, duration, chapters,
                start_source, facing
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(recording_id) DO UPDATE SET
                profile=excluded.profile,
                rotation=excluded.rotation,
                start_utc=excluded.start_utc,
                date_label=excluded.date_label,
                duration=excluded.duration,
                chapters=excluded.chapters,
                start_source=excluded.start_source,
                facing=excluded.facing
            """,
            (
                recording_id, profile, rotation, start_utc, date_label, duration,
                json.dumps(chapters), start_source, facing,
            ),
        )
        self.conn.commit()

    def set_facing_override(self, camera: str, facing: str) -> None:
        self.conn.execute(
            "INSERT INTO facing_overrides(camera, facing) VALUES (?, ?) "
            "ON CONFLICT(camera) DO UPDATE SET facing=excluded.facing",
            (camera, facing),
        )
        self.conn.commit()

    def clear_facing_overrides(self) -> None:
        self.conn.execute("DELETE FROM facing_overrides")
        self.conn.commit()

    def facing_override(self, recording_id: str) -> str | None:
        """The hand-set facing whose camera text occurs in *recording_id*."""
        for row in self.conn.execute("SELECT camera, facing FROM facing_overrides ORDER BY length(camera) DESC"):
            if row["camera"] in recording_id:
                return row["facing"]
        return None

    def set_facing(self, recording_id: str, facing: str | None) -> None:
        self.conn.execute(
            "UPDATE recording_meta SET facing = ? WHERE recording_id = ?", (facing, recording_id)
        )
        self.conn.commit()

    def set_sync_override(
        self,
        date_label: str,
        recording_id: str,
        start_utc: float,
        relative_to: str | None = None,
        relative_s: float | None = None,
    ) -> None:
        self.conn.execute(
            "INSERT INTO sync_overrides(date_label, recording_id, start_utc, relative_to, relative_s, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(date_label, recording_id) DO UPDATE SET "
            "start_utc = excluded.start_utc, relative_to = excluded.relative_to, "
            "relative_s = excluded.relative_s, updated_at = excluded.updated_at",
            (
                date_label, recording_id, float(start_utc), relative_to,
                None if relative_s is None else float(relative_s),
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        self.conn.commit()

    def clear_sync_override(self, date_label: str, recording_id: str) -> bool:
        cur = self.conn.execute(
            "DELETE FROM sync_overrides WHERE date_label = ? AND recording_id = ?", (date_label, recording_id)
        )
        self.conn.commit()
        return cur.rowcount > 0

    def sync_overrides(self, date_label: str) -> dict[str, dict]:
        """recording id -> {start_utc, relative_to, relative_s} set by hand for the day."""
        return {
            row["recording_id"]: {
                "start_utc": row["start_utc"], "relative_to": row["relative_to"], "relative_s": row["relative_s"],
            }
            for row in self.conn.execute(
                "SELECT * FROM sync_overrides WHERE date_label = ?", (date_label,)
            )
        }

    def save_tracks(self, recording_id: str, points: list) -> None:
        """*points*: ``TrackPoint``-like objects (track_id, t, box, frame size)."""
        self.conn.execute(
            "INSERT OR REPLACE INTO tracks(recording_id, points) VALUES (?, ?)",
            (
                recording_id,
                json.dumps(
                    [
                        [p.track_id, round(p.t, 2), round(p.x1, 1), round(p.y1, 1),
                         round(p.x2, 1), round(p.y2, 1), p.frame_w, p.frame_h]
                        for p in points
                    ]
                ),
            ),
        )
        self.conn.commit()

    def tracks(self, recording_id: str) -> list[list]:
        row = self.conn.execute(
            "SELECT points FROM tracks WHERE recording_id = ?", (recording_id,)
        ).fetchone()
        return json.loads(row["points"]) if row else []

    def clips_for(self, recording_id: str) -> list[sqlite3.Row]:
        return list(
            self.conn.execute(
                "SELECT * FROM clips WHERE recording_id = ? ORDER BY t_start", (recording_id,)
            )
        )

    def events_for(self, recording_id: str) -> list[sqlite3.Row]:
        return list(
            self.conn.execute(
                "SELECT * FROM events WHERE recording_id = ? ORDER BY t_start", (recording_id,)
            )
        )

    def set_clip_path(self, clip_id: int, column: str, path: str | None) -> None:
        """Record an exported file: *column* is ``clip_path`` or ``vertical_path``."""
        if column not in ("clip_path", "vertical_path"):
            raise ValueError(column)
        self.conn.execute(f"UPDATE clips SET {column} = ? WHERE id = ?", (path, clip_id))
        self.conn.commit()

    def replace_clips(self, recording_id: str, clips: list[tuple]) -> None:
        """*clips*: ``(t_start, t_end, types, score, clip_path, vertical_path)`` rows."""
        self.conn.execute("DELETE FROM clips WHERE recording_id = ?", (recording_id,))
        self.conn.executemany(
            """
            INSERT INTO clips(recording_id, t_start, t_end, types, score, clip_path, vertical_path)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [(recording_id, *row) for row in clips],
        )
        self.conn.commit()

    def save_motion(self, recording_id: str, samples: list[tuple[float, float]]) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO motion(recording_id, samples) VALUES (?, ?)",
            (recording_id, json.dumps([[round(t, 1), round(m, 2)] for t, m in samples])),
        )
        self.conn.commit()

    def motion(self) -> dict[str, list[tuple[float, float]]]:
        return {
            row["recording_id"]: [(float(t), float(m)) for t, m in json.loads(row["samples"])]
            for row in self.conn.execute("SELECT * FROM motion")
        }

    def save_vehicles(self, recording_id: str, samples: list[tuple[float, float]]) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO vehicles(recording_id, samples) VALUES (?, ?)",
            (recording_id, json.dumps([[round(t, 1), round(v, 2)] for t, v in samples])),
        )
        self.conn.commit()

    def vehicles(self) -> dict[str, list[tuple[float, float]]]:
        return {
            row["recording_id"]: [(float(t), float(v)) for t, v in json.loads(row["samples"])]
            for row in self.conn.execute("SELECT * FROM vehicles")
        }

    def save_riding(self, recording_id: str, samples: list[tuple[float, float]] | None) -> None:
        if samples is None:
            self.conn.execute("DELETE FROM riding WHERE recording_id = ?", (recording_id,))
        else:
            self.conn.execute(
                "INSERT OR REPLACE INTO riding(recording_id, samples) VALUES (?, ?)",
                (recording_id, json.dumps([[round(t, 1), round(v, 2)] for t, v in samples])),
            )
        self.conn.commit()

    def riding(self) -> dict[str, list[tuple[float, float]]]:
        return {
            row["recording_id"]: [(float(t), float(v)) for t, v in json.loads(row["samples"])]
            for row in self.conn.execute("SELECT * FROM riding")
        }

    def save_bridges(self, recording_id: str, passes: list[float] | None) -> None:
        if passes is None:
            self.conn.execute("DELETE FROM bridges WHERE recording_id = ?", (recording_id,))
        else:
            self.conn.execute(
                "INSERT OR REPLACE INTO bridges(recording_id, passes) VALUES (?, ?)",
                (recording_id, json.dumps([round(t, 2) for t in passes])),
            )
        self.conn.commit()

    def bridges(self) -> dict[str, list[float]]:
        return {
            row["recording_id"]: [float(t) for t in json.loads(row["passes"])]
            for row in self.conn.execute("SELECT * FROM bridges")
        }

    def save_action(self, recording_id: str, samples: list[tuple]) -> None:
        """(t, riders, kerb share, nearest rider height, red lamp, own
        cockpit in view) per second; scans from before have fewer values per row."""
        rows = [
            [round(row[0], 1), int(row[1]), round(row[2], 2)]
            + [round(v, 3) for v in row[3:4]]
            + [int(v) for v in row[4:6]]
            for row in samples
        ]
        self.conn.execute(
            "INSERT OR REPLACE INTO action(recording_id, samples) VALUES (?, ?)",
            (recording_id, json.dumps(rows)),
        )
        self.conn.commit()

    def action(self) -> dict[str, list[tuple]]:
        return {
            row["recording_id"]: [
                (
                    float(r[0]), int(r[1]), float(r[2]),
                    float(r[3]) if len(r) > 3 else 0.0, int(r[4]) if len(r) > 4 else 0,
                    int(r[5]) if len(r) > 5 else 0,
                )
                for r in json.loads(row["samples"])
            ]
            for row in self.conn.execute("SELECT * FROM action")
        }

    def save_pictures(self, recording_id: str, model: str, rows: list) -> None:
        """*rows*: (t, vector, looks dict) from ``pictures.PictureSampler``."""
        import numpy as np

        self.conn.execute("DELETE FROM pictures WHERE recording_id = ?", (recording_id,))
        self.conn.executemany(
            "INSERT OR REPLACE INTO pictures(recording_id, t, vec, looks) VALUES (?, ?, ?, ?)",
            [
                (recording_id, round(float(t), 3), np.asarray(v, dtype="<f2").tobytes(), json.dumps(lk, sort_keys=True))
                for t, v, lk in rows
            ],
        )
        self.conn.execute(
            "INSERT INTO picture_runs(recording_id, model) VALUES (?, ?) "
            "ON CONFLICT(recording_id) DO UPDATE SET model = excluded.model",
            (recording_id, model),
        )
        self.conn.commit()

    def pictures_done(self, recording_id: str, model: str) -> bool:
        row = self.conn.execute(
            "SELECT model FROM picture_runs WHERE recording_id = ?", (recording_id,)
        ).fetchone()
        return row is not None and row["model"] == model

    def recordings_with_pictures(self, model: str | None = None) -> set[str]:
        """Recordings with picture rows; with *model*, only those embedded
        with it (``picture_runs``)."""
        if model is None:
            return {r[0] for r in self.conn.execute("SELECT DISTINCT recording_id FROM pictures")}
        return {
            r[0]
            for r in self.conn.execute(
                "SELECT DISTINCT p.recording_id FROM pictures p "
                "JOIN picture_runs m ON m.recording_id = p.recording_id WHERE m.model = ?",
                (model,),
            )
        }

    def save_copies(self, found: list) -> None:
        """Replace the stored copies with *found* (``copies.Copy``)."""
        self.conn.execute("DELETE FROM copies")
        self.conn.executemany(
            "INSERT INTO copies(recording_id, canonical, offset, share) VALUES (?, ?, ?, ?)",
            [(c.recording, c.canonical, c.offset, c.share) for c in found],
        )
        self.conn.commit()

    def copies(self) -> dict[str, tuple[str, float]]:
        """{recording id: (the recording it copies, offset)}."""
        return {r[0]: (r[1], float(r[2])) for r in self.conn.execute("SELECT recording_id, canonical, offset FROM copies")}

    def picture_models(self) -> dict[str, str]:
        """{recording id: the picture model it was embedded with}."""
        return {r[0]: r[1] for r in self.conn.execute("SELECT recording_id, model FROM picture_runs")}

    def pictures_between(self, recording_id: str, t0: float, t1: float) -> list[tuple]:
        """(t, vector bytes, looks JSON) of *recording_id* from *t0* to *t1*."""
        return [
            (r["t"], r["vec"], r["looks"])
            for r in self.conn.execute(
                "SELECT t, vec, looks FROM pictures WHERE recording_id = ? AND t >= ? AND t <= ? ORDER BY t",
                (recording_id, t0, t1),
            )
        ]

    def recording_metas(self) -> list[sqlite3.Row]:
        return list(self.conn.execute("SELECT * FROM recording_meta ORDER BY start_utc"))

    def all_events(self) -> list[sqlite3.Row]:
        return list(self.conn.execute("SELECT * FROM events ORDER BY recording_id, t_start"))

    def all_clips(self) -> list[sqlite3.Row]:
        return list(self.conn.execute("SELECT * FROM clips ORDER BY recording_id, t_start"))
