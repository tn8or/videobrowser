import json
from pathlib import Path

import numpy as np

from videobrowser.cli import main
from videobrowser.copies import copy_folders, find_copies, inside
from videobrowser.db import ScanDB
from videobrowser.ratings import ClipRecord, RatingsDB
from videobrowser.shorts import load_days


def _scan(tmp_path: Path) -> ScanDB:
    """GX1: 100 s on the camera's card. FC_GX1: Final Cut's copy of 30..80 s
    of it (its t = GX1's t - 30). GX2: another camera, same day. GX9: GX1's
    pictures but on another day."""
    rng = np.random.default_rng(0)
    shared = rng.normal(0, 1, 64) * 3  # all track footage looks a lot alike
    frames = [shared + rng.normal(0, 1, 64) for _ in range(100)]
    db = ScanDB.open(tmp_path / "scan.sqlite")

    def add(rid, folder, day, vecs, source="gps", duration=None):
        rows = [(float(t), v / np.linalg.norm(v), {}) for t, v in enumerate(vecs)]
        db.save_pictures(rid, "fake", rows)
        path = f"{folder}/{rid}.MP4"
        db.save_recording_meta(rid, "cockpit", 0, 1785571200.0, day, duration or float(len(vecs)),
                               [{"path": path, "offset": 0.0, "duration": float(len(vecs))}], start_source=source)

    add("GX1", "D:/cards/trackday", "2026-08-01", frames)
    add("FC_GX1", "D:/Final Cut Original Media/2026-08-01 (1)", "2026-08-01",
        [f + rng.normal(0, 0.05, 64) for f in frames[30:80]], source="clock")
    add("GX2", "D:/cards/trackday", "2026-08-01", [shared + rng.normal(0, 1, 64) for _ in range(100)])
    add("GX9", "D:/cards/other", "2026-08-02", frames)
    return db


def test_a_copy_is_found_at_its_offset_and_only_on_its_day(tmp_path: Path):
    db = _scan(tmp_path)
    found = find_copies(db)
    assert [(c.recording, c.canonical) for c in found] == [("FC_GX1", "GX1")]
    assert abs(found[0].offset - 30.0) < 1.5 and found[0].share >= 0.8
    folders = copy_folders(db, found)
    assert [(Path(f).name, n, k) for f, n, k in folders] == [("2026-08-01 (1)", 1, 1)]
    db.close()


def test_inside_wants_the_same_offset_not_just_alike_frames():
    rng = np.random.default_rng(1)
    a = rng.normal(0, 1, (50, 16))
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    t = np.arange(50.0)
    shuffled = a[rng.permutation(50)]  # the same frames, in another order
    assert inside((t, a), (t + 7, a))[1] == 1.0
    assert inside((t, a), (t, shuffled))[1] < 0.2


def test_copies_command_stores_them_hides_them_and_passes_votes_on(tmp_path: Path, capsys):
    db = _scan(tmp_path)
    db.close()
    ratings = RatingsDB.open()

    def moment(rid, t0):
        return ClipRecord("2026-08-01", rid, 100.0, "action", t0, t0 + 6, 1785571200.0 + t0, features={})

    on_copy = ratings.register(moment("FC_GX1", 10.0))
    original = ratings.register(moment("GX1", 40.0))  # the same seconds: 10 + 30
    ratings.vote(on_copy, 1, ["great"])
    ratings.close()
    assert main(["copies", "-o", str(tmp_path), "--dry-run"]) == 0
    assert "FC_GX1  =  GX1" in capsys.readouterr().out
    assert ScanDB.open(tmp_path / "scan.sqlite").copies() == {}
    assert main(["copies", "-o", str(tmp_path)]) == 0
    assert "nothing but copies" in capsys.readouterr().out
    db = ScanDB.open(tmp_path / "scan.sqlite")
    assert set(db.copies()) == {"FC_GX1"}
    assert "FC_GX1" not in load_days(db, tmp_path)["2026-08-01"].clocks
    db.close()
    ratings = RatingsDB.open()
    vote = ratings.latest_vote(original)
    assert vote["vote"] == 1 and vote["inherited_from"] == on_copy and json.loads(vote["tags"]) == ["great"]
    assert set(ratings.copies()) == {"FC_GX1"}
    ratings.close()
