from pathlib import Path

import numpy as np

from videobrowser.cleanup import find_stale
from videobrowser.db import ScanDB


def test_cleanup_lists_overlays_and_old_unknown_rows_and_deletes_nothing(tmp_path):
    db = ScanDB.open(tmp_path / "scan.sqlite")

    def add(rid, day, name):
        db.save_recording_meta(rid, "cockpit", 0, None, day, 60.0, [{"path": f"D:/x/{name}", "offset": 0.0, "duration": 60.0}])
        db.save_pictures(rid, "m", [(0.0, np.eye(4)[0], {})])

    add("A_RaceBox Track Sessionon 24-05-2025 11-20", "2025-05-24", "RaceBox Track Sessionon 24-05-2025 11-20.csv.mov")
    add("OLD_IMG_1", "unknown", "IMG_1.mov")
    add("NEW_IMG_1", "2025-08-01", "IMG_1.mov")
    add("LONER", "unknown", "att.mp4")
    stale = find_stale(db, is_overlay=lambda path: "RaceBox Track" in Path(path).name)
    assert [(s.recording_id, s.kind) for s in stale] == [
        ("A_RaceBox Track Sessionon 24-05-2025 11-20", "overlay"), ("OLD_IMG_1", "old unknown"),
    ]
    assert stale[1].rows == {"recording_meta": 1, "pictures": 1, "picture_runs": 1}
    assert db.conn.execute("SELECT COUNT(*) FROM recording_meta").fetchone()[0] == 4
    db.close()
