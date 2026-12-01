import numpy as np

from videobrowser.db import ScanDB
from videobrowser.pictures import pack
from videobrowser.ratings import ClipRecord, RatingsDB
from videobrowser.search import rank_moments, search


def test_search_finds_the_matching_seconds_once_per_stretch_and_their_moment(tmp_path):
    rng = np.random.default_rng(0)
    target = rng.normal(0, 1, 16)
    target /= np.linalg.norm(target)
    db = ScanDB.open(tmp_path / "scan.sqlite")
    rows = []
    for t in range(60):
        v = rng.normal(0, 1, 16)
        if 20 <= t < 24 or t == 50:  # the described picture
            v = target + rng.normal(0, 0.05, 16)
        rows.append((float(t), v / np.linalg.norm(v), {}))
    db.save_pictures("GX1", "m", rows)
    db.save_recording_meta("GX1", "cockpit", 0, 1785571200.0, "2026-08-01", 60.0,
                           [{"path": "GX010001.MP4", "offset": 0.0, "duration": 60.0}])
    db.save_pictures("OTHER", "another-model", [(0.0, target, {})])  # another picture model: not searched
    ratings = RatingsDB.open(tmp_path / "r.sqlite")
    key = ratings.register(ClipRecord("2026-08-01", "GX1", 60.0, "duel", 18.0, 26.0, 1785571218.0, features={}))
    ratings.vote(key, 1)
    hits = search(db, ratings, target, "m", top=2)
    assert [round(h.t) for h in hits][0] in range(20, 24) and round(hits[1].t) == 50  # 20..23 is one stretch
    assert hits[0].moment["key"] == key and hits[0].moment["vote"] == 1 and hits[1].moment is None
    assert all(h.recording_id == "GX1" for h in search(db, None, target, "m", top=5))
    assert search(db, None, target, "m", top=5, dates=["2026-08-02"]) == []
    ratings.close()
    db.close()


def test_rank_moments_by_their_mean_picture():
    a, b = np.eye(4)[0], np.eye(4)[1]
    moments = [{"key": "x", "features": {"picture": pack(b)}}, {"key": "y", "features": {"picture": pack(a)}},
               {"key": "z", "features": {}}]
    ranked = rank_moments(moments, a)
    assert [m["key"] for m in ranked] == ["y", "x"] and ranked[0]["search"] == 1.0
