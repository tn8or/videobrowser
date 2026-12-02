import json

import numpy as np

from videobrowser.cli import main
from videobrowser.db import ScanDB
from videobrowser.profile_check import check, judge
from videobrowser.profiles import CameraMap, resolve_profile


def test_judge_flags_only_a_clear_dash_on_a_camera_not_called_cockpit():
    assert judge("ground", 180, 0.55)[0] == "cockpit@180"
    assert judge("ground", 0, 0.3) is None
    assert judge("cockpit", 0, 0.9) is None


def test_profiles_command_and_its_map_keep_the_rotation(tmp_path, capsys):
    db = ScanDB.open(tmp_path / "scan.sqlite")

    def add(rid, profile, rotation, cockpit, track=0.9, n=80):
        db.save_pictures(rid, "m", [(float(t), np.eye(4)[0], {"look_cockpit": cockpit, "look_track": track}) for t in range(n)])
        db.save_recording_meta(rid, profile, rotation, 1785571200.0, "2026-08-01", float(n),
                               [{"path": f"{rid}.MP4", "offset": 0.0, "duration": float(n)}])

    add("GX1", "ground", 180, 0.6)  # onboard, called ground
    add("GX2", "ground", 0, 0.1)
    add("GX3", "ground", 0, 0.9, track=0.1)  # all in the paddock: not judged
    mismatches, rows = check(db)
    assert [m.recording_id for m in mismatches] == ["GX1"] and len(rows) == 2
    db.close()
    path = tmp_path / "map.json"
    assert main(["profiles", "-o", str(tmp_path), "--write-map", str(path), "--set", "GX9=rear@90"]) == 0
    assert json.loads(path.read_text())["recordings"] == {"GX1": "cockpit@180", "GX9": "rear@90"}
    assert "clearly wrong" in capsys.readouterr().out
    profile = resolve_profile(None, CameraMap.load(path), "GX1", "GX010001", 180, None)
    assert (profile.name, profile.rotation) == ("cockpit", 180)
    assert resolve_profile(None, CameraMap({"GX5": "side"}, {}), "GX5", "x", 0, None).name == "side"


def test_wrong_camera_tags_make_a_side_camera(tmp_path, capsys):
    from videobrowser.profile_check import side_cameras
    from videobrowser.ratings import WRONG_CAMERA, ClipRecord, RatingsDB

    db = ScanDB.open(tmp_path / "scan.sqlite")
    for rid in ("GX1", "GX2", "GX3"):
        db.save_recording_meta(rid, "ground", 0, 1785571200.0, "2026-08-01", 600.0,
                               [{"path": f"{rid}.MP4", "offset": 0.0, "duration": 600.0}])
    ratings = RatingsDB.open()

    def vote(rid, t, tags):
        key = ratings.register(ClipRecord(
            date_label="2026-08-01", recording_id=rid, recording_duration=600.0, theme="corner",
            t_start=t, t_end=t + 8, utc_start=1785571200.0 + t, camera="front",
            features={}, heuristic_score=1.0, files=[],
        ))
        ratings.vote(key, -1, tags)

    vote("GX1", 10, [WRONG_CAMERA]); vote("GX1", 100, [WRONG_CAMERA]); vote("GX1", 200, [])
    vote("GX2", 10, [WRONG_CAMERA])  # once is not enough
    vote("GX3", 10, [WRONG_CAMERA]); vote("GX3", 100, [WRONG_CAMERA])
    for t in (200, 300, 400): vote("GX3", t, [])  # 2 of 5: under half
    assert [r["recording_id"] for r in side_cameras(db, ratings)] == ["GX1"]
    ratings.close()
    db.close()

    assert main(["profiles", "-o", str(tmp_path)]) == 0
    assert "GX1 (ground): front -> side" in capsys.readouterr().out
    def role(db, rid):
        return next(m["facing"] for m in db.recording_metas() if m["recording_id"] == rid)

    db = ScanDB.open(tmp_path / "scan.sqlite")
    assert role(db, "GX1") is None  # a dry run
    db.close()
    assert main(["profiles", "-o", str(tmp_path), "--write-roles"]) == 0
    db = ScanDB.open(tmp_path / "scan.sqlite")
    assert role(db, "GX1") == "side" and db.facing_override("GX1") == "side"
    assert list((tmp_path / "backups").glob("scan-before-roles-*.sqlite"))
    db.close()
    assert "none to change" in (main(["profiles", "-o", str(tmp_path)]) == 0 and capsys.readouterr().out)
