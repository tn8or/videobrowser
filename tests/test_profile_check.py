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
