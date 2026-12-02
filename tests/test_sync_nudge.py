import json
import os
from pathlib import Path

from videobrowser.cli import main
from videobrowser.db import ScanDB
from videobrowser.rate import file_recording, sync_nudge
from videobrowser.ratings import ClipRecord, RatingsDB
from videobrowser.sync import CameraClock, align, apply_overrides
from videobrowser.sync_nudge import nudge

DAY = "2026-07-31"


def _scan(tmp_path, starts=None):
    out = tmp_path / "out"
    db = ScanDB.open(out / "scan.sqlite")
    for rid, start in {"REAR": 1000.0, "FRONT": 990.0}.items():
        db.save_recording_meta(rid, "ground", 0, start, DAY, 600.0, [])
    db.close()
    if starts:
        day_dir = out / "shorts" / DAY
        day_dir.mkdir(parents=True)
        cams = {rid: {"start_utc": s, "sync": "racebox"} for rid, s in starts.items()}
        (day_dir / "moments.json").write_text(json.dumps({"cameras": cams}), encoding="utf-8")
    return out


def _clocks():
    return [CameraClock("REAR", 1000.0, 600.0, []), CameraClock("FRONT", 990.0, 600.0, [])]


def test_align_uses_a_hand_set_start_instead_of_the_automatic_sync(monkeypatch):
    import videobrowser.sync as sync

    monkeypatch.setattr(sync, "audio_offset", lambda reference, clock: 0.5)
    clocks = _clocks()
    align(clocks, overrides={"FRONT": {"start_utc": 988.4, "relative_to": None, "relative_s": None}})
    by_id = {c.recording_id: c for c in clocks}
    assert by_id["FRONT"].start_utc == 988.4 and by_id["FRONT"].source == "manual"
    assert by_id["REAR"].start_utc == 1000.0  # alone in its group now: nothing to align to


def test_a_relative_override_follows_the_other_camera():
    clocks = _clocks()
    clocks[0].start_utc = 1003.0  # the rear camera's sync moved since
    apply_overrides(clocks, {"FRONT": {"start_utc": 988.4, "relative_to": "REAR", "relative_s": -11.6}})
    assert clocks[1].start_utc == 1003.0 - 11.6 and clocks[1].source == "manual"


def test_nudge_from_the_last_shorts_run_and_cumulative_from_the_cli(tmp_path):
    out = _scan(tmp_path, {"REAR": 1001.0, "FRONT": 990.0})
    done = nudge(out, DAY, "FRONT", -1.6, relative_to="REAR")
    assert done["before"] == 990.0 and abs(done["after"] - 988.4) < 1e-9
    assert abs(done["relative_s"] - (988.4 - 1001.0)) < 1e-9
    again = nudge(out, DAY, "FRONT", -0.1)  # the CLI adds to the hand-set start
    assert abs(again["after"] - 988.3) < 1e-9 and again["relative_to"] is None
    page = nudge(out, DAY, "FRONT", -1.6, from_shown=True)  # the page: from what its files show
    assert abs(page["after"] - 988.4) < 1e-9
    db = ScanDB.open(out / "scan.sqlite")
    assert abs(db.sync_overrides(DAY)["FRONT"]["start_utc"] - 988.4) < 1e-9
    db.close()


def test_sync_nudge_command_sets_and_clears(tmp_path, capsys):
    out = _scan(tmp_path)
    assert main(["sync-nudge", DAY, "FRONT", "-1.5", "-o", str(out), "--to", "REAR"]) == 0
    assert "-1.500 s" in capsys.readouterr().out
    db = ScanDB.open(out / "scan.sqlite")
    assert db.sync_overrides(DAY)["FRONT"]["relative_to"] == "REAR"
    db.close()
    assert main(["sync-nudge", DAY, "FRONT", "-o", str(out), "--clear"]) == 0
    db = ScanDB.open(out / "scan.sqlite")
    assert db.sync_overrides(DAY) == {}
    db.close()
    assert main(["sync-nudge", DAY, "NOPE", "1", "-o", str(out)]) == 1


def test_file_recording_from_the_database_or_the_piece_name():
    clip = {"recording_id": "REAR", "why": json.dumps(["extra angle: front camera FRONT"])}
    assert file_recording(clip, "02a_124555_action_rear.mp4") == "REAR"
    assert file_recording(clip, "02b_124555_action_front.mp4") == "FRONT"
    assert file_recording(clip, "02b_x.mp4", stored="OTHER") == "OTHER"
    assert file_recording({"recording_id": "REAR", "why": "[]"}, "02b_x.mp4") is None


def test_the_rating_page_saves_a_nudge_for_the_file_it_moved(tmp_path):
    out = _scan(tmp_path, {"REAR": 1001.0, "FRONT": 990.0})
    piece_dir = out / "shorts" / DAY / "action-11"
    piece_dir.mkdir(parents=True)
    rear, front = piece_dir / "02a_x_rear.mp4", piece_dir / "02b_x_front.mp4"
    rear.write_bytes(b"rear")
    front.write_bytes(b"front")
    db = RatingsDB.open(Path(os.environ["VIDEOBROWSER_RATINGS"]))
    key = db.register(ClipRecord(
        date_label=DAY, recording_id="REAR", recording_duration=600.0, theme="action",
        t_start=10.0, t_end=18.0, utc_start=1011.0, camera="rear+front", features={},
        files=[("short", rear, 1011.0, "REAR"), ("short", front, 1011.0, "FRONT")],
    ))
    done = sync_nudge(db, key, 1, -1.6, 0, None)  # finds scan.sqlite above the files
    db.close()
    assert done["recording"] == "FRONT" and done["relative_to"] == "REAR"
    assert abs(done["after"] - 988.4) < 1e-9


def test_the_rating_page_finds_the_scan_dir_when_started_on_a_subfolder(tmp_path):
    out = _scan(tmp_path, {"REAR": 1001.0, "FRONT": 990.0})
    piece_dir = out / "shorts" / DAY / "action-11"
    piece_dir.mkdir(parents=True)
    rear, front = piece_dir / "02a_x_rear.mp4", piece_dir / "02b_x_front.mp4"
    rear.write_bytes(b"rear")
    front.write_bytes(b"front")
    db = RatingsDB.open(Path(os.environ["VIDEOBROWSER_RATINGS"]))
    key = db.register(ClipRecord(
        date_label=DAY, recording_id="REAR", recording_duration=600.0, theme="action",
        t_start=10.0, t_end=18.0, utc_start=1011.0, camera="rear+front", features={},
        files=[("short", rear, 1011.0, "REAR"), ("short", front, 1011.0, "FRONT")],
    ))
    done = sync_nudge(db, key, 1, -1.6, 0, out / "shorts")  # rate -o OUT/shorts
    db.close()
    assert done["recording"] == "FRONT" and abs(done["after"] - 988.4) < 1e-9


def test_chained_relative_overrides_follow_each_other_in_order():
    clocks = [CameraClock(r, 1000.0, 600.0, []) for r in ("A", "B", "C")]
    clocks[2].start_utc = 1010.0  # C's sync moved since the nudges were saved
    overrides = {  # A first, though it leans on B, which leans on C
        "A": {"start_utc": 0.0, "relative_to": "B", "relative_s": 1.0},
        "B": {"start_utc": 0.0, "relative_to": "C", "relative_s": 2.0},
    }
    apply_overrides(clocks, overrides)
    assert [c.start_utc for c in clocks] == [1013.0, 1012.0, 1010.0]
    loop = [CameraClock(r, 1000.0, 600.0, []) for r in ("A", "B")]
    apply_overrides(loop, {"A": {"start_utc": 5.0, "relative_to": "B", "relative_s": 1.0},
                           "B": {"start_utc": 6.0, "relative_to": "A", "relative_s": -1.0}})
    assert [c.start_utc for c in loop] == [5.0, 6.0]
