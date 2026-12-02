from pathlib import Path

import pytest

from videobrowser.db import ScanDB
from videobrowser.gopro import Chapter, Recording
from videobrowser.probe import VideoInfo
from videobrowser.riders import TrackPoint


def _scan(out: Path, source: str) -> None:
    db = ScanDB.open(out / "scan.sqlite")
    db.save_recording_meta("R", "cockpit", 0, 1785571200.0, "2026-08-01", 60.0,
                           [{"path": "R.mp4", "offset": 0.0, "duration": 60.0}], source)
    db.replace_events("R", [("R", "approaching_rider", 12.0, 14.0, 0.9, "7", None, "{}")])
    db.replace_clips("R", [(5.0, 20.0, "approaching_rider", 0.9, None, None)])
    db.save_tracks("R", [TrackPoint(13.0, 100, 20, 200, 220, 0.9, 0, 7, 640, 360),
                         TrackPoint(40.0, 100, 20, 200, 220, 0.9, 0, 7, 640, 360)])
    db.close()


def _recording(row):
    info = VideoInfo(Path("R.mp4"), 60.0, 1920, 1080, 30.0, 0, "h264", False, None, 1785571200.0)
    rec = Recording("R", "", "R")
    rec.chapters.append(Chapter(info.path, "", 1, "R", 60.0, 0.0, info))
    return rec


@pytest.mark.parametrize("source,overlay", [("gps", True), ("racebox-motion", True), ("clock", True), ("gps", False)])
def test_verticals_follow_scan_tracks_and_overlay_only_when_sure(tmp_path, monkeypatch, source, overlay):
    import videobrowser.exports as exports
    import videobrowser.racebox_stage as rbs
    import videobrowser.vertical as vertical

    out = tmp_path / "out"
    _scan(out, source)
    monkeypatch.setattr(exports, "recording_from_meta", _recording)
    monkeypatch.setattr(exports, "turns_for_recording", lambda rec: [])
    monkeypatch.setattr(exports, "_racebox_context", lambda *a: object())
    monkeypatch.setattr(rbs, "recording_start_utc", lambda rec, ctx: 1785571200.0)
    calls = []

    def fake_export(recording, window, dest, rotation, samples, overlay_factory=None, fallback_cx=0.5, layout="follow", zoom=False):
        calls.append((window, samples, overlay_factory))
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"v")
        return dest

    monkeypatch.setattr(vertical, "export_vertical", fake_export)
    assert exports.export_verticals(out, overlay=overlay) == 1
    window, samples, factory = calls[0]
    assert [e.track_id for e in window.events] == ["7"]  # the scan's event, for the crop
    assert samples and samples[0].cx != 0.5  # follows the stored rider box
    assert (factory is not None) is (overlay and source != "clock")
    db = ScanDB.open(out / "scan.sqlite")
    assert db.all_clips()[0]["vertical_path"].endswith("R_00005_approaching_rider.mp4")
    db.close()
    # A second run keeps the existing file.
    calls.clear()
    assert exports.export_verticals(out, overlay=overlay) == 0 and calls == []


def test_horizontals_cut_windows_and_drop_files_of_old_windows(tmp_path, monkeypatch):
    import videobrowser.clips as clips
    import videobrowser.exports as exports

    out = tmp_path / "out"
    _scan(out, "clock")
    monkeypatch.setattr(exports, "recording_from_meta", _recording)
    stale = out / "clips" / "2026-08-01" / "R_00099_nearby_rider.mp4"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"old")
    cut = []

    def fake_clip(recording, window, dest, rotation=0):
        cut.append(dest.name)
        dest.write_bytes(b"c")
        return dest

    monkeypatch.setattr(clips, "export_clip", fake_clip)
    assert exports.export_horizontals(out) == 1
    assert cut == ["R_00005_approaching_rider.mp4"] and not stale.exists()
    assert exports.export_horizontals(out) == 0
    assert exports.export_horizontals(out, force=True) == 1


def test_exports_leave_out_standing_still_like_the_shorts(tmp_path, monkeypatch):
    import videobrowser.clips as clips
    import videobrowser.exports as exports

    out = tmp_path / "out"
    _scan(out, "clock")
    db = ScanDB.open(out / "scan.sqlite")
    db.save_motion("R", [(t + 0.5, 1.0) for t in range(60)])  # parked: no scene motion
    db.close()
    monkeypatch.setattr(exports, "recording_from_meta", _recording)
    stale = out / "clips" / "2026-08-01" / "R_00005_approaching_rider.mp4"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"old")
    monkeypatch.setattr(clips, "export_clip", lambda rec, w, dest, rotation=0: dest.write_bytes(b"c"))
    assert exports.export_horizontals(out) == 0 and not stale.exists()
    assert exports.export_horizontals(out, min_speed=0) == 1


def test_horizontals_render_overlays_even_when_clips_exist(tmp_path, monkeypatch):
    import types

    import videobrowser.clips as clips
    import videobrowser.exports as exports
    import videobrowser.racebox_stage as rbs

    out = tmp_path / "out"
    _scan(out, "gps")
    monkeypatch.setattr(exports, "recording_from_meta", _recording)
    monkeypatch.setattr(clips, "export_clip", lambda rec, w, dest, rotation=0: dest.write_bytes(b"c"))
    ctx = types.SimpleNamespace()
    monkeypatch.setattr(exports, "_racebox_context", lambda *a: ctx)
    runs = []
    monkeypatch.setattr(rbs, "run_for_recording", lambda *a: runs.append(ctx.keep_existing))
    (out / "clips" / "2026-08-01").mkdir(parents=True)
    (out / "clips" / "2026-08-01" / "R_00005_approaching_rider.mp4").write_bytes(b"old")
    assert exports.export_horizontals(out) == 0
    assert runs == [True]  # missing overlay renders still get made


def test_run_jobs_keeps_order_and_errors():
    from videobrowser.exports import _run_jobs

    def work(n):
        if n == 2:
            raise RuntimeError("boom")
        return n * 10

    for jobs in (1, 3):
        out = list(_run_jobs([1, 2, 3], work, jobs))
        assert [item for item, _, _ in out] == [1, 2, 3]
        assert [result for _, result, _ in out] == [10, None, 30]
        assert str(out[1][2]) == "boom"


def test_racebox_renders_run_side_by_side_and_survive_a_failure():
    import threading

    from videobrowser.racebox_stage import _run_renders

    together = threading.Barrier(3, timeout=5)
    done = []

    def render(n):
        together.wait()  # all three must run at once
        if n == 1:
            raise RuntimeError("ffmpeg died")
        done.append(n)

    _run_renders([lambda n=n: render(n) for n in range(3)], jobs=3)
    assert sorted(done) == [0, 2]


def test_horizontals_register_their_clips_for_rating(tmp_path, monkeypatch):
    import json
    import os

    import videobrowser.clips as clips
    import videobrowser.exports as exports
    from videobrowser.ratings import RatingsDB

    out = tmp_path / "out"
    _scan(out, "clock")
    monkeypatch.setattr(exports, "recording_from_meta", _recording)

    def fake_clip(recording, window, dest, rotation=0):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"c")
        return dest

    monkeypatch.setattr(clips, "export_clip", fake_clip)
    assert exports.export_horizontals(out, min_speed=0, max_vehicle_share=0) == 1
    ratings = RatingsDB.open(Path(os.environ["VIDEOBROWSER_RATINGS"]))
    row = ratings.conn.execute("SELECT * FROM clips").fetchone()
    assert (row["recording_id"], row["theme"], row["t_start"]) == ("R", "clip", 5.0)
    assert json.loads(row["features"])["event_types"] == ["approaching_rider"]
    [f] = ratings.files(row["clip_key"])
    assert f["kind"] == "horizontal" and f["path"].endswith("R_00005_approaching_rider.mp4")
    ratings.close()
    # A kept file on the next run registers again under the same key; --no-ratings skips it.
    assert exports.export_horizontals(out, min_speed=0, max_vehicle_share=0) == 0
    exports.export_horizontals(out, min_speed=0, max_vehicle_share=0, ratings=False)
    ratings = RatingsDB.open(Path(os.environ["VIDEOBROWSER_RATINGS"]))
    assert ratings.conn.execute("SELECT COUNT(*) FROM clips").fetchone()[0] == 1
    ratings.close()


def test_horizontals_skip_windows_the_learned_score_rates_low(tmp_path, monkeypatch):
    import videobrowser.clips as clips
    import videobrowser.exports as exports
    import videobrowser.learn as learn

    out = tmp_path / "out"
    _scan(out, "clock")
    monkeypatch.setattr(exports, "recording_from_meta", _recording)

    def fake_clip(recording, window, dest, rotation=0):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"c")
        return dest

    monkeypatch.setattr(clips, "export_clip", fake_clip)

    class Low:
        def predict(self, features):
            return 0.1

    common = dict(min_speed=0, max_vehicle_share=0, explore=0.0)
    # No learned score yet: nothing skipped.
    assert exports.export_horizontals(out, min_score=0.5, **common) == 1
    monkeypatch.setattr(learn, "current", lambda db: (1, Low(), {}))
    assert exports.export_horizontals(out, min_score=0.5, force=True, **common) == 0
    assert exports.export_horizontals(out, min_score=0.05, force=True, **common) == 1


def test_learned_score_never_leaves_out_own_off_track_windows(tmp_path, monkeypatch):
    import videobrowser.exports as exports
    import videobrowser.learn as learn
    out = tmp_path / "out"
    _scan(out, "clock")
    db = ScanDB.open(out / "scan.sqlite")
    db.conn.execute("UPDATE clips SET types = 'own_off_track'")
    db.conn.commit()

    class Low:
        def predict(self, features):
            return 0.1

    monkeypatch.setattr(learn, "current", lambda rdb: (1, Low(), {}))
    metas = list(exports._days(db, None))
    verdicts = exports._score_verdicts(db, None, metas, "horizontal", 0, 0, 0.5, 0, 0.0)
    [(row, _)] = exports.windows_for(db, "R")
    assert verdicts[("R", row["id"])] is None
    db.close()


def test_corner_pairs_for_one_recording_skip_clip_windows_and_other_recordings(monkeypatch):
    import videobrowser.shorts as shorts
    from videobrowser.clips import ClipWindow
    from videobrowser.exports import _corner_pairs
    from videobrowser.sync import CameraClock
    from videobrowser.telemetry import SpeedSample, TurnSample

    clocks = {"F": CameraClock("F", 1000.0, 600.0, []), "G": CameraClock("G", 5000.0, 600.0, [])}
    day = shorts.DayData("d", clocks, {"F": "x", "G": "x"}, {"F": 0, "G": 0}, [], [])
    day.facings = {"F": "front", "G": "front"}
    speeds = [SpeedSample(t / 10, 100.0) for t in range(6000)]
    turns = [TurnSample(t / 10, 30.0 if 99 <= t / 10 <= 101 or 299 <= t / 10 <= 301 else 5.0) for t in range(6000)]
    monkeypatch.setattr(shorts, "_recording_gps", lambda clock: (speeds, turns))
    meta = {"date_label": "d", "recording_id": "F"}
    found = _corner_pairs({"d": day}, meta, [], 40.0)
    assert [w.types for _, w in found] == [["corner"], ["corner"]]
    assert all(row["id"] == -1 for row, _ in found)
    clip = ({"id": 7}, ClipWindow(95.0, 105.0, "F", ["nearby_rider"], 1.0, []))
    assert len(_corner_pairs({"d": day}, meta, [clip], 40.0)) == 1  # the corner at 100 s is already a clip
    assert _corner_pairs(None, meta, [], 40.0) == []


def test_a_copy_has_no_clock_on_its_day_and_is_skipped():
    from types import SimpleNamespace

    from videobrowser.exports import _a_copy

    days = {"2025-05-24": SimpleNamespace(clocks={"GX-1399": object()})}
    assert _a_copy(days, {"date_label": "2025-05-24", "recording_id": "trimmedGX011399"})
    assert not _a_copy(days, {"date_label": "2025-05-24", "recording_id": "GX-1399"})
    assert not _a_copy(None, {"date_label": "2025-05-24", "recording_id": "x"})
