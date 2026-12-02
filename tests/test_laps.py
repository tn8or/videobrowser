import json

import numpy as np

from videobrowser import laps
from videobrowser.cli import build_parser
from videobrowser.db import ScanDB


def _track(period: int, dim: int = 64, seed: int = 0) -> np.ndarray:
    """One picture vector per second of a lap: a smooth random walk, so
    neighbouring seconds look alike and far ones do not."""
    rng = np.random.default_rng(seed)
    steps = rng.normal(size=(period, dim))
    walk = np.cumsum(steps, axis=0)
    # Close the loop: the last second leads back to the first.
    walk -= np.linspace(0, 1, period)[:, None] * (walk[-1] - walk[0])
    base = rng.normal(size=dim) * 0.5
    return base + walk


def _ride(track: np.ndarray, lap_times: list[float], seed: int = 1, noise: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Pictures a second for laps of *lap_times* seconds round *track*,
    and the true place each second (unwrapped: a lap adds ``len(track)``)."""
    rng = np.random.default_rng(seed)
    p = len(track)
    rows, places = [], []
    phase = 0.0
    for k, lap_time in enumerate(lap_times):
        speed = p / lap_time
        while phase < p:
            i0 = int(np.floor(phase)) % p
            f = phase - np.floor(phase)
            rows.append(track[i0] * (1 - f) + track[(i0 + 1) % p] * f + rng.normal(scale=noise, size=track.shape[1]))
            places.append(k * p + phase)
            phase += speed
        phase -= p
    vecs = np.asarray(rows, dtype=np.float32)
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True), np.asarray(places)


def _rows(vecs: np.ndarray, track_look: float = 0.9):
    return [(float(i), vecs[i].astype("<f2").tobytes(), json.dumps({"look_track": track_look})) for i in range(len(vecs))]


def test_lap_times_come_back_from_the_pictures_alone():
    track = _track(80)
    times = [84.0, 80.0, 78.0, 79.5, 77.0, 82.0]
    vecs, places = _ride(track, times)
    rec = laps.recording_laps("r", _rows(vecs))
    assert rec.period is not None and abs(rec.period - 80) <= 3
    found = rec.laps()
    assert len(found) >= len(times) - 2
    # Each found lap takes as long as the bike really took from that place
    # round to it again, to about a second.
    t = np.arange(len(places), dtype=float)
    for lap in found:
        at = np.interp(lap.start, t, places)
        true_end = np.interp(at + 80, places, t)
        assert abs(lap.time - (true_end - lap.start)) < 1.5


def test_parked_pictures_are_not_the_reference_lap():
    track = _track(80, seed=3)
    vecs, _ = _ride(track, [80.0] * 5, seed=4)
    parked = np.repeat(vecs[:1], 150, axis=0)
    rec = laps.recording_laps("r", _rows(np.vstack([parked, vecs])))
    assert rec.reference_start is not None and rec.reference_start >= 140


def test_no_lap_without_a_repeat():
    rng = np.random.default_rng(5)
    vecs = rng.normal(size=(600, 64)).astype(np.float32)
    rec = laps.recording_laps("r", _rows(vecs / np.linalg.norm(vecs, axis=1, keepdims=True)))
    assert rec.period is None and rec.laps() == []


def test_off_track_pictures_hold_no_laps():
    track = _track(80, seed=6)
    vecs, _ = _ride(track, [80.0] * 5, seed=7)
    rec = laps.recording_laps("r", _rows(vecs, track_look=0.1))
    assert rec.laps() == []


def test_reference_match_finds_the_turn_between_two_recordings():
    track = _track(96, seed=8)
    a = track / np.linalg.norm(track, axis=1, keepdims=True)
    b = np.roll(a, -24, axis=0)
    score, shift = laps.reference_match(a, b)
    assert score > 0.9
    # Place x on a is place x + shift on b: b starts 24 places later.
    assert abs(((shift + 24 / 96 + 0.5) % 1.0) - 0.5) < 0.02


def _rec(rid: str, track: np.ndarray, period: int) -> laps.RecordingLaps:
    ref = track - track.mean(axis=0)
    ref = ref / np.linalg.norm(ref, axis=1, keepdims=True)
    return laps.RecordingLaps(rid, period, 0.2, [], ref, 0.0)


def test_days_group_by_lap_and_by_picture():
    knut, ander = _track(78, seed=10), _track(130, seed=11)
    rng = np.random.default_rng(12)
    recs, day_of = {}, {}
    for day, track, period in (("d1", knut, 78), ("d2", knut, 80), ("d3", ander, 130), ("d4", ander, 128)):
        for k in range(2):
            rid = f"{day}-{k}"
            recs[rid] = _rec(rid, track + rng.normal(scale=0.5, size=track.shape), period)
            day_of[rid] = day
    names = laps.group_days(recs, day_of, {"d1": "Knutstorp"})
    assert names["d1"] == names["d2"] == "Knutstorp"
    assert names["d3"] == names["d4"] != "Knutstorp"


def test_different_venues_are_never_one_track():
    track = _track(78, seed=13)
    recs = {"a": _rec("a", track, 78), "b": _rec("b", track, 78)}
    names = laps.group_days(recs, {"a": "d1", "b": "d2"}, {"d1": "Knutstorp", "d2": "Anderstorp"})
    assert names["d1"] == "Knutstorp" and names["d2"] == "Anderstorp"


def test_anchor_spreads_over_matching_recordings_only():
    track = _track(96, seed=14)
    a = _rec("a", track, 96)
    b = _rec("b", np.roll(track, -10, axis=0), 96)
    other = _rec("c", _track(96, seed=99), 96)
    out = laps.spread_anchor({"a": a, "b": b, "c": other}, {"a": 0.25}, {})
    assert out["a"] == (0.25, "a")
    assert abs(out["b"][0] - (0.25 - 10 / 96) % 1.0) < 0.02 and out["b"][1] == "a"
    assert "c" not in out


def test_corners_are_peaks_of_the_turn_rate():
    total = np.full(laps.CORNER_BINS, 5.0)
    for at in (20, 90, 150):
        total[at - 3 : at + 4] = 40.0
    total[60] = 17.0  # a kink below the bar
    corners = laps.corners_from_turns(total, np.ones(laps.CORNER_BINS))
    assert [int(c * laps.CORNER_BINS) for c in corners] == [20, 90, 150]


def test_lap_splits_time_the_marks():
    t = np.arange(0, 200, 1.0)
    phase = t * 1.0  # one place a second, period 100
    found = laps.laps_from_phase(t, phase, np.ones_like(t), 100, offset=10.0, marks=[0.5])
    assert len(found) == 1
    assert abs(found[0].start - 10.0) < 1e-6 and abs(found[0].time - 100.0) < 1e-6
    assert abs(found[0].splits[0] - 50.0) < 1e-6


def _result(rid, start_utc, starts, times, day="d"):
    lap_list = [laps.Lap(s, s + t, 0.8) for s, t in zip(starts, times)]
    return laps.RecordingResult(rid, day, "T", 78, "finish", 0.0, rid, lap_list, [True] * len(lap_list), start_utc)


def test_cameras_on_one_bike_line_up_by_their_lap_times():
    times = [79.6, 76.9, 76.5, 77.3, 81.8]
    starts = list(np.cumsum([200.0] + times[:-1]))
    front = _result("front", 1000.0, starts, times)
    # The side camera's clock is 30 s out; its laps are the same.
    side = _result("side", 1030.0 - 7.9, [s + 7.9 - 30.0 + 30.0 for s in starts], [x + 0.1 for x in times])
    shifts = laps.clock_shifts([front, side])
    assert abs((shifts["side"] - shifts["front"]) + 30.0) < 0.5
    groups = [g for g in laps.same_laps([front, side]) if len(g) == 2]
    assert len(groups) == len(times)
    best = laps.best_laps([front, side])["d"]
    assert abs(best.time - 76.55) < 0.01 and len(best.cameras) == 2


def test_different_sessions_do_not_line_up():
    a = _result("a", 0.0, [100, 180, 260, 340], [80.0, 78.0, 79.0, 77.0])
    b = _result("b", 5000.0, [100, 180, 260, 340], [80.0, 78.0, 79.0, 77.0])
    assert laps.clock_shifts([a, b]) == {"a": 0.0, "b": 0.0}


def test_start_lines_read_venue_and_line(tmp_path):
    (tmp_path / "RaceBox Track Session on 14-08-2026 09-44.vbo").write_text(
        "File created on 14/08/2026 @ 07:44\n\n[header]\ntime\nlatitude\nlongitude\nvelocity kmh\n\n"
        "[comments]\nUTC Date Started : 14/08/2026 07:44\nVenue : Knutstorp\n\n[laptiming]\n"
        "Start        +03359.21818 -000786.87418 +03359.20913 -000786.86331 ¬   Start / Finish\n\n"
        "[column names]\ntime lat lng velocity\n\n[data]\n"
        "074400.00 +03359.28013 -000786.73154 005.126\n074400.04 +03359.28015 -000786.73159 005.206\n",
        encoding="utf-8",
    )
    lines = laps.start_lines(tmp_path)
    venue, line = lines["2026-08-14"]
    assert venue == "Knutstorp"
    assert abs(line[0] - 55.98697) < 1e-4 and abs(line[1] - 13.11457) < 1e-4


def test_analyse_stores_laps_and_cli_parses(tmp_path):
    db = ScanDB.open(tmp_path / "scan.sqlite")
    track = _track(80, seed=20)
    for k, day in enumerate(("2026-08-14", "2026-08-15")):
        rid = f"rec{k}"
        vecs, _ = _ride(track, [80.0, 79.0, 78.0, 80.0, 79.0], seed=21 + k)
        db.save_recording_meta(rid, "cockpit", 0, 1000.0 * k, day, float(len(vecs)), [{"path": "x.mp4", "offset": 0.0, "duration": float(len(vecs))}])
        db.save_pictures(rid, "ViT-B-16:datacomp_xl_s13b_b90k", [(float(i), vecs[i], {"look_track": 0.9}) for i in range(len(vecs))])
    tracks, results = laps.analyse(db, None, gps=False, log=lambda *a: None)
    assert len(tracks) == 1 and len(results) == 2
    stored = db.conn.execute("SELECT COUNT(*) FROM laps").fetchone()[0]
    assert stored == sum(len(r.laps) for r in results) > 0
    rep = laps.report(tracks, results)
    assert {d["day"] for d in rep["days"]} == {"2026-08-14", "2026-08-15"}
    assert all("best_lap" in d for d in rep["days"])
    db.close()
    args = build_parser().parse_args(["laps", "-o", str(tmp_path), "--no-gps", "--cut"])
    assert args.cmd == "laps" and args.no_gps and args.cut


def test_lap_time_text_rounds_before_splitting_minutes():
    assert laps.lap_time_text(119.96) == "2:00.0"
    assert laps.lap_time_text(59.96) == "1:00.0"
    assert laps.lap_time_text(83.44) == "1:23.4"


def test_failed_gps_read_is_not_cached(tmp_path, monkeypatch):
    db = ScanDB.open(tmp_path / "scan.sqlite")
    db.conn.executescript(laps.SCHEMA)
    chapters = json.dumps([{"path": "x.mp4", "offset": 0.0, "duration": 10.0}])
    monkeypatch.setattr(laps, "read_gps", lambda chapters: None)
    assert laps._gps_for(db, "rec", chapters, read=True).shape == (0, 3)
    assert db.conn.execute("SELECT COUNT(*) FROM lap_gps").fetchone()[0] == 0
    monkeypatch.setattr(laps, "read_gps", lambda chapters: [[0.0, 55.0, 13.0]])
    assert laps._gps_for(db, "rec", chapters, read=True).shape == (1, 3)
    assert db.conn.execute("SELECT COUNT(*) FROM lap_gps").fetchone()[0] == 1
    db.close()


def test_read_gps_gives_none_when_a_chapter_fails(monkeypatch):
    import videobrowser.probe as probe_mod

    def boom(path):
        raise OSError("share gone")

    monkeypatch.setattr(probe_mod, "probe", boom)
    assert laps.read_gps([{"path": "x.mp4", "offset": 0.0, "duration": 10.0}]) is None
