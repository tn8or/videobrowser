from videobrowser.events import Event, clip_windows, merge_same_type


def _event(kind: str, start: float, end: float, score: float = 0.5) -> Event:
    return Event(type=kind, t_start=start, t_end=end, score=score, recording_id="GX-0009")


def test_merge_same_type_gap():
    events = merge_same_type(
        [
            _event("nearby_rider", 1, 2),
            _event("nearby_rider", 2.4, 3),
            _event("nearby_rider", 10, 11),
        ]
    )
    nearby = [e for e in events if e.type == "nearby_rider"]
    assert len(nearby) == 2
    assert nearby[0].t_start == 1
    assert nearby[0].t_end == 3


def test_clip_windows_pad_and_merge():
    events = [
        _event("nearby_rider", 20, 22, 0.4),
        _event("approaching_rider", 21, 24, 0.9),
    ]
    windows = clip_windows(events, pad=10, duration=100)
    assert len(windows) == 1
    assert windows[0].t_start <= 12.5
    assert windows[0].t_end >= 32.5
    assert "approaching_rider" in windows[0].types
    assert windows[0].score == 0.9


def test_clip_windows_merge_offset_duplicates():
    events = [
        _event("approaching_rider", 401, 404, 0.9),
        _event("nearby_rider", 400, 410, 0.5),
        _event("receding_rider", 402, 405, 0.8),
        _event("approaching_rider", 412, 415, 0.85),
        _event("nearby_rider", 411, 418, 0.4),
    ]
    windows = clip_windows(events, pad=10, duration=500, max_len=24, max_clips=12)
    assert len(windows) == 1
    assert windows[0].t_start <= 402.5
    assert windows[0].t_end >= 413.5
    assert windows[0].t_end - windows[0].t_start <= 40.5


def test_clip_windows_keep_separate_laps():
    events = [
        _event("approaching_rider", 358, 362, 0.9),
        _event("approaching_rider", 402, 406, 0.85),
    ]
    windows = clip_windows(events, pad=10, duration=500, max_len=24, max_clips=12)
    assert len(windows) == 2


def test_clip_windows_do_not_span_whole_session():
    events = [
        _event("nearby_rider", 10, 400, 0.2),
        _event("approaching_rider", 50, 52, 0.9),
        _event("approaching_rider", 200, 202, 0.8),
    ]
    windows = clip_windows(events, pad=10, duration=500, max_len=24, max_clips=12)
    assert len(windows) >= 2
    assert all(w.t_end - w.t_start <= 24.5 for w in windows)
    peaks = [0.5 * (e.t_start + e.t_end) for e in events[1:]]
    covered = [any(w.t_start <= p <= w.t_end for w in windows) for p in peaks]
    assert all(covered)


def test_events_json_comes_from_the_whole_database(tmp_path):
    import json as _json

    from videobrowser.db import ScanDB
    from videobrowser.events import write_events_json

    db = ScanDB.open(tmp_path / "scan.sqlite")
    db.replace_events("GX1", [("GX1", "nearby_rider", 1.0, 3.0, 0.5, "7", None, '{"riders": 2}')])
    db.replace_events("GX2", [("GX2", "kerb_close", 5.0, 6.0, 0.25, None, None, None)])
    path = tmp_path / "events.json"
    assert write_events_json(db, path) == 2
    # Scanning GX2 again replaces only its rows; the file still has GX1's.
    db.replace_events("GX2", [("GX2", "duel", 8.0, 9.0, 0.75, None, None, "{}")])
    assert write_events_json(db, path) == 2
    data = _json.loads(path.read_text())
    assert [(e["recording_id"], e["type"]) for e in data["events"]] == [("GX1", "nearby_rider"), ("GX2", "duel")]
    assert data["events"][0]["track_id"] == 7 and data["events"][0]["extra"] == {"riders": 2}
    db.close()
