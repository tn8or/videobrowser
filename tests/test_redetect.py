from videobrowser.redetect import BAND_IDS, merge
from videobrowser.riders import TrackPoint


def _p(t, cx, track_id=0, w=960, h=540):
    x = cx * w
    return TrackPoint(t, x - 8, 100, x + 8, 130, 0.5, 3, track_id, w, h)


def test_band_boxes_the_whole_frame_missed_join_tracks_of_their_own():
    whole = [(0.0, [_p(0.0, 0.62, 7)]), (0.2, [_p(0.2, 0.64, 7)]), (0.4, []), (0.6, [])]
    band = [
        (0.0, [_p(0.0, 0.62)]),  # the same box: not added twice
        (0.2, []),
        (0.4, [_p(0.4, 0.70)]),
        (0.6, [_p(0.6, 0.74), _p(0.6, 0.20)]),  # the rider goes on; someone else far left
    ]
    tracks = merge(whole, band)
    assert [p.t for p in tracks[7]] == [0.0, 0.2]
    band_tracks = {tid: pts for tid, pts in tracks.items() if tid >= BAND_IDS}
    assert sorted(len(pts) for pts in band_tracks.values()) == [1, 2]
    rider = next(pts for pts in band_tracks.values() if len(pts) == 2)
    assert [round(0.5 * (p.x1 + p.x2) / p.frame_w, 2) for p in rider] == [0.70, 0.74]


def test_the_event_rider_keeps_its_scan_id_after_looking_again():
    from videobrowser.events import ClipWindow, Event
    from videobrowser.redetect import OTHER_IDS, keep_event_ids

    window = ClipWindow(10.0, 12.0, "GX1", ["overtake"], 1.0, [Event("approaching_rider", 10.0, 12.0, 1.0, "GX1", "1")])
    # The scan (640 wide) saw the event rider as track 1 at the left.
    k = 640 / 960
    stored = {1: [
        TrackPoint(q.t, q.x1 * k, q.y1 * k, q.x2 * k, q.y2 * k, q.conf, q.cls, 1, 640, 360)
        for q in (_p(10.0 + 0.2 * i, 0.3, 1) for i in range(10))
    ]}
    # The fresh tracker numbers anew: the rider is 2, a bigger bike elsewhere is 1.
    fresh = {
        2: [_p(10.04 + 0.2 * i, 0.3, 2) for i in range(10)],
        1: [_p(10.04 + 0.2 * i, 0.7, 1) for i in range(10)],
    }
    out = keep_event_ids(fresh, stored, window)
    assert sorted(out) == [1, OTHER_IDS]
    assert all(abs((p.x1 + p.x2) / 2 / p.frame_w - 0.3) < 1e-9 for p in out[1])
    assert all(p.track_id == OTHER_IDS for p in out[OTHER_IDS])
    # No fresh match: the stored event track stays.
    assert keep_event_ids({1: fresh[1]}, stored, window)[1] == stored[1]
