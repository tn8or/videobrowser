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


def test_boxes_running_into_the_cockpit_masks_are_the_own_bike():
    from videobrowser.redetect import off_mask

    screen = TrackPoint(1.0, 0.06 * 960, 0.0, 0.9 * 960, 0.71 * 540, 0.5, 3, 1, 960, 540)  # ends at the dash mask
    glove = TrackPoint(1.0, 0.07 * 960, 300, 0.3 * 960, 380, 0.5, 0, 2, 960, 540)  # at the left mask
    rider = _p(1.0, 0.5, 3)
    out = off_mask({1: [screen], 2: [glove], 3: [rider]}, "cockpit")
    assert list(out) == [3]
    assert off_mask({1: [screen]}, "") == {1: [screen]}  # no profile, no masks


def test_boxes_centred_in_a_side_cameras_own_half_are_the_own_bike():
    from videobrowser.redetect import off_mask

    own = _p(1.0, 0.75, 1)  # centred in the side camera's own half (x >= 0.48)
    crossing = TrackPoint(1.0, 0.3 * 960, 200, 0.55 * 960, 400, 0.5, 3, 2, 960, 540)  # centre 0.425
    rider = _p(1.0, 0.25, 3)
    assert sorted(off_mask({1: [own], 2: [crossing], 3: [rider]}, "side")) == [2, 3]
    left_own = _p(1.0, 0.2, 1)
    assert list(off_mask({1: [left_own], 3: [_p(1.0, 0.8, 3)]}, "side_left")) == [3]


def test_a_track_that_leaps_across_the_frame_is_split():
    from videobrowser.redetect import SPLIT_IDS, split_jumps

    out = split_jumps({4: [_p(1.0, 0.5, 4), _p(1.2, 0.52, 4), _p(1.4, 0.2, 4), _p(1.6, 0.21, 4)]})
    assert [round((p.x1 + p.x2) / 2 / p.frame_w, 2) for p in out[4]] == [0.5, 0.52]
    assert [p.track_id for p in out[SPLIT_IDS]] == [SPLIT_IDS, SPLIT_IDS]


def test_the_scene_is_where_the_dark_own_bike_is_not():
    import numpy as np

    from videobrowser.redetect import scene_centres

    frame = np.full((540, 960, 3), 20, np.uint8)  # dash and fork: near black
    frame[:, 700:] = 140  # road and grass on the right
    even = np.full((540, 960, 3), 120, np.uint8)
    (_, right), (_, middle) = scene_centres([(0.0, frame), (0.2, even)])
    assert right > 0.75 and middle == 0.5
