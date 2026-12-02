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
