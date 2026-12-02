import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from videobrowser.events import ClipWindow, Event
from videobrowser.gopro import Chapter, Recording
from videobrowser.probe import probe
from videobrowser.riders import TrackPoint
from videobrowser.telemetry import TurnSample
from videobrowser.vertical import (
    MAX_PAN_PER_S,
    MAX_TURN_SHIFT,
    RIDER_HOLD_S,
    FocusSample,
    crop_centers,
    crop_offsets,
    crop_size,
    export_vertical,
    focus_samples,
    sendcmd_script,
    turn_focus,
)

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg missing")


def _pt(t, track_id, cx, h=0.3, w=0.1, frame_w=640, frame_h=360):
    half_w = w * frame_w / 2
    half_h = h * frame_h / 2
    x = cx * frame_w
    return TrackPoint(
        t=t,
        x1=x - half_w,
        y1=frame_h / 2 - half_h,
        x2=x + half_w,
        y2=frame_h / 2 + half_h,
        conf=0.9,
        cls=3,
        track_id=track_id,
        frame_w=frame_w,
        frame_h=frame_h,
    )


def _window(events=(), t0=0.0, t1=10.0):
    return ClipWindow(t0, t1, "GX-0001", ["nearby_rider"], 1.0, list(events))


def _event(track_id):
    return Event("nearby_rider", 1.0, 2.0, 0.5, "GX-0001", track_id=str(track_id))


def test_crop_size_is_9_by_16_and_even():
    assert crop_size(1920, 1080) == (608, 1080)
    assert crop_size(3840, 2160) == (1214, 2160)
    assert crop_size(1080, 1920) == (1080, 1920)
    w, h = crop_size(1440, 1920)
    assert w <= 1440 and h <= 1920 and w % 2 == 0 and h % 2 == 0


def test_focus_prefers_event_track_over_bigger_bystander():
    tracks = {
        1: [_pt(1.0, 1, 0.2, h=0.2)],
        2: [_pt(1.0, 2, 0.8, h=0.6, w=0.3)],
    }
    samples = focus_samples(_window([_event(1)]), tracks)
    assert [round(s.cx, 2) for s in samples] == [0.2]


def test_focus_prefers_riders_in_view_over_the_corner_and_ignores_tiny_boxes():
    tracks = {
        5: [_pt(1.0, 5, 0.3)],  # rider ahead, e.g. through a corner exit
        6: [_pt(2.0, 6, 0.1, h=0.01)],  # too far away to follow
    }
    left_hander = [TurnSample(t / 10, -30.0) for t in range(0, 80)]
    samples = focus_samples(_window(), tracks, left_hander)
    # Rider wins around t=1 and for RIDER_HOLD_S after; once nobody followable
    # has been in view for that long, the crop looks left into the corner.
    near_rider = [s for s in samples if 0.75 < s.t < 1.0 + RIDER_HOLD_S]
    assert [(s.t, round(s.cx, 2)) for s in near_rider] == [(1.0, 0.3)]
    later = next(s for s in samples if s.t == pytest.approx(1.5 + RIDER_HOLD_S))
    assert later.cx == pytest.approx(0.5 - MAX_TURN_SHIFT)


def test_focus_follows_a_bike_over_a_person_beside_the_track():
    rider = _pt(1.0, 1, 0.3, h=0.2)
    marshal = _pt(1.0, 2, 0.8, h=0.5, w=0.1)
    marshal.cls = 0
    samples = focus_samples(_window(), {1: [rider], 2: [marshal]})
    assert [round(s.cx, 2) for s in samples] == [0.3]


def test_focus_stays_on_a_rider_the_tracker_drops_for_a_moment_or_who_pulls_away():
    # Seen at 1.0-1.4, lost by the tracker for a second, back at 2.4, then
    # shrinking below the size a new rider needs to be followed.
    rider = [_pt(t / 10, 7, 0.7) for t in range(10, 15)] + [_pt(2.4, 7, 0.7)]
    rider += [_pt(2.6, 7, 0.7, h=0.04)]
    left_hander = [TurnSample(t / 10, -30.0) for t in range(0, 40)]
    samples = focus_samples(_window(), {7: rider}, left_hander)
    between = [s for s in samples if 1.0 <= s.t <= 2.6]
    assert between and all(s.cx == pytest.approx(0.7) for s in between)
    stranger = {8: [_pt(1.0, 8, 0.2, h=0.04)]}
    assert [s.t for s in focus_samples(_window(), stranger) if s.cx == pytest.approx(0.2)] == []


def test_turn_focus_looks_into_the_corner_mirrored_on_rear_camera():
    right_hander = [TurnSample(t / 10, 12.5) for t in range(0, 30)]
    front = turn_focus(right_hander, 0.0, 2.0, "front")
    rear = turn_focus(right_hander, 0.0, 2.0, "rear")
    assert all(s.cx == pytest.approx(0.5 + 0.5 * MAX_TURN_SHIFT) for s in front)
    assert all(s.cx == pytest.approx(0.5 - 0.5 * MAX_TURN_SHIFT) for s in rear)
    straight = [TurnSample(t / 10, 0.0) for t in range(0, 30)]
    assert all(s.cx == pytest.approx(0.5) for s in turn_focus(straight, 0.0, 2.0))


def test_focus_keeps_current_target_until_clearly_smaller():
    tracks = {
        1: [_pt(t, 1, 0.3, w=w) for t, w in ((0.0, 0.10), (0.2, 0.10), (0.4, 0.05), (0.6, 0.05), (0.8, 0.05))],
        2: [_pt(t, 2, 0.7, w=w) for t, w in ((0.0, 0.09), (0.2, 0.12), (0.4, 0.12), (0.6, 0.12), (0.8, 0.12))],
    }
    samples = focus_samples(_window(), tracks)
    # Starts on the larger rider, stays while the other is only a bit larger,
    # switches once it is less than half the size of the biggest, and that
    # far across the frame only once it has been so for JUMP_FRAMES frames.
    assert [(s.t, round(s.cx, 1)) for s in samples] == [(0.0, 0.3), (0.2, 0.3), (0.8, 0.7)]


def test_focus_does_not_swing_to_a_box_seen_for_a_frame_or_two():
    rider = [_pt(0.2 * i, 1, 0.5, w=0.05) for i in range(10)]
    glove = [_pt(0.8, 2, 0.15, w=0.12), _pt(1.0, 2, 0.15, w=0.12)]  # bigger, for two frames
    samples = focus_samples(_window(), {1: rider[:4] + rider[6:], 2: glove})
    assert all(round(s.cx, 1) == 0.5 for s in samples)


def test_focus_follows_the_box_where_the_rider_was_when_the_tracker_swaps_ids():
    a = [_pt(0.2 * i, 1 if i < 2 else 2, 0.5, w=0.06) for i in range(6)]
    b = [_pt(0.2 * i, 2 if i < 2 else 1, 0.3, w=0.05) for i in range(6)]
    tracks: dict = {}
    for p in a + b:
        tracks.setdefault(p.track_id, []).append(p)
    samples = focus_samples(_window(), tracks)
    assert [round(s.cx, 1) for s in samples] == [0.5] * 6


def test_focus_ignores_points_outside_window():
    tracks = {1: [_pt(0.5, 1, 0.2), _pt(5.0, 1, 0.6), _pt(20.0, 1, 0.9)]}
    samples = focus_samples(_window(t0=1.0, t1=10.0), tracks)
    assert [s.t for s in samples] == [5.0]


def test_crop_centers_fallback_is_clamped():
    centers = crop_centers([], 0.0, 10, 25.0, half_width=0.2, fallback=0.05)
    assert np.allclose(centers, 0.2)


def test_crop_centers_clamp_to_frame_and_limit_pan_speed():
    fps = 25.0
    samples = [FocusSample(0.0, 0.0), FocusSample(1.0, 0.0), FocusSample(1.04, 1.0)]
    centers = crop_centers(samples, 0.0, 100, fps, half_width=0.16)
    assert centers.min() >= 0.16 - 1e-9 and centers.max() <= 0.84 + 1e-9
    assert np.max(np.abs(np.diff(centers))) <= MAX_PAN_PER_S / fps + 1e-9
    # Gets there in the end and holds after the last sample.
    assert centers[-1] == pytest.approx(0.84, abs=1e-3)


def test_crop_centers_start_centred_when_subject_appears_late():
    fps = 25.0
    # Subject only shows up 4 s into the clip, at the far right.
    samples = [FocusSample(4.0, 0.9), FocusSample(5.0, 0.9)]
    centers = crop_centers(samples, 0.0, 150, fps, half_width=0.16)
    # Opens centred instead of on the right edge, then pans over to it.
    assert centers[0] == pytest.approx(0.5, abs=1e-3)
    assert np.allclose(centers[: int(2.0 * fps)], 0.5, atol=0.01)
    assert centers[-1] == pytest.approx(0.84, abs=1e-3)
    assert np.max(np.abs(np.diff(centers))) <= MAX_PAN_PER_S / fps + 1e-9


def test_crop_centers_start_on_subject_already_in_view():
    samples = [FocusSample(0.2, 0.3), FocusSample(1.0, 0.3)]
    centers = crop_centers(samples, 0.0, 50, 25.0, half_width=0.16)
    assert np.allclose(centers, 0.3)


def test_crop_centers_hold_ends_and_follow_steady_subject():
    # First sample within LEAD_IN_S of the start: held back to frame 0.
    samples = [FocusSample(0.8, 0.4), FocusSample(3.0, 0.4)]
    centers = crop_centers(samples, 0.0, 125, 25.0, half_width=0.16)
    assert np.allclose(centers, 0.4)


def test_crop_offsets_are_even_and_in_frame():
    offsets = crop_offsets(np.array([0.0, 0.5, 1.0, 0.3337]), 1920, 608)
    assert offsets.tolist()[0] == 0
    assert offsets.tolist()[2] == 1920 - 608
    assert all(x % 2 == 0 for x in offsets.tolist())
    assert 0 <= offsets.max() <= 1920 - 608


def test_sendcmd_only_emits_changes():
    script = sendcmd_script(np.array([10, 10, 12, 12, 14]), 25.0)
    assert script.splitlines() == [
        "0.0000 crop@vc x 10;",
        "0.0800 crop@vc x 12;",
        "0.1600 crop@vc x 14;",
    ]


def test_vertical_layout_stays_inside_safe_zone():
    from videobrowser.racebox import overlay_render as orr

    config = orr.RenderConfig(
        width=1080, height=1920, fps=30, font_path="DejaVuSans.ttf", variant="vertical"
    )
    state = orr.FrameState(
        lap_number=3,
        lap_time=91.2,
        on_track_faster=True,
        last_laps=[],
        speed_kmh=187.4,
        best_speed_kmh=None,
        corner_display=None,
        lean_angle=-48.0,
        map_pos=(0.5, 0.5),
        wall_time_utc=1_780_000_000.0,
    )
    track = orr.TrackMap(
        points=np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32), bounds=(0, 0, 1, 1)
    )
    frame = orr.render_frame(config, track, state)
    alpha = np.frombuffer(frame, dtype=np.uint8).reshape(1920, 1080, 4)[:, :, 3]
    ys, xs = np.nonzero(alpha)
    assert len(ys) > 0
    top = int(1920 * 0.12)
    # Clock starts `top` below the top edge; speed/lean end `top` above the bottom.
    assert ys.min() >= top - 2
    assert abs((1920 - ys.max()) - top) <= 4
    # Speed sits bottom-left and lean bottom-right on the same line; the lean
    # gauge (box + needle) is not drawn.
    bottom = ys > 1920 // 2
    assert xs[bottom].min() < 1080 * 0.15
    assert xs[bottom].max() > 1080 * 0.85
    band = alpha[1920 // 2 :]
    assert not band[:, int(1080 * 0.55) : int(1080 * 0.75)].any()
    assert ys[bottom].min() > 1920 - top - 120
    # Compact variant: no lap timer text in the vertical HUD.
    assert orr.is_compact(config)


def _make_moving_box(path: Path) -> None:
    # White 60x120 box on black, sliding left -> right over 2 s at 25 fps.
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "color=c=black:s=640x360:d=2:r=25",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
            "-f", "lavfi", "-i", "color=c=white:s=60x120:d=2:r=25",
            "-filter_complex", "[0:v][2:v]overlay=x='40+t*250':y=120:shortest=1[v]",
            "-map", "[v]", "-map", "1:a",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
            str(path),
        ],
        check=True,
    )


def _recording(src: Path) -> Recording:
    info = probe(src)
    return Recording(
        recording_id="GX-0001",
        prefix="GX",
        recording="0001",
        chapters=[
            Chapter(
                path=src, prefix="GX", chapter=1, recording="0001",
                duration=info.duration, offset=0.0, info=info,
            )
        ],
    )


def _frame_gray(path: Path, t: float, w: int, h: int) -> np.ndarray:
    raw = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-ss", f"{t:.3f}", "-i", str(path),
            "-frames:v", "1", "-pix_fmt", "gray", "-f", "rawvideo", "pipe:1",
        ],
        capture_output=True,
        check=True,
    ).stdout
    return np.frombuffer(raw, dtype=np.uint8).reshape(h, w)


@needs_ffmpeg
def test_export_vertical_follows_subject(tmp_path: Path):
    src = tmp_path / "src.mp4"
    _make_moving_box(src)
    recording = _recording(src)
    window = ClipWindow(0.0, 2.0, "GX-0001", ["nearby_rider"], 1.0, [])
    samples = [
        FocusSample(t, (70 + t * 250) / 640.0) for t in np.arange(0.0, 2.0, 0.2)
    ]
    dest = tmp_path / "vertical" / "out.mp4"
    export_vertical(recording, window, dest, 0, samples)
    out = probe(dest)
    assert (out.width, out.height) == (1080, 1920)
    assert out.duration == pytest.approx(2.0, abs=0.15)
    # Mid-clip the box is inside the crop, near the middle horizontally.
    frame = _frame_gray(dest, 1.2, 1080, 1920)
    cols = np.nonzero(frame[960] > 128)[0]
    assert cols.size > 0
    assert 1080 * 0.2 < cols.mean() < 1080 * 0.8


class _SolidOverlay:
    def frame_for(self, idx):
        img = np.zeros((1920, 1080, 4), dtype=np.uint8)
        img[100:200, 100:200] = (0, 0, 255, 255)  # opaque red square (BGRA)
        return img.tobytes()


@needs_ffmpeg
def test_export_vertical_composites_overlay(tmp_path: Path):
    src = tmp_path / "src.mp4"
    _make_moving_box(src)
    dest = tmp_path / "out.mp4"
    export_vertical(
        _recording(src),
        ClipWindow(0.0, 1.0, "GX-0001", [], 1.0, []),
        dest,
        0,
        [],
        overlay_factory=lambda w, h, fps: _SolidOverlay(),
    )
    frame = _frame_gray(dest, 0.5, 1080, 1920)
    assert frame[150, 150] > 40  # red shows up as mid grey on black
    assert frame[1800, 540] < 30


def test_tracks_in_puck_roi_are_followed_but_not_scored():
    from videobrowser.pipeline import _in_roi, _merge_tracks
    from videobrowser.profiles import UNKNOWN

    ahead = _pt(1.0, 1, 0.5, h=0.1)  # centre-top of frame: inside the puck ROI
    beside = _pt(1.0, 2, 0.9, h=0.3)
    assert _in_roi(ahead, UNKNOWN.puck_roi)
    assert not _in_roi(beside, UNKNOWN.puck_roi)
    assert not _in_roi(ahead, None)

    later = _pt(2.0, 1, 0.8, h=0.1)
    merged = _merge_tracks({1: [later], 2: [beside]}, {1: [ahead]})
    assert [p.t for p in merged[1]] == [1.0, 2.0]
    assert merged[2] == [beside]


def test_focus_ignores_the_cameras_own_exhaust_on_the_frame_edge():
    # A big box stuck on the left edge for 3 s (exhaust), a small rider far right.
    exhaust = [_pt(t / 5, 9, 0.12, h=0.6, w=0.24) for t in range(0, 16)]
    rider = [_pt(t / 5, 3, 0.85, h=0.08, w=0.04) for t in range(0, 16)]
    samples = focus_samples(_window(), {9: exhaust, 3: rider})
    assert samples and all(s.cx == pytest.approx(0.85) for s in samples)


def test_focus_ignores_the_own_cockpit_boxed_as_a_bike():
    """A big box on the bottom-left that jitters with the lean (so the still
    edge-box check misses it) is the camera's own handlebar, not a rider."""
    from dataclasses import replace

    cockpit = []
    for i in range(16):
        p = _pt(i / 5, 9, 0.12 + 0.06 * (i % 3), h=0.45 + 0.15 * (i % 2), w=0.3)
        cockpit.append(replace(p, y2=360.0, y1=360.0 - p.height))  # sits on the bottom edge
    rider = [_pt(i / 5, 3, 0.7, h=0.2, w=0.08) for i in range(16)]
    samples = focus_samples(_window(), {9: cockpit, 3: rider})
    assert samples and all(s.cx == pytest.approx(0.7) for s in samples)
    # A fork camera looking back: the radiator fills the frame, not on an edge.
    radiator = [_pt(i / 5, 8, 0.6 + 0.05 * (i % 3), h=0.75 - 0.1 * (i % 2), w=0.5) for i in range(16)]
    samples = focus_samples(_window(), {8: radiator, 3: rider})
    assert samples and all(s.cx == pytest.approx(0.7) for s in samples)


def test_dead_ffmpeg_pipe_on_windows_is_an_encode_failure(monkeypatch):
    """Windows raises EINVAL, not BrokenPipeError, writing to a dead ffmpeg.

    That must surface as the RuntimeError the pipeline loop retries on, so a
    hardware encoder that is missing falls back to the next one.
    """
    import errno

    from videobrowser import vertical

    class _Stdin:
        def write(self, _data):
            raise OSError(errno.EINVAL, "Invalid argument")

        def close(self):
            raise OSError(errno.EINVAL, "Invalid argument")

    class _Proc:
        def __init__(self, cmd, stdin, stdout, stderr):
            stderr.write(b"Unknown hwaccel videotoolbox")
            self.stdin = _Stdin()

        def wait(self):
            return 1

    class _Source:
        def frame_for(self, _idx):
            return None

    monkeypatch.setattr(vertical.subprocess, "Popen", _Proc)
    with pytest.raises(RuntimeError, match="videotoolbox"):
        vertical._run_with_overlay(["ffmpeg"], lambda: _Source(), 3)


def test_a_tall_sliver_at_the_frame_edge_is_the_own_bike_not_a_rider():
    from videobrowser.events import ClipWindow
    from videobrowser.riders import TrackPoint
    from videobrowser.vertical import focus_samples

    def box(t, tid, x1, y1, x2, y2):
        return TrackPoint(t, x1, y1, x2, y2, 1.0, 3, tid, 640, 360)

    rider = [box(10 + i * 0.2, 1, 380, 100, 400, 165) for i in range(10)]  # right of centre, small
    exhaust = [box(10.4 + i * 0.2, 2, 0, 60, 38, 233) for i in range(6)]  # left edge, tall, 1.2 s
    out = focus_samples(ClipWindow(10.0, 12.0, "R", [], 0.0, []), {1: rider, 2: exhaust})
    assert out and all(s.cx > 0.5 for s in out)  # never swings to the left edge


def test_one_frame_of_own_exhaust_at_the_edge_does_not_pull_the_crop():
    from videobrowser.clips import ClipWindow
    from videobrowser.riders import TrackPoint
    from videobrowser.vertical import focus_samples

    win = ClipWindow(0.0, 4.0, "r", [], 0.0, [])
    rider = [TrackPoint(t, 420, 80, 450, 130, 1.0, 0, 1, 640, 360) for t in (0.0, 1.0, 2.0, 3.0, 4.0)]
    # Tall, 14% wide, against the left edge, for a single frame.
    exhaust = [TrackPoint(2.0, 0.1, 112, 90.7, 292, 1.0, 0, 2, 640, 360)]
    samples = focus_samples(win, {1: rider, 2: exhaust}, [], "rear")
    assert samples and all(s.cx > 0.6 for s in samples)


def test_framing_a_corner_on_a_low_side_camera():
    from videobrowser.events import ClipWindow
    from videobrowser.vertical import FocusSample, framing, rider_share

    corner = ClipWindow(10.0, 18.0, "GX", ["corner"], 0.0, [])
    puck = ClipWindow(10.0, 18.0, "GX", ["kneepuck"], 0.0, [])
    action = ClipWindow(10.0, 18.0, "GX", ["action"], 0.0, [])
    # Boot and asphalt: the whole width.
    assert framing(corner, "ground", 0.0) == ("wide", 0.5)
    # A rider in most of it is the picture.
    riders = [FocusSample(10.0 + i / 5, 0.4) for i in range(30)]
    assert rider_share(corner, riders) == 0.75
    assert framing(corner, "ground", rider_share(corner, riders))[0] == "follow"
    # A glimpse of one far ahead is not.
    assert framing(corner, "ground", rider_share(corner, riders[:7]))[0] == "wide"
    # A kneepuck on a side camera centres where the knee touches down.
    layout, cx = framing(puck, "side", 0.0)
    assert layout == "follow" and abs(cx - 0.40) < 1e-9
    # Other cameras and other moments keep the follow crop.
    assert framing(corner, "cockpit", 0.0) == ("follow", 0.5)
    assert framing(action, "ground", 0.0) == ("follow", 0.5)


def test_crop_goes_back_to_the_fallback_once_the_rider_is_long_gone():
    from videobrowser.vertical import RIDER_HOLD_S

    fps = 5.0
    samples = [FocusSample(0.2 * i, 0.8) for i in range(5)]
    centers = crop_centers(samples, 0.0, int(20 * fps), fps, half_width=0.16, fallback=0.5)
    assert centers[int((0.8 + RIDER_HOLD_S - 0.5) * fps)] > 0.75  # held a while
    assert abs(centers[-1] - 0.5) < 0.01  # then still in the middle


def test_zoom_only_on_4k_and_towards_a_rider_high_in_the_picture():
    from videobrowser.vertical import ZOOM_MAX, sendcmd_boxes, zoom_boxes, zoom_path

    fps = 5.0
    high = [FocusSample(2.0 + 0.2 * i, 0.8, 0.1) for i in range(20)]  # 2-6 s, rider near the top
    factor, ys = zoom_path(high, 0.0, 60, fps, 2160)
    assert abs(factor[29] - ZOOM_MAX) < 0.05 and factor[0] < 1.01  # eased in
    assert abs(factor[-1] - 1.0) < 0.01  # and out after the rider has gone
    assert np.all(zoom_path(high, 0.0, 60, fps, 1520)[0] == 1.0)  # 2.7K: none
    low = [FocusSample(2.0 + 0.2 * i, 0.8, 0.6) for i in range(20)]
    assert np.all(zoom_path(low, 0.0, 60, fps, 2160)[0] == 1.0)  # rider low: none
    centers = np.full(60, 0.8)
    boxes = zoom_boxes(centers, factor, ys, 3840, 2160, 1216, 2160)
    x, y, w, h = boxes[29]
    assert (w, h) == (810, 1440) and y == 0 and x + w <= 3840 and h >= 1080
    assert np.all(boxes % 2 == 0)
    assert "crop@vc w 810, crop@vc h 1440" in sendcmd_boxes(boxes, fps)


def test_with_no_rider_the_crop_keeps_to_the_scene():
    scene = [(0.2 * i, 0.8) for i in range(50)]
    rider = [_pt(0.2 * i, 1, 0.3) for i in range(5)]  # until 0.8 s
    samples = focus_samples(_window(), {1: rider}, [], "front", scene)
    assert [round(s.cx, 1) for s in samples if s.t <= 0.8] == [0.3] * 5
    assert all(s.cx == 0.8 for s in samples if s.t > 0.8)
    assert min(s.t for s in samples if s.t > 0.8) >= 0.8 + 3.0  # after the rider hold
