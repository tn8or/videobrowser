"""Look for riders again in one clip window, when its vertical crop is cut.

The scan stores rider boxes only where it found an event, plus the bikes it
was sure carried a rider (``action.rider_points``). A corner window (from
the GPS, not from a rider) then has few or none, and the crop holds a spot
or turns into the corner while a rider is plainly in the picture: on
2026-08-02 GH-0008 @ 332 s the scan's boxes stop at 332.4 s, though the
rider is in view until 335 s. And the scan looks at 640 x 360 frames, where
a rider 100 m ahead is a dozen pixels tall.

So the window is decoded again (5 fps, the scan's rate) and looked at
twice: the whole frame at the scan's size, through the tracker (track ids
keep the crop on one rider), and the upper middle of the frame, where riders
ahead are on the road, from twice the pixels. Boxes the second look finds
that the first missed join a track of their own when they continue one
(``_link``). Measured on GH-0008 330-342 s: a rider in 38 of 60 frames
against 23, for 35 ms a frame.
"""

from __future__ import annotations

import os
import subprocess
import threading
from pathlib import Path

import numpy as np

from videobrowser.decode import rotation_filter
from videobrowser.events import ClipWindow
from videobrowser.gopro import Recording
from videobrowser.riders import RiderTracker, TrackPoint

FPS = 5.0
# Decoded this wide: the band below gets real pixels, not the scan's 640.
DECODE_W = 960
SCAN_W = 640
# The upper middle of the frame, (x0, y0, x1, y1) in frame fractions: the
# road ahead, above the cockpit and away from the frame's sides.
BAND = (0.10, 0.0, 0.90, 0.65)
BAND_IMGSZ = 768
PERSON, MOTORCYCLE = 0, 3
# A band box this close (frame widths, centre to centre) to a box the whole
# frame found is that box.
SAME_BOX = 0.04
# A band box continues a band track seen this recently and this close.
LINK_GAP_S = 1.0
LINK_DX = 0.1
BAND_IDS = 1_000_000
# A box whose lower edge comes this close (frame heights) to the top of the
# profile's bottom ego mask, or to the band's lower edge, is cut off there:
# the own bike's screen and dash seen above the mask, not a rider ahead.
MASK_TOUCH = 0.02
# A track that moves farther than this (frame widths and heights) between
# two boxes this close in time is two things the tracker joined (a rider
# ahead and the own glove); the rest goes on under a new id.
JUMP = 0.25
JUMP_DT = 0.5
SPLIT_IDS = 3_000_000
# VIDEOBROWSER_REDETECT=0 keeps to the scan's stored boxes.
ENV = "VIDEOBROWSER_REDETECT"

# Where the scene is when no rider is: the part of the frame a 9:16 crop
# finds least dark (the dash, the fork and the screen are near black; road,
# grass and sky are not), when it is this much less dark than the middle.
DARK_V = 50
SCENE_GAIN = 0.05
_scenes: dict[tuple[str, float], list[tuple[float, float]]] = {}

_lock = threading.Lock()
_tracker: RiderTracker | None = None
_failed = False


def enabled() -> bool:
    return os.environ.get(ENV, "1") not in ("0", "false", "no") and not _failed


def _get_tracker() -> RiderTracker:
    global _tracker
    if _tracker is None:
        from videobrowser.pipeline import pick_device

        # The scan's model: the copy beside the code when there is one, so
        # ultralytics does not fetch another into the working folder.
        local = Path(__file__).resolve().parents[2] / "yolo11n.pt"
        _tracker = RiderTracker(str(local) if local.is_file() else "yolo11n.pt", pick_device("auto"), 0.25)
        _tracker.load()
    return _tracker


def _decode(recording: Recording, window: ClipWindow, rotation: int) -> list[tuple[float, np.ndarray]]:
    """(recording time, BGR frame DECODE_W wide) at ``FPS`` over *window*."""
    out: list[tuple[float, np.ndarray]] = []
    for chapter in recording.chapters:
        lo = max(window.t_start, chapter.offset)
        hi = min(window.t_end, chapter.offset + chapter.duration)
        if hi - lo < 1.0 / FPS or chapter.info is None:
            continue
        w, h = chapter.info.width, chapter.info.height
        if rotation % 180 == 90:
            w, h = h, w
        height = int(round(DECODE_W * h / max(1, w)))
        height -= height % 2
        rot = rotation_filter(rotation)
        vf = ",".join(f for f in (f"fps={FPS:g}", rot, f"scale={DECODE_W}:{height}") if f)
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-noautorotate",
            "-ss", f"{lo - chapter.offset:.3f}", "-i", str(chapter.path), "-t", f"{hi - lo:.3f}",
            "-vf", vf, "-an", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
        ]
        raw = subprocess.run(cmd, capture_output=True, check=True).stdout
        size = DECODE_W * height * 3
        for i in range(len(raw) // size):
            frame = np.frombuffer(raw, np.uint8, size, i * size).reshape(height, DECODE_W, 3)
            out.append((lo + i / FPS, frame))
    return out


def scene_centres(frames: list[tuple[float, np.ndarray]]) -> list[tuple[float, float]]:
    """(time, crop centre 0..1) per frame: where a full-height 9:16 crop
    shows the least of the dark own bike; the middle when no side is clearly
    better (``SCENE_GAIN``)."""
    import cv2

    out = []
    for t, frame in frames:
        small = cv2.resize(frame, (96, max(2, round(96 * frame.shape[0] / frame.shape[1]))), interpolation=cv2.INTER_AREA)
        dark = (cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[:, :, 2] < DARK_V).mean(axis=0)
        k = max(1, min(96, round(96 * small.shape[0] * 9 / 16 / small.shape[1])))
        share = np.convolve(dark, np.ones(k) / k, mode="valid")
        best = int(np.argmin(share))
        middle = share[len(share) // 2]
        cx = (best + k / 2) / 96 if share[best] < middle - SCENE_GAIN else 0.5
        out.append((t, float(cx)))
    return out


def scene_samples(recording_id: str, window: ClipWindow) -> list[tuple[float, float]]:
    """``scene_centres`` of the frames the last ``detect_window`` on this
    window decoded; empty when it did not run."""
    return _scenes.get((recording_id, round(window.t_start, 2)), [])


def _scaled(p: TrackPoint, t: float, k: float, w: int, h: int, dx: float = 0.0, dy: float = 0.0) -> TrackPoint:
    return TrackPoint(
        t, p.x1 * k + dx, p.y1 * k + dy, p.x2 * k + dx, p.y2 * k + dy, p.conf, p.cls, p.track_id, w, h
    )


def _link(band: list[TrackPoint], tracks: dict[int, list[TrackPoint]]) -> None:
    """Give each band box the id of a band track it continues, else a new one."""
    last: dict[int, TrackPoint] = {}
    next_id = BAND_IDS
    for p in sorted(band, key=lambda q: q.t):
        cx = 0.5 * (p.x1 + p.x2) / p.frame_w
        near = [
            (abs(0.5 * (q.x1 + q.x2) / q.frame_w - cx), tid)
            for tid, q in last.items()
            if 0 < p.t - q.t <= LINK_GAP_S and abs(0.5 * (q.x1 + q.x2) / q.frame_w - cx) <= LINK_DX
        ]
        tid = min(near)[1] if near else next_id
        if not near:
            next_id += 1
        point = TrackPoint(p.t, p.x1, p.y1, p.x2, p.y2, p.conf, p.cls, tid, p.frame_w, p.frame_h)
        tracks.setdefault(tid, []).append(point)
        last[tid] = point


def _mask_edges(profile_name: str) -> tuple[float | None, float | None, float | None]:
    """(top of the ego mask along the frame's bottom, right edge of the one
    along its left side, left edge of the one along its right side), frame
    fractions; None where the profile has none."""
    from videobrowser.profiles import PROFILES

    profile = PROFILES.get(profile_name)
    if profile is None:
        return None, None, None
    masks = profile.ego_masks
    tops = [r.y for r in masks if r.w >= 0.9 and r.y + r.h >= 0.99 and r.y > 0.0]
    lefts = [r.x + r.w for r in masks if r.h >= 0.9 and r.x <= 0.0 and r.w < 0.5]
    rights = [r.x for r in masks if r.h >= 0.9 and r.x + r.w >= 0.99 and r.x > 0.5]
    return min(tops, default=None), max(lefts, default=None), min(rights, default=None)


def _half_masks(profile_name: str) -> list:
    """The profile's ego masks that cover half the frame or more (the side
    cameras' own bike): a box is the own bike when its centre lies in one,
    so a rider crossing into it is not dropped for touching it."""
    from videobrowser.profiles import PROFILES

    profile = PROFILES.get(profile_name)
    if profile is None:
        return []
    return [r for r in profile.ego_masks if r.w >= 0.5 and r.h >= 0.5]


def split_jumps(tracks: dict[int, list[TrackPoint]]) -> dict[int, list[TrackPoint]]:
    """Each track cut where it leaps across the frame (``JUMP``)."""
    out: dict[int, list[TrackPoint]] = {}
    next_id = SPLIT_IDS
    for tid, points in tracks.items():
        cur = tid
        prev: TrackPoint | None = None
        for p in sorted(points, key=lambda q: q.t):
            if prev is not None and p.t - prev.t <= JUMP_DT:
                (ax1, ay1, ax2, ay2), (bx1, by1, bx2, by2) = _norm(prev), _norm(p)
                if abs((ax1 + ax2) - (bx1 + bx2)) / 2 > JUMP or abs((ay1 + ay2) - (by1 + by2)) / 2 > JUMP:
                    cur, next_id = next_id, next_id + 1
            elif prev is not None and cur != tid and p.t - prev.t > JUMP_DT:
                pass  # a gap: stays with the piece it was in
            out.setdefault(cur, []).append(
                p if cur == tid else TrackPoint(p.t, p.x1, p.y1, p.x2, p.y2, p.conf, p.cls, cur, p.frame_w, p.frame_h)
            )
            prev = p
    return out


def off_mask(tracks: dict[int, list[TrackPoint]], profile_name: str) -> dict[int, list[TrackPoint]]:
    """*tracks* without the boxes that run into the profile's ego masks: on
    2025-05-24 GX-1399 the cockpit camera's own screen came out as a
    motorcycle 0.9 wide ending at the bottom mask, and the gloves at the
    side masks as people, and the crop swung to them. A rider passing at
    the frame's side is followed once clear of it."""
    top, left, right = _mask_edges(profile_name)
    halves = _half_masks(profile_name)
    if top is None and left is None and right is None and not halves:
        return tracks

    def ours(p: TrackPoint) -> bool:
        x1, y1, x2, y2 = _norm(p)
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        return (
            any(r.x <= cx <= r.x + r.w and r.y <= cy <= r.y + r.h for r in halves)
            or (top is not None and y2 >= top - MASK_TOUCH)
            or (left is not None and x1 <= left + MASK_TOUCH)
            or (right is not None and x2 >= right - MASK_TOUCH)
        )

    out = {}
    for tid, points in tracks.items():
        kept = [p for p in points if not ours(p)]
        if kept:
            out[tid] = kept
    return out


def merge(
    whole: list[tuple[float, list[TrackPoint]]], band: list[tuple[float, list[TrackPoint]]]
) -> dict[int, list[TrackPoint]]:
    """Tracks from the whole-frame look, plus the band boxes it missed."""
    tracks: dict[int, list[TrackPoint]] = {}
    for _t, points in whole:
        for p in points:
            tracks.setdefault(p.track_id, []).append(p)
    found = {t: points for t, points in whole}
    extra: list[TrackPoint] = []
    for t, points in band:
        known = found.get(t, [])
        for p in points:
            cx = 0.5 * (p.x1 + p.x2) / p.frame_w
            if any(abs(0.5 * (q.x1 + q.x2) / q.frame_w - cx) <= SAME_BOX for q in known):
                continue
            extra.append(p)
    _link(extra, tracks)
    return tracks


def detect_window(
    recording: Recording, window: ClipWindow, rotation: int, profile_name: str = ""
) -> dict[int, list[TrackPoint]] | None:
    """Rider tracks over *window* from the pictures, in a DECODE_W-wide
    frame; None when the detector or the decode is not available."""
    global _failed
    if not enabled():
        return None
    from videobrowser.profiles import PROFILES, apply_ego_mask

    profile = PROFILES.get(profile_name)
    try:
        import cv2

        frames = _decode(recording, window, rotation)
        if not frames:
            return None
        _scenes[(recording.recording_id, round(window.t_start, 2))] = scene_centres(frames)
        with _lock:
            tracker = _get_tracker()
            tracker.reset()
            k = DECODE_W / SCAN_W
            small = []
            for _t, frame in frames:
                h = int(round(frame.shape[0] / k))
                image = cv2.resize(frame, (SCAN_W, h - h % 2), interpolation=cv2.INTER_AREA)
                small.append(apply_ego_mask(image, profile) if profile is not None else image)
            whole = []
            for (t, frame), image, points in zip(frames, small, tracker.update_batch(small)):
                kk = frame.shape[1] / image.shape[1]
                whole.append((t, [
                    _scaled(p, t, kk, frame.shape[1], frame.shape[0]) for p in points
                    if p.cls in (PERSON, MOTORCYCLE)
                ]))
            band = []
            for t, frame in frames:
                fh, fw = frame.shape[:2]
                x0, y0 = int(BAND[0] * fw), int(BAND[1] * fh)
                crop = np.ascontiguousarray(frame[y0 : int(BAND[3] * fh), x0 : int(BAND[2] * fw)])
                points = tracker.detect(crop, imgsz=BAND_IMGSZ)
                bottom = crop.shape[0]
                band.append((t, [
                    _scaled(p, t, 1.0, fw, fh, x0, y0) for p in points
                    if p.cls in (PERSON, MOTORCYCLE) and p.y2 < bottom * (1.0 - MASK_TOUCH)  # not cut off by the band
                ]))
            tracker.reset()
        return merge(whole, band)
    except Exception as exc:  # no GPU stack, a missing model or a failed decode: use the scan's boxes
        print(f"  redetect {recording.recording_id}@{window.t_start:.0f}s skipped ({exc})")
        if isinstance(exc, (ImportError, ModuleNotFoundError)):
            _failed = True
        return None


# A fresh box is the stored event rider's when they overlap this much
# (frame fractions), at times this close.
EVENT_IOU = 0.3
EVENT_DT = 0.15
OTHER_IDS = 2_000_000


def _norm(p: TrackPoint) -> tuple[float, float, float, float]:
    w, h = max(1, p.frame_w), max(1, p.frame_h)
    return p.x1 / w, p.y1 / h, p.x2 / w, p.y2 / h


def _iou(a: TrackPoint, b: TrackPoint) -> float:
    ax1, ay1, ax2, ay2 = _norm(a)
    bx1, by1, bx2, by2 = _norm(b)
    iw, ih = max(0.0, min(ax2, bx2) - max(ax1, bx1)), max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def keep_event_ids(
    fresh: dict[int, list[TrackPoint]], stored: dict[int, list[TrackPoint]], window: ClipWindow
) -> dict[int, list[TrackPoint]]:
    """*fresh* tracks with the ids the window's events name: the fresh
    tracker starts its ids anew, and ``focus_samples`` puts the event's
    rider first by its scan id. A fresh track takes the id of the event
    track it overlaps most often; an event track no fresh one matches is
    kept as the scan stored it; other fresh tracks move out of the way."""
    event_ids: set[int] = set()
    for event in window.events:
        try:
            event_ids.add(int(event.track_id))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            pass
    event_ids &= set(stored)
    if not event_ids:
        return fresh
    rename: dict[int, int] = {}
    for eid in sorted(event_ids):
        points = [p for p in stored[eid] if window.t_start <= p.t <= window.t_end]
        best, hits = None, 0
        for fid, track in fresh.items():
            if fid in rename:
                continue
            n = sum(
                1 for q in track
                if any(abs(q.t - p.t) <= EVENT_DT and _iou(q, p) >= EVENT_IOU for p in points)
            )
            if n > hits:
                best, hits = fid, n
        if best is not None:
            rename[best] = eid
    out: dict[int, list[TrackPoint]] = {}
    spare = OTHER_IDS
    for fid, track in fresh.items():
        tid = rename.get(fid)
        if tid is None:
            tid = fid
            if tid in event_ids:
                tid, spare = spare, spare + 1
        out[tid] = [TrackPoint(p.t, p.x1, p.y1, p.x2, p.y2, p.conf, p.cls, tid, p.frame_w, p.frame_h) for p in track]
    for eid in event_ids - set(out):
        out[eid] = stored[eid]
    return out


def window_tracks(
    recording: Recording,
    window: ClipWindow,
    rotation: int,
    profile_name: str,
    stored: dict[int, list[TrackPoint]],
) -> dict[int, list[TrackPoint]]:
    """The tracks the crop of *window* follows: looked for again
    (``detect_window``) with the events' riders kept under their ids
    (``keep_event_ids``), else the scan's *stored* ones."""
    fresh = detect_window(recording, window, rotation, profile_name)
    if fresh is None:
        return off_mask(stored, profile_name)
    fresh = off_mask(split_jumps(keep_event_ids(fresh, stored, window)), profile_name)
    found = sum(len(points) for points in fresh.values())
    kept = sum(1 for points in stored.values() for p in points if window.t_start <= p.t <= window.t_end)
    print(f"  {recording.recording_id}@{window.t_start:.0f}s: {found} rider box(es) found again (scan kept {kept})")
    return fresh
