"""1080x1920 vertical copies of highlight clips that follow the action.

Each clip window gets a 9:16 crop that pans sideways to keep the rider the
scan flagged in frame. The crop path comes from the tracker boxes collected
during the scan (5 fps by default): the event's own tracks first, then any
other rider in view. With nobody in view the crop looks into the corner the
way a rider would, steered by the turn rate from the GoPro GPS track (left in
a left-hander on a front camera, mirrored on a rear one). The clip opens
centred (or on the subject when it is already in view) and glides over to the
action. The
path is interpolated to the clip frame rate, smoothed and speed-limited so the
virtual camera glides instead of jumping, then applied by ffmpeg's ``crop``
filter via ``sendcmd``.
A compact HUD laid out for phone screens is composited on top.
"""

from __future__ import annotations

import math
import subprocess
import tempfile
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from videobrowser.clips import _reencode_pipelines, cut_lead, display_rotation_args, export_clip
from videobrowser.decode import rotation_filter
from videobrowser.events import ClipWindow
from videobrowser.gopro import Recording
from videobrowser.probe import ProbeError, probe
from videobrowser.riders import TrackPoint, is_ego_track
from videobrowser.telemetry import TurnSample

OUT_W = 1080
OUT_H = 1920
MOTORCYCLE = 3

# Boxes smaller than this (fraction of frame height) are too far away to follow.
MIN_FOLLOW_HEIGHT_FRAC = 0.05
# A rider already followed is kept down to this size, so the crop does not
# drop them for the corner as they pull away.
KEEP_FOLLOW_HEIGHT_FRAC = 0.03
# Stay on the current target until another candidate is this much larger.
SWITCH_RATIO = 0.5
# A box reaching this close to the frame's bottom edge is the camera's own
# bike (handlebar, clutch reservoir, dash), which the tracker sometimes boxes
# as a motorcycle and, being the largest box, the crop then followed. A rider
# ahead stands on the road above the cockpit.
OWN_BIKE_BOTTOM_FRAC = 0.03
# A box taller than this share of the frame is the own bike too: a camera on
# the fork looking back sees the fairing and radiator fill the frame, and no
# other rider is ever that close.
OWN_BIKE_HEIGHT_FRAC = 0.6
# A tall, narrow box cut by the left or right frame edge is a part of the
# camera's own bike (exhaust, tail, wheel) that the tracker boxes for a second
# or so, too briefly for ``is_ego_track``. Being tall, it would otherwise be
# the largest box and pull the crop to the edge.
OWN_PART_EDGE_FRAC = 0.02
OWN_PART_MAX_WIDTH_FRAC = 0.12
OWN_PART_MIN_HEIGHT_FRAC = 0.3
# The same sliver, boxed for a single frame only and wider than that: a flicker
# of the camera's own exhaust or tail, which the crop must not jump to. Only
# the tracks seen in more than one frame of the clip can be a rider.
OWN_FLICKER_MIN_HEIGHT_FRAC = 0.3
# Zero-phase smoothing time constant, seconds.
SMOOTH_TAU = 0.35
# Fastest pan, in source-frame widths per second.
MAX_PAN_PER_S = 0.6
# When the subject first shows up later than this into the clip, the crop
# starts at the fallback (centre) and pans over this long before it appears,
# instead of opening on wherever the subject will be seconds later.
LEAD_IN_S = 1.0
# Turn rate (deg/s) at which the crop looks fully into the corner.
FULL_TURN_DEG_S = 25.0
# Largest look-into-the-corner shift from the centre, fraction of frame width.
# Kept small: on a cockpit camera the frame's sides are the bike itself (the
# clutch reservoir, the clamp), so looking far into a corner shows the bike.
MAX_TURN_SHIFT = 0.1
# A front camera looks this far ahead into the coming corner, seconds.
TURN_LOOK_AHEAD_S = 0.7
# A turn sample this close before a rider sample yields to the rider.
TURN_RIDER_GAP_S = 0.3
# After the last sight of a rider the crop holds on them this long before it
# turns into the corner: the tracker loses riders for a second or more at a
# time (lean, sun, a rider behind another), and a crop that swings off and
# back reads as panning past them.
RIDER_HOLD_S = 3.0
# Cameras low beside the bike. In a corner their 9:16 slice shows a boot and
# asphalt (2026-07-31 GX-0005 @ 1015 s); the knee, which is the picture,
# sits above the frame on GX-0005. Where the profile knows where a knee
# meets the tarmac (``puck_roi``) a kneepuck crop centres there; any other
# corner with no rider in view keeps the whole width (``framing``).
LOW_PROFILES = frozenset({"ground", "side", "side_left"})
CORNER_TYPES = frozenset({"corner", "kneepuck"})
# A rider in this share of such a window is the picture: follow them.
FOLLOW_SHARE = 0.4
# The "wide" layout's background: the same picture, blurred and darkened.
WIDE_BLUR = 30
WIDE_DIM = -0.15
# Vertical output bitrate (the landscape exports use 60M for full-res frames).
# Zoom (cockpit cameras, 4K sources): when the rider followed is high in
# the picture (deep lean, the road only in an upper corner) a full-height
# 9:16 cut is mostly dash; the crop then narrows up to ZOOM_MAX towards the
# rider, keeping at least 1440 of the source's rows (sharper than 1080p).
ZOOM_MAX = 1.5
ZOOM_MIN_SRC_H = 2160
# A rider centred this high (fraction of the height) starts the zoom, and
# this much higher gets all of it.
ZOOM_FROM_CY = 0.4
ZOOM_SPAN = 0.2
# The rider sits this far down the zoomed crop.
ZOOM_RIDER_AT = 0.4

_BITRATE = "20M"


@dataclass(frozen=True)
class FocusSample:
    t: float
    cx: float  # horizontal centre of interest, 0..1 of the frame width
    cy: float | None = None  # vertical centre of the rider followed, 0..1 of the height


def turn_focus(
    turns: list[TurnSample], t_start: float, t_end: float, facing: str = "front"
) -> list[FocusSample]:
    """Crop centres looking into the corner, from the GPS turn rate.

    A rear camera sees the inside of a left-hander on the right of its frame,
    so the shift is mirrored, and it gets no look-ahead (it shows where the
    bike has been).
    """
    if not turns:
        return []
    ts = np.array([s.t for s in turns], dtype=np.float64)
    yaw = np.array([s.yaw_rate for s in turns], dtype=np.float64)
    sign, ahead = (1.0, TURN_LOOK_AHEAD_S) if facing == "front" else (-1.0, 0.0)
    out: list[FocusSample] = []
    for t in ts[(ts >= t_start) & (ts <= t_end)]:
        rate = float(np.interp(t + ahead, ts, yaw))
        frac = min(max(rate / FULL_TURN_DEG_S, -1.0), 1.0)
        out.append(FocusSample(float(t), 0.5 + sign * MAX_TURN_SHIFT * frac))
    return out


def _own_part(point: TrackPoint) -> bool:
    """A tall sliver of a box against the left or right frame edge."""
    w = max(1, point.frame_w)
    at_edge = point.x1 <= OWN_PART_EDGE_FRAC * w or point.x2 >= (1.0 - OWN_PART_EDGE_FRAC) * w
    return (
        at_edge
        and (point.x2 - point.x1) <= OWN_PART_MAX_WIDTH_FRAC * w
        and point.height_frac >= OWN_PART_MIN_HEIGHT_FRAC
    )


def _edge_flicker(points: list[TrackPoint], window: ClipWindow) -> bool:
    """A track seen in one frame of the clip only, tall and against the left or
    right frame edge: the camera's own exhaust or tail boxed for a moment."""
    inside = [p for p in points if window.t_start <= p.t <= window.t_end]
    if len(inside) != 1:
        return False
    p = inside[0]
    w = max(1, p.frame_w)
    at_edge = p.x1 <= OWN_PART_EDGE_FRAC * w or p.x2 >= (1.0 - OWN_PART_EDGE_FRAC) * w
    return at_edge and p.height_frac >= OWN_FLICKER_MIN_HEIGHT_FRAC


# The box followed a moment ago is the one this close to where it was
# (frame fractions), whatever id the tracker gave it.
SAME_PLACE_S = 0.5
SAME_PLACE_GAP = 0.08
# Moving the crop this far (frame fractions) to another box waits until it
# was chosen this many frames in a row.
JUMP_GAP = 0.15
JUMP_FRAMES = 3


def _centre_gap(p: TrackPoint, last: tuple[float, float, float]) -> float:
    cx = 0.5 * (p.x1 + p.x2) / max(1, p.frame_w)
    cy = 0.5 * (p.y1 + p.y2) / max(1, p.frame_h)
    return max(abs(cx - last[1]), abs(cy - last[2]))


def focus_samples(
    window: ClipWindow,
    tracks: dict[int, list[TrackPoint]],
    turns: list[TurnSample] | None = None,
    facing: str = "front",
    scene: list[tuple[float, float]] | None = None,
) -> list[FocusSample]:
    """Where the action is over *window*, one sample per analysed frame.

    Priority per frame: tracks named by the window's events, then any other
    bike big enough to matter (a person only when no bike is seen, so a
    marshal or someone at the fence does not pull the crop off a rider),
    then the corner ahead (*turns*), which only takes over once no rider has
    been seen for ``RIDER_HOLD_S``. Among
    candidates the largest box wins, but the current target is kept while it
    stays reasonably large so the crop does not flick between two riders side
    by side.
    """
    event_ids: set[int] = set()
    for event in window.events:
        try:
            event_ids.add(int(event.track_id))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            pass

    by_t: dict[float, list[TrackPoint]] = {}
    for points in tracks.values():
        if is_ego_track(points):
            continue  # the camera's own exhaust or fairing
        if _edge_flicker(points, window):
            continue  # one frame of the own exhaust or tail at the frame edge
        for point in points:
            if not window.t_start <= point.t <= window.t_end:
                continue
            if point.height_frac < KEEP_FOLLOW_HEIGHT_FRAC:
                continue
            if point.y2 >= (1.0 - OWN_BIKE_BOTTOM_FRAC) * max(1, point.frame_h):
                continue  # reaches the bottom edge: the camera's own bike, not a rider ahead
            if point.height_frac > OWN_BIKE_HEIGHT_FRAC:
                continue  # fills the frame: the own fairing or radiator seen from a fork camera
            if _own_part(point):
                continue  # a sliver of the own bike at the frame edge
            by_t.setdefault(point.t, []).append(point)

    samples: list[FocusSample] = []
    current: int | None = None
    last: tuple[float, float, float] | None = None  # (t, cx, cy) of the box followed
    away = 0  # frames in a row the box chosen was far from the one followed
    for t in sorted(by_t):
        # Small boxes only for the rider already followed.
        points = [
            p for p in by_t[t] if p.height_frac >= MIN_FOLLOW_HEIGHT_FRAC or p.track_id == current
        ]
        if not points:
            continue
        bikes = [p for p in points if p.cls == MOTORCYCLE]
        points = bikes or points
        primary = [p for p in points if p.track_id in event_ids]
        candidates = primary or points
        best = max(candidates, key=lambda p: p.area)
        kept = next((p for p in candidates if p.track_id == current), None)
        if last is not None and t - last[0] <= SAME_PLACE_S:
            # The tracker can swap ids between two boxes (a rider ahead and
            # the own glove): the box where the followed one just was is it.
            near = [p for p in candidates if _centre_gap(p, last) <= SAME_PLACE_GAP]
            if near and (kept is None or _centre_gap(kept, last) > SAME_PLACE_GAP):
                kept = min(near, key=lambda p: _centre_gap(p, last))
        chosen = kept if kept is not None and kept.area >= SWITCH_RATIO * best.area else best
        if last is not None and t - last[0] <= SAME_PLACE_S * 2 and _centre_gap(chosen, last) > JUMP_GAP:
            # Somewhere else entirely, just after the followed box was seen:
            # only once it stays a few frames (a glove for a frame is not a rider).
            away += 1
            if away < JUMP_FRAMES:
                continue
        away = 0
        current = chosen.track_id
        cx = 0.5 * (chosen.x1 + chosen.x2) / max(1, chosen.frame_w)
        cy = 0.5 * (chosen.y1 + chosen.y2) / max(1, chosen.frame_h)
        last = (t, float(cx), float(cy))
        samples.append(FocusSample(t, float(cx), float(cy)))

    rider_ts = np.array([s.t for s in samples], dtype=np.float64)
    for sample in turn_focus(turns or [], window.t_start, window.t_end, facing):
        if len(rider_ts):
            # Riders win: just before one shows up, and for a while after one
            # was last seen.
            gap = rider_ts - sample.t
            if np.any((gap >= 0) & (gap < TURN_RIDER_GAP_S)) or np.any((gap <= 0) & (gap > -RIDER_HOLD_S)):
                continue
        samples.append(sample)
    # Last: where the scene is (``redetect.scene_centres``), so a crop with
    # no rider and no corner to look into stays off the own bike.
    taken = np.array(sorted(s.t for s in samples), dtype=np.float64)
    for t, cx in scene or []:
        if not window.t_start <= t <= window.t_end:
            continue
        if len(rider_ts):
            gap = rider_ts - t
            if np.any((gap >= 0) & (gap < TURN_RIDER_GAP_S)) or np.any((gap <= 0) & (gap > -RIDER_HOLD_S)):
                continue
        if len(taken) and np.min(np.abs(taken - t)) < 0.5:
            continue
        samples.append(FocusSample(t, cx))
    samples.sort(key=lambda s: s.t)
    return samples


def rider_share(window: ClipWindow, riders: list[FocusSample], fps: float = 5.0) -> float:
    """Share of *window*'s analysed frames (*fps*, the scan's rate) with a rider sample."""
    frames = max(1.0, (window.t_end - window.t_start) * fps)
    return min(1.0, len({round(s.t, 2) for s in riders}) / frames)


def zooms(profile_name: str) -> bool:
    """Whether a profile's crop may zoom (``zoom_path``) and keeps to the
    scene with no rider (``redetect.scene_centres``): cameras with the own
    bike along the bottom of the picture (cockpit)."""
    from videobrowser.profiles import PROFILES

    profile = PROFILES.get(profile_name)
    return profile is not None and profile.ego_side == "bottom"


def framing(window: ClipWindow, profile_name: str, riders_seen: float) -> tuple[str, float]:
    """(layout, fallback crop centre) for *window*: "follow" (the 9:16 crop
    that follows riders) or "wide" (the whole width over a blurred copy).

    A corner or kneepuck on a low camera beside the bike: with a rider in
    view for ``FOLLOW_SHARE`` of the window (*riders_seen*, ``rider_share``)
    the crop follows the rider; a kneepuck centres on where the
    profile sees the knee touch down; otherwise the whole width, since a
    9:16 slice of a low side camera is boot and asphalt.
    """
    from videobrowser.profiles import PROFILES

    if profile_name not in LOW_PROFILES or not CORNER_TYPES & set(window.types) or riders_seen >= FOLLOW_SHARE:
        return "follow", 0.5
    profile = PROFILES.get(profile_name)
    roi = profile.puck_roi if profile is not None else None
    if "kneepuck" in window.types and roi is not None:
        return "follow", roi.x + 0.5 * roi.w
    return "wide", 0.5


def crop_size(src_w: int, src_h: int) -> tuple[int, int]:
    """Largest even-sized 9:16 crop that fits in a *src_w* x *src_h* frame."""
    target = OUT_W / OUT_H
    if src_w / max(1, src_h) > target:
        ch = src_h
        cw = int(round(src_h * target))
    else:
        cw = src_w
        ch = int(round(src_w / target))
    return max(2, cw - cw % 2), max(2, ch - ch % 2)


def crop_centers(
    samples: list[FocusSample],
    t_start: float,
    n_frames: int,
    fps: float,
    half_width: float,
    fallback: float = 0.5,
) -> np.ndarray:
    """Per-frame crop centre (0..1 of frame width) for a clip starting at *t_start*."""
    lo, hi = half_width, 1.0 - half_width
    if hi < lo:
        lo = hi = 0.5
    n = max(1, n_frames)
    if not samples:
        return np.full(n, min(max(fallback, lo), hi))

    frame_t = t_start + np.arange(n) / fps
    ts = np.array([s.t for s in samples], dtype=np.float64)
    xs = np.array([s.cx for s in samples], dtype=np.float64)
    order = np.argsort(ts, kind="stable")
    ts, xs = ts[order], xs[order]
    if ts[0] - LEAD_IN_S > t_start:
        # Subject appears later: open on the fallback and pan in just before.
        ts = np.concatenate(([t_start, ts[0] - LEAD_IN_S], ts))
        xs = np.concatenate(([fallback, fallback], xs))
    # Holds the last sample after the subject leaves, for RIDER_HOLD_S; then
    # back to the fallback (a still crop) until the next one shows up.
    t_end = t_start + n / fps
    ets, exs = [float(ts[0])], [float(xs[0])]
    for k in range(1, len(ts) + 1):
        nxt = float(ts[k]) if k < len(ts) else t_end + RIDER_HOLD_S + 2 * LEAD_IN_S
        prev = ets[-1]
        if nxt - prev > RIDER_HOLD_S + 2 * LEAD_IN_S:
            ets += [prev + RIDER_HOLD_S, prev + RIDER_HOLD_S + LEAD_IN_S]
            exs += [exs[-1], fallback]
            if k < len(ts):
                ets.append(nxt - LEAD_IN_S)
                exs.append(fallback)
        if k < len(ts):
            ets.append(nxt)
            exs.append(float(xs[k]))
    ts, xs = np.array(ets), np.array(exs)
    raw = np.clip(np.interp(frame_t, ts, xs), lo, hi)

    alpha = 1.0 - math.exp(-1.0 / max(1e-6, fps * SMOOTH_TAU))
    smooth = raw.copy()
    for i in range(1, n):
        smooth[i] = smooth[i - 1] + alpha * (smooth[i] - smooth[i - 1])
    for i in range(n - 2, -1, -1):
        smooth[i] = smooth[i + 1] + alpha * (smooth[i] - smooth[i + 1])

    step = MAX_PAN_PER_S / fps
    out = smooth.copy()
    for i in range(1, n):
        out[i] = out[i - 1] + min(max(smooth[i] - out[i - 1], -step), step)
    return np.clip(out, lo, hi)


def zoom_path(
    samples: list[FocusSample], t_start: float, n_frames: int, fps: float, src_h: int
) -> tuple[np.ndarray, np.ndarray]:
    """Per frame: zoom factor (1 = full height) and the vertical centre of
    interest (0..1), eased in and out like the pan (``crop_centers``); no
    zoom on a crop under ``ZOOM_MIN_SRC_H`` rows."""
    n = max(1, n_frames)
    riders = [s for s in samples if s.cy is not None]
    if src_h < ZOOM_MIN_SRC_H or not riders:
        return np.ones(n), np.full(n, 0.5)
    amount = [
        FocusSample(s.t, float(np.clip((ZOOM_FROM_CY - s.cy) / ZOOM_SPAN, 0.0, 1.0))) for s in riders
    ]
    a = crop_centers(amount, t_start, n, fps, half_width=0.0, fallback=0.0)
    y = crop_centers([FocusSample(s.t, float(s.cy)) for s in riders], t_start, n, fps, half_width=0.0, fallback=0.5)
    return 1.0 + (ZOOM_MAX - 1.0) * a, y


def zoom_boxes(
    centers: np.ndarray, zoom: np.ndarray, ys: np.ndarray, src_w: int, src_h: int, crop_w: int, crop_h: int
) -> np.ndarray:
    """(x, y, w, h) per frame, even pixels, of the crop zoomed by *zoom*:
    centred on *centers* across, with the rider ``ZOOM_RIDER_AT`` down it."""
    w = np.round(crop_w / zoom).astype(np.int64)
    h = np.round(crop_h / zoom).astype(np.int64)
    w, h = w - w % 2, h - h % 2
    x = np.clip(np.round(centers * src_w - w / 2.0).astype(np.int64), 0, src_w - w)
    top = (src_h - crop_h) // 2
    y = np.clip(np.round(ys * src_h - ZOOM_RIDER_AT * h).astype(np.int64), top, top + crop_h - h)
    return np.stack([x - x % 2, y - y % 2, w, h], axis=1)


def sendcmd_boxes(boxes: np.ndarray, fps: float, target: str = "crop@vc") -> str:
    """``sendcmd`` lines moving and sizing the crop when its box changes."""
    lines: list[str] = []
    prev: tuple[int, ...] | None = None
    for i, box in enumerate(boxes.tolist()):
        box = tuple(int(v) for v in box)
        if box != prev:
            x, y, w, h = box
            lines.append(f"{i / fps:.4f} {target} w {w}, {target} h {h}, {target} x {x}, {target} y {y};")
            prev = box
    return "\n".join(lines) + "\n"


def crop_offsets(centers: np.ndarray, src_w: int, crop_w: int) -> np.ndarray:
    """Even left-edge pixel offsets for each crop centre."""
    x = np.round(centers * src_w - crop_w / 2.0).astype(np.int64)
    x = np.clip(x, 0, max(0, src_w - crop_w))
    return x - x % 2


def sendcmd_script(offsets: np.ndarray, fps: float, target: str = "crop@vc") -> str:
    """ffmpeg ``sendcmd`` lines that move the crop only when the offset changes."""
    lines: list[str] = []
    prev: int | None = None
    for i, x in enumerate(offsets.tolist()):
        if x != prev:
            lines.append(f"{i / fps:.4f} {target} x {x};")
            prev = x
    return "\n".join(lines) + "\n"


def _filter_path(path: Path) -> str:
    """Escape a path for use as a filter option value."""
    return path.as_posix().replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")


def _encode_args(encode_args: list[str]) -> list[str]:
    return [_BITRATE if a == "60M" else a for a in encode_args]


@dataclass
class _Source:
    input_args: list[str]
    rotation_vf: str | None
    width: int  # upright (post-rotation) size
    height: int
    fps: float
    duration: float


def _render(
    src: _Source,
    dest: Path,
    offsets: np.ndarray,
    crop_w: int,
    crop_h: int,
    n_frames: int,
    overlay_factory: Optional[Callable[[], Any]],
    rotation: int,
    work: Path,
    layout: str = "follow",
    boxes: np.ndarray | None = None,
) -> None:
    crop_y = max(0, (src.height - crop_h) // 2)
    crop_y -= crop_y % 2
    chain = [src.rotation_vf] if src.rotation_vf else []
    if layout == "wide":
        # The whole width in the middle, over the same picture filling the
        # frame, blurred and darker.
        x0 = max(0, (src.width - crop_w) // 2)
        graph = (
            "[0:v]" + ",".join([*chain, "split=2[wa][wb]"]) + ";"
            f"[wa]crop={crop_w}:{crop_h}:{x0 - x0 % 2}:{crop_y},scale={OUT_W}:{OUT_H},"
            f"boxblur={WIDE_BLUR}:2,eq=brightness={WIDE_DIM},setsar=1[wbg];"
            f"[wb]scale={OUT_W}:-2:flags=lanczos,setsar=1[wfg];"
            "[wbg][wfg]overlay=0:(H-h)/2"
        )
    else:
        cmds = work / "crop.cmd"
        if boxes is not None:
            # Zoomed: the crop changes size too; the scale after it follows.
            cmds.write_text(sendcmd_boxes(boxes, src.fps))
            x0, y0, w0, h0 = (int(v) for v in boxes[0])
        else:
            cmds.write_text(sendcmd_script(offsets, src.fps))
            x0, y0, w0, h0 = int(offsets[0]), crop_y, crop_w, crop_h
        chain += [
            f"sendcmd=f='{_filter_path(cmds)}'",
            f"crop@vc={w0}:{h0}:{x0}:{y0}",
            f"scale={OUT_W}:{OUT_H}:flags=lanczos",
            "setsar=1",
        ]
        graph = "[0:v]" + ",".join(chain)
    overlay_args: list[str] = []
    if overlay_factory is not None:
        graph += "[bg];[bg][1:v]overlay=0:0:format=auto[vout]"
        overlay_args = [
            "-f", "rawvideo",
            "-pix_fmt", "bgra",
            "-s", f"{OUT_W}x{OUT_H}",
            "-r", str(Fraction(src.fps).limit_denominator(1001)),
            "-i", "pipe:0",
        ]
    else:
        graph += "[vout]"

    dest.parent.mkdir(parents=True, exist_ok=True)
    last: RuntimeError | None = None
    for decode_args, encode_args in _reencode_pipelines(rotation):
        cmd = (
            ["ffmpeg", "-hide_banner", "-y", "-loglevel", "error", *decode_args]
            + display_rotation_args(0)
            + src.input_args
            + overlay_args
            + ["-filter_complex", graph, "-map", "[vout]", "-map", "0:a:0?"]
            + ["-frames:v", str(n_frames)]
            + _encode_args(encode_args)
            # The sound never runs on past the last picture: a still frame
            # with sound going on at the end makes the last second unusable.
            + ["-c:a", "copy", "-shortest", "-movflags", "+faststart", str(dest)]
        )
        try:
            _run_with_overlay(cmd, overlay_factory, n_frames)
            return
        except RuntimeError as exc:
            last = exc
            dest.unlink(missing_ok=True)
    raise last if last is not None else RuntimeError("no encode pipeline available")


def _run_with_overlay(
    cmd: list[str], overlay_factory: Optional[Callable[[], Any]], n_frames: int
) -> None:
    if overlay_factory is None:
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.strip() or "ffmpeg failed")
        return
    source = overlay_factory()
    empty = b"\x00" * (OUT_W * OUT_H * 4)
    with tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=err
        )
        try:
            for idx in range(n_frames):
                frame = source.frame_for(idx) if source is not None else None
                try:
                    proc.stdin.write(frame if frame is not None else empty)  # type: ignore[union-attr]
                except OSError:  # BrokenPipeError; EINVAL on Windows
                    break
        finally:
            try:
                proc.stdin.close()  # type: ignore[union-attr]
            except OSError:  # BrokenPipeError; EINVAL on Windows
                pass
        ret = proc.wait()
        if ret != 0:
            err.seek(0)
            msg = err.read().decode("utf-8", "replace").strip()
            raise RuntimeError(msg or f"ffmpeg exited {ret}")


def _single_chapter_source(
    recording: Recording, window: ClipWindow, rotation: int
) -> _Source | None:
    from videobrowser.clips import overlapping_chapters

    parts = overlapping_chapters(recording, window.t_start, window.t_end)
    if len(parts) != 1:
        return None
    chapter, start, duration = parts[0]
    info = chapter.info
    width, height = info.width, info.height
    if rotation % 180:
        width, height = height, width
    return _Source(
        # -ss before -i decodes from the previous keyframe and drops frames up
        # to *start*, so the first output frame lines up with the crop path.
        input_args=[
            "-noautorotate",
            "-ss", f"{start:.3f}",
            "-i", str(chapter.path),
            "-t", f"{max(0.2, duration):.3f}",
        ],
        rotation_vf=rotation_filter(rotation),
        width=width,
        height=height,
        fps=info.fps or 30.0,
        duration=duration,
    )


def export_vertical(
    recording: Recording,
    window: ClipWindow,
    dest: Path,
    rotation: int,
    samples: list[FocusSample],
    fallback_cx: float = 0.5,
    overlay_factory: Optional[Callable[[int, int, float], Any]] = None,
    layout: str = "follow",
    zoom: bool = False,
) -> Path:
    """Write a 1080x1920 follow-cam copy of *window* to *dest*; *layout*
    "wide" shows the whole width instead (``framing``). *zoom*: narrow the
    crop towards a rider high in the picture (``zoom_path``; cockpit
    cameras, see ``zooms``).

    *overlay_factory(width, height, fps)* returns an object with
    ``frame_for(idx) -> bytes | None`` (BGRA frames), or None for no overlay.
    """
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        src = _single_chapter_source(recording, window, rotation)
        enc_rotation = rotation
        if src is None:
            # Window spans chapters: join them (rotation baked) and crop that.
            joined = work / "joined.mp4"
            export_clip(recording, window, joined, rotation=rotation)
            try:
                meta = probe(joined)
            except ProbeError as exc:
                raise RuntimeError(str(exc)) from exc
            # The joined copy starts on the keyframe before the window; skip
            # that lead so crop path and overlay line up with the picture.
            lead = cut_lead(recording, window, rotation)
            src = _Source(
                input_args=[
                    "-noautorotate",
                    *(["-ss", f"{lead:.3f}"] if lead > 0 else []),
                    "-i", str(joined),
                ],
                rotation_vf=None,
                width=meta.width,
                height=meta.height,
                fps=meta.fps or 30.0,
                duration=max(0.2, meta.duration - lead),
            )
            enc_rotation = 0

        n_frames = max(1, int(round(src.duration * src.fps)))
        crop_w, crop_h = crop_size(src.width, src.height)
        centers = crop_centers(
            samples,
            window.t_start,
            n_frames,
            src.fps,
            half_width=crop_w / (2.0 * src.width),
            fallback=fallback_cx,
        )
        offsets = crop_offsets(centers, src.width, crop_w)
        boxes = None
        if zoom and layout == "follow":
            factor, ys = zoom_path(samples, window.t_start, n_frames, src.fps, crop_h)
            if float(factor.max()) > 1.0 + 1e-3:
                boxes = zoom_boxes(centers, factor, ys, src.width, src.height, crop_w, crop_h)
        factory = None
        first = overlay_factory(OUT_W, OUT_H, src.fps) if overlay_factory else None
        if first is not None:
            pending = [first]
            fps = src.fps

            def factory():
                # Sources are stateful, so each encode attempt gets a fresh one.
                return pending.pop() if pending else overlay_factory(OUT_W, OUT_H, fps)

        _render(src, dest, offsets, crop_w, crop_h, n_frames, factory, enc_rotation, work, layout, boxes)
    return dest
