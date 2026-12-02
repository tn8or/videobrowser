"""Put every camera of a day on one clock.

Each recording starts from its GoPro GPS time (``GPSU``). That stamp runs a
second or two ahead of the picture, by a different amount on every file, so
two cameras on the same bike can disagree by a few seconds. Two refinements
line them up:

1. **GPS track**: cameras on one bike (or the rider's helmet) drive the same
   line, so the time shift that lays one camera's GPS track over the other's
   is the error between their clocks (``telemetry.gopro_clock_offset``). When a
   RaceBox session overlaps, every camera is laid on that log instead, which
   also fixes the absolute time.
2. **Audio**: front and rear cameras hear the engine differently, but throttle
   and gear changes still move both loudness envelopes at the same instant.
   The envelopes are cross-correlated within a second of the GPS estimate,
   and the result is used only when the match is clear. When that finds no
   clear match (the estimate can be further off: 1.6 s on 2026-07-31), a
   wider search runs over several shorter windows across the overlap, and
   is used only when most of the clear windows agree on one shift.

A recording can also be placed by hand (``sync_overrides`` in scan.sqlite,
``videobrowser sync-nudge``, or the nudge buttons on the rating page): that
start is used instead of all of the above.
"""

from __future__ import annotations

import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from videobrowser.probe import ProbeError, probe
from videobrowser.telemetry import extract_gpmd_bytes, gopro_clock_offset, gps_fixes

# Envelope sample rate for audio alignment, Hz.
ENV_RATE = 50
# Search this far either side of the GPS estimate, seconds.
AUDIO_SEARCH_S = 1.0
# Seconds of shared audio compared (taken from the middle of the overlap).
AUDIO_SPAN_S = 90.0
# Accept an audio match only above this normalised correlation ...
AUDIO_MIN_PEAK = 0.3
# ... and when it beats the best lag outside +/-0.15 s by this ratio.
AUDIO_MIN_MARGIN = 1.2
# The wider search when the one above finds nothing clear: this far either
# side, over windows this long, one every AUDIO_WIDE_STEP_S of the overlap
# (at most AUDIO_WIDE_WINDOWS of them, spread evenly).
AUDIO_WIDE_S = 3.0
AUDIO_WIDE_SPAN_S = 60.0
AUDIO_WIDE_STEP_S = 60.0
AUDIO_WIDE_WINDOWS = 10
# A window counts when its peak is this clear (lower than above: one window
# alone does not decide) ...
AUDIO_WIDE_MIN_PEAK = 0.1
AUDIO_WIDE_MIN_MARGIN = 1.5
# ... and the shift is used when at least this many counting windows, and
# this share of them, lie within AUDIO_WIDE_AGREE_S of their median.
AUDIO_WIDE_MIN_AGREE = 3
AUDIO_WIDE_AGREE_SHARE = 0.6
AUDIO_WIDE_AGREE_S = 0.1


@dataclass(frozen=True)
class ChapterRef:
    path: Path
    offset: float
    duration: float


@dataclass
class CameraClock:
    recording_id: str
    start_utc: float | None
    duration: float
    chapters: list[ChapterRef]
    # How start_utc was settled: "gps", "racebox", "track", plus "+audio".
    source: str = "gps"
    _fixes: np.ndarray | None = field(default=None, repr=False)

    @property
    def end_utc(self) -> float | None:
        return None if self.start_utc is None else self.start_utc + self.duration

    def utc(self, t: float) -> float:
        return float(self.start_utc or 0.0) + t


def parallel(work, items: list) -> list:
    """work(item) for each item, in order, one thread per CPU thread.

    The per-camera work here (GPMD extraction, audio decode) is ffmpeg and
    file reads over the network share, so it overlaps well.
    """
    if len(items) <= 1:
        return [work(item) for item in items]
    with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as pool:
        return list(pool.map(work, items))


def _chapter_blob(chapter: ChapterRef) -> bytes | None:
    try:
        info = probe(chapter.path)
    except (ProbeError, OSError):
        return None
    if not info.has_gpmd or info.gpmd_index is None:
        return None
    return extract_gpmd_bytes(chapter.path, info.gpmd_index)


def camera_fixes(clock: CameraClock) -> np.ndarray:
    """GPS fixes of all chapters as ``(utc, lat, lon)`` rows (raw GPSU time)."""
    if clock._fixes is None:
        parts = []
        for chapter in clock.chapters:
            blob = _chapter_blob(chapter)
            if blob:
                fixes = gps_fixes(blob)
                if len(fixes):
                    parts.append(fixes)
        clock._fixes = np.concatenate(parts) if parts else np.zeros((0, 3))
    return clock._fixes


def overlap(a: CameraClock, b: CameraClock) -> tuple[float, float] | None:
    if a.start_utc is None or b.start_utc is None:
        return None
    lo = max(a.start_utc, b.start_utc)
    hi = min(a.end_utc or lo, b.end_utc or lo)
    return (lo, hi) if hi - lo >= 10.0 else None


def clusters(clocks: list[CameraClock]) -> list[list[CameraClock]]:
    """Groups of recordings whose time ranges overlap (one outing each)."""
    timed = sorted((c for c in clocks if c.start_utc is not None), key=lambda c: c.start_utc)
    groups: list[list[CameraClock]] = []
    group_end = -np.inf
    for clock in timed:
        if groups and clock.start_utc < group_end:
            groups[-1].append(clock)
            group_end = max(group_end, clock.end_utc)
        else:
            groups.append([clock])
            group_end = clock.end_utc
    return groups


def track_offset(other: np.ndarray, reference: np.ndarray) -> float:
    """Seconds to add to *other*'s clock so its GPS track lies on *reference*'s."""
    if len(other) < 40 or len(reference) < 40:
        return 0.0
    return gopro_clock_offset(
        other[:, 0], other[:, 1], other[:, 2], reference[:, 0], reference[:, 1], reference[:, 2]
    )


# --- audio ----------------------------------------------------------------


def _decode_audio(path: Path, start: float, duration: float, rate: int = 4000) -> np.ndarray:
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-ss", f"{max(0.0, start):.3f}", "-i", str(path), "-t", f"{duration:.3f}",
        "-vn", "-ac", "1", "-ar", str(rate), "-f", "s16le", "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(proc.stdout, dtype="<i2").astype(np.float32) / 32768.0


def audio_window(clock: CameraClock, t0: float, duration: float, rate: int = 4000) -> np.ndarray:
    """Mono audio for recording time ``[t0, t0 + duration)``, across chapters."""
    parts: list[np.ndarray] = []
    for chapter in clock.chapters:
        lo = max(t0, chapter.offset)
        hi = min(t0 + duration, chapter.offset + chapter.duration)
        if hi - lo <= 0.05:
            continue
        parts.append(_decode_audio(chapter.path, lo - chapter.offset, hi - lo, rate))
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)


def envelope(samples: np.ndarray, rate: int = 4000) -> np.ndarray:
    """Loudness changes at ``ENV_RATE`` Hz: log RMS minus its 1 s running mean."""
    hop = rate // ENV_RATE
    n = len(samples) // hop
    if n < ENV_RATE * 4:
        return np.zeros(0)
    frames = samples[: n * hop].reshape(n, hop)
    level = np.log(np.sqrt(np.mean(frames * frames, axis=1)) + 1e-4)
    kernel = np.ones(ENV_RATE) / ENV_RATE
    trend = np.convolve(level, kernel, mode="same")
    return level - trend


def best_lag(reference: np.ndarray, other: np.ndarray, max_lag_s: float = AUDIO_SEARCH_S) -> tuple[float, float, float]:
    """Lag L (s) maximising corr(reference(t + L), other(t)).

    Returns ``(lag_s, peak, runner_up)`` where the runner-up is the best
    correlation at least 0.15 s away from the peak.
    """
    max_lag = int(round(max_lag_s * ENV_RATE))
    n = min(len(reference), len(other))
    if n <= 2 * max_lag + ENV_RATE * 4:
        return 0.0, 0.0, 0.0
    core = other[max_lag : n - max_lag]
    core = (core - core.mean()) / (core.std() + 1e-9)
    scores = []
    for lag in range(-max_lag, max_lag + 1):
        ref = reference[max_lag + lag : n - max_lag + lag]
        ref = (ref - ref.mean()) / (ref.std() + 1e-9)
        scores.append(float(np.mean(ref * core)))
    arr = np.asarray(scores)
    i = int(np.argmax(arr))
    away = int(round(0.15 * ENV_RATE))
    mask = np.ones(len(arr), dtype=bool)
    mask[max(0, i - away) : i + away + 1] = False
    runner = float(arr[mask].max()) if mask.any() else 0.0
    return (i - max_lag) / ENV_RATE, float(arr[i]), runner


def _window_lag(
    reference: CameraClock, other: CameraClock, u0: float, length: float, search_s: float
) -> tuple[float, float, float]:
    """``best_lag`` of the two cameras' envelopes over day time ``[u0, u0 + length)``."""
    ref_env = envelope(audio_window(reference, u0 - search_s - reference.start_utc, length + 2 * search_s))
    oth_env = envelope(audio_window(other, u0 - search_s - other.start_utc, length + 2 * search_s))
    return best_lag(ref_env, oth_env, search_s)


def agreed_lag(windows: list[tuple[float, float, float]]) -> float | None:
    """The shift most clear windows (``(lag, peak, runner_up)``) agree on, or None."""
    clear = [
        lag for lag, peak, runner in windows
        if peak >= AUDIO_WIDE_MIN_PEAK and peak >= AUDIO_WIDE_MIN_MARGIN * max(runner, 1e-6)
    ]
    if len(clear) < AUDIO_WIDE_MIN_AGREE:
        return None
    median = float(np.median(clear))
    agree = [lag for lag in clear if abs(lag - median) <= AUDIO_WIDE_AGREE_S]
    if len(agree) < AUDIO_WIDE_MIN_AGREE or len(agree) < AUDIO_WIDE_AGREE_SHARE * len(clear):
        return None
    return float(np.median(agree))


def wide_audio_offset(reference: CameraClock, other: CameraClock) -> float | None:
    """``audio_offset`` searched ``AUDIO_WIDE_S`` either side, over several
    windows across the overlap; None unless most clear windows agree."""
    span = overlap(reference, other)
    if span is None:
        return None
    lo, hi = span[0] + AUDIO_WIDE_S, span[1] - AUDIO_WIDE_S - AUDIO_WIDE_SPAN_S
    if hi < lo:
        return None
    count = min(AUDIO_WIDE_WINDOWS, int((hi - lo) // AUDIO_WIDE_STEP_S) + 1)
    starts = np.linspace(lo, hi, count) if count > 1 else np.array([lo])
    windows = [_window_lag(reference, other, float(u0), AUDIO_WIDE_SPAN_S, AUDIO_WIDE_S) for u0 in starts]
    return agreed_lag(windows)


def audio_offset(reference: CameraClock, other: CameraClock) -> float | None:
    """Correction (s) to add to *other*'s start from engine sound, or None."""
    span = overlap(reference, other)
    if span is None:
        return None
    lo, hi = span
    length = min(AUDIO_SPAN_S, hi - lo - 2 * AUDIO_SEARCH_S)
    if length >= 20.0:
        mid = 0.5 * (lo + hi)
        lag, peak, runner = _window_lag(reference, other, mid - 0.5 * length, length, AUDIO_SEARCH_S)
        # A peak on the edge of the search is a shift further out: search wider.
        at_edge = abs(lag) >= AUDIO_SEARCH_S - 0.5 / ENV_RATE
        if not at_edge and peak >= AUDIO_MIN_PEAK and peak >= AUDIO_MIN_MARGIN * max(runner, 1e-6):
            return lag
    return wide_audio_offset(reference, other)


# --- day alignment --------------------------------------------------------


def align(
    clocks: list[CameraClock],
    racebox_offset=None,
    use_audio: bool = True,
    overrides: dict[str, dict] | None = None,
) -> None:
    """Refine ``start_utc`` of every clock in place.

    *racebox_offset(clock) -> float | None* lays one camera on the RaceBox
    log (absolute time); without it cameras are aligned to each other only.
    *overrides*: recording id -> a start set by hand (``ScanDB.sync_overrides``),
    used instead of all of that (``apply_overrides``).
    """
    manual = {rid for rid in (overrides or {}) if any(c.recording_id == rid for c in clocks)}
    if manual:
        # Placed by hand: neither aligned nor anyone's reference.
        _align([c for c in clocks if c.recording_id not in manual], racebox_offset, use_audio)
        apply_overrides(clocks, overrides)
    else:
        _align(clocks, racebox_offset, use_audio)


def apply_overrides(clocks: list[CameraClock], overrides: dict[str, dict] | None) -> None:
    """Set the hand-placed starts: absolute ones first, then those relative
    to another camera (which may itself be hand-placed); ``source`` "manual"."""
    by_id = {c.recording_id: c for c in clocks}
    overrides = overrides or {}
    relative = []
    for rid, o in overrides.items():
        clock = by_id.get(rid)
        if clock is None:
            continue
        other = by_id.get(o.get("relative_to") or "")
        if other is not None and other is not clock and o.get("relative_s") is not None:
            relative.append((clock, other, float(o["relative_s"])))
        else:
            clock.start_utc = float(o["start_utc"])
            clock.source = "manual"
    # In the order they lean on each other: A kept to B, B to C places B first.
    while relative:
        waiting = {clock.recording_id for clock, _other, _rel in relative}
        ready = [r for r in relative if r[1].recording_id not in waiting]
        if not ready:  # a loop (A to B, B to A): the starts they were saved with
            for clock, _other, _rel in relative:
                clock.start_utc = float(overrides[clock.recording_id]["start_utc"])
                clock.source = "manual"
            break
        for clock, other, rel in ready:
            if other.start_utc is None:
                clock.start_utc = float(overrides[clock.recording_id]["start_utc"])
            else:
                clock.start_utc = other.start_utc + rel
            clock.source = "manual"
            print(f"  sync {clock.recording_id}: set by hand ({rel:+.2f} s from {other.recording_id})")
        relative = [r for r in relative if r not in ready]


def _align(clocks: list[CameraClock], racebox_offset, use_audio: bool) -> None:
    rb: dict[str, float] = {}
    timed = [clock for clock in clocks if clock.start_utc is not None]
    if racebox_offset is not None:

        def _rb(clock: CameraClock) -> float | None:
            try:
                return racebox_offset(clock)
            except Exception as exc:
                print(f"  sync {clock.recording_id}: racebox failed ({exc})")
                return None

        for clock, offset in zip(timed, parallel(_rb, timed)):
            if offset:
                rb[clock.recording_id] = offset
    # Every camera's GPS track is read below; read them all at once first.
    parallel(camera_fixes, timed)

    for group in clusters(clocks):
        if len(group) == 1:
            clock = group[0]
            if clock.recording_id in rb:
                clock.start_utc += rb[clock.recording_id]
                clock.source = "racebox"
            continue
        # Reference: a RaceBox-aligned camera, else the one with most GPS.
        reference = max(
            group,
            key=lambda c: (c.recording_id in rb, len(camera_fixes(c)), c.duration),
        )
        ref_shift = rb.get(reference.recording_id, 0.0)
        ref_fixes = camera_fixes(reference).copy()
        if len(ref_fixes):
            ref_fixes[:, 0] += ref_shift
        if ref_shift:
            reference.start_utc += ref_shift
            reference.source = "racebox"

        def _place(clock: CameraClock) -> None:
            # Each worker moves only its own clock; the reference stays put.
            if clock.recording_id in rb:
                clock.start_utc += rb[clock.recording_id]
                clock.source = "racebox"
            else:
                shift = track_offset(camera_fixes(clock), ref_fixes)
                if shift:
                    clock.start_utc += shift
                    clock.source = "track"
            if use_audio:
                lag = audio_offset(reference, clock)
                if lag is not None:
                    clock.start_utc += lag
                    clock.source += "+audio"

        others = [clock for clock in group if clock is not reference]
        parallel(_place, others)
        for clock in others:
            print(
                f"  sync {clock.recording_id} -> {reference.recording_id}: {clock.source}"
            )
