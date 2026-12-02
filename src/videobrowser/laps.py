"""Where on the lap the bike is, from the picture alone (no GPS).

A lap is the same few kilometres of track seen again and again, so the
picture vectors of one recording (``pictures.py``, one a second) repeat with
the lap time. Three steps turn that into laps:

1. **Lap period** (``lap_period``): how far apart, in seconds, the
   recording's on-track pictures look most alike again. The similarity of
   pictures ``lag`` seconds apart, less its slow trend, peaks at the lap
   time (about 78 s at Knutstorp, 130 s at Anderstorp).
2. **Reference lap** (``reference_lap``): the one stretch of a lap's length
   that the next lap repeats best.
3. **Phase** (``track_phase``): every on-track second is matched to a place
   on the reference lap by a cyclic dynamic-time-warping pass (Viterbi over
   the place, moving forward one place a second give or take). A lap ends
   where the place wraps around; the time is interpolated between seconds.

Places are 0..1 along the lap from wherever the reference lap starts. A
track's laps from other recordings and days are put on one scale by turning
each reference lap to line up with an anchored one (``reference_match``,
``spread_anchor``); a GPS lap, where there is one, sets where the finish
line is on that scale.

Vectors are centred on their recording before they are compared: what every
second of a recording shares (weather, light, the camera's mount) drops out,
what tells one corner from the next stays.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

import numpy as np

# On track: the picture says so (``look_track``, averaged over this many
# seconds) by at least ON_TRACK.
ON_TRACK = 0.5
ON_TRACK_SMOOTH_S = 15
# Standing still (grid, pit lane, a red flag): a picture this alike to the
# next one (raw cosine, averaged over STILL_SMOOTH_S seconds). Riding, two
# pictures a second apart are 0.85-0.95 alike; parked, 0.98 and up.
STILL_SIM = 0.97
STILL_SMOOTH_S = 9
# Lap times searched for (s). Shorter is a kart track or a lap of a
# paddock; longer than this is not met at the tracks ridden.
MIN_LAP_S = 50
MAX_LAP_S = 200
# The similarity curve's slow trend is its running median over this many
# seconds of lag.
TREND_S = 51
# A lap period needs its peak this far above the trend.
MIN_PROMINENCE = 0.05
# Half the found lag counts as the lap when its own peak is at least this
# share of the found one (the found one was two laps).
HARMONIC_SHARE = 0.6
# At least this many pairs of on-track seconds at a lag to judge it.
MIN_PAIRS = 60
# A stint of riding: on-track seconds with gaps of at most STINT_GAP_S, at
# least STINT_MIN_LAPS laps long.
STINT_GAP_S = 10
STINT_MIN_LAPS = 1.3
# Cyclic DTW: moving ``step`` places in one second costs nothing for step 1,
# these for standing still (slower than the reference) and skipping one
# (faster). Differences in pace of 10-20 % are met within a lap.
STAY_COST = 0.08
SKIP_COST = 0.08
# A lap's start or end is fitted through the seconds within this many
# places of it.
FIT_PLACES = 8
# A lap this close (s) to either end of its stint is not counted: on
# 2026-06-06 the last lap of one recording came out 2-3 s quicker than all
# the others and than RaceBox's best.
EDGE_S = 10.0
# Most places skipped in one second (the reference may be slower).
MAX_STEP = 2


@dataclass
class Lap:
    """One lap, on the recording's time (s)."""

    start: float
    end: float
    # How well the lap's pictures follow the reference lap (mean cosine of
    # matched seconds, centred vectors): low on a lap through the pits.
    match: float
    # Seconds from the lap's start to each of *marks* (``RecordingLaps.laps``).
    splits: list[float | None] = field(default_factory=list)
    # Starts or ends within ``EDGE_S`` of its stint's ends, where the place
    # has the pictures of one side only to go by.
    edge: bool = False

    @property
    def time(self) -> float:
        return self.end - self.start


@dataclass
class Stint:
    """A stretch of riding: per second its time, its unwrapped place on the
    reference lap (one lap adds ``period``) and how alike the match is."""

    t: np.ndarray
    phase: np.ndarray
    match: np.ndarray


@dataclass
class RecordingLaps:
    recording_id: str
    period: int | None
    prominence: float
    stints: list[Stint] = field(default_factory=list)
    reference: np.ndarray | None = None
    reference_start: float | None = None

    def laps(self, offset: float = 0.0, marks: list[float] | None = None) -> list[Lap]:
        """Laps that start and end where the place is *offset* (0..1 of a
        lap from the reference lap's start), each with the time to every
        place in *marks* (0..1 from the lap's start)."""
        if not self.period:
            return []
        out: list[Lap] = []
        for st in self.stints:
            out.extend(laps_from_phase(st.t, st.phase, st.match, self.period, offset * self.period, marks))
        return out

    def place_at(self, t: float) -> float | None:
        """Place (0..1 of a lap from the reference lap's start) at *t*, None
        off the stints."""
        for st in self.stints:
            if len(st.t) and st.t[0] <= t <= st.t[-1]:
                return float(np.interp(t, st.t, st.phase) % self.period / self.period)
        return None


def unpack_rows(rows) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(t, vectors, look_track)`` from ``ScanDB.pictures_between`` rows
    ``(t, vec bytes, looks json)``."""
    t, vecs, track = [], [], []
    for row_t, vec, looks in rows:
        v = np.frombuffer(vec, dtype="<f2").astype(np.float32) if isinstance(vec, (bytes, bytearray, memoryview)) else np.asarray(vec, np.float32)
        lk = json.loads(looks) if isinstance(looks, str) else looks
        t.append(float(row_t))
        vecs.append(v)
        track.append(float(lk.get("look_track", 0.0)))
    if not vecs:
        return np.zeros(0), np.zeros((0, 0), np.float32), np.zeros(0)
    size = max(set(v.shape[0] for v in vecs), key=[v.shape[0] for v in vecs].count)
    keep = [i for i, v in enumerate(vecs) if v.shape[0] == size]
    return np.asarray(t)[keep], np.stack([vecs[i] for i in keep]), np.asarray(track)[keep]


def on_track(look_track: np.ndarray) -> np.ndarray:
    if not len(look_track):
        return np.zeros(0, bool)
    k = min(ON_TRACK_SMOOTH_S, len(look_track))
    return np.convolve(look_track, np.ones(k) / k, mode="same") >= ON_TRACK


def moving(vecs: np.ndarray) -> np.ndarray:
    """Seconds where the picture changes as it does on a moving bike."""
    if len(vecs) < 2:
        return np.zeros(len(vecs), bool)
    adj = np.sum(vecs[1:] * vecs[:-1], axis=1)
    adj = np.r_[adj, adj[-1]]
    k = min(STILL_SMOOTH_S, len(adj))
    return np.convolve(adj, np.ones(k) / k, mode="same") < STILL_SIM


def centred(vecs: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """*vecs* less the mean of the *mask*ed ones, to unit length."""
    base = vecs[mask].mean(axis=0) if mask.any() else vecs.mean(axis=0)
    v = vecs - base
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)


def lag_similarity(vc: np.ndarray, mask: np.ndarray, lags: np.ndarray) -> np.ndarray:
    out = np.full(len(lags), np.nan)
    for i, lag in enumerate(lags):
        if lag >= len(vc):
            continue
        ok = mask[:-lag] & mask[lag:]
        if ok.sum() >= MIN_PAIRS:
            out[i] = float(np.mean(np.sum(vc[:-lag][ok] * vc[lag:][ok], axis=1)))
    return out


def lap_period(vc: np.ndarray, mask: np.ndarray) -> tuple[int | None, float]:
    """The lap time in whole seconds and how far its peak stands above the
    trend; None when no lag stands out by ``MIN_PROMINENCE``."""
    lags = np.arange(5, 2 * MAX_LAP_S + TREND_S)
    sim = lag_similarity(vc, mask, lags)
    half = TREND_S // 2
    trend = np.array([np.nanmedian(sim[max(0, i - half) : i + half + 1]) if np.isfinite(sim[max(0, i - half) : i + half + 1]).any() else np.nan for i in range(len(sim))])
    lift = sim - trend
    search = (lags >= MIN_LAP_S) & (lags <= MAX_LAP_S) & np.isfinite(lift)
    if not search.any():
        return None, 0.0
    i = int(np.nanargmax(np.where(search, lift, -np.inf)))
    best, prom = int(lags[i]), float(lift[i])
    # Two laps can stand out more than one (a slow lap in between): take
    # the half when it stands out nearly as much.
    j = int(np.searchsorted(lags, best // 2))
    lo, hi = max(0, j - 3), min(len(lags), j + 4)
    if best // 2 >= MIN_LAP_S and np.isfinite(lift[lo:hi]).any():
        k = lo + int(np.nanargmax(lift[lo:hi]))
        if lift[k] >= HARMONIC_SHARE * prom:
            best, prom = int(lags[k]), float(lift[k])
    if prom < MIN_PROMINENCE:
        return None, prom
    return best, prom


def stints(mask: np.ndarray, period: int) -> list[tuple[int, int]]:
    """``[start, end)`` index runs of *mask* joined over short gaps, at
    least ``STINT_MIN_LAPS`` laps long."""
    idx = np.flatnonzero(mask)
    if not len(idx):
        return []
    runs = []
    start = prev = int(idx[0])
    for i in idx[1:]:
        if i - prev > STINT_GAP_S:
            runs.append((start, prev + 1))
            start = int(i)
        prev = int(i)
    runs.append((start, prev + 1))
    return [(a, b) for a, b in runs if b - a >= STINT_MIN_LAPS * period]


def reference_lap(vc: np.ndarray, runs: list[tuple[int, int]], period: int) -> int | None:
    """Index of the reference lap's first second: the lap-long stretch
    inside a stint that the next lap repeats best."""
    best, best_score = None, -np.inf
    for a, b in runs:
        for s in range(a, b - 2 * period + 1):
            score = float(np.mean(np.sum(vc[s : s + period] * vc[s + period : s + 2 * period], axis=1)))
            if score > best_score:
                best, best_score = s, score
        if best is None and b - a >= period:
            best, best_score = a, -1.0
    return best


def track_phase(x: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Place on the cyclic reference *ref* (P, d) for each row of *x*
    (n, d), unwrapped (one lap adds P), and the cosine of each match.

    Viterbi over the place: a second moves 1 place for free, 0 or up to
    ``MAX_STEP`` for a small cost; the first second may start anywhere."""
    n, p = len(x), len(ref)
    sim = x @ ref.T
    cost = 1.0 - sim
    d = cost[0].copy()
    back = np.zeros((n, p), dtype=np.int8)
    places = np.arange(p)
    for i in range(1, n):
        options = [np.roll(d, 1), d + STAY_COST] + [np.roll(d, s) + SKIP_COST * (s - 1) for s in range(2, MAX_STEP + 1)]
        steps = [1, 0] + list(range(2, MAX_STEP + 1))
        stack = np.stack(options)
        k = np.argmin(stack, axis=0)
        d = stack[k, places] + cost[i]
        back[i] = np.asarray(steps, dtype=np.int8)[k]
    j = int(np.argmin(d))
    path = np.zeros(n, dtype=np.int64)
    path[-1] = j
    for i in range(n - 1, 0, -1):
        j = (j - int(back[i, j])) % p
        path[i - 1] = j
    # Unwrap: count laps where the place steps back across 0.
    steps = np.diff(path) % p
    unwrapped = np.r_[path[0], path[0] + np.cumsum(steps)].astype(np.float64)
    return unwrapped, sim[np.arange(n), path]


def _crossing(t: np.ndarray, phase: np.ndarray, target: float) -> tuple[float, int] | None:
    """Time *phase* passes *target* (places), between seconds, and the
    index after it; None when it does not within *t*."""
    i = int(np.searchsorted(phase, target, side="left"))
    if i == 0:
        return (float(t[0]), 0) if len(phase) and phase[0] == target else None
    if i >= len(phase):
        return None
    p0, p1 = phase[i - 1], phase[i]
    f = (target - p0) / (p1 - p0) if p1 > p0 else 0.0
    at = float(t[i - 1] + f * (t[i] - t[i - 1]))
    # The place moves in whole steps a second; a straight line through the
    # seconds around the mark finds it between them.
    near = np.abs(phase - target) <= FIT_PLACES
    if near.sum() >= 4 and np.ptp(phase[near]) > 0:
        slope, icept = np.polyfit(phase[near], t[near], 1)
        fitted = float(slope * target + icept)
        if abs(fitted - at) <= FIT_PLACES / 2:
            at = fitted
    return at, i


def laps_from_phase(
    t: np.ndarray,
    phase: np.ndarray,
    match: np.ndarray,
    period: int,
    offset: float = 0.0,
    marks: list[float] | None = None,
) -> list[Lap]:
    """Laps between the times *phase* (unwrapped places) passes each whole
    lap plus *offset* places. *marks*: places (0..1 of a lap past the
    start) to time within each lap."""
    if len(phase) < 2:
        return []
    found = []
    for k in range(math.ceil((phase[0] - offset) / period), math.floor((phase[-1] - offset) / period) + 1):
        hit = _crossing(t, phase, k * period + offset)
        if hit is not None:
            found.append((k, hit))
    laps = []
    for (k, (a, ia)), (k2, (b, ib)) in zip(found, found[1:]):
        if k2 != k + 1:
            continue
        splits = []
        for m in marks or []:
            hit = _crossing(t, phase, (k + m) * period + offset)
            splits.append(None if hit is None else round(hit[0] - a, 2))
        edge = a - float(t[0]) < EDGE_S or float(t[-1]) - b < EDGE_S
        laps.append(Lap(a, b, float(np.mean(match[ia : ib + 1])) if ib >= ia else 0.0, splits, edge))
    return laps


def recording_laps(recording_id: str, rows) -> RecordingLaps:
    """Places along the lap for one recording from its pictures rows."""
    t, vecs, track = unpack_rows(rows)
    if len(t) < 2 * MIN_LAP_S:
        return RecordingLaps(recording_id, None, 0.0)
    mask = on_track(track) & moving(vecs)
    vc = centred(vecs, mask)
    period, prom = lap_period(vc, mask)
    out = RecordingLaps(recording_id, period, prom)
    if period is None:
        return out
    runs = stints(mask, period)
    s = reference_lap(vc, runs, period)
    if s is None:
        return out
    ref = vc[s : s + period]
    out.reference = ref
    out.reference_start = float(t[s])
    for a, b in runs:
        phase, match = track_phase(vc[a:b], ref)
        out.stints.append(Stint(t[a:b], phase, match))
    return out


# --- one scale per track --------------------------------------------------

# Reference laps are compared at this many places.
MATCH_PLACES = 96
# Two recordings' reference laps line up (the shift between them can be
# trusted) from this match score: on the GPS laps of 2025-2026 at Knutstorp,
# 0.7 s median and 5.9 s worst error from 0.15 up.
ANCHOR_MIN_SCORE = 0.15
# Days are the same track when their lap times agree within this share and
# their recordings' reference laps match: the best few pairs score at least
# LINK_SIM on average, or the other day is the best match by that score
# (from MIN_LINK up). At Knutstorp vs Anderstorp, same-track days scored
# 0.14-0.48, different-track ones 0.08-0.24; lap times 76-87 s vs 126-141 s.
PERIOD_TOLERANCE = 0.15
LINK_SIM = 0.25
MIN_LINK = 0.12
DAY_TOP_PAIRS = 5


def _resampled(ref: np.ndarray, n: int = MATCH_PLACES) -> np.ndarray:
    p = len(ref)
    at = np.arange(n) * p / n
    i0 = np.floor(at).astype(int)
    f = (at - i0)[:, None]
    out = ref[i0] * (1 - f) + ref[(i0 + 1) % p] * f
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


def reference_match(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """How alike two reference laps are when turned to line up best, and
    the turn: place x on *a* is place x + shift on *b* (0..1)."""
    ra, rb = _resampled(a), _resampled(b)
    sim = ra @ rb.T
    n = len(ra)
    idx = np.arange(n)
    scores = [float(np.mean(sim[idx, (idx + k) % n])) for k in range(n)]
    k = int(np.argmax(scores))
    return scores[k], k / n


def _periods_agree(a: float, b: float) -> bool:
    return abs(a - b) <= PERIOD_TOLERANCE * min(a, b)


def group_days(
    recs: dict[str, RecordingLaps],
    day_of: dict[str, str],
    venues: dict[str, str] | None = None,
    scores: dict[tuple[str, str], tuple[float, float]] | None = None,
) -> dict[str, str]:
    """Track name per day. *recs*: recordings with a reference lap;
    *day_of*: their day; *venues*: RaceBox venue per day where known (two
    days with different venues are never one track); *scores*:
    ``reference_match`` per recording pair (filled in when missing)."""
    venues = venues or {}
    scores = scores if scores is not None else {}
    by_day: dict[str, list[str]] = {}
    for rid in recs:
        by_day.setdefault(day_of[rid], []).append(rid)
    days = sorted(by_day)
    period = {d: float(np.median([recs[r].period for r in by_day[d]])) for d in days}

    def pair(a: str, b: str) -> tuple[float, float]:
        if (a, b) not in scores:
            scores[(a, b)] = reference_match(recs[a].reference, recs[b].reference)
        return scores[(a, b)]

    day_score: dict[tuple[str, str], float] = {}
    for i, a in enumerate(days):
        for b in days[i + 1 :]:
            top = sorted((pair(x, y)[0] for x in by_day[a] for y in by_day[b]), reverse=True)[:DAY_TOP_PAIRS]
            day_score[(a, b)] = day_score[(b, a)] = float(np.mean(top)) if top else 0.0
    best = {d: max((day_score[(d, o)] for o in days if o != d), default=0.0) for d in days}
    parent = {d: d for d in days}

    def root(d: str) -> str:
        while parent[d] != d:
            parent[d] = parent[parent[d]]
            d = parent[d]
        return d

    links = sorted(((day_score[(a, b)], a, b) for i, a in enumerate(days) for b in days[i + 1 :]), reverse=True)
    for score, a, b in links:
        if not _periods_agree(period[a], period[b]) or score < MIN_LINK:
            continue
        if score < LINK_SIM and score < best[a] and score < best[b]:
            continue
        ra, rb = root(a), root(b)
        if ra == rb:
            continue
        va = {venues[d] for d in days if root(d) == ra and d in venues}
        vb = {venues[d] for d in days if root(d) == rb and d in venues}
        if va and vb and va != vb:
            continue
        parent[rb] = ra
    groups: dict[str, list[str]] = {}
    for d in days:
        groups.setdefault(root(d), []).append(d)
    names: dict[str, str] = {}
    unnamed = 0
    for members in sorted(groups.values()):
        known = [venues[d] for d in members if d in venues]
        if known:
            name = max(set(known), key=known.count)
        else:
            unnamed += 1
            name = f"track {unnamed}"
        for d in members:
            names[d] = name
    return names


def spread_anchor(
    recs: dict[str, RecordingLaps],
    anchors: dict[str, float],
    scores: dict[tuple[str, str], tuple[float, float]],
) -> dict[str, tuple[float, str]]:
    """Place of the track's mark (finish line, or the first reference
    lap's start) on every recording that lines up with an anchored one,
    over the chain whose weakest match is strongest. Returns
    ``{rid: (place, rid it came from)}``."""
    out = {rid: (place % 1.0, rid) for rid, place in anchors.items()}
    strength = {rid: 1.0 for rid in anchors}
    todo = set(recs) - set(anchors)
    while todo:
        best = None
        for rid in sorted(todo):
            for src in out:
                if (src, rid) not in scores:
                    scores[(src, rid)] = reference_match(recs[src].reference, recs[rid].reference)
                score, shift = scores[(src, rid)]
                w = min(score, strength[src])
                if w >= ANCHOR_MIN_SCORE and (best is None or w > best[0]):
                    best = (w, rid, src, shift)
        if best is None:
            break
        w, rid, src, shift = best
        out[rid] = ((out[src][0] + shift) % 1.0, out[src][1])
        strength[rid] = w
        todo.discard(rid)
    return out


# --- GPS where there is some ---------------------------------------------

# GPS samples kept per second (``lap_gps``).
GPS_HZ = 5
# A corner: the GPS heading turns at least this fast (deg/s) on average
# over the track's GPS laps, the most within CORNER_GAP of a lap either side
# and this much more than the least there. At Knutstorp this finds the same
# 7 corners for gaps of 0.04-0.06 and prominences of 6-10 deg/s; a lower
# bar splits the long corners in two.
CORNER_DEG_S = 18.0
CORNER_GAP = 0.04
CORNER_PROMINENCE = 8.0
CORNER_BINS = 200


def read_gps(chapters: list[dict]) -> list[list[float]] | None:
    """``[[t, lat, lon], ...]`` on recording time from the chapters' GoPro
    GPS, ``GPS_HZ`` a second; empty without GPS, ``None`` when a chapter
    could not be read (so the caller can try again later)."""
    from pathlib import Path

    from videobrowser.probe import probe
    from videobrowser.telemetry import extract_gpmd_bytes, gps_fixes, gps_start_utc

    rows: list[list[float]] = []
    for ch in chapters:
        path = Path(ch["path"])
        try:
            info = probe(path)
            if info.gpmd_index is None:
                continue
            blob = extract_gpmd_bytes(path, info.gpmd_index)
        except Exception:
            return None
        if not blob:
            continue
        fixes = gps_fixes(blob)
        start = gps_start_utc(blob, info.duration)
        if not len(fixes) or start is None:
            continue
        last = -1e9
        for utc, lat, lon in fixes:
            t = float(ch["offset"]) + float(utc) - start
            if t - last >= 1.0 / GPS_HZ - 1e-6:
                rows.append([round(t, 3), float(lat), float(lon)])
                last = t
    return rows


def start_lines(sessions_dir) -> dict[str, tuple[str, tuple[float, float, float, float] | None]]:
    """Per day (``YYYY-MM-DD``): the RaceBox venue and its start/finish
    line in degrees (lat1, lon1, lat2, lon2; east positive), from the
    ``.vbo`` sessions."""
    import re
    from pathlib import Path

    from videobrowser.racebox.vbo_parser import parse_vbo

    out: dict[str, tuple[str, tuple[float, float, float, float] | None]] = {}
    folder = Path(sessions_dir) if sessions_dir else None
    if folder is None or not folder.is_dir():
        return out
    for vbo in sorted(folder.glob("*.vbo")):
        try:
            session = parse_vbo(str(vbo))
        except Exception:
            continue
        # The file name has the local date the footage is filed under.
        m = re.search(r"(\d\d)-(\d\d)-(\d{4})", vbo.name)
        day = f"{m.group(3)}-{m.group(2)}-{m.group(1)}" if m else session.session_start_utc.date().isoformat()
        venue = (session.track_name or "").strip()
        if not venue or venue.lower() in ("no track", "unknown track"):
            continue
        line = session.start_line
        # VBO keeps minutes, longitude positive to the west.
        deg = (line[0] / 60.0, -line[1] / 60.0, line[2] / 60.0, -line[3] / 60.0) if line else None
        if day not in out or out[day][1] is None:
            out[day] = (venue, deg)
    return out


def finish_place(rec: RecordingLaps, crossings: list[float]) -> float | None:
    """Place of the finish line on *rec*'s reference lap: the circular mean
    of the places at the GPS crossings."""
    places = [p for p in (rec.place_at(c) for c in crossings) if p is not None]
    if not places:
        return None
    return float(np.angle(np.mean(np.exp(2j * np.pi * np.asarray(places)))) / (2 * np.pi) % 1.0)


def turn_profile(rec: RecordingLaps, gps: np.ndarray, mark: float) -> tuple[np.ndarray, np.ndarray]:
    """GPS heading turn rate (deg/s) summed per lap-place bin from *mark*,
    and how many samples went in each."""
    total, count = np.zeros(CORNER_BINS), np.zeros(CORNER_BINS)
    if len(gps) < 10:
        return total, count
    t, lat, lon = gps[:, 0], gps[:, 1], gps[:, 2]
    x = lon * np.cos(np.radians(float(np.median(lat)))) * 111_320.0
    y = lat * 111_320.0
    heading = np.unwrap(np.arctan2(np.gradient(y), np.gradient(x)))
    rate = np.degrees(np.abs(np.gradient(heading) / np.maximum(np.gradient(t), 1e-3)))
    rate = np.convolve(rate, np.ones(GPS_HZ) / GPS_HZ, mode="same")
    for tt, r in zip(t, rate):
        p = rec.place_at(float(tt))
        if p is None or not np.isfinite(r):
            continue
        b = int(((p - mark) % 1.0) * CORNER_BINS) % CORNER_BINS
        total[b] += min(float(r), 90.0)
        count[b] += 1
    return total, count


def corners_from_turns(total: np.ndarray, count: np.ndarray) -> list[float]:
    """Corner apexes (0..1 of a lap from the mark): places where the mean
    turn rate peaks at ``CORNER_DEG_S`` or more, highest within
    ``CORNER_GAP`` either side and ``CORNER_PROMINENCE`` above the lowest
    there."""
    if not count.any():
        return []
    mean = np.where(count > 0, total / np.maximum(count, 1), np.nan)
    ok = np.isfinite(mean)
    n = len(mean)
    filled = np.interp(np.arange(n), np.flatnonzero(ok), mean[ok], period=n)
    k = 5
    smooth = np.convolve(np.r_[filled[-k:], filled, filled[:k]], np.ones(k) / k, mode="same")[k:-k]
    w = max(1, int(round(CORNER_GAP * n)))
    out = []
    for i in range(n):
        around = smooth[(i + np.arange(-w, w + 1)) % n]
        top = np.flatnonzero(around == around.max())
        # On a flat top, its middle place.
        if smooth[i] >= CORNER_DEG_S and top[len(top) // 2] == w and smooth[i] - around.min() >= CORNER_PROMINENCE:
            out.append(round((i + 0.5) / n, 3))
    return out


# --- a whole scan ---------------------------------------------------------

SCHEMA = """
-- GoPro GPS per recording on recording time (JSON [[t, lat, lon], ...],
-- ``laps.read_gps``), [] when it has none: read once, the files are slow.
CREATE TABLE IF NOT EXISTS lap_gps (
    recording_id TEXT PRIMARY KEY,
    samples TEXT NOT NULL
);
-- Per recording with laps: its track, lap time and where the track's mark
-- (the finish line when ``mark`` is "finish") is on it.
CREATE TABLE IF NOT EXISTS lap_recordings (
    recording_id TEXT PRIMARY KEY,
    date_label TEXT NOT NULL,
    track TEXT NOT NULL,
    period REAL NOT NULL,
    mark TEXT NOT NULL,
    mark_place REAL,
    mark_from TEXT
);
CREATE TABLE IF NOT EXISTS laps (
    recording_id TEXT NOT NULL,
    lap INTEGER NOT NULL,
    t_start REAL NOT NULL,
    t_end REAL NOT NULL,
    lap_time REAL NOT NULL,
    match REAL NOT NULL,
    valid INTEGER NOT NULL,
    splits TEXT NOT NULL,
    overtakes INTEGER NOT NULL DEFAULT 0,
    overtaken INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (recording_id, lap)
);
-- Per track: its days and corners (JSON places 0..1 from the mark).
CREATE TABLE IF NOT EXISTS lap_tracks (
    track TEXT PRIMARY KEY,
    days TEXT NOT NULL,
    mark TEXT NOT NULL,
    corners TEXT NOT NULL
);
"""

# A lap counts (best lap, lap table) when it is within this share of the
# recording's median lap: out-laps, in-laps and laps behind a flag are not.
VALID_SHARE = 0.12
# ... and its pictures follow the reference lap at least this well (mean
# cosine): below it the place was guessed through a stretch that matched
# nothing (5 % of the laps within VALID_SHARE on 2024-2026 footage).
MIN_LAP_MATCH = 0.4
# Laps from two cameras on the day's clock are one lap when they start and
# end within this many seconds of each other.
SAME_LAP_S = 6.0
# Two cameras saw the same laps when at least MIN_SAME_LAPS of their laps
# line up with lap times within SAME_LAP_TIME_S each and MAX_MEAN_LAP_DIFF_S
# on average, after moving one clock by at most MAX_CLOCK_SHIFT_S. On
# 2026-08-02 the cockpit and side cameras' RaceBox placement was 30.4 s
# apart while 9 of their laps agreed within 0.4 s.
SAME_LAP_TIME_S = 1.5
MAX_MEAN_LAP_DIFF_S = 0.7
MIN_SAME_LAPS = 3
MAX_CLOCK_SHIFT_S = 120.0
# Sector marks (0..1 of the lap from the mark) when the track has no corners.
SECTORS = (1 / 3, 2 / 3)


@dataclass
class TrackInfo:
    name: str
    days: list[str]
    mark: str  # "finish" or "reference"
    corners: list[float]


@dataclass
class RecordingResult:
    recording_id: str
    day: str
    track: str
    period: int
    mark: str
    mark_place: float | None
    mark_from: str | None
    laps: list[Lap]
    valid: list[bool]
    start_utc: float | None = None
    overtakes: list[int] = field(default_factory=list)
    overtaken: list[int] = field(default_factory=list)


def _valid(laps: list[Lap]) -> list[bool]:
    if not laps:
        return []
    median = float(np.median([lap.time for lap in laps]))
    return [
        abs(lap.time - median) <= VALID_SHARE * median and lap.match >= MIN_LAP_MATCH and not lap.edge for lap in laps
    ]


def _gps_for(db, rid: str, chapters: str, read: bool) -> np.ndarray:
    row = db.conn.execute("SELECT samples FROM lap_gps WHERE recording_id = ?", (rid,)).fetchone()
    if row is not None:
        rows = json.loads(row[0])
    elif read:
        rows = read_gps(json.loads(chapters))
        if rows is None:
            rows = []
        else:
            db.conn.execute(
                "INSERT OR REPLACE INTO lap_gps(recording_id, samples) VALUES (?, ?)", (rid, json.dumps(rows))
            )
            db.conn.commit()
    else:
        rows = []
    return np.asarray(rows, dtype=np.float64).reshape(-1, 3)


def _moments_by_day(db, metas: dict[str, dict], shifts: dict[str, float]) -> dict[str, list]:
    """Overtake and overtaken moments per day, the way the shorts find
    them (``themes.find_moments``), with the cameras' clocks lined up by
    their laps (*shifts*, ``clock_shifts``): the hand-over from the front
    camera to the rear one is a few seconds, the clocks can be 30 apart."""
    from videobrowser.themes import REAR_PROFILES, CamEvent, find_moments

    copies = db.copies()
    events: dict[str, list] = {}
    for row in db.all_events():
        rid = row["recording_id"]
        meta = metas.get(rid)
        if meta is None or meta["start_utc"] is None or rid in copies:
            continue
        facing = meta.get("facing") or ("rear" if meta["profile"] in REAR_PROFILES else "front")
        events.setdefault(meta["date_label"], []).append(
            CamEvent(
                rid, facing, row["type"], float(row["t_start"]), float(row["t_end"]), float(row["score"]),
                float(meta["start_utc"]) + shifts.get(rid, 0.0),
            )
        )
    return {day: [m for m in find_moments(evs) if m.theme in ("overtake", "overtaken")] for day, evs in events.items()}


def count_overtakes(results: list[RecordingResult], moments: dict[str, list], shifts: dict[str, float]) -> None:
    """Fill each result's overtakes and overtaken per lap from *moments*."""
    for res in results:
        res.overtakes = [0] * len(res.laps)
        res.overtaken = [0] * len(res.laps)
        if res.start_utc is None:
            continue
        start = res.start_utc + shifts.get(res.recording_id, 0.0)
        for mom in moments.get(res.day, []):
            at = mom.utc_start - start
            for i, lap in enumerate(res.laps):
                if lap.start <= at < lap.end:
                    if mom.theme == "overtake":
                        res.overtakes[i] += 1
                    else:
                        res.overtaken[i] += 1


def analyse(db, sessions_dir=None, gps: bool = True, log=print) -> tuple[dict[str, TrackInfo], list[RecordingResult]]:
    """Laps of every recording in the scan *db* (``ScanDB``), grouped by
    track, stored in its ``laps`` tables. Always all days: a track's days
    tell each other where its finish line is."""
    from videobrowser.pictures import model_in_use

    db.conn.executescript(SCHEMA)
    model = model_in_use(db.picture_models())
    with_pictures = db.recordings_with_pictures(model)
    copies = db.copies()
    metas = {m["recording_id"]: dict(m) for m in db.recording_metas()}
    todo = [
        m for rid, m in metas.items()
        if rid in with_pictures and rid not in copies and m["date_label"] != "unknown"
    ]
    recs: dict[str, RecordingLaps] = {}
    for m in todo:
        rid = m["recording_id"]
        rows = db.conn.execute("SELECT t, vec, looks FROM pictures WHERE recording_id = ? ORDER BY t", (rid,)).fetchall()
        rec = recording_laps(rid, rows)
        if rec.reference is not None and rec.stints:
            recs[rid] = rec
    log(f"laps: {len(recs)} of {len(todo)} recording(s) go round a lap")
    lines = start_lines(sessions_dir)
    day_of = {rid: metas[rid]["date_label"] for rid in recs}
    venues = {day: venue for day, (venue, _) in lines.items()}
    scores: dict[tuple[str, str], tuple[float, float]] = {}
    track_of_day = group_days(recs, day_of, venues, scores)
    line_of_track: dict[str, tuple] = {}
    for day, (_, line) in sorted(lines.items()):
        if line is not None and day in track_of_day:
            line_of_track.setdefault(track_of_day[day], line)

    from videobrowser.racebox_align import line_crossings

    tracks: dict[str, TrackInfo] = {}
    results: list[RecordingResult] = []
    for track in sorted(set(track_of_day.values())):
        members = {rid: rec for rid, rec in recs.items() if track_of_day[day_of[rid]] == track}
        days = sorted({day_of[rid] for rid in members})
        line = line_of_track.get(track)
        anchors: dict[str, float] = {}
        gps_of: dict[str, np.ndarray] = {}
        if line is not None and gps:
            for rid, rec in members.items():
                g = _gps_for(db, rid, metas[rid]["chapters"], read=True)
                if len(g) < 10:
                    continue
                gps_of[rid] = g
                place = finish_place(rec, line_crossings(g[:, 0], g[:, 1], g[:, 2], line))
                if place is not None:
                    anchors[rid] = place
        mark = "finish" if anchors else "reference"
        if not anchors:
            first = min(members, key=lambda r: (day_of[r], -members[r].prominence))
            anchors = {first: 0.0}
        spread = spread_anchor(members, anchors, scores)
        total, count = np.zeros(CORNER_BINS), np.zeros(CORNER_BINS)
        if mark == "finish":
            for rid, g in gps_of.items():
                if rid in anchors:
                    a, b = turn_profile(members[rid], g, anchors[rid])
                    total += a
                    count += b
        corners = corners_from_turns(total, count)
        marks = corners or list(SECTORS)
        tracks[track] = TrackInfo(track, days, mark, corners)
        log(
            f"laps: {track}: {len(days)} day(s), {len(members)} recording(s), "
            f"{len(spread)} on the {'finish line' if mark == 'finish' else 'shared lap mark'}"
            + (f", {len(corners)} corner(s)" if corners else "")
        )
        for rid, rec in members.items():
            place, src = spread.get(rid, (0.0, None))
            laps = rec.laps(place, marks)
            start = metas[rid]["start_utc"]
            res = RecordingResult(
                rid, day_of[rid], track, int(rec.period), mark if rid in spread else "own",
                place if rid in spread else None, src, laps, _valid(laps),
                None if start is None else float(start),
            )
            results.append(res)
    shifts: dict[str, float] = {}
    for day in sorted({r.day for r in results}):
        shifts.update(clock_shifts([r for r in results if r.day == day]))
    count_overtakes(results, _moments_by_day(db, metas, shifts), shifts)
    _store(db, tracks, results)
    return tracks, results


def _store(db, tracks: dict[str, TrackInfo], results: list[RecordingResult]) -> None:
    """Replace the laps tables (all days are worked out together)."""
    conn = db.conn
    for table in ("laps", "lap_recordings", "lap_tracks"):
        conn.execute(f"DELETE FROM {table}")
    for res in results:
        conn.execute(
            "INSERT OR REPLACE INTO lap_recordings(recording_id, date_label, track, period, mark, mark_place, mark_from) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (res.recording_id, res.day, res.track, res.period, res.mark, res.mark_place, res.mark_from),
        )
        conn.executemany(
            "INSERT INTO laps(recording_id, lap, t_start, t_end, lap_time, match, valid, splits, overtakes, overtaken) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (res.recording_id, i + 1, round(lap.start, 2), round(lap.end, 2), round(lap.time, 2), round(lap.match, 3), int(ok), json.dumps(lap.splits), res.overtakes[i], res.overtaken[i])
                for i, (lap, ok) in enumerate(zip(res.laps, res.valid))
            ],
        )
    for info in tracks.values():
        conn.execute(
            "INSERT OR REPLACE INTO lap_tracks(track, days, mark, corners) VALUES (?, ?, ?, ?)",
            (info.name, json.dumps(info.days), info.mark, json.dumps(info.corners)),
        )
    conn.commit()


@dataclass
class BestLap:
    """The day's fastest lap: the lap time agreed by every camera that
    filmed it (median), and the one that is closest to it."""

    result: RecordingResult
    index: int
    time: float
    cameras: list[tuple[str, int]]

    @property
    def lap(self) -> Lap:
        return self.result.laps[self.index]


def _pair_shift(a: RecordingResult, b: RecordingResult) -> tuple[float, int, float] | None:
    """How far (s) to move *b*'s clock so its counted laps line up with
    *a*'s: lap starts within ``SAME_LAP_S`` and times within
    ``SAME_LAP_TIME_S``. Returns (shift, laps matched, mean time
    difference), None below ``MIN_SAME_LAPS`` matched laps."""
    la = [(a.start_utc + lap.start, lap.time) for lap, ok in zip(a.laps, a.valid) if ok]
    lb = [(b.start_utc + lap.start, lap.time) for lap, ok in zip(b.laps, b.valid) if ok]
    best = None
    for ua, _ in la:
        for ub, _ in lb:
            shift = ua - ub
            if abs(shift) > MAX_CLOCK_SHIFT_S:
                continue
            diffs = []
            for u, t in la:
                near = [(abs(u - (v + shift)), abs(t - w)) for v, w in lb]
                d0, dt = min(near)
                if d0 <= SAME_LAP_S and dt <= SAME_LAP_TIME_S:
                    diffs.append(dt)
            if len(diffs) >= MIN_SAME_LAPS:
                cand = (shift, len(diffs), float(np.mean(diffs)))
                if best is None or (cand[1], -cand[2]) > (best[1], -best[2]):
                    best = cand
    if best is None or best[2] > MAX_MEAN_LAP_DIFF_S:
        return None
    return best


def clock_shifts(results: list[RecordingResult]) -> dict[str, float]:
    """Per recording of one day, seconds to add to its start time so that
    cameras that filmed the same laps agree: their clocks (RaceBox
    placement, the camera's own) are often tens of seconds apart, the lap
    times they see are not. Recordings that share no laps keep 0."""
    timed = [r for r in results if r.start_utc is not None and any(r.valid)]
    shift = {r.recording_id: 0.0 for r in results}
    placed: set[str] = set()
    pairs = []
    for i, a in enumerate(timed):
        for b in timed[i + 1 :]:
            found = _pair_shift(a, b)
            if found is not None:
                pairs.append((found[1], -found[2], a.recording_id, b.recording_id, found[0]))
    for _, _, ra, rb, sh in sorted(pairs, reverse=True):
        if ra in placed and rb in placed:
            continue
        if rb in placed:
            shift[ra] = shift[rb] - sh
        else:
            if ra not in placed:
                placed.add(ra)
            shift[rb] = shift[ra] + sh
        placed.update((ra, rb))
    return shift


def same_laps(results: list[RecordingResult]) -> list[list[tuple[RecordingResult, int]]]:
    """Counted laps of one day grouped by when they were ridden: laps from
    different cameras starting and ending within ``SAME_LAP_S`` on the
    day's clock (``clock_shifts`` applied) are one. A recording without a
    clock is its own group."""
    shift = clock_shifts(results)
    groups: list[tuple[float, float, list[tuple[RecordingResult, int]]]] = []
    alone: list[list[tuple[RecordingResult, int]]] = []
    for res in results:
        for i, (lap, ok) in enumerate(zip(res.laps, res.valid)):
            if not ok:
                continue
            if res.start_utc is None:
                alone.append([(res, i)])
                continue
            u0 = res.start_utc + shift[res.recording_id] + lap.start
            u1 = u0 + lap.time
            for g in groups:
                if abs(g[0] - u0) <= SAME_LAP_S and abs(g[1] - u1) <= SAME_LAP_S and all(r is not res for r, _ in g[2]):
                    g[2].append((res, i))
                    break
            else:
                groups.append((u0, u1, [(res, i)]))
    return [g[2] for g in groups] + alone


def best_laps(results: list[RecordingResult]) -> dict[str, BestLap]:
    """Per day the fastest lap, timed by every camera that filmed it."""
    best: dict[str, BestLap] = {}
    for day in sorted({r.day for r in results}):
        for group in same_laps([r for r in results if r.day == day]):
            times = [res.laps[i].time for res, i in group]
            median = float(np.median(times))
            res, i = min(group, key=lambda m: (abs(m[0].laps[m[1]].time - median), -m[0].laps[m[1]].match))
            if day not in best or median < best[day].time:
                best[day] = BestLap(res, i, median, [(r.recording_id, j) for r, j in group])
    return best


def lap_time_text(seconds: float) -> str:
    m, s = divmod(round(seconds, 1), 60.0)
    return f"{int(m)}:{s:04.1f}"


def report(tracks: dict[str, TrackInfo], results: list[RecordingResult]) -> dict:
    """Everything as plain data (``laps.json``)."""
    best = best_laps(results)
    out: dict = {"tracks": [], "days": []}
    for info in tracks.values():
        out["tracks"].append({"track": info.name, "days": info.days, "mark": info.mark, "corners": info.corners})
    for day in sorted({r.day for r in results}):
        rows = [r for r in results if r.day == day]
        entry: dict = {"day": day, "track": rows[0].track, "recordings": []}
        if day in best:
            b = best[day]
            entry["best_lap"] = {
                "time": round(b.time, 2),
                "recording_id": b.result.recording_id,
                "lap": b.index + 1,
                "t_start": round(b.lap.start, 2),
                "t_end": round(b.lap.end, 2),
                "cameras": [{"recording_id": rid, "lap": j + 1} for rid, j in b.cameras],
            }
        for res in rows:
            entry["recordings"].append(
                {
                    "recording_id": res.recording_id,
                    "lap_period": res.period,
                    "mark": res.mark,
                    "laps": [
                        {
                            "lap": i + 1,
                            "t_start": round(lap.start, 2),
                            "time": round(lap.time, 2),
                            "counted": ok,
                            "match": round(lap.match, 3),
                            "splits": lap.splits,
                            "overtakes": res.overtakes[i],
                            "overtaken": res.overtaken[i],
                        }
                        for i, (lap, ok) in enumerate(zip(res.laps, res.valid))
                    ],
                }
            )
        out["days"].append(entry)
    return out


def cut_best_laps(db, results: list[RecordingResult], dest_dir, log=print) -> list:
    """The day's best lap from every camera that filmed it, as
    ``<dest_dir>/<day>/<lap time>_<recording>.mp4``: the cameras whose own
    laps agree on it, each cut at its own lap marks, and any other camera
    of the day whose clock puts it there."""
    from pathlib import Path

    from videobrowser.clips import export_clip
    from videobrowser.events import ClipWindow
    from videobrowser.exports import recording_from_meta

    metas = {m["recording_id"]: m for m in db.recording_metas()}
    by_id = {r.recording_id: r for r in results}
    copies = db.copies()
    written = []
    for day, best in sorted(best_laps(results).items()):
        cams = [(rid, by_id[rid].laps[j].start, by_id[rid].laps[j].end) for rid, j in best.cameras]
        start = best.result.start_utc
        if start is not None:
            shift = clock_shifts([r for r in results if r.day == day])
            u0 = start + shift[best.result.recording_id] + best.lap.start
            u1 = u0 + best.lap.time
            for rid, meta in metas.items():
                if meta["date_label"] != day or rid in copies or meta["start_utc"] is None or rid in [c[0] for c in cams]:
                    continue
                at = float(meta["start_utc"]) + shift.get(rid, 0.0)
                t0, t1 = u0 - at, u1 - at
                if t0 >= 0 and t1 <= float(meta["duration"]):
                    cams.append((rid, t0, t1))
        for rid, t0, t1 in cams:
            meta = metas[rid]
            name = f"{lap_time_text(best.time).replace(':', 'm')}s_{rid}".replace("/", "_").replace("\\", "_")
            dest = Path(dest_dir) / day / f"{name}.mp4"
            try:
                export_clip(recording_from_meta(meta), ClipWindow(t0, t1, rid, ["best_lap"], 0.0, []), dest, int(meta["rotation"]))
            except Exception as exc:
                log(f"laps: {day} best lap from {rid} not cut ({exc})")
                continue
            written.append(dest)
            log(f"laps: {day} best lap {lap_time_text(best.time)} from {rid} -> {dest}")
    return written
