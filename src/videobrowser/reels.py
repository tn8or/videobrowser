"""Finished shorts of the best clips, one series per theme.

``videobrowser reels -o OUT --threshold 50`` takes every moment ``shorts``
and ``verticals`` already cut whose score is at least the threshold, sorts
them by theme and joins them, best first, into 1080x1920 .mp4 files in
``OUT/reels/over-50/``. Nothing is cut from the GoPro files again, so a new
threshold is a matter of a minute or so.

The score (``clip_score``) is the mean of the learned score (``learn.py``)
and Claude's (``judge.py``), or the one there is. A down vote leaves the
moment out whatever the threshold; an up vote lifts the score into the upper
half, so at 50 everything you voted up is in, and a "great" is always in.

The theme is what Claude saw (its ``kind``), else the one the detector gave
the moment. A theme with a single clip goes into "blandet". "bedste" is one
short with the best clip of each theme in turn; its clips are also in their
own theme's shorts.

Every short has a caption (``captions.py``), with ``--claude`` one that Claude
writes from the clips (``writer.py``), along with ``<short>.md`` to post. ``--clip`` makes one short of
clips picked by hand instead, in ``OUT/reels/udvalgt/``.
"""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass, field, replace
from pathlib import Path

from videobrowser.captions import GRADES, PUNCH_AT, Text, draw, text_for
from videobrowser.cuts import Over, Piece, media_info, render_short
from videobrowser.ratings import BAD_PICTURE, PADDOCK, UPSIDE_DOWN, WRONG_CAMERA, RatingsDB

DEFAULT_THRESHOLD = 50.0
DEFAULT_SECONDS = 50.0
DEFAULT_PER_THEME = 3
# Whole scan clips run up to 40 s; a short needs several clips.
DEFAULT_CLIP_SECONDS = 10.0
# A series' later shorts must be at least this full; leftovers are dropped.
MIN_FILL = 0.5
BEST = "bedste"
MIXED = "blandet"
PICKED = "udvalgt"
# Claude's kinds and the detector's themes -> the short's name.
THEMES = {
    "overtaking": "overhalinger", "being_overtaken": "overhalinger",
    "following_close": "taet-paa", "group_battle": "grupper",
    "cornering_lean": "kurver", "kerb_action": "kurver",
    "slide_or_wobble": "styrt-og-skred", "crash_or_off_track": "styrt-og-skred",
}
DETECTED = {
    "overtake": "overhalinger", "overtaken": "overhalinger", "catching_up": "taet-paa", "duel": "taet-paa",
    "kneepuck": "kurver", "corner": "kurver", "crash": "styrt-og-skred", "off_track": "styrt-og-skred",
    "own_off_track": "styrt-og-skred",
}
NAMES = tuple(dict.fromkeys([*THEMES.values(), MIXED]))
UNUSABLE = frozenset({PADDOCK, WRONG_CAMERA, BAD_PICTURE, UPSIDE_DOWN})
# HDR pictures would come out washed out next to the others.
HDR = frozenset({"arib-std-b67", "smpte2084"})
KINDS = ("short", "vertical")  # 9:16 files


@dataclass
class ReelClip:
    key: str
    day: str
    utc_start: float
    theme: str
    score: float  # 0..1
    piece: Piece


@dataclass
class Reel:
    name: str
    clips: list[ReelClip]
    text: Text = field(default_factory=Text)

    @property
    def duration(self) -> float:
        return sum(c.piece.duration for c in self.clips)


def clip_score(m: dict) -> float | None:
    """0..1 for a moment of ``rate.list_moments`` (see the module
    docstring); None when it is out or nothing has scored it."""
    if m["vote"] < 0 or UNUSABLE & set(m["tags"]):
        return None
    if m["vote"] > 0 and "great" in m["tags"]:
        return 1.0
    judged = (m.get("judge") or {}).get("score")
    parts = [float(m["model_score"])] if m["model_score"] is not None else []
    if judged is not None:
        parts.append(judged / 10.0)
    score = sum(parts) / len(parts) if parts else None
    if m["vote"] > 0:
        return 0.5 + (0.5 if score is None else score) / 2
    return score


def theme_of(m: dict) -> str:
    kind = (m.get("judge") or {}).get("kind")
    return THEMES.get(kind) or DETECTED.get(m["theme"]) or MIXED


def _piece(m: dict, f: dict, path: Path, max_seconds: float, file_seconds: float) -> Piece:
    """The moment's part of its file. A short's piece can be a whole scan
    clip with the moment inside it (*start* is the file's first frame on the
    day's clock). A moment longer than *max_seconds* gives its middle. A
    later sync can have moved the moment a second or three since the file
    was cut, so the part is kept inside the file's *file_seconds*."""
    length = m["t_end"] - m["t_start"]
    at = max(0.0, m["utc_start"] - f["start"]) if f["start"] is not None else 0.0
    used = min(length, max_seconds, file_seconds)
    start = at + (length - used) / 2
    return Piece(path, max(0.0, min(start, file_seconds - used)), used)


def candidates(
    db: RatingsDB, under: Path | None = None, days: list[str] | None = None,
    clip_seconds: float = DEFAULT_CLIP_SECONDS,
) -> list[ReelClip]:
    """Every scored moment with a 9:16 file, best first, the same footage
    once (``rate.group_same_footage``)."""
    from videobrowser.rate import list_moments, moment_file

    out = []
    for m in list_moments(db, under=under):
        score = clip_score(m)
        if score is None or (days and not _on(m["day"], days)):
            continue
        files = [f for f in m["files"] if f["kind"] in KINDS]
        if not files:
            continue
        # The moment's own camera, not an extra angle.
        f = next((f for f in files if f["recording"] == m["recording"]), files[0])
        path = moment_file(db, m["key"], f["n"])
        if path is None:
            continue
        try:
            piece = _piece(m, f, path, clip_seconds, media_info(path).duration)
        except subprocess.CalledProcessError:  # unreadable file
            continue
        out.append(ReelClip(m["key"], m["day"], m["utc_start"], theme_of(m), score, piece))
    out.sort(key=lambda c: (-c.score, c.day, c.utc_start, c.key))
    return out


def _on(day: str, dates: list[str]) -> bool:
    """Whether *day* is one of *dates*: days, months or years."""
    return any(day == d or day.startswith(f"{d}-") for d in dates)


def _shortened(c: ReelClip, seconds: float) -> ReelClip:
    """*c* with at most *seconds* of it, from the middle."""
    cut = c.piece.duration - seconds
    return c if cut <= 0 else replace(c, piece=Piece(c.piece.path, c.piece.start + cut / 2, seconds))


def _fill(clips: list[ReelClip], seconds: float) -> list[list[ReelClip]]:
    out: list[list[ReelClip]] = []
    length = 0.0
    for c in clips:
        if not out or length + c.piece.duration > seconds:
            out.append([])
            length = 0.0
        out[-1].append(c)
        length += c.piece.duration
    return out


def plan(
    clips: list[ReelClip], threshold: float = 0.5, seconds: float = DEFAULT_SECONDS,
    per_theme: int = DEFAULT_PER_THEME, themes: list[str] | None = None,
) -> list[Reel]:
    """The shorts to make from *clips* (best first). *threshold*: 0..1.
    *per_theme*: at most this many per theme, 0 for all. *themes*: only
    these names. No clip is longer than *seconds*."""
    clips = [_shortened(c, seconds) for c in clips]
    by_theme: dict[str, list[ReelClip]] = {name: [] for name in NAMES}
    for c in clips:
        if c.score >= threshold:
            by_theme[c.theme].append(c)
    for name, found in by_theme.items():
        if name != MIXED and len(found) == 1:
            by_theme[MIXED] += found
            by_theme[name] = []
    by_theme[MIXED].sort(key=lambda c: -c.score)
    reels: list[Reel] = []
    used = {name: found for name, found in by_theme.items() if found}
    if len(used) > 1 and (not themes or BEST in themes):
        turns = [found[i] for i in range(max(map(len, used.values()))) for found in used.values() if i < len(found)]
        # Room for every theme's best: an equal share each when they would
        # not all fit whole.
        first = turns[: len(used)]
        if sum(c.piece.duration for c in first) > seconds:
            turns = [_shortened(c, seconds / len(used)) for c in first]
        # (The last share may round to a hair over.)
        reels.append(Reel(f"{BEST}-01", _fill(turns, seconds + 1e-6)[0]))
    for name, found in used.items():
        if themes and name not in themes:
            continue
        series = _fill(found, seconds)
        series = [s for i, s in enumerate(series) if i == 0 or sum(c.piece.duration for c in s) >= MIN_FILL * seconds]
        for i, s in enumerate(series[:per_theme] if per_theme > 0 else series, start=1):
            reels.append(Reel(f"{name}-{i:02d}", s))
    return reels


def _is_hdr(path: Path) -> bool:
    found = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=color_transfer",
         "-of", "default=nw=1:nk=1", str(path)],
        capture_output=True, text=True,
    ).stdout.split()
    return bool(HDR & set(found))


def describe(reel: Reel) -> list[str]:
    return [
        f"{reel.name}: {len(reel.clips)} clips, {reel.duration:.0f} s",
        *(f'  "{t}"' for t in (reel.text.caption, reel.text.punchline) if t),
        *(f"  {c.score:.0%}  {c.day}  {c.key[:8]}  {c.piece.path.name}" for c in reel.clips),
    ]


def pick(clips: list[ReelClip], keys: list[str], seconds: float, name: str) -> Reel:
    """One short of the clips with these *keys* (or their first letters), in
    that order. Too long together, they share *seconds* equally."""
    chosen = []
    for key in keys:
        found = [c for c in clips if c.key.startswith(key)]
        if len(found) != 1:
            raise ValueError(f"{len(found) or 'no'} scored clips start with {key}")
        chosen += found
    if sum(c.piece.duration for c in chosen) > seconds:
        chosen = [_shortened(c, seconds / len(chosen)) for c in chosen]
    return Reel(name, chosen)


def _render(reel: Reel, folder: Path) -> Path:
    part = folder / f".{reel.name}.part.mp4"
    text, stills = reel.text, [folder / f".{reel.name}.{i}.part.png" for i in range(2)]
    over = []
    try:
        if text.caption and text.punchline:
            over.append(Over(draw(text, stills[0], punched=False), 0, PUNCH_AT))
            over.append(Over(draw(text, stills[1]), PUNCH_AT))
        elif text.caption:
            over.append(Over(draw(text, stills[0])))
        render_short([c.piece for c in reel.clips], part, over, GRADES[text.grade])
    finally:
        for still in stills:
            still.unlink(missing_ok=True)
    post = folder / f"{reel.name}.md"
    post.unlink(missing_ok=True)  # an earlier run's
    if text.post:
        caption = " ".join(t for t in (text.caption, text.punchline) if t)
        post.write_text(f"{caption}\n\n{text.post}\n", encoding="utf-8")
    return part.replace(folder / f"{reel.name}.mp4")


def _write_texts(reels: list[Reel], out: Path, captions: list[str] | None, claude: bool, log) -> None:
    """Gives every reel its text (see ``build``)."""
    if captions == []:
        return
    if not claude:
        for r in reels:
            theme, _, i = r.name.rpartition("-")
            r.text = text_for(theme, int(i) - 1, captions)
        return
    from videobrowser import writer

    folder = out / "reels"
    texts = writer.write(reels, writer.used_captions(folder), captions, log=log)
    for r in reels:
        r.text = texts[r.name]


def _remember(reels: list[Reel], out: Path) -> None:
    from videobrowser import writer

    writer.remember(out / "reels", [r.text.caption for r in reels])


def build(
    db: RatingsDB, out: Path, threshold: float = 0.5, seconds: float = DEFAULT_SECONDS,
    per_theme: int = DEFAULT_PER_THEME, themes: list[str] | None = None, days: list[str] | None = None,
    clip_seconds: float = DEFAULT_CLIP_SECONDS, dry_run: bool = False, log=print,
    captions: list[str] | None = None, picked: list[str] | None = None, name: str = PICKED,
    claude: bool = False,
) -> list[Path]:
    """Make the shorts; returns the files written. *captions*: instead of
    the suggestions, None for those and [] for no text. *picked*: one short
    *name* of these clips, whatever their score. *claude*: Claude writes
    the texts; not on a dry run, as it costs money."""
    found = candidates(db, out, days, clip_seconds)
    if claude and dry_run:
        log("Claude writes the texts when the shorts are made; these are the suggestions")
    if picked:
        reel = pick(found, picked, seconds, name)
        if claude and not dry_run:
            _write_texts([reel], out, captions, True, log)
        elif captions:
            reel.text = Text(captions[0])
        for line in describe(reel):
            log(line)
        for c in reel.clips:
            if _is_hdr(c.piece.path):
                log(f"{c.key[:8]} is HDR: its colours will look washed out")
        if dry_run:
            return []
        folder = out / "reels" / PICKED
        folder.mkdir(parents=True, exist_ok=True)
        made = _render(reel, folder)
        if claude:
            _remember([reel], out)
        log(f"in {folder}")
        return [made]
    steps = sorted({0.4, 0.5, 0.6, 0.7, 0.8, threshold})
    log("clips at or over: " + ", ".join(f"{t:.0%}: {sum(c.score >= t for c in found)}" for t in steps))
    hdr = {c.key for c in found if c.score >= threshold and _is_hdr(c.piece.path)}
    if hdr:
        log(f"{len(hdr)} HDR clip(s) left out")
    reels = plan([c for c in found if c.key not in hdr], threshold, seconds, per_theme, themes)
    if not reels:
        log("no clips to make a short of; try a lower --threshold")
        return []
    _write_texts(reels, out, captions, claude and not dry_run, log)
    lines = [line for r in reels for line in describe(r)]
    if dry_run:
        for line in lines:
            log(line)
        return []
    # A run for some themes or days gets its own folder, so it does not
    # replace the shorts of everything.
    folder = out / "reels" / "_".join([f"over-{threshold * 100:g}", *sorted(set(days or [])), *sorted(set(themes or []))])
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for r in reels:
        written.append(_render(r, folder))
        log(f"{r.name}.mp4  {len(r.clips)} clips, {r.duration:.0f} s")
    if claude and captions != []:
        _remember(reels, out)
    # An earlier run's shorts that this one has no counterpart for.
    ours = re.compile(rf"({'|'.join([BEST, *NAMES])})-\d{{2,}}\.mp4")
    for old in folder.glob("*.mp4"):
        if ours.fullmatch(old.name) and old not in written:
            old.unlink()
            old.with_suffix(".md").unlink(missing_ok=True)
    (folder / "klip.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (folder / "klip.json").write_text(
        json.dumps({r.name: [c.key for c in r.clips] for r in reels}, indent=1), encoding="utf-8"
    )
    log(f"in {folder}")
    return written
