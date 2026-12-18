"""Finished cuts: each short as one 9:16 .mp4, and as a Final Cut timeline.

``videobrowser shorts --render`` adds two files to each short's folder:

- ``<short>.mp4``: the pieces one after another, 1080x1920. Joining clips
  with ffmpeg's concat demuxer clicks in the sound where a piece ends
  mid-wave, so every piece's sound is re-encoded and faded in and out over
  ``FADE_S`` (too short to hear as a fade) before they are joined. The
  picture keeps hard cuts. Each piece's sound is padded or trimmed to its
  picture's length, so picture and sound stay together to the end.
- ``<short>.fcpxml``: the same pieces as a Final Cut Pro timeline (FCPXML
  1.9), pointing at the original GoPro files with their in and out points,
  for reframing and grading there. The crop is Final Cut's own "fill"
  (centred), not the follow-cam crop of the .mp4. ``--fcp-path-map``
  rewrites where the files are, e.g. a Windows share to a Mac volume.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from urllib.parse import quote
from xml.sax.saxutils import quoteattr

WIDTH, HEIGHT = 1080, 1920
# Long enough to take the click out of a cut mid-wave, too short to hear.
FADE_S = 0.03
AUDIO_RATE = 48000

# Encoders, tried in order: NVENC, then software.
_ENCODERS: tuple[list[str], ...] = (
    ["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "20", "-b:v", "16M", "-maxrate", "30M"],
    ["-c:v", "libx264", "-crf", "19", "-preset", "medium"],
)


@dataclass
class Piece:
    """*duration* seconds of *path* from *start* (the .mp4)."""

    path: Path
    start: float
    duration: float


@dataclass
class Over:
    """A still on top of the picture from *start*, to *end* or the end."""

    path: Path
    start: float = 0.0
    end: float | None = None


@dataclass
class SourcePiece:
    """*duration* seconds of an original file from *start* (the timeline).
    *rotation*: degrees the picture must turn to stand upright."""

    path: Path
    start: float
    duration: float
    name: str = ""
    rotation: int = 0


@dataclass
class MediaInfo:
    duration: float
    fps: Fraction
    has_audio: bool
    width: int = 0
    height: int = 0
    timecode: str | None = None


def media_info(path: Path) -> MediaInfo:
    """What the render and the timeline need to know about *path*."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout
    data = json.loads(out)
    video = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), {})
    rate = video.get("avg_frame_rate") or video.get("r_frame_rate") or "30/1"
    try:
        fps = Fraction(rate)
    except (ValueError, ZeroDivisionError):
        fps = Fraction(30)
    if fps <= 0:
        fps = Fraction(30)
    timecode = (video.get("tags") or {}).get("timecode") or (data.get("format", {}).get("tags") or {}).get("timecode")
    return MediaInfo(
        duration=float(data.get("format", {}).get("duration") or video.get("duration") or 0.0),
        fps=fps,
        has_audio=any(s.get("codec_type") == "audio" for s in data.get("streams", [])),
        width=int(video.get("width") or 0),
        height=int(video.get("height") or 0),
        timecode=timecode,
    )


def _common_fps(infos: list[MediaInfo]) -> Fraction:
    """The frame rate most of the pieces have, the first piece's on a tie."""
    counts: dict[Fraction, int] = {}
    for info in infos:
        counts[info.fps] = counts.get(info.fps, 0) + 1
    return max(counts, key=lambda f: counts[f])


def render_command(
    pieces: list[Piece], infos: list[MediaInfo], dest: Path, encoder: list[str],
    over: list[Over] | None = None, grade: str = "",
) -> list[str]:
    """The ffmpeg command for ``render_short`` (one input per piece, then
    *over*)."""
    fps = _common_fps(infos)
    cmd = ["ffmpeg", "-hide_banner", "-y", "-loglevel", "error"]
    parts: list[str] = []
    for i, (piece, info) in enumerate(zip(pieces, infos)):
        cmd += ["-ss", f"{piece.start:.3f}", "-t", f"{piece.duration:.3f}", "-i", str(piece.path)]
        d = f"{piece.duration:.3f}"
        parts.append(
            f"[{i}:v]fps={fps},scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=decrease,"
            f"pad={WIDTH}:{HEIGHT}:(ow-iw)/2:(oh-ih)/2,setsar=1,format=yuv420p,"
            f"trim=duration={d},setpts=PTS-STARTPTS[v{i}]"
        )
        audio = (
            f"[{i}:a]aresample={AUDIO_RATE},aformat=sample_fmts=fltp:channel_layouts=stereo,asetpts=PTS-STARTPTS,"
            if info.has_audio
            else f"anullsrc=r={AUDIO_RATE}:cl=stereo,"
        )
        fade = min(FADE_S, piece.duration / 4)
        parts.append(
            f"{audio}apad,atrim=duration={d},asetpts=PTS-STARTPTS,"
            f"afade=t=in:d={fade:.3f},afade=t=out:st={max(0.0, piece.duration - fade):.3f}:d={fade:.3f}[a{i}]"
        )
    joined = "".join(f"[v{i}][a{i}]" for i in range(len(pieces)))
    parts.append(f"{joined}concat=n={len(pieces)}:v=1:a=1[joined][a]")
    parts.append(f"[joined]{grade or 'null'}[o0]")
    over = over or []
    for i, o in enumerate(over):
        cmd += ["-i", str(o.path)]  # a still stays to the end
        when = f"between(t,{o.start:g},{o.end:g})" if o.end is not None else f"gte(t,{o.start:g})"
        parts.append(f"[o{i}][{len(pieces) + i}:v]overlay=0:0:enable='{when}'[o{i + 1}]")
    parts.append(f"[o{len(over)}]null[v]")
    cmd += ["-filter_complex", ";".join(parts), "-map", "[v]", "-map", "[a]"]
    cmd += [*encoder, "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-ar", str(AUDIO_RATE)]
    cmd += ["-movflags", "+faststart", str(dest)]
    return cmd


def render_short(pieces: list[Piece], dest: Path, over: list[Over] | None = None, grade: str = "") -> Path:
    """One 9:16 .mp4 of *pieces* (see the module docstring), NVENC when the
    machine has it. Pieces running past their file's end are shortened.
    *over*: see-through 1080x1920 pictures laid on top. *grade*: an ffmpeg
    filter for the picture under them."""
    infos = [media_info(p.path) for p in pieces]
    kept: list[tuple[Piece, MediaInfo]] = []
    for piece, info in zip(pieces, infos):
        start = max(0.0, piece.start)
        duration = min(piece.duration, info.duration - start) if info.duration else piece.duration
        if duration >= 0.1:
            kept.append((Piece(piece.path, start, duration), info))
    if not kept:
        raise RuntimeError("no piece left to render")
    last: Exception | None = None
    for encoder in _ENCODERS:
        cmd = render_command([p for p, _ in kept], [i for _, i in kept], dest, encoder, over, grade)
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0:
            return dest
        last = RuntimeError(proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else "ffmpeg failed")
        dest.unlink(missing_ok=True)
    raise last if last is not None else RuntimeError("no encoder")


# --- Final Cut Pro ---------------------------------------------------------


def _t(value: Fraction) -> str:
    """FCPXML time: seconds as a fraction, e.g. ``1001/30000s`` or ``4s``."""
    value = Fraction(value)
    if value.denominator == 1:
        return f"{value.numerator}s"
    return f"{value.numerator}/{value.denominator}s"


def _frames(seconds: float, fps: Fraction) -> int:
    return round(Fraction(seconds).limit_denominator(1_000_000) * fps)


def _timecode_start(timecode: str | None, fps: Fraction) -> Fraction:
    """A file's first frame on its own clock (Final Cut's asset start)."""
    if not timecode:
        return Fraction(0)
    try:
        h, m, s, f = (int(x) for x in timecode.replace(";", ":").split(":"))
    except ValueError:
        return Fraction(0)
    nominal = round(fps)
    return Fraction((h * 3600 + m * 60 + s) * nominal + f) / fps


def map_path(path: Path | str, mapping: list[tuple[str, str]] | None) -> str:
    """*path* with the first matching prefix in *mapping* replaced
    (``\\\\nas\\share=/Volumes/share``), slashes made forward."""
    text = str(path)
    for old, new in mapping or []:
        norm_old = old.replace("\\", "/").rstrip("/")
        norm_text = text.replace("\\", "/")
        head, rest = norm_text[: len(norm_old)], norm_text[len(norm_old) :]
        # A whole folder only: "/share" must not take "/share2/...".
        if head.lower() == norm_old.lower() and (not rest or rest.startswith("/")):
            return new.rstrip("/") + rest
    return text.replace("\\", "/")


def file_url(path: str) -> str:
    """``file://`` URL for a local, UNC (``//host/share``) or POSIX path."""
    if path.startswith("//"):
        return "file:" + quote(path, safe="/:")
    if len(path) > 1 and path[1] == ":":
        return "file:///" + quote(path, safe="/:")
    return "file://" + quote(path, safe="/:")


def fcpxml(
    name: str,
    pieces: list[SourcePiece],
    infos: list[MediaInfo],
    path_map: list[tuple[str, str]] | None = None,
) -> str:
    """FCPXML 1.9: a 9:16 project *name* with *pieces* one after another,
    each an ``asset-clip`` of its original file. Times are whole frames of
    the timeline (the most common frame rate of the pieces)."""
    fps = _common_fps(infos)
    frame = 1 / fps
    lines = ['<?xml version="1.0" encoding="UTF-8"?>', "<!DOCTYPE fcpxml>", '<fcpxml version="1.9">', "  <resources>"]
    lines.append(
        f'    <format id="r1" frameDuration="{_t(frame)}" width="{WIDTH}" height="{HEIGHT}"/>'
    )
    formats: dict[tuple[Fraction, int, int], str] = {}
    assets: dict[str, str] = {}
    next_id = 2
    clips: list[str] = []
    offset = Fraction(0)
    for piece, info in zip(pieces, infos):
        key = (info.fps, info.width, info.height)
        if key not in formats:
            formats[key] = f"r{next_id}"
            next_id += 1
            lines.append(
                f'    <format id="{formats[key]}" frameDuration="{_t(1 / info.fps)}" '
                f'width="{info.width}" height="{info.height}"/>'
            )
        src = map_path(piece.path, path_map)
        tc0 = _timecode_start(info.timecode, info.fps)
        if src not in assets:
            assets[src] = f"r{next_id}"
            next_id += 1
            total = Fraction(_frames(info.duration, info.fps)) / info.fps
            audio = ' hasAudio="1" audioSources="1" audioChannels="2" audioRate="48000"' if info.has_audio else ""
            lines.append(
                f'    <asset id="{assets[src]}" name={quoteattr(Path(src).name)} start="{_t(tc0)}" '
                f'duration="{_t(total)}" hasVideo="1" format="{formats[key]}"{audio}>'
            )
            lines.append(f'      <media-rep kind="original-media" src={quoteattr(file_url(src))}/>')
            lines.append("    </asset>")
        start = tc0 + Fraction(_frames(piece.start, info.fps)) / info.fps
        duration = Fraction(max(1, _frames(piece.duration, fps))) * frame
        rotate = f'\n          <adjust-transform rotation="{-piece.rotation % 360}"/>' if piece.rotation % 360 else ""
        clips.append(
            f'        <asset-clip ref="{assets[src]}" name={quoteattr(piece.name or Path(src).stem)} '
            f'offset="{_t(offset)}" start="{_t(start)}" duration="{_t(duration)}" format="{formats[key]}" tcFormat="NDF">'
            f'\n          <adjust-conform type="fill"/>{rotate}\n        </asset-clip>'
        )
        offset += duration
    lines.append("  </resources>")
    lines.append("  <library>")
    lines.append('    <event name="videobrowser">')
    lines.append(f"      <project name={quoteattr(name)}>")
    lines.append(
        f'        <sequence format="r1" duration="{_t(offset)}" tcStart="0s" tcFormat="NDF" '
        'audioLayout="stereo" audioRate="48k">'
    )
    lines.append("          <spine>")
    lines.extend("  " + c.replace("\n", "\n  ") for c in clips)
    lines.append("          </spine>")
    lines.append("        </sequence>")
    lines.append("      </project>")
    lines.append("    </event>")
    lines.append("  </library>")
    lines.append("</fcpxml>")
    return "\n".join(lines) + "\n"


def write_fcpxml(
    name: str, pieces: list[SourcePiece], dest: Path, path_map: list[tuple[str, str]] | None = None
) -> Path:
    """Write ``fcpxml`` for *pieces* to *dest*."""
    infos = [media_info(p.path) for p in pieces]
    dest.write_text(fcpxml(name, pieces, infos, path_map), encoding="utf-8")
    return dest


def parse_path_map(items: list[str]) -> list[tuple[str, str]]:
    """``FROM=TO`` items of ``--fcp-path-map``."""
    out = []
    for item in items:
        old, sep, new = item.partition("=")
        if not sep or not old:
            raise ValueError(f"--fcp-path-map wants FROM=TO, got {item!r}")
        out.append((old, new))
    return out
