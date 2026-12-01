from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo


class ProbeError(RuntimeError):
    pass


@dataclass(frozen=True)
class VideoInfo:
    path: Path
    duration: float
    width: int
    height: int
    fps: float
    rotation: int
    codec: str
    has_gpmd: bool
    gpmd_index: int | None
    # UTC epoch seconds of the recording start, from the clip's creation
    # metadata. None when no usable timestamp is present.
    creation_utc: float | None = None
    # The picture has an alpha channel: a graphics layer made to lay over
    # footage (RaceBox's data overlay rendered to ProRes 4444), never a camera.
    has_alpha: bool = False


def ffprobe_json(path: Path) -> dict[str, Any]:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, check=True, text=True)
    except FileNotFoundError as exc:
        raise ProbeError("ffprobe not found on PATH") from exc
    except subprocess.CalledProcessError as exc:
        raise ProbeError(exc.stderr.strip() or "ffprobe failed") from exc
    return json.loads(proc.stdout)


def normalize_rotation(degrees: float) -> int:
    """Snap display-matrix angles like -180 / 90.4 to 0, 90, 180, or 270."""
    snapped = int(round(float(degrees) / 90.0)) * 90
    return snapped % 360


def _stream_rotation(stream: dict[str, Any]) -> int:
    tags = stream.get("tags") or {}
    for key in ("rotate", "ROTATE"):
        if key in tags:
            try:
                return int(round(float(tags[key]))) % 360
            except ValueError:
                pass
    for item in stream.get("side_data_list") or []:
        if "rotation" in item:
            try:
                # Display Matrix rotation is counter-clockwise (a phone held
                # upright reads -90); ``rotate`` tags and rotation_filter() are
                # clockwise, so flip the sign.
                raw = float(item["rotation"])
                return int(round(-raw)) % 360
            except (TypeError, ValueError):
                pass
    return 0


# Creation dates before this year are placeholders.
MIN_CREATION_YEAR = 2005


def _creation_utc(tags: dict[str, Any]) -> float | None:
    """Parse the GoPro creation timestamp into UTC epoch seconds.

    GoPro often writes ``creation_time`` as a ``Z`` timestamp whose clock digits
    are the camera's local wall time (not true UTC). Treat the digits as
    Europe/Copenhagen local, matching the RaceBox compositor.

    Prefer :func:`videobrowser.telemetry.creation_utc_prefer_gps` at use sites:
    GPMD ``GPSU`` is authoritative when the camera clock is wrong.
    """
    raw = tags.get("com.apple.quicktime.creationdate") or tags.get("creation_time")
    if not raw:
        return None
    cleaned = str(raw).replace("Z", "").replace("+00:00", "")
    try:
        naive = datetime.fromisoformat(cleaned)
    except ValueError:
        return None
    # Editors and exports write 1904-01-01 or 1970-01-01 for "no date": that
    # is no date, not a day of its own.
    if naive.year < MIN_CREATION_YEAR:
        return None
    local = naive.replace(tzinfo=ZoneInfo("Europe/Copenhagen"))
    return local.astimezone(timezone.utc).timestamp()


# A date and time in a file name, day first ("RaceBox Track Session on
# 24-05-2025 11-20", as RaceBox names its sessions and Final Cut keeps in an
# export's name, also as "Sessionon") or year first ("2025-05-24 11.20.05").
_NAME_TIME = (
    re.compile(
        r"(?<!\d)(?P<d>\d{1,2})[-./](?P<m>\d{1,2})[-./](?P<y>\d{4})[ _T]+"
        r"(?P<H>\d{1,2})[-.:](?P<M>\d{2})(?:[-.:](?P<S>\d{2})(?!\d))?"
    ),
    re.compile(
        r"(?<!\d)(?P<y>\d{4})[-./](?P<m>\d{1,2})[-./](?P<d>\d{1,2})[ _T]+"
        r"(?P<H>\d{1,2})[-.:](?P<M>\d{2})(?:[-.:](?P<S>\d{2})(?!\d))?"
    ),
)


# Pixel formats with an alpha channel (ffmpeg names).
_ALPHA_FORMATS = ("yuva", "rgba", "bgra", "argb", "abgr", "gbrap", "ya8", "ya16")


def name_utc(path: Path | str) -> float | None:
    """When *path*'s file name says it was started, as UTC epoch seconds,
    for files whose metadata holds no date (Final Cut exports). The name's
    clock is local time, Europe/Copenhagen, as RaceBox names its sessions:
    "on 24-05-2025 11-20" is the session whose log starts 09:20 UTC. None
    when the name holds no date and time."""
    name = Path(path).name
    for pattern in _NAME_TIME:
        for found in pattern.finditer(name):
            g = found.groupdict()
            try:
                naive = datetime(
                    int(g["y"]), int(g["m"]), int(g["d"]), int(g["H"]), int(g["M"]), int(g["S"] or 0)
                )
            except ValueError:
                continue
            if naive.year < MIN_CREATION_YEAR:
                continue
            local = naive.replace(tzinfo=ZoneInfo("Europe/Copenhagen"))
            return local.astimezone(timezone.utc).timestamp()
    return None


def local_date_label(utc_epoch: float | None, tz_name: str = "Europe/Copenhagen") -> str:
    """Calendar date in *tz_name* for grouping outputs (``YYYY-MM-DD``)."""
    if utc_epoch is None:
        return "unknown"
    local = datetime.fromtimestamp(utc_epoch, tz=timezone.utc).astimezone(ZoneInfo(tz_name))
    return local.strftime("%Y-%m-%d")


def _fps(stream: dict[str, Any]) -> float:
    for key in ("avg_frame_rate", "r_frame_rate"):
        value = stream.get(key) or "0/0"
        if isinstance(value, str) and "/" in value:
            num, den = value.split("/", 1)
            try:
                n, d = float(num), float(den)
                if d:
                    return n / d
            except ValueError:
                continue
        try:
            fps = float(value)
            if fps > 0:
                return fps
        except (TypeError, ValueError):
            continue
    return 25.0


# macOS writes a symlink on an SMB share as a small "XSym" file (Minshall-
# French format): "XSym", the target's length, its MD5 and the target path.
# Windows (and ffprobe) see a 1067-byte file that is no video.
_XSYM_SIZE = 1067


def symlink_stub_target(path: Path) -> str | None:
    """The target of a macOS symlink stored on an SMB share, None when
    *path* is not one."""
    try:
        if path.stat().st_size != _XSYM_SIZE:
            return None
        with path.open("rb") as f:
            head = f.read(_XSYM_SIZE)
    except OSError:
        return None
    lines = head.split(b"\n")
    if len(lines) < 4 or lines[0] != b"XSym":
        return None
    try:
        length = int(lines[1])
    except ValueError:
        return None
    return lines[3][:length].decode("utf-8", errors="replace")


def probe(path: Path) -> VideoInfo:
    target = symlink_stub_target(Path(path))
    if target is not None:
        # Not a damaged video: a link to a file on the Mac that wrote it
        # (often a Final Cut library's __AsyncCopying), which is not here.
        raise ProbeError(f"a macOS symlink to {target}, not a video; the file it points to is on that Mac")
    data = ffprobe_json(path)
    video = next((s for s in data.get("streams") or [] if s.get("codec_type") == "video"), None)
    if video is None:
        raise ProbeError(f"no video stream in {path}")
    fmt = data.get("format") or {}
    duration = float(video.get("duration") or fmt.get("duration") or 0.0)
    gpmd_index = None
    for stream in data.get("streams") or []:
        tag = f"{stream.get('codec_tag_string') or ''} {stream.get('codec_name') or ''}".lower()
        handler = str((stream.get("tags") or {}).get("handler_name") or "").lower()
        if "gpmd" in tag or "goprometa" in handler or "gopro met" in handler:
            gpmd_index = int(stream["index"])
            break
    return VideoInfo(
        path=path,
        duration=duration,
        width=int(video.get("width") or 0),
        height=int(video.get("height") or 0),
        fps=_fps(video),
        rotation=normalize_rotation(_stream_rotation(video)),
        codec=str(video.get("codec_name") or ""),
        has_gpmd=gpmd_index is not None,
        gpmd_index=gpmd_index,
        # No date in the metadata (a Final Cut export): the file name's, if any.
        creation_utc=_creation_utc(fmt.get("tags") or {}) or name_utc(path),
        has_alpha=str(video.get("pix_fmt") or "").startswith(_ALPHA_FORMATS),
    )
