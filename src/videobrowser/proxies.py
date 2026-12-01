"""Small local copies of the footage, for the passes that only analyse it.

Scan and ``pictures`` look at 640-pixel frames, yet read every 4K file in
full from where it lives, often a NAS at ~100 MB/s: that, not the GPU, sets
their pace. ``videobrowser proxies -o OUT`` makes once, per chapter file, a
copy at most ``SIDE`` pixels on its long side under ``OUT/proxies`` (H.264,
NVENC when there is one, a keyframe a second, no sound), about 1/30 of the
original. From then on scan and pictures decode the proxy when there is one
(``proxy_for``, set up by ``use``); everything that makes a clip a person
watches (verticals, horizontals, shorts, ``--render``) still cuts from the
original. GoPro telemetry and sound are always read from the original.

The proxy keeps the stored pixels as they are (``-noautorotate``): the
analysis turns them the same way it turns the original, and its frame
times are the original's.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path

SIDE = 640
FOLDER = "proxies"
_ENCODERS = (
    ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "28", "-b:v", "2M"],
    ["-c:v", "libx264", "-preset", "veryfast", "-crf", "28"],
)
_folder: Path | None = None


def use(folder: Path | None) -> None:
    """Decode from the proxies in *folder* where they exist (None: never)."""
    global _folder
    _folder = folder


def name_for(path: Path | str) -> str:
    """The proxy's file name: the original's name plus a hash of its full
    path, since several folders hold files of the same name."""
    text = str(path).replace("\\", "/").lower()
    return f"{Path(str(path).replace(chr(92), '/')).stem}-{hashlib.sha1(text.encode()).hexdigest()[:12]}.mp4"


def proxy_for(path: Path) -> Path:
    """The proxy of *path* when one has been made (and ``use`` is on), else
    *path* itself."""
    if _folder is None:
        return path
    proxy = _folder / name_for(path)
    return proxy if proxy.is_file() else path


def scale_filter(width: int, height: int, side: int = SIDE) -> str:
    """Scale the stored frame so its long side is at most *side* (even sizes)."""
    if max(width, height) <= side:
        return "scale=trunc(iw/2)*2:trunc(ih/2)*2"
    if width >= height:
        return f"scale={side}:-2"
    return f"scale=-2:{side}"


def make(src: Path, info, folder: Path, side: int = SIDE) -> Path | None:
    """The proxy of *src* (``probe.VideoInfo`` *info*) in *folder*, made
    now unless it exists; None when no encoder could make it."""
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / name_for(src)
    if dest.is_file():
        return dest
    tmp = dest.with_suffix(".partial.mp4")
    fps = info.fps or 25.0
    for i, encoder in enumerate(_ENCODERS):
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *(["-hwaccel", "cuda"] if i == 0 else []),
            "-noautorotate", "-i", str(src),
            "-map", "0:v:0", "-an", "-sn", "-dn", "-vf", scale_filter(info.width, info.height, side),
            *encoder, "-g", str(max(1, round(fps))), "-fps_mode", "passthrough",
            "-pix_fmt", "yuv420p", "-metadata:s:v:0", "rotate=0", "-movflags", "+faststart", str(tmp),
        ]
        if subprocess.run(cmd, capture_output=True).returncode == 0 and tmp.is_file():
            os.replace(tmp, dest)
            return dest
        tmp.unlink(missing_ok=True)
    return None
