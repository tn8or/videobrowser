import subprocess
import xml.etree.ElementTree as ET
from fractions import Fraction
from pathlib import Path

import numpy as np

from videobrowser.cuts import (
    FADE_S,
    MediaInfo,
    Piece,
    SourcePiece,
    fcpxml,
    file_url,
    map_path,
    media_info,
    parse_path_map,
    render_short,
)


def _clip(path: Path, seconds: float, size: str, rate: int, freq: int | None, timecode: str | None = None) -> Path:
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
           "-f", "lavfi", "-i", f"testsrc=s={size}:d={seconds}:r={rate}"]
    if freq:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency={freq}:sample_rate=48000:duration={seconds}"]
    cmd += ["-pix_fmt", "yuv420p", "-c:v", "libx264", "-preset", "ultrafast"]
    if freq:
        cmd += ["-af", "volume=6", "-c:a", "aac", "-shortest"]  # sine is 1/8 loud
    if timecode:
        cmd += ["-timecode", timecode]
    cmd.append(str(path))
    subprocess.run(cmd, check=True)
    return path


def _audio(path: Path) -> np.ndarray:
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "1", "-ar", "48000", "-"],
        capture_output=True, check=True,
    ).stdout
    return np.frombuffer(raw, dtype="<f4")


def test_render_joins_pieces_without_clicks(tmp_path: Path):
    a = _clip(tmp_path / "a.mp4", 3, "720x1280", 25, 440)
    b = _clip(tmp_path / "b.mp4", 2, "1280x720", 25, None)  # no sound, landscape
    c = _clip(tmp_path / "c.mp4", 3, "720x1280", 25, 1000)
    out = render_short([Piece(a, 0.5, 2.0), Piece(b, 0, 1.5), Piece(c, 1.0, 5.0)], tmp_path / "short.mp4")
    info = media_info(out)
    # c is cut short at its end: 2 + 1.5 + 2 seconds.
    assert abs(info.duration - 5.5) < 0.1
    assert info.has_audio and (info.width, info.height) == (1080, 1920)
    errors = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(out), "-f", "null", "-"], capture_output=True, text=True
    ).stderr
    assert errors.strip() == ""
    sound = _audio(out)
    # A cut mid-wave jumps by up to the wave's height; faded, the sound is
    # near silent at each join.
    for join in (2.0, 3.5):
        i = int(join * 48000)
        assert np.abs(sound[i - 48 : i + 48]).max() < 0.1
    assert np.abs(sound[int(1.0 * 48000) : int(1.1 * 48000)]).max() > 0.3
    assert FADE_S < 0.1


def test_media_info_reads_timecode(tmp_path: Path):
    a = _clip(tmp_path / "tc.mp4", 1, "320x240", 25, 440, timecode="14:04:11:20")
    info = media_info(a)
    assert info.timecode == "14:04:11:20"
    assert info.fps == Fraction(25)


def test_fcpxml_places_pieces_on_frames():
    infos = [
        MediaInfo(600.0, Fraction(25), True, 3840, 2160, "14:04:11:20"),
        MediaInfo(300.0, Fraction(30000, 1001), False, 1920, 1080, None),
    ]
    pieces = [
        SourcePiece(Path(r"\\nas\share\day\GX010013.mp4"), 12.49, 4.0, "01_front", 180),
        SourcePiece(Path("/media/GH010001.MP4"), 3.0, 2.04, "02_rear"),
    ]
    text = fcpxml("action-01", pieces, infos, parse_path_map([r"\\nas\share=/Volumes/share"]))
    root = ET.fromstring(text.split("\n", 2)[2])
    assert root.get("version") == "1.9"
    seq = root.find(".//sequence")
    fmt = root.find(f".//format[@id='{seq.get('format')}']")
    assert (fmt.get("width"), fmt.get("height"), fmt.get("frameDuration")) == ("1080", "1920", "1/25s")
    clips = seq.findall("spine/asset-clip")
    assert [c.get("offset") for c in clips] == ["0s", "4s"]
    # Asset start is the file's timecode: 14:04:11 and 20 frames at 25 fps.
    # Then 12.49 s in, rounded to frame 312.
    assert clips[0].get("start") == f"{(14 * 3600 + 4 * 60 + 11) * 25 + 20 + 312}/25s"
    assert clips[0].find("adjust-conform").get("type") == "fill"
    assert clips[0].find("adjust-transform").get("rotation") == "180"
    assert clips[1].find("adjust-transform") is None
    assert clips[1].get("duration") == "51/25s"  # 2.04 s on the 25 fps timeline
    assert seq.get("duration") == "151/25s"
    srcs = [r.get("src") for r in root.iter("media-rep")]
    assert srcs == ["file:///Volumes/share/day/GX010013.mp4", "file:///media/GH010001.MP4"]


def test_paths_and_urls():
    assert map_path(r"\\NAS\Share\a b.mp4", [(r"\\nas\share", "/Volumes/s")]) == "/Volumes/s/a b.mp4"
    assert map_path(r"D:\x\y.mp4", None) == "D:/x/y.mp4"
    # Whole folders only: a map for /share leaves /share2 alone.
    assert map_path("/share2/a.mp4", [("/share", "/Volumes/s")]) == "/share2/a.mp4"
    assert map_path("/share/a.mp4", [("/share/", "/Volumes/s")]) == "/Volumes/s/a.mp4"
    assert map_path("/share", [("/share", "/Volumes/s")]) == "/Volumes/s"
    assert file_url("D:/x/a b.mp4") == "file:///D:/x/a%20b.mp4"
    assert file_url("//nas/share/a.mp4") == "file://nas/share/a.mp4"
    assert file_url("/Volumes/s/a.mp4") == "file:///Volumes/s/a.mp4"
