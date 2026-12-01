import subprocess
from datetime import datetime, timezone
from pathlib import Path

from videobrowser.cli import build_parser
from videobrowser.probe import local_date_label, name_utc, probe


def _utc(*args):
    return datetime(*args, tzinfo=timezone.utc).timestamp()


def test_name_utc_reads_racebox_style_names_as_local_time():
    # RaceBox names a session by local time: "on 24-05-2025 11-20" logs from 09:20 UTC (summer).
    assert name_utc("RaceBox Track Session on 24-05-2025 11-20.vbo") == _utc(2025, 5, 24, 9, 20)
    # Final Cut keeps the name of the RaceBox CSV, typo and all.
    assert name_utc(r"\\nas\x\RaceBox Track Sessionon 24-05-2025 11-20.csv.mov") == _utc(2025, 5, 24, 9, 20)
    # A copy number after the time is not seconds.
    assert name_utc("RaceBox Track Sessionon 29-06-2025 12-20-2.csv.mov") == _utc(2025, 6, 29, 10, 20)
    assert name_utc("clip 2026-05-15 09.24.07.mov") == _utc(2026, 5, 15, 7, 24, 7)
    assert name_utc("winter 01-02-2026 10-00.mov") == _utc(2026, 2, 1, 9, 0)  # CET: one hour
    for name in ("GX010012.MP4", "IMG_4498.mov", "att.2DBKlezvPTIgF6c2iRHW3TfOAw84ANHXpG6bKi90URA.mp4",
                 "31-02-2025 10-00.mov", "24-05-1904 11-20.mov"):
        assert name_utc(name) is None
    assert local_date_label(name_utc("RaceBox Track Sessionon 15-05-2026 14-41.mov")) == "2026-05-15"


def test_probe_falls_back_to_the_name_only_without_a_metadata_date(tmp_path: Path):
    def make(name, extra=()):
        path = tmp_path / name
        subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=s=160x120:d=1:r=10",
             *extra, "-pix_fmt", "yuv420p", str(path)],
            check=True,
        )
        return path

    bare = make("RaceBox Track Sessionon 24-05-2025 11-20.mov")
    assert probe(bare).creation_utc == _utc(2025, 5, 24, 9, 20)
    dated = make("RaceBox Track Session on 01-08-2025 09-15.mov", ["-metadata", "creation_time=2025-08-01T09:30:00Z"])
    # The metadata's own date wins (its digits are local time, see _creation_utc).
    assert probe(dated).creation_utc == _utc(2025, 8, 1, 7, 30)


def test_scan_only_option():
    args = build_parser().parse_args(["scan", "-o", "out", "in", "--only", "RaceBox Track Session", "--only", "x"])
    assert args.only == ["RaceBox Track Session", "x"]


def test_overlays_with_an_alpha_channel_are_not_scanned(tmp_path: Path, capsys):
    from videobrowser.gopro import group_recordings

    overlay = tmp_path / "RaceBox Track Sessionon 24-05-2025 11-20.csv.mov"
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=black@0.0:s=160x120:d=1:r=10,format=yuva444p",
         "-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le", str(overlay)],
        check=True,
    )
    camera = tmp_path / "GX010001.MP4"
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=s=160x120:d=1:r=10",
         "-pix_fmt", "yuv420p", str(camera)],
        check=True,
    )
    assert probe(overlay).has_alpha and not probe(camera).has_alpha
    found = group_recordings([overlay, camera], input_roots=[tmp_path])
    assert [r.chapters[0].path.name for r in found] == ["GX010001.MP4"]
    assert "not camera footage" in capsys.readouterr().out


def test_scan_only_keeps_every_chapter_of_a_matching_recording(tmp_path: Path, monkeypatch):
    from videobrowser import cli
    from videobrowser.gopro import whole_recordings

    a, b = tmp_path / "day" / "GX011427.MP4", tmp_path / "day" / "GX021427.MP4"
    other_day = tmp_path / "other" / "GX021427.MP4"  # same name, another folder: another recording
    loner, overlay = tmp_path / "day" / "clip.mov", tmp_path / "day" / "RaceBox Track Sessionon 01-08-2025 09-15.mov"
    paths = [a, b, other_day, loner, overlay]
    assert whole_recordings([b], paths) == [a, b]
    assert whole_recordings([overlay], paths) == [overlay]

    class Grouped(Exception):
        pass

    def group(found, input_roots=None):
        raise Grouped(found)

    monkeypatch.setattr(cli, "iter_video_paths", lambda *a, **k: paths)
    monkeypatch.setattr(cli, "group_recordings", group)
    args = build_parser().parse_args(["scan", "-o", str(tmp_path / "out"), str(tmp_path), "--only", "GX021427"])
    try:
        cli.scan_cmd(args)
    except Grouped as got:
        assert got.args[0] == [a, b, other_day]  # chapter 1 comes along
    else:
        raise AssertionError("scan did not group")
