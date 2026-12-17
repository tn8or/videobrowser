import json
import os
import subprocess
from pathlib import Path

import cv2
import pytest

from videobrowser import captions, reels
from videobrowser.cuts import Piece
from videobrowser.ratings import ClipRecord, RatingsDB


def _m(vote=0, model=None, judge=None, kind=None, theme="action", tags=()):
    return {
        "vote": vote, "model_score": model, "tags": list(tags), "theme": theme,
        "judge": None if judge is None else {"score": judge, "kind": kind},
    }


def test_clip_score_takes_both_scores_and_the_vote():
    assert reels.clip_score(_m(model=0.4, judge=8)) == pytest.approx(0.6)
    assert reels.clip_score(_m(model=0.4)) == 0.4
    assert reels.clip_score(_m(judge=7)) == 0.7
    assert reels.clip_score(_m()) is None
    assert reels.clip_score(_m(vote=-1, model=0.9, judge=9)) is None
    assert reels.clip_score(_m(vote=1, model=0.2, judge=2)) == pytest.approx(0.6)
    assert reels.clip_score(_m(vote=1)) == 0.75
    assert reels.clip_score(_m(vote=1, model=0.1, tags=["great"])) == 1.0
    assert reels.clip_score(_m(vote=1, model=0.9, tags=["upside down"])) is None


def test_theme_is_what_claude_saw_else_the_detectors():
    assert reels.theme_of(_m(judge=8, kind="group_battle", theme="corner")) == "grupper"
    assert reels.theme_of(_m(judge=8, kind="unclear", theme="corner")) == "kurver"
    assert reels.theme_of(_m(theme="overtaken")) == "overhalinger"
    assert reels.theme_of(_m(theme="action")) == "blandet"


def _c(key, theme, score, seconds=8.0):
    return reels.ReelClip(key, "2026-08-01", 0.0, theme, score, Piece(Path(f"{key}.mp4"), 0.0, seconds))


def test_plan_by_threshold_and_theme():
    clips = [_c(f"k{i}", "kurver", 0.9 - i / 100) for i in range(8)]
    clips += [_c("o1", "overhalinger", 0.95), _c("o2", "overhalinger", 0.4), _c("g1", "grupper", 0.7), _c("g2", "grupper", 0.6)]
    clips.sort(key=lambda c: -c.score)
    made = {r.name: [c.key for c in r.clips] for r in reels.plan(clips, 0.5, seconds=24)}
    assert made["kurver-01"] == ["k0", "k1", "k2"] and made["kurver-03"] == ["k6", "k7"]
    assert made["grupper-01"] == ["g1", "g2"]
    assert "overhalinger-01" not in made and made["blandet-01"] == ["o1"]  # one over the bar: no series
    assert made["bedste-01"] == ["g1", "k0", "o1"]  # a clip of each theme
    low = {r.name: [c.key for c in r.clips] for r in reels.plan(clips, 0.3, seconds=24)}
    assert low["overhalinger-01"] == ["o1", "o2"]
    assert [r.name for r in reels.plan(clips, 0.5, seconds=24, per_theme=1, themes=["kurver"])] == ["kurver-01"]
    # 8 clips of 8 s in shorts of 56 s: the last one alone is no short.
    assert [r.name for r in reels.plan(clips, 0.5, seconds=56, themes=["kurver"])] == ["kurver-01"]
    assert reels.plan(clips, 0.99) == []


def test_shorts_never_run_over_and_the_best_of_has_every_theme():
    clips = [_c(f"{t}{i}", t, 0.9 - i / 100, 10.0) for t in reels.NAMES for i in range(2)]
    for seconds in (5, 25, 50):
        made = reels.plan(clips, 0.5, seconds=seconds, per_theme=0)
        assert all(r.duration <= seconds + 0.001 for r in made)
        assert {c.theme for c in made[0].clips} == set(reels.NAMES) and made[0].name == "bedste-01"
    piece = reels._shortened(_c("a", "kurver", 0.9, 10.0), 4.0).piece
    assert (piece.start, piece.duration) == (3.0, 4.0)


def test_picked_clips_keep_their_order_and_share_the_time():
    clips = [_c("aa1", "kurver", 0.2, 10.0), _c("ab2", "grupper", 0.9, 10.0)]
    made = reels.pick(clips, ["ab", "aa1"], 50, "x")
    assert [c.key for c in made.clips] == ["ab2", "aa1"] and made.duration == 20
    assert reels.pick(clips, ["ab", "aa"], 10, "x").duration == 10
    for key in ("a", "zz"):
        with pytest.raises(ValueError):
            reels.pick(clips, [key], 50, "x")


def test_captions_wrap_evenly_and_take_turns():
    lines = captions.wrap("one two three four five six seven", len, 30)
    assert lines == ["one two three four", "five six seven"]
    assert captions.wrap("extraordinarily long", len, 5) == ["extraordinarily", "long"]
    assert set(captions.CAPTIONS) == {*reels.NAMES, reels.BEST}
    assert captions.caption_for("kurver", 1) != captions.caption_for("kurver", 0)
    assert [captions.caption_for("kurver", i, ["a", "b"]) for i in range(3)] == ["a", "b", "a"]


def test_caption_is_drawn_inside_the_clear_area(tmp_path):
    import cv2

    for text in [t for texts in captions.CAPTIONS.values() for t in texts]:
        alpha = cv2.imread(str(captions.draw(text, tmp_path / "t.png")), cv2.IMREAD_UNCHANGED)[:, :, 3]
        x, y, w, h = cv2.boundingRect(alpha)
        assert alpha.shape == (1920, 1080) and w > 300
        assert x >= 100 and x + w <= 980 and y >= 1000 and y + h <= 1520


def test_dates_can_be_a_year_or_a_month():
    assert reels._on("2026-08-15", ["2026"]) and reels._on("2026-08-15", ["2026-08"])
    assert reels._on("2026-08-15", ["2025", "2026-08-15"])
    assert not reels._on("2026-08-15", ["2025"]) and not reels._on("unknown", ["2026"])


def test_piece_is_the_moment_inside_its_file():
    m = {"t_start": 100.0, "t_end": 108.0, "utc_start": 1000.0}
    assert reels._piece(m, {"start": 988.0}, Path("a"), 10, 40.0) == Piece(Path("a"), 12.0, 8.0)
    # The file holds the moment alone, the clock has moved 1.7 s since.
    assert reels._piece(m, {"start": 998.3}, Path("a"), 10, 8.0) == Piece(Path("a"), 0.0, 8.0)
    m["t_end"] = 140.0
    assert reels._piece(m, {"start": None}, Path("a"), 10, 40.0) == Piece(Path("a"), 15.0, 10)


def _video(path, color):
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", f"color={color}:s=108x192:r=25:d=2",
         "-pix_fmt", "yuv420p", str(path)], check=True,
    )


def test_reels_command(tmp_path, capsys):
    from videobrowser.cli import main

    out = tmp_path / "out"
    db = RatingsDB.open(Path(os.environ["VIDEOBROWSER_RATINGS"]))
    for i, color in enumerate(("red", "green", "blue")):
        path = out / "vertical" / "2026-08-01" / f"c{i}.mp4"
        _video(path, color)
        key = db.register(ClipRecord(
            date_label="2026-08-01", recording_id=f"GX{i}", recording_duration=600.0, theme="corner",
            t_start=10.0, t_end=12.0, utc_start=1785571200.0 + 100 * i, camera="front", features={},
            heuristic_score=1.0, files=[("vertical", path)],
        ))
        db.vote(key, 1 if i < 2 else -1)
    db.close()
    folder = out / "reels" / "over-60"
    folder.mkdir(parents=True)
    (folder / "kurver-02.mp4").write_bytes(b"an earlier run")
    (folder / "mine.mp4").write_bytes(b"not ours")
    assert main(["reels", "-o", str(out), "--threshold", "60", "--dry-run"]) == 0
    assert "kurver-01: 2 clips, 4 s" in capsys.readouterr().out
    assert not (folder / "kurver-01.mp4").exists()
    assert main(["reels", "-o", str(out), "--threshold", "60"]) == 0
    assert sorted(p.name for p in folder.iterdir()) == ["klip.json", "klip.txt", "kurver-01.mp4", "mine.mp4"]
    seconds = float(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(folder / "kurver-01.mp4")],
        capture_output=True, text=True).stdout)
    assert abs(seconds - 4.0) < 0.2
    # A run for one theme or day leaves the shorts of everything alone.
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    assert main(["reels", "-o", str(out), "--threshold", "60", "--theme", "kurver", "--date", "2026-08-01"]) == 0
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == before
    assert (out / "reels" / "over-60_2026-08-01_kurver" / "kurver-01.mp4").is_file()
    assert main(["reels", "-o", str(out), "--date", "2026", "--dry-run"]) == 0
    assert "kurver-01: 2 clips" in capsys.readouterr().out
    # Text below the middle, the rest of the picture as it was.
    def frame(path):
        cap = cv2.VideoCapture(str(path))
        ok, picture = cap.read()
        assert ok
        return picture

    picked = out / "reels" / "udvalgt"
    key = next(iter(json.loads((folder / "klip.json").read_text(encoding="utf-8")).values()))[0]
    run = ["reels", "-o", str(out), "--clip", key[:8]]
    assert main([*run, "--name", "bare"]) == 0
    assert main([*run, "--name", "text", "--caption", "Hello there"]) == 0
    assert sorted(p.name for p in picked.iterdir()) == ["bare.mp4", "text.mp4"]
    changed = cv2.absdiff(frame(picked / "bare.mp4"), frame(picked / "text.mp4")).max(axis=2) > 60
    assert changed[1350:1520].any() and not changed[:1300].any()
    assert main(["reels", "-o", str(out), "--clip", "nope"]) == 1
    assert main([*run, "--date", "2026"]) == 2
    assert main([*run, "--name", "../x"]) == 2
    assert main(["reels", "-o", str(out), "--date", "../2026"]) == 2
    assert main(["reels", "-o", str(out), "--threshold", "160"]) == 2
