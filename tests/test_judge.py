import json
from types import SimpleNamespace

import cv2
import numpy as np

from videobrowser import judge, learn
from videobrowser.ratings import ClipRecord, RatingsDB


def _video(path, seconds=2.0, fps=10, size=(320, 180)):
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for i in range(int(seconds * fps)):
        frame = np.full((size[1], size[0], 3), (i * 7) % 255, dtype=np.uint8)
        out.write(frame)
    out.release()
    return path


def _rec(n, day, path=None):
    return ClipRecord(
        date_label=day, recording_id=f"GX{n:06d}", recording_duration=600.0, theme="action",
        t_start=10.0, t_end=18.0, utc_start=1785571200.0 + n, camera="front",
        features={"riders": n % 3}, heuristic_score=1.0, files=[("short", str(path))] if path else [],
    )


class FakeMessages:
    def __init__(self, answer=None, stop="end_turn"):
        self.calls = []
        self.answer = answer
        self.stop = stop

    def create(self, **params):
        self.calls.append(params)
        text = json.dumps(self.answer) if self.answer is not None else ""
        return SimpleNamespace(
            stop_reason=self.stop,
            content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)],
            usage=SimpleNamespace(input_tokens=2000, output_tokens=300),
        )


def _answer(score=8, **labels):
    out = {"score": score, "kind": "overtaking", "reason": "a pass up close"}
    out.update({name: False for name in judge.LABELS})
    out.update(labels)
    return out


def test_frame_times_spread_inside_the_clip():
    assert judge.frame_times(8.0, 4) == [1.0, 3.0, 5.0, 7.0]
    assert judge.frame_times(0.0) == [0.0]


def test_read_frames_scales_down(tmp_path):
    path = _video(tmp_path / "a.mp4", size=(1280, 720))
    frames, duration = judge.read_frames(path, n=4, side=640)
    assert len(frames) == 4 and abs(duration - 2.0) < 0.2
    assert all(max(w, h) == 640 for _, _, w, h in frames)
    assert frames[0][1][:2] == b"\xff\xd8"  # JPEG


def test_request_has_images_before_the_question_and_a_schema():
    req = judge.request("claude-haiku-5-5", [(1.0, b"jpg", 640, 360), (3.0, b"jpg", 640, 360)])
    content = req["messages"][0]["content"]
    assert [c["type"] for c in content] == ["text", "image", "text", "image", "text"]
    fmt = req["output_config"]["format"]
    assert fmt["type"] == "json_schema" and set(judge.LABELS) <= set(fmt["schema"]["required"])
    assert "thinking" not in req and "tool_choice" not in req


def test_parse_handles_refusal_and_clamps():
    ok, err = judge.parse(FakeMessages(_answer(14)).create())
    assert err is None and ok["score"] == 10
    none, err = judge.parse(FakeMessages(None, stop="refusal").create())
    assert none is None and err == "refused"


def test_run_stores_answers_once_and_learn_sees_them(tmp_path):
    db = RatingsDB.open(tmp_path / "r.sqlite")
    keys = []
    for i in range(3):
        keys.append(db.register(_rec(i, "2026-08-01", _video(tmp_path / f"{i}.mp4"))))
    db.register(_rec(9, "2026-08-01"))  # no file: skipped
    db.vote(keys[0], 1)
    items, missing = judge.todo(db, "claude-haiku-5-5")
    assert len(items) == 3 and missing == 1 and items[0].key == keys[0]  # voted first
    fake = SimpleNamespace(messages=FakeMessages(_answer(8, overtake=True)))
    result = judge.run(db, fake, "claude-haiku-5-5", items, workers=2, log=lambda *_: None)
    assert result["judged"] == 3 and result["failed"] == 0 and result["usd"] > 0
    assert len(fake.messages.calls) == 3
    # Cached: nothing left to judge with that model and prompt.
    assert judge.todo(db, "claude-haiku-5-5")[0] == []
    assert len(judge.todo(db, "claude-sonnet-5-5")[0]) == 3
    # A rescan rewrites the features; the answer still reaches learn.py.
    db.register(_rec(0, "2026-08-01", tmp_path / "0.mp4"))
    feats, *_ = learn.training_rows(db)
    assert feats[0]["judge_score"] == 0.8 and feats[0]["judge_overtake"] == 1.0
    assert learn.vectorize(feats[0])["judge_score"] == 0.8


def test_budget_is_not_exceeded_by_queued_calls(tmp_path):
    db = RatingsDB.open(tmp_path / "r.sqlite")
    video = _video(tmp_path / "a.mp4", seconds=0.5)
    for i in range(20):
        db.register(_rec(i, "2026-08-01", video))
    items, _ = judge.todo(db, "claude-sonnet-5-5")
    # Each call is $0.007 with Sonnet prices.
    for budget in (0.05, 0.02):
        fake = SimpleNamespace(messages=FakeMessages(_answer()))
        result = judge.run(db, fake, "claude-sonnet-5-5", items, workers=4, budget_usd=budget, log=lambda *_: None)
        assert 0 < len(fake.messages.calls) < 20
        assert result["usd"] <= budget


def test_failures_are_stored_not_raised(tmp_path):
    db = RatingsDB.open(tmp_path / "r.sqlite")
    db.register(_rec(0, "2026-08-01", _video(tmp_path / "0.mp4")))
    items, _ = judge.todo(db, "claude-haiku-5-5")
    fake = SimpleNamespace(messages=FakeMessages(None, stop="max_tokens"))
    result = judge.run(db, fake, "claude-haiku-5-5", items, log=lambda *_: None)
    assert result["failed"] == 1
    assert len(judge.todo(db, "claude-haiku-5-5")[0]) == 1  # tried again next run


def test_a_failed_rejudge_keeps_the_old_answer(tmp_path):
    db = RatingsDB.open(tmp_path / "r.sqlite")
    key = db.register(_rec(0, "2026-08-01", _video(tmp_path / "0.mp4")))
    for fake in (FakeMessages(_answer(8)), FakeMessages(None, stop="max_tokens")):
        items, _ = judge.todo(db, "claude-haiku-5-5", force=True)
        judge.run(db, SimpleNamespace(messages=fake), "claude-haiku-5-5", items, log=lambda *_: None)
    assert judge.answers(db.conn)[key]["score"] == 8
    # A good answer still replaces the old one.
    items, _ = judge.todo(db, "claude-haiku-5-5", force=True)
    judge.run(db, SimpleNamespace(messages=FakeMessages(_answer(3))), "claude-haiku-5-5", items, log=lambda *_: None)
    assert judge.answers(db.conn)[key]["score"] == 3


def test_answers_come_from_one_model():
    import sqlite3

    conn = sqlite3.connect(":memory:")
    judge.ensure_table(conn)
    for model, score in (("claude-haiku-5-5", 2), ("claude-sonnet-5-5", 9)):
        conn.execute(
            "INSERT INTO judgments(clip_key, model, prompt_version, answer, judged_at) VALUES (?, ?, ?, ?, 'x')",
            ("k", model, judge.PROMPT_VERSION, json.dumps(_answer(score))),
        )
    assert judge.answers(conn)["k"]["score"] == 9  # a tie: Sonnet
    assert judge.answers(conn, "claude-haiku-5-5")["k"]["score"] == 2
    conn.execute(
        "INSERT INTO judgments(clip_key, model, prompt_version, answer, judged_at) VALUES (?, ?, ?, ?, 'x')",
        ("k2", "claude-haiku-5-5", judge.PROMPT_VERSION, json.dumps(_answer(4))),
    )
    # Haiku judged more: its answers only, never a mix of the two.
    assert {k: a["score"] for k, a in judge.answers(conn).items()} == {"k": 2, "k2": 4}
    assert judge.answers(sqlite3.connect(":memory:")) == {}


def test_estimate_without_a_key(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    item = judge.Todo("k", "action", _video(tmp_path / "a.mp4", size=(640, 360)), True)
    est = judge.estimate([item] * 100, "claude-haiku-5-5")
    assert est["moments"] == 100 and 0 < est["usd"] < 1
