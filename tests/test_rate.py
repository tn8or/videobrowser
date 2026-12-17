import json
import os
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from videobrowser.cli import main
from videobrowser.rate import list_moments, make_server
from videobrowser.ratings import ClipRecord, RatingsDB


def _record(tmp_path, t_start, theme, files, rid="GX010001", why=()):
    return ClipRecord(
        date_label="2026-08-01", recording_id=rid, recording_duration=600.0, theme=theme,
        t_start=t_start, t_end=t_start + 8, utc_start=1785571200.0 + t_start, camera="front+rear",
        features={"riders": 2}, heuristic_score=t_start / 10, files=files, why=list(why),
    )


@pytest.fixture
def setup(tmp_path):
    db_path = Path(os.environ["VIDEOBROWSER_RATINGS"])
    out = tmp_path / "out"
    short = out / "shorts" / "2026-08-01" / "action-01"
    short.mkdir(parents=True)
    vdir = out / "vertical" / "2026-08-01"
    vdir.mkdir(parents=True)
    front, rear = short / "01a_front.mp4", short / "01b_rear.mp4"
    front.write_bytes(bytes(range(256)) * 4)
    rear.write_bytes(b"rear")
    vertical = vdir / "GX010001_00010_x.mp4"
    vertical.write_bytes(b"vertical")
    later_file = vdir / "GX010001_00100_x.mp4"
    later_file.write_bytes(b"later vertical")
    db = RatingsDB.open(db_path)
    moment = db.register(_record(tmp_path, 10.0, "overtake",
                                 [("short", front), ("short", rear), ("vertical", vertical)],
                                 why=["2 rider(s) in view", "GPS 92 km/h"]))
    clip = db.register(_record(tmp_path, 9.0, "clip", [("vertical", vertical)]))
    gone = db.register(_record(tmp_path, 200.0, "duel", [("short", short / "missing.mp4")]))
    later = db.register(_record(tmp_path, 100.0, "clip", [("vertical", later_file)]))
    db.close()
    return db_path, out, {"moment": moment, "clip": clip, "gone": gone, "later": later, "front": front}


def test_list_moments_shows_existing_files_best_kind_first(setup):
    db_path, out, keys = setup
    db = RatingsDB.open(db_path)
    moments = list_moments(db)
    # Time order; missing file left out; the vertical clip of the same
    # footage folds into the moment that shows more cameras.
    assert [m["key"] for m in moments] == [keys["moment"], keys["later"]]
    m = moments[0]
    assert m["also"] == [keys["clip"]] and m["themes"] == ["overtake", "clip"]
    assert [f["kind"] for f in m["files"]] == ["short", "short"]  # the short's pieces beat the vertical
    assert m["why"] == ["2 rider(s) in view", "GPS 92 km/h"]
    assert [x["key"] for x in list_moments(db, order="score")] == [keys["later"], keys["moment"]]
    assert [x["key"] for x in list_moments(db, theme="overtake")] == [keys["moment"]]
    assert list_moments(db, day="2026-08-02") == []
    assert list_moments(db, under=out / "vertical") and all(
        f["kind"] == "vertical" for x in list_moments(db, under=out / "vertical") for f in x["files"]
    )
    db.vote(keys["moment"], 1)  # also reaches the overlapping vertical clip
    assert [x["key"] for x in list_moments(db, unrated=True)] == [keys["later"]]
    db.close()


@pytest.fixture
def server(setup):
    db_path, out, keys = setup
    srv = make_server(port=0, db_path=db_path, tags=["wheelie"])
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", keys
    srv.shutdown()
    srv.server_close()


def _get(url, headers=None):
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers or {})) as r:
        return r.status, dict(r.headers), r.read()


def _post(url, data, content_type="application/json"):
    req = urllib.request.Request(url, data=json.dumps(data).encode(), method="POST",
                                 headers={"Content-Type": content_type})
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())


def test_server_page_moments_files_and_votes(server):
    base, keys = server
    status, headers, body = _get(base + "/")
    assert status == 200 and b"Rate moments" in body and b"http" not in body.split(b"<script>")[1]  # offline
    facets = json.loads(_get(base + "/api/facets")[2])
    assert facets["days"] == ["2026-08-01"] and "wheelie" in facets["tags"] and "great" in facets["tags"]
    moments = json.loads(_get(base + "/api/moments?unrated=1&order=time")[2])
    assert moments[0]["key"] == keys["moment"]
    # Files by number, with byte ranges for Safari and seeking.
    status, headers, body = _get(f"{base}/file/{keys['moment']}/0", {"Range": "bytes=10-19"})
    assert status == 206 and body == bytes(range(10, 20)) and headers["Content-Range"] == "bytes 10-19/1024"
    assert _get(f"{base}/file/{keys['moment']}/0")[2] == keys["front"].read_bytes()
    with pytest.raises(urllib.error.HTTPError) as err:
        _get(f"{base}/file/{keys['moment']}/9")
    assert err.value.code == 404
    with pytest.raises(urllib.error.HTTPError) as err:
        _get(f"{base}/file/{keys['gone']}/0")
    assert err.value.code == 404
    # A vote with tags reaches the same footage in the other outputs.
    result = _post(base + "/api/vote", {"key": keys["moment"], "vote": 1, "tags": ["great", "wheelie"]})
    assert result["keys"][0] == keys["moment"] and keys["clip"] in result["keys"]
    assert result["stats"]["up"] == 2
    assert [m["key"] for m in json.loads(_get(base + "/api/moments?unrated=1")[2])] == [keys["later"]]
    db = RatingsDB.open(Path(os.environ["VIDEOBROWSER_RATINGS"]))
    assert json.loads(db.latest_vote(keys["moment"])["tags"]) == ["great", "wheelie"]
    db.close()


def test_server_refuses_forms_bad_votes_and_foreign_hosts(server):
    base, keys = server
    for data, ctype, code in (
        ({"key": keys["moment"], "vote": 1}, "application/x-www-form-urlencoded", 415),
        ({"key": keys["moment"], "vote": 5}, "application/json", 400),
        ({"key": "nope", "vote": 1}, "application/json", 404),
        ({"vote": 1}, "application/json", 400),
    ):
        with pytest.raises(urllib.error.HTTPError) as err:
            _post(base + "/api/vote", data, ctype)
        assert err.value.code == code
    with pytest.raises(urllib.error.HTTPError) as err:
        _get(base + "/api/moments", {"Host": "evil.example:8765"})
    assert err.value.code == 403


def test_vote_and_stats_commands(setup, capsys):
    db_path, out, keys = setup
    assert main(["vote", str(keys["front"]), "down", "--tag", "boring"]) == 0
    assert "down: 01a_front.mp4 (and 1 clip(s) of the same footage)" in capsys.readouterr().out
    db = RatingsDB.open(db_path)
    latest = db.latest_vote(keys["moment"])
    assert latest["vote"] == -1 and json.loads(latest["tags"]) == ["boring"]
    db.close()
    assert main(["ratings", "stats"]) == 0
    assert "4 moments, 0 up, 2 down" in capsys.readouterr().out
    assert main(["vote", str(out / "nothing.mp4"), "up"]) == 1


def _m(key, score, model=None):
    return {"key": key, "score": score, "model_score": model, "day": "2026-08-01", "utc_start": 0.0}


def test_draw_round_spreads_at_random_across_the_score():
    import random

    from videobrowser.rate import draw_round

    moments = [_m(f"k{n:02d}", float(n)) for n in range(150)]
    drawn = draw_round(moments, size=15, rng=random.Random(1))
    assert len(drawn) == 15 and len({m["key"] for m in drawn}) == 15
    # One from each tenth-wide band of the score (150 / 15 = 10 per band).
    assert sorted(int(m["score"]) // 10 for m in drawn) == list(range(15))
    by_key = {m["key"]: m["bucket"] for m in drawn}
    assert all(by_key[m["key"]] == ("high" if m["score"] >= 100 else "low" if m["score"] < 50 else "medium")
               for m in drawn)
    # Not always the same moments, nor best first.
    other = draw_round(moments, size=15, rng=random.Random(2))
    assert {m["key"] for m in other} != {m["key"] for m in drawn}
    assert [m["score"] for m in drawn] != sorted((m["score"] for m in drawn), reverse=True)
    # The learned score wins over the hand-tuned one once there is one.
    flipped = [_m("a", 9.0, model=0.1), _m("b", 1.0, model=0.9), _m("c", 5.0, model=0.5)]
    buckets = {m["key"]: m["bucket"] for m in draw_round(flipped, size=3)}
    assert buckets == {"b": "high", "c": "medium", "a": "low"}
    # Fewer than a round: each moment once.
    few = draw_round([_m(f"k{n}", float(n)) for n in range(7)], size=15)
    assert sorted(m["key"] for m in few) == [f"k{n}" for n in range(7)]


def _d(key, day, score):
    return {"key": key, "score": score, "model_score": None, "day": day, "utc_start": 0.0, "vote": 0}


def test_rounds_go_to_the_days_where_a_vote_teaches_most():
    import random

    from videobrowser.rate import draw_round

    days = {"fresh": 40, "thin": 40, "done": 40, "downs": 40}
    moments = [_d(f"{d}{n}", d, float(n)) for d in days for n in range(40)]
    votes = {"thin": (2, 2), "done": (30, 30), "downs": (1, 25)}
    totals = {d: 0 for d in days}
    for seed in range(20):
        drawn = draw_round(moments, size=15, rng=random.Random(seed), votes=votes)
        assert len(drawn) == 15 and len({m["key"] for m in drawn}) == 15
        for m in drawn:
            totals[m["day"]] += 1
        per_day = {d: sum(m["day"] == d for m in drawn) for d in days}
        assert max(per_day.values()) < 15  # no day takes the whole round
        # The day with only downs draws from its better-scoring part, to find the ups.
        assert all(m["score"] >= 40 * 2 // 5 for m in drawn if m["day"] == "downs")
        assert all(m["day_note"].startswith(m["day"]) for m in drawn)
    assert totals["fresh"] > totals["thin"] > totals["done"]
    assert totals["downs"] > totals["done"]
    # Without vote counts every day is new: a spread, and every moment at most once.
    assert len(draw_round(moments, size=15, rng=random.Random(1))) == 15


def test_rounds_prefer_moments_claude_and_the_score_disagree_on():
    import random

    from videobrowser.rate import draw_round

    moments = [{**_m(f"k{n:02d}", 0.0, model=0.5 + n / 1000), "judge": {"score": 5}} for n in range(45)]
    for n in (1, 16, 31):
        moments[n]["judge"] = {"score": 10}
    hits = sum(m["judge"]["score"] == 10 for s in range(50) for m in draw_round(moments, size=3, rng=random.Random(s)))
    # At random each of the three comes up in 1 of 15; as one of three drawn, in 3 of 15.
    assert hits > 20


def test_very_low_judged_moments_are_not_asked():
    from videobrowser.rate import worth_asking

    assert worth_asking({"theme": "action", "judge": None})
    assert worth_asking({"theme": "action", "judge": {"score": 2}})
    assert not worth_asking({"theme": "action", "judge": {"score": 1}})
    assert worth_asking({"theme": "action", "themes": ["action", "crash"], "judge": {"score": 0}})


def test_server_leaves_low_judged_moments_out_of_rounds_only(server):
    from videobrowser import judge
    from videobrowser.ratings import RatingsDB

    base, keys = server
    db = RatingsDB.open()
    judge.ensure_table(db.conn)
    db.conn.execute(
        "INSERT INTO judgments(clip_key, model, prompt_version, answer, judged_at) VALUES (?, ?, ?, ?, 'x')",
        (keys["later"], judge.DEFAULT_MODEL, judge.PROMPT_VERSION, json.dumps({"score": 1})),
    )
    db.conn.commit()
    db.close()
    assert [m["key"] for m in json.loads(_get(base + "/api/moments")[2])] == [keys["moment"]]
    assert keys["later"] in {m["key"] for m in json.loads(_get(base + "/api/moments?order=time")[2])}


def test_day_votes_counts_ups_and_downs_per_day():
    from videobrowser.rate import day_votes

    rows = [{"day": "a", "vote": 1}, {"day": "a", "vote": -1}, {"day": "a", "vote": -1},
            {"day": "b", "vote": 0}, {"day": "c", "vote": 1}]
    assert day_votes(rows) == {"a": (1, 2), "b": (0, 0), "c": (1, 0)}


def test_server_rounds_and_reweigh(server):
    base, keys = server
    drawn = json.loads(_get(base + "/api/moments")[2])  # rounds by default, unrated only
    drawn.sort(key=lambda m: m["bucket"])  # a round comes in random order
    assert [m["bucket"] for m in drawn] == ["high", "low"]
    assert [m["key"] for m in drawn] == [keys["later"], keys["moment"]]
    result = _post(base + "/api/reweigh", {})
    assert result["ok"] and result["done"]
    for m in drawn:
        _post(base + "/api/vote", {"key": m["key"], "vote": -1, "tags": []})
    assert json.loads(_get(base + "/api/moments?order=rounds")[2]) == []


@pytest.mark.parametrize("error", [ConnectionAbortedError, ConnectionResetError, BrokenPipeError])
def test_a_dropped_video_stream_is_not_an_error(setup, error):
    """The browser drops a stream when it moves to the next clip or seeks; on
    Windows that is WinError 10053, which used to print a traceback per clip."""
    db_path, out, keys = setup
    srv = make_server(port=0, db_path=db_path)
    try:
        handler = srv.RequestHandlerClass.__new__(srv.RequestHandlerClass)
        handler.headers = {}
        handler.send_response = handler.send_header = handler.end_headers = lambda *a: None

        class Dropped:
            def write(self, data):
                raise error

        handler.wfile = Dropped()
        handler.close_connection = False
        handler._send_file(keys["front"])  # no exception
        assert handler.close_connection
    finally:
        srv.server_close()


def test_a_moment_in_two_shorts_shows_its_clip_once(setup, tmp_path):
    import shutil

    db_path, out, keys = setup
    front = keys["front"]
    other = out / "shorts" / "2026-08-01" / "indhentninger-01"
    other.mkdir(parents=True)
    copy = other / "03_front.mp4"
    shutil.copy2(front, copy)  # as collect_short copies the scan clip
    db = RatingsDB.open(db_path)
    db.conn.execute(
        "INSERT INTO clip_files (clip_key, machine_id, kind, path) VALUES (?, ?, 'short', ?)",
        (keys["moment"], db.machine_id, str(copy)),
    )
    db.conn.commit()
    [m] = [m for m in list_moments(db) if m["key"] == keys["moment"]]
    names = [f["name"] for f in m["files"]]
    assert names.count("01a_front.mp4") + names.count("03_front.mp4") == 1
    assert "01b_rear.mp4" in names  # another camera still shows
    db.close()


def test_files_carry_their_start_for_playing_cameras_in_step(tmp_path):
    import sqlite3

    db_path = tmp_path / "old.sqlite"
    # A database from before file starts: clip_files without the column.
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE clip_files (clip_key TEXT NOT NULL, machine_id TEXT NOT NULL, "
                 "kind TEXT NOT NULL, path TEXT NOT NULL, PRIMARY KEY (clip_key, machine_id, kind, path))")
    conn.commit()
    conn.close()
    rear, front = tmp_path / "01a_rear.mp4", tmp_path / "01b_front.mp4"
    rear.write_bytes(b"rear")
    front.write_bytes(b"front!")
    db = RatingsDB.open(db_path)
    key = db.register(_record(tmp_path, 44.0, "overtaken", [("short", rear, 1040.0), ("short", front, None)]))
    # A later run knows the front file's start too.
    db.register(_record(tmp_path, 44.0, "overtaken", [("short", front, 1049.7)]))
    [m] = [m for m in list_moments(db) if m["key"] == key]
    assert {f["name"]: f["start"] for f in m["files"]} == {"01a_rear.mp4": 1040.0, "01b_front.mp4": 1049.7}
    db.close()


def _sync_play_source() -> str:
    """The page's syncPlay, plus the raf handle it closes over."""
    from videobrowser.rate import PAGE

    start = PAGE.index("let syncRaf = 0;")
    end = PAGE.index("function show()")
    return PAGE[start:end]


def test_ended_clip_does_not_restart_the_shared_clock(tmp_path):
    """The shorter camera of a moment ends while the shared clock is still
    inside it (playback runs up to 0.3 s ahead of the clock). play() on an
    ended video seeks to 0, and that seek used to be read as a scrub, so
    every camera jumped back to the start of the moment."""
    import shutil
    import subprocess
    import textwrap

    node = os.environ.get("NODE_BIN") or shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    script = textwrap.dedent(
        r"""
        const source = require('fs').readFileSync(process.argv[1], 'utf8');
        let now = 0;
        globalThis.performance = { now: () => now };
        let scheduled = null;
        globalThis.cancelAnimationFrame = () => { scheduled = null; };
        globalThis.requestAnimationFrame = (fn) => { scheduled = fn; return 1; };

        function makeVideo(duration) {
          return {
            duration, _t: 0, paused: true, ended: false, loop: true,
            listeners: [],
            addEventListener(_ev, fn) { this.listeners.push(fn); },
            get currentTime() { return this._t; },
            set currentTime(t) {
              this._t = t;
              this.ended = false;
              for (const fn of this.listeners) fn();
            },
            play() {
              // HTML: play() after ended seeks to the earliest position.
              if (this.ended) this.currentTime = 0;
              this.paused = false;
              return Promise.resolve();
            },
            pause() { this.paused = true; },
          };
        }
        eval(source + "\nglobalThis.syncPlay = syncPlay;");
        const rear = makeVideo(4);   // starts 1 s earlier, ends first
        const front = makeVideo(6);
        syncPlay([rear, front], [10, 11]);
        now = 3800;                   // shared clock 3.8 s; rear has hit its end
        rear._t = 4; rear.ended = true; rear.paused = true;
        front._t = 2.8; front.paused = false;
        scheduled();
        if (rear.currentTime < 1) throw new Error('rear restarted at ' + rear.currentTime);
        if (front.currentTime < 2) throw new Error('front jumped to ' + front.currentTime);
        // The clock keeps running: a moment later the front is still in its span.
        now = 4500;
        front._t = 3.5;
        scheduled();
        if (rear.currentTime < 1) throw new Error('rear restarted later at ' + rear.currentTime);
        if (Math.abs(front.currentTime - 3.5) > 0.3) throw new Error('front left its place at ' + front.currentTime);
        // A real scrub still moves the shared clock.
        now = 4500;
        rear.currentTime = 1.2;       // ours is 0: the viewer
        scheduled();
        // rear at 1.2 s of itself; front starts 1 s later, so it is at 0.2 s.
        if (Math.abs(front.currentTime - 0.2) > 0.3) throw new Error('scrub did not follow: front ' + front.currentTime);
        """
    )
    source = tmp_path / "syncplay.js"
    source.write_text(_sync_play_source(), encoding="utf-8")
    proc = subprocess.run([node, "-e", script, str(source)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_moments_sharing_a_copied_scan_clip_show_once_and_share_a_vote(tmp_path):
    """A short copies the whole scan clip for each moment in it, so moments
    a few seconds apart (384, 391, 394 s) show the same file: one entry, and
    a vote on it reaches them all."""
    import shutil

    db_path = Path(os.environ["VIDEOBROWSER_RATINGS"])
    scan_clip = tmp_path / "scan.mp4"
    scan_clip.write_bytes(b"one long scan clip")
    db = RatingsDB.open(db_path)
    keys = []
    for n, (t, theme) in enumerate(((384.0, "action"), (391.0, "kneepuck"), (394.0, "duel"))):
        folder = tmp_path / f"short-{n}"
        folder.mkdir()
        copy = folder / f"0{n}_front.mp4"
        shutil.copy2(scan_clip, copy)
        record = _record(tmp_path, t, theme, [("short", copy)])
        record.t_end = t + 3  # no overlap in time
        keys.append(db.register(record))
    other = tmp_path / "other.mp4"
    other.write_bytes(b"different footage")
    lone = db.register(_record(tmp_path, 395.0, "action", [("vertical", other)], rid="GH010002"))
    [one, two] = list_moments(db)
    assert one["key"] == keys[2] and sorted(one["also"]) == sorted(keys[:2])  # best score shown
    assert set(one["themes"]) == {"action", "kneepuck", "duel"}
    assert two["key"] == lone
    assert [m["key"] for m in list_moments(db, theme="kneepuck")] == [keys[2]]  # any of its themes finds it
    # A vote on one of them alone (the vote command) rates the footage.
    db.vote(keys[0], 1)
    assert [m["key"] for m in list_moments(db, unrated=True)] == [lone]
    assert list_moments(db)[0]["vote"] == 1
    db.close()
    # The page's vote reaches the whole group, worked out by the server:
    # keys the page sends along are not taken.
    srv = make_server(port=0, db_path=db_path, tags=[])
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        result = _post(f"http://127.0.0.1:{srv.server_address[1]}/api/vote",
                       {"key": keys[2], "vote": -1, "tags": [], "also": [lone]})
    finally:
        srv.shutdown()
        srv.server_close()
    assert sorted(result["keys"]) == sorted(keys)


def test_same_size_and_mtime_do_not_merge_different_clips(tmp_path):
    """Two cuts written on one timestamp tick (or copied off a camera card,
    whose clock steps in 2 s) share a size and an mtime without being the
    same pictures. A vote must not land on both."""
    db = RatingsDB.open(Path(os.environ["VIDEOBROWSER_RATINGS"]))
    paths = []
    for n, t in enumerate((10.0, 80.0)):
        f = tmp_path / f"cut-{n}.mp4"
        f.write_bytes(b"different-clip-%d" % n)
        paths.append(f)
        record = _record(tmp_path, t, "action", [("short", f)])
        record.t_end = t + 6
        db.register(record)
    ns = paths[0].stat().st_mtime_ns
    os.utime(paths[1], ns=(ns, ns))
    assert paths[0].stat().st_size == paths[1].stat().st_size
    assert paths[0].stat().st_mtime_ns == paths[1].stat().st_mtime_ns
    moments = list_moments(db)
    assert len(moments) == 2 and all(m["also"] == [] for m in moments)
    db.close()


def test_moments_a_few_seconds_apart_on_one_recording_show_once(tmp_path):
    """Cut from the source, so no shared file: two 6 s action windows 3 s
    apart (121 and 124 s), and a kneepuck at 0-1.9 s beside one at 1-4.5 s."""
    db = RatingsDB.open(Path(os.environ["VIDEOBROWSER_RATINGS"]))
    for n, (t, end, theme) in enumerate(
        ((121.0, 127.0, "action"), (124.0, 130.0, "action"), (0.0, 1.9, "kneepuck"), (1.0, 4.5, "kneepuck"),
         (140.0, 146.0, "action"))
    ):
        f = tmp_path / f"cut-{n}.mp4"
        f.write_bytes(b"cut %d" % n)
        record = _record(tmp_path, t, theme, [("short", f)])
        record.t_end = end
        db.register(record)
    assert [(m["t_start"], len(m["also"])) for m in list_moments(db)] == [(1.0, 1), (124.0, 1), (140.0, 0)]
    db.close()


_UTC = iter(range(1, 10_000))


def _pm(key, day, score, vote=0, picture=None, utc=None):
    utc = utc if utc is not None else 1000.0 * next(_UTC)  # apart unless given
    return {"key": key, "day": day, "model_score": score, "score": None, "vote": vote, "also": [],
            "utc_start": utc, "t_start": 0.0, "t_end": 8.0,
            "features": {"picture": picture} if picture else {}}


def test_draw_pairs_picks_close_scores_within_a_day_and_new_pictures():
    import random

    import numpy as np

    from videobrowser.pictures import pack
    from videobrowser.rate import draw_pairs, novelty

    e = np.eye(4, dtype=np.float32)
    moments = [
        _pm("a", "d1", 0.50), _pm("b", "d1", 0.51), _pm("c", "d1", 0.90), _pm("d", "d1", 0.10),
        _pm("x", "d2", 0.505),  # close to a and b, but another day
        _pm("v", "d3", 0.2, vote=1, picture=pack(e[0])),
        _pm("n1", "d3", 0.30, picture=pack(e[1])), _pm("n2", "d3", 0.45, picture=pack(e[2])),
        _pm("o1", "d3", 0.36, picture=pack(e[0])), _pm("o2", "d3", 0.40, picture=pack(e[0])),
    ]
    assert novelty(moments)["n1"] == pytest.approx(1.0) and novelty(moments)["o1"] == pytest.approx(0.0)
    pairs = draw_pairs(moments, rng=random.Random(0))
    got = {frozenset((p["a"]["key"], p["b"]["key"])) for p in pairs}
    assert frozenset("ab") in got
    assert all(p["a"]["day"] == p["b"]["day"] for p in pairs)
    # Two unlike-anything pictures 0.15 apart beat two familiar ones 0.04 apart.
    first_d3 = next(p for p in sorted(pairs, key=lambda p: p["gap"] - 0.5 * p["novelty"]) if p["a"]["day"] == "d3")
    assert {first_d3["a"]["key"], first_d3["b"]["key"]} == {"n1", "n2"}
    # Each moment once; pairs compared before are not asked again.
    keys = [k for p in pairs for k in (p["a"]["key"], p["b"]["key"])]
    assert len(keys) == len(set(keys))
    again = draw_pairs(moments, compared={frozenset("ab")}, rng=random.Random(0))
    assert frozenset("ab") not in {frozenset((p["a"]["key"], p["b"]["key"])) for p in again}
    # Not asked: two moments the votes already order, or the same seconds twice.
    ordered = [_pm("u", "d", 0.5, vote=1), _pm("w", "d", 0.5, vote=-1)]
    assert draw_pairs(ordered) == []
    copies = [_pm("p", "d", 0.5, utc=500.0), _pm("q", "d", 0.5, utc=504.0)]
    assert draw_pairs(copies) == []


def test_server_pairs_and_compare(server):
    base, keys = server
    pairs = json.loads(_get(base + "/api/pairs")[2])
    assert len(pairs) == 1 and {pairs[0]["a"]["key"], pairs[0]["b"]["key"]} == {keys["moment"], keys["later"]}
    result = _post(base + "/api/compare", {"a": keys["moment"], "b": keys["later"], "result": 1})
    assert result["ok"] and result["stats"]["pairs"] == 1
    assert json.loads(_get(base + "/api/pairs")[2]) == []  # nothing left to ask
    for data, code in (({"a": keys["moment"], "b": keys["later"], "result": 3}, 400),
                       ({"a": keys["moment"], "b": "nope", "result": 1}, 404),
                       ({"a": keys["moment"]}, 400)):
        with pytest.raises(urllib.error.HTTPError) as err:
            _post(base + "/api/compare", data)
        assert err.value.code == code
    assert b'value="pairs"' in _get(base + "/")[2]


def test_a_skipped_pair_is_not_asked_again_while_the_server_runs(server):
    base, keys = server
    pair = json.loads(_get(base + "/api/pairs")[2])[0]
    assert _post(base + "/api/skip", {"a": pair["a"]["key"], "b": pair["b"]["key"]})["ok"]
    assert json.loads(_get(base + "/api/pairs")[2]) == []
    with pytest.raises(urllib.error.HTTPError) as err:
        _post(base + "/api/skip", {"a": "x"})
    assert err.value.code == 400
    db = RatingsDB.open(Path(os.environ["VIDEOBROWSER_RATINGS"]))
    assert db.stats()["pairs"] == 0  # a skip is not an answer
    db.close()


def test_novelty_compares_only_vectors_of_one_picture_model():
    from videobrowser.pictures import pack
    from videobrowser.rate import novelty

    e4, e8 = np.eye(4), np.eye(8)
    moments = [
        {"key": "v1", "vote": 1, "features": {"picture": pack(e4[0])}},
        {"key": "v2", "vote": -1, "features": {"picture": pack(e4[1])}},
        {"key": "wide", "vote": 1, "features": {"picture": pack(e8[0]), "picture_model": "big:weights"}},
        {"key": "same", "vote": 1, "features": {"picture": pack(e4[2]), "picture_model": "other:weights"}},
        {"key": "c", "vote": 0, "features": {"picture": pack(e4[0])}},
        {"key": "c_other", "vote": 0, "features": {"picture": pack(e4[0]), "picture_model": "other:weights"}},
    ]
    found = novelty(moments)  # used to crash stacking 4- and 8-wide vectors
    assert found["c"] == pytest.approx(0.0) and set(found) == {"v1", "v2", "c"}


def test_a_piece_cut_anew_for_each_short_shows_once(tmp_path):
    db = RatingsDB.open(tmp_path / "r.sqlite")
    one, two = tmp_path / "action-16", tmp_path / "kurver-01"
    one.mkdir()
    two.mkdir()
    a, b = one / "04_125621_corner_front.mp4", two / "04_125621_corner_front.mp4"
    a.write_bytes(b"cut once")
    b.write_bytes(b"cut again")  # another encode: other bytes, other time
    key = db.register(_record(tmp_path, 14.0, "corner", [("short", a, 1381.754), ("short", b, 1381.754)]))
    [m] = [m for m in list_moments(db) if m["key"] == key]
    assert len(m["files"]) == 1
    db.close()


def test_two_cameras_with_one_piece_name_and_start_both_show(tmp_path):
    db = RatingsDB.open(tmp_path / "r.sqlite")
    one, two = tmp_path / "action-16", tmp_path / "kurver-01"
    one.mkdir()
    two.mkdir()
    a, b = one / "04a_125621_action_front.mp4", two / "04b_125621_action_front.mp4"
    a.write_bytes(b"one camera")
    b.write_bytes(b"another camera")
    key = db.register(_record(tmp_path, 14.0, "action", [("short", a, 1381.754, "GX1"), ("short", b, 1381.754, "GX2")]))
    [m] = [m for m in list_moments(db) if m["key"] == key]
    assert len(m["files"]) == 2
    db.close()
