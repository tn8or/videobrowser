import json

import numpy as np

from videobrowser import learn
from videobrowser.ratings import ClipRecord, RatingsDB, register_all


def _rec(n, riders, theme="action", day="2026-08-01"):
    return ClipRecord(
        date_label=day, recording_id=f"GX{n:06d}", recording_duration=600.0, theme=theme,
        t_start=10.0, t_end=18.0, utc_start=1785571200.0 + n, camera="front",
        features={"theme": theme, "riders": riders, "kerb_share": 0.1, "cameras": ["front"],
                  "event_types": ["nearby_rider"], "kneepuck": False},
        heuristic_score=1.0,
    )


def _voted_db(tmp_path, n=40):
    """Up when 3+ riders in view, down otherwise."""
    db = RatingsDB.open(tmp_path / "r.sqlite")
    rng = np.random.default_rng(1)
    for i in range(n):
        riders = int(rng.integers(0, 6))
        key = db.register(_rec(i, riders, day=f"2026-08-{1 + i % 4:02d}"))
        db.vote(key, 1 if riders >= 3 else -1, ["great"] if riders == 5 else [])
    return db


def test_vectorize(monkeypatch):
    feats = {"theme": "duel", "riders": 2, "kneepuck": True, "pace": "track", "hour": 10,
             "cameras": ["front", "rear"], "event_types": ["rider_pass"], "speed_kmh": None}
    # By default only the numbers the model is meant to see.
    assert learn.vectorize(feats) == {"riders": 2.0}
    monkeypatch.setattr(learn, "FLAGS", ("kneepuck", "red_lamp"))
    monkeypatch.setattr(learn, "USE_MISSING_FLAGS", True)
    monkeypatch.setattr(learn, "USE_CATEGORIES", True)
    vec = learn.vectorize(feats)
    assert vec["riders"] == 2 and vec["kneepuck"] == 1 and vec["theme=duel"] == 1
    assert vec["camera=rear"] == 1 and vec["event=rider_pass"] == 1 and vec["pace=track"] == 1
    assert vec["missing:speed_kmh"] == 1 and "speed_kmh" not in vec and "red_lamp" not in vec


def test_blend_weight():
    assert learn.blend_weight(10) == 0.0 and learn.blend_weight(30) == 0.0
    assert learn.blend_weight(115) == 0.5 and learn.blend_weight(500) == 1.0


def test_blend_weight_follows_the_unseen_day_auc():
    day = lambda auc: {"cv_by": "day", "cv_auc": auc}  # noqa: E731
    assert learn.blend_weight(500, day(0.5)) == 0.0 and learn.blend_weight(500, day(0.4)) == 0.0
    assert learn.blend_weight(500, day(0.65)) == 0.5 and learn.blend_weight(500, day(0.9)) == 1.0
    assert learn.blend_weight(115, day(0.65)) == 0.25
    # No honest estimate (random folds, an older model, no AUC): the hand-tuned score leads.
    assert learn.blend_weight(500, {"cv_by": "random", "cv_auc": 0.99}) == 0.0
    assert learn.blend_weight(500, {"cv_auc": 0.99}) == 0.0
    assert learn.blend_weight(500, {"cv_by": "day", "cv_auc": None}) == 0.0


def test_cross_validate_holds_whole_days_out():
    rng = np.random.default_rng(0)
    days = [f"d{i % 5}" for i in range(60)]
    # Each day's own level decides the vote, so random folds look good and unseen days do not.
    level = {d: rng.normal(0, 3) for d in set(days)}
    feats = [{"riders": level[d] + rng.normal(0, 0.1)} for d in days]
    y = np.array([1.0 if level[d] > 0 else 0.0 for d in days])
    w = np.ones(60)
    assert learn.cross_validate(feats, y, w)["cv_by"] == "random"
    assert learn.cross_validate(feats, y, w, ["d0", "d1"] * 30)["cv_by"] == "random"  # fewer than MIN_DAYS
    folds = learn._day_folds(days, 5)
    assert sorted(i for f in folds for i in f) == list(range(60))
    assert all(len({days[i] for i in f}) == 1 for f in folds)
    assert learn.cross_validate(feats, y, w, days)["cv_by"] == "day"


def test_train_learns_from_votes_scores_everything_and_explains(tmp_path):
    db = _voted_db(tmp_path)
    result = learn.train(db)
    assert result["version"] == 1 and result["n"] == 40
    assert result["cv_accuracy"] >= 0.8 and result["cv_auc"] >= 0.9
    version, model, metrics = learn.current(db)
    assert version == 1 and model.predict({"riders": 5}) > 0.8 > 0.2 > model.predict({"riders": 0})
    scores = [r[0] for r in db.conn.execute("SELECT model_score FROM clips")]
    assert all(s is not None for s in scores)
    assert "riders in view" in learn.explain(model)[0]
    # A second model, then back to the first.
    db.vote(db.register(_rec(99, 0)), 1)
    assert learn.train(db)["version"] == 2
    learn.use(db, 1)
    assert learn.current(db)[0] == 1
    assert {r[0] for r in db.conn.execute("SELECT model_version FROM clips")} == {1}
    db.close()


def test_train_needs_enough_votes_both_ways_and_skips_spread_votes(tmp_path):
    db = RatingsDB.open(tmp_path / "r.sqlite")
    keys = [db.register(_rec(i, i)) for i in range(8)]
    for k in keys[:5]:
        db.vote(k, 1)
    assert learn.train(db) is None  # all up
    db.vote(keys[5], -1)
    assert learn.train(db)["n"] == 6
    # The same footage in another output got the vote too, but counts once.
    other = db.register(ClipRecord("2026-08-01", "GX000000", 600.0, "clip", 9.0, 19.0, 0.0, features={}))
    assert db.latest_vote(other) is not None  # inherited from keys[0]
    feats, y, w, days = learn.training_set(db)
    assert len(y) == 6
    db.close()


def _judge(db, key, score):
    from videobrowser import judge

    judge.ensure_table(db.conn)
    answer = {"score": score, "kind": "other", "reason": "", **{n: False for n in judge.LABELS}}
    db.conn.execute(
        "INSERT INTO judgments(clip_key, model, prompt_version, answer, judged_at) VALUES (?, ?, ?, ?, 'x')",
        (key, judge.DEFAULT_MODEL, judge.PROMPT_VERSION, json.dumps(answer)),
    )


def test_claudes_scores_stand_in_where_nobody_voted(tmp_path):
    db = _voted_db(tmp_path)
    voted = db.conn.execute("SELECT clip_key FROM clips LIMIT 1").fetchone()[0]
    _judge(db, voted, 9)  # your vote wins
    unseen = db.register(_rec(100, 2, day="2026-08-09"))
    cleared = db.register(_rec(101, 3, day="2026-08-08"))
    db.register(_rec(102, 3, day="2026-08-08"))  # neither judged nor voted on
    _judge(db, unseen, 7)
    _judge(db, cleared, 0)
    db.vote(cleared, 1)
    assert len(learn.judge_labels(db).y) == 1
    db.vote(cleared, 0)
    labels = learn.judge_labels(db)
    assert dict(zip(labels.days, labels.y)) == {"2026-08-09": 0.7, "2026-08-08": 0.0}
    assert labels.without({"2026-08-09"}).days == ["2026-08-08"]
    result = learn.train(db)
    assert result["n"] == 40 and result["labels"] == 2
    _, model, _ = learn.current(db)
    assert not set(model.names) & set(learn.JUDGE_NAMES)


def test_claudes_scores_move_the_model():
    feats, y = [{"riders": r % 6} for r in range(24)], np.array([r % 2 for r in range(24)], float)
    many = [{"riders": r % 6} for r in range(60)]
    labels = learn.Labels(many, np.array([f["riders"] / 5 for f in many]), ["d"] * 60)
    gap = lambda m: m.predict({"riders": 5}) - m.predict({"riders": 0})  # noqa: E731
    assert gap(learn.fit(feats, y, labels=labels)) > gap(learn.fit(feats, y)) + 0.2


def test_new_moments_get_the_model_score_and_the_scorer_blends(tmp_path):
    db = _voted_db(tmp_path)
    learn.train(db)
    db.close()
    register_all([_rec(500, 5, day="2026-09-01")], path=tmp_path / "r.sqlite")
    db = RatingsDB.open(tmp_path / "r.sqlite")
    row = db.conn.execute("SELECT model_score, model_version FROM clips WHERE date_label = '2026-09-01'").fetchone()
    assert row["model_score"] > 0.8 and row["model_version"] == 1
    db.close()
    scorer = learn.load_scorer(tmp_path / "r.sqlite")
    assert scorer.version == 1 and scorer.weight == learn.blend_weight(40, learn.current(RatingsDB.open(tmp_path / "r.sqlite"))[2])
    assert scorer.blend(1.0, 0.0) == scorer.weight
    assert learn.load_scorer(tmp_path / "none.sqlite") is None


def test_shorts_rank_by_the_blend_but_own_crashes_stay_first(tmp_path):
    from videobrowser.shorts import learned_scores
    from videobrowser.themes import Moment, Segment

    model = learn.fit([{"riders": r} for r in range(6)], np.array([0, 0, 0, 1, 1, 1.0]))
    scorer = learn.Scorer(model, 3, 1.0)

    class Day:  # what moment_features reads
        events, action, riding, vehicles, motion, clocks, from_racebox, bridges = [], {}, {}, {}, {}, {}, set(), {}

        def facing(self, rid):
            return "front"

    import videobrowser.shorts as shorts

    calm = Moment("action", 0, 8, 5.0, [Segment("A", 0, 8)])
    busy = Moment("action", 100, 108, 1.0, [Segment("A", 100, 108)])
    crash = Moment("crash", 200, 208, 10.0, [Segment("A", 200, 208)])
    feats = {id(calm): {"riders": 0}, id(busy): {"riders": 5}, id(crash): {"riders": 0}}
    orig = shorts.moment_features
    shorts.moment_features = lambda m, day, min_speed=0: feats[id(m)]
    try:
        known = learned_scores([calm, busy, crash], Day(), scorer, 0)
    finally:
        shorts.moment_features = orig
    assert busy.score > calm.score and crash.score == 10.0
    assert known[id(calm)][1] == 5.0 and known[id(busy)][2] > 0.5
    assert any("learned score" in w for w in busy.why)


def test_train_command(tmp_path, monkeypatch, capsys):
    from videobrowser.cli import main

    monkeypatch.setenv("VIDEOBROWSER_RATINGS", str(tmp_path / "r.sqlite"))
    assert main(["train"]) == 0
    assert "not enough votes" in capsys.readouterr().out
    _voted_db(tmp_path).close()
    assert main(["train", "--explain"]) == 0
    out = capsys.readouterr().out
    assert "model v1 from 40 votes" in out and "riders in view" in out
    assert main(["train", "--list"]) == 0 and "* v1" in capsys.readouterr().out
    assert main(["train", "--use", "7"]) == 1


def test_gate_min_score_top_explore_and_exemptions():
    items = [(f"k{n:02d}", n / 100, "action") for n in range(100)]
    items += [("crash", 0.01, "crash"), ("unscored", None, "action")]
    off = learn.gate(items)
    assert set(off.values()) == {None}
    verdict = learn.gate(items, min_score=0.3, explore=0.0)
    assert verdict["k29"].startswith("left out: model score 0.29 < 0.3") and verdict["k30"] is None
    assert verdict["crash"] is None and verdict["unscored"] is None
    top = learn.gate(items, top=20, explore=0.0)
    kept = [k for k, v in top.items() if v is None and k.startswith("k")]
    assert sorted(kept) == [f"k{n}" for n in range(80, 100)]
    assert "not in the top 20%" in top["k10"]
    # Exploration keeps a stable share of the left-out ones.
    a = learn.gate(items, min_score=0.5, explore=0.2)
    b = learn.gate(items, min_score=0.5, explore=0.2)
    explored = [k for k, v in a.items() if v and v.startswith("explore:")]
    assert a == b and 4 <= len(explored) <= 18
    assert all("kept to learn from" in a[k] for k in explored)


def test_shorts_skip_low_scores_into_left_out(tmp_path):
    from videobrowser.shorts import skip_low_scores
    from videobrowser.themes import Moment, Segment
    from videobrowser.sync import CameraClock

    class Day:
        date_label = "2026-08-01"
        clocks = {"A": CameraClock("A", 0.0, 600.0, [])}

        def facing(self, rid):
            return "front"

    low = Moment("action", 0, 8, 1.0, [Segment("A", 0, 8)])
    high = Moment("action", 100, 108, 1.0, [Segment("A", 100, 108)])
    crash = Moment("crash", 200, 208, 10.0, [Segment("A", 200, 208)])
    known = {id(low): ({}, 1.0, 0.1), id(high): ({}, 1.0, 0.9), id(crash): ({}, 10.0, 0.05)}
    left_out = []
    kept = skip_low_scores([low, high, crash], Day(), known, left_out, 0.5, 0, 0.0)
    assert kept == [high, crash] and left_out == [low]
    assert low.why[-1].startswith("left out: model score 0.10")
    # Without a learned score nothing is skipped.
    plain = {k: (f, h, None) for k, (f, h, _) in known.items()}
    assert skip_low_scores([low, high], Day(), plain, [], 0.5, 0, 0.0) == [low, high]


def test_day_auc_ignores_a_days_own_mix_and_finds_within_day_signal():
    rng = np.random.default_rng(0)
    days = [f"d{i % 6}" for i in range(120)]
    base = {d: (1.0 if int(d[1:]) % 2 else 0.0) for d in set(days)}  # odd days mostly up
    y = np.array([1.0 if rng.random() < (0.85 if base[d] else 0.15) else 0.0 for d in days])
    w = np.ones(len(y))
    # Only the day tells: unseen days can't be predicted from it, and the metric must not read it as signal.
    day_only = [{"riders": rng.normal(10 * base[d], 0.1)} for d in days]
    assert abs(learn.cross_validate(day_only, y, w, days)["cv_auc"] - 0.5) < 0.15
    # A real within-day effect is found.
    real = [{"riders": float(v) + rng.normal(0, 0.3)} for v in y]
    assert learn.cross_validate(real, y, w, days)["cv_auc"] > 0.85
    # A constant score is exactly a coin toss.
    assert learn._within_day_auc(y, np.full(len(y), 0.3), np.array(days)) == 0.5


def test_a_missing_number_counts_as_average_not_zero():
    feats = [{"speed_min": s} for s in (100.0, 120.0, 140.0, 100.0, 140.0)] + [{}, {}]
    y = np.array([0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0])
    model = learn.fit(feats, y)
    i = model.names.index("speed_min")
    assert model.mean[i] == 120.0  # of the moments that have one
    assert model.predict({"speed_min": 120.0}) != model.predict({"speed_min": 0.0})
    x_missing = model.predict({})
    assert np.isfinite(x_missing)


def test_comparisons_teach_what_votes_do_not(tmp_path):
    # Votes follow the riders in view; only the A-vs-B picks say that more
    # scene motion is better.
    rng = np.random.default_rng(3)
    days = [f"2026-08-{1 + i % 4:02d}" for i in range(48)]
    feats = [{"riders": float(rng.integers(0, 6)), "motion": float(rng.normal(10, 3)), "day": d} for d in days]
    y = np.array([1.0 if f["riders"] >= 3 else 0.0 for f in feats])
    pairs = []
    for i in range(0, 44):  # i and i + 4: the same day
        a, b = feats[i], feats[i + 4]
        pairs.append(learn.Comparison(a, b, 1 if a["motion"] > b["motion"] else -1, (days[i], days[i + 4])))
    plain = learn.fit(feats, y)
    taught = learn.fit(feats, y, pairs=pairs)
    motion = lambda m: m.coef[m.names.index("motion")]  # noqa: E731
    assert abs(motion(plain)) < 0.3 < motion(taught)
    assert taught.coef[taught.names.index("riders")] > 0.5  # the votes still count
    # An equal verdict pulls two moments together instead.
    tie = learn.fit(feats, y, pairs=[learn.Comparison(feats[0], feats[1], 0, (days[0], days[1]))] * 50)
    assert abs(tie.predict(feats[0]) - tie.predict(feats[1])) < abs(plain.predict(feats[0]) - plain.predict(feats[1]))
    cv = learn.cross_validate(feats, y, np.ones(48), days, pairs=pairs)
    assert cv["cv_by"] == "day" and cv["cv_pairs"] > 0 and cv["cv_pair_accuracy"] >= 0.7


def test_train_reads_comparisons_from_the_db(tmp_path):
    db = _voted_db(tmp_path)
    keys = [r[0] for r in db.conn.execute("SELECT clip_key FROM clips ORDER BY utc_start")]
    db.compare(keys[0], keys[4], 1)
    db.compare(keys[1], keys[5], 0)
    result = learn.train(db)
    assert result["pairs"] == 2
    assert [c.target for c in learn.comparison_set(db)] == [1.0, 0.5]
    db.close()


def test_looks_liked_uses_one_picture_model_even_at_the_same_length():
    from videobrowser.pictures import DEFAULT_MODEL, pack

    rng = np.random.default_rng(2)
    feats = [{"picture": pack(rng.normal(0, 1, 8)), "day": f"d{i % 3}"} for i in range(30)]
    feats += [{"picture": pack(rng.normal(0, 1, 8)), "day": "d9", "picture_model": "other:w"} for _ in range(5)]
    y = np.array([float(i % 2) for i in range(35)])
    refs = learn.Refs.build(feats, y, np.ones(35))
    assert refs.picture_model == DEFAULT_MODEL and refs.vecs.shape == (30, 8)
    query = {"picture": pack(rng.normal(0, 1, 8)), "day": "d1"}
    assert refs.looks_liked(query) is not None
    assert refs.looks_liked({**query, "picture_model": "other:w"}) is None
    back = learn.Refs.from_json(refs.to_json())
    assert back.picture_model == DEFAULT_MODEL and back.looks_liked({**query, "picture_model": "other:w"}) is None
    old = learn.Refs.from_json({k: v for k, v in refs.to_json().items() if k != "picture_model"})
    assert old.picture_model is None and old.looks_liked(query) is not None  # models stored before still work


def test_fit_gram_form_matches_plain_gradient_steps():
    import numpy as np

    from videobrowser import learn

    rng = np.random.default_rng(0)
    x = rng.standard_normal((40, 90)) / 5  # wider than tall: the Gram form
    y = (x[:, 0] > 0).astype(float)
    w = np.ones(40)
    coef, bias = learn._fit(x, y, w)
    plain, pbias = np.zeros(90), 0.0
    total = w.sum()
    for _ in range(learn.STEPS):
        err = (learn._sigmoid(x @ plain + pbias) - y) * w
        plain -= 0.5 * (x.T @ err / total + learn.L2 * plain / total)
        pbias -= 0.5 * err.sum() / total
    assert np.allclose(coef, plain, atol=1e-10) and abs(bias - pbias) < 1e-10
