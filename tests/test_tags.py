import json

import numpy as np

from videobrowser import learn, tags
from videobrowser.pictures import pack
from videobrowser.shorts import picture_tag_moments
from videobrowser.themes import Moment, Segment


def _moments(n=120, seed=0):
    """Paddock pictures point one way, track pictures another; 'boring' is
    noise the picture cannot tell."""
    rng = np.random.default_rng(seed)
    feats, tag_sets, y = [], [], []
    for i in range(n):
        paddock = i % 3 == 0
        v = np.zeros(16)
        v[0 if paddock else 1] = 1.0
        v += rng.normal(0, 0.3, 16)
        feats.append({"picture": pack(v), "day": f"d{i % 6}", "riders": float(rng.integers(0, 5))})
        tag_sets.append({"paddock"} if paddock else ({"boring"} if rng.random() < 0.3 else set()))
        y.append(0.0 if paddock else float(rng.random() < 0.6))
    return feats, tag_sets, np.array(y)


def test_build_keeps_the_tags_the_picture_tells_on_unseen_days():
    feats, tag_sets, _ = _moments()
    tagset, held = tags.build(feats, tag_sets, [f["day"] for f in feats])
    assert tagset.report["paddock"]["positives"] == 40 and tagset.report["paddock"]["auc"] > 0.95
    assert "paddock" in tagset.models
    assert "boring" not in tagset.models and tagset.report["boring"]["auc"] < tags.MIN_AUC
    assert tagset.report["great"]["auc"] is None  # too few to tell
    # Out-of-day values: one per moment with a picture, paddock ones high.
    assert all("tag_paddock" in h for h in held)
    assert np.mean([h["tag_paddock"] for h, t in zip(held, tag_sets) if "paddock" in t]) > 0.7
    probs = tagset.predict(feats[0])
    assert probs["paddock"] > 0.8 and tagset.predict({}) == {}
    again = tags.TagSet.from_json(json.loads(json.dumps(tagset.to_json())))
    assert abs(again.predict(feats[0])["paddock"] - probs["paddock"]) < 1e-3


def test_the_learned_score_takes_tag_probabilities_as_inputs():
    feats, tag_sets, y = _moments()
    model = learn.fit(feats, y, tags=tag_sets)
    assert "tag_paddock" in model.names and model.tagset is not None
    assert model.coef[model.names.index("tag_paddock")] < 0  # paddock: voted down
    back = learn.Model.from_json(json.loads(json.dumps(model.to_json())))
    assert abs(back.predict(feats[0]) - model.predict(feats[0])) < 1e-4  # mean kept as float16
    assert "paddock" in learn._plain("tag_paddock")
    cv = learn.cross_validate(feats, y, np.ones(len(y)), [f["day"] for f in feats], tags=tag_sets)
    assert cv["cv_by"] == "day" and cv["cv_auc"] is not None


def test_shorts_leave_out_sure_paddock_and_move_a_sure_wrong_theme():
    class Fake:
        def predict(self, features):
            return features["probs"]

    scorer = type("S", (), {"model": type("M", (), {"tagset": Fake()})()})()

    def moment(theme, probs, keep=False):
        m = Moment(theme, 0.0, 6.0, 1.0, [Segment("A", 0.0, 6.0)])
        m.keep = keep
        return m, probs

    cases = [
        moment("action", {"paddock": 0.95}),
        moment("action", {"paddock": 0.6}),
        moment("catching_up", {"wrong theme": 0.97}),
        moment("crash", {"paddock": 0.99}),
        moment("duel", {"bad picture": 0.93}, keep=True),
    ]
    moments = [m for m, _ in cases]
    known = {id(m): ({"probs": p}, 1.0, None) for m, p in cases}
    left_out = []
    kept = picture_tag_moments(moments, known, scorer, left_out)
    assert left_out == [moments[0]] and "probably paddock 95% (picture)" in moments[0].why[-1]
    assert kept == moments[1:]
    assert moments[2].theme == "action" and moments[2].why[-1].startswith("was catching_up: probably wrong theme")
    assert moments[3].theme == "crash" and moments[4].theme == "duel"  # own crash, kept by a tag
    assert picture_tag_moments(moments[1:], known, None, []) == moments[1:]  # no model, nothing done


def test_tags_use_one_picture_model_even_at_the_same_length():
    from videobrowser.pictures import DEFAULT_MODEL

    feats, tag_sets, _ = _moments()
    # Ten moments embedded with another model of the same length: never
    # learned from, and nothing predicted for them.
    other = [{**f, "picture_model": "other:weights"} for f in feats[:10]]
    tagset, held = tags.build(other + feats[10:], tag_sets, [f["day"] for f in feats])
    assert tagset.picture_model == DEFAULT_MODEL
    assert tagset.report["paddock"]["positives"] == 40 - 4  # moments 0, 3, 6, 9 left out
    assert all(not h for h in held[:10])
    assert tagset.predict(other[0]) == {} and tagset.predict(feats[0])  # no key: the default model
    again = tags.TagSet.from_json(tagset.to_json())
    assert again.picture_model == DEFAULT_MODEL and again.predict(other[0]) == {}


def test_tag_round_asks_where_each_tag_is_least_sure_rarest_tag_first():
    rng = np.random.default_rng(5)
    great_dir, bad_dir = np.eye(16)[0], np.eye(16)[1]

    def vec(*parts):
        v = rng.normal(0, 0.3, 16) + sum(parts)
        return pack(v / np.linalg.norm(v))

    feats = [{"picture": vec(great_dir)} for _ in range(4)] + [{"picture": vec(bad_dir)} for _ in range(8)]
    feats += [{"picture": vec()} for _ in range(20)]
    labels = [{"great"}] * 4 + [{"bad picture"}] * 8 + [set()] * 20
    candidates = [{"key": f"c{i}", "features": {"picture": vec(great_dir * w)}} for i, w in enumerate(np.linspace(0, 1, 10))]
    candidates.append({"key": "nopic", "features": {}})
    picked = tags.tag_round(candidates, feats, labels, size=4)
    assert len(picked) == 4 and len({m["key"] for m in picked}) == 4
    assert picked[0]["ask"] == "great"  # 4 examples: asked first, then the tags take turns
    assert {m["ask"] for m in picked} == {"great", "bad picture"}
    assert all(0.0 <= m["ask_p"] <= 1.0 for m in picked) and "nopic" not in {m["key"] for m in picked}
    assert tags.tag_round(candidates, feats[:2], labels[:2]) == []  # too few to ask about any tag


def test_fit_tags_trains_each_selection_like_fit_tag():
    import numpy as np

    from videobrowser.tags import fit_tag, fit_tags

    rng = np.random.default_rng(3)
    x = rng.standard_normal((120, 300)) / 20 + 0.1
    y = (x[:, 1] > 0.1).astype(float)
    trains = [np.arange(0, 90), np.arange(30, 120), np.arange(120)]
    for t, model in zip(trains, fit_tags(x, y, trains)):
        alone = fit_tag(x[t], y[t])
        assert np.allclose(alone.predict(x), model.predict(x), atol=1e-9)
