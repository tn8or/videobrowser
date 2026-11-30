import json

import numpy as np

from videobrowser import learn
from videobrowser.cli import build_parser
from videobrowser.db import ScanDB
from videobrowser.pictures import LOOKS, PictureSampler, looks_from_similarity, moment_picture, pack, unpack
from videobrowser.shorts import DayData, _picture_features, load_days
from videobrowser.themes import Moment, Segment


class FakeModel:
    """Each frame's vector is its mean pixel value along one axis."""

    spec = "fake"

    def __init__(self):
        self.batches = 0

    def encode(self, images):
        self.batches += 1
        return np.stack([np.eye(4)[int(im.mean()) % 4] for im in images]).astype(np.float32)

    def looks(self, vecs):
        return [{"look_track": float(v[0])} for v in vecs]


def test_looks_from_similarity_is_the_share_of_each_pair():
    sim = np.zeros((1, 2 * len(LOOKS)))
    sim[0, 0], sim[0, 1] = 0.30, 0.20  # look_track: clearly the first text
    sim[0, 3] = 0.05  # look_corner: leaning towards the second
    looks = looks_from_similarity(sim)[0]
    assert set(looks) == set(LOOKS)
    assert looks["look_track"] > 0.99 and looks["look_corner"] < 0.01 and looks["look_close"] == 0.5


def test_pack_round_trips_at_half_precision():
    v = np.linspace(-1, 1, 512).astype(np.float32)
    assert np.allclose(unpack(pack(v)), v, atol=1e-3)


def test_sampler_takes_one_frame_a_second_in_batches(monkeypatch):
    import videobrowser.pictures as pictures

    monkeypatch.setattr(pictures, "BATCH", 3)
    model = FakeModel()
    sampler = PictureSampler(model)
    for k in range(50):  # 5 fps for 10 s
        t = k / 5
        sampler.add(t, np.full((2, 2, 3), int(t), dtype=np.uint8))
    rows = sampler.finish()
    assert [round(t, 1) for t, _, _ in rows] == [float(s) for s in range(10)]
    assert model.batches == 4  # 3 + 3 + 3 + 1
    assert rows[4][2] == {"look_track": 1.0} and rows[5][2] == {"look_track": 0.0}


def test_moment_picture_means_looks_and_vector():
    rows = [(0.0, np.array([1, 0], np.float32), {"look_track": 0.2}), (1.0, np.array([0, 1], np.float32), json.dumps({"look_track": 0.6}))]
    out = moment_picture(rows)
    assert out["look_track"] == 0.4
    assert np.allclose(unpack(out["picture"]), [0.7071, 0.7071], atol=1e-3)
    assert moment_picture([]) == {}


def _scan(tmp_path):
    db = ScanDB.open(tmp_path / "scan.sqlite")
    db.save_recording_meta("GX1", "front", 0, 1785571200.0, "2026-08-01", 60.0,
                           [{"path": "/x/GX1.MP4", "offset": 0.0, "duration": 60.0}], "gps")
    rows = [(float(t), np.eye(4)[t % 2], {"look_track": 0.9 if t < 5 else 0.1}) for t in range(10)]
    db.save_pictures("GX1", "fake", rows)
    return db


def test_scan_db_stores_pictures_and_shorts_read_them_per_moment(tmp_path):
    db = _scan(tmp_path)
    assert db.pictures_done("GX1", "fake") and not db.pictures_done("GX1", "other")
    assert len(db.pictures_between("GX1", 2.0, 4.0)) == 3
    db.save_pictures("GX1", "fake", [])  # embedding again replaces the rows
    assert db.pictures_between("GX1", 0, 100) == []
    db.save_pictures("GX1", "fake", [(float(t), np.eye(4)[t % 2], {"look_track": 0.9 if t < 5 else 0.1}) for t in range(10)])
    days = load_days(db, tmp_path)
    db.close()
    day = days["2026-08-01"]
    out = _picture_features(Moment("action", 0, 3, 1.0, [Segment("GX1", 0.5, 3.0)]), day)
    assert out["look_track"] == 0.9 and out["day"] == "2026-08-01" and "picture" in out
    # A recording without pictures adds nothing.
    assert _picture_features(Moment("action", 0, 3, 1.0, [Segment("GH2", 0.0, 3.0)]), day) == {}
    assert _picture_features(Moment("action", 0, 3, 1.0, [Segment("GX1", 0.0, 3.0)]), DayData("d", {}, {}, {}, [], [])) == {}


def _picture_votes(n=80, days=4, dim=16, seed=0):
    """Up votes look like one picture, down votes like another, on every day;
    the detector numbers say nothing."""
    rng = np.random.default_rng(seed)
    liked, other = rng.normal(size=dim), rng.normal(size=dim)
    feats, y = [], []
    for i in range(n):
        up = i % 2 == 0
        v = (liked if up else other) + rng.normal(scale=0.6, size=dim)
        feats.append({"riders": float(rng.integers(0, 4)), "picture": pack(v / np.linalg.norm(v)),
                      "day": f"d{(i // 2) % days}", "look_track": float(rng.random())})
        y.append(1.0 if up else 0.0)
    return feats, np.array(y), [f["day"] for f in feats]


def test_looks_liked_learns_what_voted_up_moments_look_like():
    feats, y, days = _picture_votes()
    model = learn.fit(feats, y, np.ones(len(y)))
    assert learn.LIKED in model.names and "look_track" in model.names
    assert model.coef[model.names.index(learn.LIKED)] > 0
    metrics = learn.cross_validate(feats, y, np.ones(len(y)), days)
    assert metrics["cv_by"] == "day" and metrics["cv_auc"] > 0.9
    # Round trip through the stored JSON keeps the voted pictures.
    again = learn.Model.from_json(json.loads(json.dumps(model.to_json())))
    assert abs(again.predict(feats[0]) - model.predict(feats[0])) < 1e-2
    assert learn._plain(learn.LIKED) == "looks like moments you voted up"


def test_looks_liked_never_uses_the_moments_own_day():
    feats, y, _ = _picture_votes(n=40, days=2)
    refs = learn.Refs.build(feats, y, np.ones(len(y)))
    only_day = [dict(f, day="d0") for f in feats]
    assert learn.Refs.build(only_day, y, np.ones(len(y))).looks_liked(only_day[0]) is None
    assert refs.looks_liked({"picture": feats[0]["picture"], "day": "new"}) is not None
    assert refs.looks_liked({"riders": 1}) is None


def test_picture_inputs_wait_for_half_the_votes():
    feats, y, _ = _picture_votes()
    few = [f if i < 25 else {"riders": f["riders"]} for i, f in enumerate(feats)]
    model = learn.fit(few, y, np.ones(len(y)))
    assert learn.LIKED not in model.names and "look_track" not in model.names and model.refs is None
    assert 0.0 <= model.predict(feats[0]) <= 1.0


def test_cli_has_pictures_command_and_scan_switch():
    args = build_parser().parse_args(["pictures", "-o", "out", "--date", "2026-08-01"])
    assert args.cmd == "pictures" and args.date == ["2026-08-01"] and not args.force
    scan = build_parser().parse_args(["scan", "in", "-o", "out", "--no-pictures"])
    assert scan.no_pictures


def test_embed_recording_seeks_all_intra_files_and_falls_back(monkeypatch):
    from types import SimpleNamespace

    import numpy as np

    from videobrowser import decode, pictures

    class Model:
        def encode(self, images):
            return np.ones((len(images), 4), dtype=np.float32)

        def looks(self, vecs):
            return [{} for _ in vecs]

    chapter = SimpleNamespace(path="a.mov", info=None, offset=100.0)
    recording = SimpleNamespace(chapters=[chapter])
    monkeypatch.setattr(decode, "keyframe_gap", lambda path: 0.04)
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    monkeypatch.setattr(
        decode, "seek_frames", lambda *a, **k: iter([decode.Frame(t, image) for t in (0.0, 1.0, 2.0)])
    )
    rows = pictures.embed_recording(recording, 0, Model())
    assert [t for t, _, _ in rows] == [100.0, 101.0, 102.0]

    def no_av(*a, **k):
        raise ImportError("av")

    used = []

    class Whole:
        def __init__(self, path, info, **kw):
            used.append(kw["keyframes"])

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def frames(self):
            yield decode.Frame(0.0, image)

    monkeypatch.setattr(decode, "seek_frames", no_av)
    monkeypatch.setattr(decode, "FrameDecoder", Whole)
    assert [t for t, _, _ in pictures.embed_recording(recording, 0, Model())] == [100.0]
    assert used == [True]


def test_fill_ratings_gives_rated_moments_without_a_picture_theirs(tmp_path):
    from videobrowser.pictures import fill_ratings
    from videobrowser.ratings import ClipRecord, RatingsDB

    scan = ScanDB.open(tmp_path / "scan.sqlite")
    scan.save_pictures("GX1", "fake", [(float(t), np.eye(4)[0], {"look_track": 0.8}) for t in range(30)])
    ratings = RatingsDB.open(tmp_path / "r.sqlite")

    def rec(rid, t0, features):
        return ClipRecord("2026-08-01", rid, 600.0, "clip", t0, t0 + 6, 1785571200.0 + t0, features=features)

    bare = ratings.register(rec("GX1", 10.0, {"riders": 2}))
    has = ratings.register(rec("GX1", 20.0, {"riders": 1, "picture": "kept"}))
    other = ratings.register(rec("GX2", 10.0, {"riders": 3}))  # no pictures for that recording
    before = ratings.clip(bare)["last_seen"]
    assert fill_ratings(scan, ratings) == 1
    got = json.loads(ratings.clip(bare)["features"])
    assert got["riders"] == 2 and got["look_track"] == 0.8 and got["day"] == "2026-08-01"
    assert np.allclose(unpack(got["picture"]), [1, 0, 0, 0])
    assert ratings.clip(bare)["last_seen"] >= before  # so ratings sync sends it on
    assert json.loads(ratings.clip(has)["features"])["picture"] == "kept"
    assert "picture" not in json.loads(ratings.clip(other)["features"])
    assert fill_ratings(scan, ratings) == 0
    ratings.close()
    scan.close()


def test_one_embedding_space_when_days_were_embedded_with_two_models(tmp_path):
    from videobrowser.pictures import DEFAULT_MODEL, model_in_use

    assert model_in_use({}) is None
    assert model_in_use({"A": "small", "B": "small", "C": DEFAULT_MODEL}) == DEFAULT_MODEL
    assert model_in_use({"A": "small", "B": "small", "C": "big"}) == "small"
    db = ScanDB.open(tmp_path / "scan.sqlite")
    db.save_pictures("GX1", DEFAULT_MODEL, [(1.0, np.eye(4)[0], {"look_track": 1.0})])
    db.save_pictures("GX2", "other", [(1.0, np.eye(8)[0], {"look_track": 0.0})])
    assert db.recordings_with_pictures() == {"GX1", "GX2"}
    assert db.recordings_with_pictures(DEFAULT_MODEL) == {"GX1"}
    assert db.picture_models() == {"GX1": DEFAULT_MODEL, "GX2": "other"}
    db.close()
    # A moment's rows of two lengths: the mean is taken over the common one.
    rows = [(0.0, np.eye(4)[0], {}), (1.0, np.eye(4)[0], {}), (2.0, np.eye(8)[1], {})]
    assert unpack(moment_picture(rows)["picture"]).shape == (4,)
    # Voted moments of another model are left out of looks_liked.
    feats = [{"picture": pack(np.eye(4)[i % 2]), "day": f"d{i % 3}"} for i in range(30)]
    feats += [{"picture": pack(np.eye(8)[0]), "day": "d9"} for _ in range(5)]
    y = np.array([float(i % 2) for i in range(35)])
    refs = learn.Refs.build(feats, y, np.ones(35))
    assert refs.vecs.shape == (30, 4)
    assert refs.looks_liked({"picture": pack(np.eye(8)[0]), "day": "d1"}) is None
