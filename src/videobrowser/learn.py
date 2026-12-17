"""The learned score: what your votes say about the detector features.

``videobrowser train`` fits an L2-regularised logistic regression (plain
numpy) on the features snapshot of every moment you voted up or down
(``ratings.py``), and stores it, versioned, in the ratings database. The
model's P(up) is written to every moment as ``model_score``.

Until there are enough votes the hand-tuned score still leads: ranks blend
the two, ``blend_weight`` going from 0 at ``BLEND_FROM`` votes to 1 at
``BLEND_FULL`` (``Scorer.blend``). The model is also only trusted as far as
it predicts a day it has not seen: the held-out AUC is worked out with whole
days held out and only each day's moments compared with each other (clips
from one day look alike and get the same vote, so random folds flatter it,
and a day's own mix of ups and downs would otherwise look like signal), and the weight is scaled from 0 at AUC
``AUC_FLOOR`` to full at ``AUC_FULL``. With fewer than ``MIN_DAYS`` days
voted on there is no honest estimate and the model counts 0%.

Votes a moment only got from another one (the same footage in another
output, or a rescan's predecessor) are left out of training, so one piece of
footage counts once. A "great" tag counts the vote twice.

A-vs-B comparisons from the rating page's pair mode (``ratings.compare``)
train the same weights: a Bradley-Terry term, P(a beats b) = sigmoid(score
a - score b) on the model's log-odds, is added to the logistic loss, each
comparison weighing ``PAIR_WEIGHT`` of a vote; "equal" pulls the two
together. The held-out check also reports how many held-out comparisons
the model orders right (``cv_pair_accuracy``).

Moments nobody voted on count too once the clip judge (``judge.py``) has
scored them: Claude's score out of ten stands in for the vote
(``judge_labels``), and gives way as soon as you vote. The held-out check is
always on your own votes.

The quick tags are learned from the pictures too (``tags.py``): each tag
that can be told on unseen days gives an input, its probability
(``tag_paddock`` etc.), worked out for a voted moment by a tag model that
did not see its day.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np

from videobrowser.judge import FEATURES as JUDGE_FEATURES
from videobrowser.judge import answers as judge_answers
from videobrowser.judge import attach as judge_attach
from videobrowser.pictures import LOOKS, unpack
from videobrowser.ratings import RatingsDB

BLEND_FROM = 30
BLEND_FULL = 200
MIN_VOTES = 6
L2 = 10.0
STEPS = 800
FOLDS = 5
MIN_DAYS = 3
AUC_FLOOR = 0.5
AUC_FULL = 0.8
# One A-vs-B comparison counts this much of an up/down vote in the loss.
PAIR_WEIGHT = 1.0
# A reason given with a down vote counts for more than a bare thumb.
TAG_WEIGHT = {"great": 2.0, "paddock": 2.0, "boring": 1.5, "bad picture": 1.5, "crash seen": 2.0}
# What the model sees. Chosen by a rule fixed beforehand, not by trying
# features against the held-out score: a number must be there for at least
# half the voted moments (``HELD_BACK`` are below that for now, mostly the
# GoPro IMU ones that only some days have), and nothing that mostly tells the
# day or the camera setup apart (hour, cameras, GoPro GPS, "no X stored"
# flags, which stood in for "no GPS" and so for the day). On the 148 votes
# so far that rule gave an AUC on unseen days of ~0.74, against ~0.55-0.63
# with everything; see README. Put the held back ones in when enough votes
# carry them.
NUMERIC = (
    "riders", "nearest_rider", "action_density", "vehicle_share", "motion", "duration",
    "speed_kmh", "speed_max", "speed_min", "speed_change", "turn_rate_max", "cornering_share",
    "rider_share", "group_share", "closing",
)
HELD_BACK = ("kerb_share", "pieces", "hour", "riding_share", "brake_g", "accel_g", "lean_max")
# What the picture looks like (``pictures.py``). Same rule as above, applied
# by ``fit`` itself: a look joins the model once half the votes carry it
# (after ``videobrowser pictures`` and a shorts run on the voted days).
LOOK_NAMES = tuple(LOOKS)
# "Looks like the moments you voted up": the votes of the moments whose
# picture is nearest, from other days only (``_looks_liked``).
LIKED = "looks_liked"
KNN_K = 15
KNN_TAU = 0.02
KNN_MIN = 20  # voted moments with a picture before it counts
KNN_PRIOR = 2.0  # pseudo-votes at the overall up rate, so few neighbours say little
# What Claude saw in a few frames of the moment (``judge.py``): its score
# and fixed yes/no labels. Not inputs of a new model: ``shorts`` ranks
# moments before they are judged, and a model that leans on the judge does
# worse there (AUC 0.679 against 0.698 on 434 votes). Models trained while
# they were inputs (v66, v67) still read them.
JUDGE_NAMES = JUDGE_FEATURES
USE_JUDGE = False
# Claude's score also stands in for a vote on the moments nobody voted on:
# each counts as this much of a vote, with score / 10 as its P(up).
LABEL_WEIGHT = 1.0
_NUMERIC = frozenset((*NUMERIC, *LOOK_NAMES, LIKED, *JUDGE_NAMES))
# Inputs that join the model only once half the votes carry them.
_HALF_RULE = (*LOOK_NAMES, LIKED, *JUDGE_NAMES)
FLAGS: tuple[str, ...] = ()  # was ("kneepuck", "red_lamp", "gopro_gps")
USE_MISSING_FLAGS = False
USE_CATEGORIES = False  # theme, pace, camera, event type
# Plain words for ``--explain``.
NAMES = {
    "riders": "riders in view", "kerb_share": "kerb close by", "nearest_rider": "nearest rider's size",
    "action_density": "action per second", "speed_kmh": "speed", "riding_share": "riding on the bike",
    "vehicle_share": "car in view", "motion": "scene motion", "duration": "length", "pieces": "cameras in it",
    "hour": "time of day", "speed_max": "top speed", "speed_min": "lowest speed",
    "speed_change": "speeding up (vs slowing)", "brake_g": "hard braking", "accel_g": "hard acceleration",
    "turn_rate_max": "sharpest turn", "cornering_share": "time in corners", "lean_max": "deepest lean",
    "rider_share": "time with a rider in view", "group_share": "time with a group in view",
    "closing": "closing in on a rider", "kneepuck": "knee down", "red_lamp": "red signal lamp", "gopro_gps": "GoPro GPS",
    "look_track": "looks like racing on track (vs paddock)", "look_corner": "looks like leaning into a corner",
    "look_close": "looks like a rider right ahead", "look_group": "looks like a group racing",
    "look_kerb": "looks like kerbs beside the bike", "look_offtrack": "looks like grass or gravel",
    "look_cockpit": "looks like the dash fills the view", "look_sharp": "looks sharp and well lit",
    LIKED: "looks like moments you voted up",
    "judge_score": "Claude's score of the frames", "judge_rider_close": "Claude: a rider close by",
    "judge_overtake": "Claude: a pass", "judge_deep_lean": "Claude: deep lean",
    "judge_incident": "Claude: a crash, slide or run wide", "judge_nothing_happening": "Claude: nothing happening",
}


def vectorize(features: dict) -> dict[str, float]:
    """The model's inputs from a features snapshot: numbers as they are (a
    missing one gets a ``missing:`` flag instead), yes/no as 0/1, and one
    flag per theme, pace, camera and event type."""
    out: dict[str, float] = {}
    for name in (*NUMERIC, *LOOK_NAMES, *JUDGE_NAMES):
        value = features.get(name)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            out[name] = float(value)
        elif USE_MISSING_FLAGS:
            out[f"missing:{name}"] = 1.0
    for name in FLAGS:
        if features.get(name):
            out[name] = 1.0
    if not USE_CATEGORIES:
        return out
    if features.get("theme"):
        out[f"theme={features['theme']}"] = 1.0
    if features.get("pace"):
        out[f"pace={features['pace']}"] = 1.0
    for cam in features.get("cameras", []) or []:
        out[f"camera={cam}"] = 1.0
    for kind in features.get("event_types", []) or []:
        out[f"event={kind}"] = 1.0
    return out


def blend_weight(n_votes: int, metrics: dict | None = None) -> float:
    """How much the learned score counts against the hand-tuned one: more
    with more votes, and only as far as it predicts days it has not seen.
    *metrics*: the model's stored metrics; without a day-held-out AUC in
    them (an older model, or fewer than ``MIN_DAYS`` days) it counts 0."""
    ramp = min(1.0, max(0.0, (n_votes - BLEND_FROM) / (BLEND_FULL - BLEND_FROM)))
    if metrics is None:
        return float(ramp)
    auc = metrics.get("cv_auc") if metrics.get("cv_by") == "day" else None
    if auc is None:
        return 0.0
    return float(ramp * min(1.0, max(0.0, (auc - AUC_FLOOR) / (AUC_FULL - AUC_FLOOR))))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


@dataclass
class Pairs:
    """Comparisons for ``_fit``: standardized inputs of each a and b,
    target P(a better) (1, 0 or 0.5 for equal) and weight."""

    xa: np.ndarray
    xb: np.ndarray
    t: np.ndarray
    w: np.ndarray


def _fit(
    x: np.ndarray, y: np.ndarray, w: np.ndarray, l2: float = L2, pairs: Pairs | None = None
) -> tuple[np.ndarray, float]:
    """Logistic regression by gradient descent; *x* standardized. With
    *pairs*, a Bradley-Terry loss on score differences is added (the bias
    cancels out of it)."""
    n, d = x.shape
    coef = np.zeros(d)
    bias = 0.0
    diff = pairs.xa - pairs.xb if pairs is not None and len(pairs.t) else None
    total = w.sum() + (pairs.w.sum() if diff is not None else 0.0)
    lr = 0.5
    if diff is None and d > n:
        # Wider than tall (a picture vector per moment): starting from zero,
        # every step keeps coef = x.T @ a, so the same steps run on the n x n
        # Gram matrix instead, the same result for a fraction of the work.
        gram = x @ x.T
        a = np.zeros(n)
        for _ in range(STEPS):
            err = (_sigmoid(gram @ a + bias) - y) * w
            a -= lr * (err + l2 * a) / total
            bias -= lr * err.sum() / total
        return x.T @ a, bias
    for _ in range(STEPS):
        p = _sigmoid(x @ coef + bias)
        err = (p - y) * w
        grad = x.T @ err
        if diff is not None:
            grad = grad + diff.T @ ((_sigmoid(diff @ coef) - pairs.t) * pairs.w)
        coef -= lr * (grad / total + l2 * coef / total)
        bias -= lr * err.sum() / total
    return coef, bias


def _auc(y: np.ndarray, p: np.ndarray) -> float | None:
    pos, neg = p[y == 1], p[y == 0]
    if not len(pos) or not len(neg):
        return None
    wins = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(wins / (len(pos) * len(neg)))


def _pair_wins(y: np.ndarray, p: np.ndarray) -> tuple[float, int]:
    """(wins, pairs): of the up/down pairs in *y*, how many *p* orders right
    (ties half)."""
    pos, neg = p[y == 1], p[y == 0]
    wins = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(wins), len(pos) * len(neg)


def _within_day_auc(y: np.ndarray, p: np.ndarray, days: np.ndarray) -> float | None:
    """AUC over the up/down pairs *within* each day, pooled. A day's own mix
    of ups and downs, or a model that only knows the average day, can't
    move it: a constant score gets exactly 0.5. That is also how the score
    is used, ranking a day's moments against each other."""
    wins = pairs = 0
    for d in set(days.tolist()):
        i = days == d
        w_, n_ = _pair_wins(y[i], p[i])
        wins, pairs = wins + w_, pairs + n_
    return wins / pairs if pairs else None


@dataclass
class Refs:
    """The voted moments with a picture, for ``looks_liked``: unit vectors,
    labels, sample weights and days."""

    vecs: np.ndarray
    y: np.ndarray
    w: np.ndarray
    days: list
    # The picture model the vectors come from (``tags.picture_model``): a
    # moment's vector from another model is another space, even at the same
    # length, and gets no looks_liked. None (models stored before): any.
    picture_model: str | None = None

    @classmethod
    def build(cls, feats: list[dict], y: np.ndarray, w: np.ndarray) -> Refs | None:
        from videobrowser.pictures import model_in_use
        from videobrowser.tags import picture_model

        keep = [i for i, f in enumerate(feats) if f.get("picture")]
        model = model_in_use({str(i): picture_model(feats[i]) for i in keep})
        keep = [i for i in keep if picture_model(feats[i]) == model]
        if not keep:
            return None
        found = {i: _unit(unpack(feats[i]["picture"])) for i in keep}
        # One embedding space: vectors of another picture model (another
        # length) are left out.
        sizes = [v.shape[0] for v in found.values()]
        size = max(set(sizes), key=lambda n: (sizes.count(n), n))
        keep = [i for i in keep if found[i].shape[0] == size]
        if len(keep) < KNN_MIN or len({float(y[i]) for i in keep}) < 2:
            return None
        vecs = np.stack([found[i] for i in keep])
        return cls(vecs, y[keep].astype(float), w[keep].astype(float), [feats[i].get("day") for i in keep], model)

    def looks_liked(self, features: dict) -> float | None:
        """Weighted up share of the ``KNN_K`` most alike voted moments from
        other days than *features*' own (a moment without a day leaves out
        only its own picture), pulled towards the overall up rate."""
        if not features.get("picture"):
            return None
        if self.picture_model is not None:
            from videobrowser.tags import picture_model

            if picture_model(features) != self.picture_model:
                return None
        v = _unit(unpack(features["picture"]))
        if v.shape[0] != self.vecs.shape[1]:
            return None
        sim = self.vecs @ v
        day = features.get("day")
        other = np.array([d != day for d in self.days]) if day else sim < 0.9999
        if not other.any():
            return None
        idx = np.flatnonzero(other)
        top = idx[np.argsort(-sim[idx])[:KNN_K]]
        wt = np.exp((sim[top] - sim[top].max()) / KNN_TAU) * self.w[top]
        base = float(np.average(self.y, weights=self.w))
        return float((wt @ self.y[top] + KNN_PRIOR * base) / (wt.sum() + KNN_PRIOR))

    def to_json(self) -> dict:
        from videobrowser.pictures import pack

        return {
            "vecs": [pack(v) for v in self.vecs], "y": self.y.tolist(), "w": self.w.tolist(), "days": self.days,
            "picture_model": self.picture_model,
        }

    @classmethod
    def from_json(cls, data: dict) -> Refs:
        return cls(
            np.stack([unpack(v) for v in data["vecs"]]), np.array(data["y"], dtype=float),
            np.array(data["w"], dtype=float), list(data["days"]), data.get("picture_model"),
        )


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def inputs(features: dict, refs: Refs | None, tagset=None) -> dict[str, float]:
    """``vectorize`` plus ``looks_liked`` when there are voted pictures, and
    the picture's tag probabilities with a *tagset* (``tags.TagSet``)."""
    vec = vectorize(features)
    if refs is not None:
        liked = refs.looks_liked(features)
        if liked is not None:
            vec[LIKED] = liked
    if tagset is not None:
        vec.update(tagset.inputs(features))
    return vec


def _numeric(name: str) -> bool:
    """A number (missing: the average), not a yes/no flag (missing: 0)."""
    return name in _NUMERIC or name.startswith("tag_")


@dataclass
class Model:
    names: list[str]
    coef: np.ndarray
    bias: float
    mean: np.ndarray
    std: np.ndarray
    refs: Refs | None = None
    tagset: object | None = None  # tags.TagSet

    def standardized(self, features: dict) -> np.ndarray:
        """The moment's inputs as the weights see them."""
        vec = inputs(features, self.refs, self.tagset)
        # A number the moment lacks (no GPS, say) counts as an average one, not
        # as 0, which would make "no GPS" look like a very slow bike.
        x = np.array([vec.get(n, self.mean[i] if _numeric(n) else 0.0) for i, n in enumerate(self.names)])
        return (x - self.mean) / self.std

    def predict(self, features: dict) -> float:
        return float(_sigmoid(np.array([self.standardized(features) @ self.coef + self.bias]))[0])

    def to_json(self) -> dict:
        out = {
            "names": self.names, "coef": self.coef.tolist(), "bias": self.bias,
            "mean": self.mean.tolist(), "std": self.std.tolist(),
        }
        if self.refs is not None:
            out["refs"] = self.refs.to_json()
        if self.tagset is not None:
            out["tags"] = self.tagset.to_json()
        return out

    @classmethod
    def from_json(cls, data: dict) -> Model:
        from videobrowser.tags import TagSet

        return cls(
            list(data["names"]), np.array(data["coef"], dtype=float), float(data["bias"]),
            np.array(data["mean"], dtype=float), np.array(data["std"], dtype=float),
            Refs.from_json(data["refs"]) if data.get("refs") else None,
            TagSet.from_json(data["tags"]) if data.get("tags") else None,
        )


def training_set(db: RatingsDB) -> tuple[list[dict], np.ndarray, np.ndarray, list[str]]:
    """(feature snapshots, labels 1/0, sample weights, day of each) of every
    moment whose latest vote is its own up or down."""
    feats, y, w, days, _ = training_rows(db)
    return feats, y, w, days


def training_rows(
    db: RatingsDB, judge_model: str | None = None
) -> tuple[list[dict], np.ndarray, np.ndarray, list[str], list[set]]:
    """``training_set`` plus each moment's quick tags. *judge_model*: whose
    clip judge answers to attach (None: the model in use, ``judge.answers``)."""
    rows = db.conn.execute(
        """
        SELECT c.clip_key, c.features, c.date_label, v.vote, v.tags FROM clips c
        JOIN (
            SELECT clip_key, vote, tags, inherited_from, ROW_NUMBER() OVER (
                PARTITION BY clip_key ORDER BY voted_at DESC, id DESC
            ) AS n FROM votes
        ) v ON v.clip_key = c.clip_key AND v.n = 1
        WHERE v.vote != 0 AND v.inherited_from IS NULL
        """
    ).fetchall()
    judged = judge_answers(db.conn, judge_model)
    feats, labels, weights, days, tag_sets = [], [], [], [], []
    for row in rows:
        feats.append(judge_attach(json.loads(row["features"] or "{}"), judged.get(row["clip_key"])))
        days.append(row["date_label"])
        labels.append(1.0 if row["vote"] > 0 else 0.0)
        tags = json.loads(row["tags"] or "[]")
        weights.append(max([1.0, *(TAG_WEIGHT.get(t, 1.0) for t in tags)]))
        tag_sets.append(set(tags))
    return feats, np.array(labels), np.array(weights), days, tag_sets


@dataclass
class Comparison:
    """One A-vs-B comparison: the two moments' feature snapshots and days,
    and the result (1: a better, -1: b better, 0: equal)."""

    a: dict
    b: dict
    result: int
    days: tuple[str, str]

    @property
    def target(self) -> float:
        return {1: 1.0, -1: 0.0}.get(self.result, 0.5)


def comparison_set(db: RatingsDB, judge_model: str | None = None) -> list[Comparison]:
    """Every comparison of two known moments (``ratings.compare``)."""
    rows = db.conn.execute(
        """
        SELECT x.a, x.b, ca.features AS fa, cb.features AS fb, ca.date_label AS da, cb.date_label AS dbb, x.result
        FROM comparisons x JOIN clips ca ON ca.clip_key = x.a JOIN clips cb ON cb.clip_key = x.b
        ORDER BY x.compared_at, x.id
        """
    ).fetchall()
    judged = judge_answers(db.conn, judge_model)
    return [
        Comparison(
            judge_attach(json.loads(r["fa"] or "{}"), judged.get(r["a"])),
            judge_attach(json.loads(r["fb"] or "{}"), judged.get(r["b"])),
            int(r["result"]), (r["da"], r["dbb"]),
        )
        for r in rows
    ]


@dataclass
class Labels:
    """Claude's scores standing in for votes: feature snapshots, P(up) and
    days of moments without a vote."""

    feats: list[dict]
    y: np.ndarray
    days: list[str]

    def without(self, days: set[str]) -> Labels:
        keep = [i for i, d in enumerate(self.days) if d not in days]
        return Labels([self.feats[i] for i in keep], self.y[keep], [self.days[i] for i in keep])


def judge_labels(db: RatingsDB, judge_model: str | None = None) -> Labels:
    """The clip judge's scores of the moments nobody voted on, on them or
    on the same footage elsewhere (your own vote always wins). Recordings
    that only copy another are left out, so footage counts once."""
    judged = judge_answers(db.conn, judge_model)
    rows = db.conn.execute(
        """
        SELECT clip_key, recording_id, features, date_label FROM clips WHERE clip_key NOT IN (
            SELECT clip_key FROM (
                SELECT clip_key, vote, ROW_NUMBER() OVER (
                    PARTITION BY clip_key ORDER BY voted_at DESC, id DESC
                ) AS n FROM votes
            ) WHERE n = 1 AND vote != 0
        ) ORDER BY clip_key
        """
    ).fetchall()
    copied = db.copies()
    rows = [r for r in rows if r["clip_key"] in judged and r["recording_id"] not in copied]
    return Labels(
        [judge_attach(json.loads(r["features"] or "{}"), judged[r["clip_key"]]) for r in rows],
        np.array([judged[r["clip_key"]]["score"] / 10.0 for r in rows], dtype=float),
        [r["date_label"] for r in rows],
    )


def fit(
    feats: list[dict],
    y: np.ndarray,
    w: np.ndarray | None = None,
    pairs: list[Comparison] | None = None,
    tags: list[set] | None = None,
    labels: Labels | None = None,
) -> Model:
    """*pairs*: A-vs-B comparisons (Bradley-Terry term). *tags*: each
    moment's quick tags, to learn them from the pictures (``tags.build``)
    and use their probabilities as inputs. *labels*: Claude's scores of
    moments without a vote, ``LABEL_WEIGHT`` of a vote each; which inputs
    join, the tags and ``looks_liked`` still go by the votes alone."""
    w = np.ones(len(y)) if w is None else w
    refs = Refs.build(feats, y, w)
    tagset, held = None, [{} for _ in feats]
    if tags is not None and any(tags):
        from videobrowser.tags import build as build_tags

        tagset, held = build_tags(feats, tags, [f.get("day") or "?" for f in feats])
    # Each voted moment's own looks_liked and tag values come from other
    # days' votes, as they will for a new day.
    vecs = [{**inputs(f, refs), **h} for f, h in zip(feats, held)]
    names = sorted({k for v in vecs for k in v})
    # The picture inputs join once half the votes carry them; until then
    # they would mostly stand for "the days that have pictures".
    names = [
        n for n in names
        if (USE_JUDGE or n not in JUDGE_NAMES)
        and (n not in _HALF_RULE or 2 * sum(1 for v in vecs if n in v) >= len(vecs))
    ]
    if LIKED not in names:
        refs = None
    if labels is not None and len(labels.y):
        vecs += [inputs(f, refs, tagset) for f in labels.feats]
        y = np.concatenate([y, labels.y])
        w = np.concatenate([w, np.full(len(labels.y), LABEL_WEIGHT)])
    # Numbers a moment lacks are NaN here: left out of the mean and spread,
    # then filled with the mean (0 once standardised).
    x = np.array(
        [[v.get(n, np.nan if _numeric(n) else 0.0) for n in names] for v in vecs], dtype=float
    ) if names else np.zeros((len(vecs), 0))
    if len(x):
        seen = ~np.isnan(x)
        count = seen.sum(axis=0)
        total = np.where(seen, x, 0.0).sum(axis=0)
        mean = np.divide(total, count, out=np.zeros(len(names)), where=count > 0)
        x = np.where(seen, x, mean)
        std = np.array([x[seen[:, j], j].std() if count[j] else 1.0 for j in range(len(names))])
    else:
        mean, std = np.zeros(len(names)), np.ones(len(names))
    std = np.where(std > 1e-9, std, 1.0)
    model = Model(names, np.zeros(len(names)), 0.0, mean, std, refs, tagset)
    data = None
    if pairs:
        data = Pairs(
            np.array([model.standardized(c.a) for c in pairs]).reshape(len(pairs), len(names)),
            np.array([model.standardized(c.b) for c in pairs]).reshape(len(pairs), len(names)),
            np.array([c.target for c in pairs]),
            np.full(len(pairs), PAIR_WEIGHT),
        )
    model.coef, model.bias = _fit((x - mean) / std, y, w, pairs=data)
    return model


def _day_folds(days: list[str], folds: int) -> list[np.ndarray]:
    """Index arrays, one per fold, each day wholly in one fold (biggest days
    first into the emptiest fold)."""
    by_day: dict[str, list[int]] = {}
    for i, d in enumerate(days):
        by_day.setdefault(d, []).append(i)
    out: list[list[int]] = [[] for _ in range(min(folds, len(by_day)))]
    for idx in sorted(by_day.values(), key=len, reverse=True):
        min(out, key=len).extend(idx)
    return [np.array(sorted(f)) for f in out]


def cross_validate(
    feats: list[dict],
    y: np.ndarray,
    w: np.ndarray,
    days: list[str] | None = None,
    folds: int = FOLDS,
    pairs: list[Comparison] | None = None,
    tags: list[set] | None = None,
    labels: Labels | None = None,
) -> dict:
    """Accuracy and AUC on held-out votes, None when too few. With *days*
    (and at least ``MIN_DAYS`` of them) whole days are held out, so the model
    is tested on days it has not seen (``cv_by`` "day"); otherwise random
    folds (``cv_by`` "random"), which flatter it. *pairs* train each fold
    when neither moment lies on a held-out day; with whole days held out,
    the comparisons on held-out days give ``cv_pair_accuracy`` (equal ones
    left out). *labels* (``judge_labels``) train each fold too, those on
    held-out days left out; the test is always your own votes."""
    n = len(y)
    pairs = pairs or []
    by_day = days is not None and len(set(days)) >= MIN_DAYS
    meta = {"cv_by": "day" if by_day else "random"}
    if n < folds * 2 or len(set(y.tolist())) < 2:
        return {"cv_accuracy": None, "cv_auc": None, **meta}
    if by_day:
        tests = _day_folds(days, folds)
    else:
        order = np.random.default_rng(0).permutation(n)
        tests = [order[k::folds] for k in range(folds)]
    preds = np.full(n, np.nan)
    right = judged = 0
    def fold_model(test: np.ndarray):
        train = np.setdiff1d(np.arange(n), test)
        if len(set(y[train].tolist())) < 2:
            return None
        held = {days[i] for i in test} if by_day else set()
        return fit(
            [feats[i] for i in train], y[train], w[train],
            [c for c in pairs if not held & set(c.days)] if by_day else pairs,
            [tags[i] for i in train] if tags is not None else None,
            labels.without(held) if labels is not None else None,
        )

    models = [fold_model(test) for test in tests]
    for test, model in zip(tests, models):
        if model is None:
            continue
        held = {days[i] for i in test} if by_day else set()
        preds[test] = [model.predict(feats[i]) for i in test]
        for c in pairs:
            if by_day and c.result and set(c.days) <= held:
                judged += 1
                right += (model.predict(c.a) > model.predict(c.b)) == (c.result > 0)
    ok = ~np.isnan(preds)
    if not ok.any():
        return {"cv_accuracy": None, "cv_auc": None, **meta}
    auc = _within_day_auc(y[ok], preds[ok], np.array(days)[ok]) if by_day else _auc(y[ok], preds[ok])
    out = {
        "cv_accuracy": round(float(((preds[ok] >= 0.5) == (y[ok] == 1)).mean()), 3),
        "cv_auc": None if auc is None else round(auc, 3),
        **meta,
    }
    if judged:
        out["cv_pair_accuracy"] = round(right / judged, 3)
        out["cv_pairs"] = judged
    return out


def train(db: RatingsDB) -> dict | None:
    """Fit a model on the votes, store it as a new version, make it the one
    in use and score every moment with it. None with too few votes (or all
    one way)."""
    feats, y, w, days, tags = training_rows(db)
    if len(y) < MIN_VOTES or len(set(y.tolist())) < 2:
        return None
    pairs = comparison_set(db)
    labels = judge_labels(db)
    model = fit(feats, y, w, pairs, tags, labels)
    metrics = {
        "n": int(len(y)), "up": int(y.sum()), "down": int(len(y) - y.sum()), "pairs": len(pairs),
        "labels": len(labels.y),
        **cross_validate(feats, y, w, days, pairs=pairs, tags=tags, labels=labels),
    }
    if model.tagset is not None:
        metrics["tags"] = model.tagset.report
    cur = db.conn.execute(
        "INSERT INTO models(trained_at, n_votes, weights, metrics) VALUES (?, ?, ?, ?)",
        (datetime.now(timezone.utc).isoformat(timespec="seconds"), int(len(y)),
         json.dumps(model.to_json()), json.dumps(metrics)),
    )
    version = int(cur.lastrowid)
    use(db, version)
    return {"version": version, **metrics}


def use(db: RatingsDB, version: int) -> None:
    """Make model *version* the one in use and score every moment with it."""
    row = db.conn.execute("SELECT weights FROM models WHERE version = ?", (version,)).fetchone()
    if row is None:
        raise KeyError(version)
    db.conn.execute(
        "INSERT INTO meta(key, value) VALUES ('model_version', ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (str(version),),
    )
    model = Model.from_json(json.loads(row["weights"]))
    judged = judge_answers(db.conn)
    updates = [
        (model.predict(judge_attach(json.loads(r["features"] or "{}"), judged.get(r["clip_key"]))), version, r["clip_key"])
        for r in db.conn.execute("SELECT clip_key, features FROM clips")
    ]
    db.conn.executemany("UPDATE clips SET model_score = ?, model_version = ? WHERE clip_key = ?", updates)
    db.conn.commit()


def current(db: RatingsDB) -> tuple[int, Model, dict] | None:
    """(version, model, metrics) in use, None before the first training."""
    meta = db.conn.execute("SELECT value FROM meta WHERE key = 'model_version'").fetchone()
    if meta is None:
        return None
    row = db.conn.execute(
        "SELECT version, weights, metrics FROM models WHERE version = ?", (int(meta["value"]),)
    ).fetchone()
    if row is None:
        return None
    return int(row["version"]), Model.from_json(json.loads(row["weights"])), json.loads(row["metrics"])


def explain(model: Model, top: int = 12) -> list[str]:
    """The strongest weights in plain words: + pulls a moment up, - down,
    per standard deviation of the input."""
    lines = []
    for i in np.argsort(-np.abs(model.coef))[:top]:
        name = model.names[i]
        if abs(model.coef[i]) < 1e-3:
            continue
        lines.append(f"{model.coef[i]:+.2f}  {_plain(name)}")
    return lines


def _plain(name: str) -> str:
    if name.startswith("tag_"):
        return f"looks like \"{name[4:].replace('_', ' ')}\" (picture)"
    if name.startswith("missing:"):
        return f"no {NAMES.get(name[8:], name[8:])} stored"
    if "=" in name:
        kind, value = name.split("=", 1)
        return {"theme": "theme", "pace": "pace", "camera": "camera", "event": "event"}.get(kind, kind) + f" {value}"
    return NAMES.get(name, name)


@dataclass
class Scorer:
    """The model in use and how much it counts, for ranking moments."""

    model: Model
    version: int
    weight: float

    def blend(self, model_score: float, heuristic_rank: float) -> float:
        """*heuristic_rank*: 0..1, the moment's place among the day's by the
        hand-tuned score."""
        return self.weight * model_score + (1.0 - self.weight) * heuristic_rank


def load_scorer(path=None) -> Scorer | None:
    """The scorer from the ratings database, None without a model (or a
    readable database)."""
    import sqlite3

    try:
        db = RatingsDB.open(path)
    except (sqlite3.Error, OSError):
        return None
    try:
        found = current(db)
        if found is None:
            return None
        version, model, metrics = found
        return Scorer(model, version, blend_weight(int(metrics.get("n", 0)), metrics))
    except (sqlite3.Error, ValueError, KeyError):
        return None
    finally:
        db.close()


# --- skipping low scorers (--min-score / --top) ----------------------------

# Themes about our own bike are never skipped.
NEVER_SKIP = frozenset({"crash", "own_off_track"})
DEFAULT_EXPLORE = 0.1


def _explore_draw(key: str) -> float:
    """A stable 0..1 number per moment, so the same moments are explored on
    every run."""
    import hashlib

    return int(hashlib.sha1(f"explore|{key}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def gate(
    items: list[tuple[str, float | None, str]],
    min_score: float = 0.0,
    top: float = 0.0,
    explore: float = DEFAULT_EXPLORE,
) -> dict[str, str | None]:
    """Which of *items* ((key, model score or None, theme), one day) to skip.

    Returns key -> None to keep, "explore: ..." to keep although below the
    bar (so the model keeps seeing what it rates low), or "left out: ..."
    to skip. *min_score*: skip a model score below it (0..1, 0 = off).
    *top*: keep only the best *top* percent by model score (0 = off).
    Moments without a model score, and own crashes and off-track moments,
    are always kept.
    """
    out: dict[str, str | None] = {key: None for key, _, _ in items}
    scored = [(key, p) for key, p, theme in items if p is not None and theme not in NEVER_SKIP]
    if not scored or (min_score <= 0 and top <= 0):
        return out
    best_first = sorted(scored, key=lambda kp: -kp[1])
    keep_n = math.ceil(len(best_first) * min(top, 100.0) / 100.0) if top > 0 else len(best_first)
    for rank, (key, p) in enumerate(best_first):
        reason = None
        if min_score > 0 and p < min_score:
            reason = f"model score {p:.2f} < {min_score:g}"
        elif rank >= keep_n:
            reason = f"model score {p:.2f} not in the top {top:g}%"
        if reason is None:
            continue
        out[key] = f"explore: {reason}, kept to learn from" if _explore_draw(key) < explore else f"left out: {reason}"
    return out
