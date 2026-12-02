"""Quick tags guessed from the picture: is this the paddock, boring, the
wrong theme?

The rating page's quick tags (``ratings.py``) say more than up or down: a
moment tagged "paddock" was down because it is not on track at all. For each
tag with at least ``MIN_POSITIVES`` tagged moments, a small logistic
regression (the same numpy fit as ``learn.py``) learns it from the moments'
mean picture vectors (``pictures.py``): the tagged moments against the voted
moments with no tag at all. Like the learned score it is checked on days it
has not seen (whole days held out, ``learn._day_folds``), and a tag is only
used when that AUC is at least ``MIN_AUC``.

What uses them (``TagSet``, stored with the learned score's model):

- ``learn.py``: each tag's probability is an input of the learned score
  (``tag_paddock`` etc.). A voted moment's own value comes from a model
  that did not see its day, as it will be for a new day.
- ``shorts``: a moment the picture says is the paddock (or a bad picture)
  with ``SURE`` probability or more is left out, and one that is surely the
  wrong theme goes to the mixed action shorts, as the rated tags do
  (``--no-picture-tags`` turns this off).
- the rating page shows e.g. "probably paddock 87%".

The picture says that a theme is wrong, not which one is right (the tags
do not say either), so a wrong theme is not turned into another theme.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from videobrowser.pictures import unit, unpack
from videobrowser.ratings import BAD_PICTURE, NOT_TOGETHER, PADDOCK, WRONG_CAMERA, WRONG_THEME

BORING = "boring"
GREAT = "great"
# The tags a picture might tell, in this order.
TAGS = (PADDOCK, BAD_PICTURE, BORING, GREAT, WRONG_THEME, WRONG_CAMERA, NOT_TOGETHER)
MIN_POSITIVES = 20
MIN_AUC = 0.75
FOLDS = 5
# Same ridge as the learned score's (``learn.L2``), fixed beforehand.
L2 = 10.0
# How sure the picture must be before shorts acts on a tag.
SURE = 0.9
# Tags shorts acts on: these leave the moment out, wrong theme moves it.
LEAVE_OUT = (PADDOCK, BAD_PICTURE)
# Shown on the rating page from this probability.
SHOW_FROM = 0.5


def feature_name(tag: str) -> str:
    return "tag_" + tag.replace(" ", "_")


def picture_model(features: dict) -> str:
    """The picture model a snapshot's vector came from; snapshots from
    before that was stored all came from the default one."""
    from videobrowser.pictures import DEFAULT_MODEL

    return features.get("picture_model") or DEFAULT_MODEL


def _vec(features: dict, model: str | None = None) -> np.ndarray | None:
    """The snapshot's unit picture vector, None without one or when it came
    from another picture model than *model*."""
    pic = features.get("picture")
    if not pic or (model is not None and picture_model(features) != model):
        return None
    try:
        return unit(unpack(pic))
    except ValueError:
        return None


@dataclass
class TagModel:
    """Logistic regression on a centred picture vector."""

    mean: np.ndarray
    scale: float
    coef: np.ndarray
    bias: float

    def predict(self, vecs: np.ndarray) -> np.ndarray:
        from videobrowser.learn import _sigmoid

        return _sigmoid(((np.atleast_2d(vecs) - self.mean) / self.scale) @ self.coef + self.bias)

    def to_json(self) -> dict:
        from videobrowser.pictures import pack

        return {"mean": pack(self.mean), "scale": self.scale, "coef": self.coef.tolist(), "bias": self.bias}

    @classmethod
    def from_json(cls, data: dict) -> TagModel:
        return cls(unpack(data["mean"]), float(data["scale"]), np.array(data["coef"], dtype=float), float(data["bias"]))


def fit_tag(x: np.ndarray, y: np.ndarray) -> TagModel:
    from videobrowser.learn import _fit

    mean = x.mean(axis=0)
    scale = float((x - mean).std()) or 1.0
    coef, bias = _fit((x - mean) / scale, y, np.ones(len(y)), l2=L2)
    return TagModel(mean, scale, coef, bias)


def fit_tags(x: np.ndarray, y: np.ndarray, trains: list[np.ndarray]) -> list[TagModel]:
    """``fit_tag(x[t], y[t])`` for each row selection *t* of *trains*, all
    trained at once: the same gradient steps as ``learn._fit``'s Gram form,
    with each fit's rows outside *t* weighted 0 (they never move). One
    batched product per step instead of one small fit after another, which
    is what made re-weighing between rating rounds slow."""
    from videobrowser.learn import STEPS, _sigmoid

    k, n = len(trains), len(y)
    means = np.stack([x[t].mean(axis=0) for t in trains])
    scales = np.array([float((x[t] - means[j]).std()) or 1.0 for j, t in enumerate(trains)])
    proj = means @ x.T  # k x n: mean_j . x_i
    grams = (
        (x @ x.T)[None]
        - proj[:, :, None]
        - proj[:, None, :]
        + (means * means).sum(axis=1)[:, None, None]
    ) / (scales**2)[:, None, None]
    w = np.zeros((k, n))
    for j, t in enumerate(trains):
        w[j, t] = 1.0
    total = w.sum(axis=1)
    a = np.zeros((k, n))
    bias = np.zeros(k)
    lr = 0.5
    for _ in range(STEPS):
        err = (_sigmoid(np.matmul(grams, a[:, :, None])[:, :, 0] + bias[:, None]) - y[None, :]) * w
        a -= lr * (err + L2 * a) / total[:, None]
        bias -= lr * err.sum(axis=1) / total
    return [
        TagModel(means[j], float(scales[j]), ((x - means[j]) / scales[j]).T @ a[j], float(bias[j]))
        for j in range(k)
    ]


def _labelled(
    feats: list[dict], tags: list[set], tag: str, model: str | None = None
) -> tuple[list[int], np.ndarray]:
    """(indices, labels): moments tagged *tag* (1) and those with no tag at
    all (0), among those with a picture."""
    idx, y = [], []
    for i, (f, t) in enumerate(zip(feats, tags)):
        if _vec(f, model) is None:
            continue
        if tag in t:
            idx.append(i)
            y.append(1.0)
        elif not t:
            idx.append(i)
            y.append(0.0)
    return idx, np.array(y)


@dataclass
class TagSet:
    """The tag models that passed (``models``), and for every tag tried its
    counts and held-out AUC (``report``)."""

    models: dict[str, TagModel] = field(default_factory=dict)
    report: dict[str, dict] = field(default_factory=dict)
    # The picture model the tags were learned on: vectors of another one are
    # another space, even at the same length.
    picture_model: str | None = None

    def predict(self, features: dict) -> dict[str, float]:
        """{tag: probability} for a moment with a picture, {} without."""
        v = _vec(features, self.picture_model)
        if v is None or not self.models:
            return {}
        out = {}
        for tag, model in self.models.items():
            if v.shape[0] == model.mean.shape[0]:
                out[tag] = round(float(model.predict(v)[0]), 3)
        return out

    def inputs(self, features: dict) -> dict[str, float]:
        """``predict`` as learned-score inputs (``tag_paddock`` etc.)."""
        return {feature_name(t): p for t, p in self.predict(features).items()}

    def to_json(self) -> dict:
        return {
            "models": {t: m.to_json() for t, m in self.models.items()},
            "report": self.report,
            "picture_model": self.picture_model,
        }

    @classmethod
    def from_json(cls, data: dict) -> TagSet:
        return cls(
            {t: TagModel.from_json(m) for t, m in data.get("models", {}).items()},
            data.get("report", {}),
            data.get("picture_model"),
        )


def build(
    feats: list[dict], tags: list[set], days: list[str], with_out_of_day: bool = True
) -> tuple[TagSet, list[dict[str, float]]]:
    """Train every tag with enough positives, keep those that pass on
    unseen days. Returns the set and, per moment, its tag inputs from
    models that did not see its day (empty for moments without a picture
    or when *with_out_of_day* is off)."""
    from videobrowser.learn import _auc, _day_folds

    from videobrowser.pictures import model_in_use

    pic_model = model_in_use({str(i): picture_model(f) for i, f in enumerate(feats) if f.get("picture")})
    result = TagSet(picture_model=pic_model)
    held: list[dict[str, float]] = [{} for _ in feats]
    for tag in TAGS:
        idx, y = _labelled(feats, tags, tag, pic_model)
        pos = int(y.sum()) if len(y) else 0
        entry = {"positives": pos, "negatives": int(len(y) - pos), "days": len({days[i] for i in idx}) if idx else 0}
        result.report[tag] = entry
        if pos < MIN_POSITIVES or len(y) - pos < MIN_POSITIVES:
            entry["auc"] = None
            continue
        vecs = [_vec(feats[i], pic_model) for i in idx]
        size = max({v.shape[0] for v in vecs}, key=[v.shape[0] for v in vecs].count)
        keep = [j for j, v in enumerate(vecs) if v.shape[0] == size]  # one picture model
        idx, y = [idx[j] for j in keep], y[keep]
        x = np.stack([vecs[j] for j in keep])
        lab_days = [days[i] for i in idx]
        pred = np.full(len(y), np.nan)
        folds = _day_folds(lab_days, FOLDS) if len(set(lab_days)) >= 2 else []
        trains = {k: np.setdiff1d(np.arange(len(y)), test) for k, test in enumerate(folds)}
        trains = {k: t for k, t in trains.items() if len(set(y[t].tolist())) >= 2}
        # Every fold's model and the full one, trained together.
        fitted = fit_tags(x, y, [*trains.values(), np.arange(len(y))])
        fold_models: dict[int, TagModel] = dict(zip(trains, fitted))
        for k, model in fold_models.items():
            pred[folds[k]] = model.predict(x[folds[k]])
        ok = ~np.isnan(pred)
        auc = _auc(y[ok], pred[ok]) if ok.any() else None
        entry["auc"] = None if auc is None else round(auc, 3)
        if auc is None or auc < MIN_AUC:
            continue
        full = fitted[-1]
        result.models[tag] = full
        if not with_out_of_day:
            continue
        # Each moment with a picture gets this tag's value from the model of
        # the fold that held its day out; a day with no tag votes at all was
        # never seen, so the full model is fine there.
        day_fold = {lab_days[j]: k for k, test in enumerate(folds) for j in test}
        for i, f in enumerate(feats):
            v = _vec(f, pic_model)
            if v is None or v.shape[0] != size:
                continue
            k = day_fold.get(days[i])
            model = full if k is None else fold_models.get(k)
            if model is not None:
                held[i][feature_name(tag)] = float(model.predict(v)[0])
    return result, held


# --- rating rounds where a tag is least sure (``rate``, order "tags") -----

# A tag is asked about from this many tagged moments (a provisional model,
# not held to MIN_AUC: it only chooses what to show).
ASK_FROM = 3
ROUND = 15


def tag_round(candidates: list[dict], feats: list[dict], tags: list[set], size: int = ROUND) -> list[dict]:
    """A rating round for the quick tags: the unrated *candidates*
    (``rate.list_moments``) each tag's picture model is least sure of
    (probability nearest 0.5), the tags with the fewest examples first and
    taking turns. *feats* / *tags*: the voted moments' snapshots and quick
    tags (``learn.training_rows``). Each pick says which tag it asks about
    (``ask``, ``ask_p``)."""
    from videobrowser.pictures import model_in_use

    pic_model = model_in_use({str(i): picture_model(f) for i, f in enumerate(feats) if f.get("picture")})
    pool = [(m, _vec(m.get("features") or {}, pic_model)) for m in candidates]
    pool = [(m, v) for m, v in pool if v is not None]
    if not pool:
        return []
    queues = []
    for tag in TAGS:
        idx, y = _labelled(feats, tags, tag, pic_model)
        pos = int(y.sum()) if len(y) else 0
        if pos < ASK_FROM or len(y) - pos < ASK_FROM:
            continue
        vecs = [_vec(feats[i], pic_model) for i in idx]
        size_ = max({v.shape[0] for v in vecs}, key=[v.shape[0] for v in vecs].count)
        keep = [j for j, v in enumerate(vecs) if v.shape[0] == size_]
        model = fit_tag(np.stack([vecs[j] for j in keep]), y[keep])
        usable = [(m, v) for m, v in pool if v.shape[0] == size_]
        if not usable:
            continue
        p = model.predict(np.stack([v for _, v in usable]))
        order = np.argsort(np.abs(p - 0.5))
        queues.append((pos, tag, [(usable[i][0], float(p[i])) for i in order]))
    queues.sort(key=lambda q: q[0])
    out: list[dict] = []
    seen: set[str] = set()
    while len(out) < size and any(q[2] for q in queues):
        for _, tag, queue in queues:
            while queue and queue[0][0]["key"] in seen:
                queue.pop(0)
            if queue and len(out) < size:
                m, p = queue.pop(0)
                seen.add(m["key"])
                out.append({**m, "ask": tag, "ask_p": round(p, 3)})
    return out
