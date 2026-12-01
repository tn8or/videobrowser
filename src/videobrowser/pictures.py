"""What the picture looks like: one image embedding per second of footage.

A CLIP image model (``open_clip``, optional extra ``pictures``) turns one
frame a second into a vector. Two things come out of it:

* **Looks** (``LOOKS``): each is a pair of plain-English descriptions,
  e.g. "racing on a track" against "parked in a paddock". The share that
  goes to the first is stored per second, so a moment gets numbers like
  ``look_track`` = 0.9 without any votes. They are fixed, so a model trained
  on them stays comparable over time.
* **The vector itself**: a moment's mean vector goes into its features
  snapshot (``picture``, float16, base64), so the learned score can ask
  "does this look like the moments you voted up?" (``learn.py``).

The scan stores both in ``scan.sqlite`` (table ``pictures``). Older scans get
them with ``videobrowser pictures -o OUT``, without a full rescan.
"""

from __future__ import annotations

import base64
import json
import math
from dataclasses import dataclass, field

import numpy as np

# open_clip model and weights. ViT-B/16 trained on DataComp-1B (MIT): good
# zero-shot accuracy at a size every GPU, Apple Silicon and even a CPU manage
# at one frame a second. Its tokenizer is built into open_clip.
DEFAULT_MODEL = "ViT-B-16:datacomp_xl_s13b_b90k"
EVERY_S = 1.0
BATCH = 32
# shorts --dedup: two moments of a day look alike from this similarity of
# their day-centred picture vectors (``centred_similarity``). Raw CLIP vectors
# of one day's track footage are all alike (median 0.93 between moments on
# the first 531), so raw cosine cannot tell a repeat; centred on the day the
# median pair is about 0 and 0.9 is the top 1%, mostly the same seconds cut
# twice. Chosen on that data: see README.
DEFAULT_DEDUP = 0.9
# Fewer moments with a picture than this in a day: no centring, no dedup.
DEDUP_MIN_MOMENTS = 5
# Read only the keyframes when they are at most this far apart: a frame up
# to this much off its second looks the same, and it halves what is read.
KEYFRAME_GAP_S = 1.5
# Every frame a keyframe (ProRes from Final Cut): seek to one frame a second
# instead (``decode.seek_frames``, needs PyAV), which reads 1/25 of the file.
INTRA_GAP_S = 0.1
# CLIP's own temperature for zero-shot classification.
LOGIT_SCALE = 100.0

# name -> (what it looks like, what it looks like otherwise).
LOOKS: dict[str, tuple[str, str]] = {
    "look_track": (
        "a photo of a motorcycle racing on a race track",
        "a photo of motorcycles parked in a paddock with people, tents and vans",
    ),
    "look_corner": (
        "a photo from a motorcycle leaning hard into a corner on a race track",
        "a photo from a motorcycle riding straight down a long straight",
    ),
    "look_close": (
        "a photo of another motorcycle racer right in front of the camera",
        "a photo of an empty race track ahead",
    ),
    "look_group": (
        "a photo of a group of motorcycles racing close together",
        "a photo of a single motorcycle alone on a race track",
    ),
    "look_kerb": (
        "a photo of red and white kerbs right beside the motorcycle",
        "a photo of plain grey asphalt",
    ),
    "look_offtrack": (
        "a photo of a motorcycle riding on grass or gravel",
        "a photo of a motorcycle riding on asphalt",
    ),
    "look_cockpit": (
        "a photo of the dashboard and handlebars of a motorcycle filling the view",
        "a photo of the view ahead on a race track",
    ),
    "look_sharp": (
        "a sharp, clear, well-lit photo",
        "a blurry, dark or overexposed photo",
    ),
}


def pack(vec: np.ndarray) -> str:
    """*vec* as float16 base64 (1 KB for 512 numbers)."""
    return base64.b64encode(np.asarray(vec, dtype="<f2").tobytes()).decode("ascii")


def unpack(text: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(text), dtype="<f2").astype(np.float32)


def unit(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0 else vec


def centred_similarity(vecs: np.ndarray) -> np.ndarray:
    """Cosine similarity between *vecs* (one per row) after taking away
    their mean: what sets each apart from the rest of the day, not the
    track, sky and dash they all share."""
    v = np.asarray(vecs, dtype=np.float32)
    v = v - v.mean(axis=0)
    v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
    return v @ v.T


class PictureModel:
    """The open_clip model, loaded once. ``encode`` turns BGR frames into
    unit vectors; ``looks`` scores vectors against ``LOOKS``."""

    def __init__(self, spec: str = DEFAULT_MODEL, device: str = "cpu") -> None:
        import open_clip
        import torch

        name, _, tag = spec.partition(":")
        model, _, _ = open_clip.create_model_and_transforms(name, pretrained=tag or None, device=device)
        model.eval()
        self.spec = spec
        self.device = device
        self.model = model
        self._torch = torch
        cfg = getattr(model.visual, "preprocess_cfg", {}) or {}
        size = getattr(model.visual, "image_size", 224)
        self.size = int(size[0] if isinstance(size, (tuple, list)) else size)
        self.mean = np.array(cfg.get("mean", (0.48145466, 0.4578275, 0.40821073)), dtype=np.float32)
        self.std = np.array(cfg.get("std", (0.26862954, 0.26130258, 0.27577711)), dtype=np.float32)
        self._tokenizer = open_clip.get_tokenizer(name)
        self.text = self.encode_text([t for pair in LOOKS.values() for t in pair])

    def encode_text(self, texts: list[str]) -> np.ndarray:
        """Unit vectors of *texts*, in the pictures' space (``search``)."""
        torch = self._torch
        with torch.no_grad():
            enc = self.model.encode_text(self._tokenizer(texts).to(self.device)).float()
            enc = enc / enc.norm(dim=-1, keepdim=True)
        return enc.cpu().numpy()

    def _prepare(self, image: np.ndarray) -> np.ndarray:
        import cv2

        # Squashed, not centre-cropped: a rider at the frame's edge counts too.
        rgb = cv2.cvtColor(cv2.resize(image, (self.size, self.size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        return ((rgb.astype(np.float32) / 255.0 - self.mean) / self.std).transpose(2, 0, 1)

    def encode(self, images: list[np.ndarray]) -> np.ndarray:
        torch = self._torch
        batch = torch.from_numpy(np.stack([self._prepare(im) for im in images])).to(self.device)
        with torch.no_grad():
            out = self.model.encode_image(batch).float()
            out = out / out.norm(dim=-1, keepdim=True)
        return out.cpu().numpy()

    def looks(self, vecs: np.ndarray) -> list[dict[str, float]]:
        return looks_from_similarity(np.asarray(vecs, dtype=np.float32) @ self.text.T)


def looks_from_similarity(sim: np.ndarray) -> list[dict[str, float]]:
    """Per row of cosine similarities to the ``LOOKS`` texts (pairs in
    order), the share that goes to each pair's first description."""
    out = []
    for row in np.atleast_2d(sim):
        looks = {}
        for i, name in enumerate(LOOKS):
            yes, no = float(row[2 * i]), float(row[2 * i + 1])
            looks[name] = round(1.0 / (1.0 + math.exp(-LOGIT_SCALE * (yes - no))), 3)
        out.append(looks)
    return out


@dataclass
class PictureSampler:
    """Takes one frame per ``EVERY_S`` seconds from the scan's frames and
    embeds them ``BATCH`` at a time. *model*: anything with ``encode`` and
    ``looks`` (``PictureModel``)."""

    model: object
    every: float = EVERY_S
    rows: list[tuple[float, np.ndarray, dict]] = field(default_factory=list)
    _pending: list[tuple[float, np.ndarray]] = field(default_factory=list)
    _next: float = 0.0

    def add(self, t: float, image: np.ndarray) -> None:
        if t + 1e-6 < self._next:
            return
        self._next = math.floor(t / self.every + 1e-6) * self.every + self.every
        self._pending.append((t, image))
        if len(self._pending) >= BATCH:
            self.flush()

    def flush(self) -> None:
        if not self._pending:
            return
        times = [t for t, _ in self._pending]
        vecs = self.model.encode([im for _, im in self._pending])
        self.rows.extend(zip(times, vecs, self.model.looks(vecs)))
        self._pending = []

    def finish(self) -> list[tuple[float, np.ndarray, dict]]:
        self.flush()
        return self.rows


def load_model(spec: str, device: str) -> PictureModel | None:
    """The picture model, None (with the reason printed) when open_clip is
    not installed or the weights cannot be loaded."""
    try:
        return PictureModel(spec, device)
    except ImportError:
        print("pictures: open_clip not installed (pip install -e \".[pictures]\"); skipped")
    except Exception as exc:  # weights not downloadable, unknown model, ...
        print(f"pictures: could not load {spec} ({exc}); skipped")
    return None


def model_in_use(models: dict[str, str]) -> str | None:
    """The picture model to read (*models*: ``ScanDB.picture_models``):
    ``DEFAULT_MODEL`` when any recording has it, else the most common one.
    Vectors of two models are different spaces, so a day partly embedded
    again with another ``--picture-model`` must not mix them."""
    if not models:
        return None
    counts: dict[str, int] = {}
    for m in models.values():
        counts[m] = counts.get(m, 0) + 1
    return DEFAULT_MODEL if DEFAULT_MODEL in counts else max(counts, key=lambda m: (counts[m], m))


def _same_size(vecs: list[np.ndarray]) -> list[np.ndarray]:
    """*vecs* of the most common length only (one embedding space)."""
    if not vecs:
        return vecs
    sizes: dict[int, int] = {}
    for v in vecs:
        sizes[v.shape[0]] = sizes.get(v.shape[0], 0) + 1
    size = max(sizes, key=lambda n: (sizes[n], n))
    return [v for v in vecs if v.shape[0] == size]


def moment_picture(rows: list[tuple[float, bytes | np.ndarray, str | dict]]) -> dict:
    """Features of a moment from its pictures rows ``(t, vector, looks)``:
    the mean of each look, and the mean vector (``picture``)."""
    if not rows:
        return {}
    out: dict = {}
    looks = [json.loads(lk) if isinstance(lk, str) else lk for _, _, lk in rows]
    for name in LOOKS:
        values = [lk[name] for lk in looks if name in lk]
        if values:
            out[name] = round(float(np.mean(values)), 3)
    vecs = [np.frombuffer(v, dtype="<f2").astype(np.float32) if isinstance(v, (bytes, bytearray, memoryview)) else np.asarray(v, dtype=np.float32) for _, v, _ in rows]
    out["picture"] = pack(unit(np.mean(_same_size(vecs), axis=0)))
    return out


def embed_recording(recording, rotation: int, model, max_side: int = 448) -> list[tuple[float, np.ndarray, dict]]:
    """Pictures rows for a whole recording, decoded at one frame a second
    (``videobrowser pictures``, for scans made before pictures existed)."""
    from videobrowser.decode import FrameDecoder, keyframe_gap

    from videobrowser.proxies import proxy_for

    sampler = PictureSampler(model)
    for chapter in recording.chapters:
        if proxy_for(chapter.path) != chapter.path:
            # A local proxy: reading it whole is quick (FrameDecoder picks it).
            with FrameDecoder(chapter.path, chapter.info, fps=1.0 / EVERY_S, max_side=max_side, rotation=rotation) as dec:
                for frame in dec.frames():
                    sampler.add(chapter.offset + frame.t, frame.image)
            continue
        gap = keyframe_gap(chapter.path)
        if gap is not None and gap <= INTRA_GAP_S and _seeked(chapter, rotation, max_side, sampler):
            continue
        keyframes = gap is not None and gap <= KEYFRAME_GAP_S
        with FrameDecoder(
            chapter.path, chapter.info, fps=1.0 / EVERY_S, max_side=max_side, rotation=rotation, keyframes=keyframes
        ) as dec:
            for frame in dec.frames():
                sampler.add(chapter.offset + frame.t, frame.image)
    return sampler.finish()


def _seeked(chapter, rotation: int, max_side: int, sampler: PictureSampler) -> bool:
    """Feed *sampler* one frame a second of an all-intra *chapter* by
    seeking (``decode.seek_frames``). False when PyAV is not installed or
    cannot read the file before the first frame: the caller then decodes
    it whole."""
    from videobrowser.decode import seek_frames

    fed = 0
    try:
        for frame in seek_frames(chapter.path, chapter.info, EVERY_S, max_side, rotation):
            sampler.add(chapter.offset + frame.t, frame.image)
            fed += 1
    except ImportError:
        return False
    except Exception as exc:  # av.error.FFmpegError and friends
        if not fed:
            print(f"pictures: seeking {chapter.path} failed ({exc}); reading it whole")
            return False
        print(f"pictures: seeking {chapter.path} stopped after {fed} s ({exc})")
    return True


def fill_ratings(scan_db, ratings_db) -> int:
    """Give the moments in the ratings database that have no picture yet
    their picture features from *scan_db*'s pictures (first piece's
    recording over the moment's span), the way ``shorts`` does. Moments
    only ``verticals`` or an older ``shorts`` run registered, or another
    machine sent, otherwise keep voting without pictures. Returns how many
    were filled."""
    from videobrowser.ratings import _now

    model = model_in_use(scan_db.picture_models())
    have = scan_db.recordings_with_pictures(model)
    now = _now()
    updates = []
    for row in ratings_db.conn.execute(
        "SELECT clip_key, date_label, recording_id, t_start, t_end, features FROM clips"
    ).fetchall():
        if row["recording_id"] not in have:
            continue
        features = json.loads(row["features"] or "{}")
        if features.get("picture"):
            continue
        found = moment_picture(scan_db.pictures_between(row["recording_id"], row["t_start"] - 0.5, row["t_end"] + 0.5))
        if not found:
            continue
        features.update(found)
        features["day"] = row["date_label"]
        if model:
            features["picture_model"] = model
        updates.append((json.dumps(features, sort_keys=True), now, row["clip_key"]))
    ratings_db.conn.executemany("UPDATE clips SET features = ?, last_seen = ? WHERE clip_key = ?", updates)
    ratings_db.conn.commit()
    return len(updates)
