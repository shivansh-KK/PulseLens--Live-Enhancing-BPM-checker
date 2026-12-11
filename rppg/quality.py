"""Learned signal-quality gate ("should we trust this BPM?").

The gate is a small logistic-regression model over interpretable
signal-quality features. It is the app's main *anti-hallucination* device:
when the model is not confident that the spectral peak is a real pulse, the
UI shows "measuring..." instead of a made-up number.

Two Responsible-AI mechanisms live here:

* **SISA training** (Sharded, Isolated, Sliced, Aggregated; Bourtoule et al.,
  2021). Each person's data lives in exactly one shard, so "forget me" only
  retrains that shard and the result is *exactly* the model that would have
  been trained without them (exact machine unlearning).
* **DP-GD** (differentially private full-batch gradient descent) with
  per-example gradient clipping, Gaussian noise and a Renyi-DP accountant.

Features are scaled with fixed, data-independent constants, so scaling
leaks nothing about the training data, which keeps the DP guarantee clean.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "quality_sisa.json"
TRAIN_CSV = ROOT / "data" / "quality_training.csv"

FEATURES = ["snr_db", "log_peak_ratio", "agreement", "motion", "brightness", "face_frac", "clipped",
            "pulse_chroma"]
_CENTER = np.array([0.0, 1.0, 5.0, 0.0, 0.4, 0.9, 0.0, 0.15])
_SCALE = np.array([5.0, 1.0, 10.0, 0.05, 0.2, 0.1, 0.1, 0.15])
# Raw-value clipping before scaling. The pulse-colour signature is clipped to
# [-0.1, 0.3]: a real pulse sits near +0.3 and anything higher is typically
# noise, so values above 0.3 carry no extra evidence. Clipping makes the
# feature monotonic, which a linear model can use.
_RAW_LO = np.array([-30, -5, 0, 0, 0, 0, 0, -0.1])
_RAW_HI = np.array([30, 5, 60, 1, 1, 1, 1, 0.3])


def scale_features(X) -> np.ndarray:
    X = np.clip(np.asarray(X, dtype=float), _RAW_LO, _RAW_HI)
    return np.clip((X - _CENTER) / _SCALE, -5.0, 5.0)


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


class LogisticModel:
    def __init__(self, w=None, b: float = 0.0):
        self.w = np.zeros(len(FEATURES)) if w is None else np.asarray(w, float)
        self.b = float(b)

    def predict_proba(self, X) -> np.ndarray:
        return _sigmoid(scale_features(X) @ self.w + self.b)

    def fit(self, X, y, l2: float = 5e-2, epochs: int = 400, lr: float = 0.5):
        Z = scale_features(X)
        y = np.asarray(y, float)
        n = len(y)
        for _ in range(epochs):
            p = _sigmoid(Z @ self.w + self.b)
            g = p - y
            self.w -= lr * (Z.T @ g / n + l2 * self.w)
            self.b -= lr * g.mean()
        return self

    def to_dict(self):
        return {"w": self.w.tolist(), "b": self.b}

    @classmethod
    def from_dict(cls, d):
        return cls(d["w"], d["b"])


# ------------------------------------------------------------------------- DP
def rdp_epsilon(sigma: float, steps: int, delta: float) -> float:
    """(epsilon, delta) of `steps` compositions of the Gaussian mechanism with
    noise multiplier `sigma` (sensitivity 1), via Renyi DP (Mironov 2017):
    eps_RDP(alpha) = steps * alpha / (2 sigma^2), converted with
    eps = eps_RDP + log(1/delta) / (alpha - 1), minimised over alpha."""
    alphas = np.concatenate([np.linspace(1.01, 10, 300), np.linspace(10.5, 512, 400)])
    eps = steps * alphas / (2 * sigma**2) + np.log(1 / delta) / (alphas - 1)
    return float(eps.min())


def calibrate_sigma(epsilon: float, delta: float, steps: int) -> float:
    lo, hi = 1e-2, 1e4
    for _ in range(100):
        mid = np.sqrt(lo * hi)
        if rdp_epsilon(mid, steps, delta) > epsilon:
            lo = mid
        else:
            hi = mid
    return hi


def dp_fit(X, y, epsilon: float, delta: float = 1e-5, clip: float = 1.0, epochs: int = 60,
           lr: float = 0.5, l2: float = 5e-2, seed: int = 0):
    """Differentially private logistic regression (full-batch DP-GD).

    Each step: per-example gradients are clipped to L2 norm `clip`, summed,
    and Gaussian noise N(0, (sigma*clip)^2) is added. Neighbouring datasets
    differ by adding/removing one window; n is treated as public."""
    rng = np.random.default_rng(seed)
    Z = np.hstack([scale_features(X), np.ones((len(X), 1))])
    y = np.asarray(y, float)
    n = len(y)
    sigma = calibrate_sigma(epsilon, delta, epochs)
    theta = np.zeros(Z.shape[1])
    for _ in range(epochs):
        p = _sigmoid(Z @ theta)
        G = (p - y)[:, None] * Z
        norms = np.linalg.norm(G, axis=1, keepdims=True)
        G = G / np.maximum(1.0, norms / clip)
        noisy = G.sum(axis=0) + rng.normal(0, sigma * clip, size=theta.shape)
        reg = l2 * np.concatenate([theta[:-1], [0.0]])
        theta -= lr * (noisy / n + reg)
    return LogisticModel(theta[:-1], theta[-1]), sigma


# ----------------------------------------------------------------------- SISA
def shard_of(subject_id: str, n_shards: int) -> int:
    return int(hashlib.sha256(str(subject_id).encode()).hexdigest(), 16) % n_shards


class SISAQualityModel:
    def __init__(self, n_shards: int = 4):
        self.n_shards = n_shards
        self.models: dict[int, LogisticModel] = {}

    def _fit_shard(self, df: pd.DataFrame, k: int):
        part = df[df["subject_id"].map(lambda s: shard_of(s, self.n_shards)) == k]
        if len(part) >= 10 and part["label"].nunique() == 2:
            self.models[k] = LogisticModel().fit(part[FEATURES].values, part["label"].values)
        else:
            self.models.pop(k, None)

    def fit(self, df: pd.DataFrame):
        for k in range(self.n_shards):
            self._fit_shard(df, k)
        return self

    def predict_proba(self, X) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, float))
        if not self.models:
            return np.full(len(X), 0.5)
        return np.mean([m.predict_proba(X) for m in self.models.values()], axis=0)

    def forget(self, df: pd.DataFrame, subject_id: str):
        """Exact unlearning: drop the subject's rows, retrain only their shard."""
        k = shard_of(subject_id, self.n_shards)
        mask = df["subject_id"] == subject_id
        new_df = df[~mask].reset_index(drop=True)
        t0 = time.perf_counter()
        self._fit_shard(new_df, k)
        shard_time = time.perf_counter() - t0
        t0 = time.perf_counter()
        SISAQualityModel(self.n_shards).fit(new_df)
        full_time = time.perf_counter() - t0
        return new_df, {
            "shard": k,
            "rows_removed": int(mask.sum()),
            "shard_retrain_s": shard_time,
            "full_retrain_s": full_time,
        }

    def to_dict(self):
        return {"n_shards": self.n_shards, "features": FEATURES,
                "models": {str(k): m.to_dict() for k, m in self.models.items()}}

    @classmethod
    def from_dict(cls, d):
        obj = cls(d["n_shards"])
        obj.models = {int(k): LogisticModel.from_dict(v) for k, v in d["models"].items()}
        return obj

    def save(self, path: Path = MODEL_PATH):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=1))

    @classmethod
    def load(cls, path: Path = MODEL_PATH):
        return cls.from_dict(json.loads(path.read_text()))


def load_training_data() -> pd.DataFrame:
    if TRAIN_CSV.exists():
        return pd.read_csv(TRAIN_CSV)
    return pd.DataFrame(columns=FEATURES + ["label", "subject_id", "source"])


def save_training_data(df: pd.DataFrame):
    TRAIN_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(TRAIN_CSV, index=False)


def load_or_train(progress=None) -> SISAQualityModel:
    """Load the saved gate, or bootstrap it from synthetic data (first run)."""
    if MODEL_PATH.exists():
        return SISAQualityModel.load()
    df = load_training_data()
    if len(df) == 0:
        from rppg.synth import make_quality_training_set

        df = make_quality_training_set(progress=progress)
        save_training_data(df)
    model = SISAQualityModel().fit(df)
    model.save()
    return model
