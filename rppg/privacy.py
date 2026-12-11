"""Privacy-preserving storage, consent, "forget me" and DP statistics.

What is stored (only if the user opts in): pseudonymous ID, timestamp, BPM,
quality score, and the 8 numeric signal-quality features of each window.
What is NEVER stored or transmitted: video frames, face images, face
crops, landmarks, or raw colour traces.
"""
from __future__ import annotations

import hashlib
import json
import os
import secrets
import time
from pathlib import Path

import numpy as np
import pandas as pd

from rppg.quality import FEATURES, SISAQualityModel, load_training_data, save_training_data, shard_of

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
SESSIONS_CSV = DATA_DIR / "sessions.csv"
SALT_FILE = DATA_DIR / ".salt"
BUDGET_FILE = DATA_DIR / "dp_budget.json"
DP_TOTAL_BUDGET = 3.0  # total epsilon the community-statistics page may spend


def _salt() -> bytes:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not SALT_FILE.exists():
        SALT_FILE.write_bytes(secrets.token_bytes(16))
    return SALT_FILE.read_bytes()


def pseudonym(alias: str) -> str:
    """Salted hash: the real alias is never written to disk."""
    return "u_" + hashlib.sha256(_salt() + alias.strip().lower().encode()).hexdigest()[:12]


# --------------------------------------------------------------- session log
def load_sessions() -> pd.DataFrame:
    if SESSIONS_CSV.exists():
        return pd.read_csv(SESSIONS_CSV)
    return pd.DataFrame(columns=["subject_id", "timestamp", "bpm", "p_reliable", "reference_bpm"])


def save_session(subject_id: str, bpm: float, p: float, reference_bpm: float | None = None):
    df = load_sessions()
    row = {"subject_id": subject_id, "timestamp": int(time.time()), "bpm": round(float(bpm), 1),
           "p_reliable": round(float(p), 3),
           "reference_bpm": None if reference_bpm is None else float(reference_bpm)}
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(SESSIONS_CSV, index=False)


def contribute_windows(subject_id: str, estimates, reference_bpm: float, tol: float = 5.0,
                       model: SISAQualityModel | None = None) -> int:
    """Label recent windows against a reference (e.g. smartwatch) BPM, add them
    to the quality-gate training data and (SISA) retrain only the contributor's
    shard, so the model learns from them and can later unlearn them exactly.
    Returns rows added."""
    rows = []
    for e in estimates:
        if e.features and np.isfinite(e.raw_bpm):
            rows.append({**{k: e.features[k] for k in FEATURES},
                         "label": int(abs(e.raw_bpm - reference_bpm) <= tol),
                         "subject_id": subject_id, "source": "user"})
    if rows:
        df = pd.concat([load_training_data(), pd.DataFrame(rows)], ignore_index=True)
        save_training_data(df)
        if model is not None:
            model._fit_shard(df, shard_of(subject_id, model.n_shards))
            model.save()
    return len(rows)


def forget_subject(subject_id: str, model: SISAQualityModel) -> dict:
    """Right to erasure (GDPR Art. 17) + exact machine unlearning."""
    sessions = load_sessions()
    n_sessions = int((sessions["subject_id"] == subject_id).sum())
    sessions[sessions["subject_id"] != subject_id].to_csv(SESSIONS_CSV, index=False)

    train = load_training_data()
    new_train, stats = model.forget(train, subject_id)
    save_training_data(new_train)
    model.save()

    # Verification: shard model must equal a model trained from scratch without the subject.
    oracle = SISAQualityModel(model.n_shards).fit(new_train)
    probe = new_train[FEATURES].values[:500] if len(new_train) else np.zeros((1, len(FEATURES)))
    max_diff = float(np.abs(oracle.predict_proba(probe) - model.predict_proba(probe)).max())
    still_present = int((new_train["subject_id"] == subject_id).sum()) + int(
        (load_sessions()["subject_id"] == subject_id).sum())
    return {**stats, "sessions_removed": n_sessions, "max_pred_diff_vs_oracle": max_diff,
            "rows_remaining_for_subject": still_present}


# --------------------------------------------------------------- DP release
def laplace_mean(values, lo: float, hi: float, epsilon: float, rng=None) -> float:
    """epsilon-DP mean of values clipped to [lo, hi] (Laplace mechanism).
    Sensitivity of the clipped mean (replace-one, n public) = (hi - lo) / n."""
    rng = rng or np.random.default_rng()
    v = np.clip(np.asarray(values, float), lo, hi)
    if len(v) == 0:
        return float("nan")
    return float(v.mean() + rng.laplace(0, (hi - lo) / (len(v) * epsilon)))


def laplace_histogram(values, bins, epsilon: float, rng=None) -> np.ndarray:
    """epsilon-DP histogram: one person changes one bin count by 1 (add/remove),
    so per-bin Laplace(1/epsilon) noise suffices; post-processed to >= 0."""
    rng = rng or np.random.default_rng()
    counts, _ = np.histogram(values, bins=bins)
    return np.maximum(counts + rng.laplace(0, 1 / epsilon, len(counts)), 0)


def budget_spent() -> float:
    if BUDGET_FILE.exists():
        return float(json.loads(BUDGET_FILE.read_text()).get("spent", 0.0))
    return 0.0


def spend_budget(eps: float) -> bool:
    spent = budget_spent()
    if spent + eps > DP_TOTAL_BUDGET + 1e-9:
        return False
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    BUDGET_FILE.write_text(json.dumps({"spent": spent + eps}))
    return True


def reset_budget():
    if BUDGET_FILE.exists():
        os.remove(BUDGET_FILE)
