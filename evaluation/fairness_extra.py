"""Equal-opportunity analysis of the quality gate + skin-tone proxy test.

Runs on saved artefacts only (no video rendering, a few seconds):
    python -m evaluation.fairness_extra
It is also called automatically at the end of run_evaluation.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rppg.quality import FEATURES, SISAQualityModel  # noqa: E402

OURS = "Ours (full pipeline)"
STRICTNESS = {"Lenient": 0.3, "Balanced": 0.5, "Strict": 0.65}
NEUTRAL = {"brightness": 0.4, "clipped": 0.0}


def compute(windows: pd.DataFrame, train: pd.DataFrame, gate: SISAQualityModel) -> dict:
    te = windows[windows["config"] == OURS]
    correct = ((te["raw_bpm"] - te["gt"]).abs() <= 5).values
    X = te[[f"f_{k}" for k in FEATURES]].values
    tones = sorted(te["tone"].unique(), key=lambda s: ["I", "II", "III", "IV", "V", "VI"].index(s))

    def tpr_by_tone(p, thr):
        shown = p >= thr
        return {t: float(shown[(te["tone"] == t).values & correct].mean()) for t in tones}

    p = gate.predict_proba(X)
    eo = {name: {"threshold": thr, "tpr_by_tone": tpr_by_tone(p, thr),
                 "wrong_shown_rate": float((p >= thr)[~correct].mean())}
          for name, thr in STRICTNESS.items()}
    for v in eo.values():
        v["tpr_gap"] = max(v["tpr_by_tone"].values()) - min(v["tpr_by_tone"].values())

    # Proxy test: does the gate rely on features that encode skin tone?
    tr2, X2 = train.copy(), X.copy()
    for f, c in NEUTRAL.items():
        tr2[f] = c
        X2[:, FEATURES.index(f)] = c
    p2 = SISAQualityModel().fit(tr2).predict_proba(X2)
    correct_share = {t: float(correct[(te["tone"] == t).values].mean()) for t in tones}
    return {
        "equal_opportunity": eo,
        "correct_share_by_tone": correct_share,
        "proxy_test": {"removed_features": list(NEUTRAL), "tpr_by_tone_without": tpr_by_tone(p2, 0.5),
                       "tpr_by_tone_with": eo["Balanced"]["tpr_by_tone"]},
    }


def main():
    res_path = ROOT / "results" / "eval_results.json"
    R = json.loads(res_path.read_text())
    R["gate_fairness"] = compute(pd.read_csv(ROOT / "results" / "windows.csv"),
                                 pd.read_csv(ROOT / "data" / "quality_training.csv"),
                                 SISAQualityModel.load())
    res_path.write_text(json.dumps(R, indent=1, default=float))
    from evaluation.report import write_report

    write_report(R, ROOT / "RESPONSIBLE_AI_REPORT.md")
    print(json.dumps(R["gate_fairness"]["equal_opportunity"]["Balanced"], indent=1))


if __name__ == "__main__":
    main()
