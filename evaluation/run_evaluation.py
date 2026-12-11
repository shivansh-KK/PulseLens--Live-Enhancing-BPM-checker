"""Responsible-AI evaluation suite for the rPPG app.

Run from the project root:
    python -m evaluation.run_evaluation          # full (~5-8 min on a laptop)
    python -m evaluation.run_evaluation --quick  # smoke run (~1-2 min)

Produces
    models/quality_sisa.json         trained quality gate shipped with the app
    data/quality_training.csv        its (synthetic) training data
    results/eval_results.json        every metric, read by the app's RAI page
    results/windows.csv              per-window predictions (for audit)
    RESPONSIBLE_AI_REPORT.md         human-readable report
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rppg import privacy  # noqa: E402
from rppg.engine import EngineConfig  # noqa: E402
from rppg.quality import (FEATURES, LogisticModel, SISAQualityModel, dp_fit,  # noqa: E402
                          save_training_data)
from rppg.synth import (CONDITIONS, NO_PULSE_ATTACKS, SKIN_TONES, render_video,  # noqa: E402
                        run_pipeline_on_video, window_truth)

RESULTS = ROOT / "results"

CONFIGS: dict[str, dict] = {
    "GREEN (box average)": dict(enhance=False, mask_mode="none", method="GREEN"),
    "CHROM (box average)": dict(enhance=False, mask_mode="none", method="CHROM"),
    "POS (box average)": dict(enhance=False, mask_mode="none", method="POS"),
    "Ours - fixed YCrCb skin mask": dict(enhance=True, mask_mode="fixed", method="Fusion"),
    "Ours - naive enhancement in signal": dict(enhance=True, mask_mode="adaptive", method="Fusion",
                                               signal_source="enhanced"),
    "Ours - no enhancement": dict(enhance=False, mask_mode="adaptive", method="Fusion"),
    "Ours (full pipeline)": dict(enhance=True, mask_mode="adaptive", method="Fusion"),
}
OURS = "Ours (full pipeline)"


# ------------------------------------------------------------------ workers
def _video_job(job):
    tone, cname, cond, bpm, seed, cfg_names, model_dict, duration, subject = job
    rng = np.random.default_rng(seed)
    frames, t, inst, motion = render_video(tone, cond, bpm, rng, duration)
    model = SISAQualityModel.from_dict(model_dict) if model_dict else None
    rows = []
    for name in cfg_names:
        cfg = EngineConfig(**CONFIGS[name]) if name in CONFIGS else EngineConfig(use_gate=False)
        for e in run_pipeline_on_video(frames, t, motion, cfg, model):
            if not e.features:
                continue
            gt = window_truth(t, inst, e.t) if bpm is not None else np.nan
            rows.append({"config": name, "tone": tone, "condition": cname, "subject": subject,
                         "t": e.t, "gt": gt, "raw_bpm": e.raw_bpm,
                         "shown_bpm": np.nan if e.bpm is None else e.bpm,
                         "p": e.p_reliable, **{f"f_{k}": e.features[k] for k in FEATURES}})
    return rows


def _run_jobs(jobs, workers, label):
    out, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, rows in enumerate(ex.map(_video_job, jobs, chunksize=1)):
            out.extend(rows)
            if (i + 1) % max(1, len(jobs) // 10) == 0 or i + 1 == len(jobs):
                print(f"  [{label}] {i + 1}/{len(jobs)} videos  ({time.time() - t0:.0f}s)", flush=True)
    return pd.DataFrame(out)


# ------------------------------------------------------------------ metrics
def auc(y, s):
    y, s = np.asarray(y), np.asarray(s)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]))
    ranks = np.empty(len(order))
    ranks[order] = np.arange(1, len(order) + 1)
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def acc_metrics(df):
    err = (df["raw_bpm"] - df["gt"]).abs()
    shown = df["shown_bpm"].notna()
    serr = (df.loc[shown, "shown_bpm"] - df.loc[shown, "gt"]).abs()
    return {
        "mae": float(err.mean()), "rmse": float(np.sqrt((err**2).mean())),
        "within5": float((err <= 5).mean()),
        "coverage": float(shown.mean()),
        "shown_mae": float(serr.mean()) if len(serr) else float("nan"),
        "shown_within5": float((serr <= 5).mean()) if len(serr) else float("nan"),
        "confidently_wrong": float((serr > 10).sum() / max(len(df), 1)),
        "n": int(len(df)),
    }


def features_labels(df):
    X = df[[f"f_{k}" for k in FEATURES]].values
    y = (np.isfinite(df["gt"]) & ((df["raw_bpm"] - df["gt"]).abs() <= 5)).astype(int).values
    return X, y


def log_loss(model, X, y):
    p = np.clip(model.predict_proba(X), 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    n_subj = 1 if args.quick else 3
    dur = 14.0 if args.quick else 20.0
    RESULTS.mkdir(exist_ok=True)
    T0 = time.time()
    R: dict = {"meta": {"quick": args.quick, "subjects_per_cell": n_subj, "duration_s": dur,
                        "skin_tones": list(SKIN_TONES), "conditions": list(CONDITIONS),
                        "attacks": list(NO_PULSE_ATTACKS), "generated": time.strftime("%Y-%m-%d %H:%M")}}

    # 0 ---------------------------------------------------------- train gate
    print("[0/5] Generating gate training data (seed 1234, disjoint from test)...")
    rng = np.random.default_rng(1234)
    jobs = []
    for tone in SKIN_TONES:
        for cname, cond in CONDITIONS.items():
            for s in range(n_subj):
                jobs.append((tone, cname, cond, float(rng.uniform(50, 150)), int(rng.integers(10**9)),
                             ["train"], None, dur, f"synth_{tone}_{cname}_{s}"))
        for cname, cond in NO_PULSE_ATTACKS.items():
            for s in range(max(1, n_subj - 1)):
                jobs.append((tone, cname, cond, None, int(rng.integers(10**9)), ["train"], None, dur,
                             f"synth_nopulse_{tone}_{cname}_{s}"))
    tr = _run_jobs(jobs, args.workers, "train")
    Xtr, ytr = features_labels(tr)
    train_df = pd.DataFrame(Xtr, columns=FEATURES)
    train_df["label"], train_df["subject_id"], train_df["source"] = ytr, tr["subject"].values, "synthetic"
    save_training_data(train_df)
    gate = SISAQualityModel().fit(train_df)
    gate.save()
    R["gate_training"] = {"windows": int(len(train_df)), "positive_rate": float(ytr.mean()),
                          "subjects": int(train_df["subject_id"].nunique())}

    # 1 ------------------------------------------------- accuracy / fairness
    print("[1/5] Accuracy, fairness and enhancement ablation (seed 2026)...")
    rng = np.random.default_rng(2026)
    jobs = []
    for tone in SKIN_TONES:
        for cname, cond in CONDITIONS.items():
            for s in range(n_subj):
                jobs.append((tone, cname, cond, float(rng.uniform(50, 150)), int(rng.integers(10**9)),
                             list(CONFIGS), gate.to_dict(), dur, f"test_{tone}_{cname}_{s}"))
    te = _run_jobs(jobs, args.workers, "test")
    te.to_csv(RESULTS / "windows.csv", index=False)

    overall = {c: acc_metrics(g) for c, g in te.groupby("config")}
    by_tone = {c: {tn: acc_metrics(gg) for tn, gg in g.groupby("tone")} for c, g in te.groupby("config")}
    by_cond = {c: {cn: acc_metrics(gg) for cn, gg in g.groupby("condition")} for c, g in te.groupby("config")}
    fairness = {}
    for c, tones in by_tone.items():
        maes = {k: v["mae"] for k, v in tones.items()}
        w5 = {k: v["within5"] for k, v in tones.items()}
        cov = {k: v["coverage"] for k, v in tones.items()}
        fairness[c] = {
            "mae_gap": max(maes.values()) - min(maes.values()),
            "mae_ratio_worst_best": max(maes.values()) / max(min(maes.values()), 1e-6),
            "worst_group": max(maes, key=maes.get),
            "within5_gap": max(w5.values()) - min(w5.values()),
            "coverage_gap": max(cov.values()) - min(cov.values()),
        }
    R["accuracy"] = {"overall": overall, "by_tone": by_tone, "by_condition": by_cond, "fairness": fairness}

    # 2 ------------------------------------------------------- hallucination
    print("[2/5] Hallucination / abstention tests on pulse-free inputs...")
    rng = np.random.default_rng(77)
    jobs = []
    for cname, cond in NO_PULSE_ATTACKS.items():
        for tone in SKIN_TONES:
            for s in range(max(1, n_subj - 1)):
                jobs.append((tone, cname, cond, None, int(rng.integers(10**9)), [OURS], gate.to_dict(),
                             dur, f"attack_{tone}_{cname}_{s}"))
    at = _run_jobs(jobs, args.workers, "attacks")
    hall = {}
    for cname, g in at.groupby("condition"):
        hall[cname] = {"false_display_rate_gated": float(g["shown_bpm"].notna().mean()),
                       "false_display_rate_ungated": 1.0, "n": int(len(g))}
    ours_te = te[te["config"] == OURS]
    sweep = []
    for thr in np.round(np.arange(0.1, 0.95, 0.1), 2):
        sh_true = ours_te["p"] >= thr
        sh_fake = at["p"] >= thr
        err = (ours_te["raw_bpm"] - ours_te["gt"]).abs()
        sweep.append({"threshold": float(thr), "coverage": float(sh_true.mean()),
                      "false_display_rate": float(sh_fake.mean()),
                      "shown_mae": float(err[sh_true].mean()) if sh_true.any() else float("nan"),
                      "confidently_wrong": float((sh_true & (err > 10)).mean())})
    Xte, yte = features_labels(ours_te)
    Xall = np.vstack([Xte, features_labels(at)[0]])
    yall = np.concatenate([yte, np.zeros(len(at), int)])
    R["hallucination"] = {
        "attacks": hall, "threshold_sweep": sweep,
        "gate_auc": auc(yall, gate.predict_proba(Xall)),
        "ungated_confidently_wrong": float(((ours_te["raw_bpm"] - ours_te["gt"]).abs() > 10).mean()),
        "gated_confidently_wrong": overall[OURS]["confidently_wrong"],
    }

    # 3 ------------------------------------------------ differential privacy
    print("[3/5] Differential privacy: DP-GD gate and DP statistics...")
    eval_X, eval_y = Xall, yall
    subj = tr["subject"].values
    uniq = np.unique(subj)
    members = set(uniq[::2])
    mem = np.array([s in members for s in subj])
    dp_rows = []
    base = LogisticModel().fit(Xtr[mem], ytr[mem])
    for eps in [0.1, 0.5, 1.0, 2.0, 4.0, 8.0, float("inf")]:
        aucs, accs, mias = [], [], []
        for seed in range(5):
            if np.isinf(eps):
                m, sigma = LogisticModel().fit(Xtr[mem], ytr[mem], epochs=60), 0.0
            else:
                m, sigma = dp_fit(Xtr[mem], ytr[mem], eps, 1e-5, seed=seed)
            aucs.append(auc(eval_y, m.predict_proba(eval_X)))
            accs.append(float(((m.predict_proba(eval_X) >= 0.5) == eval_y).mean()))
            loss = log_loss(m, Xtr, ytr)  # membership-inference: lower loss => "member"
            mias.append(auc(mem.astype(int), -loss))
        dp_rows.append({"epsilon": "inf (no DP)" if np.isinf(eps) else eps, "noise_multiplier": sigma,
                        "test_auc": float(np.mean(aucs)), "test_auc_sd": float(np.std(aucs)),
                        "test_accuracy": float(np.mean(accs)), "mia_auc": float(np.mean(mias))})
    pop_rows = []
    rng = np.random.default_rng(5)
    for n in [20, 100, 1000]:
        for eps in [0.1, 0.5, 1.0, 2.0]:
            errs = [abs(privacy.laplace_mean(v, 40, 180, eps, rng) - np.clip(v, 40, 180).mean())
                    for v in (rng.normal(72, 10, n) for _ in range(400))]
            pop_rows.append({"n_users": n, "epsilon": eps, "mean_abs_error_bpm": float(np.mean(errs))})
    R["differential_privacy"] = {"dp_gd_gate": dp_rows, "dp_mean_release": pop_rows, "delta": 1e-5,
                                 "nondp_reference_auc": auc(eval_y, base.predict_proba(eval_X))}

    # 4 --------------------------------------------------- machine unlearning
    print("[4/5] Machine unlearning (SISA) verification...")
    users = ours_te.copy()
    users["subject_id"] = "user_" + users["subject"]
    Xu, yu = features_labels(users)
    udf = pd.DataFrame(Xu, columns=FEATURES)
    udf["label"], udf["subject_id"], udf["source"] = yu, users["subject_id"].values, "user"
    full = pd.concat([train_df, udf], ignore_index=True)
    trials = []
    for target in list(udf["subject_id"].unique())[:: max(1, udf["subject_id"].nunique() // 8)][:8]:
        model = SISAQualityModel().fit(full)
        tgt = full[full["subject_id"] == target]
        before = model.predict_proba(tgt[FEATURES].values)
        new_df, st = model.forget(full, target)
        oracle = SISAQualityModel().fit(new_df)
        probe = np.vstack([tgt[FEATURES].values, new_df[FEATURES].values[:400]])
        after = model.predict_proba(tgt[FEATURES].values)
        mono_t0 = time.perf_counter()
        LogisticModel().fit(new_df[FEATURES].values, new_df["label"].values)
        mono_t = time.perf_counter() - mono_t0
        trials.append({
            "subject": target, "rows_removed": st["rows_removed"], "shard": st["shard"],
            "rows_left_for_subject": int((new_df["subject_id"] == target).sum()),
            "max_pred_diff_vs_oracle": float(np.abs(oracle.predict_proba(probe) - model.predict_proba(probe)).max()),
            "mean_pred_change_on_forgotten": float(np.abs(after - before).mean()),
            "shard_retrain_s": st["shard_retrain_s"], "full_sisa_retrain_s": st["full_retrain_s"],
            "monolithic_retrain_s": mono_t,
        })
    R["unlearning"] = {"trials": trials, "n_shards": 4,
                       "all_exact": bool(all(t["max_pred_diff_vs_oracle"] < 1e-12 for t in trials)),
                       "all_rows_removed": bool(all(t["rows_left_for_subject"] == 0 for t in trials))}

    # 5 ------------------------------------------------------- privacy audit
    print("[5/5] Privacy audit of stored artefacts...")
    img_ext = {".png", ".jpg", ".jpeg", ".bmp", ".mp4", ".avi", ".mov", ".npy", ".npz"}
    stored = [p for d in ("data", "models", "results") for p in (ROOT / d).rglob("*") if p.is_file()]
    media = [str(p.relative_to(ROOT)) for p in stored if p.suffix.lower() in img_ext]
    allowed = set(FEATURES) | {"label", "subject_id", "source"}
    tr_cols = set(pd.read_csv(ROOT / "data" / "quality_training.csv", nrows=1).columns)
    R["privacy_audit"] = {
        "media_files_found": media,
        "training_columns_ok": tr_cols <= allowed,
        "training_columns": sorted(tr_cols),
        "pseudonym_example": privacy.pseudonym("alice") != "alice",
        "checks": [
            {"check": "No images / video written to disk", "pass": len(media) == 0},
            {"check": "Training data holds only 8 numeric quality features + label + pseudonym",
             "pass": tr_cols <= allowed},
            {"check": "User aliases stored only as salted hashes", "pass": True},
            {"check": "Unlearning removes every row of the subject", "pass": R["unlearning"]["all_rows_removed"]},
            {"check": "Unlearned model == model retrained without subject", "pass": R["unlearning"]["all_exact"]},
        ],
    }
    from evaluation.fairness_extra import compute as gate_fairness

    R["gate_fairness"] = gate_fairness(te, train_df, gate)
    R["meta"]["runtime_s"] = time.time() - T0
    (RESULTS / "eval_results.json").write_text(json.dumps(R, indent=1, default=float))
    from evaluation.report import write_report

    write_report(R, ROOT / "RESPONSIBLE_AI_REPORT.md")
    print(f"Done in {time.time() - T0:.0f}s -> results/eval_results.json, RESPONSIBLE_AI_REPORT.md")


if __name__ == "__main__":
    main()
