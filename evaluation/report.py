"""Render eval_results.json into RESPONSIBLE_AI_REPORT.md."""
from __future__ import annotations

from pathlib import Path

import numpy as np

OURS = "Ours (full pipeline)"


def _f(x, d=2):
    try:
        return f"{float(x):.{d}f}"
    except (TypeError, ValueError):
        return str(x)


def _pct(x):
    try:
        return f"{100 * float(x):.1f}%"
    except (TypeError, ValueError):
        return str(x)


def _table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def write_report(R: dict, path: Path):
    m = R["meta"]
    acc = R["accuracy"]
    tones = m["skin_tones"]
    L = []
    L.append("# Responsible AI evaluation: rPPG heart-rate app\n")
    L.append(f"_Generated {m['generated']} by `python -m evaluation.run_evaluation`"
             f"{' (quick mode)' if m['quick'] else ''}. Runtime {m['runtime_s']:.0f} s._\n")
    L.append("> **Scope and honesty statement.** All quantitative results below come from a "
             "controlled, physics-inspired *synthetic* face-video benchmark "
             f"({len(tones)} Fitzpatrick skin types x {len(m['conditions'])} conditions x "
             f"{m['subjects_per_cell']} simulated subjects, {m['duration_s']:.0f} s each, plus "
             f"{len(m['attacks'])} pulse-free attack types). Synthetic data lets us vary one factor at a time "
             "with perfect ground truth and no biometric data collection, but it is **not clinical "
             "validation**. Real-world error will be higher. This app is a wellness and education demo, "
             "**not a medical device**.\n")

    # ---------------------------------------------------------------- accuracy
    L.append("## 1. Accuracy and the face-enhancement ablation\n")
    rows = []
    for c, v in sorted(acc["overall"].items(), key=lambda kv: kv[1]["mae"]):
        rows.append([("**" + c + "**") if c == OURS else c, _f(v["mae"]), _f(v["rmse"]), _pct(v["within5"]),
                     _pct(v["coverage"]), _f(v["shown_mae"]), _pct(v["confidently_wrong"])])
    L.append(_table(["Pipeline", "MAE (BPM)", "RMSE", "Within 5 BPM", "Coverage (shown)",
                     "MAE of shown values", "Confidently wrong"], rows))
    L.append("\n*MAE/RMSE/within-5 are computed on every 10 s window before gating; coverage is the "
             "share of windows where the app displays a number; 'confidently wrong' = displayed "
             "and more than 10 BPM off.*\n")
    L.append("**By condition (MAE in BPM, before gating)**\n")
    conds = m["conditions"]
    L.append(_table(["Pipeline"] + conds,
                    [[c] + [_f(acc["by_condition"][c][k]["mae"]) for k in conds] for c in acc["by_condition"]]))
    L.append("\nReading the ablation: *box average* baselines show what happens without our face "
             "processing; *fixed YCrCb mask* is the textbook skin detector; *naive enhancement in "
             "signal* feeds the enhanced (CLAHE/gamma) pixels into rPPG; *no enhancement* switches "
             "off the perception path. The full pipeline enhances the face for detection and skin "
             "segmentation while reading the pulse from raw pixels (signal-safe enhancement).\n")
    ov = acc["overall"]
    full, noenh = ov[OURS]["mae"], ov["Ours - no enhancement"]["mae"]
    naive = ov["Ours - naive enhancement in signal"]["mae"]
    L.append(f"**What the enhancement ablation does and does not show.** Feeding enhanced pixels into the "
             f"pulse signal raises the error from {full:.2f} to {naive:.2f} BPM ({naive / max(full, 1e-6):.1f}x), "
             "which confirms the signal-safe design. With enhancement on the perception path only, the error is "
             f"{full:.2f} BPM versus {noenh:.2f} BPM without it, so enhancement neither helps nor hurts "
             "segmentation much *in this benchmark*. That is expected: the synthetic benchmark gives the pipeline "
             "the face box, so it cannot measure enhancement's main purpose, **making the face detectable** in "
             "dim, back-lit or colour-cast light. That benefit is measured live: the Live page shows the "
             "face-detection rate with and without enhancement.\n")

    # ---------------------------------------------------------------- fairness
    L.append("## 2. Bias and fairness across skin tones\n")
    L.append(_table(["Pipeline"] + [f"Type {t}" for t in tones] + ["Gap (max-min)", "Worst/best", "Worst group"],
                    [[c] + [_f(acc["by_tone"][c][t]["mae"]) for t in tones]
                     + [_f(acc["fairness"][c]["mae_gap"]), _f(acc["fairness"][c]["mae_ratio_worst_best"], 1) + "x",
                        acc["fairness"][c]["worst_group"]] for c in acc["by_tone"]]))
    L.append("\n**Coverage (share of windows shown) by skin tone, full pipeline**\n")
    L.append(_table([f"Type {t}" for t in tones] + ["Coverage gap"],
                    [[_pct(acc["by_tone"][OURS][t]["coverage"]) for t in tones]
                     + [_pct(acc["fairness"][OURS]["coverage_gap"])]]))
    fx = {t: acc["by_tone"]["Ours - fixed YCrCb skin mask"][t]["mae"] for t in tones}
    ad = {t: acc["by_tone"][OURS][t]["mae"] for t in tones}
    L.append("""
**Findings and mitigations**

* Melanin absorbs light, so the pulsatile signal is physically weaker on darker skin (modelled here as
  a 2.6x lower AC/DC ratio for type VI than type I). Every rPPG system therefore faces a fairness risk.
* The classic fixed-threshold YCrCb skin detector is unreliable *and* uneven across skin tones
  (per-tone MAE from {fx_lo} to {fx_hi} BPM, worst group: type {fx_worst}). Fixed colour thresholds only fit some
  combinations of skin tone and lighting. We replaced it with an **adaptive, per-person skin-colour model**
  learned from the user's own cheeks/forehead (per-tone MAE {ad_lo} to {ad_hi} BPM).
* During development we found that rejecting pixels whose *darkest* channel was near black removed
  noise-dependent pixels mostly on darker skin in dim light. We now test only the brightest channel.
* For dark skin in low light, red and blue fall close to the sensor noise floor and chrominance methods
  (POS/CHROM) degrade. The fused estimator therefore also considers GREEN and lets SNR weighting choose.
* Residual gaps remain, mainly in *low light x darker skin*. The app mitigates this with on-screen
  lighting guidance and by **abstaining** rather than guessing; coverage parity is reported above so the
  cost of abstention is visible rather than hidden.
* Limitation: no real-world, skin-tone-balanced validation set was used. Before any deployment beyond a
  demo, validate on balanced real data and report per-group error with confidence intervals.
""".format(fx_lo=_f(min(fx.values())), fx_hi=_f(max(fx.values())), fx_worst=max(fx, key=fx.get),
           ad_lo=_f(min(ad.values())), ad_hi=_f(max(ad.values()))))

    G = R.get("gate_fairness")
    if G:
        L.append("**Equal opportunity of the quality gate.** Of the readings that *are* correct (within 5 BPM), "
                 "what share does the gate let through for each skin type (true-positive rate)?\n")
        L.append(_table(["Strictness"] + [f"Type {t}" for t in tones] + ["TPR gap", "Wrong readings shown"],
                        [[f"{k} ({v['threshold']})"] + [_pct(v["tpr_by_tone"][t]) for t in tones]
                         + [_pct(v["tpr_gap"]), _pct(v["wrong_shown_rate"])]
                         for k, v in G["equal_opportunity"].items()]))
        cs, pt = G["correct_share_by_tone"], G["proxy_test"]
        L.append(f"\nType VI estimates are correct in {_pct(cs['VI'])} of windows, yet at *Balanced* strictness "
                 f"the gate shows only {_pct(G['equal_opportunity']['Balanced']['tpr_by_tone']['VI'])} of those "
                 f"(types I-IV: about {_pct(np.mean([G['equal_opportunity']['Balanced']['tpr_by_tone'][t] for t in ['I', 'II', 'III', 'IV']]))}). "
                 "**This is an equal-opportunity gap.** We tested whether the gate uses a skin-tone *proxy*: "
                 f"retraining it without the {' and '.join(pt['removed_features'])} features leaves type VI at "
                 f"{_pct(pt['tpr_by_tone_without']['VI'])} (vs {_pct(pt['tpr_by_tone_with']['VI'])}), so the gap is "
                 "not caused by a proxy feature. It comes from genuinely weaker evidence (lower SNR and a weaker "
                 "pulse-colour signature) on darker skin, where correct and incorrect windows look alike to the "
                 "gate.\n")
        L.append("**Trade-off we observed during development.** Tightening the gate against lamp flicker and head "
                 "bobbing (the pulse-colour feature, and requiring 2 of 3 consistent windows) cut false readings on "
                 "pulse-free input by a factor of 3-9, but lowered type VI coverage from about 76% to 36%. We "
                 "chose not to hide this. Mitigations available now: *Lenient* strictness (see table), stronger "
                 "frontal light (which raises SNR for everyone), and a 15 s measurement. Future work: adaptive "
                 "longer integration windows when SNR is low, and validation on skin-tone-balanced real data.\n")

    # ------------------------------------------------------------ hallucination
    H = R["hallucination"]
    L.append("## 3. Hallucination: does the app invent a heart rate?\n")
    L.append("A spectral rPPG estimator *always* finds some peak, even in a photo, darkness or a "
             "flickering lamp. Showing that peak would be a hallucinated vital sign. Our learned quality "
             "gate (SISA logistic regression over 8 interpretable signal-quality features) decides whether to "
             "display a number or an explicit 'measuring / low quality' state with a reason.\n")
    L.append(_table(["Pulse-free input", "Windows", "Shown without gate", "Shown with gate"],
                    [[k, v["n"], _pct(v["false_display_rate_ungated"]), _pct(v["false_display_rate_gated"])]
                     for k, v in H["attacks"].items()]))
    L.append(f"\nGate discrimination (AUC, reliable vs. unreliable/fake windows): **{_f(H['gate_auc'], 3)}**. "
             f"On real-pulse test videos, the share of windows that would show a confidently wrong value "
             f"(>10 BPM off) falls from **{_pct(H['ungated_confidently_wrong'])}** without the gate to "
             f"**{_pct(H['gated_confidently_wrong'])}** with it.\n")
    L.append("**Strictness trade-off (the app's 'Strictness' setting)**\n")
    L.append(_table(["Threshold", "Coverage (real pulse)", "False display (no pulse)", "MAE of shown",
                     "Confidently wrong"],
                    [[_f(r["threshold"], 1), _pct(r["coverage"]), _pct(r["false_display_rate"]),
                      _f(r["shown_mae"]), _pct(r["confidently_wrong"])] for r in H["threshold_sweep"]]))
    L.append("\nOther anti-hallucination measures: a minimum 6 s signal before any number appears; a "
             "Kalman tracker that rejects isolated jumps (harmonics, noise peaks); the display expires "
             "after 6 s without a reliable window; a +/- interval is always shown with the value.\n")

    # ------------------------------------------------------------------ privacy
    P = R["privacy_audit"]
    L.append("## 4. Privacy\n")
    L.append("""**Privacy-by-design choices**

| Principle | Implementation |
|---|---|
| Data minimisation | Frames are processed in memory and discarded; only 8 numeric quality features, BPM and a timestamp can be stored |
| On-device processing | No network calls, no cloud APIs; uploaded videos go to a temp file that is deleted right after analysis |
| Consent | Nothing is saved unless the user ticks an explicit consent box; the default is *not saved* |
| Pseudonymisation | Aliases are stored only as salted SHA-256 hashes; the salt never leaves the laptop |
| Right to erasure | "Forget me" deletes sessions and training rows and unlearns them from the model (section 6) |
| Display privacy | A pixelated *privacy view* hides identity on screen (e.g. while presenting) |
| Purpose limitation | Stored features are only used to improve the quality gate and for DP aggregate statistics |
""")
    L.append("**Automated privacy audit**\n")
    L.append(_table(["Check", "Result"], [[c["check"], "PASS" if c["pass"] else "FAIL"] for c in P["checks"]]))
    L.append("\nResidual risks: heart rate is health data (GDPR Art. 9 special category); a camera "
             "feed is inherently sensitive; a remote deployment would need TLS, authentication and a DPIA.\n")

    # ------------------------------------------------------------------------ DP
    D = R["differential_privacy"]
    L.append("## 5. Differential privacy\n")
    L.append("**(a) DP training of the quality gate (DP-GD).** Per-example gradient clipping (C = 1), "
             "Gaussian noise calibrated with a Renyi-DP accountant, delta = 1e-5, 60 full-batch steps, fixed "
             "(data-independent) feature scaling. Averaged over 5 seeds. MIA = loss-threshold membership-"
             "inference attack AUC (0.5 = attacker learns nothing).\n")
    L.append(_table(["epsilon", "Noise multiplier", "Test AUC", "Test accuracy", "MIA AUC"],
                    [[r["epsilon"], _f(r["noise_multiplier"]), f"{_f(r['test_auc'], 3)} +/- {_f(r['test_auc_sd'], 3)}",
                      _pct(r["test_accuracy"]), _f(r["mia_auc"], 3)] for r in D["dp_gd_gate"]]))
    L.append("\n**(b) DP release of community statistics.** The app's *Privacy & data* page publishes the "
             "average resting heart rate of all consenting users with the Laplace mechanism (values clipped "
             "to 40-180 BPM, one value per person, a total privacy budget of epsilon = 3 per installation).\n")
    L.append(_table(["Users", "epsilon", "Mean absolute error of DP mean (BPM)"],
                    [[r["n_users"], r["epsilon"], _f(r["mean_abs_error_bpm"], 3)] for r in D["dp_mean_release"]]))
    pr = {(r["n_users"], r["epsilon"]): r["mean_abs_error_bpm"] for r in D["dp_mean_release"]}
    dpg = {str(r["epsilon"]): r for r in D["dp_gd_gate"]}
    L.append(f"\nTake-away: privacy is cheap for large groups and expensive for small ones. At epsilon = 0.5 the "
             f"published mean is off by about {pr[(20, 0.5)]:.1f} BPM with 20 users but only "
             f"{pr[(1000, 0.5)]:.2f} BPM with 1,000. For the gate, DP-GD at epsilon = 1 reaches AUC "
             f"{dpg['1.0']['test_auc']:.3f} versus {dpg['inf (no DP)']['test_auc']:.3f} without DP, while "
             f"membership-inference AUC goes from {dpg['inf (no DP)']['mia_auc']:.3f} to "
             f"{dpg['1.0']['mia_auc']:.3f}. This low-capacity model barely memorises individuals even without "
             "DP, so here DP-GD matters mainly as a *guarantee* that keeps holding as more personal data or "
             "larger models are added.\n")

    # ---------------------------------------------------------------- unlearning
    U = R["unlearning"]
    L.append("## 6. Machine unlearning\n")
    L.append(f"The gate is trained with **SISA** ({U['n_shards']} shards, each person's data hashed "
             "into exactly one shard). Forgetting a person deletes their rows and retrains only that shard. "
             "Because the shards are isolated, the result is *identical* to retraining from scratch "
             "without them (exact unlearning, not an approximation).\n")
    L.append(_table(["Subject", "Rows removed", "Rows left", "Max |p - p_oracle|", "Mean change on their data",
                     "Shard retrain (ms)", "Full retrain (ms)"],
                    [[t["subject"], t["rows_removed"], t["rows_left_for_subject"],
                      f"{t['max_pred_diff_vs_oracle']:.1e}", _f(t["mean_pred_change_on_forgotten"], 4),
                      _f(1000 * t["shard_retrain_s"], 1), _f(1000 * t["full_sisa_retrain_s"], 1)]
                     for t in U["trials"]]))
    L.append(f"\nAll subjects fully removed: **{U['all_rows_removed']}**. Unlearned model identical to the "
             f"oracle retrain: **{U['all_exact']}**. The same procedure is available in the app "
             "(*Privacy & data* page -> *Forget me*), which also shows the verification result.\n")

    L.append("## 7. Limitations and intended use\n")
    L.append("""* Intended use: education and wellness demonstration of camera-based pulse sensing. Not for diagnosis,
  monitoring of patients, or any safety-critical decision.
* Validated only on synthetic data; motion, make-up, facial hair, glasses, screens reflecting light,
  camera auto-exposure and compression all add real-world error.
* Haar-cascade face detection is less reliable for profile views and can be biased by training-data
  composition; the in-app A/B counter shows the detection rate with and without enhancement.
* Heart rates outside 42-180 BPM are out of scope by design (band-pass limits).
""")
    path.write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":  # python -m evaluation.report  (rebuild the report from saved results)
    import json

    root = Path(__file__).resolve().parents[1]
    write_report(json.loads((root / "results" / "eval_results.json").read_text()), root / "RESPONSIBLE_AI_REPORT.md")
    print("Wrote RESPONSIBLE_AI_REPORT.md")
