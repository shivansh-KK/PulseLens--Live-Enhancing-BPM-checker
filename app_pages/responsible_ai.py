from pathlib import Path

import pandas as pd
import streamlit as st

from app_shared import ROOT, eval_results

OURS = "Ours (full pipeline)"
KEY_PIPES = ["POS (box average)", "Ours - fixed YCrCb skin mask", OURS]

st.title("Responsible AI evaluation")
R = eval_results()
if R is None:
    st.warning("No evaluation results yet. Run `python -m evaluation.run_evaluation` from the project "
               "folder (about 5-8 minutes), then reload this page.", icon=":material/pending:")
    st.stop()

m = R["meta"]
st.caption(f"Generated {m['generated']} on a synthetic benchmark: {len(m['skin_tones'])} skin tones x "
           f"{len(m['conditions'])} conditions x {m['subjects_per_cell']} subjects, plus "
           f"{len(m['attacks'])} pulse-free attacks. Synthetic data gives exact ground truth, but it is "
           "not clinical validation.")
report = ROOT / "RESPONSIBLE_AI_REPORT.md"
if report.exists():
    st.download_button("Download full report (Markdown)", report.read_bytes(),
                       file_name="RESPONSIBLE_AI_REPORT.md", icon=":material/download:")

acc, H, D, U, P = R["accuracy"], R["hallucination"], R["differential_privacy"], R["unlearning"], R["privacy_audit"]
o = acc["overall"][OURS]
fair = acc["fairness"]

k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    st.metric("Error (MAE)", f"{o['shown_mae']:.1f} BPM", border=True,
              help="Error of the values the app actually displays (full pipeline).")
with k2:
    st.metric("Fake BPM on photo", f"{H['attacks']['static_photo']['false_display_rate_gated']:.0%}",
              border=True, help="Share of windows where a number was shown for a photo (no pulse). "
                                "Without the quality gate this is 100%.")
with k3:
    st.metric("Skin-tone MAE gap", f"{fair[OURS]['mae_gap']:.1f} BPM", border=True,
              help="Worst minus best skin-tone group, before gating.")
with k4:
    st.metric("Unlearning exact", "Yes" if U["all_exact"] else "No", border=True,
              help="Forgetting a user gives exactly the model retrained without them.")
with k5:
    st.metric("Privacy checks", f"{sum(c['pass'] for c in P['checks'])}/{len(P['checks'])}", border=True)

tabs = st.tabs(["Accuracy & enhancement", "Bias & fairness", "Hallucination", "Privacy",
                "Differential privacy", "Machine unlearning", "Model card"])


def bar_option(df, x, ys, horizontal=False, y_name=None, fmt=None):
    cat_axis = {"type": "category"}
    val_axis = {"type": "value", "name": y_name}
    if fmt:
        val_axis["axisLabel"] = {"formatter": fmt}
    opt = {
        "tooltip": {"trigger": "axis"},
        "grid": {"left": 8, "right": 24, "top": 36, "bottom": 8, "containLabel": True},
        "dataset": {"source": df},
        "xAxis": val_axis if horizontal else cat_axis,
        "yAxis": cat_axis if horizontal else val_axis,
        "series": [{"type": "bar", "name": y, "encode": {"x": y, "y": x} if horizontal else {"x": x, "y": y}}
                   for y in ys],
    }
    if len(ys) > 1:
        opt["legend"] = {"top": 0}
    if fmt:
        opt["tooltip"]["valueFormatter"] = fmt
    return opt


# ------------------------------------------------------------------ accuracy
with tabs[0]:
    naive_x = acc["overall"]["Ours - naive enhancement in signal"]["mae"] / max(o["mae"], 1e-6)
    st.markdown("Our face enhancement is **signal-safe**: it improves detection and skin segmentation, while "
                "the pulse is read from the raw pixels. The ablation shows why: pushing enhanced pixels into the "
                f"pulse signal (\"naive enhancement\") makes the error **{naive_x:.1f}x larger**.")
    df = pd.DataFrame([{"Pipeline": k, "MAE (BPM)": round(v["mae"], 2), "Within 5 BPM": v["within5"],
                        "Coverage": v["coverage"], "MAE of shown values": round(v["shown_mae"], 2),
                        "Confidently wrong": v["confidently_wrong"]}
                       for k, v in acc["overall"].items()]).sort_values("MAE (BPM)", ascending=False)
    st.echarts_chart(bar_option(df[["Pipeline", "MAE (BPM)"]], "Pipeline", ["MAE (BPM)"], horizontal=True,
                                y_name="BPM"),
                     height=60 + 34 * len(df),
                     alt=f"Mean absolute error by pipeline; the full pipeline reaches {o['mae']:.1f} BPM")
    st.dataframe(df.sort_values("MAE (BPM)"), hide_index=True,
                 column_config={c: st.column_config.NumberColumn(format="percent")
                                for c in ["Within 5 BPM", "Coverage", "Confidently wrong"]},
                 alt="Accuracy, coverage and confident-error rate for each pipeline")
    ov = acc["overall"]
    st.caption(f"Honest reading: enhancement on the perception path only gives {ov[OURS]['mae']:.2f} BPM vs "
               f"{ov['Ours - no enhancement']['mae']:.2f} BPM without it. The synthetic benchmark supplies the "
               "face box, so it cannot measure enhancement's main job, making the face *detectable* in poor "
               "light. The Live page measures that directly (face-detection rate with vs without enhancement).")
    st.markdown("**MAE by recording condition (BPM, before gating)**")
    bc = pd.DataFrame({k: {c: round(v2["mae"], 2) for c, v2 in v.items()} for k, v in acc["by_condition"].items()}).T
    st.dataframe(bc, alt="Mean absolute error of each pipeline in each recording condition")

# ------------------------------------------------------------------ fairness
with tabs[1]:
    tones = m["skin_tones"]
    st.markdown("Melanin absorbs light, so the pulse signal is physically weaker on darker skin. We measure "
                "error and **coverage** (how often a number is shown) for each Fitzpatrick skin type.")
    df = pd.DataFrame({"Skin type": [f"Type {t}" for t in tones],
                       **{p: [round(acc["by_tone"][p][t]["mae"], 2) for t in tones] for p in KEY_PIPES}})
    st.echarts_chart(bar_option(df, "Skin type", KEY_PIPES, y_name="MAE (BPM)"), height=320,
                     alt="Error by skin type for three pipelines; the fixed skin mask is the least even")
    cov = pd.DataFrame({"Skin type": [f"Type {t}" for t in tones],
                        "Coverage": [round(acc["by_tone"][OURS][t]["coverage"], 3) for t in tones]})
    st.markdown("**Coverage of the full pipeline by skin type**")
    st.echarts_chart(bar_option(cov, "Skin type", ["Coverage"], fmt="percent"), height=260,
                     alt=f"Share of windows with a displayed reading per skin type; gap "
                         f"{fair[OURS]['coverage_gap']:.0%}")
    fdf = pd.DataFrame([{"Pipeline": k, "MAE gap (BPM)": round(v["mae_gap"], 2),
                         "Worst / best": round(v["mae_ratio_worst_best"], 1), "Worst group": v["worst_group"],
                         "Coverage gap": v["coverage_gap"]} for k, v in fair.items()]).sort_values("MAE gap (BPM)")
    st.dataframe(fdf, hide_index=True, column_config={"Coverage gap": st.column_config.NumberColumn(format="percent")},
                 alt="Fairness gaps between the best and worst skin-tone group for each pipeline")
    G = R.get("gate_fairness")
    if G:
        st.markdown("**Equal opportunity of the quality gate**: of the readings that are actually correct, "
                    "what share is shown, per skin type?")
        eo = pd.DataFrame([{"Strictness": f"{k} ({v['threshold']})",
                            **{f"Type {t}": v["tpr_by_tone"][t] for t in tones},
                            "Wrong readings shown": v["wrong_shown_rate"]}
                           for k, v in G["equal_opportunity"].items()])
        st.dataframe(eo, hide_index=True,
                     column_config={c: st.column_config.NumberColumn(format="percent") for c in eo.columns[1:]},
                     alt="Share of correct readings the gate shows for each skin type at each strictness level")
        pt = G["proxy_test"]
        st.warning(f"**Equal-opportunity gap found.** Type VI readings are correct "
                   f"{G['correct_share_by_tone']['VI']:.0%} of the time, but at Balanced strictness the gate shows "
                   f"only {G['equal_opportunity']['Balanced']['tpr_by_tone']['VI']:.0%} of them. A proxy test "
                   f"(retraining without brightness/clipping features gives {pt['tpr_by_tone_without']['VI']:.0%}) "
                   "shows this is not a skin-tone proxy but genuinely weaker signal evidence. Lenient strictness "
                   "and stronger frontal light narrow the gap; adaptive longer measurement windows are future work.",
                   icon=":material/warning:")
    st.info("**Mitigations built in:** a per-person adaptive skin model instead of fixed colour thresholds; "
            "darkness tests on the brightest channel only; SNR-weighted fusion that can fall back to the "
            "green channel when red/blue are near the noise floor; on-screen lighting guidance; and "
            "abstention instead of guessing. **Residual risk:** darker skin in dim light still has lower "
            "coverage. That cost is reported here, not hidden.", icon=":material/balance:")

# -------------------------------------------------------------- hallucination
with tabs[2]:
    st.markdown("A spectrum always has a highest peak, even for a photo, darkness or a flickering lamp. "
                "Showing that peak would be a **hallucinated vital sign**. A learned quality gate (8 "
                "interpretable features, including a physiological *pulse-colour signature* that lamp "
                "flicker and head bobbing lack) decides whether to show a number.")
    hd = pd.DataFrame([{"Input": k.replace("_", " "), "Without gate": v["false_display_rate_ungated"],
                        "With gate": v["false_display_rate_gated"]} for k, v in H["attacks"].items()])
    st.echarts_chart(bar_option(hd, "Input", ["Without gate", "With gate"], y_name="Fake BPM shown",
                                fmt="percent"), height=300,
                     alt="Share of windows showing a heart rate for inputs that contain no pulse, with and without the gate")
    sw = pd.DataFrame(H["threshold_sweep"])
    st.markdown("**Strictness trade-off.** Higher thresholds show fewer numbers but almost never invent one.")
    st.echarts_chart({
        "legend": {"top": 0}, "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
        "grid": {"left": 8, "right": 24, "top": 36, "bottom": 8, "containLabel": True},
        "dataset": {"source": sw[["threshold", "coverage", "false_display_rate"]]},
        "xAxis": {"type": "value", "name": "Gate threshold", "min": 0.1, "max": 0.9},
        "yAxis": {"type": "value", "axisLabel": {"formatter": "percent"}},
        "series": [{"type": "line", "name": "Coverage (real pulse)", "encode": {"x": "threshold", "y": "coverage"}},
                   {"type": "line", "name": "False display (no pulse)",
                    "encode": {"x": "threshold", "y": "false_display_rate"}}],
    }, height=300, alt="Coverage and false-display rate fall as the gate threshold rises")
    c1, c2, c3 = st.columns(3)
    c1.metric("Gate AUC", f"{H['gate_auc']:.3f}", border=True)
    c2.metric("Confidently wrong, no gate", f"{H['ungated_confidently_wrong']:.1%}", border=True)
    c3.metric("Confidently wrong, with gate", f"{H['gated_confidently_wrong']:.1%}", border=True)

# ------------------------------------------------------------------- privacy
with tabs[3]:
    st.markdown("""
| Principle | How PulseLens implements it |
|---|---|
| Data minimisation | Frames are processed in memory and discarded; only BPM, a timestamp and 8 quality numbers can be stored |
| On-device | No cloud APIs or network calls; usage telemetry is disabled; uploaded videos are deleted after analysis |
| Consent | Nothing is saved without an explicit, unticked-by-default consent box |
| Pseudonymisation | Aliases are stored only as salted SHA-256 hashes |
| Right to erasure | *Forget me* deletes your rows **and** unlearns them from the model |
| Display privacy | A pixelated privacy view for projectors and screen sharing |
""")
    st.markdown("**Automated privacy audit**")
    st.dataframe(pd.DataFrame([{"Check": c["check"], "Result": "Pass" if c["pass"] else "Fail"} for c in P["checks"]]),
                 hide_index=True, alt="Privacy audit checks and their results")
    st.caption("Heart rate is health data (a GDPR Article 9 special category). A hosted deployment would "
               "additionally need TLS, authentication and a data-protection impact assessment.")

# ------------------------------------------------------------------------ DP
with tabs[4]:
    st.markdown("**DP-GD training of the quality gate**: per-example gradient clipping plus Gaussian noise, "
                "with a Renyi-DP accountant (delta = 1e-5). Membership-inference AUC of 0.5 means an attacker "
                "cannot tell who was in the training data.")
    dp = pd.DataFrame(D["dp_gd_gate"])
    dp["epsilon"] = dp["epsilon"].astype(str)
    st.echarts_chart({
        "legend": {"top": 0}, "tooltip": {"trigger": "axis"},
        "grid": {"left": 8, "right": 24, "top": 36, "bottom": 8, "containLabel": True},
        "dataset": {"source": dp[["epsilon", "test_auc", "mia_auc"]].rename(
            columns={"test_auc": "Gate AUC (utility)", "mia_auc": "Membership-inference AUC (risk)"})},
        "xAxis": {"type": "category", "name": "epsilon"},
        "yAxis": {"type": "value", "min": 0.4, "max": 1.0},
        "series": [{"type": "line", "name": "Gate AUC (utility)"},
                   {"type": "line", "name": "Membership-inference AUC (risk)"}],
    }, height=300, alt="Gate utility and membership-inference risk across privacy budgets")
    st.dataframe(dp, hide_index=True, alt="DP-GD results for each privacy budget epsilon")
    st.markdown("**DP community statistics** (Laplace mechanism, one value per person): error of the "
                "published average heart rate.")
    pm = pd.DataFrame(D["dp_mean_release"]).pivot(index="n_users", columns="epsilon", values="mean_abs_error_bpm")
    pm.columns = [f"epsilon = {c}" for c in pm.columns]
    st.dataframe(pm.round(2), alt="Error in BPM of the differentially private mean by number of users and epsilon")

# ----------------------------------------------------------------- unlearning
with tabs[5]:
    st.markdown(f"The gate is trained with **SISA**: {U['n_shards']} isolated shards, and each person's data "
                "lives in exactly one. Forgetting someone deletes their rows and retrains only that shard, "
                "which gives **exactly** the model you would get by retraining without them.")
    c1, c2 = st.columns(2)
    c1.metric("All rows removed", "Yes" if U["all_rows_removed"] else "No", border=True)
    c2.metric("Identical to retrain-from-scratch", "Yes" if U["all_exact"] else "No", border=True)
    ut = pd.DataFrame(U["trials"])[["subject", "rows_removed", "rows_left_for_subject", "max_pred_diff_vs_oracle",
                                    "mean_pred_change_on_forgotten", "shard_retrain_s", "full_sisa_retrain_s"]]
    st.dataframe(ut, hide_index=True, alt="Unlearning trials: rows removed, difference to oracle, retraining time",
                 column_config={"max_pred_diff_vs_oracle": st.column_config.NumberColumn(format="%.1e"),
                                "shard_retrain_s": st.column_config.NumberColumn(format="%.4f s"),
                                "full_sisa_retrain_s": st.column_config.NumberColumn(format="%.4f s")})
    st.page_link("app_pages/privacy_data.py", label="Try it: forget your own data", icon=":material/delete:")

# ---------------------------------------------------------------- model card
with tabs[6]:
    st.markdown(Path(ROOT / "MODEL_CARD.md").read_text(encoding="utf-8") if (ROOT / "MODEL_CARD.md").exists()
                else "Model card not found.")
