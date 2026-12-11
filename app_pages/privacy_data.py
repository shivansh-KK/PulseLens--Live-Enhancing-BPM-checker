from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st

from app_shared import get_quality_model, refresh_quality_model
from rppg import privacy
from rppg.quality import load_training_data

st.title("Privacy & my data")
st.caption("Everything runs on this computer. Video frames are never stored. Only what you explicitly "
           "consented to (numbers, under a pseudonym) is kept, and you can erase it here at any time.")

sessions = privacy.load_sessions()
train = load_training_data()
with st.container(horizontal=True):
    st.metric("Saved sessions", len(sessions), border=True)
    st.metric("People who consented", sessions["subject_id"].nunique() if len(sessions) else 0, border=True)
    st.metric("User quality windows in model", int((train["source"] == "user").sum()) if len(train) else 0,
              border=True, help="Signal-quality numbers contributed by users to train the quality gate.")
    st.metric("Images or videos stored", 0, border=True, help="By design. Checked by the privacy audit.")

# ------------------------------------------------------------------ my data
st.subheader("Find and erase my data")
alias = st.text_input("Your alias", placeholder="The alias you used when saving",
                      help="It is hashed with a local secret salt; the alias itself is never stored.")


@st.dialog("Forget my data")
def confirm_forget(sid: str):
    st.markdown(f"This permanently deletes every session and training row of `{sid}` and **unlearns** them "
                "from the quality model. It cannot be undone.")
    if st.button("Delete and unlearn", type="primary", icon=":material/delete_forever:"):
        model = get_quality_model()
        result = privacy.forget_subject(sid, model)
        refresh_quality_model(model)
        st.session_state.forget_result = (sid, result)
        st.rerun()


if alias.strip():
    sid = privacy.pseudonym(alias)
    mine = sessions[sessions["subject_id"] == sid]
    my_rows = int((train["subject_id"] == sid).sum()) if len(train) else 0
    st.markdown(f"Pseudonym: `{sid}`. Saved sessions: **{len(mine)}**. Training windows: **{my_rows}**.")
    if len(mine):
        local_time = pd.to_datetime(mine["timestamp"], unit="s", utc=True).dt.tz_convert(
            datetime.now().astimezone().tzinfo).dt.strftime("%Y-%m-%d %H:%M")
        view = mine.assign(time=local_time).drop(columns=["subject_id", "timestamp"])
        st.dataframe(view, hide_index=True, alt="Your saved sessions: time, BPM, quality and reference BPM")
    if len(mine) or my_rows:
        if st.button("Forget me", icon=":material/delete:"):
            confirm_forget(sid)
    else:
        st.caption("Nothing is stored under this alias.")

if "forget_result" in st.session_state:
    sid, r = st.session_state.forget_result
    with st.container(border=True):
        st.markdown(f"#### :material/verified: Erasure and unlearning verified for `{sid}`")
        c1, c2, c3 = st.columns(3)
        c1.metric("Sessions deleted", r["sessions_removed"])
        c2.metric("Training rows deleted", r["rows_removed"])
        c3.metric("Rows left for you", r["rows_remaining_for_subject"])
        c1.metric("Shard retrained", f"{r['shard'] + 1} of 4")
        c2.metric("Difference vs full retrain", f"{r['max_pred_diff_vs_oracle']:.1e}",
                  help="Maximum prediction difference between the unlearned model and a model trained from "
                       "scratch without you. 0 means exact unlearning.")
        c3.metric("Speed-up vs full retrain", f"{r['full_retrain_s'] / max(r['shard_retrain_s'], 1e-6):.1f}x")

st.divider()

# --------------------------------------------------------------- DP statistics
st.subheader("Community statistics with differential privacy")
st.markdown("The average heart rate of everyone who saved a session is published with the **Laplace "
            "mechanism**: each person contributes one clipped value (40-180 BPM), and noise is calibrated so "
            "that adding or removing any single person barely changes what is published. Smaller epsilon = "
            "more privacy, more noise.")
use_demo = st.toggle("Use a simulated population of 200 people (for demonstration)", value=len(sessions) < 5,
                     help="Simulated values are generated in memory and never stored.")
eps = st.select_slider("Privacy budget per release (epsilon)", options=[0.05, 0.1, 0.25, 0.5, 1.0, 2.0], value=0.5)

if use_demo:
    rng = np.random.default_rng(42)
    per_person = np.clip(rng.normal(74, 11, 200), 40, 180)
else:
    per_person = sessions.groupby("subject_id")["bpm"].mean().values if len(sessions) else np.array([])

spent = privacy.budget_spent()
if not use_demo:
    st.progress(min(spent / privacy.DP_TOTAL_BUDGET, 1.0),
                text=f"Total privacy budget used: {spent:.2f} of {privacy.DP_TOTAL_BUDGET:.1f}")

if st.button("Release statistics", icon=":material/query_stats:", type="primary"):
    if len(per_person) == 0:
        st.info("No saved sessions yet. Turn on the simulated population to try it.", icon=":material/group_off:")
    elif not use_demo and not privacy.spend_budget(2 * eps):
        st.error("The privacy budget is used up. Further releases would weaken the guarantee.",
                 icon=":material/lock:")
    else:
        rng = np.random.default_rng()
        bins = np.arange(40, 190, 10)
        dp_mean = privacy.laplace_mean(per_person, 40, 180, eps, rng)
        dp_hist = privacy.laplace_histogram(per_person, bins, eps, rng)
        true_hist, _ = np.histogram(per_person, bins=bins)
        c1, c2, c3 = st.columns(3)
        c1.metric("Published average (DP)", f"{dp_mean:.1f} BPM", border=True)
        c2.metric("People included", len(per_person), border=True)
        c3.metric("Privacy cost", f"epsilon = {2 * eps:g}", border=True, help="Mean and histogram each spend epsilon.")
        df = pd.DataFrame({"BPM range": [f"{b}-{b + 10}" for b in bins[:-1]],
                           "Published (DP)": np.round(dp_hist, 1)})
        if use_demo:
            df["True count"] = true_hist
            st.caption(f"Demo only: the true average is {per_person.mean():.1f} BPM. A real release never shows "
                       "true values.")
        st.echarts_chart({
            "legend": {"top": 0}, "tooltip": {"trigger": "axis"},
            "grid": {"left": 8, "right": 16, "top": 36, "bottom": 8, "containLabel": True},
            "dataset": {"source": df},
            "xAxis": {"type": "category"}, "yAxis": {"type": "value", "name": "People"},
            "series": [{"type": "bar", "name": c} for c in df.columns[1:]],
        }, height=300, alt="Histogram of heart rates published with differential privacy")

if not use_demo and spent > 0:
    with st.popover("Reset budget (administrator)", icon=":material/restart_alt:"):
        st.caption("Resetting the budget allows more releases, which weakens the cumulative guarantee.")
        if st.button("Reset privacy budget"):
            privacy.reset_budget()
            st.rerun()
