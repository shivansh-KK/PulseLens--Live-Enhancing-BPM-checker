import os
import tempfile

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from app_shared import DISCLAIMER, STRICTNESS, get_quality_model, spectrum_chart, trend_chart
from rppg.face import draw_overlay, privacy_view
from rppg.offline import analyze_file, apply_clip_decision, clip_summary, offline_config
from rppg.synth import CONDITIONS, NO_PULSE_ATTACKS, SKIN_TONES, render_video, run_pipeline_on_video

st.title("Analyze a video")
st.caption("Works without a webcam: upload a face video, or generate a synthetic test video with a known "
           "heart rate to see the whole pipeline, including when it refuses to answer. " + DISCLAIMER)

source = st.segmented_control("Video source", ["Upload a video", "Synthetic test video"],
                              default="Upload a video", required=True, key="video_source")
strict = st.segmented_control("Strictness", list(STRICTNESS), default="Balanced", required=True,
                              key="video_strictness",
                              help="Minimum signal-quality score before a number is shown.")


def summarize(ests, clip, truth=None):
    shown = [e.bpm for e in ests if e.bpm is not None]
    ok = bool(clip and clip["reliable"])
    c1, c2, c3 = st.columns(3)
    c1.metric("Heart rate for this clip",
              f"{clip['bpm']:.0f} ± {clip['ci']:.0f} BPM" if ok else "--", border=True,
              help="One value for the whole video: the window spectra are averaged, weighted by how much "
                   "each looks like blood flow, and the value is only reported when the windows agree.")
    c2.metric("Windows with a trusted reading", f"{len(shown) / max(len(ests), 1):.0%}", border=True,
              help="Share of the 10-second windows (one every 0.5 s) in which a heart rate is shown.")
    if truth is not None:
        c3.metric("True heart rate", "no pulse" if not np.isfinite(truth) else f"{truth:.0f} BPM", border=True)
    else:
        mq = np.mean([e.p_reliable for e in ests]) if ests else 0
        c3.metric("Mean signal quality", f"{mq:.0%}", border=True,
                  help="Average quality-gate score per window. Compressed phone videos typically score lower "
                       "than a live webcam; the clip value can still be reliable when the windows agree.")
    if ok:
        st.success(f"Reliable clip reading: **{clip['bpm']:.0f} BPM**. "
                   f"{clip['agree_blood']:.0%} of the blood-like windows agree on this rate.",
                   icon=":material/favorite:")
    elif clip and clip.get("bpm"):
        st.warning(f"No reliable heart rate for this clip: {clip['reason'].lower()}. "
                   f"(The strongest rhythm was {clip['bpm']:.0f} BPM, which is not reported as a heart rate.)",
                   icon=":material/block:")
    else:
        st.warning("No reliable heart rate for this clip"
                   + (f": {clip['reason'].lower()}." if clip and clip.get("reason") else ".")
                   + " This is the intended behaviour for videos without a visible, still, well-lit face "
                     "(or without a pulse).", icon=":material/block:")
    times = [e.t for e in ests]
    trend_chart(times, [None if e.bpm is None else round(e.bpm, 1) for e in ests],
                [None if not np.isfinite(e.raw_bpm) else round(e.raw_bpm, 1) for e in ests],
                key=f"trend_{source}", alt="Heart-rate estimate over the video, with raw spectral peaks")
    if clip and clip.get("freqs") is not None:
        st.markdown("**Spectrum of the whole clip** (blood-colour weighted average of all windows)")
        spectrum_chart(clip["freqs"], clip["power"], clip["bpm"], key=f"spec_{source}")


def run_video_mode(ests, threshold):
    clip = clip_summary(ests, threshold)
    return apply_clip_decision(ests, clip, threshold), clip


if source == "Upload a video":
    up = st.file_uploader("Face video", type=["mp4", "avi", "mov", "mkv", "webm"],
                          help="Processed on this computer. The temporary copy is deleted right after analysis.")
    c1, c2 = st.columns(2)
    max_sec = c1.slider("Analyze up to (seconds)", 10, 120, 60)
    hide = c2.toggle("Pixelate preview frames", value=False,
                     help="Hide identity in the preview images (e.g. when presenting someone else's video).")
    with st.expander("Tips for recording a video that works", icon=":material/tips_and_updates:"):
        st.markdown(
            "- **Avoid messenger compression.** WhatsApp and similar apps re-compress video and erase much of "
            "the tiny colour change the pulse causes. Copy the original file from the phone, or send it "
            "*as a document*.\n"
            "- **20-60 seconds**, phone on a stand or resting on a table, face filling about a third of the frame.\n"
            "- **Even light from the front** (window or lamp), no flickering lights, no strong backlight.\n"
            "- **Keep still and breathe normally**; talking and nodding add rhythms that are not the pulse.")
    if up is not None and st.button("Analyze video", type="primary", icon=":material/play_arrow:"):
        suffix = os.path.splitext(up.name)[1] or ".mp4"
        fd, path = tempfile.mkstemp(suffix=suffix)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(up.getbuffer())
            bar = st.progress(0.0, text="Analyzing frames...")
            res = analyze_file(path, offline_config(STRICTNESS[strict]), get_quality_model(), max_sec=max_sec,
                               progress=lambda frac, text: bar.progress(min(frac, 1.0), text=text))
            bar.empty()
            previews = []
            for frame, per, box, sample in res.pop("previews"):
                raw_v = privacy_view(frame, box) if hide else frame
                enh_v = privacy_view(per, box) if hide else per
                previews.append((cv2.cvtColor(raw_v, cv2.COLOR_BGR2RGB),
                                 cv2.cvtColor(draw_overlay(enh_v, box, sample), cv2.COLOR_BGR2RGB)))
            st.session_state.video_result = {**res, "previews": previews}
        finally:
            os.remove(path)  # privacy: never keep the uploaded video
    res = st.session_state.get("video_result")
    if res:
        st.caption(f"Analyzed {res['frames']} frames at {res['fps']:.0f} fps; face found in "
                   f"{res.get('face_frac', 1):.0%} of them. The uploaded file has been deleted.")
        if not res["ests"]:
            st.warning("The video was too short or no face was found (at least 6 s of a visible face is needed).",
                       icon=":material/face_retouching_off:")
        else:
            summarize(res["ests"], res.get("clip"))
        for raw_img, enh_img in res["previews"]:
            a, b = st.columns(2)
            a.image(raw_img, caption="Camera frame", width="stretch",
                    alt="Original video frame")
            b.image(enh_img, caption="Enhanced frame with measurement regions", width="stretch",
                    alt="Enhanced frame with the detected face and forehead and cheek regions")
else:
    st.markdown("Generate a face video from the same physics model used in the Responsible AI evaluation, "
                "with a heart rate you choose. Switch the pulse off to see the app refuse to invent one.")
    with st.form("synth_form"):
        c1, c2, c3 = st.columns(3)
        tone = c1.selectbox("Skin tone (Fitzpatrick type)", list(SKIN_TONES), index=3)
        cond = c2.selectbox("Recording condition", list(CONDITIONS) + list(NO_PULSE_ATTACKS),
                            format_func=lambda s: s.replace("_", " ").capitalize(),
                            help="The last four options contain no pulse at all (hallucination tests).")
        bpm = c3.slider("True heart rate (BPM)", 45, 170, 75)
        go = st.form_submit_button("Generate and analyze", type="primary", icon=":material/science:")
    if go:
        has_pulse = cond in CONDITIONS
        condition = CONDITIONS.get(cond) or NO_PULSE_ATTACKS[cond]
        with st.spinner("Rendering 20 s of synthetic video and running the pipeline..."):
            rng = np.random.default_rng()
            frames, t, inst, motion = render_video(tone, condition, float(bpm) if has_pulse else None,
                                                   rng, 20.0, size=120)
            ests = run_pipeline_on_video(frames, t, motion, offline_config(STRICTNESS[strict]),
                                         get_quality_model())
            ests, clip = run_video_mode(ests, STRICTNESS[strict])
        st.session_state.synth_result = {"ests": ests, "clip": clip, "truth": float(bpm) if has_pulse else None,
                                         "frame": cv2.cvtColor(frames[len(frames) // 2], cv2.COLOR_BGR2RGB),
                                         "label": f"Type {tone}, {cond.replace('_', ' ')}"}
    res = st.session_state.get("synth_result")
    if res:
        a, b = st.columns([1, 3])
        a.image(cv2.resize(res["frame"], (240, 240), interpolation=cv2.INTER_NEAREST),
                caption=res["label"], width="stretch",
                alt="One frame of the synthetic face video")
        with b:
            truth = res["truth"]
            summarize(res["ests"], res.get("clip"), truth=float("nan") if truth is None else truth)
            shown = [e for e in res["ests"] if e.bpm is not None]
            if truth is not None and shown:
                err = pd.Series([abs(e.bpm - truth) for e in shown])
                st.caption(f"Mean absolute error of shown values: {err.mean():.1f} BPM")
            elif truth is None and (shown or (res.get("clip") or {}).get("reliable")):
                st.error(f"Hallucination: a BPM was shown in {len(shown)} windows although there is no pulse.",
                         icon=":material/error:")
            elif truth is None:
                st.success("No pulse in the video, and the app correctly showed no heart rate.",
                           icon=":material/check_circle:")
