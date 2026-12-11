import numpy as np
import streamlit as st
from streamlit_webrtc import WebRtcMode, webrtc_streamer

from app_shared import (DISCLAIMER, STRICTNESS, get_quality_model, get_worker, spectrum_chart,
                        trend_chart, waveform_chart)
from rppg import privacy
from rppg.engine import EngineConfig
from rppg.webrtc import WebRTCRPPGProcessor

worker = get_worker()

CAM_MODES = ["Browser webcam (Web)", "Local device (OpenCV)"]
defaults = {
    "cam_mode": CAM_MODES[0],
    "view": "Enhanced",
    "strictness": "Balanced",
    "method": "Fusion",
    "enhance": True,
    "show_rois": True,
    "cam_index": 0,
}
for k, v in defaults.items():
    st.session_state.setdefault(k, v)


def build_cfg() -> EngineConfig:
    return EngineConfig(
        enhance=st.session_state.enhance,
        method=st.session_state.method,
        gate_threshold=STRICTNESS[st.session_state.strictness],
    )


def get_rtc_configuration() -> dict:
    # Public Google STUN servers for browser-to-server ICE; optional TURN servers
    # can be supplied via .streamlit/secrets.toml under [webrtc].ice_servers.
    servers = [{"urls": ["stun:stun.l.google.com:19302", "stun:stun1.l.google.com:19302"]}]
    try:
        custom = st.secrets.get("webrtc", {}).get("ice_servers")
        if custom:
            servers = list(custom) + servers
    except Exception:
        pass
    return {"iceServers": servers}


def apply_settings():
    worker.update_config(
        view_mode=st.session_state.view,
        show_rois=st.session_state.show_rois,
        enhance=st.session_state.enhance,
        method=st.session_state.method,
        gate_threshold=STRICTNESS[st.session_state.strictness],
    )


def on_mode_change():
    if st.session_state.cam_mode == CAM_MODES[0] and worker.running:
        worker.stop()


def start():
    worker.quality = get_quality_model()
    worker.engine.quality = worker.quality
    apply_settings()
    worker.start(int(st.session_state.cam_index), build_cfg())


def stop():
    worker.stop()


st.title("Live heart-rate measurement")
st.caption("Sit about 50 cm from the camera, face a window or lamp, and stay still for 10-15 seconds. "
           + DISCLAIMER)

with st.container(horizontal=True, vertical_alignment="bottom", gap="medium"):
    st.segmented_control(
        "Camera source",
        CAM_MODES,
        key="cam_mode",
        required=True,
        on_change=on_mode_change,
        help="Browser webcam (Web) streams from your browser via WebRTC and works on deployed websites. "
             "Local device (OpenCV) opens a webcam directly on the host computer.",
    )
    if st.session_state.cam_mode == CAM_MODES[1]:
        if worker.running:
            st.button("Stop camera", icon=":material/stop_circle:", on_click=stop)
        else:
            st.button("Start camera", icon=":material/videocam:", type="primary", on_click=start)
    st.segmented_control(
        "Camera view",
        ["Enhanced", "Raw", "Privacy"],
        key="view",
        required=True,
        on_change=apply_settings,
        help="Enhanced: what the AI sees after face enhancement. Raw: the camera image. "
             "Privacy: pixelated, so nobody can recognise you on a projector.",
    )
    st.segmented_control(
        "Strictness",
        list(STRICTNESS),
        key="strictness",
        required=True,
        on_change=apply_settings,
        help="How sure the quality model must be before a number is shown. Strict "
             "shows fewer but more trustworthy readings.",
    )
    with st.popover("Advanced", icon=":material/tune:"):
        if st.session_state.cam_mode == CAM_MODES[1]:
            st.number_input(
                "Camera index",
                min_value=0,
                max_value=5,
                step=1,
                key="cam_index",
                help="0 is the built-in webcam. Try 1 for an external camera. Applies on start.",
            )
        st.selectbox(
            "Pulse algorithm",
            ["Fusion", "POS", "CHROM", "GREEN"],
            key="method",
            on_change=apply_settings,
            help="Fusion (recommended) combines POS, CHROM and GREEN over forehead and both "
                 "cheeks, weighted by signal quality.",
        )
        st.toggle(
            "Face enhancement",
            key="enhance",
            on_change=apply_settings,
            help="White balance, auto-exposure, low-light denoising and contrast enhancement "
                 "to find and segment the face. The pulse is still read from raw pixels.",
        )
        st.toggle("Show measurement regions", key="show_rois", on_change=apply_settings)


def render_ab_caption(snap: dict):
    ab = snap["ab"]
    raw_rate = ab["raw"][0] / ab["raw"][1] if ab["raw"][1] else 0.0
    enh_rate = ab["enhanced"][0] / ab["enhanced"][1] if ab["enhanced"][1] else 0.0
    st.caption(
        f"{snap['fps']:.0f} fps - face found in {enh_rate:.0%} of checks with enhancement vs "
        f"{raw_rate:.0%} on the raw image - frames are processed in memory and never saved"
    )


def render_estimate(snap: dict):
    est = snap["estimate"]
    with st.container(border=True):
        bpm = None if est is None else est.bpm
        value = "--" if bpm is None else f"{bpm:.0f} BPM"
        st.metric(
            "Heart rate",
            value,
            border=False,
            help="Shown only when the quality model trusts the signal; otherwise the app abstains.",
        )
        if bpm is not None and est.ci is not None:
            st.caption(f"95% interval: +/- {est.ci:.0f} BPM")
        if est is None:
            st.badge("Starting camera", icon=":material/hourglass_top:", color="gray")
        elif est.accepted:
            st.badge("Measuring - reliable signal", icon=":material/check_circle:", color="green")
        else:
            st.badge(est.reason, icon=":material/info:", color="orange")
        p = 0.0 if est is None else float(est.p_reliable)
        st.progress(min(max(p, 0.0), 1.0), text=f"Signal quality: {p:.0%}")
        warm = min(snap["elapsed"] / 10.0, 1.0)
        if warm < 1.0:
            st.progress(warm, text="Collecting the first 10 s of signal")


def render_telemetry(snap: dict, prefix: str):
    render_estimate(snap)
    est = snap["estimate"]
    if est is not None and est.waveform is not None:
        st.markdown("**Pulse waveform**")
        waveform_chart(est.waveform, key=f"{prefix}_wave")
        st.markdown("**Frequency spectrum**")
        spectrum_chart(est.freqs, est.power, est.raw_bpm, key=f"{prefix}_spec")


def render_session_trend(hist: list, key: str):
    if len(hist) < 2:
        return
    t0 = hist[0].t
    times = np.array([h.t - t0 for h in hist])
    shown = [None if h.bpm is None else round(h.bpm, 1) for h in hist]
    raw = [None if not np.isfinite(h.raw_bpm) else round(h.raw_bpm, 1) for h in hist]
    st.markdown("**Session trend**")
    trend_chart(
        times,
        shown,
        raw,
        key=key,
        alt="Displayed heart rate over this session, with raw spectral peaks as faint dots",
    )
    st.caption(
        "Faint dots are raw spectral peaks; gaps in the line are moments when the app abstained "
        "instead of showing an unreliable number."
    )


def render_ready_card(start_hint: str):
    with st.container(border=True):
        st.markdown("### :material/videocam: Ready when you are")
        st.markdown(
            f"1. {start_hint}\n"
            "2. Keep your face in the box, with light falling on it from the front.\n"
            "3. Stay still and breathe normally. A reading appears after about 6-10 seconds.\n"
            "4. Optional: compare with a smartwatch or pulse oximeter below."
        )
        st.caption("No webcam? Use **Analyze a video** to try an uploaded or synthetic video.")


webrtc_ctx = None
if st.session_state.cam_mode == CAM_MODES[0]:
    quality_model = get_quality_model()
    cfg_init = build_cfg()
    view_init = st.session_state.view
    rois_init = st.session_state.show_rois

    left, right = st.columns([3, 2], gap="medium")
    with left:
        webrtc_ctx = webrtc_streamer(
            key="pulselens-webrtc",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=get_rtc_configuration(),
            media_stream_constraints={
                "video": {"width": {"ideal": 640}, "height": {"ideal": 480}, "frameRate": {"ideal": 30}},
                "audio": False,
            },
            video_processor_factory=lambda: WebRTCRPPGProcessor(
                quality_model=quality_model,
                cfg=cfg_init,
                view_mode=view_init,
                show_rois=rois_init,
            ),
            async_processing=True,
        )
        if webrtc_ctx.video_processor is not None:
            webrtc_ctx.video_processor.update_settings(
                view_mode=st.session_state.view,
                show_rois=st.session_state.show_rois,
                enhance=st.session_state.enhance,
                method=st.session_state.method,
                gate_threshold=STRICTNESS[st.session_state.strictness],
            )

        @st.fragment(run_every=0.5)
        def webrtc_status():
            if webrtc_ctx.video_processor is not None:
                render_ab_caption(webrtc_ctx.video_processor.snapshot())

        if webrtc_ctx.state.playing:
            webrtc_status()
        else:
            st.caption(
                "Click **Start** above and grant browser camera access. Video frames are processed "
                "in memory and never saved."
            )

    with right:
        @st.fragment(run_every=0.5)
        def webrtc_telemetry():
            if webrtc_ctx.video_processor is None:
                return
            snap = webrtc_ctx.video_processor.snapshot()
            st.session_state.last_live_snapshot = snap
            render_telemetry(snap, "webrtc")

        if webrtc_ctx.state.playing:
            webrtc_telemetry()
        else:
            render_ready_card("Select your camera (optional) and press **Start** inside the video box.")

    @st.fragment(run_every=2.0)
    def webrtc_trend():
        if webrtc_ctx.video_processor is not None:
            render_session_trend(webrtc_ctx.video_processor.snapshot()["history"], "webrtc_trend")

    if webrtc_ctx.state.playing:
        webrtc_trend()
else:
    @st.fragment(run_every=0.3)
    def live_panel():
        snap = worker.snapshot()
        st.session_state.last_live_snapshot = snap
        if snap["error"]:
            st.error(snap["error"], icon=":material/videocam_off:")
        if not snap["running"]:
            st.rerun()  # camera stopped: redraw the idle page
        left, right = st.columns([3, 2], gap="medium")
        with left:
            if snap["frame"] is not None:
                st.image(
                    snap["frame"],
                    output_format="JPEG",
                    width="stretch",
                    alt="Live camera view with the face box and the forehead and cheek measurement regions",
                )
            else:
                st.info("Opening the camera...", icon=":material/hourglass_top:")
            render_ab_caption(snap)
        with right:
            render_telemetry(snap, "live")

    @st.fragment(run_every=2.0)
    def session_trend():
        render_session_trend(worker.snapshot()["history"], "live_trend")

    if worker.running:
        live_panel()
        session_trend()
    else:
        if worker.error:
            st.error(worker.error, icon=":material/videocam_off:")
        render_ready_card("Press **Start camera** (allow camera access if your OS asks).")

# ------------------------------------------------------------- compare & save
with st.expander("Compare with a reference device and (optionally) save", icon=":material/compare_arrows:"):
    st.markdown("Read your pulse from a smartwatch or pulse oximeter **at the same time**, enter it, and "
                "see how close the camera estimate is. Saving is optional and stores numbers only.")
    with st.form("compare_form", border=False):
        c1, c2 = st.columns(2)
        ref = c1.number_input("Reference BPM", min_value=30, max_value=220, value=None,
                              placeholder="e.g. 72")
        alias = c2.text_input("Alias (only needed if you save)", placeholder="e.g. demo-user",
                              help="Stored only as a salted hash, never as text.")
        consent = st.checkbox("I consent to storing my BPM, a timestamp and 8 signal-quality numbers "
                              "(no images) under my pseudonym, to improve the quality model. I can "
                              "delete them at any time on the Privacy & my data page.")
        submitted = st.form_submit_button("Compare", icon=":material/calculate:")
    if submitted:
        snap = None
        if st.session_state.cam_mode == CAM_MODES[0] and webrtc_ctx is not None and webrtc_ctx.video_processor is not None:
            snap = webrtc_ctx.video_processor.snapshot()
        elif st.session_state.cam_mode == CAM_MODES[1] and worker.running:
            snap = worker.snapshot()
        if snap is None:
            snap = st.session_state.get("last_live_snapshot")
        est = None if snap is None else snap["estimate"]
        if ref is None:
            st.warning("Enter the reference BPM first.", icon=":material/edit:")
        elif est is None or est.bpm is None:
            st.warning("No reliable camera reading yet. Start the camera and wait for a number.",
                       icon=":material/hourglass_top:")
        else:
            err = est.bpm - ref
            st.metric("Camera vs reference", f"{est.bpm:.0f} vs {ref} BPM", delta=f"{err:+.1f} BPM",
                      delta_color="off", border=True)
            if consent and alias.strip():
                sid = privacy.pseudonym(alias)
                privacy.save_session(sid, est.bpm, est.p_reliable, ref)
                recent = [h for h in snap["history"] if h.t >= est.t - 30]
                n = privacy.contribute_windows(sid, recent, ref, model=get_quality_model())
                st.success(f"Saved under pseudonym `{sid}` ({n} quality windows added and learned by "
                           "the model). Delete and unlearn it any time on Privacy & my data.", icon=":material/lock:")
            elif consent:
                st.info("Add an alias to save, so you can find and delete your data later.",
                        icon=":material/badge:")
            else:
                st.caption("Not saved: consent box not ticked.")
