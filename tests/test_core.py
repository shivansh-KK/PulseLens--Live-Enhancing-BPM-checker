"""Fast unit tests. Run:  .venv\\Scripts\\python.exe -m pytest -q   (or: python -m tests.test_core)"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rppg import signal_processing as sp  # noqa: E402
from rppg.engine import EngineConfig  # noqa: E402
from rppg.quality import FEATURES, SISAQualityModel, calibrate_sigma, dp_fit, rdp_epsilon  # noqa: E402
from rppg.synth import CONDITIONS, NO_PULSE_ATTACKS, render_video, run_pipeline_on_video, window_truth  # noqa: E402


def _rgb_trace(bpm, fs=30.0, sec=12.0, flicker=False, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(fs * sec)) / fs
    base = np.array([180.0, 130.0, 100.0])
    if flicker:  # equal relative change in all channels (lamp flicker)
        mod = 1 + 0.01 * np.sin(2 * np.pi * bpm / 60 * t)[:, None] * np.ones(3)
    else:
        mod = 1 + 0.006 * np.sin(2 * np.pi * bpm / 60 * t)[:, None] * sp.PULSE_DIR
    return base * mod + rng.normal(0, 0.05, (len(t), 3))


def test_methods_recover_known_rate():
    for bpm in (55, 80, 130):
        rgb = _rgb_trace(bpm)
        for name, fn in sp.METHODS.items():
            est = sp.estimate_hr(fn(rgb, 30.0), 30.0)
            assert abs(est.bpm - bpm) < 2.0, (name, bpm, est.bpm)


def test_pulse_chroma_separates_pulse_from_flicker():
    pulse = sp.pulse_chroma_score(_rgb_trace(75), 30.0, 1.25)
    flick = sp.pulse_chroma_score(_rgb_trace(75, flicker=True), 30.0, 1.25)
    assert pulse > 0.2 and abs(flick) < 0.05, (pulse, flick)


def test_resample_uniform_handles_jitter():
    t = np.cumsum(np.random.default_rng(0).uniform(0.025, 0.042, 400))
    x = np.sin(2 * np.pi * 1.2 * t)[:, None]
    tu, xu = sp.resample_uniform(t, x, 30.0)
    assert np.allclose(np.diff(tu), 1 / 30.0)
    assert abs(sp.estimate_hr(xu[:, 0], 30.0).bpm - 72) < 2


def test_full_pipeline_on_synthetic_video():
    rng = np.random.default_rng(3)
    frames, t, inst, motion = render_video("III", CONDITIONS["ideal"], 72.0, rng, 14.0)
    ests = [e for e in run_pipeline_on_video(frames, t, motion, EngineConfig(use_gate=False)) if e.features]
    errs = [abs(e.raw_bpm - window_truth(t, inst, e.t)) for e in ests]
    assert len(ests) > 5 and np.median(errs) < 3, np.median(errs)


def test_video_mode_reports_pulse_and_refuses_photo():
    from rppg.offline import apply_clip_decision, clip_summary, offline_config
    q = SISAQualityModel.load()
    rng = np.random.default_rng(7)
    frames, t, _, motion = render_video("IV", CONDITIONS["ideal"], 66.0, rng, 16.0, size=96)
    ests = run_pipeline_on_video(frames, t, motion, offline_config(0.5), q)
    clip = clip_summary(ests, 0.5)
    assert clip["reliable"] and abs(clip["bpm"] - 66.0) < 3, clip["bpm"]
    assert any(e.bpm is not None for e in apply_clip_decision(ests, clip, 0.5))
    frames, t, _, motion = render_video("IV", NO_PULSE_ATTACKS["static_photo"], None, rng, 16.0, size=96)
    clip = clip_summary(run_pipeline_on_video(frames, t, motion, offline_config(0.5), q), 0.5)
    assert clip is None or not clip["reliable"]


def test_smooth_boxes_fills_short_gaps_only():
    from rppg.offline import smooth_boxes
    raw = np.tile([100.0, 80.0, 200.0, 200.0], (120, 1))
    raw[40:45] = np.nan  # 5-frame dropout: bridged
    raw[80:] = np.nan  # face gone for good
    boxes, motion = smooth_boxes(raw, 30.0)
    assert not np.isnan(boxes[40:45]).any() and np.isnan(boxes[110:]).all()
    assert np.allclose(boxes[:30], raw[:30]) and motion.max() < 1e-6


def test_flow_tracker_is_steady_and_follows_motion():
    import cv2
    from rppg.face import FaceTracker
    rng = np.random.default_rng(0)
    tex = cv2.GaussianBlur((rng.random((480, 640)) * 255).astype(np.uint8), (5, 5), 0)
    tr = FaceTracker()
    tr.box = np.array([220, 140, 200, 200], np.float32)  # pretend the detector found a face
    boxes = []
    for i in range(40):
        dx = 0 if i < 20 else (i - 19) * 2  # still for 20 frames, then moves 2 px/frame right
        frame = np.roll(tex, dx, axis=1)
        tr.update(frame)
        boxes.append(tr.box.copy())
    b = np.array(boxes)
    assert np.abs(b[1:20, 0] - 220).max() < 1.0  # still head -> box does not jitter
    assert abs((b[-1, 0] - b[19, 0]) - 40) < 3  # follows the 40 px movement
    assert tr.motion > 0.01  # moving: motion is reported


def test_display_holds_confirmed_reading_briefly():
    from rppg.engine import RPPGEngine
    eng = RPPGEngine(EngineConfig(hold_sec=6.0))
    for t in (0.0, 0.5, 1.0):
        eng._kalman(t, 70.0, 0.9)
        eng.recent_accepts.append(True)
    assert eng._display(1.0)[0] is not None
    assert eng._abstain(4.0, "Low signal quality", raw=71.0, p=0.4).bpm is not None  # held through a dip
    assert eng._abstain(8.0, "Low signal quality", raw=71.0, p=0.4).bpm is None  # but not for ever
    for t in (10.0, 10.5, 11.0):
        eng._kalman(t, 70.0, 0.9)
        eng.recent_accepts.append(True)
    assert eng._abstain(14.0, "x", raw=95.0, p=0.4).bpm is None  # signal wandered off: drop at once
    eng2 = RPPGEngine(EngineConfig())
    eng2._kalman(0.0, 70.0, 0.9)
    eng2.recent_accepts.append(True)  # a single trusted window is never shown or held
    assert eng2._abstain(1.0, "x").bpm is None and eng2._abstain(3.0, "x").bpm is None


def test_features_complete():
    rng = np.random.default_rng(4)
    frames, t, inst, motion = render_video("V", NO_PULSE_ATTACKS["static_photo"], None, rng, 10.0)
    ests = [e for e in run_pipeline_on_video(frames, t, motion, EngineConfig(use_gate=False)) if e.features]
    assert ests and set(FEATURES) <= set(ests[-1].features)


def test_dp_accountant_monotone():
    s1, s2 = calibrate_sigma(1.0, 1e-5, 60), calibrate_sigma(4.0, 1e-5, 60)
    assert s1 > s2 > 0
    assert rdp_epsilon(s1, 60, 1e-5) <= 1.0 + 1e-6


def _toy_df(n_subjects=12, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_subjects):
        for _ in range(30):
            y = int(rng.random() < 0.5)
            x = rng.normal(0, 1, len(FEATURES)) + (2.5 * y)
            rows.append({**dict(zip(FEATURES, x)), "label": y, "subject_id": f"user_{s}", "source": "user"})
    return pd.DataFrame(rows)


def test_sisa_unlearning_is_exact():
    df = _toy_df()
    model = SISAQualityModel().fit(df)
    new_df, stats = model.forget(df, "user_3")
    assert stats["rows_removed"] == 30 and (new_df["subject_id"] == "user_3").sum() == 0
    oracle = SISAQualityModel().fit(new_df)
    probe = df[FEATURES].values
    assert np.abs(oracle.predict_proba(probe) - model.predict_proba(probe)).max() < 1e-12


def test_dp_model_still_useful():
    df = _toy_df()
    m, sigma = dp_fit(df[FEATURES].values, df["label"].values, epsilon=4.0)
    acc = ((m.predict_proba(df[FEATURES].values) >= 0.5) == df["label"].values).mean()
    assert sigma > 0 and acc > 0.8


def test_webrtc_processor_processes_video_frame():
    import av
    from rppg.webrtc import WebRTCRPPGProcessor

    proc = WebRTCRPPGProcessor(quality_model=SISAQualityModel.load())
    frame = av.VideoFrame.from_ndarray(np.full((120, 160, 3), 120, dtype=np.uint8), format="bgr24")
    out = proc.recv(frame)
    arr = out.to_ndarray(format="bgr24")
    assert arr.shape == (120, 160, 3)
    proc.update_settings(view_mode="Privacy", show_rois=False, gate_threshold=0.65)
    out2 = proc.recv(frame)
    assert out2.to_ndarray(format="bgr24").shape == (120, 160, 3)
    snap = proc.snapshot()
    assert snap["running"] is True and "ab" in snap


def test_live_page_apptest():
    from types import SimpleNamespace
    from unittest.mock import patch
    from streamlit.testing.v1 import AppTest

    stub_ctx = SimpleNamespace(state=SimpleNamespace(playing=False), video_processor=None)
    with patch("streamlit_webrtc.webrtc_streamer", return_value=stub_ctx):
        at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "streamlit_app.py"), default_timeout=20).run()
        assert not at.exception
        at.segmented_control(key="cam_mode").set_value("Local device (OpenCV)").run()
        assert not at.exception
        at.segmented_control(key="cam_mode").set_value("Browser webcam (Web)").run()
        assert not at.exception


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
