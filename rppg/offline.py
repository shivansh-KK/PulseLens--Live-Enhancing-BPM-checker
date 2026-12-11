"""Offline (recorded-video) analysis.

A recorded video differs from the live webcam in two ways that matter for rPPG:

* it is usually a phone clip that has been re-compressed (WhatsApp, Instagram,
  ...), which removes much of the tiny colour change the pulse causes, so the
  per-window signal-to-noise ratio is lower than on a raw webcam stream;
* the whole clip is available up front, so the analysis does not have to be
  causal.

This module uses the second point to compensate for the first, without changing
the live pipeline:

1. **Two-pass face tracking.** Pass 1 detects the face in every frame; the box
   trajectory is then smoothed forwards *and* backwards (median + Savitzky-Golay),
   which removes detector jitter without lagging behind real head movement.
   Pass 2 measures the skin colour inside the stabilised box.
2. **Pulse-colour weighting of every candidate.** Each ROI x method spectrum is
   weighted by how much its oscillation looks like blood (``pulse_chroma``), so
   head-motion or lighting rhythms are muted even when they are strong.
3. **One heart rate for the whole clip.** Window spectra are averaged (as in
   Welch's method: noise peaks wander between windows and average out, a steady
   pulse adds up), each weighted by its blood-colour signature. The clip value
   is reported only when enough "blood-like" windows agree on it; flicker and
   head-bobbing are also periodic, which is why the colour signature is
   required. Individual windows are then shown when the quality gate trusts
   them, or when they agree with a reliable clip value.

The thresholds below were chosen on synthetic pulse and no-pulse videos (see
``evaluation/video_mode_eval.py``), not on the user's own videos.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import savgol_filter

from rppg import signal_processing as sp
from rppg.engine import EngineConfig, Estimate, RPPGEngine
from rppg.face import FaceEnhancer, FaceTracker, extract_rois

MAX_WIDTH = 960

# Clip-level decision (offline only); see evaluation/video_mode_eval.py.
TOL_BPM = 3.0  # a window "agrees" with the clip rate within +/- 3 BPM
MIN_CHROMA = 0.12  # a window is "blood-like" above this pulse-colour score
MIN_BLOOD_SHARE = 0.30  # >= 30 % of windows must be blood-like
MIN_AGREE_BLOOD = 0.70  # >= 70 % of blood-like windows agree with the clip rate
MIN_AGREE_ALL = 0.30  # >= 30 % of all windows agree
MIN_CLIP_SNR_DB = -4.0
P_FACTOR = 0.5  # agreeing windows' median quality >= half the strictness threshold


def offline_config(gate_threshold: float) -> EngineConfig:
    return EngineConfig(gate_threshold=gate_threshold, chroma_weight_all=True)


def _resize(frame):
    if frame.shape[1] > MAX_WIDTH:
        s = MAX_WIDTH / frame.shape[1]
        frame = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return frame


def smooth_boxes(raw: np.ndarray, fps: float, max_gap_sec: float = 0.5):
    """Non-causal smoothing of per-frame detections (n x 4, NaN = no face).

    Returns (boxes with NaN where the face is missing for longer than
    ``max_gap_sec``, per-frame motion = detector-to-smoothed jump / face width)."""
    n = len(raw)
    found = ~np.isnan(raw[:, 0])
    out = np.full_like(raw, np.nan)
    motion = np.zeros(n)
    if found.sum() < 2:
        return out, motion
    k = max(3, int(fps * 0.5) | 1)
    idx = np.arange(n)
    filled = np.column_stack([np.interp(idx, idx[found], raw[found, c]) for c in range(4)])
    sm = filled.copy()
    if n >= k:
        for c in range(4):
            sm[:, c] = savgol_filter(median_filter(filled[:, c], k, mode="nearest"), k, 2)
    # frames far from any detection are treated as "no face"
    near = np.zeros(n, bool)
    gap = int(max_gap_sec * fps)
    for i in np.flatnonzero(found):
        near[max(0, i - gap): i + gap + 1] = True
    out[near] = sm[near]
    jump = np.abs(filled[:, :2] - sm[:, :2]).max(axis=1) / np.maximum(sm[:, 2], 1)
    motion[found] = jump[found]
    return out, motion


def _chroma(e: Estimate) -> float:
    return float(e.features.get("pulse_chroma", 0.0)) if e.features else 0.0


def clip_summary(ests: list[Estimate], threshold: float) -> dict | None:
    """One heart rate for the whole clip, or a reason why there is none."""
    W = [e for e in ests if e.freqs is not None and e.features and np.isfinite(e.raw_bpm)]
    if len(W) < 4:
        return None
    f = W[0].freqs
    band = (f >= 0.6) & (f <= 4.0)
    acc, wsum = np.zeros_like(W[0].power), 0.0
    for e in W:
        w = float(np.clip((_chroma(e) - 0.05) / 0.15, 0, 1))
        acc += w * e.power / (e.power[band].sum() + 1e-12)
        wsum += w
    base = {"bpm": None, "reliable": False, "n_windows": len(W), "freqs": None, "power": None}
    if wsum <= 0:
        return {**base, "reason": "No window shows the colour signature of blood flow"}
    est = sp.peak_from_spectrum(f, acc)
    raw = np.array([e.raw_bpm for e in W])
    p = np.array([e.p_reliable for e in W])
    blood = np.array([_chroma(e) for e in W]) >= MIN_CHROMA
    near = np.abs(raw - est.bpm) <= TOL_BPM
    stats = {
        "blood_share": float(blood.mean()),
        "agree_blood": float((near & blood).sum() / max(blood.sum(), 1)),
        "agree_all": float(near.mean()),
        "snr_db": float(est.snr_db),
        "p": float(np.median(p[near & blood])) if (near & blood).any() else 0.0,
    }
    checks = [
        (stats["blood_share"] >= MIN_BLOOD_SHARE, "Too little of the clip shows the colour signature of blood flow"),
        (stats["agree_blood"] >= MIN_AGREE_BLOOD and stats["agree_all"] >= MIN_AGREE_ALL,
         "The windows do not agree on one heart rate"),
        (stats["snr_db"] >= MIN_CLIP_SNR_DB, "The pulse is too weak compared with the noise"),
        (stats["p"] >= P_FACTOR * threshold, "Signal quality too low for this strictness"),
    ]
    failed = [msg for ok, msg in checks if not ok]
    vals = raw[near & blood] if (near & blood).any() else raw[near]
    ci = float(1.96 * vals.std() / np.sqrt(max(len(vals), 1)) + 1.0) if len(vals) else None
    return {**base, **stats, "bpm": float(est.bpm), "reliable": not failed, "ci": ci,
            "reason": failed[0] if failed else "", "freqs": f, "power": acc / wsum}


def apply_clip_decision(ests: list[Estimate], clip: dict | None, threshold: float) -> list[Estimate]:
    """Show a window when the gate trusts it, or when it agrees with a reliable
    clip value (and is blood-like and at least half as good as the threshold)."""
    out = []
    ok_clip = bool(clip and clip["reliable"])
    for e in ests:
        if e.bpm is not None:  # already trusted by the live rules
            out.append(e)
            continue
        if (ok_clip and e.features and np.isfinite(e.raw_bpm)
                and abs(e.raw_bpm - clip["bpm"]) <= TOL_BPM and _chroma(e) >= MIN_CHROMA
                and e.p_reliable >= P_FACTOR * threshold):
            out.append(Estimate(e.t, e.raw_bpm, float(e.raw_bpm), clip["ci"], e.p_reliable, True,
                                "Measuring (agrees with the whole clip)", e.features,
                                e.waveform, e.freqs, e.power))
        else:
            out.append(e)
    return out


def analyze_file(path: str, cfg: EngineConfig, quality, max_sec: float = 60.0,
                 progress=None, preview_fracs=(0.3, 0.7)) -> dict:
    """Two-pass analysis of a video file. ``progress(frac, text)`` is optional."""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    fps = fps if 5 <= fps <= 120 else 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    total = int(min(total, max_sec * fps)) if total > 0 else int(max_sec * fps)

    # ---- pass 1: detect the face in every frame (on the enhanced image)
    enhancer, tracker = FaceEnhancer(), FaceTracker()
    dets, last, n = [], None, 0
    while n < total:
        ok, frame = cap.read()
        if not ok:
            break
        frame = _resize(frame)
        per = enhancer.enhance(frame, last)
        gray = cv2.cvtColor(per, cv2.COLOR_BGR2GRAY)
        det = tracker.detect(gray)
        if det is None and n % 15 == 0:
            det = tracker.detect(gray, full_res=True)
        if det is not None:
            last = tuple(int(v) for v in det)
        dets.append(det if det is not None else [np.nan] * 4)
        n += 1
        if progress and n % 15 == 0:
            progress(0.5 * n / max(total, 1), f"Pass 1/2: finding the face... {n}/{total}")
    cap.release()
    if n == 0:
        return {"ests": [], "clip": None, "previews": [], "frames": 0, "fps": fps, "face_frac": 0.0}
    raw = np.array(dets, float)
    boxes, motion = smooth_boxes(raw, fps)
    face_frac = float(np.mean(~np.isnan(raw[:, 0])))

    # ---- pass 2: measure skin colour inside the stabilised box
    eng = RPPGEngine(cfg, quality)
    cap = cv2.VideoCapture(path)
    ests, previews = [], []
    preview_at = {int(n * f) for f in preview_fracs}
    for i in range(n):
        ok, frame = cap.read()
        if not ok:
            break
        frame = _resize(frame)
        b = None if np.isnan(boxes[i, 0]) else tuple(int(v) for v in boxes[i])
        per = eng.enhancer.enhance(frame, b)
        sample = extract_rois(frame, per, b, cfg.mask_mode, cfg.signal_source, eng.skin) if b else None
        est = eng.push_sample(i / fps, sample, float(motion[i]))
        if est is not None:
            ests.append(est)
        if i in preview_at:
            previews.append((frame, per, b, sample))
        if progress and i % 15 == 0:
            progress(0.5 + 0.5 * i / max(n, 1), f"Pass 2/2: measuring the pulse... {i}/{n}")
    cap.release()
    clip = clip_summary(ests, cfg.gate_threshold)
    ests = apply_clip_decision(ests, clip, cfg.gate_threshold)
    return {"ests": ests, "clip": clip, "previews": previews, "frames": n, "fps": fps, "face_frac": face_frac}

