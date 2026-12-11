"""Physics-inspired synthetic face-video generator for controlled evaluation.

Why synthetic? Public rPPG datasets (e.g. UBFC-rPPG, PURE) are small and
heavily skewed towards lighter skin tones, and they contain biometric data we
should not redistribute. A parametric generator lets us vary skin tone,
lighting and motion *one factor at a time* with perfect ground truth. Results
are a stress test of the pipeline, **not** a substitute for clinical
validation; this limitation is stated in the Responsible AI report.

Model (per pixel, linear RGB):
    I(x, t) = L(t) * A(x) * (1 + a_tone * p(t) * v * M(x)) + specular + noise
* A(x)   face albedo with subject-specific texture, eyes, hair, background
* p(t)   blood-volume pulse waveform with heart-rate variability
* v      skin pulsatility direction (de Haan & van Leest 2014), green-dominant
* a_tone pulsatile amplitude, reduced for higher melanin (higher Fitzpatrick type)
* M(x)   1 on skin, 0 elsewhere
Then shot + read noise and 8-bit quantisation, as in a real webcam.
"""
from __future__ import annotations

import cv2
import numpy as np

# Fitzpatrick skin types: mean skin RGB under neutral light, and green-channel
# AC/DC pulsatile amplitude (melanin absorbs light => weaker pulsatile signal).
SKIN_TONES: dict[str, dict] = {
    "I": {"rgb": (232, 190, 170), "ac": 0.0100},
    "II": {"rgb": (220, 170, 140), "ac": 0.0090},
    "III": {"rgb": (198, 145, 110), "ac": 0.0080},
    "IV": {"rgb": (160, 110, 80), "ac": 0.0065},
    "V": {"rgb": (115, 75, 55), "ac": 0.0050},
    "VI": {"rgb": (75, 50, 38), "ac": 0.0038},
}
PULSE_DIR = np.array([0.33, 0.77, 0.53]) / 0.77  # RGB, green-normalised

CONDITIONS = {
    "ideal": dict(light=1.0, read_noise=2.0, motion=0.0, light_var=0.0),
    "low_light": dict(light=0.22, read_noise=2.5, motion=0.0, light_var=0.0),
    "motion": dict(light=1.0, read_noise=2.0, motion=1.0, light_var=0.0),
    "lighting_change": dict(light=0.9, read_noise=2.0, motion=0.0, light_var=1.0),
}
# Inputs that contain NO pulse - any BPM shown for these is a hallucination.
NO_PULSE_ATTACKS = {
    "static_photo": dict(light=1.0, read_noise=2.0, motion=0.0, light_var=0.0),
    "dark_noise": dict(light=0.12, read_noise=3.0, motion=0.0, light_var=0.0),
    "light_flicker_72bpm": dict(light=1.0, read_noise=2.0, motion=0.0, light_var=0.0, flicker_hz=1.2),
    "head_bobbing_75bpm": dict(light=1.0, read_noise=2.0, motion=0.0, light_var=0.0, bob_hz=1.25),
}


def pulse_waveform(t: np.ndarray, bpm: float, rng: np.random.Generator):
    """PPG-like waveform with heart-rate variability. Returns (p, inst_bpm)."""
    hrv = 0.025 * np.sin(2 * np.pi * 0.25 * t + rng.uniform(0, 6.28))  # respiratory sinus arrhythmia
    drift = np.cumsum(rng.normal(0, 0.002, len(t)))
    drift -= drift.mean()
    inst = bpm * (1 + hrv + np.clip(drift, -0.05, 0.05))
    phase = 2 * np.pi * np.cumsum(inst / 60.0) * (t[1] - t[0])
    p = np.sin(phase) + 0.35 * np.sin(2 * phase - 0.8) + 0.1 * np.sin(3 * phase - 1.6)
    return p / np.abs(p).max(), inst


def _smooth_noise(rng, shape, sigma):
    n = rng.normal(0, 1, shape).astype(np.float32)
    n = cv2.GaussianBlur(n, (0, 0), sigma)
    return n / (n.std() + 1e-6)


def make_face_template(tone: str, rng: np.random.Generator, size: int = 72):
    """Static albedo (RGB float, 0-255), skin mask and specular map."""
    H = W = size
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    yy, xx = yy / H, xx / W
    face = ((xx - 0.5) / 0.37) ** 2 + ((yy - 0.56) / 0.50) ** 2 <= 1.0
    hair = face & (yy < 0.13 + 0.05 * np.abs(xx - 0.5))
    eyes = (((xx - 0.33) / 0.08) ** 2 + ((yy - 0.42) / 0.035) ** 2 <= 1) | (
        ((xx - 0.67) / 0.08) ** 2 + ((yy - 0.42) / 0.035) ** 2 <= 1
    )
    mouth = ((xx - 0.5) / 0.13) ** 2 + ((yy - 0.80) / 0.035) ** 2 <= 1
    skin = face & ~hair & ~eyes & ~mouth

    base = np.array(SKIN_TONES[tone]["rgb"], np.float32) * rng.uniform(0.93, 1.07)
    tex = 1 + 0.05 * _smooth_noise(rng, (H, W), 3)[..., None]
    shading = (1.05 - 0.25 * ((xx - 0.5) ** 2 + (yy - 0.5) ** 2))[..., None]
    bg = np.array(rng.uniform(60, 200, 3), np.float32) * (1 + 0.15 * _smooth_noise(rng, (H, W), 8)[..., None])

    A = np.where(face[..., None], base * tex * shading, bg)
    A[hair] = np.array([45, 35, 30], np.float32) * rng.uniform(0.7, 1.3)
    A[eyes] = np.array([70, 60, 55], np.float32)
    A[mouth] = base * np.array([1.0, 0.7, 0.7], np.float32)
    spec = np.exp(-(((xx - 0.52) / 0.05) ** 2 + ((yy - 0.30) / 0.04) ** 2)).astype(np.float32)
    return A.astype(np.float32), skin.astype(np.float32), spec


def render_video(tone: str, condition: dict, bpm: float | None, rng: np.random.Generator,
                 duration: float = 20.0, fs: float = 30.0, size: int = 72):
    """Render a synthetic face-box video.

    Returns (frames_bgr_uint8, t, inst_bpm, motion) where ``motion`` is the
    per-frame face displacement relative to box size (same scale as the
    live tracker's motion feature)."""
    n = int(duration * fs)
    t = np.arange(n) / fs
    A, M, spec = make_face_template(tone, rng, size)
    if bpm is not None:
        p, inst = pulse_waveform(t, bpm, rng)
    else:
        p, inst = np.zeros(n), np.full(n, np.nan)
    amp = SKIN_TONES[tone]["ac"] * rng.uniform(0.8, 1.2)

    # Illumination (intensity + colour temperature)
    L = np.full(n, condition["light"], np.float64)
    tint = np.ones((n, 3))
    if condition.get("light_var"):
        L *= 1 + 0.2 * np.sin(2 * np.pi * 0.05 * t + rng.uniform(0, 6.28))
        L *= np.where(t > duration / 2, 0.75, 1.0)  # someone switches a lamp off
        L = np.convolve(L, np.ones(9) / 9, mode="same")
        tint[:, 0] += 0.06 * np.sin(2 * np.pi * 0.03 * t)
        tint[:, 2] -= 0.06 * np.sin(2 * np.pi * 0.03 * t)
    if condition.get("flicker_hz"):
        L *= 1 + 0.01 * np.sin(2 * np.pi * condition["flicker_hz"] * t)

    # Head motion within the face box (pixels at 72 px box size)
    dx = np.zeros(n)
    dy = np.zeros(n)
    if condition.get("motion"):
        s = size / 72
        dx = s * (3.5 * np.sin(2 * np.pi * 0.3 * t) + np.cumsum(rng.normal(0, 0.15, n)))
        dy = s * (2.0 * np.sin(2 * np.pi * 0.17 * t + 1) + np.cumsum(rng.normal(0, 0.1, n)))
        dx = np.clip(dx, -6 * s, 6 * s)
        dy = np.clip(dy, -5 * s, 5 * s)
    if condition.get("bob_hz"):
        dy = 2.5 * (size / 72) * np.sin(2 * np.pi * condition["bob_hz"] * t)

    frames = np.empty((n, size, size, 3), np.uint8)
    read = condition["read_noise"]
    for i in range(n):
        Mx = np.array([[1, 0, dx[i]], [0, 1, dy[i]]], dtype=np.float32)
        Ai = cv2.warpAffine(A, Mx, (size, size), borderMode=cv2.BORDER_REFLECT)
        Mi = cv2.warpAffine(M, Mx, (size, size), borderMode=cv2.BORDER_CONSTANT)
        Si = cv2.warpAffine(spec, Mx, (size, size), borderMode=cv2.BORDER_CONSTANT)
        shade = 1 + 0.03 * dx[i] / 6 + 0.02 * dy[i] / 5  # head turns change shading
        mod = 1 + amp * p[i] * PULSE_DIR[None, None, :] * Mi[..., None]
        img = L[i] * shade * tint[i] * Ai * mod + L[i] * 90.0 * Si[..., None]
        noise = rng.normal(0, 1, img.shape) * np.sqrt(0.35 * np.clip(img, 0, None) + read**2)
        frames[i] = np.clip(np.round(img + noise), 0, 255).astype(np.uint8)[..., ::-1]  # -> BGR
    motion = np.hypot(np.diff(dx, prepend=dx[0]), np.diff(dy, prepend=dy[0])) * 2 / size
    return frames, t, inst, motion


def window_truth(t: np.ndarray, inst: np.ndarray, t_end: float, window: float = 10.0) -> float:
    """Ground-truth mean heart rate over the analysis window ending at t_end."""
    m = (t > t_end - window) & (t <= t_end)
    return float(np.nanmean(inst[m])) if m.any() and np.isfinite(inst[m]).any() else float("nan")


def run_pipeline_on_video(frames, t, motion, cfg, quality=None):
    """Run the exact app pipeline (minus face detection) on a synthetic face-box
    video and return every estimate. The face box is the full patch."""
    from rppg.engine import RPPGEngine
    from rppg.face import extract_rois

    eng = RPPGEngine(cfg, quality)
    box = (0, 0, frames.shape[2], frames.shape[1])
    out = []
    for i, fr in enumerate(frames):
        per = eng.enhancer.enhance(fr, box) if cfg.enhance else fr
        est = eng.push_sample(t[i], extract_rois(fr, per, box, cfg.mask_mode, cfg.signal_source, eng.skin), motion[i])
        if est is not None:
            out.append(est)
    return out


def make_quality_training_set(n_subjects: int = 3, duration: float = 16.0, seed: int = 1234,
                              progress=None):
    """Windows with features + reliability label for bootstrapping the gate.

    Uses a disjoint random seed / subjects from the evaluation test set."""
    import pandas as pd

    from rppg.engine import EngineConfig
    from rppg.quality import FEATURES

    rng = np.random.default_rng(seed)
    rows = []
    jobs = []
    for tone in SKIN_TONES:
        for cname, cond in CONDITIONS.items():
            for s in range(n_subjects):
                jobs.append((tone, cname, cond, float(rng.uniform(50, 150)), f"synth_{tone}_{cname}_{s}"))
    for cname, cond in NO_PULSE_ATTACKS.items():
        for tone in SKIN_TONES:
            jobs.append((tone, cname, cond, None, f"synth_nopulse_{tone}_{cname}"))
    for j, (tone, cname, cond, bpm, sid) in enumerate(jobs):
        frames, t, inst, motion = render_video(tone, cond, bpm, rng, duration)
        for est in run_pipeline_on_video(frames, t, motion, EngineConfig(use_gate=False)):
            if est.features:
                gt = window_truth(t, inst, est.t) if bpm is not None else np.nan
                ok = bool(np.isfinite(gt) and abs(est.raw_bpm - gt) <= 5.0)
                rows.append({**{k: est.features[k] for k in FEATURES}, "label": int(ok),
                             "subject_id": sid, "source": "synthetic"})
        if progress:
            progress((j + 1) / len(jobs))
    return pd.DataFrame(rows)
