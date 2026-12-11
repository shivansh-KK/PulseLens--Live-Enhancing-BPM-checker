"""End-to-end rPPG engine: frames in, gated heart-rate estimates out."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from rppg import signal_processing as sp
from rppg.face import FaceEnhancer, FaceTracker, RoiSample, SkinWeights, extract_rois
from rppg.quality import FEATURES

SIGNAL_ROIS = ("forehead", "left_cheek", "right_cheek", "face")


@dataclass
class EngineConfig:
    enhance: bool = True  # perception-path enhancement on/off
    mask_mode: str = "adaptive"  # adaptive | fixed | none
    signal_source: str = "raw"  # raw (signal-safe) | enhanced (naive)
    method: str = "Fusion"  # Fusion | POS | CHROM | GREEN
    window_sec: float = 10.0
    min_window_sec: float = 6.0
    update_every: float = 0.5
    fs: float = 30.0
    use_gate: bool = True
    gate_threshold: float = 0.5
    fusion_methods: tuple = ("POS", "CHROM", "GREEN")
    skin_alpha: float = 0.08
    enhance_adapt: float = 0.03  # slow, dead-banded enhancement (see FaceEnhancer)
    hold_sec: float = 6.0  # keep a confirmed reading through short dips in quality
    # Offline video mode: weight *every* candidate (not only GREEN) by its
    # blood-colour signature. Off for the live webcam (unchanged behaviour).
    chroma_weight_all: bool = False


@dataclass
class Estimate:
    t: float
    raw_bpm: float  # un-gated spectral peak (never shown to users directly)
    bpm: float | None  # value safe to display (None => abstain)
    ci: float | None  # +/- 95 % interval of the displayed value
    p_reliable: float
    accepted: bool
    reason: str
    features: dict = field(default_factory=dict)
    waveform: np.ndarray | None = field(default=None, repr=False)
    freqs: np.ndarray | None = field(default=None, repr=False)
    power: np.ndarray | None = field(default=None, repr=False)


class RPPGEngine:
    def __init__(self, cfg: EngineConfig | None = None, quality_model=None):
        self.cfg = cfg or EngineConfig()
        self.quality = quality_model
        self.enhancer = FaceEnhancer(adapt=self.cfg.enhance_adapt)
        self.tracker = FaceTracker()
        self.skin = SkinWeights(self.cfg.skin_alpha)
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self):
        self.buf: deque = deque()
        self.last_est_t = -1e9
        self.kx: float | None = None
        self.kP = 0.0
        self.k_t = 0.0
        self.last_accept_t = -1e9
        self.outliers = 0
        self.recent_accepts: deque = deque(maxlen=3)
        self.locked = False  # a reading has been confirmed (2 of 3 windows) since the last loss
        self.latest: Estimate | None = None
        self.history: list[Estimate] = []
        self.ab = {"raw": [0, 0], "enhanced": [0, 0]}
        self.frame_i = 0
        self.enhancer.reset()
        self.tracker.reset()
        self.skin.reset()

    # ----------------------------------------------------------------- frames
    def process_frame(self, frame_bgr: np.ndarray, t: float):
        """Full pipeline for one camera frame. Returns (box, sample, perceived, estimate|None)."""
        self.frame_i += 1
        box_prev = self.tracker.box
        ref = None if box_prev is None else tuple(int(v) for v in box_prev)
        perceived = self.enhancer.enhance(frame_bgr, ref) if self.cfg.enhance else frame_bgr
        gray = cv2.cvtColor(perceived, cv2.COLOR_BGR2GRAY)
        box = self.tracker.update(gray)

        if self.frame_i % 15 == 0:  # live A/B: does enhancement help the detector?
            raw_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            enh = perceived if self.cfg.enhance else self.enhancer.enhance(frame_bgr, ref)
            self.ab["raw"][0] += self.tracker.detect(raw_gray) is not None
            self.ab["enhanced"][0] += self.tracker.detect(cv2.cvtColor(enh, cv2.COLOR_BGR2GRAY)) is not None
            self.ab["raw"][1] += 1
            self.ab["enhanced"][1] += 1

        sample = None
        if box is not None:
            if self.tracker.motion > 0.35:
                self.skin.reset()  # face re-acquired elsewhere: old map is stale
            sample = extract_rois(frame_bgr, perceived, box, self.cfg.mask_mode,
                                  self.cfg.signal_source, self.skin)
        est = self.push_sample(t, sample, self.tracker.motion if box is not None else 0.0)
        return box, sample, perceived, est

    def push_sample(self, t: float, sample: RoiSample | None, motion: float = 0.0):
        """Add one per-frame measurement (also used directly by the evaluation)."""
        self.buf.append((t, sample, motion))
        while self.buf and t - self.buf[0][0] > self.cfg.window_sec:
            self.buf.popleft()
        if t - self.last_est_t >= self.cfg.update_every:
            self.last_est_t = t
            self.latest = self.estimate(t)
            self.history.append(self.latest)
            if len(self.history) > 600:
                self.history = self.history[-600:]
            return self.latest
        return None

    # ------------------------------------------------------------- estimation
    def _abstain(self, t, reason, raw=float("nan"), p=0.0, feats=None, **kw):
        self.recent_accepts.append(False)
        bpm, ci = self._display(t, raw, p)
        if bpm is not None and t - self.last_accept_t > 2.5:
            reason = f"Holding last reading - {reason[0].lower()}{reason[1:]}"
        return Estimate(t, raw, bpm, ci, p, False, reason, feats or {}, **kw)

    def _display(self, t, raw=float("nan"), p=0.0):
        """A number is shown only while the signal is *consistently* trusted:
        at least 2 of the last 3 windows accepted, the latest within 2.5 s.
        A single lucky window (e.g. on noise) is never enough.

        A *firmly* confirmed reading (3 of 3 windows trusted) is held through
        short dips in quality - a blink, a small head turn, the camera
        re-adjusting exposure - but only while the current window still points at
        the same rate (within 4 BPM) with at least half the required quality, and
        for at most ``hold_sec`` after the last trusted window. If the signal
        wanders off (noise, a different rhythm), the number disappears at once.
        No new value is ever shown without trusted windows."""
        if self.kx is None:
            return None, None
        since = t - self.last_accept_t
        ci = float(1.96 * np.sqrt(self.kP) + 0.5)
        if since <= 2.5 and sum(self.recent_accepts) >= 2:
            if sum(self.recent_accepts) == 3:
                self.locked = True
            return float(self.kx), ci
        if (self.locked and since <= self.cfg.hold_sec and np.isfinite(raw)
                and abs(raw - self.kx) <= 4.0 and p >= 0.5 * self.cfg.gate_threshold):
            return float(self.kx), ci + 1.0 * max(since - 2.5, 0.0)
        self.locked = False
        return None, None

    def estimate(self, t: float) -> Estimate:
        cfg = self.cfg
        items = list(self.buf)
        if not items:
            return self._abstain(t, "Waiting for camera")
        span = items[-1][0] - items[0][0]
        face_items = [(ti, s, m) for ti, s, m in items if s is not None and "face" in s.means]
        face_frac = len(face_items) / len(items)
        if len(face_items) < 10 or face_frac < 0.5:
            return self._abstain(t, "No face detected - look at the camera")
        if span < cfg.min_window_sec:
            return self._abstain(t, f"Collecting signal ({span:.0f}/{cfg.min_window_sec:.0f} s)")

        candidates, cand_w, by_roi, rgb_by_roi = [], [], {}, {}
        selected = None
        for roi in SIGNAL_ROIS:
            rows = [(ti, s.means[roi]) for ti, s, _ in face_items if roi in s.means]
            if len(rows) < 0.8 * len(face_items):
                continue
            tt = np.array([r[0] for r in rows])
            xx = np.array([r[1] for r in rows])
            _, xu = sp.resample_uniform(tt, xx, cfg.fs)
            if len(xu) < cfg.fs * 4:
                continue
            # GREEN is kept as a fusion candidate: it is the most robust choice when
            # red/blue are near the noise floor (dark skin in dim light), and SNR
            # weighting suppresses it when lighting changes corrupt it.
            rgb_by_roi[roi] = xu
            for mname in cfg.fusion_methods:
                sig = sp.METHODS[mname](xu, cfg.fs)
                e = sp.estimate_hr(sig, cfg.fs)
                w = 1.0
                if cfg.chroma_weight_all:  # offline video: every candidate must look like blood
                    w = float(np.clip((sp.pulse_chroma_score(xu, cfg.fs, e.bpm / 60) - 0.05) / 0.15, 0, 1))
                elif mname == "GREEN":  # intensity-only method: demand a pulse colour signature
                    w = float(np.clip(sp.pulse_chroma_score(xu, cfg.fs, e.bpm / 60) / 0.2, 0, 1))
                candidates.append(e)
                cand_w.append(w)
                by_roi[(roi, mname)] = (sig, e)
            if roi == "face" and cfg.method in ("POS", "CHROM", "GREEN"):
                sig = sp.METHODS[cfg.method](xu, cfg.fs)
                selected = (sig, sp.estimate_hr(sig, cfg.fs))
        if not candidates:
            return self._abstain(t, "Skin not visible - check lighting")

        if cfg.method == "Fusion" or selected is None:
            est = sp.fuse_spectra(candidates, cand_w)
        else:
            est = selected[1]
        cand_bpm = np.array([c.bpm for c, w in zip(candidates, cand_w) if np.isfinite(c.bpm) and w > 0])
        agreement = float(np.clip(np.median(np.abs(cand_bpm - est.bpm)) if len(cand_bpm) else 60, 0, 60))

        samples = [s for _, s, _ in face_items]
        feats = {
            "snr_db": est.snr_db,
            "log_peak_ratio": float(np.log(max(est.peak_ratio, 1e-3))),
            "agreement": agreement,
            "motion": float(np.mean([m for _, _, m in face_items])),
            "brightness": float(np.mean([s.brightness for s in samples])),
            "face_frac": face_frac,
            "clipped": float(np.mean([s.clipped for s in samples])),
            "pulse_chroma": float(np.median([sp.pulse_chroma_score(x, cfg.fs, est.bpm / 60)
                                             for x in rgb_by_roi.values()])),
        }
        if self.quality is not None:
            p = float(self.quality.predict_proba([[feats[k] for k in FEATURES]])[0])
        else:
            p = float(1 / (1 + np.exp(-(est.snr_db + 3) / 2)))

        best_key = max(by_roi, key=lambda k: by_roi[k][1].snr_db)
        wave = by_roi[best_key][0][-int(8 * cfg.fs):]
        wave = wave / (np.abs(wave).max() + 1e-9)
        extras = dict(waveform=wave, freqs=est.freqs, power=est.power)

        if cfg.use_gate and p < cfg.gate_threshold:
            if feats["motion"] > 0.025:  # real head movement (optical flow), not detector jitter
                reason = "Hold still - too much head movement"
            elif feats["brightness"] < 0.12:
                reason = "Too dark - add light in front of you"
            elif feats["clipped"] > 0.25:
                reason = "Over-exposed - reduce direct light"
            else:
                reason = "Low signal quality - keep still, face the light"
            return self._abstain(t, reason, est.bpm, p, feats, **extras)

        self._kalman(t, est.bpm, p)
        self.recent_accepts.append(True)
        bpm, ci = self._display(t)
        if bpm is None:  # accepted, but not yet consistently: keep quiet for now
            return Estimate(t, est.bpm, None, None, p, False, "Locking on to pulse...", feats, **extras)
        return Estimate(t, est.bpm, bpm, ci, p, True, "Measuring", feats, **extras)

    def _kalman(self, t, z, p):
        r = 4.0 + 120.0 * (1.0 - p) ** 2
        if self.kx is None or t - self.last_accept_t > 8.0:
            self.kx, self.kP, self.outliers = z, r, 0
        else:
            self.kP += 1.5 * (t - self.k_t)
            if abs(z - self.kx) > 3 * np.sqrt(self.kP + r) + 8 and self.outliers < 3:
                self.outliers += 1  # probably a harmonic / noise peak: skip
                self.k_t = t
                return
            if self.outliers >= 3:  # sustained change: re-lock
                self.kx, self.kP = z, r
            else:
                k = self.kP / (self.kP + r)
                self.kx += k * (z - self.kx)
                self.kP *= 1 - k
            self.outliers = 0
        self.k_t = t
        self.last_accept_t = t
