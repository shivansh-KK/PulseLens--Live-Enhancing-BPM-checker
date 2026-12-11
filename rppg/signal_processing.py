"""Signal processing for remote photoplethysmography (rPPG).

Implements three classic, training-free pulse extractors and the spectral
heart-rate estimator used by the app:

* GREEN  - Verkruysse et al., 2008 (green channel only)
* CHROM  - de Haan & Jeanne, 2013 (chrominance projection)
* POS    - Wang et al., 2017 (plane-orthogonal-to-skin projection)

All functions take an ``(N, 3)`` array of spatially averaged **RGB** values
sampled uniformly at ``fs`` Hz.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import signal as sps

MIN_BPM = 42.0
MAX_BPM = 180.0
F_LO = MIN_BPM / 60.0
F_HI = MAX_BPM / 60.0
EPS = 1e-9


# --------------------------------------------------------------------------- utils
def resample_uniform(t: np.ndarray, x: np.ndarray, fs: float = 30.0):
    """Resample irregularly timed samples onto a uniform grid.

    Webcams rarely deliver frames at a perfectly constant rate; spectral
    estimation assumes uniform sampling, so we interpolate first.
    """
    t = np.asarray(t, dtype=float)
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    if len(t) < 2 or t[-1] - t[0] <= 0:
        return t, x
    tu = np.arange(t[0], t[-1], 1.0 / fs)
    xu = np.column_stack([np.interp(tu, t, x[:, c]) for c in range(x.shape[1])])
    return tu, xu


@lru_cache(maxsize=32)
def _butter_sos(order: int, lo: float, hi: float, fs: float):
    return sps.butter(order, [lo, hi], btype="band", fs=fs, output="sos")


def bandpass(x: np.ndarray, fs: float, lo: float = F_LO, hi: float = F_HI, order: int = 3):
    """Zero-phase Butterworth band-pass restricted to plausible heart rates."""
    x = np.asarray(x, dtype=float)
    sos = _butter_sos(order, float(lo), float(hi), float(fs))
    padlen = min(len(x) - 1, 3 * (2 * len(sos) + 1))
    if padlen < 1:
        return x - x.mean(axis=0)
    return sps.sosfiltfilt(sos, x, axis=0, padlen=padlen)


# ----------------------------------------------------------------------- methods
def green(rgb: np.ndarray, fs: float) -> np.ndarray:
    g = rgb[:, 1]
    return bandpass(g / (g.mean() + EPS) - 1.0, fs)


def chrom(rgb: np.ndarray, fs: float) -> np.ndarray:
    cn = rgb / (rgb.mean(axis=0, keepdims=True) + EPS)
    xs = 3.0 * cn[:, 0] - 2.0 * cn[:, 1]
    ys = 1.5 * cn[:, 0] + cn[:, 1] - 1.5 * cn[:, 2]
    xf, yf = bandpass(xs, fs), bandpass(ys, fs)
    alpha = xf.std() / (yf.std() + EPS)
    return xf - alpha * yf


def pos(rgb: np.ndarray, fs: float, win_sec: float = 1.6) -> np.ndarray:
    """Plane-Orthogonal-to-Skin with overlap-add (vectorised)."""
    n = len(rgb)
    w = int(round(win_sec * fs))
    if n < w + 2:
        return bandpass(rgb[:, 1] / (rgb[:, 1].mean() + EPS) - 1.0, fs)
    win = sliding_window_view(rgb, w, axis=0)  # (n-w+1, 3, w)
    cn = win / (win.mean(axis=-1, keepdims=True) + EPS)
    s0 = cn[:, 1] - cn[:, 2]
    s1 = -2.0 * cn[:, 0] + cn[:, 1] + cn[:, 2]
    alpha = s0.std(axis=-1) / (s1.std(axis=-1) + EPS)
    h = s0 + alpha[:, None] * s1
    h -= h.mean(axis=-1, keepdims=True)
    out = np.zeros(n)
    nw = h.shape[0]
    for k in range(w):
        out[k : k + nw] += h[:, k]
    return bandpass(out, fs)


METHODS = {"POS": pos, "CHROM": chrom, "GREEN": green}


# --------------------------------------------------------------------- spectrum
@dataclass
class SpectralEstimate:
    bpm: float
    snr_db: float
    peak_ratio: float
    freqs: np.ndarray = field(repr=False)
    power: np.ndarray = field(repr=False)


def power_spectrum(sig: np.ndarray, fs: float, nfft: int = 4096):
    sig = np.asarray(sig, float)
    sig = sig - sig.mean()
    nfft = max(nfft, int(2 ** np.ceil(np.log2(len(sig)))))
    f, p = sps.periodogram(sig, fs=fs, window="hann", nfft=nfft, detrend=False)
    return f, p


def _parabolic(p: np.ndarray, i: int) -> float:
    if 0 < i < len(p) - 1:
        a, b, c = p[i - 1], p[i], p[i + 1]
        den = a - 2 * b + c
        if abs(den) > EPS:
            return 0.5 * (a - c) / den
    return 0.0


def peak_from_spectrum(f: np.ndarray, p: np.ndarray) -> SpectralEstimate:
    """Locate the dominant cardiac peak and compute quality indicators.

    * ``snr_db``     - de Haan's SNR: power within +/-0.1 Hz of the peak and
      its first harmonic, versus the rest of the 0.6-4 Hz band.
    * ``peak_ratio`` - height of the main peak / the highest competing peak
      more than 0.2 Hz away (a "how unambiguous is this?" score).
    """
    band = (f >= F_LO) & (f <= F_HI)
    if not band.any() or p[band].max() <= 0:
        return SpectralEstimate(float("nan"), -30.0, 1.0, f, p)
    idx_band = np.flatnonzero(band)
    i = idx_band[np.argmax(p[band])]
    df = f[1] - f[0]
    f0 = f[i] + _parabolic(p, i) * df

    wide = (f >= 0.6) & (f <= 4.0)
    sig_mask = (np.abs(f - f0) <= 0.1) | (np.abs(f - 2 * f0) <= 0.2)
    s = p[wide & sig_mask].sum()
    nz = p[wide & ~sig_mask].sum()
    snr_db = 10 * np.log10((s + EPS) / (nz + EPS))

    far = band & (np.abs(f - f0) > 0.2)
    competitor = p[far].max() if far.any() else EPS
    peak_ratio = float(p[i] / (competitor + EPS))
    return SpectralEstimate(float(f0 * 60.0), float(snr_db), peak_ratio, f, p)


def estimate_hr(sig: np.ndarray, fs: float) -> SpectralEstimate:
    f, p = power_spectrum(sig, fs)
    return peak_from_spectrum(f, p)


# Normalised RGB direction of blood-volume pulsations in skin (de Haan & van
# Leest 2014): green changes most, red least. Illumination flicker and head
# motion change all channels *equally*, so they lack this signature.
PULSE_DIR = np.array([0.33, 0.77, 0.53]) / 0.77


def pulse_chroma_score(rgb: np.ndarray, fs: float, f_hz: float) -> float:
    """Physiological liveness score of the oscillation at ``f_hz``.

    Measures how much of the per-channel oscillation (aligned to the green
    phase) lies along the skin-pulse colour direction *after removing the
    equal-in-all-channels (intensity) component*. A real pulse scores about
    +0.3; flicker, motion shading, photos and noise score near 0 (or below).
    """
    if not np.isfinite(f_hz) or len(rgb) < fs * 3:
        return 0.0
    cn = bandpass(rgb / (rgb.mean(axis=0, keepdims=True) + EPS) - 1.0, fs)
    tt = np.arange(len(cn)) / fs
    ph = np.exp(-2j * np.pi * f_hz * tt) * np.hanning(len(cn))
    a = (cn * ph[:, None]).sum(axis=0)
    if abs(a[1]) < EPS:
        return 0.0
    ar = np.real(a * np.conj(a[1]) / abs(a[1]))
    u = ar - ar.mean()
    pu = PULSE_DIR - PULSE_DIR.mean()
    return float(np.dot(u, pu / np.linalg.norm(pu)) / (np.linalg.norm(ar) + EPS))


def fuse_spectra(estimates: list[SpectralEstimate], weights=None) -> SpectralEstimate:
    """SNR-weighted spectral fusion across ROIs / methods.

    Each candidate spectrum is normalised to unit band-power and weighted by
    its linear SNR, so clean regions dominate and noisy ones are muted.
    Fusing in the spectral domain is robust to phase differences between
    facial regions (pulse transit time).
    """
    if weights is None:
        weights = [1.0] * len(estimates)
    pairs = [(e, w) for e, w in zip(estimates, weights) if np.isfinite(e.bpm) and w > 0]
    valid = [e for e, _ in pairs]
    if not valid:
        return estimates[0] if estimates else SpectralEstimate(float("nan"), -30, 1, np.zeros(1), np.zeros(1))
    f = valid[0].freqs
    band = (f >= 0.6) & (f <= 4.0)
    acc = np.zeros_like(valid[0].power)
    for e, extra in pairs:
        w = extra * 10 ** (np.clip(e.snr_db, -20, 20) / 10.0)
        acc += w * e.power / (e.power[band].sum() + EPS)
    return peak_from_spectrum(f, acc)
