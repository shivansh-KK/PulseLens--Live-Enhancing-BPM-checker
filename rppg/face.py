"""Face tracking, face enhancement and skin-ROI extraction.

Design principle - *signal-safe enhancement*
--------------------------------------------
rPPG measures colour changes of roughly 0.1-1 % of pixel intensity. Generic
"beautifying" enhancement (CLAHE, gamma, sharpening, denoising) is nonlinear
and spatially adaptive, so it can distort or erase exactly that signal.
We therefore split the pipeline in two:

* **Perception path** (enhanced image): auto white-balance, auto-gamma,
  low-light denoising and CLAHE make the face *visible* to the detector and
  to the skin segmenter, even in dim or colour-cast lighting, for any skin
  tone.
* **Signal path** (raw pixels): pulse colour values are averaged from the
  *original* pixels, but only over the skin pixels the enhanced image
  selected, with saturated / under-exposed / specular pixels rejected.

The evaluation script quantifies this choice (ablation "naive enhancement").
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# Regions of interest, as fractions of the face box (x0, y0, x1, y1).
ROI_LAYOUT: dict[str, tuple[float, float, float, float]] = {
    "forehead": (0.30, 0.10, 0.70, 0.24),
    "left_cheek": (0.16, 0.50, 0.38, 0.72),
    "right_cheek": (0.62, 0.50, 0.84, 0.72),
    "face": (0.15, 0.08, 0.85, 0.92),
}
ROI_COLORS_BGR = {
    "forehead": (80, 200, 255),
    "left_cheek": (120, 230, 120),
    "right_cheek": (120, 230, 120),
    "face": (255, 170, 60),
}


# ------------------------------------------------------------------ enhancement
class FaceEnhancer:
    """Perception-path enhancement (white balance, gamma, denoise, CLAHE)."""

    def __init__(self, target_luma: float = 0.47, clahe_clip: float = 2.0, adapt: float = 0.15):
        self.target = target_luma
        # How fast brightness / white balance follow the scene. The live camera
        # uses a slow rate: the skin map is computed on the enhanced image, so a
        # fast-changing enhancement would leak into which pixels are measured.
        self.adapt = adapt
        self.fresh = True
        self.clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8))
        self.wb = np.ones(3, np.float32)
        self.gamma = 1.0
        self.last_luma = 0.5

    def reset(self) -> None:
        self.wb[:] = 1.0
        self.gamma = 1.0
        self.fresh = True

    def enhance(self, bgr: np.ndarray, ref_box=None) -> np.ndarray:
        region = bgr
        if ref_box is not None:
            x, y, w, h = ref_box
            crop = bgr[max(y, 0) : y + h, max(x, 0) : x + w]
            if crop.size > 0:
                region = crop
        means = np.array(cv2.mean(region)[:3], np.float32) + 1.0
        # Gray-world white balance (clamped so it never invents colour).
        wb_target = np.clip(means.mean() / means, 0.6, 1.8)
        a = 1.0 if self.fresh else self.adapt  # first frame: jump straight to the target
        # dead band: ignore tiny changes (sensor noise, small head movements)
        if self.fresh or np.abs(wb_target / self.wb - 1).max() > 0.02:
            self.wb = (1 - a) * self.wb + a * wb_target
        luma = float(np.clip((means * self.wb).mean() / 255.0, 0.01, 0.99))
        self.last_luma = luma
        gamma_target = float(np.clip(np.log(self.target) / np.log(luma), 0.35, 1.6))
        if self.fresh or abs(gamma_target - self.gamma) > 0.02:
            self.gamma = (1 - a) * self.gamma + a * gamma_target
        self.fresh = False

        # White balance + gamma fused into one per-channel lookup table (fast).
        v = np.arange(256, dtype=np.float32)[:, None] / 255.0
        lut = (np.clip(v * self.wb[None, :], 0, 1) ** self.gamma * 255).astype(np.uint8)
        # The perception path does not need full resolution (the detector works at
        # 320 px and the skin map is blurred anyway), so process at half size.
        H, W = bgr.shape[:2]
        small = cv2.resize(bgr, (W // 2, H // 2), interpolation=cv2.INTER_AREA) if W > 400 else bgr
        img = cv2.LUT(small, lut.reshape(256, 1, 3))
        if luma < 0.30:  # low light: edge-preserving denoise before contrast boost
            img = cv2.bilateralFilter(img, 5, 30, 5)
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        lab[..., 0] = self.clahe.apply(lab[..., 0])
        out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        return cv2.resize(out, (W, H), interpolation=cv2.INTER_LINEAR) if out.shape[:2] != (H, W) else out


# --------------------------------------------------------------------- tracking
class FaceTracker:
    """Face tracking that is steady for a still person and follows real movement.

    The Haar detector alone is jittery: its box wobbles by 2-5 % of the face width
    from frame to frame even when the head is perfectly still. Moving the skin
    regions with that wobble adds noise to the pulse signal, and measuring
    "motion" from it reports detector noise as head movement.

    So the box is moved by **optical flow** (Lucas-Kanade on corner points inside
    the face, forward-backward checked, robust similarity fit), which follows the
    skin texture with sub-pixel precision. The detector runs every few frames
    only to (re)acquire the face and to correct slow drift; small disagreements
    are ignored (dead band) and larger ones are blended in gently. ``motion`` is
    the real head displacement per frame x 2 / face width - the same definition
    as the synthetic training data of the quality gate.
    """

    WORK_W = 320.0  # tracking resolution (px)

    def __init__(self, detect_every: int = 6, smooth: float = 0.35):
        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.cascade = cv2.CascadeClassifier(path)
        if self.cascade.empty():
            raise RuntimeError("Could not load OpenCV Haar cascade - check opencv-python-headless < 5")
        self.detect_every = detect_every
        self.smooth = smooth
        self.reset()

    def reset(self) -> None:
        self.box: np.ndarray | None = None  # full-resolution (x, y, w, h), float
        self.misses = 0
        self.frame_i = 0
        self.motion = 0.0
        self.prev: np.ndarray | None = None  # previous small gray frame
        self.pts: np.ndarray | None = None  # tracked points (small-frame coords)

    def detect(self, gray: np.ndarray, full_res: bool = False):
        h, w = gray.shape[:2]
        scale = 1.0 if full_res else min(1.0, self.WORK_W / w)
        small = gray if scale == 1.0 else cv2.resize(gray, (int(w * scale), int(h * scale)))
        min_side = max(24, int(min(small.shape[:2]) * 0.12))
        faces = self.cascade.detectMultiScale(
            small, scaleFactor=1.12, minNeighbors=5, minSize=(min_side, min_side)
        )
        if len(faces) == 0:
            return None
        x, y, fw, fh = max(faces, key=lambda r: r[2] * r[3])
        return np.array([x, y, fw, fh], np.float32) / scale

    # -------------------------------------------------------------- internals
    def _seed_points(self, small: np.ndarray, k: float):
        x, y, w, h = self.box * k
        m = np.zeros(small.shape[:2], np.uint8)
        # inner face (eyes, nose, cheeks, mouth corners): textured and rigid enough
        m[int(y + 0.15 * h): int(y + 0.85 * h), int(x + 0.15 * w): int(x + 0.85 * w)] = 255
        self.pts = cv2.goodFeaturesToTrack(small, 80, 0.01, max(3, int(w / 25)), mask=m, blockSize=5)

    def _flow(self, small: np.ndarray, k: float) -> bool:
        """Move the box by optical flow. Returns False when tracking is lost."""
        if self.prev is None or self.pts is None or len(self.pts) < 8:
            return False
        lk = dict(winSize=(15, 15), maxLevel=2,
                  criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(self.prev, small, self.pts, None, **lk)
        back, st2, _ = cv2.calcOpticalFlowPyrLK(small, self.prev, nxt, None, **lk)
        fb = np.linalg.norm((self.pts - back).reshape(-1, 2), axis=1)
        good = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < 0.7)
        if good.sum() < 8:
            return False
        p0, p1 = self.pts[good].reshape(-1, 2), nxt[good].reshape(-1, 2)
        M, inl = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC, ransacReprojThreshold=1.0)
        if M is None or inl is None or inl.sum() < 6:
            return False
        sc = float(np.hypot(M[0, 0], M[1, 0]))
        if not 0.85 < sc < 1.15:
            return False
        x, y, w, h = self.box * k
        cx, cy = x + w / 2, y + h / 2
        ncx = M[0, 0] * cx + M[0, 1] * cy + M[0, 2]
        ncy = M[1, 0] * cx + M[1, 1] * cy + M[1, 2]
        nw, nh = w * sc, h * sc
        shift = float(np.hypot(ncx - cx, ncy - cy))
        self.motion = shift * 2.0 / max(w, 1.0)
        self.box = np.array([ncx - nw / 2, ncy - nh / 2, nw, nh], np.float32) / k
        self.pts = p1[inl.ravel() == 1].reshape(-1, 1, 2).astype(np.float32)
        return True

    def _correct(self, det: np.ndarray) -> None:
        """Blend a fresh detection into the flow-tracked box."""
        if self.box is None:
            self.box = det.astype(np.float32)
            return
        diff = np.abs(det - self.box) / max(float(self.box[2]), 1.0)
        if diff[:2].max() > 0.35:  # face re-acquired elsewhere
            self.box = det.astype(np.float32)
            self.pts = None
            self.motion = float(diff[:2].max())
        elif diff.max() > 0.06:  # outside the detector's own jitter: correct drift slowly
            self.box = (1 - self.smooth * 0.5) * self.box + self.smooth * 0.5 * det

    def update(self, gray: np.ndarray):
        self.frame_i += 1
        H, W = gray.shape[:2]
        k = min(1.0, self.WORK_W / W)
        small = gray if k == 1.0 else cv2.resize(gray, (int(W * k), int(H * k)), interpolation=cv2.INTER_AREA)

        tracked = self.box is not None and self._flow(small, k)
        if not tracked:
            self.motion = 0.0
        if not tracked or self.frame_i % self.detect_every == 0:
            det = self.detect(gray)
            if det is None and self.box is None and self.frame_i % 30 == 0:
                det = self.detect(gray, full_res=True)  # small / distant faces
            if det is not None:
                had = self.box is not None
                self._correct(det)
                if not tracked or not had or self.pts is None:
                    self._seed_points(small, k)
                self.misses = 0
            elif not tracked:
                self.misses += 1
                if self.misses > 12:
                    self.box, self.pts = None, None
        if self.box is not None and (self.pts is None or len(self.pts) < 25):
            self._seed_points(small, k)  # (re)start tracking / replenish lost points
        self.prev = small
        return None if self.box is None else tuple(int(round(v)) for v in self.box)


# ----------------------------------------------------------------- skin masking
def roi_rect(box, name: str, shape) -> tuple[int, int, int, int]:
    x, y, w, h = box
    fx0, fy0, fx1, fy1 = ROI_LAYOUT[name]
    H, W = shape[:2]
    x0 = min(max(int(x + fx0 * w), 0), W - 1)
    y0 = min(max(int(y + fy0 * h), 0), H - 1)
    x1 = min(max(int(x + fx1 * w), x0 + 1), W)
    y1 = min(max(int(y + fy1 * h), y0 + 1), H)
    return x0, y0, x1, y1


def fixed_skin_mask(bgr: np.ndarray) -> np.ndarray:
    """Classic fixed YCrCb thresholds (Chai & Ngan 1999). Kept as a *baseline*:
    it is known to under-segment darker skin, especially in dim light."""
    ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    cr, cb = ycc[..., 1], ycc[..., 2]
    return (cr >= 133) & (cr <= 173) & (cb >= 77) & (cb <= 127)


class SkinWeights:
    """Temporally stable soft skin map.

    A hard per-frame mask selects a slightly different set of pixels every
    frame; in low light that selection is driven by sensor noise and injects
    more noise than the pulse itself. We instead (1) segment a *denoised*
    perception image, (2) use a soft probability rather than a hard mask,
    (3) smooth the colour model and the map over time (EMA). The adaptive
    colour model is learned from this person's own cheeks/forehead, so no
    skin tone is privileged by fixed thresholds.
    """

    def __init__(self, alpha: float = 0.08):
        self.alpha = alpha
        self.reset()

    def reset(self):
        self.w: np.ndarray | None = None
        self.model: np.ndarray | None = None  # mr, mg, sr, sg, luma

    def update(self, per_face: np.ndarray, valid: np.ndarray, seed: np.ndarray, mode: str) -> np.ndarray:
        h, w = per_face.shape[:2]
        sigma = max(1.0, w / 60.0)
        blur = cv2.GaussianBlur(per_face, (0, 0), sigma)
        if mode == "fixed":
            m = fixed_skin_mask(blur).astype(np.float32)
        else:
            f = blur.astype(np.float32) + 1.0
            ssum = f.sum(axis=-1)
            r, g = f[..., 2] / ssum, f[..., 1] / ssum
            luma = f.mean(axis=-1)
            sd = seed & valid
            if sd.sum() >= 20:
                rs, gs = r[sd], g[sd]
                mr, mg = np.median(rs), np.median(gs)
                cur = np.array([mr, mg,
                                1.4826 * np.median(np.abs(rs - mr)) + 4e-3,
                                1.4826 * np.median(np.abs(gs - mg)) + 4e-3,
                                np.median(luma[sd])])
                self.model = cur if self.model is None else 0.9 * self.model + 0.1 * cur
            if self.model is None:
                m = np.ones((h, w), np.float32)
            else:
                mr, mg, sr, sg, lm = self.model
                d2 = ((r - mr) / sr) ** 2 + ((g - mg) / sg) ** 2
                m = np.exp(-d2 / 8.0) * ((luma > 0.35 * lm) & (luma < 1.8 * lm))
        m = m.astype(np.float32) * valid
        if self.w is None or self.w.shape != m.shape:
            self.w = m if self.w is None else cv2.resize(self.w, (w, h))
        self.w = (1 - self.alpha) * self.w + self.alpha * m
        return self.w


@dataclass
class RoiSample:
    means: dict[str, np.ndarray]  # ROI name -> mean RGB (signal path)
    coverage: dict[str, float]  # mean skin weight per ROI
    brightness: float  # mean face luma (0-1, raw)
    clipped: float  # fraction of saturated / black face pixels


def extract_rois(
    raw_bgr: np.ndarray,
    perceive_bgr: np.ndarray,
    box,
    mask_mode: str = "adaptive",
    signal_source: str = "raw",
    weights: SkinWeights | None = None,
) -> RoiSample:
    """Skin-weighted average colour inside each ROI.

    mask_mode: "adaptive" | "fixed" | "none"
    signal_source: "raw" (signal-safe) | "enhanced" (naive; for ablation)
    weights: persistent SkinWeights state (pass one per video/stream).
    """
    fx0, fy0, fx1, fy1 = roi_rect(box, "face", raw_bgr.shape)
    raw_face = raw_bgr[fy0:fy1, fx0:fx1]
    per_face = perceive_bgr[fy0:fy1, fx0:fx1]
    src_face = (raw_face if signal_source == "raw" else per_face).astype(np.float32)

    # Unusable pixels are judged on RAW values: clipped pixels carry no pulse
    # information, however much they are brightened afterwards.
    # Only the brightest channel is tested for darkness: testing the darkest
    # channel (often blue) rejects noise-dependent pixels on darker skin in
    # dim light - a subtle source of skin-tone bias we found in evaluation.
    rmax = raw_face.max(axis=-1)
    valid = (rmax < 250) & (rmax > 6)

    def local(name):
        x0, y0, x1, y1 = roi_rect(box, name, raw_bgr.shape)
        return slice(y0 - fy0, y1 - fy0), slice(x0 - fx0, x1 - fx0)

    if mask_mode == "none":  # baseline: plain box average, no rejection
        wmap = np.ones(raw_face.shape[:2], np.float32)
    else:
        seed = np.zeros(raw_face.shape[:2], bool)
        for name in ("forehead", "left_cheek", "right_cheek"):
            sy, sx = local(name)
            hh, ww = seed[sy, sx].shape
            # inner half of each seed ROI only - avoids hair, eyes, background
            seed[sy, sx][hh // 4 : 3 * hh // 4, ww // 4 : 3 * ww // 4] = True
        wmap = (weights or SkinWeights(alpha=1.0)).update(per_face, valid, seed, mask_mode)

    means, coverage = {}, {}
    for name in ROI_LAYOUT:
        sy, sx = local(name)
        wr = wmap[sy, sx]
        tot = float(wr.sum())
        coverage[name] = float(wr.mean()) if wr.size else 0.0
        if tot >= 15.0:
            bgr_mean = np.tensordot(wr, src_face[sy, sx], axes=([0, 1], [0, 1])) / tot
            means[name] = bgr_mean[::-1].astype(np.float64)  # -> RGB
    luma = float(raw_face.mean() / 255.0)
    clipped = float(1.0 - valid.mean())
    return RoiSample(means, coverage, luma, clipped)


def draw_overlay(img: np.ndarray, box, sample: RoiSample | None, label: str | None = None) -> np.ndarray:
    out = img.copy()
    if box is None:
        return out
    x, y, w, h = box
    cv2.rectangle(out, (x, y), (x + w, y + h), (240, 240, 240), 1, cv2.LINE_AA)
    for name in ("forehead", "left_cheek", "right_cheek"):
        x0, y0, x1, y1 = roi_rect(box, name, out.shape)
        ok = sample is not None and name in sample.means
        color = ROI_COLORS_BGR[name] if ok else (60, 60, 230)
        cv2.rectangle(out, (x0, y0), (x1, y1), color, 2, cv2.LINE_AA)
    if label:
        cv2.putText(out, label, (x, max(18, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def privacy_view(img: np.ndarray, box) -> np.ndarray:
    """Heavily pixelate the whole frame (identity-hiding preview)."""
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(1, w // 24), max(1, h // 24)), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
