<div align="center">

# PulseLens

**Contactless heart-rate estimation from commodity webcams and video — engineered with signal-safe enhancement, physics-based liveness, and verifiable Responsible AI.**

[![Python 3.10–3.12](https://img.shields.io/badge/Python-3.10%E2%80%933.12-09090B?style=flat-square&logo=python&logoColor=white)](https://www.python.org/downloads/)
[![Streamlit 1.68](https://img.shields.io/badge/Streamlit-1.68.0-E11D48?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![OpenCV <5](https://img.shields.io/badge/OpenCV-4.10%E2%80%934.x-3B82F6?style=flat-square&logo=opencv&logoColor=white)](https://opencv.org/)
[![Scope: Non-Medical Demo](https://img.shields.io/badge/Scope-Wellness%20%26%20Education%20Demo-22C55E?style=flat-square)](RESPONSIBLE_AI_REPORT.md)

[Architecture](#architecture--dual-path-design) · [Signal Math](#algorithmic--mathematical-internals) · [Quick Start](#quick-start) · [Live & Video Modes](#operating-modes--ui-walkthrough) · [Responsible AI](#responsible-ai-audits--benchmarks) · [CLI & API](#reproducibility-tests--python-api) · [Troubleshooting](#troubleshooting)

</div>

> [!IMPORTANT]
> **Scope & Clinical Boundary:** PulseLens is a wellness and educational demonstration of remote photoplethysmography (rPPG), **not a medical device**. Quantitative benchmarks come from a controlled, physics-inspired synthetic benchmark (`6` Fitzpatrick skin types $\times$ `4` recording conditions + `4` pulse-free attacks) rather than clinical ground truth. Do not use it for diagnosis, patient monitoring, arrhythmia screening, or safety-critical decisions.

---

## Why PulseLens Looks Different Under the Hood

Every heartbeat pushes a subtle wave of oxygenated blood through facial capillaries. That microvascular volume pulse changes optical absorption by roughly **0.1% to 1.0%** of pixel intensity—strongest in green light, moderate in blue, and weakest in red. Extracting that micro-signal from a noisy laptop webcam exposes three engineering traps that break naive rPPG implementations:

1. **The Enhancement Paradox** — In dim or back-lit rooms, standard face detectors fail and fixed skin masks drop darker skin tones. Yet running nonlinear contrast enhancement (`CLAHE`, auto-gamma) on pixels *before* extracting the pulse warps those 0.1% colour oscillations and **doubles error** (`1.98` $\to$ `3.84` BPM MAE in our ablation). PulseLens splits perception from measurement: enhancement steers detection and skin segmentation, while the pulse itself is integrated exclusively from **raw linear pixels**.
2. **The Spectral Hallucination Trap** — A periodogram *always* has an `argmax`. Point a naive rPPG pipeline at a static photograph, lens darkness, or a 72 BPM flickering LED lamp and it will confidently report a "heart rate." PulseLens pairs a physics-based blood-colour liveness signature (`pulse_chroma_score`) with a **4-shard SISA quality gate** and a **Kalman hysteresis state machine** that explicitly abstains (`--`) with a diagnostic reason whenever evidence is weak.
3. **Detector Jitter vs. Real Motion** — Even when a user sits completely still, OpenCV's Haar cascade bounding box wobbles by **2–5% of face width** per frame, injecting spatial noise into ROI averages and falsely triggering "hold still" warnings. PulseLens tracks sub-pixel skin texture with **Forward-Backward Lucas-Kanade optical flow** and uses the face detector only to seed and gently correct long-term drift.

---

## Architecture & Dual-Path Design

PulseLens separates every incoming frame into a **Perception Path** (which finds and weights facial skin under adverse lighting) and a **Signal Path** (which reads uncorrupted colour variations and decides whether to publish or abstain).

```mermaid
flowchart TB
    IN["Webcam / Video Frame (BGR)"] --> P1

    subgraph PERC["1. Perception Path (Enhanced, Half-Res)"]
        direction LR
        P1["FaceEnhancer<br/>Gray-world WB + Auto-Gamma<br/>+ Bilateral (luma < 0.30) + CLAHE"] --> P2["FaceTracker<br/>Haar Cascade (every 6 frames)<br/>+ FB Lucas-Kanade Optical Flow"]
        P2 --> P3["SkinWeights<br/>Per-person (r, g) Gaussian model<br/>EMA alpha = 0.08"]
    end

    subgraph SIG["2. Signal Path (Raw Linear Pixels)"]
        direction LR
        S1["Pixel Gate & ROI Mean<br/>max(R,G,B) in (6, 250)<br/>4 ROIs on raw BGR"] --> S2["Resample & Bandpass<br/>30 Hz uniform grid<br/>3rd-order Butterworth 42–180 BPM"]
        S2 --> S3["POS + CHROM + GREEN<br/>12 ROI x Method candidates<br/>SNR-weighted spectral fusion"]
        S3 --> S4{"SISA Quality Gate<br/>4 shards, 8 features<br/>p >= strictness"}
        S4 -- "Trusted (2/3 lock)" --> S5["1D Kalman Filter<br/>BPM +/- 95% CI"]
        S4 -- "Untrusted" --> S6["Abstain with Reason<br/>(or 6s dip hold if locked)"]
    end

    IN --> S1
    P2 -- "stabilised face box + motion" --> S1
    P3 -- "soft spatial skin map" --> S1
```

### Facial ROI Geometry (`rppg/face.py`)

Each tracked face box $(x, y, w, h)$ is partitioned into four overlapping regions (`ROI_LAYOUT`). Using three localized sub-regions alongside the whole face allows SNR-weighted spectral fusion to attenuate hair, eyes, or localized specular glare automatically:

| ROI Key | Fractional Box $(x_0, y_0, x_1, y_1)$ | Overlay Colour (BGR) | Role in Pipeline |
|---|---|---|---|
| `forehead` | `(0.30, 0.10, 0.70, 0.24)` | Amber `(80, 200, 255)` | High capillary density, minimal expression motion; seeds adaptive skin model |
| `left_cheek` | `(0.16, 0.50, 0.38, 0.72)` | Mint `(120, 230, 120)` | Broad planar skin surface; seeds adaptive skin model |
| `right_cheek` | `(0.62, 0.50, 0.84, 0.72)` | Mint `(120, 230, 120)` | Symmetric counter-region under side-lighting; seeds adaptive skin model |
| `face` | `(0.15, 0.08, 0.85, 0.92)` | Sky `(255, 170, 60)` | Outer skin mask domain; baseline reference for single-method modes |

---

## Algorithmic & Mathematical Internals

<details>
<summary><strong>1. Signal-Safe Enhancement & Optical-Flow Stabilization</strong> (<code>rppg/face.py</code>)</summary>

#### Perception-Path Enhancement (`FaceEnhancer`)
1. **Gray-world white balance** is computed over the previous face crop (or full frame on frame 0): $\mathbf{w}_{\text{target}} = \text{clip}(\bar{\mu} / \boldsymbol{\mu},\ 0.6,\ 1.8)$.
2. **Auto-gamma** steers scene luma toward `target_luma = 0.47` via $\gamma_{\text{target}} = \text{clip}(\ln(0.47) / \ln(\text{luma}),\ 0.35,\ 1.6)$.
3. **Dead-banded slow adaptation**: in live mode (`enhance_adapt = 0.03`), white balance and gamma update only when relative drift exceeds `2%` (`> 0.02`), preventing frame-to-frame enhancement fluctuations from leaking into which pixels the skin mask selects.
4. **Fused LUT + conditional denoising**: WB and gamma are baked into a single `256 x 3` lookup table applied at half resolution (`W > 400`). When `luma < 0.30`, an edge-preserving bilateral filter (`d=5, sigmaColor=30, sigmaSpace=5`) suppresses sensor noise prior to `CLAHE(clipLimit=2.0, tileGridSize=(8,8))` on the `LAB` lightness channel.

#### Sub-Pixel Face Tracking (`FaceTracker`)
* **Detection (`WORK_W = 320 px`)**: `haarcascade_frontalface_default.xml` (`scaleFactor=1.12, minNeighbors=5`) runs every `6` frames (with full-resolution fallback every `30` frames if lost).
* **Optical flow**: Up to `80` Shi-Tomasi corners are seeded inside the rigid inner `70%` of the face box (`0.15` to `0.85` margins). Between detections, pyramidal Lucas-Kanade (`winSize=(15,15), maxLevel=2`) tracks points forward and backward; only pairs with forward-backward error `< 0.7 px` are passed to `cv2.estimateAffinePartial2D(..., method=cv2.RANSAC, ransacReprojThreshold=1.0)` with scale bounded to `(0.85, 1.15)`.
* **Drift correction**: Detector updates within `6%` of box width are ignored (eliminating Haar wobble); `6–35%` differences blend gently (`0.5 * 0.35`); shifts `> 35%` trigger immediate re-acquisition and reset the skin map.
* **True motion metric**: $\text{motion} = 2 \cdot \Delta_{\text{center}} / w_{\text{face}}$, matching the synthetic benchmark's normalization.

</details>

<details>
<summary><strong>2. Adaptive Per-Person Skin Model & Darkest-Channel Bias Fix</strong> (<code>rppg/face.py</code>)</summary>

Fixed YCrCb skin thresholds (`Cr in [133, 173], Cb in [77, 127]`) systematically under-segment darker skin tones and shifting illumination (`11.40` BPM MAE, `19.69` BPM on Fitzpatrick Type VI). PulseLens replaces fixed thresholds with a continuous, per-person model (`SkinWeights`):

1. **Inner-seed sampling**: The inner `50% x 50%` core of `forehead`, `left_cheek`, and `right_cheek` defines the seed mask (excluding eyebrows, hairline, and eyes).
2. **Robust chromaticity statistics**: On a Gaussian-blurred perception crop ($\sigma = \max(1.0, w/60)$), normalized chromaticity $(r, g) = (R, G)/(R+G+B)$ is summarized by medians $(m_r, m_g)$ and scaled MAD spreads $s_c = 1.4826 \cdot \text{median}(|x_c - m_c|) + 4\times 10^{-3}$, smoothed across frames via EMA (`0.9 * prev + 0.1 * cur`).
3. **Soft probability map**:
   $$w(x, y) = \exp\!\left(-\frac{1}{8}\left[\left(\frac{r - m_r}{s_r}\right)^2 + \left(\frac{g - m_g}{s_g}\right)^2\right]\right) \cdot \mathbb{I}\!\left[0.35\,\bar{L} < L(x,y) < 1.8\,\bar{L}\right] \cdot \text{valid}(x, y)$$
   followed by temporal map smoothing ($\alpha = 0.08$).
4. **Darkest-channel bias fix**: Pixel validity is checked on **raw** RGB. Crucially, testing `min(R, G, B)` for under-exposure strips valid pixels on darker skin in dim rooms because the blue channel hits the noise floor first. PulseLens tests only the brightest channel: `valid = (max(R, G, B) < 250) & (max(R, G, B) > 6)`.

</details>

<details>
<summary><strong>3. Pulse Extractors, Spectral Fusion & Physiological Liveness</strong> (<code>rppg/signal_processing.py</code>)</summary>

Irregularly timestamped ROI means are linearly interpolated onto a uniform `30 Hz` grid (`resample_uniform`) and filtered with a 3rd-order zero-phase Butterworth bandpass (`sosfiltfilt`) spanning `0.7–3.0 Hz` (`42–180 BPM`). Each ROI runs three complementary extractors:

* **GREEN** *(Verkruysse et al., 2008)*: Bandpass-filtered normalized green channel $g(t)/\bar{g} - 1$. Retained specifically because red/blue drop toward the sensor noise floor on dark skin in dim light; chroma-weighted so ambient lighting swings are suppressed.
* **CHROM** *(de Haan & Jeanne, 2013)*: Projects onto orthogonal chrominance axes $X_s = 3R_n - 2G_n$, $Y_s = 1.5R_n + G_n - 1.5B_n$, and cancels specular reflection via $S = X_f - (\sigma_{X_f}/\sigma_{Y_f}) Y_f$.
* **POS** *(Wang et al., 2017)*: Computes sliding-window (`1.6 s`) projections orthogonal to skin tone ($S_0 = G_n - B_n$, $S_1 = -2R_n + G_n + B_n$) with overlap-add $H = S_0 + (\sigma_{S_0}/\sigma_{S_1}) S_1$.

#### Spectral Quality & Multi-ROI Fusion
* **Spectrum**: Hann-windowed periodogram zero-padded to `nfft >= 4096`, with parabolic sub-bin interpolation around the `[0.7, 3.0] Hz` argmax.
* **de Haan's SNR (`snr_db`)**: Log-ratio of power within $\pm 0.1\text{ Hz}$ of $f_0$ and $\pm 0.2\text{ Hz}$ of its first harmonic $2f_0$, against the remaining `[0.6, 4.0] Hz` band.
* **Peak Ratio (`peak_ratio`)**: Ratio of the primary peak height to the tallest competing peak $> 0.2\text{ Hz}$ away.
* **Fusion (`fuse_spectra`)**: Normalizes each candidate's band power to unity and sums them weighted by linear SNR ($10^{\text{clip}(\text{SNR}, -20, 20)/10}$), preserving robustness against pulse-transit-time phase shifts across forehead and cheeks.

#### Physiological Liveness (`pulse_chroma_score`)
Real blood pulsations follow de Haan & van Leest's (2014) normalized RGB absorption vector $\mathbf{v}_{\text{pulse}} = [0.33, 0.77, 0.53]/0.77$. At candidate frequency $f_{\text{Hz}}$, PulseLens computes the Hann-windowed complex Fourier projection of each channel, phase-aligns to green, removes the equal-in-all-channels intensity component ($\mathbf{u} = \mathbf{a}_r - \bar{a}_r$), and takes its cosine alignment with $\mathbf{v}_{\text{pulse}} - \bar{v}_{\text{pulse}}$. Real pulses score near **`+0.3`**, while lamp flicker, head-bobbing shading, and static noise score near **`0.0`**.

</details>

<details>
<summary><strong>4. SISA Quality Gate, Kalman Filter & Hysteresis Lock</strong> (<code>rppg/quality.py</code>, <code>rppg/engine.py</code>)</summary>

Every `0.5 s` (over a `10 s` sliding window, minimum `6 s` warmup), the engine computes 8 interpretable features scaled with **fixed, data-independent constants** (`clip((x - center) / scale, -5, 5)`) so scaling leaks zero training-set statistics under Differential Privacy:

| Feature | Raw Clip `[lo, hi]` | Center / Scale | Physical Meaning |
|---|---|---|---|
| `snr_db` | `[-30, 30]` | `0.0 / 5.0` | Spectral signal-to-noise ratio in `[0.6, 4.0] Hz` (dB) |
| `log_peak_ratio` | `[-5, 5]` | `1.0 / 1.0` | Log dominance of peak over competitors $> 0.2\text{ Hz}$ away |
| `agreement` | `[0, 60]` | `5.0 / 10.0` | Median absolute BPM deviation across ROI $\times$ method candidates |
| `motion` | `[0, 1]` | `0.0 / 0.05` | Mean optical-flow head displacement ($2\Delta / w_{\text{face}}$) |
| `brightness` | `[0, 1]` | `0.4 / 0.2` | Mean raw facial luma |
| `face_frac` | `[0, 1]` | `0.9 / 0.1` | Fraction of window frames with a valid face box |
| `clipped` | `[0, 1]` | `0.0 / 0.1` | Fraction of saturated (`>= 250`) or black (`<= 6`) pixels |
| `pulse_chroma` | `[-0.1, 0.3]` | `0.15 / 0.15` | Median blood-colour liveness score across ROIs |

The gate (`models/quality_sisa.json`) averages probabilities across **4 isolated logistic-regression shards** (`sha256(subject_id) % 4`). If $p_{\text{reliable}} < \tau_{\text{strictness}}$, the engine abstains and maps the dominant failure feature (`motion > 0.025`, `brightness < 0.12`, `clipped > 0.25`) to actionable user feedback.

#### Kalman Smoothing & Display Lock
* **1D Kalman Filter**: Measurement noise scales quadratically with uncertainty: $R = 4.0 + 120.0 (1 - p)^2$, with process variance drift `1.5 * dt`. Isolated harmonic jumps exceeding $3\sqrt{P + R} + 8$ BPM are rejected as outliers (up to `3` consecutive strikes before re-locking). Reported 95% confidence bounds are $\pm (1.96\sqrt{P} + 0.5)$ BPM.
* **Hysteresis Lock**: A single lucky window is never shown. At least **2 of the last 3 windows** (within `2.5 s`) must pass the gate. Once **3 of 3** pass (`locked = True`), a reading survives brief blinks or auto-exposure dips for up to **`6.0 s`**, provided the raw peak stays within **`±4.0 BPM`** of the locked rate and $p \ge 0.5\,\tau$.

</details>

<details>
<summary><strong>5. Two-Pass Recorded-Video Mode</strong> (<code>rppg/offline.py</code>)</summary>

Messenger-recompressed clips (WhatsApp, Instagram) attenuate the 0.1% pulse waveform below what single `10 s` causal windows can reliably clear. Because an uploaded file is available in full, `analyze_file()` runs non-causally:
1. **Pass 1 (Global Box Trajectory)**: Resizes frames to `max_width = 960 px`, detects faces per frame, bridges dropouts `<= 0.5 s` via linear interpolation, and applies forward-backward `median_filter` + quadratic `savgol_filter` (`k = max(3, int(fps * 0.5) | 1)`).
2. **Pass 2 (Stabilized Extraction)**: Extracts raw RGB inside the smoothed trajectory with `chroma_weight_all = True`, gating *every* ROI $\times$ method candidate by `clip((pulse_chroma - 0.05) / 0.15, 0, 1)`.
3. **Clip-Level Welch Aggregation (`clip_summary`)**: Computes a blood-weighted average power spectrum across all windows and publishes a single clip BPM only if **all four checks** pass:
   * `blood_share >= 0.30` (at least `30%` of windows have `pulse_chroma >= 0.12`)
   * `agree_blood >= 0.70` and `agree_all >= 0.30` (within `±3.0 BPM` of clip peak)
   * `snr_db >= -4.0`
   * Median quality of agreeing blood-like windows `p >= 0.5 * gate_threshold`

</details>

---

## Quick Start

### Prerequisites
* **OS**: Windows 10/11 (primary), macOS, or Linux
* **Python**: **3.10–3.12** (3.12 is the reference tested version; `opencv-python-headless < 5` is pinned because OpenCV 5 alters `CascadeClassifier` data loading)
* **Hardware**: Standard webcam (optional — *Analyze a video* and synthetic tests work without one) and ~500 MB free disk space

### Option A — One-Click Windows Launch
1. Double-click **`setup.bat`** once. It creates `.venv`, installs pinned dependencies from `requirements.txt`, and skips retraining if `models/quality_sisa.json` is already present.
2. Double-click **`run_app.bat`** to launch Streamlit on `http://localhost:8501`.

### Option B — PowerShell (Windows)
```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

### Option C — macOS / Linux
```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run streamlit_app.py
```
> [!TIP]
> On macOS, grant camera permissions to your terminal app under **System Settings $\to$ Privacy & Security $\to$ Camera**. On Windows, ensure **Settings $\to$ Privacy & security $\to$ Camera $\to$ Let desktop apps access your camera** is **On**.

### Configuration & Runtime Settings
`.streamlit/config.toml` ships with a custom light/dark theme (`#E11D48` / `#FB7185` accent, `Inter` + `JetBrains Mono` typography) and two privacy/operational defaults:
* `server.maxUploadSize = 200` (200 MB cap for uploaded video clips)
* `browser.gatherUsageStats = false` (Streamlit telemetry disabled)

Override the default port (`8501`) if needed:
```powershell
.venv\Scripts\python.exe -m streamlit run streamlit_app.py --server.port 8502
```

> [!NOTE]
> **Live Webcam on the Web (WebRTC) & Optional TURN:** By default, **Live measurement** uses **Browser webcam (Web)** (`streamlit-webrtc`), which streams the viewer's own camera directly over HTTPS WebRTC to an isolated per-session `WebRTCRPPGProcessor` (`rppg/webrtc.py`)—so live heart-rate sensing works on Streamlit Community Cloud and other remote hosts, not just localhost. Public Google STUN servers are configured out of the box; if users connect from behind a strict university/corporate symmetric NAT, add TURN credentials in `.streamlit/secrets.toml` under `[webrtc].ice_servers` (never commit `secrets.toml`). Switching **Camera source** to **Local device (OpenCV)** uses the host's physical camera via `CameraWorker` (`CAP_DSHOW`/`CAP_MSMF`/`CAP_ANY`). Any public deployment handling user biometric data requires HTTPS, authentication, and a DPIA.

---

## Operating Modes & UI Walkthrough

`streamlit_app.py` exposes five pages across the top navigation bar:

| Page | Module | Capabilities & Controls |
|---|---|---|
| **Live measurement** | `app_pages/live.py` | Supports **Browser webcam (Web)** via `streamlit-webrtc` (per-session `WebRTCRPPGProcessor`, works on cloud HTTPS deployments) and **Local device (OpenCV)** via `CameraWorker` (`640x480`), decoupled from Streamlit's `0.3–0.5 s` / `2.0 s` UI fragments. Switch **Camera view** (`Enhanced` / `Raw` / `Privacy` 24x pixelated mode for screen-sharing), **Strictness** (`Lenient=0.30` / `Balanced=0.50` / `Strict=0.65`), **Camera index** (`0–5` in local mode), **Pulse algorithm** (`Fusion` / `POS` / `CHROM` / `GREEN`), and **Face enhancement** toggle. Displays live A/B face-detection rate (enhanced vs. raw), 8s waveform, frequency spectrum, session trend, and an optional **Compare with a reference device** form to log sessions or contribute labeled windows with explicit consent. |
| **Analyze a video** | `app_pages/video.py` | **Upload a video** (`.mp4/.avi/.mov/.mkv/.webm`, `10–120 s` cap, optional pixelation; temp file deleted immediately in `finally`) or run **Synthetic test video** (`Fitzpatrick I–VI` $\times$ `4` conditions + `4` pulse-free attacks, `45–170 BPM`) to inspect clip-level HR, per-window agreement, and abstention behavior without a webcam. |
| **Responsible AI** | `app_pages/responsible_ai.py` | Interactive dashboard backed by `results/eval_results.json` covering enhancement ablation, skin-tone MAE/coverage/equal-opportunity gaps, hallucination defense curves, privacy audit checks, DP-GD vs. MIA trade-offs, SISA unlearning verification, and the full `MODEL_CARD.md`. |
| **Privacy & my data** | `app_pages/privacy_data.py` | Look up stored data via local salted SHA-256 pseudonym (`u_<12 hex>`), inspect saved sessions, trigger **Forget me** (erases sessions + training rows, retrains only the user's SISA shard, and displays live oracle-equivalence verification), and publish **DP Community Statistics** via the Laplace mechanism ($\epsilon_{\text{total}} = 3.0$ budget tracker). |
| **How it works** | `app_pages/guide.py` | Interactive pipeline diagram, lighting/positioning guidelines, and academic references. |

<details>
<summary><strong>Suggested 5-Minute Live Demonstration Script</strong></summary>

1. **Warm-up**: Launch `run_app.bat` 2 minutes early so the camera initializes and `.cache_resource` loads `models/quality_sisa.json`.
2. **Live Measurement & Signal-Safe Enhancement**: Face a window or desk lamp at ~50 cm. Point out the forehead/cheek ROIs, `±` 95% CI, waveform, and spectral peak. Toggle **Camera view** to `Raw` vs. `Enhanced` (highlight the live A/B face-detection counter) and switch to `Privacy` to show identity-hiding pixelation.
3. **Anti-Hallucination Guard**: Hold a phone/printed photo in front of the camera or turn away—show the app switching cleanly to an explicit abstention badge (`No face detected` / `Low signal quality`) instead of inventing a pulse.
4. **Fairness & Synthetic Attacks (No-Webcam Fallback)**: Go to **Analyze a video $\to$ Synthetic test video**. Run `Type VI, ideal, 90 BPM` to demonstrate dark-skin recovery, then `Light flicker 72bpm` (no pulse) to show the `pulse_chroma` liveness gate rejecting a periodic 72 BPM lamp oscillation.
5. **Opt-In Consent $\to$ Exact Unlearning**: On **Live measurement**, enter a smartwatch BPM and alias with the consent box ticked (`Compare` $\to$ saves numbers only, retrains 1 shard). Open **Privacy & my data**, enter the alias, click **Forget me**, and show `max |p - p_oracle| = 0.0e+00`. Then release **DP Community Statistics** on the 200-person demo population.

</details>

---

## Responsible AI, Audits & Benchmarks

All quantitative metrics below are generated by `evaluation/run_evaluation.py` and `evaluation/video_mode_eval.py` against the synthetic physics renderer (`rppg/synth.py`):

$$I(x, t) = L(t) \cdot A(x) \cdot \big(1 + a_{\text{tone}} \, p(t) \, \mathbf{v}_{\text{pulse}} \, M(x)\big) + L(t)\cdot 90 \cdot \text{spec}(x) + \mathcal{N}\!\left(0,\ \sqrt{0.35 I + \sigma_{\text{read}}^2}\right)$$

where melanin absorption scales the green-channel AC/DC pulsatile amplitude $a_{\text{tone}}$ from `0.0100` (Fitzpatrick Type I) down to `0.0038` (Type VI)—a **2.63x** physical signal attenuation.

### 1. Accuracy & Signal-Safe Enhancement Ablation
*Evaluated across 6 skin tones $\times$ 4 conditions $\times$ 3 subjects (`20 s` clips, 10 s sliding windows):*

| Pipeline Variant | Overall MAE (BPM) | RMSE | Within 5 BPM | Coverage (Shown) | MAE of Shown | Confidently Wrong (`>10 BPM`) |
|---|---|---|---|---|---|---|
| **Ours (full pipeline)** | **1.98** | **9.18** | **96.9%** | **85.4%** | **0.66** | **0.1%** |
| Ours — no enhancement | 1.78 | 8.57 | 97.4% | 85.6% | 0.82 | 0.3% |
| CHROM (box average) | 3.13 | 11.73 | 94.0% | 83.4% | 0.66 | 0.0% |
| Ours — naive enhancement in signal | 3.84 | 12.78 | 92.0% | 64.4% | 0.60 | 0.0% |
| POS (box average) | 3.87 | 14.39 | 93.2% | 82.5% | 0.65 | 0.0% |
| Ours — fixed YCrCb skin mask | 11.40 | 23.90 | 71.7% | 70.5% | 6.34 | 9.3% |
| GREEN (box average) | 12.77 | 28.43 | 79.5% | 71.8% | 1.41 | 1.1% |

> [!NOTE]
> In the synthetic benchmark, the ground-truth face patch is already cropped, so perception-path enhancement shows nearly identical MAE (`1.98` vs `1.78` BPM) while proving that **signal-path enhancement** nearly doubles error (`1.98` $\to$ `3.84` BPM) and slashes coverage (`85.4%` $\to$ `64.4%`). Enhancement's primary role—making faces detectable in dim/back-lit rooms—is tracked live via the in-app A/B Haar detector counter.

### 2. Bias, Skin-Tone Fairness & Equal-Opportunity Audit

| Pipeline | Type I | Type II | Type III | Type IV | Type V | Type VI | MAE Gap |
|---|---|---|---|---|---|---|---|
| **Ours (full pipeline)** | **0.50** | **0.48** | **0.46** | **0.48** | **0.63** | **9.35** | **8.89** |
| Ours — fixed YCrCb skin mask | 13.76 | 12.38 | 8.96 | 1.82 | 11.15 | 19.69 | 17.86 |
| CHROM (box average) | 0.52 | 0.53 | 0.53 | 0.57 | 5.88 | 10.77 | 10.26 |
| POS (box average) | 3.41 | 0.55 | 0.53 | 0.76 | 5.45 | 12.52 | 11.99 |
| GREEN (box average) | 7.16 | 10.66 | 6.56 | 9.15 | 17.05 | 26.06 | 19.50 |

**Equal-Opportunity Gap (True-Positive Rate on Correct Windows within 5 BPM):**

| Strictness ($\tau$) | Type I | Type II | Type III | Type IV | Type V | Type VI | TPR Gap | Wrong Readings Shown |
|---|---|---|---|---|---|---|---|---|
| **Lenient (`0.30`)** | 99.4% | 100.0% | 100.0% | 100.0% | 94.3% | **70.4%** | 29.6% | 21.0% |
| **Balanced (`0.50`)** | 98.2% | 100.0% | 100.0% | 98.5% | 86.9% | **48.9%** | 51.1% | 6.5% |
| **Strict (`0.65`)** | 97.0% | 99.7% | 100.0% | 95.8% | 69.6% | **35.0%** | 65.0% | 0.0% |

* **Root-cause proxy check (`evaluation/fairness_extra.py`)**: Retraining the gate with `brightness` and `clipped` neutralized to constants yields Type VI TPR of `43.8%` (vs. `48.9%`), confirming the gate is **not** using brightness as a skin-tone proxy—the gap reflects genuinely lower physical SNR on higher melanin in dim light. In **two-pass recorded-video mode** (`192` held-out clips, `results/video_mode_eval.json`), clip-level reporting reaches **`96.9%`** overall (`87.5%` on Type VI, `100%` on Types I, III, IV, V) with **`0.44` BPM MAE** and **`0` errors $> 5$ BPM**.

### 3. Hallucination Defense & Held-Out Attack Rejection

| Pulse-Free Attack (`336` windows each) | Live Ungated | Live Gated (`Balanced`) | Offline Clip-Level (`192`-clip eval) |
|---|---|---|---|
| `static_photo` | 100.0% | **0.0%** | **0.0%** |
| `dark_noise` | 100.0% | **8.6%** | **0.0%** |
| `light_flicker_72bpm` | 100.0% | **22.3%** | **0.0%** |
| `head_bobbing_75bpm` | 100.0% | **18.8%** | **4.2%** |

* **Gate Discrimination AUC**: **`0.946`** (reliable vs. unreliable/attack windows). Confidently wrong (`>10 BPM`) rate drops from **`2.9%` $\to$ `0.1%`**.

<details>
<summary><strong>Full Strictness Threshold Sweep (<code>0.1</code> to <code>0.9</code>)</strong></summary>

| Threshold $\tau$ | Coverage (Real Pulse) | False Display (No Pulse) | MAE of Shown (BPM) | Confidently Wrong |
|---|---|---|---|---|
| `0.1` | 99.1% | 84.6% | 1.95 | 2.8% |
| `0.2` | 96.2% | 59.0% | 1.46 | 1.8% |
| `0.3` *(Lenient)* | 92.5% | 40.0% | 0.95 | 0.5% |
| `0.4` | 89.9% | 23.1% | 0.86 | 0.4% |
| **`0.5` *(Balanced)*** | **87.5%** | **11.8%** | **0.67** | **0.2%** |
| `0.6` | 83.3% | 6.5% | 0.54 | 0.0% |
| `0.7` | 80.1% | 4.5% | 0.50 | 0.0% |
| `0.8` | 73.2% | 2.8% | 0.49 | 0.0% |
| `0.9` | 50.9% | 0.0% | 0.47 | 0.0% |

</details>

### 4. Privacy, Differential Privacy & Exact Machine Unlearning
* **Zero-Media Storage**: Webcam frames live exclusively in RAM; uploaded videos are analyzed in a temporary file deleted immediately in a `finally:` block. User aliases are hashed with a local 16-byte secret (`data/.salt`) into `u_<sha256[:12]>`.
* **Automated Privacy Audit (`5/5 PASS`)**: Verifies zero `.png/.jpg/.mp4/.npy` artifacts in `data/`, `models/`, or `results/`, strict schema compliance (`8` features + `label` + `subject_id` + `source`), salted pseudonymization, `0` remaining rows after erasure, and exact oracle equivalence.
* **Differential Privacy**:
  * **DP-GD Gate (`rppg/quality.py`)**: Full-batch gradient descent with per-example $L_2$ clipping (`C = 1.0`), calibrated Gaussian noise via Mironov's Rényi-DP accountant (`delta = 1e-5`, `60` steps, `5` seeds). At **$\varepsilon = 1.0$** (`sigma = 37.96`), Test AUC is **`0.937 ± 0.002`** (vs. `0.944` non-DP) and loss-threshold Membership-Inference Attack (MIA) AUC is **`0.518`** (near `0.50` random guess).
  * **Laplace Community Release (`rppg/privacy.py`)**: Clips per-user resting HR to `[40, 180]` BPM (sensitivity $140/n$) with a cumulative installation cap of `DP_TOTAL_BUDGET = 3.0`. At $\varepsilon = 0.5$, DP mean MAE falls from **`14.41` BPM** ($n = 20$) to **`2.75` BPM** ($n = 100$) and **`0.27` BPM** ($n = 1{,}000$).
* **Exact Machine Unlearning (SISA)**: Users are deterministically assigned to `1` of `4` isolated shards via `sha256(subject_id) % 4`. Invoking **Forget me** (`forget_subject`) removes all sessions and training windows for that pseudonym and retrains *only* that shard (`46.5–123.8 ms` vs. `201.2–292.8 ms` full retrain). Across all 8 verification subjects, maximum prediction divergence against an oracle retrained from scratch is **`0.0e+00` (`< 1e-12`)**.

---

## Reproducibility, Tests & Python API

### Unit Tests & Evaluation Scripts
```powershell
# Run the core unit test suite (signal processing, optical flow, hysteresis, DP, SISA exactness)
.venv\Scripts\python.exe -m tests.test_core
# or via pytest:
.venv\Scripts\python.exe -m pytest -q

# Regenerate the full Responsible AI suite (~6–8 min on 6–8 cores; overwrites models/, data/, results/, RESPONSIBLE_AI_REPORT.md)
.venv\Scripts\python.exe -W ignore -m evaluation.run_evaluation

# Fast smoke evaluation (~1–2 min)
.venv\Scripts\python.exe -W ignore -m evaluation.run_evaluation --quick --workers 4

# Re-run equal-opportunity & skin-tone proxy audit from cached windows.csv (seconds)
.venv\Scripts\python.exe -m evaluation.fairness_extra

# Evaluate two-pass offline video mode on 192 held-out synthetic clips -> results/video_mode_eval.json
.venv\Scripts\python.exe -W ignore -m evaluation.video_mode_eval
```

### Programmatic Python API
You can embed PulseLens's engine or offline analyzer directly in Python scripts without launching Streamlit:

```python
from rppg.engine import EngineConfig, RPPGEngine
from rppg.offline import analyze_file, offline_config
from rppg.quality import SISAQualityModel

gate = SISAQualityModel.load()  # loads models/quality_sisa.json

# 1. Analyze a recorded video file (two-pass stabilization + clip summary)
result = analyze_file("face_clip.mp4", offline_config(gate_threshold=0.5), gate, max_sec=60.0)
clip = result["clip"]
if clip and clip["reliable"]:
    print(f"Clip HR: {clip['bpm']:.1f} +/- {clip['ci']:.1f} BPM (agreement: {clip['agree_blood']:.0%})")
else:
    print(f"Abstained: {clip['reason'] if clip else 'insufficient face frames'}")

# 2. Or push frames manually in a custom camera loop
engine = RPPGEngine(EngineConfig(method="Fusion", gate_threshold=0.5), quality_model=gate)
# box, sample, perceived, est = engine.process_frame(frame_bgr, timestamp_sec)
```

---

## Repository Anatomy

```text
PulseLens/
├── streamlit_app.py              # Multi-page navigation entry point
├── app_shared.py                 # Cached model & singleton CameraWorker, ECharts helpers
├── app_pages/
│   ├── live.py                   # Real-time webcam UI, live A/B detection counter, reference compare
│   ├── video.py                  # Two-pass file upload analyzer + synthetic benchmark lab
│   ├── responsible_ai.py         # Interactive Responsible AI metrics & Model Card viewer
│   ├── privacy_data.py           # Pseudonym lookup, SISA "Forget me", Laplace DP statistics
│   └── guide.py                  # Pipeline walkthrough, tips, setup, references
├── rppg/
│   ├── face.py                   # FaceEnhancer, Lucas-Kanade FaceTracker, adaptive SkinWeights, ROIs
│   ├── signal_processing.py      # Uniform resampling, Butterworth bandpass, GREEN/CHROM/POS, fusion, liveness
│   ├── engine.py                 # RPPGEngine, 8-feature extraction, Kalman tracker, 2/3 hysteresis lock
│   ├── offline.py                # Two-pass video smoothing, Welch-style clip_summary
│   ├── quality.py                # SISAQualityModel (4 shards), DP-GD + Rényi-DP accountant
│   ├── privacy.py                # Salted SHA-256 pseudonyms, consent logs, forget_subject, Laplace DP
│   ├── synth.py                  # Physics-inspired synthetic face-video generator (I–VI + attacks)
│   ├── camera.py                 # Shared LiveStreamRunner + local OpenCV CameraWorker thread
│   └── webrtc.py                 # Per-session WebRTCRPPGProcessor for browser webcam streaming
├── evaluation/
│   ├── run_evaluation.py         # End-to-end training + 5-part RAI evaluation suite
│   ├── fairness_extra.py         # Equal-opportunity & brightness/clipping proxy analysis
│   ├── video_mode_eval.py        # 192-clip held-out benchmark for offline video mode
│   └── report.py                 # Markdown generator for RESPONSIBLE_AI_REPORT.md
├── tests/test_core.py            # 14 unit tests covering DSP, tracking, locking, DP, SISA, WebRTC, UI
├── models/quality_sisa.json      # Pre-trained 4-shard SISA quality gate weights
├── data/quality_training.csv     # Synthetic 8-feature training table (numeric only, zero images)
├── results/                      # Pre-computed eval_results.json, video_mode_eval.json, windows.csv
├── .streamlit/config.toml        # Dual light/dark theme, 200 MB upload limit, telemetry disabled
├── setup.bat / run_app.bat       # Windows one-click setup & launcher
├── INSTALL.md                    # Standalone PC installation guide
├── MODEL_CARD.md                 # Concise component & limitation summary
└── RESPONSIBLE_AI_REPORT.md      # Full generated evaluation report
```

---

## Troubleshooting

| Symptom | Cause & Resolution |
|---|---|
| **`CascadeClassifier` empty / error** | OpenCV 5 was picked up by the global Python environment. Run exclusively through `.venv` (`requirements.txt` pins `opencv-python-headless>=4.10,<5`). |
| **"Could not open camera"** | Close Teams, Zoom, or the Windows Camera app. Check **Settings $\to$ Privacy & security $\to$ Camera $\to$ Let desktop apps access your camera**. If using an external webcam, open **Advanced $\to$ Camera index = `1`**. |
| **Uploaded video returns "no reliable heart rate"** | Messenger apps (WhatsApp, Telegram, Instagram) re-compress video and strip the 0.1% pulse color wave. Transfer the original file or send *as a document*; record `20–60 s` on a stable stand with even front lighting and no talking. |
| **Stuck on "No face detected"** | Face the camera squarely (Haar cascades struggle on steep profiles), add frontal lighting, and sit `40–70 cm` away. |
| **Frequent "Low signal quality" abstentions** | Keep forehead and cheeks uncovered, stay still during the initial `6–10 s` lock-on, add front light, or switch **Strictness** to `Lenient` (`0.30`). |
| **Port `8501` already in use** | Pass `--server.port 8502` to `streamlit run streamlit_app.py`. |
| **Plain fallback system fonts** | Offline environments cannot fetch `Inter` / `JetBrains Mono` from Google Fonts; strictly cosmetic with no functional impact. |

---

## References

* Verkruysse, W., Svaasand, L. O., & Nelson, J. S. (2008). *Remote plethysmographic imaging using ambient light.* Optics Express.
* de Haan, G., & Jeanne, V. (2013). *Robust pulse rate from chrominance-based rPPG (CHROM).* IEEE Transactions on Biomedical Engineering.
* de Haan, G., & van Leest, A. (2014). *Improved motion robustness of remote-PPG by using the blood volume pulse signature.* Physiological Measurement.
* Wang, W., den Brinker, A. C., Stuijk, S., & de Haan, G. (2017). *Algorithmic principles of remote PPG (POS).* IEEE Transactions on Biomedical Engineering.
* Chai, D., & Ngan, K. N. (1999). *Face segmentation using skin-color map in videophone applications.* IEEE CSVT.
* Nowara, E. M., McDuff, D., & Veeraraghavan, A. (2020). *A meta-analysis of the impact of skin type and gender on non-contact photoplethysmography measurements.* CVPR Workshops.
* Bourtoule, L., et al. (2021). *Machine Unlearning (SISA).* IEEE Symposium on Security and Privacy.
* Abadi, M., et al. (2016). *Deep Learning with Differential Privacy.* ACM CCS. · Mironov, I. (2017). *Rényi Differential Privacy.* IEEE CSF.
