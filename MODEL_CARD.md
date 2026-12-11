### Model card: PulseLens rPPG pipeline and quality gate

**What it does.** Estimates heart rate (beats per minute) from facial video using training-free rPPG
signal processing (POS, CHROM and GREEN, fused across forehead and cheeks). A small learned model
(the *quality gate*) decides whether each estimate is reliable enough to show.

**Intended use.** Education and wellness demonstrations of camera-based pulse sensing, on the user's
own device, with the user's knowledge and consent.

**Out of scope.** Medical diagnosis, patient monitoring, arrhythmia detection, lie or emotion detection,
covert measurement of people who have not consented, and any safety-critical or employment decisions.

**Components**

| Component | Type | Trained on |
|---|---|---|
| Face enhancement | Classical image processing (white balance, auto-gamma, bilateral denoise, CLAHE) | Not trained |
| Face detection / tracking | OpenCV Haar cascade (frontal face), then Lucas-Kanade optical flow between detections | OpenCV's pre-trained cascade |
| Skin model | Per-person adaptive chromaticity model | Fitted live to the user's own cheeks and forehead |
| Pulse extraction | POS, CHROM, GREEN + SNR-weighted spectral fusion | Not trained |
| Quality gate | SISA ensemble of 4 logistic-regression shards over 8 features | Synthetic windows (6 skin tones x 4 conditions + 4 pulse-free attacks), plus user-contributed windows with consent |

**Quality-gate features.** SNR (dB), peak ratio, agreement across regions, head motion, brightness,
face-presence fraction, clipped-pixel fraction, pulse-colour signature.

**Evaluation.** See the tabs on this page and `RESPONSIBLE_AI_REPORT.md`: accuracy by condition, error
and coverage by Fitzpatrick skin type, false-display rate on pulse-free inputs, DP utility and
membership-inference risk, and exact-unlearning verification.

**Known limitations**

- Validated only on synthetic video. Real-world error is higher, especially with motion, talking, make-up,
  beards, glasses, screen glare, camera auto-exposure and video compression.
- Weaker signal on darker skin in dim light, which shows up as lower coverage: the app abstains more often
  rather than guessing. Good frontal lighting reduces the gap.
- The Haar detector struggles with profile views, strong tilt and partial occlusion.
- Valid range: 42-180 BPM.
- Recorded-video mode (clip-level value, see `rppg/offline.py`) uses thresholds chosen on synthetic
  videos. On held-out synthetic videos it reported 97% of pulse clips (mean error 0.45 BPM) and 4% of
  head-bobbing attacks, but it has not been validated against a reference device on real phone videos.
  Skin type VI clips were reported less often (88%) than types I-V (94-100%).

**Ethical considerations.** Heart rate is sensitive health data. PulseLens processes video only in
memory, stores nothing without consent, pseudonymises stored records, supports verified erasure with
exact machine unlearning, and publishes aggregate statistics only with differential privacy.
