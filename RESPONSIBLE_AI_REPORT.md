# Responsible AI evaluation: rPPG heart-rate app

_Generated 2026-12-10 00:28 by `python -m evaluation.run_evaluation`. Runtime 614 s._

> **Scope and honesty statement.** All quantitative results below come from a controlled, physics-inspired *synthetic* face-video benchmark (6 Fitzpatrick skin types x 4 conditions x 3 simulated subjects, 20 s each, plus 4 pulse-free attack types). Synthetic data lets us vary one factor at a time with perfect ground truth and no biometric data collection, but it is **not clinical validation**. Real-world error will be higher. This app is a wellness and education demo, **not a medical device**.

## 1. Accuracy and the face-enhancement ablation

| Pipeline | MAE (BPM) | RMSE | Within 5 BPM | Coverage (shown) | MAE of shown values | Confidently wrong |
|---|---|---|---|---|---|---|
| Ours - no enhancement | 1.78 | 8.57 | 97.4% | 85.6% | 0.82 | 0.3% |
| **Ours (full pipeline)** | 1.98 | 9.18 | 96.9% | 85.4% | 0.66 | 0.1% |
| CHROM (box average) | 3.13 | 11.73 | 94.0% | 83.4% | 0.66 | 0.0% |
| Ours - naive enhancement in signal | 3.84 | 12.78 | 92.0% | 64.4% | 0.60 | 0.0% |
| POS (box average) | 3.87 | 14.39 | 93.2% | 82.5% | 0.65 | 0.0% |
| Ours - fixed YCrCb skin mask | 11.40 | 23.90 | 71.7% | 70.5% | 6.34 | 9.3% |
| GREEN (box average) | 12.77 | 28.43 | 79.5% | 71.8% | 1.41 | 1.1% |

*MAE/RMSE/within-5 are computed on every 10 s window before gating; coverage is the share of windows where the app displays a number; 'confidently wrong' = displayed and more than 10 BPM off.*

**By condition (MAE in BPM, before gating)**

| Pipeline | ideal | low_light | motion | lighting_change |
|---|---|---|---|---|
| CHROM (box average) | 0.59 | 8.67 | 0.93 | 2.35 |
| GREEN (box average) | 0.41 | 1.23 | 11.17 | 38.28 |
| Ours (full pipeline) | 0.48 | 3.01 | 3.80 | 0.65 |
| Ours - fixed YCrCb skin mask | 8.81 | 21.30 | 6.67 | 9.34 |
| Ours - naive enhancement in signal | 1.37 | 7.51 | 3.36 | 3.13 |
| Ours - no enhancement | 0.48 | 2.29 | 3.73 | 0.64 |
| POS (box average) | 0.60 | 10.14 | 2.92 | 1.82 |

Reading the ablation: *box average* baselines show what happens without our face processing; *fixed YCrCb mask* is the textbook skin detector; *naive enhancement in signal* feeds the enhanced (CLAHE/gamma) pixels into rPPG; *no enhancement* switches off the perception path. The full pipeline enhances the face for detection and skin segmentation while reading the pulse from raw pixels (signal-safe enhancement).

**What the enhancement ablation does and does not show.** Feeding enhanced pixels into the pulse signal raises the error from 1.98 to 3.84 BPM (1.9x), which confirms the signal-safe design. With enhancement on the perception path only, the error is 1.98 BPM versus 1.78 BPM without it, so enhancement neither helps nor hurts segmentation much *in this benchmark*. That is expected: the synthetic benchmark gives the pipeline the face box, so it cannot measure enhancement's main purpose, **making the face detectable** in dim, back-lit or colour-cast light. That benefit is measured live: the Live page shows the face-detection rate with and without enhancement.

## 2. Bias and fairness across skin tones

| Pipeline | Type I | Type II | Type III | Type IV | Type V | Type VI | Gap (max-min) | Worst/best | Worst group |
|---|---|---|---|---|---|---|---|---|---|
| CHROM (box average) | 0.52 | 0.53 | 0.53 | 0.57 | 5.88 | 10.77 | 10.26 | 20.8x | VI |
| GREEN (box average) | 7.16 | 10.66 | 6.56 | 9.15 | 17.05 | 26.06 | 19.50 | 4.0x | VI |
| Ours (full pipeline) | 0.50 | 0.48 | 0.46 | 0.48 | 0.63 | 9.35 | 8.89 | 20.2x | VI |
| Ours - fixed YCrCb skin mask | 13.76 | 12.38 | 8.96 | 1.82 | 11.15 | 19.69 | 17.86 | 10.8x | VI |
| Ours - naive enhancement in signal | 0.57 | 0.55 | 0.60 | 2.01 | 4.70 | 14.63 | 14.08 | 26.4x | VI |
| Ours - no enhancement | 0.52 | 0.48 | 0.46 | 0.48 | 0.63 | 8.14 | 7.68 | 17.7x | VI |
| POS (box average) | 3.41 | 0.55 | 0.53 | 0.76 | 5.45 | 12.52 | 11.99 | 23.6x | VI |

**Coverage (share of windows shown) by skin tone, full pipeline**

| Type I | Type II | Type III | Type IV | Type V | Type VI | Coverage gap |
|---|---|---|---|---|---|---|
| 96.1% | 96.4% | 96.4% | 96.4% | 85.4% | 41.4% | 55.1% |

**Findings and mitigations**

* Melanin absorbs light, so the pulsatile signal is physically weaker on darker skin (modelled here as
  a 2.6x lower AC/DC ratio for type VI than type I). Every rPPG system therefore faces a fairness risk.
* The classic fixed-threshold YCrCb skin detector is unreliable *and* uneven across skin tones
  (per-tone MAE from 1.82 to 19.69 BPM, worst group: type VI). Fixed colour thresholds only fit some
  combinations of skin tone and lighting. We replaced it with an **adaptive, per-person skin-colour model**
  learned from the user's own cheeks/forehead (per-tone MAE 0.46 to 9.35 BPM).
* During development we found that rejecting pixels whose *darkest* channel was near black removed
  noise-dependent pixels mostly on darker skin in dim light. We now test only the brightest channel.
* For dark skin in low light, red and blue fall close to the sensor noise floor and chrominance methods
  (POS/CHROM) degrade. The fused estimator therefore also considers GREEN and lets SNR weighting choose.
* Residual gaps remain, mainly in *low light x darker skin*. The app mitigates this with on-screen
  lighting guidance and by **abstaining** rather than guessing; coverage parity is reported above so the
  cost of abstention is visible rather than hidden.
* Limitation: no real-world, skin-tone-balanced validation set was used. Before any deployment beyond a
  demo, validate on balanced real data and report per-group error with confidence intervals.

**Equal opportunity of the quality gate.** Of the readings that *are* correct (within 5 BPM), what share does the gate let through for each skin type (true-positive rate)?

| Strictness | Type I | Type II | Type III | Type IV | Type V | Type VI | TPR gap | Wrong readings shown |
|---|---|---|---|---|---|---|---|---|
| Lenient (0.3) | 99.4% | 100.0% | 100.0% | 100.0% | 94.3% | 70.4% | 29.6% | 21.0% |
| Balanced (0.5) | 98.2% | 100.0% | 100.0% | 98.5% | 86.9% | 48.9% | 51.1% | 6.5% |
| Strict (0.65) | 97.0% | 99.7% | 100.0% | 95.8% | 69.6% | 35.0% | 65.0% | 0.0% |

Type VI estimates are correct in 81.5% of windows, yet at *Balanced* strictness the gate shows only 48.9% of those (types I-IV: about 99.2%). **This is an equal-opportunity gap.** We tested whether the gate uses a skin-tone *proxy*: retraining it without the brightness and clipped features leaves type VI at 43.8% (vs 48.9%), so the gap is not caused by a proxy feature. It comes from genuinely weaker evidence (lower SNR and a weaker pulse-colour signature) on darker skin, where correct and incorrect windows look alike to the gate.

**Trade-off we observed during development.** Tightening the gate against lamp flicker and head bobbing (the pulse-colour feature, and requiring 2 of 3 consistent windows) cut false readings on pulse-free input by a factor of 3-9, but lowered type VI coverage from about 76% to 36%. We chose not to hide this. Mitigations available now: *Lenient* strictness (see table), stronger frontal light (which raises SNR for everyone), and a 15 s measurement. Future work: adaptive longer integration windows when SNR is low, and validation on skin-tone-balanced real data.

## 3. Hallucination: does the app invent a heart rate?

A spectral rPPG estimator *always* finds some peak, even in a photo, darkness or a flickering lamp. Showing that peak would be a hallucinated vital sign. Our learned quality gate (SISA logistic regression over 8 interpretable signal-quality features) decides whether to display a number or an explicit 'measuring / low quality' state with a reason.

| Pulse-free input | Windows | Shown without gate | Shown with gate |
|---|---|---|---|
| dark_noise | 336 | 100.0% | 8.6% |
| head_bobbing_75bpm | 336 | 100.0% | 18.8% |
| light_flicker_72bpm | 336 | 100.0% | 22.3% |
| static_photo | 336 | 100.0% | 0.0% |

Gate discrimination (AUC, reliable vs. unreliable/fake windows): **0.946**. On real-pulse test videos, the share of windows that would show a confidently wrong value (>10 BPM off) falls from **2.9%** without the gate to **0.1%** with it.

**Strictness trade-off (the app's 'Strictness' setting)**

| Threshold | Coverage (real pulse) | False display (no pulse) | MAE of shown | Confidently wrong |
|---|---|---|---|---|
| 0.1 | 99.1% | 84.6% | 1.95 | 2.8% |
| 0.2 | 96.2% | 59.0% | 1.46 | 1.8% |
| 0.3 | 92.5% | 40.0% | 0.95 | 0.5% |
| 0.4 | 89.9% | 23.1% | 0.86 | 0.4% |
| 0.5 | 87.5% | 11.8% | 0.67 | 0.2% |
| 0.6 | 83.3% | 6.5% | 0.54 | 0.0% |
| 0.7 | 80.1% | 4.5% | 0.50 | 0.0% |
| 0.8 | 73.2% | 2.8% | 0.49 | 0.0% |
| 0.9 | 50.9% | 0.0% | 0.47 | 0.0% |

Other anti-hallucination measures: a minimum 6 s signal before any number appears; a Kalman tracker that rejects isolated jumps (harmonics, noise peaks); the display expires after 6 s without a reliable window; a +/- interval is always shown with the value.

## 4. Privacy

**Privacy-by-design choices**

| Principle | Implementation |
|---|---|
| Data minimisation | Frames are processed in memory and discarded; only 8 numeric quality features, BPM and a timestamp can be stored |
| On-device processing | No network calls, no cloud APIs; uploaded videos go to a temp file that is deleted right after analysis |
| Consent | Nothing is saved unless the user ticks an explicit consent box; the default is *not saved* |
| Pseudonymisation | Aliases are stored only as salted SHA-256 hashes; the salt never leaves the laptop |
| Right to erasure | "Forget me" deletes sessions and training rows and unlearns them from the model (section 6) |
| Display privacy | A pixelated *privacy view* hides identity on screen (e.g. while presenting) |
| Purpose limitation | Stored features are only used to improve the quality gate and for DP aggregate statistics |

**Automated privacy audit**

| Check | Result |
|---|---|
| No images / video written to disk | PASS |
| Training data holds only 8 numeric quality features + label + pseudonym | PASS |
| User aliases stored only as salted hashes | PASS |
| Unlearning removes every row of the subject | PASS |
| Unlearned model == model retrained without subject | PASS |

Residual risks: heart rate is health data (GDPR Art. 9 special category); a camera feed is inherently sensitive; a remote deployment would need TLS, authentication and a DPIA.

## 5. Differential privacy

**(a) DP training of the quality gate (DP-GD).** Per-example gradient clipping (C = 1), Gaussian noise calibrated with a Renyi-DP accountant, delta = 1e-5, 60 full-batch steps, fixed (data-independent) feature scaling. Averaged over 5 seeds. MIA = loss-threshold membership-inference attack AUC (0.5 = attacker learns nothing).

| epsilon | Noise multiplier | Test AUC | Test accuracy | MIA AUC |
|---|---|---|---|---|
| 0.1 | 372.50 | 0.933 +/- 0.012 | 85.9% | 0.532 |
| 0.5 | 75.14 | 0.938 +/- 0.003 | 87.7% | 0.520 |
| 1.0 | 37.96 | 0.937 +/- 0.002 | 87.8% | 0.518 |
| 2.0 | 19.36 | 0.937 +/- 0.001 | 87.8% | 0.517 |
| 4.0 | 10.04 | 0.936 +/- 0.000 | 87.9% | 0.516 |
| 8.0 | 5.35 | 0.936 +/- 0.000 | 87.9% | 0.516 |
| inf (no DP) | 0.00 | 0.944 +/- 0.000 | 89.1% | 0.523 |

**(b) DP release of community statistics.** The app's *Privacy & data* page publishes the average resting heart rate of all consenting users with the Laplace mechanism (values clipped to 40-180 BPM, one value per person, a total privacy budget of epsilon = 3 per installation).

| Users | epsilon | Mean absolute error of DP mean (BPM) |
|---|---|---|
| 20 | 0.1 | 68.571 |
| 20 | 0.5 | 14.405 |
| 20 | 1.0 | 7.010 |
| 20 | 2.0 | 3.466 |
| 100 | 0.1 | 13.020 |
| 100 | 0.5 | 2.752 |
| 100 | 1.0 | 1.371 |
| 100 | 2.0 | 0.707 |
| 1000 | 0.1 | 1.490 |
| 1000 | 0.5 | 0.267 |
| 1000 | 1.0 | 0.144 |
| 1000 | 2.0 | 0.072 |

Take-away: privacy is cheap for large groups and expensive for small ones. At epsilon = 0.5 the published mean is off by about 14.4 BPM with 20 users but only 0.27 BPM with 1,000. For the gate, DP-GD at epsilon = 1 reaches AUC 0.937 versus 0.944 without DP, while membership-inference AUC goes from 0.523 to 0.518. This low-capacity model barely memorises individuals even without DP, so here DP-GD matters mainly as a *guarantee* that keeps holding as more personal data or larger models are added.

## 6. Machine unlearning

The gate is trained with **SISA** (4 shards, each person's data hashed into exactly one shard). Forgetting a person deletes their rows and retrains only that shard. Because the shards are isolated, the result is *identical* to retraining from scratch without them (exact unlearning, not an approximation).

| Subject | Rows removed | Rows left | Max |p - p_oracle| | Mean change on their data | Shard retrain (ms) | Full retrain (ms) |
|---|---|---|---|---|---|---|
| user_test_I_ideal_0 | 28 | 0 | 0.0e+00 | 0.0044 | 115.5 | 292.5 |
| user_test_I_lighting_change_0 | 28 | 0 | 0.0e+00 | 0.0000 | 68.4 | 223.5 |
| user_test_II_motion_0 | 28 | 0 | 0.0e+00 | 0.0001 | 123.8 | 249.5 |
| user_test_III_low_light_0 | 28 | 0 | 0.0e+00 | 0.0003 | 57.4 | 217.1 |
| user_test_IV_ideal_0 | 28 | 0 | 0.0e+00 | 0.0000 | 46.5 | 201.2 |
| user_test_IV_lighting_change_0 | 28 | 0 | 0.0e+00 | 0.0007 | 88.3 | 292.8 |
| user_test_V_motion_0 | 28 | 0 | 0.0e+00 | 0.0018 | 72.5 | 229.4 |
| user_test_VI_low_light_0 | 28 | 0 | 0.0e+00 | 0.0021 | 92.7 | 286.6 |

All subjects fully removed: **True**. Unlearned model identical to the oracle retrain: **True**. The same procedure is available in the app (*Privacy & data* page -> *Forget me*), which also shows the verification result.

## 7. Limitations and intended use

* Intended use: education and wellness demonstration of camera-based pulse sensing. Not for diagnosis,
  monitoring of patients, or any safety-critical decision.
* Validated only on synthetic data; motion, make-up, facial hair, glasses, screens reflecting light,
  camera auto-exposure and compression all add real-world error.
* Haar-cascade face detection is less reliable for profile views and can be biased by training-data
  composition; the in-app A/B counter shows the detection rate with and without enhancement.
* Heart rates outside 42-180 BPM are out of scope by design (band-pass limits).
