"""Evaluation of the recorded-video mode (rppg/offline.py) against the live rules.

Synthetic face videos with a known heart rate (all skin tones x 4 recording
conditions) and no-pulse attacks are run through both decision rules. The
thresholds in rppg/offline.py were chosen on subjects 0-2; this script reports
held-out subjects (seed offset 100) so the numbers are not tuned on themselves.

    .venv\\Scripts\\python.exe -W ignore -m evaluation.video_mode_eval
"""
from __future__ import annotations

import json
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "results" / "video_mode_eval.json"
SUBJECTS = range(100, 104)


def _job(args):
    tone, cond, subj = args
    from rppg.engine import EngineConfig
    from rppg.offline import apply_clip_decision, clip_summary, offline_config
    from rppg.quality import SISAQualityModel
    from rppg.synth import CONDITIONS, NO_PULSE_ATTACKS, render_video, run_pipeline_on_video

    q = SISAQualityModel.load()
    rng = np.random.default_rng(zlib.crc32(f"{tone}|{cond}|{subj}".encode()))
    has = cond in CONDITIONS
    bpm = float(rng.uniform(50, 120)) if has else None
    frames, t, _, motion = render_video(tone, CONDITIONS.get(cond) or NO_PULSE_ATTACKS[cond], bpm, rng, 20.0, size=120)
    live = run_pipeline_on_video(frames, t, motion, EngineConfig(), q)
    off = run_pipeline_on_video(frames, t, motion, offline_config(0.5), q)
    clip = clip_summary(off, 0.5)
    off = apply_clip_decision(off, clip, 0.5)

    def shown(E):
        v = [e.bpm for e in E if e.bpm is not None]
        return len(v) / max(len(E), 1), (float(np.mean([abs(x - bpm) for x in v])) if v and has else None)

    ls, le = shown(live)
    vs, ve = shown(off)
    ok = bool(clip and clip["reliable"])
    return {"tone": tone, "condition": cond, "pulse": has, "live_shown": ls, "live_mae": le,
            "video_shown": vs, "video_mae": ve, "clip_reported": ok,
            "clip_err": abs(clip["bpm"] - bpm) if ok and has else None}


def main(workers: int = 8):
    from rppg.synth import CONDITIONS, NO_PULSE_ATTACKS, SKIN_TONES

    jobs = [(t, c, s) for t in SKIN_TONES for c in list(CONDITIONS) + list(NO_PULSE_ATTACKS) for s in SUBJECTS]
    with ProcessPoolExecutor(workers) as ex:
        d = pd.DataFrame(list(ex.map(_job, jobs)))
    pulse, att = d[d.pulse], d[~d.pulse]
    R = {
        "n_videos": len(d),
        "pulse": {
            "live_shown": pulse.live_shown.mean(), "video_shown": pulse.video_shown.mean(),
            "live_mae": pulse.live_mae.mean(), "video_mae": pulse.video_mae.mean(),
            "clip_reported": pulse.clip_reported.mean(), "clip_mae": pulse.clip_err.mean(),
            "clip_err_over_5": int((pulse.clip_err > 5).sum()),
        },
        "attacks_shown": {c: {"live": g.live_shown.mean(), "video": g.video_shown.mean(),
                              "clip_reported": g.clip_reported.mean()} for c, g in att.groupby("condition")},
        "by_tone": {t: {"live_shown": g.live_shown.mean(), "video_shown": g.video_shown.mean(),
                        "clip_reported": g.clip_reported.mean(), "clip_mae": g.clip_err.mean()}
                    for t, g in pulse.groupby("tone")},
        "by_condition": {c: {"live_shown": g.live_shown.mean(), "video_shown": g.video_shown.mean(),
                             "clip_reported": g.clip_reported.mean()} for c, g in pulse.groupby("condition")},
    }
    R = json.loads(json.dumps(R, default=float))
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(R, indent=2))
    print(json.dumps(R, indent=2))


if __name__ == "__main__":
    main()
