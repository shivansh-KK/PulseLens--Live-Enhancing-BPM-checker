"""Shared resources and small UI helpers for the Streamlit pages."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from rppg.camera import CameraWorker
from rppg.quality import SISAQualityModel, load_or_train

ROOT = Path(__file__).resolve().parent
RESULTS_JSON = ROOT / "results" / "eval_results.json"

# Strictness presets -> minimum P(reliable) needed to display a number.
STRICTNESS = {"Lenient": 0.3, "Balanced": 0.5, "Strict": 0.65}
DISCLAIMER = ("Wellness and education demo, **not a medical device**. Do not use it to diagnose "
              "or monitor any condition.")


@st.cache_resource(show_spinner="Loading the signal-quality model...")
def get_quality_model() -> SISAQualityModel:
    return load_or_train()


@st.cache_resource
def get_worker() -> CameraWorker:
    # One camera per laptop: the worker is shared by every browser tab.
    return CameraWorker(get_quality_model())


def refresh_quality_model(model: SISAQualityModel):
    """After unlearning, make every running component use the new model."""
    worker = get_worker()
    worker.quality = model
    worker.engine.quality = model


@st.cache_data
def load_eval_results(mtime: float) -> dict | None:
    if not RESULTS_JSON.exists():
        return None
    return json.loads(RESULTS_JSON.read_text())


def eval_results() -> dict | None:
    mtime = RESULTS_JSON.stat().st_mtime if RESULTS_JSON.exists() else 0.0
    return load_eval_results(mtime)


# ----------------------------------------------------------------- charts
def waveform_chart(wave: np.ndarray, fs: float = 30.0, key: str | None = None):
    df = pd.DataFrame({"Time (s)": np.round(np.arange(len(wave)) / fs, 3), "Pulse": np.round(wave, 4)})
    st.echarts_chart(
        {
            "animation": False,
            "grid": {"left": 8, "right": 8, "top": 10, "bottom": 24, "containLabel": True},
            "dataset": {"source": df},
            "xAxis": {"type": "value", "name": "s", "min": 0, "max": float(df["Time (s)"].max() or 1)},
            "yAxis": {"type": "value", "show": False},
            "series": [{"type": "line", "showSymbol": False, "smooth": True,
                        "encode": {"x": "Time (s)", "y": "Pulse"}, "lineStyle": {"width": 2}}],
        },
        height=170, key=key,
        alt="Recovered blood-volume pulse waveform over the last 8 seconds",
    )


def spectrum_chart(freqs: np.ndarray, power: np.ndarray, peak_bpm: float | None, key: str | None = None):
    bpm = freqs * 60
    m = (bpm >= 40) & (bpm <= 200)
    p = power[m] / (power[m].max() + 1e-12)
    df = pd.DataFrame({"BPM": np.round(bpm[m], 1), "Power": np.round(p, 4)})
    series = {"type": "line", "showSymbol": False, "areaStyle": {"opacity": 0.25},
              "encode": {"x": "BPM", "y": "Power"}}
    if peak_bpm is not None and np.isfinite(peak_bpm):
        series["markLine"] = {"symbol": "none", "data": [{"xAxis": round(float(peak_bpm), 1)}],
                              "label": {"formatter": f"{peak_bpm:.0f} BPM"}}
    st.echarts_chart(
        {
            "animation": False,
            "grid": {"left": 8, "right": 16, "top": 24, "bottom": 24, "containLabel": True},
            "dataset": {"source": df},
            "xAxis": {"type": "value", "name": "BPM", "min": 40, "max": 200},
            "yAxis": {"type": "value", "show": False},
            "series": [series],
        },
        height=170, key=key,
        alt=(f"Pulse frequency spectrum with its dominant peak at {peak_bpm:.0f} BPM"
             if peak_bpm and np.isfinite(peak_bpm) else "Pulse frequency spectrum"),
    )


def trend_chart(times, shown, raw, key: str | None = None, alt: str = "Heart-rate trend"):
    df = pd.DataFrame({"Time (s)": np.round(times, 1), "Displayed BPM": shown, "Raw spectral peak": raw})
    st.echarts_chart(
        {
            "animation": False,
            "legend": {"top": 0},
            "tooltip": {"trigger": "axis", "valueFormatter": "%.0f BPM"},
            "grid": {"left": 8, "right": 16, "top": 32, "bottom": 24, "containLabel": True},
            "dataset": {"source": df},
            "xAxis": {"type": "value", "name": "s"},
            "yAxis": {"type": "value", "name": "BPM", "scale": True},
            "series": [
                {"type": "line", "name": "Displayed BPM", "showSymbol": False, "connectNulls": False,
                 "encode": {"x": "Time (s)", "y": "Displayed BPM"}, "lineStyle": {"width": 3}},
                {"type": "scatter", "name": "Raw spectral peak", "symbolSize": 4,
                 "encode": {"x": "Time (s)", "y": "Raw spectral peak"}, "itemStyle": {"opacity": 0.5}},
            ],
        },
        height=240, key=key, alt=alt,
    )
