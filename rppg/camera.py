"""Live camera stream processing and optional background OpenCV worker.

Frames are processed in memory and discarded immediately after feature
extraction. ``LiveStreamRunner`` holds the thread-safe rPPG engine, view
rendering, FPS tracking, and snapshot state so both the browser WebRTC
processor (for cloud deployments) and the local OpenCV webcam thread share
identical signal-processing and display behavior.
"""
from __future__ import annotations

import sys
import threading
import time

import cv2
import numpy as np

from rppg.engine import EngineConfig, RPPGEngine
from rppg.face import draw_overlay, privacy_view


class LiveStreamRunner:
    """Thread-safe rPPG frame processor shared by WebRTC and OpenCV streams."""

    def __init__(self, quality_model=None):
        self.quality = quality_model
        self.engine = RPPGEngine(EngineConfig(), quality_model)
        self.lock = threading.Lock()
        self.running = False
        self.error: str | None = None
        self.view_mode = "Enhanced"
        self.show_rois = True
        self.latest_frame: np.ndarray | None = None
        self.raw_thumb: np.ndarray | None = None
        self.fps = 0.0
        self.started_at = 0.0
        self._fps_t_prev = 0.0
        self._fps_frames = 0

    def reset(self, cfg: EngineConfig | None = None):
        with self.lock:
            if cfg is not None:
                self.engine.cfg = cfg
            self.engine.quality = self.quality
            self.engine.reset()
            self.error = None
            self.latest_frame = None
            self.raw_thumb = None
            self.fps = 0.0
            self.started_at = time.time()
            self._fps_t_prev = time.perf_counter()
            self._fps_frames = 0

    def update_config(self, *, view_mode: str | None = None, show_rois: bool | None = None, **kwargs):
        with self.lock:
            if view_mode is not None:
                self.view_mode = view_mode
            if show_rois is not None:
                self.show_rois = show_rois
            for k, v in kwargs.items():
                setattr(self.engine.cfg, k, v)

    def process_bgr(
        self,
        frame_bgr: np.ndarray,
        t: float,
        *,
        mirror: bool = True,
        store_preview: bool = False,
    ) -> np.ndarray:
        """Process one BGR frame and return the rendered BGR view."""
        if mirror:
            frame_bgr = cv2.flip(frame_bgr, 1)  # mirror, like a selfie camera
        with self.lock:
            if not self.running:
                self.running = True
                self.started_at = time.time()
                self._fps_t_prev = t
            box, sample, perceived, _ = self.engine.process_frame(frame_bgr, t)
            est = self.engine.latest
            mode, show = self.view_mode, self.show_rois

        if mode == "Privacy":
            view = privacy_view(frame_bgr, box)
        elif mode == "Raw":
            view = frame_bgr
        else:
            view = perceived

        label = f"{est.bpm:.0f} BPM" if est is not None and est.bpm is not None else None
        if show:
            view = draw_overlay(view, box, sample, label)

        self._fps_frames += 1
        dt = t - self._fps_t_prev
        if dt >= 1.0:
            self.fps = self._fps_frames / dt
            self._fps_frames = 0
            self._fps_t_prev = t

        if store_preview:
            rgb = cv2.cvtColor(view, cv2.COLOR_BGR2RGB)
            thumb = cv2.cvtColor(cv2.resize(frame_bgr, (160, 120)), cv2.COLOR_BGR2RGB)
            with self.lock:
                self.latest_frame = rgb
                self.raw_thumb = thumb
        return view

    def snapshot(self) -> dict:
        with self.lock:
            return {
                "frame": None if self.latest_frame is None else self.latest_frame.copy(),
                "raw_thumb": None if self.raw_thumb is None else self.raw_thumb.copy(),
                "estimate": self.engine.latest,
                "history": list(self.engine.history),
                "ab": {k: list(v) for k, v in self.engine.ab.items()},
                "fps": self.fps,
                "running": self.running,
                "error": self.error,
                "elapsed": time.time() - self.started_at if self.running and self.started_at else 0.0,
            }


class CameraWorker(LiveStreamRunner):
    """Background webcam thread for local OpenCV capture."""

    def __init__(self, quality_model=None):
        super().__init__(quality_model)
        self.thread: threading.Thread | None = None

    def start(self, cam_index: int = 0, cfg: EngineConfig | None = None):
        self.stop()
        self.reset(cfg)
        self.running = True
        self.thread = threading.Thread(target=self._loop, args=(cam_index,), daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=3)
        self.thread = None

    def _open(self, idx: int):
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] if sys.platform == "win32" else [cv2.CAP_ANY]
        for be in backends:
            cap = cv2.VideoCapture(idx, be)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                cap.set(cv2.CAP_PROP_FPS, 30)
                ok, _ = cap.read()
                if ok:
                    return cap
            cap.release()
        return None

    def _loop(self, idx: int):
        cap = self._open(idx)
        if cap is None:
            self.error = (
                f"Could not open camera {idx}. Close other apps using the webcam "
                "(Teams, Zoom, Camera app) or try another camera index."
            )
            self.running = False
            return
        self._fps_t_prev = time.perf_counter()
        try:
            while self.running:
                ok, frame = cap.read()
                if not ok:
                    time.sleep(0.01)
                    continue
                self.process_bgr(frame, time.perf_counter(), mirror=True, store_preview=True)
        except Exception as exc:  # surface errors in the UI instead of dying silently
            self.error = f"Camera loop stopped: {exc!r}"
        finally:
            cap.release()
            self.running = False
