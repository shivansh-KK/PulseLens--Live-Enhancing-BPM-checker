"""WebRTC video processor for browser-side webcam streaming in deployed apps."""
from __future__ import annotations

import time

import av
from streamlit_webrtc import VideoProcessorBase

from rppg.camera import LiveStreamRunner
from rppg.engine import EngineConfig


class WebRTCRPPGProcessor(VideoProcessorBase):
    """Per-session WebRTC frame callback wrapping ``LiveStreamRunner``."""

    def __init__(
        self,
        quality_model=None,
        cfg: EngineConfig | None = None,
        view_mode: str = "Enhanced",
        show_rois: bool = True,
    ):
        self.runner = LiveStreamRunner(quality_model)
        self.runner.reset(cfg)
        self.runner.view_mode = view_mode
        self.runner.show_rois = show_rois
        self.runner.running = True

    def update_settings(self, *, view_mode: str, show_rois: bool, **cfg_kwargs):
        self.runner.update_config(view_mode=view_mode, show_rois=show_rois, **cfg_kwargs)

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img_bgr = frame.to_ndarray(format="bgr24")
        view_bgr = self.runner.process_bgr(img_bgr, time.perf_counter(), mirror=True, store_preview=False)
        return av.VideoFrame.from_ndarray(view_bgr, format="bgr24")

    def snapshot(self) -> dict:
        return self.runner.snapshot()

    def on_ended(self):
        self.runner.running = False
