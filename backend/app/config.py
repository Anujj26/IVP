from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    app_title: str = "Driver Drowsiness Detection System"
    app_version: str = "1.1.0"
    default_threshold: float = 0.72
    eye_closed_ratio_threshold: float = 0.72
    eye_warning_ratio_threshold: float = 0.82
    probability_threshold: float = 0.55
    default_open_ear: float = 0.30
    minimum_open_ear: float = 0.20
    absolute_ear_floor: float = 0.17
    calibration_frames: int = 20
    baseline_smoothing: float = 0.08
    closed_confirm_frames: int = 3
    benchmark_accuracy: float = 0.0
    benchmark_false_negative_rate: float = 0.0
    warning_perclos: float = 28.0
    danger_perclos: float = 42.0
    drowsy_streak_seconds: float = 1.4
    smoothing_window: int = 36
    temporal_window: int = 5
    websocket_interval_ms: int = 300
    target_fps: float = 12.0
    frame_width: int = 960
    frame_height: int = 540
    jpeg_quality: int = 82
    min_face_detection_confidence: float = 0.55
    min_face_tracking_confidence: float = 0.55
    face_landmarker_model_url: str = (
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
        "face_landmarker/float16/latest/face_landmarker.task"
    )
    camera_index: int = field(default_factory=lambda: int(os.getenv("DDD_CAMERA_INDEX", "0")))
    root_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parents[2])
    frontend_dir: Path = field(init=False)
    models_dir: Path = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "frontend_dir", self.root_dir / "frontend")
        object.__setattr__(self, "models_dir", self.root_dir / "backend" / "models")
