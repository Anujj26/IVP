from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    app_title: str = "Driver Drowsiness Detection System"
    app_version: str = "1.0.0"
    default_threshold: float = 48.6603
    eye_proxy_threshold: float = 0.45
    probability_threshold: float = 0.40
    benchmark_accuracy: float = 85.75
    benchmark_false_negative_rate: float = 6.2
    warning_perclos: float = 40.0
    danger_perclos: float = 70.0
    drowsy_streak_seconds: float = 2.4
    smoothing_window: int = 10
    temporal_window: int = 3
    websocket_interval_ms: int = 300
    target_fps: float = 12.0
    frame_width: int = 960
    frame_height: int = 540
    jpeg_quality: int = 82
    default_eye_ratio: float = 0.45
    camera_index: int = field(default_factory=lambda: int(os.getenv("DDD_CAMERA_INDEX", "0")))
    root_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parents[2])
    frontend_dir: Path = field(init=False)
    models_dir: Path = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "frontend_dir", self.root_dir / "frontend")
        object.__setattr__(self, "models_dir", self.root_dir / "backend" / "models")
