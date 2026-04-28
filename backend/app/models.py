from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class BoundingBox:
    x: int
    y: int
    w: int
    h: int

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


@dataclass
class FrameMetrics:
    timestamp: float
    state: str
    raw_state: str
    confidence: float
    attention_score: float
    eye_openness: float
    eye_status: str
    drowsiness_probability: float
    drowsiness_duration: float
    alert_count: int
    perclos: float
    fatigue_index: float
    score: float
    threshold: float
    eye_threshold: float
    probability_threshold: float
    eye_ratio: float
    eye_baseline: float
    calibration_progress: float
    closed_frames: int
    face_detected: bool
    classifier: str
    model_source: str
    decision_source: str
    message: str
    session_active: bool
    fps: float
    detection_latency_ms: float
    temporal_window: int
    false_negative_rate: float
    benchmark_accuracy: float
    eye_boxes: list[dict[str, int]] = field(default_factory=list)
    face_box: dict[str, int] | None = None
    timeline: list[str] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
