from __future__ import annotations

import json
import math
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import urlretrieve

import joblib
import numpy as np

from .config import Settings
from .models import BoundingBox

try:
    import cv2
except ImportError as exc:  # pragma: no cover - dependency guard
    cv2 = None
    CV2_IMPORT_ERROR = exc
else:  # pragma: no cover - imported dependency
    CV2_IMPORT_ERROR = None

try:
    import mediapipe as mp
except ImportError as exc:  # pragma: no cover - dependency guard
    mp = None
    MP_IMPORT_ERROR = exc
else:  # pragma: no cover - imported dependency
    MP_IMPORT_ERROR = None


class DependencyError(RuntimeError):
    """Raised when the machine is missing required runtime packages."""


class IdentityScaler:
    def transform(self, values: np.ndarray) -> np.ndarray:
        return values


@dataclass
class ArtifactBundle:
    model: Any | None
    scaler: Any
    classifier_name: str
    model_source: str
    threshold: float
    probability_threshold: float
    eye_threshold: float
    benchmark_accuracy: float
    false_negative_rate: float


def require_dependencies() -> None:
    if cv2 is None:  # pragma: no cover - dependency guard
        raise DependencyError(
            "OpenCV is not installed in the active Python environment. "
            "Install dependencies from requirements.txt before running the app."
        ) from CV2_IMPORT_ERROR
    if mp is None:  # pragma: no cover - dependency guard
        raise DependencyError(
            "MediaPipe is not installed in the active Python environment. "
            "Install dependencies from requirements.txt before running the app."
        ) from MP_IMPORT_ERROR


class DrowsinessPipeline:
    LEFT_EYE_IDS = (33, 160, 158, 133, 153, 144)
    RIGHT_EYE_IDS = (362, 385, 387, 263, 373, 380)

    def __init__(self, settings: Settings) -> None:
        require_dependencies()
        self.settings = settings
        self.artifacts = self._load_artifacts(settings.models_dir)
        self.face_landmarker = self._create_face_landmarker()
        self._calibration_samples: deque[float] = deque(
            maxlen=max(settings.calibration_frames * 3, settings.calibration_frames + 8)
        )
        self._baseline_ear: float | None = None
        self._closed_streak = 0
        self._last_timestamp_ms = 0

    def reset_session(self) -> None:
        self._calibration_samples.clear()
        self._baseline_ear = None
        self._closed_streak = 0
        self._last_timestamp_ms = 0

    def _ensure_face_landmarker_model(self) -> Path:
        model_path = self.settings.models_dir / "face_landmarker.task"
        if model_path.exists():
            return model_path

        model_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            urlretrieve(self.settings.face_landmarker_model_url, model_path)
        except (OSError, URLError) as exc:
            raise DependencyError(
                "Could not download the MediaPipe face landmarker model. "
                "Connect to the internet once or place face_landmarker.task in backend/models."
            ) from exc
        return model_path

    def _create_face_landmarker(self):
        model_path = self._ensure_face_landmarker_model()
        base_options = mp.tasks.BaseOptions(model_asset_path=str(model_path))
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=self.settings.min_face_detection_confidence,
            min_face_presence_confidence=self.settings.min_face_detection_confidence,
            min_tracking_confidence=self.settings.min_face_tracking_confidence,
        )
        return mp.tasks.vision.FaceLandmarker.create_from_options(options)

    def _load_artifacts(self, models_dir: Path) -> ArtifactBundle:
        model_path = models_dir / "model.joblib"
        scaler_path = models_dir / "scaler.joblib"
        metadata_path = models_dir / "metadata.json"

        if model_path.exists() and scaler_path.exists():
            metadata: dict[str, Any] = {}
            if metadata_path.exists():
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            benchmark_accuracy = float(metadata.get("accuracy", self.settings.benchmark_accuracy))
            if benchmark_accuracy <= 1.0:
                benchmark_accuracy *= 100.0
            return ArtifactBundle(
                model=joblib.load(model_path),
                scaler=joblib.load(scaler_path),
                classifier_name=metadata.get("classifier_name", "Adaptive EAR Export"),
                model_source="artifact",
                threshold=float(metadata.get("default_threshold", self.settings.default_threshold)),
                probability_threshold=float(
                    metadata.get("probability_threshold", self.settings.probability_threshold)
                ),
                eye_threshold=float(
                    metadata.get(
                        "eye_closed_ratio_threshold",
                        metadata.get("eye_proxy_threshold", self.settings.eye_closed_ratio_threshold),
                    )
                ),
                benchmark_accuracy=benchmark_accuracy,
                false_negative_rate=float(
                    metadata.get("false_negative_rate", self.settings.benchmark_false_negative_rate)
                ),
            )

        return ArtifactBundle(
            model=None,
            scaler=IdentityScaler(),
            classifier_name="MediaPipe Face Mesh + Adaptive EAR",
            model_source="adaptive-ear",
            threshold=self.settings.default_threshold,
            probability_threshold=self.settings.probability_threshold,
            eye_threshold=self.settings.eye_closed_ratio_threshold,
            benchmark_accuracy=self.settings.benchmark_accuracy,
            false_negative_rate=self.settings.benchmark_false_negative_rate,
        )

    @staticmethod
    def _clamp(value: float, low: float, high: float) -> float:
        return max(low, min(high, value))

    @staticmethod
    def _distance(a: tuple[int, int], b: tuple[int, int]) -> float:
        return math.hypot(float(a[0] - b[0]), float(a[1] - b[1]))

    @staticmethod
    def _to_pixel(landmark: Any, width: int, height: int) -> tuple[int, int]:
        x = int(round(landmark.x * (width - 1)))
        y = int(round(landmark.y * (height - 1)))
        return (
            max(0, min(width - 1, x)),
            max(0, min(height - 1, y)),
        )

    @staticmethod
    def _box_from_points(points: list[tuple[int, int]], width: int, height: int, pad: int) -> BoundingBox:
        xs = [point[0] for point in points]
        ys = [point[1] for point in points]
        x1 = max(0, min(xs) - pad)
        y1 = max(0, min(ys) - pad)
        x2 = min(width - 1, max(xs) + pad)
        y2 = min(height - 1, max(ys) + pad)
        return BoundingBox(x1, y1, max(1, x2 - x1), max(1, y2 - y1))

    def _extract_landmark_context(self, bgr_image: np.ndarray) -> dict[str, Any]:
        height, width = bgr_image.shape[:2]
        rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = int(time.monotonic() * 1000.0)
        if timestamp_ms <= self._last_timestamp_ms:
            timestamp_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = timestamp_ms
        results = self.face_landmarker.detect_for_video(mp_image, timestamp_ms)

        if not results.face_landmarks:
            features = np.zeros(8, dtype=np.float32)
            return {
                "features": features,
                "face_box": None,
                "eye_boxes": [],
                "average_ear": 0.0,
                "left_ear": 0.0,
                "right_ear": 0.0,
                "eye_width": 0.0,
                "eye_aperture": 0.0,
            }

        face_landmarks = results.face_landmarks[0]
        left_points = [self._to_pixel(face_landmarks[index], width, height) for index in self.LEFT_EYE_IDS]
        right_points = [self._to_pixel(face_landmarks[index], width, height) for index in self.RIGHT_EYE_IDS]
        face_points = [self._to_pixel(landmark, width, height) for landmark in face_landmarks]

        left_ear = self._eye_aspect_ratio(left_points)
        right_ear = self._eye_aspect_ratio(right_points)
        average_ear = float((left_ear + right_ear) / 2.0)
        left_width = self._distance(left_points[0], left_points[3])
        right_width = self._distance(right_points[0], right_points[3])
        left_aperture = (self._distance(left_points[1], left_points[5]) + self._distance(left_points[2], left_points[4])) / 2.0
        right_aperture = (
            self._distance(right_points[1], right_points[5]) + self._distance(right_points[2], right_points[4])
        ) / 2.0
        face_box = self._box_from_points(face_points, width, height, pad=10)
        eye_boxes = [
            self._box_from_points(left_points, width, height, pad=8),
            self._box_from_points(right_points, width, height, pad=8),
        ]
        interocular_distance = self._distance(left_points[0], right_points[3])
        face_span_ratio = interocular_distance / max(float(face_box.w), 1.0)

        features = np.array(
            [
                average_ear,
                float(min(left_ear, right_ear)),
                float(max(left_ear, right_ear)),
                float((left_aperture + right_aperture) / 2.0),
                float(left_width),
                float(right_width),
                float(abs(left_ear - right_ear)),
                float(face_span_ratio),
            ],
            dtype=np.float32,
        )

        return {
            "features": features,
            "face_box": face_box,
            "eye_boxes": eye_boxes,
            "average_ear": average_ear,
            "left_ear": float(left_ear),
            "right_ear": float(right_ear),
            "eye_width": float((left_width + right_width) / 2.0),
            "eye_aperture": float((left_aperture + right_aperture) / 2.0),
        }

    def extract_feature_vector(self, bgr_image: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        context = self._extract_landmark_context(bgr_image)
        return context["features"], context

    @staticmethod
    def _eye_aspect_ratio(points: list[tuple[int, int]]) -> float:
        horizontal = DrowsinessPipeline._distance(points[0], points[3])
        if horizontal <= 1e-6:
            return 0.0
        vertical_a = DrowsinessPipeline._distance(points[1], points[5])
        vertical_b = DrowsinessPipeline._distance(points[2], points[4])
        return float((vertical_a + vertical_b) / (2.0 * horizontal))

    def _estimate_baseline(self) -> float:
        samples = sorted(self._calibration_samples)
        if not samples:
            return self.settings.default_open_ear
        upper_start = max(0, int(len(samples) * 0.45))
        upper_band = samples[upper_start:] or samples
        return float(np.median(upper_band))

    def _update_baseline(self, average_ear: float) -> tuple[float, float]:
        if average_ear >= self.settings.minimum_open_ear:
            self._calibration_samples.append(average_ear)

        if self._calibration_samples:
            candidate = self._estimate_baseline()
            if self._baseline_ear is None:
                self._baseline_ear = candidate
            elif average_ear >= max(self.settings.minimum_open_ear, self._baseline_ear * self.settings.eye_warning_ratio_threshold):
                alpha = self.settings.baseline_smoothing
                self._baseline_ear = ((1.0 - alpha) * self._baseline_ear) + (alpha * candidate)

        baseline = max(self._baseline_ear or self.settings.default_open_ear, self.settings.minimum_open_ear)
        progress = self._clamp(len(self._calibration_samples) / max(self.settings.calibration_frames, 1), 0.0, 1.0)
        return baseline, progress * 100.0

    def _blend_model_probability(self, features: np.ndarray, heuristic_probability: float) -> tuple[float, str, str]:
        if self.artifacts.model is None:
            return heuristic_probability, self.artifacts.classifier_name, "MediaPipe Face Mesh + adaptive EAR"

        transformed = self.artifacts.scaler.transform(features.reshape(1, -1))
        probabilities = self.artifacts.model.predict_proba(transformed)[0]
        model_probability = float(probabilities[1])
        combined_probability = self._clamp((heuristic_probability * 0.7) + (model_probability * 0.3), 0.0, 1.0)
        return (
            combined_probability,
            f"{self.artifacts.classifier_name} + Adaptive EAR Gate",
            f"Adaptive EAR gate + model probability > {self.artifacts.probability_threshold:.2f}",
        )

    def _eye_status(self, face_detected: bool, calibration_progress: float, eye_ratio: float, closed_frames: int) -> str:
        if not face_detected:
            return "Face Lost"
        if closed_frames >= self.settings.closed_confirm_frames:
            return "Closed"
        if eye_ratio < self.settings.eye_warning_ratio_threshold:
            return "Narrowing"
        if calibration_progress < 100.0:
            return "Calibrating"
        return "Open"

    def analyze_frame(self, frame: np.ndarray) -> dict[str, Any]:
        started = time.perf_counter()
        features, context = self.extract_feature_vector(frame)
        now = time.time()

        if context["face_box"] is None:
            self._closed_streak = 0
            latency_ms = (time.perf_counter() - started) * 1000.0
            return {
                "timestamp": now,
                "raw_state": "alert",
                "confidence": 0.0,
                "drowsiness_probability": 0.0,
                "attention_score": 0.0,
                "eye_openness": 0.0,
                "eye_status": "Face Lost",
                "score": 0.0,
                "threshold": float(self.artifacts.threshold),
                "eye_threshold": float(self.artifacts.eye_threshold),
                "probability_threshold": float(self.artifacts.probability_threshold),
                "eye_ratio": 0.0,
                "eye_baseline": float(self._baseline_ear or self.settings.default_open_ear),
                "calibration_progress": 0.0 if self._baseline_ear is None else 100.0,
                "closed_frames": 0,
                "face_detected": False,
                "face_box": None,
                "eye_boxes": [],
                "classifier": self.artifacts.classifier_name,
                "model_source": self.artifacts.model_source,
                "decision_source": "Waiting for a stable face track",
                "benchmark_accuracy": self.artifacts.benchmark_accuracy,
                "false_negative_rate": self.artifacts.false_negative_rate,
                "latency_ms": latency_ms,
            }

        baseline_ear, calibration_progress = self._update_baseline(context["average_ear"])
        eye_ratio = self._clamp(context["average_ear"] / max(baseline_ear, 1e-6), 0.0, 1.2)
        closed_threshold_ear = max(self.settings.absolute_ear_floor, baseline_ear * self.artifacts.eye_threshold)
        warning_threshold_ear = max(self.settings.absolute_ear_floor + 0.02, baseline_ear * self.settings.eye_warning_ratio_threshold)
        closed_candidate = context["average_ear"] <= closed_threshold_ear

        if closed_candidate:
            self._closed_streak += 1
        else:
            self._closed_streak = 0

        confirmed_closed = self._closed_streak >= self.settings.closed_confirm_frames
        narrowing = context["average_ear"] <= warning_threshold_ear
        closure_severity = self._clamp((warning_threshold_ear - context["average_ear"]) / max(warning_threshold_ear, 1e-6), 0.0, 1.0)
        streak_factor = self._clamp(self._closed_streak / max(self.settings.closed_confirm_frames + 2, 1), 0.0, 1.0)
        heuristic_probability = self._clamp((closure_severity * 0.72) + (streak_factor * 0.28), 0.0, 1.0)

        if confirmed_closed:
            heuristic_probability = max(heuristic_probability, 0.78 + (0.22 * closure_severity))
        elif narrowing:
            heuristic_probability = max(heuristic_probability, 0.28 + (0.34 * closure_severity))
        else:
            heuristic_probability = min(heuristic_probability, max(0.0, 1.0 - eye_ratio))

        combined_probability, classifier_name, decision_source = self._blend_model_probability(features, heuristic_probability)
        prediction = confirmed_closed or (
            combined_probability >= self.artifacts.probability_threshold and narrowing
        )

        if calibration_progress < 55.0 and not confirmed_closed:
            prediction = False

        if prediction:
            confidence = 55.0 + (45.0 * max(closure_severity, streak_factor))
        else:
            open_margin = self._clamp(
                (context["average_ear"] - closed_threshold_ear) / max(baseline_ear - closed_threshold_ear, 1e-6),
                0.0,
                1.0,
            )
            confidence = 50.0 + (50.0 * open_margin)

        eye_openness = self._clamp(eye_ratio * 100.0, 0.0, 100.0)
        attention_score = self._clamp((eye_openness * 0.72) + ((1.0 - combined_probability) * 28.0), 0.0, 100.0)
        raw_state = "drowsy" if prediction else "alert"
        latency_ms = (time.perf_counter() - started) * 1000.0

        return {
            "timestamp": now,
            "raw_state": raw_state,
            "confidence": self._clamp(confidence, 0.0, 100.0),
            "drowsiness_probability": combined_probability * 100.0,
            "attention_score": attention_score,
            "eye_openness": eye_openness,
            "eye_status": self._eye_status(True, calibration_progress, eye_ratio, self._closed_streak),
            "score": float(context["average_ear"]),
            "threshold": float(self.artifacts.threshold),
            "eye_threshold": float(self.artifacts.eye_threshold),
            "probability_threshold": float(self.artifacts.probability_threshold),
            "eye_ratio": eye_ratio,
            "eye_baseline": baseline_ear,
            "calibration_progress": calibration_progress,
            "closed_frames": self._closed_streak,
            "face_detected": True,
            "face_box": context["face_box"],
            "eye_boxes": context["eye_boxes"],
            "classifier": classifier_name,
            "model_source": self.artifacts.model_source,
            "decision_source": decision_source,
            "benchmark_accuracy": self.artifacts.benchmark_accuracy,
            "false_negative_rate": self.artifacts.false_negative_rate,
            "latency_ms": latency_ms,
        }

    def annotate_frame(self, frame: np.ndarray, metrics: dict[str, Any]) -> np.ndarray:
        annotated = frame.copy()
        state = metrics["state"]
        if state == "drowsy":
            accent = (52, 52, 235)
        elif state == "warning":
            accent = (0, 186, 255)
        elif state == "starting":
            accent = (176, 129, 43)
        else:
            accent = (255, 162, 0)

        if metrics.get("face_box"):
            face_box = metrics["face_box"]
            cv2.rectangle(
                annotated,
                (face_box["x"], face_box["y"]),
                (face_box["x"] + face_box["w"], face_box["y"] + face_box["h"]),
                accent,
                2,
            )

        for eye_box in metrics.get("eye_boxes", []):
            cv2.rectangle(
                annotated,
                (eye_box["x"], eye_box["y"]),
                (eye_box["x"] + eye_box["w"], eye_box["y"] + eye_box["h"]),
                (54, 244, 200),
                2,
            )

        overlay = annotated.copy()
        cv2.rectangle(overlay, (0, 0), (annotated.shape[1], 118), accent, -1)
        cv2.addWeighted(overlay, 0.22, annotated, 0.78, 0, annotated)

        cv2.putText(
            annotated,
            state.upper(),
            (24, 44),
            cv2.FONT_HERSHEY_DUPLEX,
            1.1,
            (245, 247, 250),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            annotated,
            f"Eye openness {metrics['eye_openness']:.0f}%  |  {metrics['eye_status']}",
            (24, 74),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (245, 247, 250),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            annotated,
            (
                f"Closed {metrics['closed_frames']} fr  |  "
                f"PERCLOS {metrics['perclos']:.0f}%  |  "
                f"Cal {metrics['calibration_progress']:.0f}%"
            ),
            (24, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (245, 247, 250),
            1,
            cv2.LINE_AA,
        )

        footer_y = annotated.shape[0] - 24
        bar_width = int((metrics["attention_score"] / 100.0) * max(annotated.shape[1] - 48, 1))
        cv2.rectangle(annotated, (24, footer_y - 10), (annotated.shape[1] - 24, footer_y + 6), (36, 45, 64), -1)
        cv2.rectangle(annotated, (24, footer_y - 10), (24 + bar_width, footer_y + 6), accent, -1)

        if state == "drowsy":
            danger_overlay = annotated.copy()
            cv2.rectangle(danger_overlay, (0, 124), (annotated.shape[1], 170), (26, 40, 255), -1)
            cv2.addWeighted(danger_overlay, 0.18, annotated, 0.82, 0, annotated)
            cv2.putText(
                annotated,
                "Eyes remained closed past blink duration. Pull over safely.",
                (24, 154),
                cv2.FONT_HERSHEY_DUPLEX,
                0.66,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        return annotated

    def encode_frame(self, frame: np.ndarray) -> bytes:
        ok, buffer = cv2.imencode(
            ".jpg",
            frame,
            [int(cv2.IMWRITE_JPEG_QUALITY), int(self.settings.jpeg_quality)],
        )
        if not ok:
            raise RuntimeError("Failed to encode webcam frame.")
        return buffer.tobytes()
