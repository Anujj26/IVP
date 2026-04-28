from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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


class DependencyError(RuntimeError):
    """Raised when the machine is missing required runtime packages."""


class IdentityScaler:
    def transform(self, values: np.ndarray) -> np.ndarray:
        return values


class NotebookHeuristicModel:
    """Fallback model when exported notebook artifacts are not available."""

    def __init__(self, eye_threshold: float) -> None:
        self.eye_threshold = eye_threshold

    def predict_proba(self, values: np.ndarray) -> np.ndarray:
        scores = np.asarray(values, dtype=np.float32)
        eye_proxy = scores[:, 6]
        below_threshold = eye_proxy < self.eye_threshold
        drowsy_probability = np.where(
            below_threshold,
            0.5 + 0.5 * np.clip((self.eye_threshold - eye_proxy) / max(self.eye_threshold, 1e-6), 0.0, 1.0),
            0.5 - 0.5 * np.clip((eye_proxy - self.eye_threshold) / np.maximum(eye_proxy, 1e-6), 0.0, 1.0),
        )
        drowsy_probability = np.clip(drowsy_probability, 0.02, 0.98)
        return np.column_stack((1.0 - drowsy_probability, drowsy_probability))

    def predict(self, values: np.ndarray) -> np.ndarray:
        scores = np.asarray(values, dtype=np.float32)
        return (scores[:, 6] < self.eye_threshold).astype(int)


@dataclass
class ArtifactBundle:
    model: Any
    scaler: Any
    classifier_name: str
    model_source: str
    threshold: float
    probability_threshold: float
    eye_threshold: float
    benchmark_accuracy: float
    false_negative_rate: float


def require_cv2() -> None:
    if cv2 is None:  # pragma: no cover - dependency guard
        raise DependencyError(
            "OpenCV is not installed in the active Python environment. "
            "Install dependencies from requirements.txt before running the app."
        ) from CV2_IMPORT_ERROR


class DrowsinessPipeline:
    def __init__(self, settings: Settings) -> None:
        require_cv2()
        self.settings = settings
        self.artifacts = self._load_artifacts(settings.models_dir)
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self.eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_eye.xml"
        )
        if self.face_cascade.empty() or self.eye_cascade.empty():
            raise DependencyError("Failed to load OpenCV Haar cascades.")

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
                classifier_name=metadata.get("classifier_name", "Notebook Export"),
                model_source="artifact",
                threshold=float(metadata.get("default_threshold", self.settings.default_threshold)),
                probability_threshold=float(
                    metadata.get("probability_threshold", self.settings.probability_threshold)
                ),
                eye_threshold=float(metadata.get("eye_proxy_threshold", self.settings.eye_proxy_threshold)),
                benchmark_accuracy=benchmark_accuracy,
                false_negative_rate=float(
                    metadata.get("false_negative_rate", self.settings.benchmark_false_negative_rate)
                ),
            )

        return ArtifactBundle(
            model=NotebookHeuristicModel(self.settings.eye_proxy_threshold),
            scaler=IdentityScaler(),
            classifier_name="Eye Proxy Threshold Fallback",
            model_source="fallback",
            threshold=self.settings.default_threshold,
            probability_threshold=self.settings.probability_threshold,
            eye_threshold=self.settings.eye_proxy_threshold,
            benchmark_accuracy=self.settings.benchmark_accuracy,
            false_negative_rate=self.settings.benchmark_false_negative_rate,
        )

    @staticmethod
    def stage_grayscale(bgr: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr.copy()

    @staticmethod
    def stage_clahe(gray: np.ndarray, clip: float = 2.0, grid: tuple[int, int] = (4, 4)) -> np.ndarray:
        return cv2.createCLAHE(clipLimit=clip, tileGridSize=grid).apply(gray)

    @staticmethod
    def stage_smooth(gray: np.ndarray, ksize: int = 5, sigma: float = 1.0) -> np.ndarray:
        return cv2.GaussianBlur(gray, (ksize, ksize), sigma)

    @staticmethod
    def stage_high_boost(smooth: np.ndarray, factor: float = 1.5) -> np.ndarray:
        low_pass = cv2.GaussianBlur(smooth, (5, 5), 1.0)
        high_boost = cv2.addWeighted(smooth, factor, low_pass, -(factor - 1.0), 0)
        return np.clip(high_boost, 0, 255).astype(np.uint8)

    @staticmethod
    def stage_sobel(gray: np.ndarray) -> np.ndarray:
        gx = cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
        magnitude = cv2.normalize(np.sqrt(gx**2 + gy**2), None, 0, 255, cv2.NORM_MINMAX)
        return magnitude.astype(np.uint8)

    @staticmethod
    def stage_prewitt(gray: np.ndarray) -> np.ndarray:
        kernel_x = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]], dtype=np.float32)
        kernel_y = kernel_x.T
        gx = cv2.filter2D(gray.astype(np.float32), -1, kernel_x)
        gy = cv2.filter2D(gray.astype(np.float32), -1, kernel_y)
        magnitude = cv2.normalize(np.sqrt(gx**2 + gy**2), None, 0, 255, cv2.NORM_MINMAX)
        return magnitude.astype(np.uint8)

    @staticmethod
    def stage_robert(gray: np.ndarray) -> np.ndarray:
        kernel_a = np.array([[1, 0], [0, -1]], dtype=np.float32)
        kernel_b = np.array([[0, 1], [-1, 0]], dtype=np.float32)
        g1 = cv2.filter2D(gray.astype(np.float32), -1, kernel_a)
        g2 = cv2.filter2D(gray.astype(np.float32), -1, kernel_b)
        magnitude = cv2.normalize(np.abs(g1) + np.abs(g2), None, 0, 255, cv2.NORM_MINMAX)
        return magnitude.astype(np.uint8)

    def extract_eyes(
        self, bgr_image: np.ndarray
    ) -> tuple[list[dict[str, Any]], BoundingBox | None, list[BoundingBox]]:
        gray = self.stage_grayscale(bgr_image)
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(80, 80))

        face_box: BoundingBox | None = None
        eye_boxes: list[BoundingBox] = []
        eye_regions: list[dict[str, Any]] = []

        if len(faces) > 0:
            x, y, w, h = max(faces, key=lambda box: box[2] * box[3])
            face_box = BoundingBox(int(x), int(y), int(w), int(h))
            roi_gray = gray[y : y + h, x : x + w]
            roi_bgr = bgr_image[y : y + h, x : x + w]
            detections = self.eye_cascade.detectMultiScale(roi_gray, 1.05, 3, minSize=(24, 24))
            detections = sorted(detections, key=lambda box: (box[1], box[0]))

            for ex, ey, ew, eh in detections[:2]:
                crop = roi_bgr[ey : ey + eh, ex : ex + ew]
                if crop.size == 0:
                    continue
                eye_box = BoundingBox(int(x + ex), int(y + ey), int(ew), int(eh))
                eye_boxes.append(eye_box)
                eye_regions.append(
                    {
                        "crop": cv2.resize(crop, (64, 64)),
                        "box": eye_box,
                    }
                )

        if not eye_regions:
            height, width = bgr_image.shape[:2]
            fallback_crop = bgr_image[: max(height // 2, 1), :width]
            eye_regions.append(
                {
                    "crop": cv2.resize(fallback_crop, (64, 64)),
                    "box": None,
                }
            )

        return eye_regions, face_box, eye_boxes

    def full_pipeline(self, bgr_image: np.ndarray) -> tuple[list[dict[str, Any]], BoundingBox | None, list[BoundingBox]]:
        eye_regions, face_box, eye_boxes = self.extract_eyes(bgr_image)
        stages: list[dict[str, Any]] = []

        for eye_region in eye_regions:
            eye_crop = eye_region["crop"]
            gray = self.stage_grayscale(eye_crop)
            clahe = self.stage_clahe(gray)
            smooth = self.stage_smooth(clahe)
            high_boost = self.stage_high_boost(smooth)
            sobel = self.stage_sobel(high_boost)
            prewitt = self.stage_prewitt(high_boost)
            robert = self.stage_robert(high_boost)
            eye_proxy = float(np.clip(np.mean(gray) / 255.0, 0.0, 1.0))
            stages.append(
                {
                    "eye": eye_crop,
                    "gray": gray,
                    "clahe": clahe,
                    "smooth": smooth,
                    "high_boost": high_boost,
                    "sobel": sobel,
                    "prewitt": prewitt,
                    "robert": robert,
                    "ear": eye_proxy,
                }
            )

        return stages, face_box, eye_boxes

    def extract_feature_vector(self, bgr_image: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        stages, face_box, eye_boxes = self.full_pipeline(bgr_image)
        if not stages:
            features = np.zeros(8, dtype=np.float32)
            return features, {"stages": [], "face_box": face_box, "eye_boxes": eye_boxes}

        sobel_means, prewitt_means, ears = [], [], []
        clahe_means, clahe_stds, sobel_stds, sobel_p75s = [], [], [], []

        for stage in stages:
            sobel_means.append(float(np.mean(stage["sobel"])))
            sobel_stds.append(float(np.std(stage["sobel"])))
            sobel_p75s.append(float(np.percentile(stage["sobel"], 75)))
            prewitt_means.append(float(np.mean(stage["prewitt"])))
            clahe_means.append(float(np.mean(stage["clahe"])))
            clahe_stds.append(float(np.std(stage["clahe"])))
            ears.append(float(stage["ear"]))

        feature_vector = np.array(
            [
                np.mean(sobel_means),
                np.mean(sobel_stds),
                np.mean(clahe_means),
                np.mean(clahe_stds),
                np.mean(sobel_p75s),
                np.mean(prewitt_means),
                np.mean(ears),
                np.mean(sobel_means),
            ],
            dtype=np.float32,
        )
        return feature_vector, {"stages": stages, "face_box": face_box, "eye_boxes": eye_boxes}

    @staticmethod
    def _clamp(value: float, low: float, high: float) -> float:
        return max(low, min(high, value))

    def _eye_openness(self, ear_proxy: float) -> float:
        return self._clamp(ear_proxy, 0.0, 1.0)

    def _eye_status(self, openness: float) -> str:
        if openness < self.artifacts.eye_threshold - 0.02:
            return "Low"
        if openness < self.artifacts.eye_threshold + 0.02:
            return "Borderline"
        return "Stable"

    def analyze_frame(self, frame: np.ndarray) -> dict[str, Any]:
        started = time.perf_counter()
        features, context = self.extract_feature_vector(frame)
        transformed = self.artifacts.scaler.transform(features.reshape(1, -1))
        probabilities = self.artifacts.model.predict_proba(transformed)[0]
        drowsy_probability = float(probabilities[1])
        eye_openness = self._eye_openness(float(features[6]))
        if self.artifacts.model_source == "artifact":
            prediction = int(drowsy_probability > self.artifacts.probability_threshold)
            if prediction == 1:
                confidence = (drowsy_probability - self.artifacts.probability_threshold) / max(
                    1.0 - self.artifacts.probability_threshold, 1e-6
                )
            else:
                confidence = (self.artifacts.probability_threshold - drowsy_probability) / max(
                    self.artifacts.probability_threshold, 1e-6
                )
            decision_source = f"GBM probability > {self.artifacts.probability_threshold:.2f}"
        else:
            prediction = int(eye_openness < self.artifacts.eye_threshold)
            if prediction == 1:
                confidence = (self.artifacts.eye_threshold - eye_openness) / max(self.artifacts.eye_threshold, 1e-6)
            else:
                confidence = (eye_openness - self.artifacts.eye_threshold) / max(eye_openness, 1e-6)
            decision_source = f"Eye proxy < {self.artifacts.eye_threshold:.2f}"

        confidence = self._clamp(confidence, 0.0, 1.0)
        eye_signal_score = self._clamp((eye_openness / 0.65) * 100.0, 0.0, 100.0)
        probability_score = self._clamp((1.0 - drowsy_probability) * 100.0, 0.0, 100.0)
        attention_score = eye_signal_score if self.artifacts.model_source == "fallback" else (
            (eye_signal_score * 0.55) + (probability_score * 0.45)
        )
        raw_state = "drowsy" if prediction == 1 else "alert"
        latency_ms = (time.perf_counter() - started) * 1000.0

        return {
            "timestamp": time.time(),
            "raw_state": raw_state,
            "confidence": confidence * 100.0,
            "drowsiness_probability": drowsy_probability * 100.0,
            "attention_score": attention_score,
            "eye_openness": eye_openness * 100.0,
            "eye_status": self._eye_status(eye_openness),
            "score": float(features[0]),
            "threshold": float(self.artifacts.threshold),
            "eye_threshold": float(self.artifacts.eye_threshold),
            "probability_threshold": float(self.artifacts.probability_threshold),
            "face_detected": context["face_box"] is not None,
            "face_box": context["face_box"],
            "eye_boxes": context["eye_boxes"],
            "classifier": self.artifacts.classifier_name,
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
        cv2.rectangle(overlay, (0, 0), (annotated.shape[1], 110), accent, -1)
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
            f"Eye proxy {metrics['eye_openness']:.0f}%  |  {metrics['eye_status']}",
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
                f"P(drowsy) {metrics['drowsiness_probability']:.0f}%  |  "
                f"PERCLOS {metrics['perclos']:.0f}%  |  Smooth {metrics['temporal_window']}"
            ),
            (24, 98),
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
            cv2.rectangle(danger_overlay, (0, 116), (annotated.shape[1], 162), (26, 40, 255), -1)
            cv2.addWeighted(danger_overlay, 0.18, annotated, 0.82, 0, annotated)
            cv2.putText(
                annotated,
                "High fatigue detected. Pull over safely.",
                (24, 146),
                cv2.FONT_HERSHEY_DUPLEX,
                0.72,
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
