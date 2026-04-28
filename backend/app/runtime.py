from __future__ import annotations

import os
import threading
import time
from collections import deque
from typing import Any

from .config import Settings
from .models import FrameMetrics
from .pipeline import DependencyError, DrowsinessPipeline, cv2


class MonitoringRuntime:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._running = False
        self._pipeline: DrowsinessPipeline | None = None
        self._latest_jpeg: bytes | None = None
        self._latest_metrics = FrameMetrics(
            timestamp=time.time(),
            state="idle",
            raw_state="idle",
            confidence=0.0,
            attention_score=0.0,
            eye_openness=0.0,
            eye_status="Unavailable",
            drowsiness_probability=0.0,
            drowsiness_duration=0.0,
            alert_count=0,
            perclos=0.0,
            fatigue_index=0.0,
            score=0.0,
            threshold=settings.default_threshold,
            eye_threshold=settings.eye_closed_ratio_threshold,
            probability_threshold=settings.probability_threshold,
            eye_ratio=0.0,
            eye_baseline=settings.default_open_ear,
            calibration_progress=0.0,
            closed_frames=0,
            face_detected=False,
            classifier="Pending",
            model_source="pending",
            decision_source="Pending",
            message="Monitoring is idle.",
            session_active=False,
            fps=0.0,
            detection_latency_ms=0.0,
            temporal_window=settings.temporal_window,
            false_negative_rate=settings.benchmark_false_negative_rate,
            benchmark_accuracy=settings.benchmark_accuracy,
        )
        self._history: deque[int] = deque(maxlen=settings.smoothing_window)
        self._majority_history: deque[int] = deque(maxlen=settings.temporal_window)
        self._timeline: deque[str] = deque(maxlen=36)
        self._alert_count = 0
        self._drowsy_started_at: float | None = None
        self._last_drowsy_flag = False
        self._frame_times: deque[float] = deque(maxlen=24)

    def _ensure_pipeline(self) -> DrowsinessPipeline:
        if self._pipeline is None:
            self._pipeline = DrowsinessPipeline(self.settings)
        return self._pipeline

    def start(self) -> dict[str, Any]:
        with self._lock:
            if self._running:
                return self.snapshot()
            if self._pipeline is not None:
                self._pipeline.reset_session()
            self._running = True
            self._history.clear()
            self._majority_history.clear()
            self._timeline.clear()
            self._alert_count = 0
            self._drowsy_started_at = None
            self._last_drowsy_flag = False
            self._frame_times.clear()
            self._latest_metrics.timestamp = time.time()
            self._latest_metrics.state = "starting"
            self._latest_metrics.raw_state = "starting"
            self._latest_metrics.message = "Initializing webcam and calibrating the driver eye baseline..."
            self._latest_metrics.error = None
            self._latest_metrics.session_active = False
            self._latest_metrics.timeline = []
            self._thread = threading.Thread(target=self._capture_loop, name="drowsiness-monitor", daemon=True)
            self._thread.start()
        return self.snapshot()

    def stop(self) -> dict[str, Any]:
        with self._lock:
            self._running = False
        thread = self._thread
        if thread and thread.is_alive():
            thread.join(timeout=2.0)
        with self._lock:
            self._thread = None
            self._latest_metrics.session_active = False
            if self._latest_metrics.state != "error":
                self._latest_metrics.state = "idle"
                self._latest_metrics.raw_state = "idle"
                self._latest_metrics.message = "Monitoring stopped."
        return self.snapshot()

    def is_running(self) -> bool:
        with self._lock:
            return self._running

    def latest_frame(self) -> bytes | None:
        with self._lock:
            return self._latest_jpeg

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return self._latest_metrics.to_dict()

    def _set_error(self, message: str) -> None:
        with self._lock:
            self._latest_metrics.timestamp = time.time()
            self._latest_metrics.state = "error"
            self._latest_metrics.raw_state = "error"
            self._latest_metrics.message = message
            self._latest_metrics.error = message
            self._latest_metrics.session_active = False
            self._running = False

    def _derive_state(self, analysis: dict[str, Any], is_drowsy: bool, perclos: float, drowsiness_duration: float) -> str:
        if not analysis["face_detected"]:
            return "warning"
        if analysis["calibration_progress"] < 100.0 and not is_drowsy:
            return "starting"
        if perclos >= self.settings.danger_perclos or drowsiness_duration >= self.settings.drowsy_streak_seconds:
            return "drowsy"
        if is_drowsy or perclos >= self.settings.warning_perclos:
            return "warning"
        return "alert"

    def _message_for_state(self, state: str, analysis: dict[str, Any]) -> str:
        if not analysis["face_detected"]:
            return "Face tracking is lost. Center your face and keep both eyes visible."
        if state == "starting":
            progress = int(round(analysis["calibration_progress"]))
            return f"Calibrating your open-eye baseline. Hold a natural forward gaze ({progress}% complete)."
        if state == "drowsy":
            return "Eyes have stayed closed beyond normal blink timing. Trigger an alert now."
        if state == "warning":
            return "Repeated or prolonged eye closure is building fatigue risk. Stay attentive."
        return "Eyes are open and stable, and the calibrated signal is in the safe zone."

    def _compute_fps(self, now: float) -> float:
        self._frame_times.append(now)
        if len(self._frame_times) < 2:
            return 0.0
        elapsed = self._frame_times[-1] - self._frame_times[0]
        if elapsed <= 0:
            return 0.0
        return (len(self._frame_times) - 1) / elapsed

    def _open_capture(self):
        backend_candidates: list[tuple[str, int | None]] = [("default", None)]
        if os.name == "nt":
            backend_candidates = [
                ("CAP_DSHOW", getattr(cv2, "CAP_DSHOW", None)),
                ("CAP_MSMF", getattr(cv2, "CAP_MSMF", None)),
                ("default", None),
            ]

        for backend_name, backend_flag in backend_candidates:
            if backend_flag is None and backend_name != "default":
                continue

            capture = (
                cv2.VideoCapture(self.settings.camera_index)
                if backend_flag is None
                else cv2.VideoCapture(self.settings.camera_index, backend_flag)
            )
            if not capture.isOpened():
                capture.release()
                continue

            capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.settings.frame_width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.settings.frame_height)

            warmed = False
            for _ in range(15):
                ok, frame = capture.read()
                if ok and frame is not None:
                    warmed = True
                    break
                time.sleep(0.1)

            if warmed:
                return capture, backend_name

            capture.release()

        return None, None

    def _update_metrics(self, analysis: dict[str, Any]) -> dict[str, Any]:
        now = analysis["timestamp"]
        raw_is_drowsy = analysis["raw_state"] == "drowsy"
        self._majority_history.append(1 if raw_is_drowsy else 0)
        smoothed_is_drowsy = sum(self._majority_history) > (len(self._majority_history) // 2)
        self._history.append(1 if smoothed_is_drowsy else 0)
        perclos = sum(self._history) / max(len(self._history), 1) * 100.0

        if smoothed_is_drowsy:
            if self._drowsy_started_at is None:
                self._drowsy_started_at = now
            if not self._last_drowsy_flag:
                self._alert_count += 1
        else:
            self._drowsy_started_at = None

        drowsiness_duration = 0.0 if self._drowsy_started_at is None else now - self._drowsy_started_at
        state = self._derive_state(analysis, smoothed_is_drowsy, perclos, drowsiness_duration)
        self._timeline.append(state)
        fatigue_index = min(100.0, (analysis["drowsiness_probability"] * 0.50) + (perclos * 0.50))
        attention_score = max(0.0, analysis["attention_score"] - (perclos * 0.10))
        fps = self._compute_fps(now)

        metrics = FrameMetrics(
            timestamp=now,
            state=state,
            raw_state=analysis["raw_state"],
            confidence=analysis["confidence"],
            attention_score=attention_score,
            eye_openness=analysis["eye_openness"],
            eye_status=analysis["eye_status"],
            drowsiness_probability=analysis["drowsiness_probability"],
            drowsiness_duration=drowsiness_duration,
            alert_count=self._alert_count,
            perclos=perclos,
            fatigue_index=fatigue_index,
            score=analysis["score"],
            threshold=analysis["threshold"],
            eye_threshold=analysis["eye_threshold"],
            probability_threshold=analysis["probability_threshold"],
            eye_ratio=analysis["eye_ratio"],
            eye_baseline=analysis["eye_baseline"],
            calibration_progress=analysis["calibration_progress"],
            closed_frames=analysis["closed_frames"],
            face_detected=analysis["face_detected"],
            classifier=analysis["classifier"],
            model_source=analysis["model_source"],
            decision_source=analysis["decision_source"],
            message=self._message_for_state(state, analysis),
            session_active=True,
            fps=fps,
            detection_latency_ms=analysis["latency_ms"],
            temporal_window=self.settings.temporal_window,
            false_negative_rate=analysis["false_negative_rate"],
            benchmark_accuracy=analysis["benchmark_accuracy"],
            eye_boxes=[box.to_dict() for box in analysis["eye_boxes"]],
            face_box=analysis["face_box"].to_dict() if analysis["face_box"] else None,
            timeline=list(self._timeline),
        )
        self._last_drowsy_flag = smoothed_is_drowsy
        return metrics.to_dict()

    def _capture_loop(self) -> None:
        try:
            pipeline = self._ensure_pipeline()
        except DependencyError as exc:
            self._set_error(str(exc))
            return

        capture, backend_name = self._open_capture()
        if capture is None:
            self._set_error(
                f"Could not open webcam index {self.settings.camera_index}. "
                "Check camera permissions or change DDD_CAMERA_INDEX."
            )
            return

        with self._lock:
            self._latest_metrics.message = f"Camera connected via {backend_name}. Starting live inference..."

        frame_interval = 1.0 / max(self.settings.target_fps, 1.0)

        try:
            while self.is_running():
                loop_started = time.perf_counter()
                ok, frame = capture.read()
                if not ok:
                    self._set_error("Failed to read a frame from the webcam.")
                    break

                analysis = pipeline.analyze_frame(frame)
                metrics = self._update_metrics(analysis)
                annotated = pipeline.annotate_frame(frame, metrics)
                encoded = pipeline.encode_frame(annotated)

                with self._lock:
                    self._latest_jpeg = encoded
                    self._latest_metrics = FrameMetrics(**metrics)

                sleep_for = frame_interval - (time.perf_counter() - loop_started)
                if sleep_for > 0:
                    time.sleep(sleep_for)
        except Exception as exc:  # pragma: no cover - defensive runtime guard
            self._set_error(f"Monitoring crashed: {exc}")
        finally:
            capture.release()
            cv2.destroyAllWindows()
            with self._lock:
                if self._latest_metrics.state != "error":
                    self._latest_metrics.session_active = False
                self._running = False
