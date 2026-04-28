const stateClasses = ["state-alert", "state-warning", "state-drowsy", "state-idle", "state-error", "state-starting"];

const elements = {
  connectionChip: document.getElementById("connection-chip"),
  heroClassifier: document.getElementById("hero-classifier"),
  classifierName: document.getElementById("classifier-name"),
  modelSource: document.getElementById("model-source"),
  latency: document.getElementById("latency"),
  fps: document.getElementById("fps"),
  sessionPill: document.getElementById("session-pill"),
  statusTitle: document.getElementById("status-title"),
  statusBadge: document.getElementById("status-badge"),
  statusMessage: document.getElementById("status-message"),
  decisionSource: document.getElementById("decision-source"),
  decisionConfidence: document.getElementById("decision-confidence"),
  eyeThreshold: document.getElementById("eye-threshold"),
  benchmarkFnr: document.getElementById("benchmark-fnr"),
  videoOverlay: document.getElementById("video-overlay"),
  cameraFeed: document.getElementById("camera-feed"),
  metricEye: document.getElementById("metric-eye"),
  metricAttention: document.getElementById("metric-attention"),
  metricDuration: document.getElementById("metric-duration"),
  metricAlerts: document.getElementById("metric-alerts"),
  metricPerclos: document.getElementById("metric-perclos"),
  metricProbability: document.getElementById("metric-probability"),
  timelineStrip: document.getElementById("timeline-strip"),
};

const startButtons = [
  document.getElementById("hero-start"),
  document.getElementById("top-start"),
  document.getElementById("dashboard-start"),
];

const stopButton = document.getElementById("dashboard-stop");

let metricsSocket = null;
let streamActive = false;
let pollHandle = null;
let audioContext = null;
let lastDrowsyBeepAt = 0;
const drowsyBeepIntervalMs = 1200;

function formatPercent(value) {
  return `${Math.round(Number(value || 0))}%`;
}

function formatSeconds(value) {
  return `${Number(value || 0).toFixed(1)}s`;
}

function formatRatio(value) {
  return `${Math.round(Number(value || 0) * 100)}%`;
}

function formatFrames(value) {
  return `${Math.round(Number(value || 0))} fr`;
}

function formatLabel(value) {
  if (!value) {
    return "Idle";
  }
  return value.charAt(0).toUpperCase() + value.slice(1);
}

function formatModelSource(value) {
  if (!value) {
    return "Waiting";
  }
  if (value === "adaptive-ear") {
    return "Adaptive EAR";
  }
  if (value === "artifact") {
    return "Hybrid Artifact";
  }
  return value;
}

function applyStateClass(node, state) {
  node.classList.remove(...stateClasses);
  node.classList.add(`state-${state}`);
}

function setOverlay(state, message) {
  const overlayText = elements.videoOverlay.querySelector(".overlay-status");
  const overlayMessage = elements.videoOverlay.querySelector("p");
  overlayText.textContent = formatLabel(state);
  overlayMessage.textContent = message;
}

function ensureAudioReady() {
  if (!window.AudioContext && !window.webkitAudioContext) {
    return null;
  }

  if (!audioContext) {
    const Context = window.AudioContext || window.webkitAudioContext;
    audioContext = new Context();
  }

  if (audioContext.state === "suspended") {
    audioContext.resume().catch(() => {});
  }

  return audioContext;
}

function playDrowsyBeep() {
  const context = ensureAudioReady();
  if (!context) {
    return;
  }

  const now = window.performance.now();
  if (now - lastDrowsyBeepAt < drowsyBeepIntervalMs) {
    return;
  }
  lastDrowsyBeepAt = now;

  const oscillator = context.createOscillator();
  const gainNode = context.createGain();
  oscillator.type = "square";
  oscillator.frequency.setValueAtTime(880, context.currentTime);
  gainNode.gain.setValueAtTime(0.0001, context.currentTime);
  gainNode.gain.exponentialRampToValueAtTime(0.12, context.currentTime + 0.02);
  gainNode.gain.exponentialRampToValueAtTime(0.0001, context.currentTime + 0.22);
  oscillator.connect(gainNode);
  gainNode.connect(context.destination);
  oscillator.start(context.currentTime);
  oscillator.stop(context.currentTime + 0.24);
}

function ensureStream(active) {
  if (active && !streamActive) {
    elements.cameraFeed.src = `/api/stream.mjpeg?ts=${Date.now()}`;
    streamActive = true;
  }

  if (!active && streamActive) {
    elements.cameraFeed.removeAttribute("src");
    streamActive = false;
  }
}

function renderTimeline(timeline = []) {
  const display = timeline.slice(-18);
  if (!display.length) {
    elements.timelineStrip.innerHTML = '<div class="timeline-segment"></div>'.repeat(18);
    return;
  }

  elements.timelineStrip.innerHTML = display
    .map((state) => `<div class="timeline-segment ${state}"></div>`)
    .join("");
}

function renderMetrics(payload) {
  const state = payload.state || "idle";
  const sessionActive = Boolean(payload.session_active);
  const shouldStream = sessionActive || state === "starting";
  const message = payload.error || payload.message || "Monitoring is idle.";

  if (sessionActive && state === "drowsy") {
    playDrowsyBeep();
  }

  elements.connectionChip.textContent = payload.error ? "Backend Error" : "Backend Online";
  applyStateClass(elements.connectionChip, payload.error ? "error" : "alert");

  const heroClassifier = payload.model_source === "artifact"
    ? (payload.classifier || "Hybrid EAR Model")
    : "Face Mesh + Adaptive EAR";

  elements.heroClassifier.textContent = heroClassifier;
  elements.classifierName.textContent = payload.classifier || "Pending";
  elements.modelSource.textContent = formatModelSource(payload.model_source);
  elements.latency.textContent = `${Math.round(Number(payload.detection_latency_ms || 0))} ms`;
  elements.fps.textContent = Number(payload.fps || 0).toFixed(1);

  elements.sessionPill.textContent = sessionActive
    ? `Live | ${payload.temporal_window || 5}-frame smoothing`
    : state === "starting"
      ? "Starting camera..."
      : "Idle";
  elements.statusTitle.textContent = formatLabel(state);
  elements.statusBadge.textContent = formatLabel(state);
  elements.statusMessage.textContent = message;
  elements.decisionSource.textContent = payload.decision_source || "Pending";
  elements.decisionConfidence.textContent = formatPercent(payload.confidence);
  elements.eyeThreshold.textContent = `${formatRatio(payload.eye_threshold ?? 0.72)} of baseline`;
  elements.benchmarkFnr.textContent = `${Math.round(Number(payload.calibration_progress || 0))}%`;

  applyStateClass(elements.sessionPill, state);
  applyStateClass(elements.statusBadge, state);

  elements.metricEye.textContent = formatPercent(payload.eye_openness);
  elements.metricAttention.textContent = formatPercent(payload.attention_score);
  elements.metricDuration.textContent = formatSeconds(payload.drowsiness_duration);
  elements.metricAlerts.textContent = `${payload.alert_count ?? 0}`;
  elements.metricPerclos.textContent = formatPercent(payload.perclos);
  elements.metricProbability.textContent = formatFrames(payload.closed_frames);

  renderTimeline(payload.timeline || []);

  if (sessionActive) {
    elements.videoOverlay.hidden = true;
  } else {
    elements.videoOverlay.hidden = false;
    setOverlay(state, message);
  }

  ensureStream(shouldStream);
}

function connectMetricsSocket() {
  if (metricsSocket) {
    metricsSocket.close();
  }

  const protocol = window.location.protocol === "https:" ? "wss" : "ws";
  metricsSocket = new WebSocket(`${protocol}://${window.location.host}/ws/metrics`);

  metricsSocket.addEventListener("message", (event) => {
    const payload = JSON.parse(event.data);
    renderMetrics(payload);
  });

  metricsSocket.addEventListener("close", () => {
    window.setTimeout(connectMetricsSocket, 1200);
  });
}

async function postJson(url) {
  const response = await fetch(url, { method: "POST" });
  const payload = await response.json();
  renderMetrics(payload);
  return payload;
}

async function fetchState() {
  const response = await fetch("/api/monitor/state");
  const payload = await response.json();
  renderMetrics(payload);
}

async function startMonitoring() {
  ensureAudioReady();
  renderMetrics({
    state: "starting",
    session_active: false,
    message: "Initializing webcam and calibrating the driver eye baseline...",
    classifier: "MediaPipe Face Mesh + Adaptive EAR",
    model_source: "adaptive-ear",
    temporal_window: 5,
    eye_threshold: 0.72,
    calibration_progress: 0,
  });
  await postJson("/api/monitor/start");
  document.getElementById("dashboard").scrollIntoView({ behavior: "smooth", block: "start" });
}

async function stopMonitoring() {
  await postJson("/api/monitor/stop");
}

async function bootstrap() {
  connectMetricsSocket();
  await fetchState();
  if (!pollHandle) {
    pollHandle = window.setInterval(fetchState, 1200);
  }
}

startButtons.forEach((button) => button?.addEventListener("click", startMonitoring));
stopButton?.addEventListener("click", stopMonitoring);

bootstrap().catch(() => {
  setOverlay("error", "Could not reach the backend. Start the FastAPI server first.");
  applyStateClass(elements.connectionChip, "error");
  elements.connectionChip.textContent = "Backend Offline";
});
