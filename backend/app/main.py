from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .config import Settings
from .runtime import MonitoringRuntime

settings = Settings()
runtime = MonitoringRuntime(settings)

app = FastAPI(title=settings.app_title, version=settings.app_version)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=str(settings.frontend_dir)), name="static")


@app.get("/api/health")
async def health() -> JSONResponse:
    return JSONResponse(
        {
            "ok": True,
            "app": settings.app_title,
            "version": settings.app_version,
            "session": runtime.snapshot(),
        }
    )


@app.get("/api/monitor/state")
async def monitor_state() -> JSONResponse:
    return JSONResponse(runtime.snapshot())


@app.post("/api/monitor/start")
async def start_monitoring() -> JSONResponse:
    return JSONResponse(runtime.start())


@app.post("/api/monitor/stop")
async def stop_monitoring() -> JSONResponse:
    return JSONResponse(runtime.stop())


@app.get("/api/stream.mjpeg")
async def mjpeg_stream() -> StreamingResponse:
    if not runtime.is_running() and runtime.latest_frame() is None:
        raise HTTPException(status_code=409, detail="Monitoring is not active.")

    async def frame_generator():
        boundary = b"--frame"
        while runtime.is_running():
            frame = runtime.latest_frame()
            if frame is not None:
                yield (
                    boundary
                    + b"\r\nContent-Type: image/jpeg\r\n"
                    + f"Content-Length: {len(frame)}\r\n\r\n".encode("utf-8")
                    + frame
                    + b"\r\n"
                )
            await asyncio.sleep(1.0 / max(settings.target_fps, 1.0))

    return StreamingResponse(
        frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.websocket("/ws/metrics")
async def metrics_socket(websocket: WebSocket) -> None:
    await websocket.accept()
    try:
        while True:
            await websocket.send_json(runtime.snapshot())
            await asyncio.sleep(settings.websocket_interval_ms / 1000.0)
    except WebSocketDisconnect:
        return


@app.get("/{full_path:path}")
async def frontend(full_path: str) -> FileResponse:
    requested = Path(full_path or "")
    candidate = settings.frontend_dir / requested
    if requested and candidate.exists() and candidate.is_file():
        return FileResponse(candidate)
    return FileResponse(settings.frontend_dir / "index.html")


if __name__ == "__main__":  # pragma: no cover - manual startup entrypoint
    import uvicorn

    uvicorn.run("backend.app.main:app", host="127.0.0.1", port=8000, reload=True)
