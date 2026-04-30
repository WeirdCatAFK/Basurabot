"""
Basurabot web demo — FastAPI backend that streams the webcam (raw + annotated)
as MJPEG and exposes a JSON stats endpoint.

Run with:
    python app.py
Then open http://localhost:8000
"""
import glob
import os
import threading
import time
from collections import Counter
from pathlib import Path

import cv2
from fastapi import FastAPI
from fastapi.responses import StreamingResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from ultralytics import YOLO

# ── Configuration ────────────────────────────────────────────────────────────
CAMERA_INDEX = int(os.environ.get("BASURABOT_CAMERA", "0"))
DEVICE = os.environ.get("BASURABOT_DEVICE", "cuda")  # "cuda" or "cpu"
JPEG_QUALITY = 80
TARGET_FPS = 30


def find_best_model() -> str:
    patterns = [
        os.path.join("runs", "detect", "basurabot_yolo11*", "weights", "best.pt"),
        os.path.join(os.path.expanduser("~"), "runs", "detect",
                     "basurabot_yolo11*", "weights", "best.pt"),
    ]
    candidates = [f for p in patterns for f in glob.glob(p)]
    if candidates:
        return max(candidates, key=os.path.getmtime)
    return "yolo11n.pt"


# ── Shared camera reader ─────────────────────────────────────────────────────
class CameraStream:
    """Single background thread that owns the webcam and exposes the latest frame."""

    def __init__(self, index: int):
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open webcam (device {index})")
        self.frame = None
        self.lock = threading.Lock()
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while self.running:
            ok, f = self.cap.read()
            if ok:
                with self.lock:
                    self.frame = f
            else:
                time.sleep(0.01)

    def read(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def stop(self):
        self.running = False
        self.thread.join(timeout=1)
        self.cap.release()


# ── App init ─────────────────────────────────────────────────────────────────
app = FastAPI(title="Basurabot Demo")

model_path = find_best_model()
print(f"Loading model: {model_path}")
model = YOLO(model_path)
class_names = model.names

print(f"Opening camera {CAMERA_INDEX}...")
camera = CameraStream(CAMERA_INDEX)

# Latest stats — updated by the annotated stream
stats_lock = threading.Lock()
stats = {
    "fps": 0.0,
    "detections": {},  # class_name → count
    "model": Path(model_path).name,
    "device": DEVICE,
}


def encode_jpeg(frame) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    return buf.tobytes() if ok else b""


def mjpeg_chunk(jpeg: bytes) -> bytes:
    return (b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n"
            b"Content-Length: " + str(len(jpeg)).encode() + b"\r\n\r\n"
            + jpeg + b"\r\n")


# ── Streams ──────────────────────────────────────────────────────────────────
def raw_generator():
    interval = 1.0 / TARGET_FPS
    while True:
        start = time.time()
        frame = camera.read()
        if frame is not None:
            yield mjpeg_chunk(encode_jpeg(frame))
        sleep = interval - (time.time() - start)
        if sleep > 0:
            time.sleep(sleep)


def annotated_generator():
    interval = 1.0 / TARGET_FPS
    last_t = time.time()
    fps_smooth = 0.0
    while True:
        start = time.time()
        frame = camera.read()
        if frame is not None:
            results = model(frame, verbose=False, device=DEVICE)
            r = results[0]
            annotated = r.plot()

            # Update stats
            counter: Counter = Counter()
            if r.boxes is not None:
                for cls_id in r.boxes.cls.tolist():
                    counter[class_names[int(cls_id)]] += 1
            now = time.time()
            inst_fps = 1.0 / max(now - last_t, 1e-6)
            last_t = now
            fps_smooth = 0.9 * fps_smooth + 0.1 * inst_fps
            with stats_lock:
                stats["fps"] = round(fps_smooth, 1)
                stats["detections"] = dict(counter)

            yield mjpeg_chunk(encode_jpeg(annotated))
        sleep = interval - (time.time() - start)
        if sleep > 0:
            time.sleep(sleep)


# ── Routes ───────────────────────────────────────────────────────────────────
@app.get("/")
def index():
    return FileResponse("static/index.html")


@app.get("/stream/raw")
def stream_raw():
    return StreamingResponse(raw_generator(),
                             media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/stream/annotated")
def stream_annotated():
    return StreamingResponse(annotated_generator(),
                             media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/stats")
def get_stats():
    with stats_lock:
        return JSONResponse(stats.copy())


app.mount("/static", StaticFiles(directory="static"), name="static")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
