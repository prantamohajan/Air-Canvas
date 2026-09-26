import os
import threading
import time
from io import BytesIO

import cv2
import numpy as np
import mediapipe as mp
import urllib.request
from flask import Flask, Response, jsonify, render_template, request, send_file

MODEL_PATH = "hand_landmarker.task"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"

COLORS = [(0, 255, 0), (0, 0, 255), (255, 0, 0), (0, 255, 255), (255, 0, 255)]
COLOR_NAMES = ["Green", "Red", "Blue", "Yellow", "Pink"]

TOP_BAR_HEIGHT = 80
MIN_THICKNESS = 1
MAX_THICKNESS = 30
DRAW_GESTURE_MARGIN = 15

app = Flask(__name__)


def ensure_model_downloaded():
    if os.path.exists(MODEL_PATH):
        return
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    except Exception as exc:
        raise RuntimeError(f"Could not download hand landmark model: {exc}") from exc


def create_landmarker():
    BaseOptions = mp.tasks.BaseOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=VisionRunningMode.VIDEO,
        num_hands=1,
    )
    return HandLandmarker.create_from_options(options)


class AirCanvasState:
    def __init__(self):
        self.color_idx = 0
        self.thickness = 5
        self.eraser_mode = False
        self.hand_detected = False
        self.canvas = None
        self.prev_x = 0
        self.prev_y = 0

    def reset_stroke(self):
        self.prev_x, self.prev_y = 0, 0

    def clear_canvas(self, shape):
        self.canvas = np.zeros(shape, dtype=np.uint8)


state = AirCanvasState()
state_lock = threading.Lock()

camera = None
last_timestamp_ms = 0


def get_camera():
    global camera
    if camera is None or not camera.isOpened():
        camera = cv2.VideoCapture(0)
    return camera


def camera_release():
    global camera
    if camera is not None:
        camera.release()
        camera = None


def next_timestamp_ms():
    global last_timestamp_ms
    ts = int(time.time() * 1000)
    if ts <= last_timestamp_ms:
        ts = last_timestamp_ms + 1
    last_timestamp_ms = ts
    return ts


def draw_toolbar(frame, s):
    h, w, _ = frame.shape
    cv2.rectangle(frame, (0, 0), (w, TOP_BAR_HEIGHT), (30, 30, 30), -1)

    for i, color in enumerate(COLORS):
        x = 20 + i * 70
        cv2.circle(frame, (x, 40), 25, color, -1)
        if i == s.color_idx and not s.eraser_mode:
            cv2.circle(frame, (x, 40), 25, (255, 255, 255), 3)

    cv2.putText(frame, f"Size: {s.thickness}", (400, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.rectangle(frame, (500, 15), (540, 55), (100, 100, 100), -1)
    cv2.putText(frame, "+", (508, 48), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.rectangle(frame, (550, 15), (590, 55), (100, 100, 100), -1)
    cv2.putText(frame, "-", (562, 48), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    eraser_color = (0, 150, 0) if s.eraser_mode else (80, 80, 80)
    cv2.rectangle(frame, (620, 15), (720, 55), eraser_color, -1)
    cv2.putText(frame, "ERASE", (628, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.rectangle(frame, (740, 15), (840, 55), (0, 0, 150), -1)
    cv2.putText(frame, "CLEAR", (748, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.putText(frame, "Index up = Draw | Two fingers = Stop",
                (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    return frame


def handle_toolbar_click(cx, cy, s, frame_shape):
    if cy >= TOP_BAR_HEIGHT:
        return False

    for i in range(len(COLORS)):
        bx = 20 + i * 70
        if abs(cx - bx) < 25:
            s.color_idx = i
            s.eraser_mode = False

    if 500 < cx < 540:
        s.thickness = min(MAX_THICKNESS, s.thickness + 1)
    if 550 < cx < 590:
        s.thickness = max(MIN_THICKNESS, s.thickness - 1)
    if 620 < cx < 720:
        s.eraser_mode = True
    if 740 < cx < 840:
        s.clear_canvas(frame_shape)

    s.reset_stroke()
    return True


def handle_drawing(cx, cy, my, s):
    is_drawing_gesture = cy < my - DRAW_GESTURE_MARGIN

    if not is_drawing_gesture:
        s.reset_stroke()
        return

    if s.prev_x == 0 and s.prev_y == 0:
        s.prev_x, s.prev_y = cx, cy

    if s.eraser_mode:
        cv2.line(s.canvas, (s.prev_x, s.prev_y), (cx, cy), (0, 0, 0), 40)
    else:
        color = COLORS[s.color_idx]
        cv2.line(s.canvas, (s.prev_x, s.prev_y), (cx, cy), color, s.thickness)

    s.prev_x, s.prev_y = cx, cy


def merge_canvas_with_frame(frame, canvas):
    gray_canvas = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, inv_mask = cv2.threshold(gray_canvas, 10, 255, cv2.THRESH_BINARY_INV)
    inv_mask = cv2.cvtColor(inv_mask, cv2.COLOR_GRAY2BGR)
    frame = cv2.bitwise_and(frame, inv_mask)
    frame = cv2.bitwise_or(frame, canvas)
    return frame


def export_canvas_on_white(canvas):
    mask = np.any(canvas != 0, axis=2)
    export = np.full_like(canvas, 255)
    export[mask] = canvas[mask]
    return export


def generate_frames():
    ensure_model_downloaded()
    detector = create_landmarker()
    consecutive_failures = 0

    try:
        while True:
            cam = get_camera()
            success, frame = cam.read()

            if not success:
                consecutive_failures += 1
                if consecutive_failures > 30:
                    camera_release()
                    time.sleep(0.5)
                    consecutive_failures = 0
                continue

            consecutive_failures = 0
            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape

            with state_lock:
                if state.canvas is None:
                    state.clear_canvas((h, w, 3))

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                result = detector.detect_for_video(mp_image, next_timestamp_ms())

                if result.hand_landmarks:
                    state.hand_detected = True
                    landmarks = result.hand_landmarks[0]
                    cx, cy = int(landmarks[8].x * w), int(landmarks[8].y * h)
                    mx, my = int(landmarks[12].x * w), int(landmarks[12].y * h)

                    clicked_toolbar = handle_toolbar_click(cx, cy, state, (h, w, 3))
                    if not clicked_toolbar:
                        handle_drawing(cx, cy, my, state)

                    dot_color = (255, 255, 255) if state.eraser_mode else COLORS[state.color_idx]
                    cv2.circle(frame, (cx, cy), 8, dot_color, -1)
                else:
                    state.hand_detected = False
                    state.reset_stroke()

                frame = merge_canvas_with_frame(frame, state.canvas)
                frame = draw_toolbar(frame, state)

            ok, buffer = cv2.imencode(".jpg", frame)
            if not ok:
                continue

            frame_bytes = buffer.tobytes()
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
            )
    finally:
        detector.close()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    return Response(
        generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/status")
def status():
    with state_lock:
        b, g, r = COLORS[state.color_idx]
        return jsonify(
            color=COLOR_NAMES[state.color_idx],
            color_hex="#%02x%02x%02x" % (r, g, b),
            thickness=state.thickness,
            eraser_mode=state.eraser_mode,
            hand_detected=state.hand_detected,
        )


@app.route("/set_color/<int:idx>", methods=["POST"])
def set_color(idx):
    if idx < 0 or idx >= len(COLORS):
        return jsonify(status="error", message="invalid color index"), 400
    with state_lock:
        state.color_idx = idx
        state.eraser_mode = False
    return jsonify(status="success", color=COLOR_NAMES[idx])


@app.route("/set_thickness", methods=["POST"])
def set_thickness():
    data = request.get_json(silent=True) or {}
    value = data.get("thickness")
    if value is None:
        return jsonify(status="error", message="thickness required"), 400
    try:
        value = int(value)
    except (TypeError, ValueError):
        return jsonify(status="error", message="thickness must be an integer"), 400
    value = max(MIN_THICKNESS, min(value, MAX_THICKNESS))
    with state_lock:
        state.thickness = value
    return jsonify(status="success", thickness=value)


@app.route("/set_eraser", methods=["POST"])
def set_eraser():
    data = request.get_json(silent=True) or {}
    enabled = bool(data.get("enabled", True))
    with state_lock:
        state.eraser_mode = enabled
    return jsonify(status="success", eraser_mode=enabled)


@app.route("/clear", methods=["POST"])
def clear():
    with state_lock:
        if state.canvas is not None:
            state.canvas[:] = 0
        state.reset_stroke()
    return jsonify(status="success")


@app.route("/download")
def download():
    with state_lock:
        if state.canvas is None:
            return jsonify(status="error", message="nothing drawn yet"), 400
        export = export_canvas_on_white(state.canvas)

    ok, buf = cv2.imencode(".png", export)
    if not ok:
        return jsonify(status="error", message="could not encode image"), 500

    return send_file(
        BytesIO(buf.tobytes()),
        mimetype="image/png",
        as_attachment=True,
        download_name="air-canvas-drawing.png",
    )


if __name__ == "__main__":
    try:
        app.run(host="0.0.0.0", port=5002, debug=False, threaded=True)
    finally:
        camera_release()