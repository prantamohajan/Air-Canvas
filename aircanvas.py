import cv2
import numpy as np
import mediapipe as mp
import urllib.request
import os


MODEL_PATH = "hand_landmarker.task"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"

COLORS = [(0, 255, 0), (0, 0, 255), (255, 0, 0), (0, 255, 255), (255, 0, 255)]
COLOR_NAMES = ["Green", "Red", "Blue", "Yellow", "Pink"]

TOP_BAR_HEIGHT = 80
MIN_THICKNESS = 1
MAX_THICKNESS = 30


def ensure_model_downloaded():
    if not os.path.exists(MODEL_PATH):
        print("Downloading hand landmark model...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Model downloaded successfully.")


def create_landmarker():
    BaseOptions = mp.tasks.BaseOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=VisionRunningMode.IMAGE,
        num_hands=1
    )
    return HandLandmarker.create_from_options(options)


class AirCanvasState:
    def __init__(self):
        self.color_idx = 0
        self.thickness = 5
        self.eraser_mode = False
        self.canvas = None
        self.prev_x = 0
        self.prev_y = 0

    def reset_stroke(self):
        self.prev_x, self.prev_y = 0, 0

    def clear_canvas(self, shape):
        self.canvas = np.zeros(shape, dtype=np.uint8)


def draw_toolbar(frame, state):
    h, w, _ = frame.shape
    cv2.rectangle(frame, (0, 0), (w, TOP_BAR_HEIGHT), (30, 30, 30), -1)

    for i, color in enumerate(COLORS):
        x = 20 + i * 70
        cv2.circle(frame, (x, 40), 25, color, -1)
        if i == state.color_idx and not state.eraser_mode:
            cv2.circle(frame, (x, 40), 25, (255, 255, 255), 3)

    cv2.putText(frame, f"Size: {state.thickness}", (400, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.rectangle(frame, (500, 15), (540, 55), (100, 100, 100), -1)
    cv2.putText(frame, "+", (508, 48), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.rectangle(frame, (550, 15), (590, 55), (100, 100, 100), -1)
    cv2.putText(frame, "-", (562, 48), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    eraser_color = (0, 150, 0) if state.eraser_mode else (80, 80, 80)
    cv2.rectangle(frame, (620, 15), (720, 55), eraser_color, -1)
    cv2.putText(frame, "ERASE", (628, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.rectangle(frame, (740, 15), (840, 55), (0, 0, 150), -1)
    cv2.putText(frame, "CLEAR", (748, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.putText(frame, "Index up = Draw | Two fingers = Stop | Q = Quit | C = Clear",
                (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    return frame


def handle_toolbar_click(cx, cy, state, frame_shape):
    if cy >= TOP_BAR_HEIGHT:
        return False

    for i in range(len(COLORS)):
        bx = 20 + i * 70
        if abs(cx - bx) < 25:
            state.color_idx = i
            state.eraser_mode = False

    if 500 < cx < 540:
        state.thickness = min(MAX_THICKNESS, state.thickness + 1)
    if 550 < cx < 590:
        state.thickness = max(MIN_THICKNESS, state.thickness - 1)
    if 620 < cx < 720:
        state.eraser_mode = True
    if 740 < cx < 840:
        state.clear_canvas(frame_shape)

    state.reset_stroke()
    return True


def handle_drawing(cx, cy, my, state):
    is_drawing_gesture = cy < my

    if not is_drawing_gesture:
        state.reset_stroke()
        return

    if state.prev_x == 0 and state.prev_y == 0:
        state.prev_x, state.prev_y = cx, cy

    if state.eraser_mode:
        cv2.line(state.canvas, (state.prev_x, state.prev_y), (cx, cy), (0, 0, 0), 40)
    else:
        color = COLORS[state.color_idx]
        cv2.line(state.canvas, (state.prev_x, state.prev_y), (cx, cy), color, state.thickness)

    state.prev_x, state.prev_y = cx, cy


def merge_canvas_with_frame(frame, canvas):
    gray_canvas = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, inv_mask = cv2.threshold(gray_canvas, 10, 255, cv2.THRESH_BINARY_INV)
    inv_mask = cv2.cvtColor(inv_mask, cv2.COLOR_GRAY2BGR)
    frame = cv2.bitwise_and(frame, inv_mask)
    frame = cv2.bitwise_or(frame, canvas)
    return frame


def main():
    ensure_model_downloaded()
    landmarker = create_landmarker()
    state = AirCanvasState()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Webcam not accessible. Please check your camera settings.")
        return

    with landmarker as detector:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape

            if state.canvas is None:
                state.canvas = np.zeros((h, w, 3), dtype=np.uint8)

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            result = detector.detect(mp_image)

            if result.hand_landmarks:
                landmarks = result.hand_landmarks[0]
                cx, cy = int(landmarks[8].x * w), int(landmarks[8].y * h)
                mx, my = int(landmarks[12].x * w), int(landmarks[12].y * h)

                clicked_toolbar = handle_toolbar_click(cx, cy, state, (h, w, 3))
                if not clicked_toolbar:
                    handle_drawing(cx, cy, my, state)

                dot_color = (255, 255, 255) if state.eraser_mode else COLORS[state.color_idx]
                cv2.circle(frame, (cx, cy), 8, dot_color, -1)
            else:
                state.reset_stroke()

            frame = merge_canvas_with_frame(frame, state.canvas)
            frame = draw_toolbar(frame, state)

            cv2.imshow("Air Canvas", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('c'):
                state.clear_canvas((h, w, 3))

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()