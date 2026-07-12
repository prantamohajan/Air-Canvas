# Air Canvas

Draw in the air using just your hand — no mouse, no stylus. A real-time computer vision app that tracks your index finger through a webcam and lets you draw, erase, and switch colors using hand gestures.

## Demo

*(Add a screenshot or GIF of the app in action here)*

## Features

- Real-time hand tracking using MediaPipe's Hand Landmarker
- Draw by raising your index finger
- 5 color options (Green, Red, Blue, Yellow, Pink)
- Adjustable brush thickness
- One-click canvas clear
- On-screen toolbar for gesture-based UI interaction

## Tech Stack

- Python
- OpenCV
- MediaPipe (Hand Landmarker — Tasks API)
- NumPy

## Setup

```bash
git clone https://github.com/prantamohajan/air-canvas.git
cd air-canvas
pip install -r requirements.txt
```

## Usage

```bash
python air_canvas.py
```

The hand landmark model downloads automatically on first run.

### Controls

| Gesture / Key | Action |
|---|---|
| Index finger up | Draw |
| Move finger over toolbar | Select color / adjust size / clear |
| `C` | Clear canvas |
| `Q` | Quit |

## How It Works

The app uses MediaPipe's Hand Landmarker to detect 21 hand landmarks in real time. The index finger tip position is tracked frame-by-frame, and a line is drawn between consecutive positions on a separate canvas layer. This canvas is then blended with the live webcam feed using masking, so the drawing appears to float on top of the video in real time.

## Roadmap

- [ ] Shape recognition (auto-correct rough shapes into perfect ones)
- [ ] Air-drawn text/gesture recognition (OCR integration)
- [ ] Multi-hand collaborative drawing

## Credits

Built using [MediaPipe](https://github.com/google-ai-edge/mediapipe) by Google.