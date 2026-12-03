# Air Canvas

Draw in the air using just your hand — no mouse, no stylus. A real-time computer vision app that tracks your index finger through a webcam and lets you draw, erase, and switch colors using hand gestures, now served as a live web dashboard.

## Demo (Youtube video link)

[youtu.be/fH6DUrQvNqo?si=Pzc62rZhcYjjC4vh](https://youtu.be/fH6DUrQvNqo?si=Pzc62rZhcYjjC4vh)



## Features

- Real-time hand tracking using MediaPipe's Hand Landmarker (video mode)
- Draw by raising your index finger
- 5 color options (Green, Red, Blue, Yellow, Pink) — pickable by hand gesture in-frame or with the web panel
- Adjustable brush thickness, from the gesture toolbar or the web slider
- Clear canvas and download your drawing as a PNG, from the browser
- Live "hand detected" status in the dashboard

## Tech Stack

- Python, Flask
- OpenCV
- MediaPipe (Hand Landmarker — Tasks API, video running mode)
- NumPy

## Setup

```bash
git clone https://github.com/prantamohajan/air-canvas.git
cd air-canvas
pip install -r requirements.txt
```

`requirements.txt` should include: `flask`, `opencv-python`, `mediapipe`, `numpy`.

## Usage

```bash
python app.py
```

Then open `http://localhost:5002`. The hand landmark model downloads automatically on first run.

### Controls

| Gesture / Button                     | Action                                               |
| ------------------------------------ | ---------------------------------------------------- |
| Index finger up                      | Draw                                                 |
| Index + middle finger up             | Pause drawing                                        |
| Hover hand over the in-frame top bar | Pick a color, resize, erase (as before)              |
| Color dot in the side panel          | Pick a color with the mouse instead                  |
| Size slider in the side panel        | Adjust brush thickness with the mouse                |
| "Eraser" button                      | Toggle eraser mode                                   |
| "Clear canvas" button                | Wipe the canvas                                      |
| "Download drawing" button            | Save the current drawing as a PNG (white background) |

## How It Works

The app uses MediaPipe's Hand Landmarker (in video mode, for smoother frame-to-frame tracking) to detect 21 hand landmarks in real time. The index fingertip position is tracked frame-by-frame, and a line is drawn between consecutive positions on a separate canvas layer. This canvas is blended with the live webcam feed using masking, then the whole thing is streamed to the browser as an MJPEG feed — so the drawing floats on top of the video, live, in any browser on the network.

## Notes on fixes and changes from the original script

- Replaced `cv2.imshow`/`cv2.waitKey` with a Flask-served MJPEG stream, so it runs in a browser and works headless.
- Switched the Hand Landmarker from `IMAGE` mode to `VIDEO` mode with proper monotonically increasing timestamps, which is the mode MediaPipe recommends for a continuous camera feed rather than one-off images.
- The draw/pause gesture check now has a small margin between the index and middle fingertip instead of a bare `<` comparison, which cut down on flicker when both fingers were close together.
- The model download is wrapped in a try/except, so a network failure gives a clear error instead of an unhandled traceback.
- The camera is now lazily opened/reopened after a run of failed reads, instead of being grabbed once at startup.
- Added a web-side mirror for every gesture control (color, size, eraser, clear) plus a "Download drawing" button that exports the canvas on a white background, none of which existed in the keyboard/gesture-only version.

## Roadmap

- [ ] Shape recognition (auto-correct rough shapes into perfect ones)
- [ ] Air-drawn text/gesture recognition (OCR integration)
- [ ] Multi-hand collaborative drawing

## Credits

Built using [MediaPipe](https://github.com/google-ai-edge/mediapipe) by Google.
