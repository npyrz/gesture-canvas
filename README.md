# Gesture Canvas

Draw in the air with a webcam. Pinch to start a stroke, lift your fingers to move without drawing, and hover over a color to switch brushes.

**University of Illinois Chicago · CS 415 final project · Fall 2026 · Two-person team**

## Try it

Use Python 3.11 on a computer with a webcam. From the project directory, run the following commands in a virtual environment.

```sh
python -m pip install mediapipe==0.10.21 opencv-contrib-python==4.11.0.86 numpy==1.26.4
python main.py
```

Allow camera access and keep the drawing window in focus. The tracker uses the MediaPipe `solutions.hands` API. The versions above were tested together on macOS.

## Controls

| Action | Gesture or key |
| --- | --- |
| Draw or erase | Pinch your thumb and index finger, then move your hand |
| Switch between brush and eraser | `E` |
| Resize the active tool | Hold up your index and middle fingers in a V and adjust the gap |
| Change color | Hover over a swatch for 0.6 seconds or press `C` to cycle |
| Clear the canvas | Hold a fist for one second. Release early to cancel |
| Undo or redo | `Z` or `Y`, up to 20 actions |
| Switch cameras | `V` |
| Save a PNG | `S` for a white background or `B` to include the camera frame |
| Quit | `Q` |

Images go to `drawings/`. Use `S` to share just the drawing.

## How it works

[MediaPipe](hand_tracker.py) tracks 21 landmarks on one hand. The [gesture engine](gesture_engine.py) measures finger distances relative to palm size so a pinch works at different distances from the camera. A [Gaussian filter](filters.py) smooths fingertip movement before OpenCV draws the stroke.

The [canvas](canvas.py) records one undo step per completed stroke. Hovering or erasing an empty area leaves the history intact. The [palette](palette.py) and clear gesture both use timers to prevent accidental changes.

## Team contributions

- **Noah** built the gesture-controlled palette, eraser, undo and redo history, PNG export and hold-to-clear confirmation.
- **Sarim** built the webcam and hand-tracking pipeline, gesture recognition, motion smoothing, drawing overlay and gesture-based brush resizing.
