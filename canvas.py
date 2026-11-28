"""
canvas.py - Virtual Drawing Layer & overlaying
"""

from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np


class VirtualCanvas:
    def __init__(self, width, height, history_limit=20):
        if history_limit < 1:
            raise ValueError("history_limit must be at least 1")
        self.width = width
        self.height = height
        self.canvas = np.zeros((height, width, 3), dtype=np.uint8)
        self.colors = [
            (0, 255, 0),    # Green
            (255, 120, 0),  # Blue
            (0, 0, 255),    # Red
            (0, 255, 255)   # Yellow
        ]
        self.color_names = ["GREEN", "BLUE", "RED", "YELLOW"]
        self.color_index = 0
        self.prev_pt = None

        # Keep full canvas states so erasing and clearing can also be reversed
        self._undo_stack = deque(maxlen=history_limit)
        self._redo_stack = deque(maxlen=history_limit)
        self._stroke_start = None

    @property
    def currentColor(self):
        return self.colors[self.color_index]

    @property
    def currentColorName(self):
        return self.color_names[self.color_index]

    def cycleColors(self):
        self.selectColor((self.color_index + 1) % len(self.colors))

    def selectColor(self, index):
        if not 0 <= index < len(self.colors):
            raise ValueError("Unknown color index")
        self.endStroke()
        self.color_index = index

    def drawStroke(self, current_pt, thickness):
        if self.prev_pt is not None:
            self._beginStroke()
            cv2.line(self.canvas, tuple(self.prev_pt), tuple(current_pt), self.currentColor, thickness)
        self.prev_pt = tuple(current_pt)

    def eraseStroke(self, current_pt, thickness):
        self._beginStroke()
        current_pt = tuple(current_pt)
        if self.prev_pt is not None:
            cv2.line(self.canvas, self.prev_pt, current_pt, (0, 0, 0), thickness)
        cv2.circle(self.canvas, current_pt, max(1, thickness // 2), (0, 0, 0), -1)
        self.prev_pt = current_pt

    def endStroke(self):
        if self._stroke_start is not None:
            self._recordAction(self._stroke_start)
            self._stroke_start = None
        self.prev_pt = None

    def _beginStroke(self):
        if self._stroke_start is None:
            self._stroke_start = self.canvas.copy()

    def _recordAction(self, previous):
        # Hovering or erasing empty space must not consume history or lose redo
        if not np.array_equal(previous, self.canvas):
            self._undo_stack.append(previous)
            self._redo_stack.clear()

    def clear(self):
        self.endStroke()
        if not np.any(self.canvas):
            return
        previous = self.canvas.copy()
        self.canvas[:] = 0
        self._recordAction(previous)

    def undo(self):
        self.endStroke()
        if not self._undo_stack:
            return False
        self._redo_stack.append(self.canvas.copy())
        self.canvas[:] = self._undo_stack.pop()
        return True

    def redo(self):
        self.endStroke()
        if not self._redo_stack:
            return False
        self._undo_stack.append(self.canvas.copy())
        self.canvas[:] = self._redo_stack.pop()
        return True

    def saveDrawing(self, output_dir=None, frame_bgr=None):
        """Export current ink as a PNG on white or an optional camera frame."""
        kind = "drawing" if frame_bgr is None else "webcam"
        if frame_bgr is None:
            frame_bgr = np.full_like(self.canvas, 255)
        elif frame_bgr.shape != self.canvas.shape:
            raise ValueError("Background frame must match the canvas dimensions")

        success, encoded = cv2.imencode(".png", self.blend(frame_bgr))
        if not success:
            raise OSError("Could not encode the drawing as PNG")

        directory = (
            Path(output_dir) if output_dir is not None
            else Path(__file__).resolve().parent / "drawings"
        )
        directory.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ")
        suffix = 0
        while True:
            extra = f"_{suffix}" if suffix else ""
            path = directory / f"{kind}_{timestamp}{extra}.png"
            try:
                target = path.open("xb")
                break
            except FileExistsError:
                suffix += 1
        with target:
            target.write(encoded.tobytes())
        return path

    def blend(self, frame_bgr):
        gray = cv2.cvtColor(self.canvas, cv2.COLOR_BGR2GRAY)
        _, mask_inv = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY_INV)
        mask_inv = cv2.cvtColor(mask_inv, cv2.COLOR_GRAY2BGR)

        masked_frame = cv2.bitwise_and(frame_bgr, mask_inv)
        return cv2.bitwise_or(masked_frame, self.canvas)
