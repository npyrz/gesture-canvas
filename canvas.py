"""
canvas.py - Virtual Drawing Layer & overlaying
"""

import cv2
import numpy as np


class VirtualCanvas:
    def __init__(self, width, height):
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

    @property
    def currentColor(self):
        return self.colors[self.color_index]

    @property
    def currentColorName(self):
        return self.color_names[self.color_index]

    def cycleColors(self):
        self.color_index = (self.color_index + 1) % len(self.colors)

    def drawStroke(self, current_pt, thickness):
        if self.prev_pt is not None:
            cv2.line(self.canvas, tuple(self.prev_pt), tuple(current_pt), self.currentColor, thickness)
        self.prev_pt = tuple(current_pt)

    def eraseStroke(self, current_pt, thickness):
        current_pt = tuple(current_pt)
        if self.prev_pt is not None:
            cv2.line(self.canvas, self.prev_pt, current_pt, (0, 0, 0), thickness)
        cv2.circle(self.canvas, current_pt, max(1, thickness // 2), (0, 0, 0), -1)
        self.prev_pt = current_pt

    def endStroke(self):
        self.prev_pt = None

    def clear(self):
        self.canvas[:] = 0
        self.prev_pt = None

    def blend(self, frame_bgr):
        gray = cv2.cvtColor(self.canvas, cv2.COLOR_BGR2GRAY)
        _, mask_inv = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY_INV)
        mask_inv = cv2.cvtColor(mask_inv, cv2.COLOR_GRAY2BGR)

        masked_frame = cv2.bitwise_and(frame_bgr, mask_inv)
        return cv2.bitwise_or(masked_frame, self.canvas)
