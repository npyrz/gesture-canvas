"""
gesture_engine.py - Gesture State Dectector
"""

from time import monotonic

import numpy as np


class GestureState:
    HOVER = "HOVER"
    DRAW = "DRAWING"
    CLEAR = "CLEAR CANVAS"
    RESIZE = "RESIZE BRUSH"
    NONE = "IDLE"


class HoldToClear:
    """Confirm a continuous fist hold once, using elapsed time rather than FPS."""
    def __init__(self, hold_seconds=1.0):
        if hold_seconds <= 0:
            raise ValueError("hold_seconds must be positive")
        self.hold_seconds = hold_seconds
        self.reset()

    def reset(self):
        self._started_at = None
        self.progress = 0.0
        self.confirmed = False

    def update(self, active, now=None):
        """Return True only when an uninterrupted hold first reaches the limit."""
        if not active:
            self.reset()
            return False
        now = monotonic() if now is None else now
        if self._started_at is None:
            self._started_at = now
        self.progress = min(1.0, max(0.0, (now - self._started_at) / self.hold_seconds))
        if self.progress >= 1.0 and not self.confirmed:
            self.confirmed = True
            return True
        return False


class GestureEngine:
    def __init__(self, pinchRatio=0.35, fistRatio=0.65, resizeMinRatio=0.3,resizeMaxRatio=1.4):
        """
        Thresholds are normalized by palm length to avoid invariant to camera-to-hand distance.
        """
        self.pinchRatio = pinchRatio
        self.fistRatio = fistRatio
        self.resizeMinRatio = resizeMinRatio
        self.resizeMaxRatio = resizeMaxRatio


    def classify(self, landmarks_dict, palmScale):
        if not landmarks_dict:
            return GestureState.NONE

        wrist = landmarks_dict[0]
        thumbTip = landmarks_dict[4]

        middleMiddle = landmarks_dict[10]
        middleTip = landmarks_dict[12]
        indexStart = landmarks_dict[5]
        indexTip = landmarks_dict[8]
        indexMiddle = landmarks_dict[6]
        ringMiddle = landmarks_dict[14]
        ringTip = landmarks_dict[16]
        pinkyMiddle = landmarks_dict[18]
        pinkyTip = landmarks_dict[20]

        def is_extened(tip, middle):
            return np.linalg.norm(tip - wrist) > np.linalg.norm(middle - wrist) * 1.15
        indexUp = is_extened(indexTip, indexMiddle)
        middleUp = is_extened(middleTip, middleMiddle)
        ringUp = is_extened(ringTip, ringMiddle)
        pinkyUp = is_extened(pinkyTip, pinkyMiddle)

        # Normalized distances
        norm_pinch_dist = np.linalg.norm(indexTip - thumbTip) / palmScale

        # 1. Closed fist check to clear canvas
        if not indexUp and not middleUp and not ringUp and not pinkyUp:
            return GestureState.CLEAR

        # 2. Pinch check to draw
        if norm_pinch_dist < self.pinchRatio:
            return GestureState.DRAW

        # 3. Resize Brush
        if indexUp and middleUp and not ringUp and not pinkyUp and norm_pinch_dist > 0.50:
            return GestureState.RESIZE

        # 4. Default extended finger to hover cursor
        return GestureState.HOVER
