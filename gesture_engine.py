"""
gesture_engine.py - Gesture State Dectector
"""

import numpy as np


class GestureState:
    HOVER = "HOVER"
    DRAW = "DRAWING"
    CLEAR = "CLEAR CANVAS"
    NONE = "IDLE"


class GestureEngine:
    def __init__(self, pinchRatio=0.35, fistRatio=0.65):
        """
        Thresholds are normalized by palm length to avoid invariant to camera-to-hand distance.
        """
        self.pinchRatio = pinchRatio
        self.fistRatio = fistRatio

    def classify(self, landmarks_dict, palmScale):
        if not landmarks_dict:
            return GestureState.NONE

        indexTip = landmarks_dict[8]
        thumbTip = landmarks_dict[4]
        wrist = landmarks_dict[0]

        # Normalized distances
        norm_fist_dist = np.linalg.norm(indexTip - wrist) / palmScale
        norm_pinch_dist = np.linalg.norm(indexTip - thumbTip) / palmScale

        # 1. Closed fist check to clear canvas
        if norm_fist_dist < self.fistRatio:
            return GestureState.CLEAR

        # 2. Pinch check to draw
        if norm_pinch_dist < self.pinchRatio:
            return GestureState.DRAW

        # 3. Default extended finger to hover cursor
        return GestureState.HOVER