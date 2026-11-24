"""
gesture_engine.py - Gesture State Dectector
"""

import numpy as np


class GestureState:
    HOVER = "HOVER"
    DRAW = "DRAWING"
    CLEAR = "CLEAR CANVAS"
    RESIZE = "RESIZE BRUSH"
    NONE = "IDLE"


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