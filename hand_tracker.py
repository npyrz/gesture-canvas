"""
hand_tracker.py - 21-Keypoint Skeletal Hand Tracker & Depth Estimator
"""

import cv2
import numpy as np
import mediapipe as mp
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils


class HandTracker:
    def __init__(self, max_hands=1, detection_conf=0.7, tracking_conf=0.7):
        self.mp_hands = mp_hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            min_detection_confidence=detection_conf,
            min_tracking_confidence=tracking_conf
        )
        self.mp_draw = mp_draw

    def processFrame(self, frame_bgr):
        rgb_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        return self.hands.process(rgb_frame)

    def getLandmarkPositions(self, hand_landmarks, width, height):
        pts = {}
        for idx, lm in enumerate(hand_landmarks.landmark):
            pts[idx] = np.array([int(lm.x * width), int(lm.y * height)], dtype=np.int32)
        return pts

    def palmScaling(self, landmarks_dict):
        """
        Computes the distance between the wrist (0) and middle finger joint (9).
        """
        wrist = landmarks_dict[0]
        middle_start = landmarks_dict[9]
        return float(max(np.linalg.norm(wrist - middle_start), 1.0))

    def brushThickness(self, landmarks_dict):
        """
        Calculates the brush thickness by normilzing the distance between thumb (4) and index (8)
        """
        palm_scale = self.palmScaling(landmarks_dict)
        index_tip = landmarks_dict[8]
        middle_tip = landmarks_dict[12]
        norm_spread = np.linalg.norm(index_tip - middle_tip) / palm_scale

        scale_size = np.interp(norm_spread, [0.2, 0.90],[3, 45])
        return int(np.clip(scale_size, 3, 45))

    def handSkeleton(self, frame_bgr, hand_landmarks):
        self.mp_draw.draw_landmarks(
            frame_bgr, hand_landmarks, self.mp_hands.HAND_CONNECTIONS
        )