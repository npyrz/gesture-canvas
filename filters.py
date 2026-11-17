"""
filters.py - Gaussian Trajectory Smoothing Filter
Applies a normalized 1D Gaussian kernel over a sliding window of coordinates
to remove high-frequency jitter while preserving finger trajectory.
"""

from collections import deque
import numpy as np


class GaussianFilter:
    """
    Gaussian Low-Pass Filter for 2D coordinate streams (x, y).
    """
    def __init__(self, kernelSize=5, sigma=1.5):
        self.kernelSize = max(int(kernelSize), 1)
        self.sigma = max(float(sigma), 0.1)
        self.buffer = deque(maxlen=self.kernelSize)

    def liveUpdates(self, kernelSize, sigma):
        new_size = max(int(kernelSize), 1)
        self.sigma = max(float(sigma), 0.1)
        if new_size != self.kernelSize:
            self.kernelSize = new_size
            self.buffer = deque(self.buffer, maxlen=self.kernelSize)

    def filter(self, pt):
        self.buffer.append(np.array(pt, dtype=np.float64))
        n = len(self.buffer)

        if n == 1:
            return np.array(pt, dtype=np.int32)

        # Distance from the most recent frame (0 = current frame, n-1 = oldest frame)
        distances = np.arange(n - 1, -1, -1, dtype=np.float64)

        # Compute 1D Gaussian weights: exp(-d^2 / (2 * sigma^2))
        weights = np.exp(-(distances ** 2) / (2.0 * (self.sigma ** 2)))

        # Normalize weights so the sum of the kernel equals 1
        weights /= np.sum(weights)

        # Weighted summation (dot product / convolution over the window)
        pts_array = np.array(self.buffer)
        smoothed = np.sum(pts_array * weights[:, np.newaxis], axis=0)
        return smoothed.astype(np.int32)

    def reset(self):
        self.buffer.clear()