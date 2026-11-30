"""
palette.py - On-screen color selection with a timed fingertip hover
"""

from time import monotonic

import cv2


class GestureColorPalette:
    def __init__(self, colors, names, dwell_seconds=0.6):
        if not colors or len(colors) != len(names):
            raise ValueError("Each palette color needs a name")
        if dwell_seconds <= 0:
            raise ValueError("dwell_seconds must be positive")
        self.colors = tuple(colors)
        self.names = tuple(names)
        self.dwell_seconds = dwell_seconds
        self.bounds = (25, 125, 24 + len(colors) * 88 + (len(colors) - 1) * 10, 118)
        self._target = None
        self._started_at = None
        self._selected = False
        self.progress = 0.0

    def swatchBounds(self, index):
        return (37 + index * 98, 163, 88, 42)

    @staticmethod
    def _inside(point, bounds):
        if point is None:
            return False
        x, y, width, height = bounds
        return x <= point[0] < x + width and y <= point[1] < y + height

    def contains(self, point):
        """Reserve the whole panel, including gaps, for UI interaction."""
        return self._inside(point, self.bounds)

    def update(self, point, hovering, now=None):
        """Return a color index once per completed hover; otherwise None."""
        now = monotonic() if now is None else now
        target = None
        if hovering:
            target = next((i for i in range(len(self.colors))
                           if self._inside(point, self.swatchBounds(i))), None)
        if target != self._target or target is None:
            self._target = target
            self._started_at = now if target is not None else None
            self._selected = False
            self.progress = 0.0
        if target is None:
            return None
        self.progress = min(1.0, max(0.0, (now - self._started_at) / self.dwell_seconds))
        if self.progress >= 1.0 and not self._selected:
            self._selected = True
            return target
        return None

    def draw(self, frame, selected_index, point=None):
        """Render only on the display frame, keeping exports free of controls."""
        x, y, width, height = self.bounds
        cv2.rectangle(frame, (x, y), (x + width - 1, y + height - 1), (30, 30, 30), -1)
        cv2.putText(frame, f"Hover to pick a color ({self.dwell_seconds:g}s)", (x + 12, y + 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        for index, (color, name) in enumerate(zip(self.colors, self.names)):
            sx, sy, sw, sh = self.swatchBounds(index)
            cv2.rectangle(frame, (sx, sy), (sx + sw - 1, sy + sh - 1), color, -1)
            border = (255, 255, 255) if index == selected_index else (90, 90, 90)
            cv2.rectangle(frame, (sx - 2, sy - 2), (sx + sw + 1, sy + sh + 1),
                          border, 2 if index == selected_index else 1)
            cv2.putText(frame, name, (sx, sy + sh + 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            if index == self._target and self.progress > 0:
                cv2.rectangle(frame, (sx, sy + sh + 5),
                              (sx + int((sw - 1) * self.progress), sy + sh + 9),
                              (255, 255, 255), -1)
        if self.contains(point):
            cursor = (int(point[0]), int(point[1]))
            cv2.circle(frame, cursor, 6, (0, 0, 0), 3)
            cv2.circle(frame, cursor, 6, (255, 255, 255), 1)
