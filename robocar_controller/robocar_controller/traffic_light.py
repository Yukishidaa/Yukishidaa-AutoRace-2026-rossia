"""Recognize the start traffic light from the robot's RGB camera."""

from __future__ import annotations

import cv2
import numpy as np


class StartTrafficLight:
    def __init__(self) -> None:
        self.color = 'unknown'
        self.green_latched = False
        self._stop_anchor: tuple[float, float] | None = None
        self._stop_frames = 0
        self._green_frames = 0

    @staticmethod
    def _spots(mask: np.ndarray, x0: int, y0: int) -> list[tuple[float, float, int]]:
        count, _, stats, centers = cv2.connectedComponentsWithStats(mask, connectivity=8)
        spots = []
        for label in range(1, count):
            _, _, width, height, area = stats[label]
            if not (3 <= area <= 250 and 2 <= width <= 30 and 2 <= height <= 30):
                continue
            if not 0.45 <= width / height <= 2.2:
                continue
            spots.append((x0 + float(centers[label, 0]), y0 + float(centers[label, 1]), int(area)))
        return spots

    def update(self, image: np.ndarray) -> str:
        if self.green_latched:
            return self.color
        height, width = image.shape[:2]
        x0, x1 = int(width * 0.08), int(width * 0.92)
        # The road markings begin just below the traffic light at the start line.
        y0, y1 = int(height * 0.16), int(height * 0.52)
        hsv = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
        red = cv2.bitwise_or(
            cv2.inRange(hsv, (0, 130, 130), (8, 255, 255)),
            cv2.inRange(hsv, (173, 130, 130), (179, 255, 255)),
        )
        masks = {
            'red': red,
            'yellow': cv2.inRange(hsv, (18, 110, 125), (38, 255, 255)),
            'green': cv2.inRange(hsv, (38, 90, 90), (90, 255, 255)),
        }
        spots = {name: self._spots(mask, x0, y0) for name, mask in masks.items()}
        # Only the red lamp may establish the signal's position. A yellow road
        # marking is otherwise easily mistaken for the yellow lamp.
        if self._stop_anchor is None:
            if spots['red']:
                spot = max(spots['red'], key=lambda item: item[2])
                self._stop_anchor = (spot[0], spot[1])
                self._stop_frames = 1
                self.color = 'red'
            else:
                self.color = 'unknown'
            return self.color

        red_near = [
            spot for spot in spots['red']
            if abs(spot[0] - self._stop_anchor[0]) < 22
            and abs(spot[1] - self._stop_anchor[1]) < 15
        ]
        if red_near and self._stop_frames < 2:
            spot = max(red_near, key=lambda item: item[2])
            self._stop_anchor = (spot[0], spot[1])
            self._stop_frames += 1
        elif self._stop_frames < 2:
            self._stop_anchor = None
            self._stop_frames = 0
            self.color = 'unknown'
            return self.color

        def near_signal(spot: tuple[float, float, int]) -> bool:
            return (abs(spot[0] - self._stop_anchor[0]) < 22
                    and -4 <= spot[1] - self._stop_anchor[1] <= 40)

        # A visible green lamp takes precedence even if a yellow marking is
        # present elsewhere in the image. Keep the red anchor fixed.
        if any(near_signal(spot) for spot in spots['green']):
            self._green_frames += 1
            self.color = 'green' if self._green_frames >= 3 else 'green?'
            if self._green_frames >= 3:
                self.green_latched = True
        else:
            self._green_frames = 0
            if red_near:
                self.color = 'red'
            elif any(near_signal(spot) for spot in spots['yellow']):
                self.color = 'yellow'
            else:
                self.color = 'unknown'
        return self.color
