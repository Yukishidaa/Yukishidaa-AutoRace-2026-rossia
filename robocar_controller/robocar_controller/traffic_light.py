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
        y0, y1 = int(height * 0.16), int(height * 0.55)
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
        stop_spots = [(name, spot) for name in ('red', 'yellow') for spot in spots[name]]
        if stop_spots:
            if self._stop_anchor is None:
                preferred = [item for item in stop_spots if item[0] == 'red'] or stop_spots
                name, spot = max(preferred, key=lambda item: item[1][2])
            else:
                close = [
                    item for item in stop_spots
                    if abs(item[1][0] - self._stop_anchor[0]) < 22
                    and abs(item[1][1] - self._stop_anchor[1]) < 35
                ]
                if close:
                    name, spot = max(close, key=lambda item: item[1][2])
                else:
                    stop_spots = []
            if stop_spots:
                self._stop_anchor = (spot[0], spot[1])
                self._stop_frames += 1
                self._green_frames = 0
                self.color = name
        if not stop_spots and self._stop_frames >= 2 and self._stop_anchor is not None:
            close_green = [
                spot for spot in spots['green']
                if abs(spot[0] - self._stop_anchor[0]) < 22
                and -4 <= spot[1] - self._stop_anchor[1] <= 40
            ]
            if close_green:
                self._green_frames += 1
                self.color = 'green' if self._green_frames >= 3 else 'green?'
                if self._green_frames >= 3:
                    self.green_latched = True
            else:
                self._green_frames = 0
                self.color = 'unknown'
        elif not stop_spots:
            self.color = 'unknown'
        return self.color
