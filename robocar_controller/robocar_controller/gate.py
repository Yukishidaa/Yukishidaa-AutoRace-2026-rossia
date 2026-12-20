"""Camera-only stop bar and striped boom recognition for the AutoRace camera."""

import math

import cv2
import numpy as np

from .lane_geometry import CameraGround


# From the footprint origin to the centre of the transverse stripe. Allow
# for the 66 mm nose, 20 mm half stripe, reaction and braking at 0.18 m/s.
STOP_RANGE = .20


def stop_bar_distance(hsv):
    """Project the centre of a solid transverse marking onto the road (m)."""
    height, width = hsv.shape[:2]
    camera = CameraGround(width, height, width / (2 * math.tan(math.radians(57.5))),
                          .103, .20, .065, -.00567)
    top = height // 2
    white = cv2.inRange(hsv[top:], (0, 0, 165), (180, 65, 255))
    contours, _ = cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if x > .46 * width or x + w < .54 * width or w < .19 * width:
            continue
        (_, _), (a, b), _ = cv2.minAreaRect(contour)
        if h > .27 * w or min(a, b) < .006 * height or cv2.contourArea(contour) < .63*a*b:
            continue
        row = top + y + h / 2
        left = camera.project(x, row)
        right = camera.project(x + w, row)
        # Close to the lens even one cropped finish tile can span 19% of
        # the image. Require a bar wider than two 53 mm tiles on the ground.
        if left and right and left[0] <= .44 and left[1] - right[1] >= .14:
            return left[0]
    return None


def raised_flag(hsv):
    height = hsv.shape[0]
    h, s, v = cv2.split(hsv[:int(.39 * height)])
    red = ((h < 10) | (h > 170)) & (s > 70) & (v > 45)
    components = cv2.connectedComponentsWithStats(red.astype(np.uint8))[2][1:]
    stripes = [(x+w/2, y+h/2, h) for x, y, w, h, area in components
               if h >= .018*height and 1.45*w < h < 6*w and area > .35*w*h]
    for x, y, length in stripes:
        aligned = [u for u, v, size in stripes if abs(v-y) < .28*length
                   and .7*length < size < 1.3*length and abs(u-x) < 1.6*length]
        if len(aligned) >= 4 and max(aligned)-min(aligned) >= length:
            return True
    return False


class CameraGate:
    def __init__(self, fast=False):
        # Extra distance for 0.22 m/s, including camera latency and braking.
        self.stop_range = .27 if fast else STOP_RANGE
        self.hold = False
        self.passing = False
        self.approaching = False
        self.last = 0
        self.confirmations = 0
        self.clear = 0

    def update(self, frame, stamp):
        if stamp <= self.last:
            return
        if stamp - self.last > 250_000_000:
            self.confirmations = 0
        self.last = stamp
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        distance = stop_bar_distance(hsv)
        if self.passing:
            # Do not stop a second time on the same line while crossing it.
            self.clear = self.clear + 1 if distance is None else 0
            if self.clear >= 5:
                self.passing = False
            return
        if not self.hold:
            if distance is not None:
                self.approaching = True
            # Losing a previously seen line during approach also means stop.
            if self.approaching and (distance is None or distance <= self.stop_range):
                self.hold = True
                self.confirmations = 0
            return
        self.confirmations = self.confirmations + 1 if raised_flag(hsv) else 0
        if self.confirmations >= 5:
            self.hold = False
            self.approaching = False
            self.passing = True
            self.clear = 0
