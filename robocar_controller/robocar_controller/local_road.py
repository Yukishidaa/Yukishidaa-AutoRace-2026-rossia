"""Short-range drivable surface reconstructed solely from camera classes and TF."""
from collections import deque
import math

import cv2
import numpy as np

from .mppi_geometry import transform

# x points along image columns in this metric grid, y along rows.
SCALE = 100
ORIGIN = np.array([65, 110])
SIZE = (180, 220)


def curves():
    # Two successive curvatures also represent S bends. These are geometric
    # references only. The lidar-aware controller still selects the motion.
    first, second = np.mgrid[-3.5:3.51:.35, -3.5:3.51:.35].reshape(2, -1)
    k = np.where(np.arange(32) < 14, first[:, None], second[:, None])
    theta = (k.cumsum(axis=1) - .5*k) * .025
    return np.stack((np.cos(theta), np.sin(theta)), axis=-1).cumsum(axis=1)*.025, first, second


class LocalRoad:
    def __init__(self):
        self.paths, a, b = curves()
        self.cost = .001*(a*a+b*b) + .0007*(a-b)**2
        self.u, self.v = np.rint(self.paths*SCALE + ORIGIN).astype(int).transpose(2, 0, 1)
        self.camera = None
        self.reset()

    def reset(self):
        self.frames = deque(maxlen=32)
        self.start = None
        self.last = None

    def project(self, image, camera):
        if camera != self.camera:
            self.camera = camera
            y, x = np.indices(SIZE[::-1], dtype='f')
            x = (x-ORIGIN[0])/SCALE - camera.forward_offset
            y = (y-ORIGIN[1])/SCALE - camera.lateral_offset
            z = camera.camera_height
            c, s = math.cos(camera.pitch), math.sin(camera.pitch)
            depth = np.maximum(.01, x*c + z*s)
            u = camera.width/2 - camera.focal*y/depth
            v = camera.height/2 + camera.focal*(z*c-x*s)/depth
            u[(x <= 0.) | (x*x+y*y > .95**2)] = -1
            self.lookup = u.astype('f'), v.astype('f')
        return cv2.remap(image, *self.lookup, cv2.INTER_NEAREST)

    @staticmethod
    def warp(layer, source, pose):
        angle = source[2]-pose[2]
        matrix = cv2.getRotationMatrix2D(tuple(map(float, ORIGIN)), -math.degrees(angle), 1.)
        delta = np.asarray(source[:2])-pose[:2]
        matrix[:, 2] += SCALE*transform(delta[None], (0., 0., -pose[2]))[0]
        return cv2.warpAffine(layer, matrix, SIZE, flags=cv2.INTER_NEAREST)

    def update(self, image, camera, pose, stamp, now):
        if self.last is not None:
            previous, then = self.last
            if (stamp <= then or math.dist(previous[:2], pose[:2]) > .20
                    or abs(math.remainder(previous[2]-pose[2], math.tau)) > .6):
                self.reset()
                return None
        self.last = pose, stamp
        labels = self.project(image, camera)
        if np.count_nonzero((labels == 2) | (labels == 3)) < 15 or np.count_nonzero(labels == 1) < 350:
            return None
        # The obstacle class has no ground-plane depth. Don't project it onto
        # the floor as free space. Physical obstacles remain in the scan layer.
        layer = np.zeros_like(labels, dtype=np.int16)
        layer[(labels > 0) & (labels <= 3)] = 1
        layer[labels == 4] = -2
        if self.start is None:
            # At startup the area under the body is invisible. Initialize only
            # from a visible road spanning both sides of the optical axis.
            if np.mean(layer[95:126, 91:103] > 0) < .85:
                return None
            self.start = pose
        while self.frames and (stamp - self.frames[0][1] > 15e9 or now - self.frames[0][2] > 35.
                               or math.dist(pose[:2], self.frames[0][0][:2]) > .80):
            self.frames.popleft()
        votes = layer * 3
        for origin, _, _, past in self.frames:
            votes += self.warp(past, origin, pose)
        if not self.frames or math.dist(self.frames[-1][0][:2], pose[:2]) > .025:
            self.frames.append((pose, stamp, now, layer))
        if math.dist(pose[:2], self.start[:2]) < .68:
            seed = np.zeros_like(layer)
            seed[89:132, 25:98] = 1
            votes += self.warp(seed, self.start, pose)
        free = cv2.morphologyEx((votes > 0).astype('uint8'), cv2.MORPH_CLOSE, np.ones((5, 5), 'uint8'))
        contours = cv2.findContours(free, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        outline = next((p for p in contours if cv2.pointPolygonTest(p, (65., 110.), False) >= 0), None)
        if outline is None:
            return None
        dist = cv2.distanceTransform(free, cv2.DIST_L2, 5) / SCALE
        clearance = dist[self.v, self.u]
        for end in (28, 23, 18, 14):
            scores = np.minimum(clearance[:, :end], .34).mean(axis=1) - self.cost
            scores[clearance[:, :end].min(axis=1) < .105] = -np.inf
            best = scores.argmax()
            if np.isfinite(scores[best]):
                path = np.vstack((np.zeros(2), self.paths[best, :end]))
                polygon = (outline[:, 0] - ORIGIN) / SCALE
                return transform(path, pose), transform(polygon, pose)
        return None
