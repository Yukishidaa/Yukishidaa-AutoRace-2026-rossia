#!/usr/bin/env python3
"""Safety-relevant geometric and cache invariants of the offline pilot."""
import unittest
import numpy as np
from generate_scenes import box, evaluate, simulated_lidar
from bag_snapshots import retained_path, tf


class PilotTests(unittest.TestCase):
    def test_blocked_and_clear_corridors(self):
        clear = evaluate(0, .65, [], 0)
        blocked = evaluate(0, .65, [box(.6, 0, .12, .85)], 0)
        self.assertTrue(clear['valid'])
        self.assertFalse(blocked['valid'])
        self.assertEqual(blocked['reason'], 'collision')

    def test_laser_pose_and_unknown_return(self):
        scan = simulated_lidar([(.5, 0., .12, .17)])
        self.assertAlmostEqual(scan['ranges_m'][0], .57, places=3)
        self.assertIsNone(scan['ranges_m'][180])
        self.assertFalse(scan['valid_return_mask'][180])

    def test_memory_transform_and_expiry(self):
        points = np.array([[.4, .1], [.5, .1]])
        origin = [1., 2., .4]; world = tf(points, origin)
        self.assertTrue(np.allclose(tf(world, origin, inverse=True), points))
        memory = (10., origin, world)
        self.assertTrue(retained_path(memory, origin, 10.9))
        self.assertFalse(retained_path(memory, origin, 11.01))
        self.assertFalse(retained_path(memory, [1.16, 2., .4], 10.2))
        self.assertFalse(retained_path(memory, origin, 9.9))


if __name__ == '__main__': unittest.main()
