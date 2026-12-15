import math
import unittest

import numpy as np

from robocar_controller.mppi_geometry import (
    Corridor, braking_poses, corridor_grid, corridor_polygon, footprint_hits,
    footprint_in_grid, has_connected_progress, route_samples, transform,
)


class MppiGeometryTest(unittest.TestCase):
    def setUp(self):
        self.route = route_samples([[-0.4, 0.0], [1.0, 0.0]])
        self.polygon = corridor_polygon(self.route, 0.30)
        self.footprint = np.array([[-0.213, -0.108], [0.066, -0.108], [0.066, 0.108], [-0.213, 0.108]])

    def test_recovery_requires_connected_space_wide_enough_for_robot(self):
        origin = np.array([-0.5, -0.5])
        costs = np.where(corridor_grid(self.polygon, origin, 0.02, 75), 254, 0).astype(np.uint8)
        clear = costs.copy()
        wall_column = 40
        costs[:, wall_column:wall_column + 2] = 254
        start = np.array([0., 0.])
        self.assertFalse(has_connected_progress(costs, origin, 0.02, start, self.route, 0.12))
        costs[22:28, wall_column:wall_column + 2] = 0
        self.assertFalse(has_connected_progress(costs, origin, 0.02, start, self.route, 0.12))
        self.assertTrue(has_connected_progress(clear, origin, 0.02, start, self.route, 0.12))

    def test_occluded_route_cache_has_three_independent_limits(self):
        corridor = Corridor(self.route, self.polygon, (0.0, 0.0, 0.0), 1_000_000_000, 10.0)
        self.assertTrue(corridor.usable((0.08, 0.0, 0.0), 1_800_000_000, 10.8, 1.4, 0.16, 0.18))
        self.assertFalse(corridor.usable((0.08, 0.0, 0.0), 2_500_000_000, 10.8, 1.4, 0.16, 0.18))
        self.assertFalse(corridor.usable((0.08, 0.0, 0.0), 1_500_000_000, 11.5, 1.4, 0.16, 0.18))
        self.assertFalse(corridor.usable((0.17, 0.0, 0.0), 1_800_000_000, 10.8, 1.4, 0.16, 0.18))
        self.assertFalse(corridor.usable((0.86, 0.0, 0.0), 1_800_000_000, 10.8, 1.4, 2.0, 0.18))
        self.assertFalse(corridor.usable((0.08, 0.0, 0.0), 900_000_000, 10.8, 1.4, 0.16, 0.18))

    def test_outside_and_unknown_cells_are_blocking(self):
        origin = np.array([-1.0, -1.0])
        grid = corridor_grid(self.polygon, origin, 0.02, 100)
        self.assertTrue(footprint_in_grid(self.footprint, grid, origin, 0.02))
        rear_sweep = transform(self.footprint, (0.1, 0.17, -math.pi / 4))
        self.assertFalse(footprint_in_grid(rear_sweep, grid, origin, 0.02))
        self.assertFalse(footprint_in_grid(self.footprint, corridor_grid(None, origin, 0.02, 100), origin, 0.02))
        grid[50, 50] = -1
        self.assertFalse(footprint_in_grid(self.footprint, grid, origin, 0.02))

    def test_braking_checks_body_and_can_pass_offset_obstacle(self):
        sweep = list(braking_poses((0.0, 0.0, 0.0), 0.12, 0.0, 0.18, 0.25, 1.6))
        self.assertGreaterEqual(sweep[-1][0], 0.12 * 0.18 + 0.12**2 / (2 * 0.25))
        self.assertFalse(any(footprint_hits(np.array([[0.075, 0.20]]), transform(self.footprint, pose)) for pose in sweep))
        self.assertTrue(any(footprint_hits(np.array([[0.075, 0.00]]), transform(self.footprint, pose)) for pose in sweep))
        rotation = list(braking_poses((0.0, 0.0, 0.0), 0.0, 0.8, 0.20, 0.25, 1.6))
        self.assertTrue(any(footprint_hits(np.array([[-0.16, -0.14]]), transform(self.footprint, pose)) for pose in rotation))


if __name__ == '__main__':
    unittest.main()
