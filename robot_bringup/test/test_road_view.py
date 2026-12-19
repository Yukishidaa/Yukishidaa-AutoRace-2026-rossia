import math
from pathlib import Path
import sys

from nav_msgs.msg import OccupancyGrid
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from road_view import CENTER, SCALE, raster, screen_matrix


def test_robot_up_for_east_and_north():
    for heading in (0., math.pi / 2):
        matrix = screen_matrix((1., 2., heading))
        c, s = math.cos(heading), math.sin(heading)
        np.testing.assert_allclose(matrix @ [1, 2, 1], CENTER)
        np.testing.assert_allclose(matrix @ [1+c, 2+s, 1], CENTER - [0, SCALE])
        np.testing.assert_allclose(matrix @ [1-s, 2+c, 1], CENTER - [SCALE, 0])


def test_grid_cell_centres_and_unknown():
    grid = OccupancyGrid()
    grid.info.width = 3
    grid.info.height = 2
    grid.info.resolution = .1
    grid.info.origin.position.x = -.05
    grid.info.origin.position.y = -.05
    grid.data = [0, 100, -1, 23, 24, 25]
    view = raster(grid, screen_matrix((0., 0., 0.)))
    x, y = CENTER.astype(int)
    assert view[y, x] == 0
    assert view[y-31, x] == 100
    assert view[y-62, x] == 255
    assert view[y, x-31] == 23
    assert view[y, x+31] == 255
