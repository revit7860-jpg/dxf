import unittest

import numpy as np

from convert_v3_1 import trace_paths


class TracePathsTests(unittest.TestCase):
    def test_crossing_continues_straight_through(self):
        skeleton = np.zeros((11, 11), dtype=np.uint8)
        skeleton[5, 1:10] = 1
        skeleton[1:10, 5] = 1

        paths = trace_paths(skeleton)

        self.assertEqual(len(paths), 2)
        self.assertTrue(all(any(np.array_equal(point, [5, 5]) for point in path)
                            for path in paths))
        endpoints = {tuple(point) for path in paths for point in (path[0], path[-1])}
        self.assertEqual(endpoints, {(1, 5), (9, 5), (5, 1), (5, 9)})

    def test_t_junction_keeps_the_straight_line_continuous(self):
        skeleton = np.zeros((10, 11), dtype=np.uint8)
        skeleton[3, 2:9] = 1
        skeleton[3:8, 5] = 1

        paths = trace_paths(skeleton)

        self.assertEqual(len(paths), 2)
        through_paths = [
            path for path in paths
            if any(np.array_equal(point, [5, 3]) for point in path)
        ]
        self.assertEqual(len(through_paths), 2)
        horizontal = next(path for path in through_paths
                          if {tuple(path[0]), tuple(path[-1])} == {(2, 3), (8, 3)})
        self.assertEqual({tuple(horizontal[0]), tuple(horizontal[-1])}, {(2, 3), (8, 3)})
        branch = next(path for path in through_paths if path is not horizontal)
        self.assertEqual({tuple(branch[0]), tuple(branch[-1])}, {(5, 3), (5, 7)})

    def test_diagonal_line_is_one_path(self):
        skeleton = np.zeros((8, 8), dtype=np.uint8)
        for i in range(1, 7):
            skeleton[i, i] = 1

        paths = trace_paths(skeleton)

        self.assertEqual(len(paths), 1)
        self.assertEqual(tuple(paths[0][0]), (1, 1))
        self.assertEqual(tuple(paths[0][-1]), (6, 6))

    def test_empty_skeleton_has_no_paths(self):
        self.assertEqual(trace_paths(np.zeros((5, 5), dtype=np.uint8)), [])


if __name__ == "__main__":
    unittest.main()
