import json
import unittest
from pathlib import Path

from wmlab.horizon import RolloutCurve, reliable_horizon


class HorizonTest(unittest.TestCase):
    def test_first_crossing_before_recovery(self):
        self.assertAlmostEqual(reliable_horizon([1, 4, 9], [0, .15, 0], .05), 2)

    def test_strict_and_censored(self):
        self.assertIsNone(reliable_horizon([1, 3], [0, .05], .05))
        self.assertEqual(reliable_horizon([1, 3], [.05, .1], .05), 1)
        self.assertEqual(reliable_horizon([1, 3], [.2, .1], .05), 1)

    def test_bad_grid_or_late_divergence(self):
        for steps, errors in [([1, 1], [0, .2]), ([2, 1], [.1, .2]),
                              ([1, 2], [.2, float("nan")]), ([1, 2], [.1])]:
            with self.assertRaises(ValueError):
                reliable_horizon(steps, errors, .05)

    def test_units_and_grid(self):
        result = dict(horizons=[1, 3], mse_per_step=[0, 5, 2], mse=[0, 1],
                      nmse_per_step=[0, .5, .2], nmse=[0, .1])
        self.assertEqual(RolloutCurve.from_result(result).compare(.1), (2, None))
        self.assertEqual(RolloutCurve.from_result(result, mode="abs").compare(1), (2, None))

    def test_reference_values(self):
        source = Path(__file__).resolve().parents[1] / "assets/rollouts.json"
        curves = json.loads(source.read_text(encoding="utf8"))["curves"]
        for loop, expected in [("open", [42.99, 64.83, 25.71]),
                               ("closed", [39.01, 51.96, 25.57])]:
            c = curves[loop]
            pair = RolloutCurve(c["steps"], c["point"], c["prefix"]).compare(.05)
            held = reliable_horizon(c["steps"], c["held"], .05)
            self.assertEqual([round(v, 2) for v in (*pair, held)], expected)
