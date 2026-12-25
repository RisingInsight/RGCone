from unittest import TestCase

import numpy as np
import pandas as pd

from reproduce import tables, RESULTS, paired_interval


class TestPaper(TestCase):
    def test_tables(self):
        first, second, third, fourth, city = tables()
        np.testing.assert_allclose(
            first.loc[["Calibrated", "Raw", "Same-edge GBT", "GBT + offset"]],
            [
                [0.2232, 0.1429, 0.2287, 0.8545],
                [0.1420, 0.1930, 0.2697, 0.8534],
                [0.2521, 0.1490, 0.2234, 0.8601],
                [0.1634, 0.1989, 0.2628, 0.8567],
            ],
            atol=0.00005,
        )
        np.testing.assert_allclose(
            second.loc[["Flow", "Diffusion"]],
            [[-0.0992, 0.0458, 0.0433, -0.0124], [-0.1053, 0.0948, 0.0732, -0.0022]],
            atol=0.00005,
        )
        order = ["Raw + Region", "Raw + Weighted Region", "RGCone", "RGCone+"]
        expected = [
            [0.14748, 0.16979, 0.24730, 0.18819, 0.98143, 0.04799],
            [0.15360, 0.16342, 0.24832, 0.18845, 0.98027, 0.04867],
            [0.15711, 0.15734, 0.25789, 0.19078, 0.99100, 0.04929],
            [0.15640, 0.16401, 0.23603, 0.18548, 0.98129, 0.04850],
            [0.14408, 0.17301, 0.24469, 0.18726, 0.87982, 0.04869],
            [0.14894, 0.16436, 0.24215, 0.18515, 0.87995, 0.04896],
            [0.15168, 0.15354, 0.24819, 0.18447, 0.88314, 0.04918],
            [0.15962, 0.16795, 0.23385, 0.18714, 0.88080, 0.05014],
        ]
        np.testing.assert_allclose(
            np.vstack([third.loc[s].loc[order] for s in ("validation", "test")]),
            expected,
            atol=5e-6,
            rtol=0,
        )
        np.testing.assert_array_equal(
            fourth.loc[["Raw", "RGCone", "Weighted"]], [[59, 76, 58], [58, 75, 58], [56, 70, 45]]
        )
        vp = city.loc["Diffusion", "validation"].three_band_mae.unstack("method")
        d = vp.RGCone - vp.Shift
        self.assertEqual((d < 0).sum(), 10)
        np.testing.assert_allclose(paired_interval(d, 20000), [-0.046364, -0.018850], atol=1e-6)
        self.assertAlmostEqual(100 * (-d.mean()) / vp.Shift.mean(), 14.0, places=1)

    def test_figures(self):
        cal = pd.read_csv(RESULTS / "calibration.csv")
        self.assertEqual(cal.pairs.sum(), 10020)
        self.assertAlmostEqual(cal.bias.mean(), 0.132875658, places=9)
        self.assertAlmostEqual(
            100 * (1 - cal.calibrated_mae.mean() / cal.raw_mae.mean()), 58.5, places=1
        )
        late = pd.read_csv(RESULTS / "late.csv")
        np.testing.assert_allclose(
            late[["direct", "propagated"]].sub(late.observed, axis=0).abs().mean(),
            [0.03921, 0.00290],
            atol=0.000005,
        )
        df = pd.read_csv(RESULTS / "interpolation.csv")
        slope = pd.read_csv(RESULTS / "slopes.csv").iloc[0]
        crossing = df[slope.index].to_numpy() - np.outer(df.beta, slope)
        self.assertGreaterEqual(crossing.min(), -1e-7)
        np.testing.assert_allclose(
            df.iloc[-1][["supervised", "outer"]], [0.0413, 0.0443], atol=0.00005
        )

    def test_replays(self):
        logs = pd.read_csv(RESULTS / "conflicts.csv")
        any_conflict = logs[["inner", "supervised", "outer"]].min(axis=1) < 0
        self.assertEqual(
            (len(logs), int(any_conflict.sum()), int((any_conflict & (logs.pooled >= 0)).sum())),
            (8000, 5061, 2907),
        )
        self.assertEqual((logs.residual > 1e-3).sum(), 224)
        rows = pd.read_csv(RESULTS / "transfer.csv")
        rows = rows[rows.band == "three"]
        for name, expected in [("RGCone", 69), ("RGCone+", 63)]:
            x = rows[rows.checkpoint == name]
            self.assertEqual(len(x), 80)
            self.assertEqual((np.sign(x.short) == np.sign(x.full)).sum(), expected)
