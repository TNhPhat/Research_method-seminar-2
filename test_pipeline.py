import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet
from models import pred, grid, candidates, cohort


class Validation(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(22)
        self.x = rng.normal(size=(18, 23))
        self.y = rng.normal(size=18)
        self.tr = np.arange(15)
        self.te = np.arange(15, 18)

    def test_reference_solver(self):
        x = self.x[:, :6]
        tr = self.tr
        te = self.te
        z = (x - x[tr].mean(0)) / x[tr].std(0)
        allp = pred(x, self.y, tr, te)
        for j, (a, r) in enumerate(grid):
            ref = ElasticNet(alpha=a, l1_ratio=r, tol=1e-10, max_iter=100000).fit(
                z[tr], self.y[tr]
            )
            np.testing.assert_allclose(allp[j], ref.predict(z[te]), atol=1e-4)

    def test_heldout_invariance(self):
        for name in ["M2", "M4", "GPR", "SVR", "PLS"]:
            p = candidates(name, self.x, self.y, self.tr, self.te)[0]
            x = self.x.copy()
            x[-1] += 1000
            y = self.y.copy()
            y[self.te] = -5000
            q = candidates(name, x, y, self.tr, self.te)[0]
            np.testing.assert_allclose(p[:, :2], q[:, :2], atol=1e-6)

    def test_public_results(self):
        s = pd.read_csv("results/metrics.csv")
        for (mode, clip), g in s.groupby(["mode", "clipped"]):
            if "M1" not in set(g.model):
                continue
            v = g.set_index("model").MAE
            c = pd.read_csv("results/contrasts.csv")
            delta = c[
                (c["mode"] == mode) & (c.clipped == clip) & (c["first"] == "M1")
            ].delta.item()
            self.assertAlmostEqual(v.M1 - v.M2, delta, places=6)

    @unittest.skipUnless(Path("private/primary.csv").exists(), "requires local runs")
    def test_rebuild_metrics_and_splits(self):
        s = pd.read_csv("results/metrics.csv")
        for mode, g in s[~s.clipped].groupby("mode"):
            d = cohort(mode)
            f = pd.read_csv("private/" + mode + ".csv")
            assert list(d.columns[5:]) == [
                k + "_" + v
                for v in "12"
                for k in ("F0", "F1", "F2", "F3", "jitter", "shimmer", "HNR")
            ]
            for row in g.itertuples():
                a = f[f.model == row.model]
                self.assertEqual(len(a), 10 * len(d))
                self.assertTrue(a.groupby("seed").ID.nunique().eq(len(d)).all())
                np.testing.assert_allclose(
                    abs(d.loc[a.ID, "NASOMETRY3"].values - a.pred).mean(),
                    row.MAE,
                    atol=1e-7,
                )
            for (_, fold), a in f.groupby(["seed", "fold"]):
                tr = d.drop(a.ID.unique())
                if "M0" in set(a.model):
                    np.testing.assert_allclose(
                        a[a.model == "M0"].pred, tr.NASOMETRY3.median()
                    )
        x = pd.read_csv("private/primary.csv").query("model=='M3'")
        y = pd.read_csv("private/spectral.csv").query("model=='M3'")
        pd.testing.assert_frame_equal(
            x.reset_index(drop=True), y.reset_index(drop=True)
        )
