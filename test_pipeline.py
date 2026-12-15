import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet
from models import pred, grid, candidates, cohort, eligible, prepare, splits


class Validation(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(22)
        self.x = rng.normal(size=(18, 23))
        self.y = rng.normal(size=18)
        self.tr = np.arange(15)
        self.te = np.arange(15, 18)

    def test_missing_and_small_cohorts(self):
        d = pd.DataFrame(
            dict(
                NASOMETRY3=[8, 0, np.nan, 10],
                NASOMETRY2=[np.nan, 7, 3, 2],
                AGE=[np.nan] * 4,
            )
        )
        self.assertEqual(list(eligible(d, "primary").index), [0, 3])
        self.assertEqual(list(eligible(d, "matched").index), [3])
        self.assertEqual(list(eligible(d, "zeros").index), [0, 1, 3])
        x = np.array(
            [
                [1, 0, 1],
                [2, 0, np.nan],
                [3, 1, np.nan],
                [4, 0, 2],
                [np.nan, np.nan, 3],
                [999, 1, 999],
            ]
        )
        np.testing.assert_allclose(prepare(x, np.arange(5), (1,))[4], [2.5, 0, 0])
        self.assertEqual(len(list(splits(10))), 1)
        with self.assertRaises(ValueError):
            list(splits(9))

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
        for mode, g in s.groupby("mode"):
            d = cohort(mode)
            f = pd.read_csv("private/" + mode + ".csv")
            assert set(d.columns).issuperset(
                [
                    k + "_" + v
                    for v in "12"
                    for k in ("F0", "F1", "F2", "F3", "jitter", "shimmer", "HNR")
                ]
            )
            for row in g.itertuples():
                a = f[f.model == row.model]
                self.assertEqual(len(a), len(list(splits(len(d)))) * len(d))
                self.assertTrue(a.groupby("seed").ID.nunique().eq(len(d)).all())
                self.assertEqual(len(d), row.n)
                preds = a.pred.clip(0, 100) if row.clipped else a.pred
                errors = preds.to_numpy() - d.loc[a.ID, "NASOMETRY3"].to_numpy()
                np.testing.assert_allclose(
                    [abs(errors).mean(), np.sqrt((errors**2).mean()), errors.mean()],
                    [row.MAE, row.RMSE, row.bias],
                    rtol=0,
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
