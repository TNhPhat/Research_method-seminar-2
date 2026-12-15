"""Exact interventional linear SHAP and conditional selection frequencies."""

import ast
import pandas as pd, numpy as np
from models import cohort, pred
from sklearn.model_selection import KFold
from sklearn.linear_model import ElasticNet
from threadpoolctl import threadpool_limits

d = cohort("matched")
y = d.NASOMETRY3.to_numpy()
one = d.iloc[:, 5:12].to_numpy()
two = d.iloc[:, 12:19].to_numpy()
names = [c[:-2] for c in d.columns[5:12]]
out = pd.read_csv("private/matched.csv")
err = abs(out.pred - out.y).groupby(out.model).mean()
rows = []
with threadpool_limits(1):
    for model, x, labels in [
        ("M1", two, names),
        ("M2", np.c_[two, two - one], names + ["D_" + c for c in names]),
        ("MC", np.c_[one, two], ["pre_" + c for c in names] + names),
    ]:
        if err[model] >= err.persistence:
            continue
        for seed in range(2026, 2036):
            for fold, (tr, te) in enumerate(
                KFold(5, shuffle=True, random_state=seed).split(y)
            ):
                test = (
                    out[(out.seed == seed) & (out.fold == fold) & (out.model == model)]
                    .set_index("ID")
                    .loc[d.index[te]]
                )
                param = ast.literal_eval(test.config.iloc[0])
                z, coefs = pred(x, y, tr, te, details=True)
                phi = (z[te] - z[tr].mean(0)) * coefs[param]
                np.testing.assert_allclose(
                    phi.sum(1) + y[tr].mean(), test.pred, atol=1e-6
                )
                rng = np.random.default_rng(seed * 10 + fold)
                selected = np.zeros(len(labels))
                for _ in range(50):
                    ix = rng.choice(tr, len(tr) // 2, replace=False)
                    sd = x[ix].std(0)
                    h = (x[ix] - x[ix].mean(0)) / np.where(sd > 0, sd, 1)
                    fit = ElasticNet(
                        alpha=param[0], l1_ratio=param[1], max_iter=100000, tol=1e-5
                    ).fit(h, y[ix])
                    selected += abs(fit.coef_) > 1e-8
                for k, i in enumerate(te):
                    for j, label in enumerate(labels):
                        rows.append(
                            [
                                model,
                                seed,
                                fold,
                                d.index[i],
                                label,
                                phi[k, j],
                                selected[j] / 50,
                            ]
                        )
df = pd.DataFrame(rows, columns="model seed fold ID feature shap selection".split())
df.to_csv("private/shap.csv", index=False)
df["magnitude"] = abs(df.shap)
df.groupby(["model", "feature"])[["shap", "magnitude", "selection"]].mean().to_csv(
    "results/interpretation.csv"
)
