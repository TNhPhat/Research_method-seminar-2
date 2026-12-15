from models import cohort
import pandas as pd, numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys

metrics = []
contrasts = []
changes = []
repeats = []
for mode in ["primary", "zeros", "sustained", "common", "matched"] + (
    [] if "--partial" in sys.argv else ["spectral"]
):
    d = cohort(mode)
    f = pd.read_csv("private/" + mode + ".csv")
    assert not f.duplicated(["ID", "seed", "model"]).any()
    assert set(d.index) == set(f.ID) and set(f.seed) == set(range(2026, 2036))
    assert (f.groupby(["ID", "seed"]).fold.nunique() == 1).all()
    assert f.groupby(["ID", "model"]).size().eq(10).all()
    np.testing.assert_allclose(f.y, d.loc[f.ID, "NASOMETRY3"])
    if mode in ("primary", "sustained"):
        fig, axes = plt.subplots(2, 4, figsize=(10, 5), layout="constrained")
        for i, ax in enumerate(axes.flat[:7]):
            name = d.columns[i + 5][:-2]
            a = d.iloc[:, i + 5]
            b = d.iloc[:, i + 12]
            changes.append(
                [
                    mode,
                    name,
                    len(a),
                    a.median(),
                    b.median(),
                    *(b - a).quantile([0.25, 0.5, 0.75]),
                ]
            )
            ax.plot([0, 1], [a, b], color="#286785", alpha=0.32)
            ax.plot([0, 1], [a.median(), b.median()], color="#ca5214", lw=3)
            ax.set_xticks([0, 1], ["Ses1", "Ses2"])
            ax.set_title(name)
        axes.flat[-1].axis("off")
        fig.savefig("private/" + mode + ".png")
    for clipped in [False, True]:
        err = (f.pred.clip(0, 100) if clipped else f.pred) - f.y
        w = f.assign(ae=err.abs()).pivot(
            index=["ID", "seed"], columns="model", values="ae"
        )
        assert np.isfinite(w.values).all()
        for m in w:
            v = err[f.model == m]
            metrics.append(
                [
                    mode,
                    clipped,
                    m,
                    len(d),
                    abs(v).mean(),
                    np.sqrt((v**2).mean()),
                    v.mean(),
                ]
            )
        for a, b in [
            ("M1", "M2"),
            ("M0", "M2"),
            ("MC", "M2"),
            ("M2", "M3"),
            ("M3", "M4"),
            ("persistence", "M2"),
            ("M0", "M4"),
        ]:
            if a not in w or b not in w:
                continue
            delta = w[a] - w[b]
            v = delta.groupby(level=0).mean().values
            byseed = delta.groupby(level=1).mean()
            repeats.extend([mode, clipped, a, b, k, x] for k, x in byseed.items())
            ci = np.quantile(
                np.random.default_rng(2026).choice(v, (2000, len(v))).mean(1),
                [0.025, 0.975],
            )
            omit = (v.sum() - v) / (len(v) - 1)
            contrasts.append(
                [
                    mode,
                    clipped,
                    a,
                    b,
                    v.mean(),
                    *ci,
                    sum(v > 0),
                    sum(byseed > 0),
                    omit.min(),
                    omit.max(),
                ]
            )
for name, rows, labels in [
    ("metrics", metrics, "mode clipped model n MAE RMSE bias"),
    (
        "contrasts",
        contrasts,
        "mode clipped first second delta lower upper patients repeats omit_min omit_max",
    ),
    ("changes", changes, "mode feature n pre early q25 median q75"),
    ("repeats", repeats, "mode clipped first second seed delta"),
]:
    pd.DataFrame(rows, columns=labels.split()).to_csv(
        "results/" + name + ".csv", index=False, float_format="%.8f"
    )
