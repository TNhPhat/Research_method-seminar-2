import numpy as np, pandas as pd, time
from sklearn.linear_model import enet_path
from sklearn.linear_model import lars_path
from sklearn.exceptions import ConvergenceWarning
import warnings
from sklearn.model_selection import KFold, LeaveOneOut

start = time.time()
grid = sorted(
    [(a, r) for a in [100, 10, 1, 0.1, 0.01, 0.001] for r in [1, 0.9, 0.5, 0.1]],
    reverse=True,
)


def pred(x, y, tr, te, details=False):
    mu = x[tr].mean(0)
    sd = x[tr].std(0)
    z = (x - mu) / np.where(sd > 0, sd, 1)
    m = y[tr].mean()
    out = {}
    coefs = {}
    for r in [1, 0.9, 0.5, 0.1]:
        al = np.array([100, 10, 1, 0.1, 0.01, 0.001])
        X = z[tr]
        Y = y[tr] - m
        n, p = X.shape
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter("always", ConvergenceWarning)
            _, b, gaps = enet_path(X, Y, l1_ratio=r, alphas=al, tol=1e-6, max_iter=4000)
        for k, a in enumerate(al):
            if gaps[k] > 1e-6 * np.mean(Y**2) or (ws and k == 5):
                A = np.vstack([X, np.sqrt(n * a * (1 - r)) * np.eye(p)])
                B = np.r_[Y, np.zeros(p)]
                b[:, k] = lars_path(
                    A,
                    B,
                    method="lasso",
                    alpha_min=n * a * r / (n + p),
                    return_path=False,
                )[2].ravel()
            grad = X.T @ (X @ b[:, k] - Y) / n + a * (1 - r) * b[:, k]
            err = np.where(
                abs(b[:, k]) > 1e-9,
                abs(grad + a * r * np.sign(b[:, k])),
                np.maximum(abs(grad) - a * r, 0),
            )
            if max(err) > 1e-4:
                A = np.vstack([X, np.sqrt(n * a * (1 - r)) * np.eye(p)])
                b[:, k] = lars_path(
                    A,
                    np.r_[Y, np.zeros(p)],
                    method="lasso",
                    alpha_min=n * a * r / (n + p),
                    return_path=False,
                )[2].ravel()
                grad = X.T @ (X @ b[:, k] - Y) / n + a * (1 - r) * b[:, k]
                assert (
                    max(
                        np.where(
                            abs(b[:, k]) > 1e-9,
                            abs(grad + a * r * np.sign(b[:, k])),
                            np.maximum(abs(grad) - a * r, 0),
                        )
                    )
                    < 1e-4
                )
        coefs.update({(a, r): v for a, v in zip(al, b.T)})
        out.update({(a, r): v for a, v in zip(al, (z[te] @ b + m).T)})
    if details:
        return z, coefs
    return np.array([out[g] for g in grid])


from sklearn.cross_decomposition import PLSRegression
from sklearn.svm import SVR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits
import sys


FEATURES = ["F0", "F1", "F2", "F3", "jitter", "shimmer", "HNR"]
CLINICAL = ["AGE", "NASALITY TEST2", "female"]


def acoustic(d, visit):
    return d[[f"{k}_{visit}" for k in FEATURES]].to_numpy(dtype=float)


def prepare(x, tr, binary=()):
    # Preserve positions for attributions. Dropped predictors are identically zero.
    if np.isfinite(x).all():
        return x
    out = np.zeros_like(x, dtype=float)
    for j in range(x.shape[1]):
        v = x[tr, j]
        obs = v[np.isfinite(v)]
        if len(obs) < 0.8 * len(v) or np.ptp(obs) == 0:
            continue
        value = float(obs.mean() > 0.5) if j in binary else np.median(obs)
        out[:, j] = np.where(np.isfinite(x[:, j]), x[:, j], value)
    return out


def splits(n):
    if n < 10:
        raise ValueError("Below ten eligible patients: descriptive results only")
    if n < 15:
        yield 2026, LeaveOneOut()
    else:
        for seed in range(2026, 2036):
            yield seed, KFold(5, shuffle=True, random_state=seed)


def eligible(d, mode):
    valid = d.NASOMETRY3.between(0, 100)
    if mode != "zeros":
        valid &= d.NASOMETRY3.ne(0)
    if mode == "matched":
        valid &= d.NASOMETRY2.between(0, 100) & d.NASOMETRY2.ne(0)
    return d.loc[valid].copy()


def candidates(name, x, y, tr, te):
    if name == "M4":
        spec = x[:, 17:]
        center = spec[tr] - spec[tr].mean(0)
        k = min(4, np.linalg.matrix_rank(center), len(tr) - 1)
        assert k
        x = np.c_[x[:, :17], PCA(k, svd_solver="full").fit(spec[tr]).transform(spec)]
    x = prepare(x, tr, (16,) if name in ("M3", "M4") else ())
    if name not in ("PLS", "SVR", "GPR"):
        return pred(x, y, tr, te), grid
    mu = x[tr].mean(0)
    sd = x[tr].std(0)
    z = (x - mu) / np.where(sd > 0, sd, 1)
    if name == "PLS":
        assert np.linalg.matrix_rank(z[tr]) >= 4
        models = {
            str(k): PLSRegression(n_components=k, scale=False) for k in range(1, 5)
        }
    if name == "SVR":
        models = {
            str((c, g)): SVR(C=c, gamma=g, epsilon=1)
            for c in (1, 10, 100)
            for g in (0.01, 0.1, 1)
        }
    if name == "GPR":
        models = {
            str((l, a)): GaussianProcessRegressor(
                kernel=RBF(l), alpha=a, optimizer=None, normalize_y=True
            )
            for l in (1, 4, 16)
            for a in (0.01, 0.1, 1)
        }
    return np.stack(
        [m.fit(z[tr], y[tr]).predict(z[te]).ravel() for m in models.values()]
    ), list(models)


def cohort(mode):
    d = pd.read_csv(
        "private/" + ("a" if mode in ("sustained", "common") else "e") + ".csv",
        index_col="ID",
    ).sort_index()
    if mode == "common":
        d = d.loc[cohort("primary").index]
    d = eligible(d, mode)
    if mode in ("vowel_qc", "sentence_qc"):
        flag = pd.read_csv("private/flags.csv", index_col="ID")
        d = d.loc[~flag.loc[d.index, mode]]
    if mode in ("spectral", "sentence_qc"):
        d = d.loc[
            d.index.intersection(
                pd.read_csv("private/spec.csv", index_col=0).dropna().index
            )
        ]
    assert d.index.is_unique
    return d


def run(mode):
    d = cohort(mode)
    y = d.NASOMETRY3.to_numpy()
    early = d.NASOMETRY2.to_numpy()
    x1 = acoustic(d, 1)
    x2 = acoustic(d, 2)
    pair = np.c_[x2, x2 - x1]
    clinical = np.c_[pair, d.reindex(columns=CLINICAL)]
    models = dict(M0=None, M1=x2, M2=pair)
    if np.isfinite(pair).all():
        models["MC"] = np.c_[x1, x2]
    if mode == "matched":
        models.update(persistence=None, residual=pair)
    if mode == "primary":
        models.update(M3=clinical, PLS=pair, SVR=pair, GPR=pair)
    if mode in ("spectral", "sentence_qc"):
        models = dict(
            M3=clinical,
            M4=np.c_[
                clinical, pd.read_csv("private/spec.csv", index_col=0).loc[d.index]
            ],
        )
    rows = []
    for seed, outer in splits(len(d)):
        for fold, (tr, te) in enumerate(outer.split(y)):
            inner = [
                (tr[u], tr[v])
                for u, v in KFold(3, shuffle=True, random_state=seed * 10 + fold).split(
                    tr
                )
            ]
            for name, x in models.items():
                config = ""
                if x is None:
                    p = (
                        early[te]
                        if name == "persistence"
                        else np.full(len(te), np.median(y[tr]))
                    )
                else:
                    target = y - early if name == "residual" else y
                    loss = sum(
                        abs(candidates(name, x, target, u, v)[0] - target[v]).sum(1)
                        for u, v in inner
                    ) / len(tr)
                    j = np.flatnonzero(loss <= loss.min() + 1e-8)[0]
                    forecasts, params = candidates(name, x, target, tr, te)
                    config = str(params[j])
                    p = forecasts[j] + (early[te] if name == "residual" else 0)
                rows.extend(
                    [d.index[i], seed, fold, name, y[i], v, config]
                    for i, v in zip(te, p)
                )
    out = pd.DataFrame(rows, columns="ID seed fold model y pred config".split())
    out.to_csv("private/" + mode + ".csv", index=False)
    print(
        mode,
        len(d),
        abs(out.pred - out.y).groupby(out.model).mean(),
        time.time() - start,
        flush=True,
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        for mode in sys.argv[1:] or [
            "primary",
            "matched",
            "zeros",
            "sustained",
            "common",
            "vowel_qc",
        ]:
            run(mode)
