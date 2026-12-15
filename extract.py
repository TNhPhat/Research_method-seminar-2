import numpy as np, pandas as pd, parselmouth as pm
from parselmouth.praat import call
from pathlib import Path

cols = ["F0", "F1", "F2", "F3", "jitter", "shimmer", "HNR"]


def clinical(s):
    d = pd.read_csv(f"private/raw/clinical_Ses{s}.csv", encoding="latin1")
    d = d[d.GROUP == "FESS"].set_index("ID")
    assert d.index.is_unique
    return d


d = clinical(3)[["NASOMETRY3"]].join(clinical(2)[["NASOMETRY2"]])
rows = []
for s in [1, 2]:
    c = clinical(s)
    for i in d.index:
        for task in ["e", "a1", "a2", "a3"]:
            f = Path("private/raw") / f"FESS_ses{s}_{task}_{i:04}.wav"
            if not f.exists():
                assert pd.isna(c.loc[i, task]) or not str(c.loc[i, task]).endswith(
                    ".wav"
                ), f
                continue
            assert f.name.lower() == Path(c.loc[i, task]).name.lower(), f
            a = pm.Sound(str(f))
            T = a.duration
            assert a.n_channels == 1 and a.sampling_frequency == 44100
            clip = np.mean(abs(a.values) >= 0.99997)
            voiced = np.mean(
                a.to_pitch_cc(pitch_floor=75, pitch_ceiling=600).selected_array[
                    "frequency"
                ]
                > 0
            )
            ok = T >= 0.5 and clip <= 0.001 and voiced >= 0.5
            v = [np.nan] * 7
            if ok:
                L = min(1, 0.8 * T)
                b = a.extract_part((T - L) / 2, (T + L) / 2)
                p = b.to_pitch_cc(pitch_floor=75, pitch_ceiling=600)
                mask = p.selected_array["frequency"] > 0
                t = p.xs()[mask]
                h = b.to_harmonicity_cc(0.01, 75, 0.1, 1)
                fm = b.to_formant_burg(
                    maximum_formant=5500 if c.loc[i, "GENDER"] == "female" else 5000
                )
                pp = call(b, "To PointProcess (periodic, cc)", 75, 600)
                args = [0, 0, 1 / 600, 1 / 75, 1.3]
                hv = np.array([call(h, "Get value at time", x, "Linear") for x in t])
                v = [
                    np.median(p.selected_array["frequency"][mask]),
                    *[
                        np.nanmedian([fm.get_value_at_time(k, x) for x in t])
                        for k in [1, 2, 3]
                    ],
                    100 * call(pp, "Get jitter (local)", *args),
                    100 * call([b, pp], "Get shimmer (local)", *args, 1.6),
                    np.nanmean(hv[hv > -150]),
                ]
            rows.append([i, s, task, T, clip, voiced, ok, *v])
q = pd.DataFrame(
    rows, columns=["ID", "visit", "task", "duration", "clip", "voiced", "ok", *cols]
)
q.to_csv("private/qc.csv", index=False)
q.groupby(["task", "visit"]).ok.agg(["size", "sum"]).to_csv("results/qc.csv")
d = d.join(clinical(1)[["AGE", "GENDER"]]).join(clinical(2)[["NASALITY TEST2"]])
assert set(d.GENDER.dropna()) <= {"female", "male"}
d["female"] = d.pop("GENDER").map({"female": 1.0, "male": 0.0})
for vowel in ["e", "a"]:
    data = d.copy()
    for s in (1, 2):
        block = (
            q[q.ok & (q.visit == s) & q.task.str.startswith(vowel)]
            .groupby("ID")[cols]
            .median()
        )
        data = data.join(block.add_suffix("_" + str(s)), how="inner")
    print(vowel, len(data), data.isna().sum().sum())
    data.sort_index().to_csv("private/" + vowel + ".csv")
