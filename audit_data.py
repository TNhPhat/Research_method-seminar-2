import pandas as pd
from pathlib import Path

raw = Path("private/raw")
rows = []
for s in (1, 2, 3):
    c = (
        pd.read_csv(raw / f"clinical_Ses{s}.csv", encoding="latin1")
        .query("GROUP=='FESS'")
        .set_index("ID")
    )
    x = c["NASOMETRY" + ("" if s == 1 else str(s))]
    a = pd.read_csv(raw / f"audiofeatures_Ses{s}.csv", encoding="latin1")
    fess = a.GROUP.str.strip().str.upper().eq("FESS").sum()
    assert (
        fess == 0 and not a.audiopath.str.contains("FESS", case=False, na=False).any()
    )
    rows.append(
        [s, len(a), fess, len(c), x.count(), x.eq(0).sum(), x.mean(), x[x > 0].mean()]
    )
pd.DataFrame(
    rows,
    columns="session released_rows released_fess patients observed zeros mean_all mean_positive".split(),
).to_csv("results/coverage.csv", index=False)
a = pd.read_csv(raw / "audio_comments.csv", encoding="latin1").set_index("ID")
assert a.index.is_unique
flags = pd.DataFrame(index=c.index)
for key, groups in [
    ("vowel_qc", ["AEIOU"]),
    ("sentence_qc", ["WATER", "BRASERO", "DAY", "TABLE"]),
]:
    cols = [g + "_" + t for g in groups for t in ("PRE", "POS2S")]
    flags[key] = a.loc[c.index, cols].notna().any(axis=1)
flags.to_csv("private/flags.csv")
for reviewer in (1, 2):
    sheet = Path(f"private/listener_{reviewer}.csv")
    if not sheet.exists():
        pd.DataFrame(
            {
                "file": sorted(f.name for f in raw.glob("FESS*.wav")),
                "noise": "",
                "interruption": "",
                "task_mismatch": "",
                "tracking": "",
                "usable": "",
                "reason": "",
            }
        ).sample(frac=1, random_state=40 + reviewer).to_csv(sheet, index=False)
