"""Audit metadata without executing any pickle instructions."""

import pickletools, glob, collections, pandas as pd

counts = collections.Counter()
for f in glob.glob("private/raw/*_e_*.pkl"):
    ops = list(pickletools.genops(open(f, "rb")))
    i = next(i for i, (_, b, _) in enumerate(ops) if b == "AntiF2")
    j = next(i for i, (_, b, _) in enumerate(ops) if b == "zOrder")
    counts[ops[i + 2][0].name, ops[j + 2][1]] += 1
assert sum(counts.values()) == 54
pd.DataFrame(
    [(a, z, n) for (a, z), n in counts.items()],
    columns=["second_track_opcode", "zero_order", "files"],
).to_csv("results/anti_audit.csv", index=False)
print(counts)
