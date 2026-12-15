import csv
from pathlib import Path


def read(name):
    with open("results/" + name + ".csv") as f:
        return list(csv.DictReader(f))


def emit(name, lines):
    lines[-1] = lines[-1][:-2].rstrip()
    Path("paper/sections/" + name + ".tex").write_text(
        "\n".join(lines) + "\n", encoding="utf8"
    )


m = {(x["mode"], x["model"]): x for x in read("metrics") if x["clipped"] == "False"}
rows = []
for model in ["M0", "M1", "M2", "MC", "M3", "M4", "PLS", "SVR", "GPR"]:
    x = m["spectral" if model == "M4" else "primary", model]
    assert x["n"] == "19"
    rows.append(
        model
        + " & "
        + " & ".join(f"{float(x[k]):.3f}" for k in ("MAE", "RMSE", "bias"))
        + r" \\"
    )
emit("scores", rows)
rows = []
for x in read("changes"):
    if x["mode"] == "primary":
        u = (
            "Hz"
            if x["feature"].startswith("F")
            else ("dB" if x["feature"] == "HNR" else "pp")
        )
        rows.append(
            x["feature"].capitalize()
            + " ("
            + u
            + ") & "
            + " & ".join(f"{float(x[k]):.3f}" for k in ("q25", "median", "q75"))
            + r" \\"
        )
emit("paired", [x.replace("Hnr", "HNR") for x in rows])
