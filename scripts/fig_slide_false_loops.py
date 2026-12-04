"""Slide figure: false loops on drive 02 (window 30/15, DCS kernel), worst of 20 seeds relative to the clean graph.

  python scripts/fig_slide_false_loops.py      ->  slides/img/false_loops_02.png
Reads results/final30/stress/adversarial.csv (python -m mr_cpu.stress --config configs/kitti_final30.json).
"""
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import lib  # noqa: E402

SEQ = "02"
KS = [0, 1, 2, 4, 8, 16]
SCHEMES = [("vggt_long", "equal weights (VGGT-Long)", "#3a3a3a", "-", "s"),
           ("raw_conf", "raw confidence", "#9a9a9a", "--", "^"),
           ("geometry", "geometry", "#9a9a9a", ":", "D"),
           ("calibrated", "calibrated confidence", "#2b5fad", "-", "o")]


def main():
    rows = list(csv.DictReader(open(lib.ROOT / "results" / "final30" / "stress" / "adversarial.csv")))
    rows = [r for r in rows if r["sequence"] == SEQ]
    clean = {r["scheme"]: float(r["ate_rmse_m"]) for r in rows if r["k"] == "0" and r["kernel"] == "none"}
    worst = {}
    for r in rows:
        if r["kernel"] == "dcs":
            key = (r["scheme"], int(r["k"]))
            worst[key] = max(worst.get(key, 0.0), float(r["ate_rmse_m"]))
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15})
    fig, ax = plt.subplots(figsize=(11, 4.6), dpi=200)
    x = np.arange(len(KS))
    ax.axhspan(0.8, 1.25, color="#eeeeee", zorder=0)
    ax.text(len(KS) - 1.05, 1.07, "true loops kept, false loops rejected", ha="right", va="center", fontsize=13,
            color="#555555")
    for key, label, color, ls, marker in SCHEMES:
        y = [worst[key, k] / clean[key] for k in KS]
        ax.plot(x, y, ls, color=color, lw=2.6 if key == "calibrated" else 2, marker=marker, ms=8, label=label,
                markeredgecolor="white", zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(0.8, 4)
    ax.set_yticks([1, 2, 3], ["1", "2", "3"])
    ax.minorticks_off()
    ax.set_xticks(x, [str(k) for k in KS])
    ax.set_xlabel("false loop closures added")
    ax.set_ylabel("error / error without\nfalse loops (worst of 20)")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, loc="upper left", fontsize=13, ncol=2)
    fig.tight_layout()
    out = lib.ROOT / "slides" / "img" / "false_loops_02.png"
    fig.savefig(out, facecolor="white")
    print("wrote", out)


if __name__ == "__main__":
    main()
