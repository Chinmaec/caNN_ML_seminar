"""overview.py - one-page picture of ours vs paper, made from experiments.py's summary.csv.

Run:  python overview.py path/to/summary.csv [out.png]
"""
import csv
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# (label on the chart, text the table name starts with, quantity in summary.csv)
GROUPS = {
    "1. Network accuracy (Heston test set)": [
        (q, "Table 4 (heston", q) for q in ("MSE", "MAE", "MAPE")],
    "2. Calibration, 3 parameters: error (Table 7)": [
        (p, "Table 7", f"mean abs. deviation {p}") for p in ("rho", "vbar", "gamma")],
    "3. Calibration, 5 parameters: error (Table 8)": [
        (p, "Table 8", f"mean abs. deviation {p}") for p in ("rho", "kappa", "vbar", "gamma", "v0")],
    "4. Smile fit on Bates quotes: squared error (Tables 10, 11)": [
        (label, table, "total squared error (ground)") for label, table in (
            ("rare jump", "Table 10, p.22 rare"), ("common jump", "Table 10, p.22 common"),
            ("ATM weighted", "Table 10, p.22 weighting"), ("Bates network", "Table 11"))],
}


def main(csv_path, out_path="overview.png"):
    with open(csv_path, newline="") as fh:
        rows = list(csv.DictReader(fh))

    def ratio(table, quantity):
        r = next(r for r in rows if r["table"].startswith(table) and r["quantity"] == quantity)
        return float(r["ours"]) / float(r["paper"])          # 1 = same error as the paper

    values = {title: [(label, ratio(t, q)) for label, t, q in items] for title, items in GROUPS.items()}
    top = 1.8 * max(v for g in values.values() for _, v in g)
    low = min(0.5, 0.8 * min(v for g in values.values() for _, v in g))
    fig, axes = plt.subplots(len(values), 1, figsize=(8, 9), sharex=True,
                             gridspec_kw={"height_ratios": [len(g) for g in values.values()]})
    for ax, (title, items) in zip(axes, values.items()):
        labels, v = zip(*items)
        ax.barh(labels, [x - low for x in v], left=low, color="#2a78d6", height=0.6)
        for i, x in enumerate(v):
            ax.text(x * 1.05, i, f"{x:.1f}x", va="center", fontsize=9)
        ax.axvline(1.0, color="#0b0b0b", linestyle="--", linewidth=1)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xscale("log")
        ax.set_xlim(low, top)
        ax.invert_yaxis()
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1].set_xlabel("our error divided by the paper's error (log scale; dashed line = same as paper)")
    fig.suptitle("Ours vs paper: shorter bar is better", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)


if __name__ == "__main__":
    main(*sys.argv[1:])
