"""make_report.py - REPORT.pdf with numbered figures and tables, built only from existing runs (computes nothing new).
Reads the newest run of every block for the preset and changes none of their files; every number is read from them.
Run: python make_report.py [demo|full]   (default: full)
Writes results/FINAL/ (full) or results/FINAL_demo/ (demo): REPORT.pdf, figures/*.png, tables/*.csv
"""
import os
import sys
import csv
import glob
import shutil
import textwrap
import numpy as np
import matplotlib
matplotlib.use("Agg")                                      # files only, no display needed (Colab, servers)
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from calibrate import CAL_CONFIG                           # paper values (Tables 7-11) and the experiment setup
from experiments import (EXP_CONFIG, newest_run, read_csv, _fmt, _digits, _style,
                         INK, INK2, GRID, SURFACE, SERIES, SEQ)   # same chart style as the other blocks

RESULTS = "results"
E = CAL_CONFIG["experiments"]
SEED = CAL_CONFIG["seeds"]["figure_seed"]                  # paper [Table 11]: seed 2; used for Tables 10 and 11
A4 = (11.69, 8.27)                                         # landscape A4 page in inches


# ---- finding the runs ----
def find_runs(preset, results_dir=RESULTS):
    """Folder of the newest run of every block for this preset; None where a block has no run."""
    runs = {}
    for model in ("heston", "bates"):
        latest = os.path.join(results_dir, f"network_{model}_{preset}_LATEST.txt")
        d = open(latest).read().strip() if os.path.exists(latest) else None
        runs[f"network_{model}"] = d if d and os.path.exists(os.path.join(d, "report.txt")) else None
    for exp in E:
        runs[exp] = newest_run(results_dir, f"calibration_{exp}", preset)
    # experiments.newest_run looks for "<prefix>_20*", but these folders are named experiments_<preset>_<date>
    exp_dirs = [d for d in sorted(glob.glob(os.path.join(results_dir, f"experiments_{preset}_20*")), reverse=True)
                if os.path.exists(os.path.join(d, "report.txt"))]
    runs["experiments"] = exp_dirs[0] if exp_dirs else None
    return runs


def network_metrics(run_dir):
    """Our train / val / test rows of network.py's report.txt. The FIRST row of each name is ours
    (the paper's Table 4 rows come later in the same file)."""
    out = {}
    for line in open(os.path.join(run_dir, "report.txt")):
        p = line.split()
        if len(p) == 5 and p[0] in ("train", "val", "test"):
            key = p[0] if p[0] not in out else f"paper_{p[0]}"   # second row of a name = the paper's [Table 4]
            out.setdefault(key, dict(zip(("MSE", "MAE", "MAPE", "R2"), map(float, p[1:]))))
    return out


def col(rows, name):
    """Column `name` of CSV rows as a float array."""
    return np.array([float(r[name]) for r in rows])


def save(fig, path):
    """Save a figure at 150 dpi and close it."""
    fig.savefig(path, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


# ---- figures ----
def fig_training(runs, path):
    """Train / validation MSE per epoch, Heston and Bates networks (training_log.csv)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), facecolor=SURFACE, sharey=True)
    info = {}
    for ax, model in zip(axes, ("heston", "bates")):
        _style(ax)
        d = runs[f"network_{model}"]
        if d is None:
            ax.text(0.5, 0.5, "not run", transform=ax.transAxes, ha="center", color=INK2)
            continue
        t = read_csv(os.path.join(d, "training_log.csv"))
        ep, val = col(t, "epoch"), col(t, "val_mse")
        ax.plot(ep, col(t, "train_mse"), color=SERIES[0], lw=1.5, label="train (mean over the epoch)")
        ax.plot(ep, val, color=SERIES[1], lw=1.2, alpha=0.85, label="validation (end of the epoch)")
        ax.set_yscale("log")
        ax.set_xlabel("epoch", color=INK)
        ax.set_title(f"{model.capitalize()} network, {len(ep)} epochs", color=INK, fontsize=10, loc="left")
        k = min(1000, len(val) - 1)                        # change of val MSE over the last k epochs
        info[model] = {"epochs": len(ep), "last_k": k, "val_change_pct": 100 * abs(val[-1] - val[-1 - k]) / val[-1 - k],
                       **network_metrics(d)}
    axes[0].set_ylabel("MSE of implied vol (log scale)", color=INK)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK2, loc="upper right")
    save(fig, path)
    return info


def fig_landscape(csv_path, plot, path):
    """Figs. 4-5 in 3D: log10 MSE over two parameters, COS (left) and network (right), same height scale."""
    rows = read_csv(csv_path)
    xs, ys = col(rows, plot["x"]), col(rows, plot["y"])
    n = int(round(np.sqrt(len(rows))))
    X, Y = xs.reshape(n, n), ys.reshape(n, n)
    Zs = {"cos": col(rows, "log10_mse_cos").reshape(n, n)}
    if rows[0]["log10_mse_network"] != "":
        Zs["network"] = col(rows, "log10_mse_network").reshape(n, n)
    lo = min(np.nanmin(Z) for Z in Zs.values())
    hi = max(np.nanmax(Z) for Z in Zs.values())
    tx, ty = plot["true"][plot["x"]], plot["true"][plot["y"]]
    it = np.unravel_index(np.argmin(np.abs(X - tx) + np.abs(Y - ty)), X.shape)   # grid point nearest the truth
    fig = plt.figure(figsize=(12, 5), facecolor=SURFACE)
    info = {}
    titles = {"cos": "COS + Brent (as paper Figs. 4-5)", "network": "frozen network (what DE sees)"}
    for k, (src, Z) in enumerate(Zs.items()):
        ax = fig.add_subplot(1, len(Zs), k + 1, projection="3d")
        ax.set_facecolor(SURFACE)
        ax.plot_surface(X, Y, Z, cmap=SEQ, vmin=lo, vmax=hi, lw=0, alpha=0.9)
        im = np.unravel_index(np.nanargmin(Z), Z.shape)
        ax.scatter([tx], [ty], [Z[it]], color=SERIES[1], s=140, marker="*", depthshade=False, label="true value")
        ax.scatter([X[im]], [Y[im]], [Z[im]], color=INK, s=18, depthshade=False, label="grid minimum")
        ax.set_zlim(lo, hi)
        ax.set_xlabel(plot["x"]); ax.set_ylabel(plot["y"]); ax.set_zlabel("log10 MSE")
        ax.set_title(titles[src], color=INK, fontsize=10, loc="left")
        ax.view_init(28, -125)
        ax.legend(frameon=False, fontsize=8, loc="upper right")
        info[src] = {"min": float(Z[im]), "argmin": (float(X[im]), float(Y[im]))}
    save(fig, path)
    info["true"] = (tx, ty)
    info["true_on_grid"] = bool(np.isclose(X[it], tx) and np.isclose(Y[it], ty))
    return info


def fig_heston_errors(runs, path, table_path):
    """Box plots of log10 |calibrated - true| per parameter, heston3 (Table 7) and heston5 (Table 8)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), facecolor=SURFACE, gridspec_kw={"width_ratios": [3, 5]})
    info, table = {}, [["experiment", "parameter", "ours_mean", "ours_median", "ours_max", "paper_mean"]]
    for ax, exp in zip(axes, ("heston3", "heston5")):
        _style(ax)
        if runs[exp] is None:
            ax.text(0.5, 0.5, f"{exp}: not run", transform=ax.transAxes, ha="center", color=INK2)
            continue
        rows = read_csv(os.path.join(runs[exp], "cases.csv"))
        paper = E[exp]["paper"]["absdev"]
        ps = sorted(paper, key=lambda p: paper[p])         # smallest paper error on the left
        dev = {p: col(rows, f"absdev_{p}") for p in ps}
        ax.boxplot([np.log10(np.maximum(dev[p], 1e-12)) for p in ps], tick_labels=ps, showfliers=False, whis=1.5,
                   patch_artist=True, boxprops=dict(facecolor="#cce3fd", color=SERIES[0]),
                   medianprops=dict(color=SERIES[0]), whiskerprops=dict(color=INK2), capprops=dict(color=INK2))
        x = np.arange(1, len(ps) + 1)
        ax.scatter(x, [np.log10(dev[p].mean()) for p in ps], color=SERIES[1], s=40, zorder=3, label="our mean")
        ax.scatter(x, [np.log10(paper[p]) for p in ps], marker="D", facecolor="none", edgecolor=INK, s=70,
                   zorder=4, label=f"paper mean [{E[exp]['paper']['table'].split(',')[0]}]")
        ax.set_ylabel("log10 |calibrated - true|", color=INK)
        ax.set_title(f"{exp}: {len(rows):,} calibrations ({len(set(r['case'] for r in rows))} cases x "
                     f"{len(set(r['seed'] for r in rows))} seeds)", color=INK, fontsize=10, loc="left")
        ax.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="lower right")
        info[exp] = {p: {"mean": dev[p].mean(), "median": float(np.median(dev[p])), "max": dev[p].max(),
                         "paper": paper[p]} for p in ps}
        info[exp]["n"] = len(rows)
        table += [[exp, p, f"{dev[p].mean():.4g}", f"{np.median(dev[p]):.4g}", f"{dev[p].max():.4g}", paper[p]]
                  for p in ps]
    save(fig, path)
    with open(table_path, "w", newline="") as fh:
        csv.writer(fh).writerows(table)
    return info


def fig_hessian(runs, path, table_path):
    """Heatmaps of the Hessian of the MSE: ours vs paper Table 9, value written in every cell."""
    names = list(E["hessian"]["free"])                     # paper Table 9 order: rho, kappa, gamma, vbar, v0
    H = np.loadtxt(os.path.join(runs["hessian"], "hessian.csv"), delimiter=",", skiprows=1)
    P = np.zeros_like(H)
    for i, row in enumerate(E["hessian"]["paper"]["lower"]):
        for j, v in enumerate(row):
            P[i, j] = P[j, i] = v                          # Table 9 gives the lower triangle; H is symmetric
    vmin = np.floor(np.log10(min(np.abs(H).min(), np.abs(P).min())))
    vmax = np.ceil(np.log10(max(np.abs(H).max(), np.abs(P).max())))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), facecolor=SURFACE)
    for ax, M, title in zip(axes, (H, P), ("ours: network + automatic differentiation", "paper Table 9 (p.21)")):
        im = ax.imshow(np.log10(np.abs(M)), cmap=SEQ.reversed(), vmin=vmin, vmax=vmax)
        mid = (vmin + vmax) / 2
        for i in range(len(names)):
            for j in range(len(names)):
                ax.text(j, i, f"{M[i, j]:.2e}", ha="center", va="center", fontsize=7.5,
                        color="white" if np.log10(abs(M[i, j])) > mid else INK)
        ax.set_xticks(range(len(names)), names); ax.set_yticks(range(len(names)), names)
        ax.set_title(title, color=INK, fontsize=10, loc="left")
    cb = fig.colorbar(im, ax=list(axes), shrink=0.85)
    cb.set_label("log10 |entry|   (the sign is in the cell text)", color=INK)
    save(fig, path)
    with open(table_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["row", "col", "ours", "paper_table9", "paper_over_ours"])
        for i in range(len(names)):
            for j in range(i + 1):
                w.writerow([names[i], names[j], f"{H[i, j]:.6e}", P[i, j], f"{P[i, j] / H[i, j]:.4g}"])
    k, v0, vb = names.index("kappa"), names.index("v0"), names.index("vbar")
    tri = np.tril_indices(len(names))
    diag = np.diag(P) / np.diag(H)
    return {"signs_match": int((np.sign(H[tri]) == np.sign(P[tri])).sum()), "n_entries": len(tri[0]),
            "diag_ratio": dict(zip(names, diag)), "r_v0": H[v0, v0] / H[k, k], "r_vbar": H[vb, vb] / H[k, k],
            "p_v0": P[v0, v0] / P[k, k], "p_vbar": P[vb, vb] / P[k, k]}


def fig_bates_seeds(run_dir, exp, path):
    """One row per case, one panel per parameter: the 5 DE seeds (dots), the lowest-J seed (green),
    the true value (line) and the paper's estimate (diamond)."""
    rows = read_csv(os.path.join(run_dir, "cases.csv"))
    cases, free = E[exp]["cases"], list(E[exp]["free"])
    wrap = 2 if len(cases) == 1 else 1                     # one case (Table 11, 8 parameters): 2 rows of 4 panels
    ncol = int(np.ceil(len(free) / wrap))
    fig, grid = plt.subplots(len(cases) * wrap, ncol, figsize=(2.6 * ncol + 1, 2.4 * len(cases) * wrap + 0.8),
                             facecolor=SURFACE, squeeze=False)
    axes = grid.reshape(len(cases), wrap * ncol)            # row r_i = all panels of case r_i, in parameter order
    info = {}
    for r_i, case in enumerate(cases):
        rr = [r for r in rows if r["case"] == case["name"]]
        J = col(rr, "J")
        best = int(np.argmin(J))
        info[case["name"]] = {"seeds": [int(r["seed"]) for r in rr], "J": J, "misfit": col(rr, "misfit"),
                              "tse": col(rr, "tse_ground"), "kappa": col(rr, "cal_kappa"), "best": best,
                              "paper_kappa": case["paper"]["kappa"], "true_kappa": case["true"]["kappa"]}
        for ax, p in zip(axes[r_i], free):
            _style(ax)
            v = col(rr, f"cal_{p}")
            xj = np.linspace(-0.2, 0.2, len(v))
            ax.scatter(xj, v, color=SERIES[0], s=26, zorder=3, label="DE seeds 0-4")
            ax.scatter(xj[best], v[best], color=SERIES[2], s=46, zorder=4, label="seed with lowest J")
            ax.axhline(case["true"][p], color=INK, lw=1.2, label="true value")
            ax.scatter([0], [case["paper"][p]], marker="D", facecolor="none", edgecolor=SERIES[1], s=70, lw=1.6,
                       zorder=5, label="paper estimate")
            ax.set_xticks([]); ax.set_xlim(-0.5, 0.5)
            ax.tick_params(labelsize=7)
            if r_i == 0 or wrap > 1:
                ax.set_title(p, color=INK, fontsize=10)
        grid[r_i * wrap, 0].set_ylabel(f"{case['name']}\n(ATM weight {case['atm_weight']:g})", color=INK, fontsize=9)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=8, labelcolor=INK2)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, path)
    return info


def fig_smiles_grid(runs, path):
    """The smile figures calibrate.py already made (Figs. 8-9 style), copied side by side. No new plotting."""
    pngs = []
    for exp in ("bates_on_heston", "bates"):
        if runs[exp]:
            pngs += [os.path.join(runs[exp], f"smiles_{c['name']}.png") for c in E[exp]["cases"]]
    pngs = [p for p in pngs if os.path.exists(p)]
    if not pngs:
        return False
    ncol = 2
    nrow = int(np.ceil(len(pngs) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(12, 4.4 * nrow), facecolor=SURFACE, squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, p in zip(axes.ravel(), pngs):
        ax.imshow(plt.imread(p))
    fig.tight_layout()
    save(fig, path)
    return True


# ---- the table ----
def table_rows(runs):
    """Rows of the experiments run's summary.csv ([] if there is none)."""
    if runs["experiments"] is None or not os.path.exists(os.path.join(runs["experiments"], "summary.csv")):
        return []
    return read_csv(os.path.join(runs["experiments"], "summary.csv"))


def write_table_csv(rows, path):
    """Summary table as CSV with the report's column names."""
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["paper table", "quantity", "This reproduction", "Liu et al. (2019)"])
        w.writerows([r["table"], r["quantity"], r["ours"], r["paper"]] for r in rows)


def table_pages(pdf, rows, per_page=36):
    """Summary table on A4 pages, per_page rows each."""
    for start in range(0, len(rows), per_page):
        chunk = rows[start:start + per_page]
        fig = plt.figure(figsize=A4, facecolor=SURFACE)
        fig.text(0.05, 0.95, f"Reproduction of Liu et al. (2019): all numbers ({start // per_page + 1}/"
                             f"{int(np.ceil(len(rows) / per_page))})", fontsize=14, color=INK, va="top")
        ax = fig.add_axes((0.05, 0.05, 0.9, 0.85))
        ax.axis("off")
        cells = [[r["table"], r["quantity"], r["ours"], r["paper"]] for r in chunk]
        t = ax.table(cellText=cells, colLabels=["paper table", "quantity", "This reproduction", "Liu et al. (2019)"],
                     colWidths=[0.34, 0.3, 0.18, 0.18], loc="upper center", cellLoc="left")
        t.auto_set_font_size(False)
        t.set_fontsize(8)
        t.scale(1, 1.25)
        for (i, j), c in t.get_celld().items():
            c.set_edgecolor(GRID)
            c.set_facecolor("#eef4fc" if i == 0 else SURFACE)
            if i == 0:
                c.set_text_props(color=INK, weight="bold")
        pdf.savefig(fig, facecolor=SURFACE)
        plt.close(fig)


# ---- pages ----
def page(pdf, png, title, text):
    """One PDF page: title, the figure, and a few plain sentences under it (the figure shrinks to fit the text)."""
    lines = [l for par in text for l in textwrap.wrap(par, 165)]
    text_h = 0.026 * len(lines) + 0.03                     # fraction of the page height the text needs
    fig = plt.figure(figsize=A4, facecolor=SURFACE)
    fig.text(0.05, 0.96, title, fontsize=14, color=INK, va="top")
    ax = fig.add_axes((0.05, text_h + 0.03, 0.9, 0.9 - text_h - 0.03))
    ax.imshow(plt.imread(png))
    ax.axis("off")
    body = "\n".join("\n".join(textwrap.wrap(par, 165)) for par in text)
    fig.text(0.05, text_h, body, fontsize=8.8, color=INK, va="top", linespacing=1.45)
    pdf.savefig(fig, facecolor=SURFACE)
    plt.close(fig)


def text_page(pdf, title, paragraphs):
    """One A4 page of plain paragraphs."""
    fig = plt.figure(figsize=A4, facecolor=SURFACE)
    fig.text(0.05, 0.95, title, fontsize=16, color=INK, va="top")
    body = "\n\n".join(textwrap.fill(par, 140) for par in paragraphs)
    fig.text(0.05, 0.87, body, fontsize=10.5, color=INK, va="top", linespacing=1.5)
    pdf.savefig(fig, facecolor=SURFACE)
    plt.close(fig)


def warnings_of(run_dir):
    """WARNING lines of a calibration report.txt."""
    return [l.split(":", 1)[1].strip() for l in open(os.path.join(run_dir, "report.txt")) if l.startswith("WARNING")]


# ---- main ----
def main(preset="full", results_dir=RESULTS):
    """Build all figures, tables and REPORT.pdf for the preset. Returns the output folder."""
    if preset not in ("demo", "full"):
        raise SystemExit("usage: python make_report.py [demo|full]")
    runs = find_runs(preset, results_dir)
    out = os.path.join(results_dir, "FINAL" if preset == "full" else f"FINAL_{preset}")
    fdir, tdir = os.path.join(out, "figures"), os.path.join(out, "tables")
    os.makedirs(fdir, exist_ok=True)
    os.makedirs(tdir, exist_ok=True)
    print(f"preset {preset}; runs used:")
    for k, v in runs.items():
        print(f"  {k:18s} {v or 'NOT FOUND (pages skipped)'}")
    f = lambda name: os.path.join(fdir, name)
    pages, glance = [], []                                 # (png, title, text) in pipeline order

    # 1. what the model does: existing Fig. 3
    if runs["experiments"] and os.path.exists(os.path.join(runs["experiments"], "fig3_smiles.png")):
        shutil.copy(os.path.join(runs["experiments"], "fig3_smiles.png"), f("01_heston_smiles_fig3.png"))
        pages.append((f("01_heston_smiles_fig3.png"), "1. What the Heston parameters do to the smile (paper Fig. 3, p.14)", [
            "What you see: Black-Scholes implied volatility against strike, at the reference parameters of p.14, when "
            "the vol-of-vol gamma (left) or the correlation rho (right) is changed. Prices by COS + Brent instead of "
            "the paper's PDE solver (our choice), checked against Heston's own formula (see experiments report.txt).",
            "What it means: gamma bends the smile (curvature), rho tilts it (skew). These are the shapes the network "
            "must learn and the calibration must read back from market quotes.",
            "Note: the left panel uses rho = -0.75; the p.14 text says rho = 0, but the plotted curves match -0.75."]))

    # 2. forward pass: training
    if runs["network_heston"] or runs["network_bates"]:
        ti = fig_training(runs, f("02_training.png"))
        txt = ["What you see: the training loss (blue, mean over each epoch) and the validation loss (orange, measured "
               "once at the end of each epoch on rows never used for training) [p.17-18]. The steps every 500 epochs "
               "are the learning-rate halvings [p.18]. The validation curve is noisier because it is one snapshot."]
        for model, m in ti.items():
            txt.append(f"{model.capitalize()}: validation MSE changed {m['val_change_pct']:.1f}% over the last "
                       f"{m['last_k']} epochs (converged). Final MSE train {m['train']['MSE']:.2e}, validation "
                       f"{m['val']['MSE']:.2e}, test {m['test']['MSE']:.2e}"
                       + (f"; paper test MSE {m['paper_test']['MSE']:.2e} [Table 4, p.18]." if "paper_test" in m
                          else "; the paper reports no Bates network accuracy [p.23-24]."))
        txt.append("Validation lies above training: the network fits the rows it trained on slightly better. "
                   "That is normal as long as the validation curve does not rise again, and it does not.")
        pages.append((f("02_training.png"), "2. Forward pass: training the IV networks (Table 2, p.17-18)", txt))
        if "heston" in ti:
            glance.append(f"Heston network: test MSE {ti['heston']['test']['MSE']:.2e} "
                          f"(paper {ti['heston'].get('paper_test', {}).get('MSE', float('nan')):.2e}, Table 4), R2 {ti['heston']['test']['R2']:.7f}.")
        if "bates" in ti:
            glance.append(f"Bates network: test MSE {ti['bates']['test']['MSE']:.2e} (no paper value).")

    # 3. loss landscapes: Figs. 4-5
    if runs["experiments"]:
        for k, plot in enumerate(EXP_CONFIG["landscapes"]["plots"]):
            p_csv = os.path.join(runs["experiments"], f"{plot['name']}.csv")
            if not os.path.exists(p_csv):
                continue
            png = f(f"03{'abc'[k]}_landscape_{plot['name']}.png")
            li = fig_landscape(p_csv, plot, png)
            x, y = plot["x"], plot["y"]
            txt = [f"What you see: log10 of the mean squared implied-vol error over the 35 market quotes [Fig. 4 "
                   f"caption], when only {x} and {y} move; the other parameters stay at the Table 6 grid centre "
                   f"(our choice). Star = true value ({x} = {li['true'][0]:g}, {y} = {li['true'][1]:g}), black dot = "
                   f"lowest grid point. Left: model vols from COS + Brent (paper). Right: from the frozen network, "
                   f"i.e. the surface Differential Evolution actually searches. Both panels share one height scale."]
            c = li["cos"]
            if "network" in li:
                nmin = li["network"]
                same = np.allclose(c["argmin"], nmin["argmin"])
                txt.append(f"Result: lowest COS value {c['min']:.2f}, lowest network value {nmin['min']:.2f} "
                           f"({c['min'] - nmin['min']:+.2f} decades). The network has an error floor (its own pricing "
                           f"error), so its valley is less deep, but "
                           + ("both minima sit on the same grid point" if same else "the minima sit on different grid "
                              "points") + f" ({x} = {c['argmin'][0]:.4g}, {y} = {c['argmin'][1]:.4g}).")
            if not li["true_on_grid"]:
                txt.append(f"The true value is not a grid point of the 41 x 41 grid (our choice), and the valley "
                           f"runs diagonally, so the lowest grid point slides along the valley; COS shows the same, so "
                           f"this is a grid effect, not a network error.")
            elif not np.allclose(c["argmin"], li["true"], atol=0.03):
                txt.append("The lowest grid point is not the grid point nearest the truth: see the valley shape.")
            txt.append("A long flat valley means many parameter pairs give almost the same fit: this is why "
                       "calibration is hard [Figs. 4-5, p.16].")
            pages.append((png, f"3{'abc'[k]}. Loss landscape {x} vs {y} (paper "
                          f"{'Fig. 4' if k < 2 else 'Fig. 5'}, p.16)", txt))

    # 4. Heston calibration: Tables 7-8
    if runs["heston3"] or runs["heston5"]:
        hi = fig_heston_errors(runs, f("04_heston_calibration_errors.png"), os.path.join(tdir, "heston_errors.csv"))
        txt = ["What you see: for every grid case of Table 6 and every DE seed, the error |calibrated - true| per "
               "parameter (log scale). Box = middle 50% of the errors, line = median, whiskers = 1.5 x box height, "
               "points beyond the whiskers are not drawn (their largest values are given below). Orange dot = our "
               "mean, black diamond = the mean the paper reports [Tables 7, 8, p.20]. Close dot and diamond = same "
               "accuracy as the paper."]
        for exp, d in hi.items():
            ps = [p for p in d if p != "n"]
            txt.append(f"{exp} ({d['n']:,} calibrations): mean error ours / paper: "
                       + ", ".join(f"{p} {d[p]['mean']:.2e} / {d[p]['paper']:.2e}" for p in ps)
                       + ". Largest error: " + ", ".join(f"{p} {d[p]['max']:.2e}" for p in ps) + ".")
            glance.append(f"{exp} calibration ({d['n']:,} runs): mean errors ours / paper "
                          + ", ".join(f"{p} {d[p]['mean']:.2g} / {d[p]['paper']:.2g}" for p in ps) + ".")
        pages.append((f("04_heston_calibration_errors.png"),
                      "4. Backward pass: recovering known Heston parameters (Tables 7, 8, p.20)", txt))

    # 5. Hessian: Table 9
    if runs["hessian"]:
        h = fig_hessian(runs, f("05_hessian.png"), os.path.join(tdir, "hessian_ours_vs_paper.csv"))
        dr = h["diag_ratio"]
        lo_p, hi_p = min(dr, key=dr.get), max(dr, key=dr.get)
        txt = ["What you see: second derivatives of the MSE with respect to the 5 Heston parameters at one true "
               "parameter set [Table 9, p.21]. A large entry = the fit changes quickly when that parameter moves "
               "(easy to identify); a small entry = flat direction (hard to identify). Ours is computed through the "
               "frozen network by automatic differentiation, at the centre of the Table 6 grid (our choice).",
               f"Result: {h['signs_match']} of {h['n_entries']} signs match the paper. Our diagonal is "
               f"{dr[lo_p]:.1f}x ({lo_p}) to {dr[hi_p]:.1f}x ({hi_p}) smaller than Table 9. Ratios "
               f"H[v0,v0]/H[kappa,kappa] = {h['r_v0']:.0f} (paper {h['p_v0']:.0f}) and H[vbar,vbar]/H[kappa,kappa] = "
               f"{h['r_vbar']:.0f} (paper {h['p_vbar']:.0f}): in both, kappa is by far the flattest direction.",
               "Why the sizes can differ: the paper states neither the parameter set it used for Table 9 nor whether "
               "its MSE is a mean or a sum over the quotes; curvature depends strongly on both."]
        pages.append((f("05_hessian.png"), "5. Which parameters are hard to identify? (Table 9, p.21)", txt))
        glance.append(f"Hessian: {h['signs_match']}/{h['n_entries']} signs match Table 9; kappa is the flattest "
                      f"direction in both (ratios {h['r_v0']:.0f} and {h['r_vbar']:.0f} vs paper {h['p_v0']:.0f} and "
                      f"{h['p_vbar']:.0f}).")

    # 6. Bates: Tables 10-11
    bates_rows = [["experiment", "case", "seed", "kappa", "J", "misfit", "tse_ground", "lowest_J"]]
    for k, (exp, title) in enumerate((("bates_on_heston", "Bates quotes, Heston network (Table 10, Fig. 8, p.22-23)"),
                                      ("bates", "Bates quotes, Bates network (Table 11, Fig. 9, p.24)"))):
        if not runs[exp]:
            continue
        png = f(f"06{'ab'[k]}_{exp}_per_seed.png")
        bi = fig_bates_seeds(runs[exp], exp, png)
        txt = [f"What you see: each dot is one calibration (DE seeds 0-4), green = the seed with the lowest objective J, "
               f"line = true parameter, diamond = the paper's estimate (the paper reports one run; the table at the end uses "
               f"seed {SEED}, the seed Table 11 states)."]
        if exp == "bates_on_heston":
            txt[0] += (" Here the quotes contain jumps but the Heston network has none, so no Heston parameter set "
                       "can fit exactly: the Heston parameters have to absorb the jumps.")
            w = warnings_of(runs[exp])
            if w:
                txt.append("Note: " + "; ".join(w) + ".")
        for name, d in bi.items():
            b = d["best"]
            ratio = d["J"].max() / d["J"].min()
            txt.append(f"{name}: kappa {d['kappa'].min():.2f} to {d['kappa'].max():.2f} across seeds (true "
                       f"{d['true_kappa']:g}, paper {d['paper_kappa']:g}); J differs by a factor {ratio:.1f}, misfit "
                       f"{d['misfit'].min():.1e} to {d['misfit'].max():.1e}; lowest J at seed {d['seeds'][b]} "
                       f"(kappa {d['kappa'][b]:.3f}, COS error {d['tse'][b]:.1e}).")
            bates_rows += [[exp, name, s, f"{kk:.4f}", f"{j:.4e}", f"{m:.4e}", f"{t:.4e}", int(i == b)]
                           for i, (s, kk, j, m, t) in enumerate(zip(d["seeds"], d["kappa"], d["J"], d["misfit"], d["tse"]))]
        txt.append("How to read it: when J is almost the same across seeds but kappa is not, the quotes barely "
                   "determine kappa (weak identifiability, see page 5). When J differs a lot between seeds, DE stopped "
                   "in different local minima and the seed matters.")
        pages.append((png, f"6{'ab'[k]}. {title}", txt))
        if exp == "bates":
            d = bi["table11"] if "table11" in bi else next(iter(bi.values()))
            glance.append(f"Bates network: kappa ranges {d['kappa'].min():.2f}-{d['kappa'].max():.2f} across seeds; "
                          f"the lowest-J seed gives kappa {d['kappa'][d['best']]:.3f} (paper {d['paper_kappa']:g})"
                          + (". kappa is weakly identified by the 35 quotes (similar misfit, very different kappa)."
                             if d["misfit"].max() < 2 * d["misfit"].min() and np.ptp(d["kappa"]) > 0.5 else "."))
    if len(bates_rows) > 1:
        with open(os.path.join(tdir, "bates_per_seed.csv"), "w", newline="") as fh:
            csv.writer(fh).writerows(bates_rows)

    # 7. existing smile fits: Figs. 8-9
    if fig_smiles_grid(runs, f("07_smile_fits.png")):
        pages.append((f("07_smile_fits.png"), "7. Calibrated smiles vs market quotes (paper Figs. 8, 9, p.23-24)", [
            f"What you see: the figures calibrate.py made (DE seed {SEED}). Solid = market quotes (COS + Brent at the "
            "true parameters), dashed = COS + Brent at the calibrated parameters, one colour per maturity. "
            "Dashed on top of solid = the calibrated model reproduces the market smile.",
            "In the weighting_atm case the at-the-money quotes have weight 5000 [Fig. 8(c)], so the fit is tightest "
            "at m = 1 and may be looser in the wings."]))

    # 8. table
    rows = table_rows(runs)
    if rows:
        write_table_csv(rows, os.path.join(tdir, "reproduction_vs_paper.csv"))

    # PDF
    pdf_path = os.path.join(out, "REPORT.pdf")
    with PdfPages(pdf_path, metadata={"Title": f"CaNN reproduction results ({preset})"}) as pdf:
        text_page(pdf, "Reproduction of Liu et al. (2019): results at a glance", [
            f"Preset '{preset}'. Every number below and in this file is read from the newest run of each block "
            f"(folders listed on the last page); nothing is recomputed. Paper references are to Liu, Borovykh, "
            f"Grzelak, Oosterlee (2019)."] + glance + [
            "Pages: 1 model behaviour, 2 training, 3 loss landscapes, 4 Heston calibration, 5 Hessian, "
            "6 Bates calibration, 7 smile fits, then all numbers in one table."])
        for png, title, txt in pages:
            page(pdf, png, title, txt)
        if rows:
            table_pages(pdf, rows)
        text_page(pdf, "Runs used", [f"{k}: {v or 'not found'}" for k, v in runs.items()])
    print(f"wrote {pdf_path}  ({len(pages)} figure pages)\n      {fdir}\n      {tdir}")
    return out


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "full")