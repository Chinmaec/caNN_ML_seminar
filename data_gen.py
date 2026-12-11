"""data_gen.py - training data for the Heston and Bates IV networks [p.17-18, Table 3].

LHS sample of the inputs -> COS put price -> Brent implied vol -> drop failed rows -> 80/10/10 split.
Heston: 8 inputs (r, rho, kappa, vbar, gamma, v0, tau, m). Bates: the same 8 + (lambdaJ, muJ, nuJ2).

Run:  python data_gen.py [demo|full] [heston|bates]
"""
import os
import sys
import json
import time
import random
import numpy as np
from scipy.stats import qmc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pricing import heston_put_cos, bates_put_cos, implied_vol_put, bs_put_price

# =============================== CONFIG ===============================
CONFIG = {
    "model": "heston",                                 # default model
    "preset": "demo",                                  # default preset
    "presets": {
        "demo": {"n_samples": 20_000,    "N_cos": 300,  "L_cos": 20.0},   # quick run on a CPU
        "full": {"n_samples": 1_000_000, "N_cos": 1500, "L_cos": 50.0},   # paper [p.17: ~1M points, N_COS=1500, L_COS=50]
    },
    "seeds": {
        "global": 42,                                  # python / numpy / torch
        "lhs": 123,                                    # Latin Hypercube sampler
        "split": 456,                                  # train/val/test shuffle
    },
    # order = network input order, paper [p.18: (r, rho, kappa, vbar, gamma, v0, tau, m)]
    "ranges": {
        "r":     (0.0, 0.05),                          # paper [Table 3, p.18]: [0.0%, 5%]
        "rho":   (-0.90, 0.0),                         # paper [Table 3, p.18]
        "kappa": (1e-3, 3.0),                          # paper [Table 3]: (0, 3.0]; 1e-3 avoids dividing by kappa ~ 0 in c1
        "vbar":  (0.01, 0.5),                          # paper [Table 3, p.18]: (0.01, 0.5]
        "gamma": (0.01, 0.8),                          # paper [Table 3, p.18]: (0.01, 0.8]
        "v0":    (0.05, 0.5),                          # paper [Table 3, p.18]: (0.05, 0.5]
        "tau":   (0.05, 3.0),                          # paper [Table 3, p.18]: [0.05, 3.0] years
        "m":     (0.6, 1.4),                           # paper [Table 3, p.18]: m = S0/K, K = 1 fixed [p.17]
    },
    # Bates box: p.23 gives no ranges, so the Table 11 search spaces [p.24] are used and the calibration
    # never leaves the training box. The 3 jump inputs come after the 8 Heston inputs.
    "ranges_bates": {
        "r":       (0.0, 0.05),                        # Table 3 [p.18]
        "rho":     (-0.90, 0.0),                       # Table 11 search space [-0.9, 0.0]
        "kappa":   (0.1, 3.0),                         # Table 11 search space [0.1, 3.0]
        "vbar":    (0.01, 0.5),                        # Table 11 search space [0.01, 0.5]
        "gamma":   (0.01, 0.8),                        # Table 11 search space [0.01, 0.8]
        "v0":      (0.01, 0.5),                        # Table 11 search space [0.01, 0.5]
        "tau":     (0.05, 3.0),                        # Table 3 [p.18]
        "m":       (0.6, 1.4),                         # Table 3 [p.18]
        "lambdaJ": (0.0, 3.0),                         # Table 11 search space [0, 3.0]: jump intensity
        "muJ":     (0.0, 0.4),                         # Table 11 search space [0, 0.4]: mean of the log-jump
        "nuJ2":    (0.0, 0.3),                         # Table 11 search space [0, 0.3]: variance of the log-jump
    },
    "sampling_method": "LHS",                          # paper [Table 3, p.18]; SciPy scrambled LHS
    "split": {"train": 0.8, "val": 0.1, "test": 0.1},  # paper [p.17]: random 80/10/10
    # output ranges quoted by the paper, used only in the sanity report (no filtering)
    "paper_price_range": (0.0, 0.6),                   # paper [Table 3, p.18]: put price V in (0, 0.6)
    "paper_iv_range": (0.0, 0.76),                     # paper [Table 3, p.18]: implied vol in (0, 0.76)
    "data_dir": "data",
    "results_dir": "results",
    "csv_preview_rows": 20,
    # smile figure parameters
    "fig_params": {"r": 0.03,                          # paper [Table 5, p.19]: r = 0.03
                   "rho": -0.3, "kappa": 1.0, "vbar": 0.1, "gamma": 0.7, "v0": 0.1},   # paper [Table 10, p.22]
    "fig_params_bates": {"r": 0.03,                    # paper [Table 5, p.19]: r = 0.03
                         "rho": -0.3, "kappa": 1.0, "vbar": 0.1, "gamma": 0.7, "v0": 0.1,
                         "lambdaJ": 1.0, "muJ": 0.1, "nuJ2": 0.160},   # paper [Table 11, p.24] "Bates" column
    "fig_taus": (0.5, 1.0, 2.0),                       # three of the Table 5 maturities [p.19]
}


def set_seeds(seed):
    """Fix the python, numpy and (if installed) torch seeds."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def get_ranges(cfg, model):
    """Sampling box of the model: 8 Heston or 11 Bates inputs, in network input order."""
    if model == "heston":
        return cfg["ranges"]
    if model == "bates":
        return cfg["ranges_bates"]
    raise ValueError(f"unknown model '{model}' (use 'heston' or 'bates')")


def get_pricer(model):
    """COS put pricer of the model."""
    if model == "heston":
        return heston_put_cos
    if model == "bates":
        return bates_put_cos
    raise ValueError(f"unknown model '{model}' (use 'heston' or 'bates')")


# ---- step 1: Latin Hypercube Sampling [Table 3] ----
def sample_parameters(n, ranges, seed):
    """n points in the box `ranges` by LHS. Returns X (n, d) and the column names."""
    names = list(ranges)
    lo = np.array([ranges[k][0] for k in names])
    hi = np.array([ranges[k][1] for k in names])
    sampler = qmc.LatinHypercube(d=len(names), rng=np.random.default_rng(seed))   # one joint d-dim design
    u = sampler.random(n)
    X = qmc.scale(u, lo, hi)                           # x = lo + u (hi - lo)
    return X, names


# ---- steps 2-3: COS price and implied vol [p.17-18] ----
def price_and_iv(X, names, N, L, progress_every=0, model="heston"):
    """COS put price and Brent IV for every row of X. Returns price, iv, status
    (0 = ok, 1 = IV inversion failed, 2 = COS failed)."""
    put_cos = get_pricer(model)
    n = len(X)
    price = np.full(n, np.nan)
    iv = np.full(n, np.nan)
    status = np.zeros(n, dtype=np.int8)
    with np.errstate(all="ignore"):                    # failures are counted in status instead
        for i in range(n):
            p = dict(zip(names, X[i]))                 # match columns to pricer arguments by name
            try:
                price[i] = put_cos(**p, N=N, L=L)
            except ValueError:                         # no a < 0 < b found
                status[i] = 2
                continue
            iv[i] = implied_vol_put(price[i], p["m"], 1.0, p["r"], p["tau"])   # K = 1 [p.17]
            if np.isnan(iv[i]):
                status[i] = 1
            if progress_every and (i + 1) % progress_every == 0:
                print(f"  priced {i + 1}/{n}")
    return price, iv, status


# ---- steps 4-5: drop failed rows and split [p.17] ----
def split_indices(n, fractions, seed):
    """Random disjoint index sets (train, val, test) covering 0..n-1."""
    perm = np.random.default_rng(seed).permutation(n)
    n_tr = int(round(fractions["train"] * n))
    n_va = int(round(fractions["val"] * n))
    return perm[:n_tr], perm[n_tr:n_tr + n_va], perm[n_tr + n_va:]


def build_dataset(cfg, n, N, L, progress_every=0, model=None):
    """Sample, price, drop failed rows, split. No file output."""
    model = model or cfg["model"]
    ranges = get_ranges(cfg, model)
    X, names = sample_parameters(n, ranges, cfg["seeds"]["lhs"])
    t0 = time.perf_counter()
    price, iv, status = price_and_iv(X, names, N, L, progress_every, model)
    t_price = time.perf_counter() - t0
    keep = status == 0
    X, price, iv = X[keep], price[keep], iv[keep]
    idx = split_indices(len(X), cfg["split"], cfg["seeds"]["split"])
    return {"X": X, "price": price, "iv": iv, "names": names, "idx": idx, "model": model, "ranges": ranges,
            "n_requested": n, "n_iv_failed": int((status == 1).sum()),
            "n_cos_failed": int((status == 2).sum()), "t_price": t_price}


# ---- output ----
def save_dataset(d, cfg, tag, N, L):
    """One .npz with all splits and a small CSV preview. Returns both paths."""
    os.makedirs(cfg["data_dir"], exist_ok=True)
    out = {"input_names": np.array(d["names"])}
    for split, ix in zip(("train", "val", "test"), d["idx"]):
        out[f"X_{split}"] = d["X"][ix]                 # network inputs
        out[f"y_{split}"] = d["iv"][ix]                # network target: implied vol
        out[f"price_{split}"] = d["price"][ix]         # COS price, kept for checks
    out["config_json"] = np.array(json.dumps({"model": d["model"], "preset": tag, "N_cos": N, "L_cos": L, **cfg["seeds"]}))
    npz_path = os.path.join(cfg["data_dir"], f"{d['model']}_iv_{tag}.npz")
    np.savez_compressed(npz_path, **out)
    k = cfg["csv_preview_rows"]
    ix = d["idx"][0][:k]
    table = np.column_stack([d["X"][ix], d["price"][ix], d["iv"][ix]])
    csv_path = os.path.join(cfg["data_dir"], f"{d['model']}_iv_{tag}_preview.csv")
    np.savetxt(csv_path, table, delimiter=",", fmt="%.8g", header=",".join(d["names"] + ["price", "iv"]), comments="")
    return npz_path, csv_path


def sanity_report(d, cfg, tag, N, L):
    """Counts, timing, and input / price / IV ranges against the paper's Table 3."""
    n_kept = len(d["X"])
    lines = [f"DATA GENERATION REPORT   model={d['model']}   preset={tag}   N_cos={N}   L_cos={L}",
             f"requested samples        : {d['n_requested']}",
             f"dropped: IV not invertible: {d['n_iv_failed']}",
             f"dropped: COS failed       : {d['n_cos_failed']}",
             f"kept                      : {n_kept}  (train {len(d['idx'][0])}, val {len(d['idx'][1])}, test {len(d['idx'][2])})",
             f"pricing time              : {d['t_price']:.1f} s  ({1e3 * d['t_price'] / d['n_requested']:.3f} ms per sample)",
             "", "inputs (min / max kept)  vs sampling range:"]
    for j, name in enumerate(d["names"]):
        lo, hi = d["ranges"][name]
        mn, mx = d["X"][:, j].min(), d["X"][:, j].max()
        lines.append(f"  {name:6s} {mn:10.5f} {mx:10.5f}   range [{lo}, {hi}]   {'OK' if lo <= mn and mx <= hi else 'OUTSIDE'}")
    if d["model"] == "heston":
        for label, v, (lo, hi) in (("price V", d["price"], cfg["paper_price_range"]), ("IV sigma", d["iv"], cfg["paper_iv_range"])):
            n_out = int(((v <= lo) | (v >= hi)).sum())     # open intervals, as in Table 3
            lines.append(f"{label:8s} min {v.min():.3e}  max {v.max():.6f}   paper (Table 3): ({lo}, {hi})   rows outside: {n_out}")
    else:                                              # no Bates output ranges in the paper
        for label, v in (("price V", d["price"]), ("IV sigma", d["iv"])):
            lines.append(f"{label:8s} min {v.min():.3e}  max {v.max():.6f}   (no paper reference range for Bates: NOT IN PAPER)")
    err = np.abs(bs_put_price(d["X"][:, d["names"].index("m")], 1.0, d["X"][:, d["names"].index("r")],
                              d["X"][:, d["names"].index("tau")], d["iv"]) - d["price"]).max()
    lines.append(f"round trip max |BS_put(IV) - COS price| = {err:.2e}  (should be ~1e-12)")
    return "\n".join(lines)


def make_figure(d, cfg, tag, N, L):
    """Left: histogram of the target IV. Right: smiles for 3 maturities at fixed parameters."""
    model = d["model"]
    put_cos = get_pricer(model)
    ink, ink2, surface = "#0b0b0b", "#52514e", "#fcfcfb"
    colors = ["#2a78d6", "#eb6834", "#1baf7a"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), facecolor=surface)
    for ax in (ax1, ax2):
        ax.set_facecolor(surface)
        ax.grid(True, color="#e3e2de", linewidth=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=ink2)
    ax1.hist(d["iv"], bins=60, color=colors[0], edgecolor=surface, linewidth=0.5)
    if model == "heston":                              # 0.76 = Heston upper end [Table 3]
        ax1.axvline(cfg["paper_iv_range"][1], color=ink2, linestyle="--", linewidth=1)
        ax1.text(cfg["paper_iv_range"][1], ax1.get_ylim()[1] * 0.95, " paper upper end 0.76", color=ink2, ha="right", va="top", fontsize=8)
    ax1.set_xlabel("Black-Scholes implied vol  sigma", color=ink)
    ax1.set_ylabel("number of samples", color=ink)
    ax1.set_title(f"Target distribution ({len(d['iv'])} kept samples)", color=ink, fontsize=10, loc="left")
    fp = cfg["fig_params"] if model == "heston" else cfg["fig_params_bates"]
    m_grid = np.linspace(*d["ranges"]["m"], 41)
    for c, tau in zip(colors, cfg["fig_taus"]):
        ivs = []
        with np.errstate(all="ignore"):
            for m in m_grid:
                p = put_cos(m, tau, **fp, N=N, L=L)
                ivs.append(implied_vol_put(p, m, 1.0, fp["r"], tau))
        ax2.plot(m_grid, ivs, color=c, linewidth=2, label=f"tau = {tau}")
        ax2.text(m_grid[-1] + 0.01, ivs[-1], f"tau={tau}", color=ink2, fontsize=8, va="center")
    ax2.set_xlim(m_grid[0], m_grid[-1] + 0.12)
    ax2.set_xlabel("moneyness  m = S0/K", color=ink)
    ax2.set_ylabel("implied vol", color=ink)
    ax2.set_title("Example smiles (rho=-0.3, kappa=1, vbar=0.1,\ngamma=0.7, v0=0.1, r=0.03)" if model == "heston" else
                  "Example smiles, Table 11 'Bates' column (r=0.03)\nlambdaJ=1, muJ=0.1, nuJ2=0.16 + diffusion as in Table 10",
                  color=ink, fontsize=10, loc="left")
    ax2.legend(frameon=False, labelcolor=ink2, fontsize=8)
    fig.tight_layout()
    os.makedirs(cfg["results_dir"], exist_ok=True)
    path = os.path.join(cfg["results_dir"], f"data_gen_{tag}_iv_overview.png")
    fig.savefig(path, dpi=150, facecolor=surface)
    plt.close(fig)
    return path


def generate(cfg=CONFIG, tag=None, model=None):
    """Build, save and report the dataset for one preset and model. Returns the dataset dict."""
    tag = tag or cfg["preset"]
    model = model or cfg["model"]
    out_tag = tag if model == "heston" else f"{model}_{tag}"
    pr = cfg["presets"][tag]
    N, L, n = pr["N_cos"], pr["L_cos"], pr["n_samples"]
    set_seeds(cfg["seeds"]["global"])
    print(f"model '{model}', preset '{tag}': n={n}, N_cos={N}, L_cos={L}")
    d = build_dataset(cfg, n, N, L, progress_every=100_000 if n >= 200_000 else 0, model=model)
    npz_path, csv_path = save_dataset(d, cfg, tag, N, L)
    report = sanity_report(d, cfg, tag, N, L)
    os.makedirs(cfg["results_dir"], exist_ok=True)
    rep_path = os.path.join(cfg["results_dir"], f"data_gen_{out_tag}_report.txt")
    with open(rep_path, "w") as f:
        f.write(report + "\n")
    fig_path = make_figure(d, cfg, out_tag, N, L)
    print(report)
    print(f"saved: {npz_path}\n       {csv_path}\n       {rep_path}\n       {fig_path}")
    return d


if __name__ == "__main__":
    generate(CONFIG, sys.argv[1] if len(sys.argv) > 1 else None, sys.argv[2] if len(sys.argv) > 2 else None)