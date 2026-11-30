"""data_gen.py - Block B: training data for the Heston-IV-ANN and the Bates-IV-ANN (forward pass).

Pipeline (paper p.17-18, Table 3):
    1. sample 8 inputs (r, rho, kappa, vbar, gamma, v0, tau, m) by Latin Hypercube Sampling (LHS)
       (Bates: 11 inputs = the same 8 + lambdaJ, muJ, nuJ2)
    2. price the Heston put with the COS method          (pricing.heston_put_cos; Bates: pricing.bates_put_cos)
    3. invert the price to a Black-Scholes IV with Brent (pricing.implied_vol_put)  -> network OUTPUT
    4. drop rows where step 2 or 3 failed (and count them)
    5. random 80/10/10 split, save .npz + CSV preview, sanity report, one figure

Run:   python data_gen.py          (demo preset)      python data_gen.py full   (paper-size preset)
       python data_gen.py demo bates      python data_gen.py full bates       (Bates, 11 inputs)
Model switch: CONFIG["model"] = "heston" (default) or "bates". Only the characteristic function and the three
jump inputs change [paper p.23]; with model "heston" the data are exactly those of the Heston-only version.
"""
import os
import sys
import json
import time
import random
import numpy as np
from scipy.stats import qmc                      # qmc.LatinHypercube: SciPy's LHS sampler
import matplotlib
matplotlib.use("Agg")                            # draw to files only, no window needed
import matplotlib.pyplot as plt

from pricing import heston_put_cos, bates_put_cos, implied_vol_put, bs_put_price

# =============================== CONFIG (one place) ===============================
CONFIG = {
    # ---- which model: "heston" (8 inputs) or "bates" (11 inputs); python data_gen.py demo bates overrides this ----
    "model": "heston",                                 # our choice: default Heston, so Heston behaviour is unchanged
    # ---- which preset to run (python data_gen.py full  overrides this) ----
    "preset": "demo",                                  # our choice: demo for tomorrow, full later
    "presets": {
        "demo": {"n_samples": 20_000,    "N_cos": 300,  "L_cos": 20.0},   # our choice (NOT IN PAPER: fast demo)
        "full": {"n_samples": 1_000_000, "N_cos": 1500, "L_cos": 50.0},   # paper [p.17: ~1M points, N_COS=1500, L_COS=50]
    },
    # ---- all seeds, fixed here and nowhere else ----
    "seeds": {
        "global": 42,                                  # our choice: python / numpy / torch global seeds
        "lhs": 123,                                    # our choice: Latin Hypercube sampler
        "split": 456,                                  # our choice: train/val/test shuffle
    },
    # ---- sampling ranges; ORDER = network input order, paper [p.18: (r, rho, kappa, vbar, gamma, v0, tau, m)] ----
    "ranges": {
        "r":     (0.0, 0.05),                          # paper [Table 3, p.18]: [0.0%, 5%]
        "rho":   (-0.90, 0.0),                         # paper [Table 3, p.18]
        "kappa": (1e-3, 3.0),                          # paper [Table 3]: (0, 3.0]; lower end 1e-3 = our choice (NOT IN PAPER)
        "vbar":  (0.01, 0.5),                          # paper [Table 3, p.18]: (0.01, 0.5]
        "gamma": (0.01, 0.8),                          # paper [Table 3, p.18]: (0.01, 0.8]
        "v0":    (0.05, 0.5),                          # paper [Table 3, p.18]: (0.05, 0.5]
        "tau":   (0.05, 3.0),                          # paper [Table 3, p.18]: [0.05, 3.0] years
        "m":     (0.6, 1.4),                           # paper [Table 3, p.18]: m = S0/K, K = 1 fixed [p.17]
    },
    # ---- Bates box. NOT IN PAPER: p.23 says 1M Bates samples but gives no ranges and no input order ----
    # Order = the 8 Heston inputs in paper order [p.18], then the 3 jump inputs appended (our choice).
    # Model parameters = the Bates-CaNN search spaces [Table 11, p.24] used as training box (our choice: the
    # calibration then never extrapolates; caveat: the search space touches the edge of the training box).
    "ranges_bates": {
        "r":       (0.0, 0.05),                        # Table 3 [p.18] carried over (our inference from p.23-24, not stated)
        "rho":     (-0.90, 0.0),                       # Table 11 search space [-0.9, 0.0]
        "kappa":   (0.1, 3.0),                         # Table 11 search space [0.1, 3.0]
        "vbar":    (0.01, 0.5),                        # Table 11 search space [0.01, 0.5]
        "gamma":   (0.01, 0.8),                        # Table 11 search space [0.01, 0.8]
        "v0":      (0.01, 0.5),                        # Table 11 search space [0.01, 0.5]
        "tau":     (0.05, 3.0),                        # Table 3 [p.18] carried over (our inference)
        "m":       (0.6, 1.4),                         # Table 3 [p.18] carried over (our inference)
        "lambdaJ": (0.0, 3.0),                         # Table 11 search space [0, 3.0]: jump intensity
        "muJ":     (0.0, 0.4),                         # Table 11 search space [0, 0.4]: mean of the log-jump
        "nuJ2":    (0.0, 0.3),                         # Table 11 search space [0, 0.3], row label "variance of jumps"
    },                                                 # (variance vs std dev of the log-jump: paper unclear, our reading = variance)
    "sampling_method": "LHS",                          # paper [Table 3, p.18]; scrambled SciPy LatinHypercube = our choice
    "split": {"train": 0.8, "val": 0.1, "test": 0.1},  # paper [p.17]: 80% / 10% / 10%, random; seed = our choice
    # ---- reference ranges quoted by the paper, only used for the sanity report (we do NOT filter on them) ----
    "paper_price_range": (0.0, 0.6),                   # paper [Table 3, p.18]: European put price V in (0, 0.6)
    "paper_iv_range": (0.0, 0.76),                     # paper [Table 3, p.18]: Black-Scholes IV in (0, 0.76)
    # ---- output locations ----
    "data_dir": "data",                                # our choice
    "results_dir": "results",                          # our choice (project rule: figures/tables for Viktor)
    "csv_preview_rows": 20,                            # our choice
    # ---- smile figure: illustration parameters ----
    "fig_params": {"r": 0.03,                          # paper [Table 5, p.19]: r = 0.03
                   "rho": -0.3, "kappa": 1.0, "vbar": 0.1, "gamma": 0.7, "v0": 0.1},   # paper [Table 10, p.22] (Bates diffusion part)
    "fig_params_bates": {"r": 0.03,                    # paper [Table 5, p.19]: r = 0.03
                         "rho": -0.3, "kappa": 1.0, "vbar": 0.1, "gamma": 0.7, "v0": 0.1,
                         "lambdaJ": 1.0, "muJ": 0.1, "nuJ2": 0.160},   # paper [Table 11, p.24] "Bates" column
    "fig_taus": (0.5, 1.0, 2.0),                       # paper [Table 5, p.19]: maturities 0.5 ... 2.0 (three of them = our choice)
}


# ============================ seeds ============================
def set_seeds(seed):
    """Fix python, numpy and (if installed) torch global seeds. Called once in generate()."""
    random.seed(seed)                                  # python's random module
    np.random.seed(seed)                               # numpy legacy global generator
    try:
        import torch                                   # torch is not needed for data generation itself
        torch.manual_seed(seed)                        # but fix it here so later blocks inherit one seed place
    except ImportError:
        pass


# ============================ model switch ============================
def get_ranges(cfg, model):
    """Sampling box of the chosen model: 8 Heston inputs or 11 Bates inputs (column order = network input order)."""
    if model == "heston":
        return cfg["ranges"]
    if model == "bates":
        return cfg["ranges_bates"]
    raise ValueError(f"unknown model '{model}' (use 'heston' or 'bates')")


def get_pricer(model):
    """COS put pricer of the chosen model. Both are called with the input NAMES as keywords plus N and L."""
    if model == "heston":
        return heston_put_cos
    if model == "bates":
        return bates_put_cos
    raise ValueError(f"unknown model '{model}' (use 'heston' or 'bates')")


# ============================ step 1: LHS ============================
def sample_parameters(n, ranges, seed):
    """n points in the d-D box `ranges` (d = 8 Heston, 11 Bates) by Latin Hypercube Sampling.
    Returns X (n, d) float64 with columns in the order of `ranges`, and the list of column names."""
    names = list(ranges)                               # dict keeps insertion order = network input order
    lo = np.array([ranges[k][0] for k in names])       # lower bounds, shape (d,)
    hi = np.array([ranges[k][1] for k in names])       # upper bounds, shape (d,)
    sampler = qmc.LatinHypercube(d=len(names), rng=np.random.default_rng(seed))   # ONE joint d-D design
    u = sampler.random(n)                              # (n, d) uniform in [0,1): exactly one point per 1/n slice per column
    X = qmc.scale(u, lo, hi)                           # affine map [0,1) -> [lo, hi): x = lo + u (hi - lo)
    return X, names


# ============================ steps 2-3: price and IV ============================
def price_and_iv(X, names, N, L, progress_every=0, model="heston"):
    """COS put price and Brent IV for every row of X; `model` picks the pricer ("heston": 8 columns, "bates": 11).
    Columns are matched to the pricer by NAME. Returns price (n,), iv (n,), status (n,)
    with status 0 = ok, 1 = IV inversion failed, 2 = COS failed."""
    put_cos = get_pricer(model)                        # heston_put_cos or bates_put_cos
    n = len(X)
    price = np.full(n, np.nan)                         # filled row by row
    iv = np.full(n, np.nan)
    status = np.zeros(n, dtype=np.int8)
    with np.errstate(all="ignore"):                    # failures are counted via status, not printed as warnings
        for i in range(n):
            p = dict(zip(names, X[i]))                 # name -> value, so argument order of the pricer cannot be mixed up
            try:
                price[i] = put_cos(**p, N=N, L=L)      # keywords m, tau, r, rho, kappa, gamma, vbar, v0 (+ lambdaJ, muJ, nuJ2)
            except ValueError:                         # cos_truncation_range found no a<0<b
                status[i] = 2
                continue
            iv[i] = implied_vol_put(price[i], p["m"], 1.0, p["r"], p["tau"])   # K = 1 [p.17]; nan if not invertible
            if np.isnan(iv[i]):
                status[i] = 1
            if progress_every and (i + 1) % progress_every == 0:
                print(f"  priced {i + 1}/{n}")
    return price, iv, status


# ============================ step 4-5: filter and split ============================
def split_indices(n, fractions, seed):
    """Random disjoint index sets (train, val, test) covering 0..n-1."""
    perm = np.random.default_rng(seed).permutation(n)  # random order of all rows
    n_tr = int(round(fractions["train"] * n))          # 80%
    n_va = int(round(fractions["val"] * n))            # 10%
    return perm[:n_tr], perm[n_tr:n_tr + n_va], perm[n_tr + n_va:]   # test gets the remainder (10%)


def build_dataset(cfg, n, N, L, progress_every=0, model=None):
    """Sampling + pricing + dropping + splitting. No file output (so it can be tested).
    model: "heston" or "bates"; default = cfg["model"]."""
    model = model or cfg["model"]
    ranges = get_ranges(cfg, model)                    # 8 Heston or 11 Bates sampling ranges
    X, names = sample_parameters(n, ranges, cfg["seeds"]["lhs"])
    t0 = time.perf_counter()
    price, iv, status = price_and_iv(X, names, N, L, progress_every, model)
    t_price = time.perf_counter() - t0
    keep = status == 0                                 # rows that survived both pricing and inversion
    X, price, iv = X[keep], price[keep], iv[keep]
    idx = split_indices(len(X), cfg["split"], cfg["seeds"]["split"])
    return {"X": X, "price": price, "iv": iv, "names": names, "idx": idx, "model": model, "ranges": ranges,
            "n_requested": n, "n_iv_failed": int((status == 1).sum()),
            "n_cos_failed": int((status == 2).sum()), "t_price": t_price}


# ============================ saving ============================
def save_dataset(d, cfg, tag, N, L):
    """One .npz with all splits + a small CSV preview. Returns the two file paths."""
    os.makedirs(cfg["data_dir"], exist_ok=True)
    out = {"input_names": np.array(d["names"])}        # remembers the column order of X
    for split, ix in zip(("train", "val", "test"), d["idx"]):
        out[f"X_{split}"] = d["X"][ix]                 # (n_split, 8 Heston / 11 Bates) network inputs
        out[f"y_{split}"] = d["iv"][ix]                # (n_split,)   network target = implied vol
        out[f"price_{split}"] = d["price"][ix]         # (n_split,)   COS price, kept only for checks
    out["config_json"] = np.array(json.dumps({"model": d["model"], "preset": tag, "N_cos": N, "L_cos": L, **cfg["seeds"]}))
    npz_path = os.path.join(cfg["data_dir"], f"{d['model']}_iv_{tag}.npz")          # heston_iv_demo.npz / bates_iv_demo.npz
    np.savez_compressed(npz_path, **out)
    k = cfg["csv_preview_rows"]
    ix = d["idx"][0][:k]                               # first k rows of the (shuffled) training split
    table = np.column_stack([d["X"][ix], d["price"][ix], d["iv"][ix]])
    csv_path = os.path.join(cfg["data_dir"], f"{d['model']}_iv_{tag}_preview.csv")
    np.savetxt(csv_path, table, delimiter=",", fmt="%.8g", header=",".join(d["names"] + ["price", "iv"]), comments="")
    return npz_path, csv_path


# ============================ sanity report ============================
def sanity_report(d, cfg, tag, N, L):
    """Text report: counts, time, ranges of inputs / price / IV against the paper's ranges."""
    n_kept = len(d["X"])
    lines = [f"DATA GENERATION REPORT   model={d['model']}   preset={tag}   N_cos={N}   L_cos={L}",
             f"requested samples        : {d['n_requested']}",
             f"dropped: IV not invertible: {d['n_iv_failed']}",
             f"dropped: COS failed       : {d['n_cos_failed']}",
             f"kept                      : {n_kept}  (train {len(d['idx'][0])}, val {len(d['idx'][1])}, test {len(d['idx'][2])})",
             f"pricing time              : {d['t_price']:.1f} s  ({1e3 * d['t_price'] / d['n_requested']:.3f} ms per sample)",
             "", "inputs (min / max kept)  vs sampling range:"]
    for j, name in enumerate(d["names"]):
        lo, hi = d["ranges"][name]                     # the box of THIS model (8 Heston or 11 Bates)
        mn, mx = d["X"][:, j].min(), d["X"][:, j].max()
        lines.append(f"  {name:6s} {mn:10.5f} {mx:10.5f}   range [{lo}, {hi}]   {'OK' if lo <= mn and mx <= hi else 'OUTSIDE'}")
    if d["model"] == "heston":
        for label, v, (lo, hi) in (("price V", d["price"], cfg["paper_price_range"]), ("IV sigma", d["iv"], cfg["paper_iv_range"])):
            n_out = int(((v <= lo) | (v >= hi)).sum())     # paper ranges are open intervals (lo, hi)
            lines.append(f"{label:8s} min {v.min():.3e}  max {v.max():.6f}   paper (Table 3): ({lo}, {hi})   rows outside: {n_out}")
    else:                                              # Table 3 price / IV ranges are Heston outputs; Bates equivalents NOT IN PAPER
        for label, v in (("price V", d["price"]), ("IV sigma", d["iv"])):
            lines.append(f"{label:8s} min {v.min():.3e}  max {v.max():.6f}   (no paper reference range for Bates: NOT IN PAPER)")
    err = np.abs(bs_put_price(d["X"][:, d["names"].index("m")], 1.0, d["X"][:, d["names"].index("r")],
                              d["X"][:, d["names"].index("tau")], d["iv"]) - d["price"]).max()
    lines.append(f"round trip max |BS_put(IV) - COS price| = {err:.2e}  (should be ~1e-12)")
    return "\n".join(lines)


# ============================ figure ============================
def make_figure(d, cfg, tag, N, L):
    """Left: IV histogram. Right: IV vs moneyness m for 3 maturities (fixed illustrative parameters)."""
    model = d["model"]
    put_cos = get_pricer(model)                                 # same pricer as the dataset
    ink, ink2, surface = "#0b0b0b", "#52514e", "#fcfcfb"        # text / secondary text / chart surface
    colors = ["#2a78d6", "#eb6834", "#1baf7a"]                  # categorical slots 1-3 (validated for all pairs)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), facecolor=surface)
    for ax in (ax1, ax2):
        ax.set_facecolor(surface)
        ax.grid(True, color="#e3e2de", linewidth=0.6)           # recessive grid
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=ink2)
    # --- left: histogram of the network target ---
    ax1.hist(d["iv"], bins=60, color=colors[0], edgecolor=surface, linewidth=0.5)
    if model == "heston":                                       # the 0.76 is the Heston upper end [Table 3]; no Bates counterpart
        ax1.axvline(cfg["paper_iv_range"][1], color=ink2, linestyle="--", linewidth=1)
        ax1.text(cfg["paper_iv_range"][1], ax1.get_ylim()[1] * 0.95, " paper upper end 0.76", color=ink2, ha="right", va="top", fontsize=8)
    ax1.set_xlabel("Black-Scholes implied vol  sigma", color=ink)
    ax1.set_ylabel("number of samples", color=ink)
    ax1.set_title(f"Target distribution ({len(d['iv'])} kept samples)", color=ink, fontsize=10, loc="left")
    # --- right: smiles ---
    fp = cfg["fig_params"] if model == "heston" else cfg["fig_params_bates"]
    m_grid = np.linspace(*d["ranges"]["m"], 41)
    for c, tau in zip(colors, cfg["fig_taus"]):
        ivs = []
        with np.errstate(all="ignore"):
            for m in m_grid:
                p = put_cos(m, tau, **fp, N=N, L=L)     # fp holds r, rho, kappa, vbar, gamma, v0 (+ jumps for Bates)
                ivs.append(implied_vol_put(p, m, 1.0, fp["r"], tau))
        ax2.plot(m_grid, ivs, color=c, linewidth=2, label=f"tau = {tau}")
        ax2.text(m_grid[-1] + 0.01, ivs[-1], f"tau={tau}", color=ink2, fontsize=8, va="center")   # direct label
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


# ============================ main ============================
def generate(cfg=CONFIG, tag=None, model=None):
    """Run everything for one preset and one model and write the files. Returns the dataset dict."""
    tag = tag or cfg["preset"]
    model = model or cfg["model"]
    out_tag = tag if model == "heston" else f"{model}_{tag}"     # Heston file names stay as before; Bates gets a prefix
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