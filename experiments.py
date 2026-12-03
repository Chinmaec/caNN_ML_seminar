"""experiments.py - Block E: the Sect. 4.1 figures (Figs. 3-5) and one paper-vs-ours summary for the report.

What this file does:
    1. fig3        Fig. 3 [p.14]: Heston implied-vol smiles vs strike K when gamma or rho is varied,
                   reference parameters of p.14. Prices by COS (pricing.py), NOT the paper's PDE solver (our choice,
                   decision (a)). Every price is ALSO computed with Heston's own formula (Heston 1993, paper ref [17]),
                   an independent integral, and the largest COS-vs-Heston difference is written to the report.
    2. landscapes  Figs. 4-5 [p.16]: log10 of the MSE objective over two parameters, 35 market quotes.
                   Left panel: model IVs from COS + Brent ("ground-truth loss surface", p.21).
                   Right panel (OUR EXTRA, decision (d)): model IVs from the frozen Heston network = what DE sees.
    3. summary     Reads the newest runs of network.py and calibrate.py and writes ONE table ours vs paper
                   (Tables 4, 7, 8, 9, 10, 11) for the report.

Run:  python experiments.py [demo|full] [all|fig3|landscapes|summary]       (default: demo all)
      demo/full only decides WHICH network and calibration runs are used (landscape right panel, summary).
Every run writes a NEW folder  results/experiments_<preset>_<YYYY-MM-DD_HH-MM-SS>/  with report.txt, CSVs, figures.
"""
import os
import sys
import csv
import glob
import re
import time
import warnings
import platform
import numpy as np
import scipy
from scipy.integrate import quad, IntegrationWarning       # numerical integral for Heston's formula
import matplotlib
matplotlib.use("Agg")                                      # draw to files only, no window needed
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from pricing import heston_put_cos, implied_vol_put        # COS price + Brent IV [p.5, p.17-18]
from calibrate import (CAL_CONFIG, TABLE6_SEARCH, market_grid, market_quotes, build_inputs,
                       load_network, make_predictor, now_stamp)   # same market setup as the calibration

# =============================== CONFIG (one place) ===============================
EXP_CONFIG = {
    "preset": "demo",                                      # our choice: default, like the other blocks
    "presets": {"demo": {"network_preset": "demo"},        # which trained network / calibration runs to use
                "full": {"network_preset": "full"}},
    # ---- Fig. 3 [p.14] ----
    "fig3": {
        "ref": {"tau": 2.0, "S0": 100.0, "kappa": 0.1, "gamma": 0.1,     # paper [p.14]: T = 2, S0 = 100, kappa, gamma
                "vbar": 0.1, "rho": -0.75, "v0": 0.05, "r": 0.05},       # paper [p.14]: vbar, rho, v0, r
        "gammas": (0.10, 0.30, 0.50, 0.90),                # paper [Fig. 3 left legend]
        # Paper conflict: p.14 text says the gamma panel has rho = 0, but the plotted curves match rho = -0.75
        # (the p.14 reference value): e.g. gamma = 0.9 has its minimum ~10% at K = 120 only with rho = -0.75.
        # Our choice: reproduce the FIGURE. Set to 0.0 to follow the text instead.
        "gamma_panel_rho": -0.75,
        "rhos": (0.0, -0.25, -0.50, -0.90),                # paper [Fig. 3 right legend]; gamma = reference 0.1
        "K": (40.0, 200.0, 33),                            # paper [Fig. 3 x-axis 40..200]; 33 points (step 5) = our choice
        # NOT IN PAPER, our choice: N = 4000 (paper default 1500, p.17). The gamma = 0.9 line is outside the
        # training range (gamma <= 0.8, Table 3) and far from the Feller condition; there N = 1500 is off by
        # 1.6e-6 in price vs the Heston formula, N = 4000 agrees to ~1e-11 (found by the check below).
        "N_cos": 4000, "L_cos": 50.0,
        "tol_price": 1e-7,                                # NOT IN PAPER, our choice: max |COS - Heston formula| per unit strike
    },
    # ---- Figs. 4-5 [p.16] ----
    "landscapes": {
        # the 3 parameters NOT varied: NOT IN PAPER, our choice = Table 6 grid centre (decision (b)); r = Table 5
        "base": {"rho": -0.5, "vbar": 0.25, "gamma": 0.4, "v0": 0.25, "kappa": 0.75},
        "plots": (                                         # true values: paper [Fig. 4 and Fig. 5 captions, p.16]
            {"name": "fig4a_v0_kappa",    "x": "kappa", "y": "v0",    "true": {"kappa": 1.0, "v0": 0.2}},
            {"name": "fig4b_vbar_kappa",  "x": "kappa", "y": "vbar",  "true": {"kappa": 1.0, "vbar": 0.2}},
            {"name": "fig5_gamma_kappa",  "x": "kappa", "y": "gamma", "true": {"kappa": 1.0, "gamma": 0.25}},
        ),
        "bounds": TABLE6_SEARCH,                           # NOT IN PAPER, our choice: axes = Table 6 search spaces
        "grid_points": 41,                                 # NOT IN PAPER, our choice: 41 x 41 per plot
        # 35 quotes, r, COS settings: taken from calibrate.CAL_CONFIG["market"] (Figs. 8-9 grid, Table 5, p.17)
        # objective = MSE over the 35 quotes [Fig. 4 caption]; log base NOT IN PAPER, our choice log10
    },
    "results_dir": "results",                              # project rule: figures/tables for Viktor go here
}

# chart style: the same tokens as data_gen.py / network.py / calibrate.py
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e3e2de", "#fcfcfb"
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")     # categorical slots 1-4 (fixed order)
MARKERS = ("o", "s", "^", "D")                             # second cue next to colour
# sequential blue ramp (steps 100 -> 700), reversed so the LOW objective (the minimum) is the darkest
SEQ = LinearSegmentedColormap.from_list("seq_blue_r", ["#0e3d7e", "#1b64be", "#338ced", "#84b9f3", "#cce3fd"])


# ============================ small helpers ============================
def _style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.6)               # recessive grid
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK2)


def environment_line():
    """Library versions of this run (torch only if installed)."""
    try:
        import torch
        tv = torch.__version__.split("+")[0]
    except ImportError:
        tv = "not installed"
    return (f"python {platform.python_version()} | numpy {np.__version__} | scipy {scipy.__version__} | "
            f"matplotlib {matplotlib.__version__} | torch {tv}")


# ============================ 1. Fig. 3 + independent price check ============================
def heston_put_formula(m, tau, r, rho, kappa, gamma, vbar, v0):
    """Heston European put per unit strike (K = 1, S0 = m) from Heston's own formula - an INDEPENDENT check of COS.
    NOT IN PAPER (Heston 1993 = paper ref [17]). Written out here on purpose: it does not call pricing.heston_cf
    and uses no cosine expansion, only a numerical integral.
        call = S0 P1 - K e^{-r tau} P2,   P_j = 1/2 + (1/pi) int_0^inf Re[ e^{-iu ln K} f_j(u) / (iu) ] du
        put  = call - S0 + K e^{-r tau}   (put-call parity)
    f_j in the 'little trap' form of Albrecher et al. (2007): same function as Heston (1993), but without the
    jump of the complex logarithm for long maturities."""
    x = np.log(m)                                          # ln S0 (K = 1, so ln K = 0)

    def f(u, j):
        uj, bj = (0.5, kappa - rho * gamma) if j == 1 else (-0.5, kappa)   # Heston (1993): u_1, b_1 and u_2, b_2
        beta = bj - rho * gamma * 1j * u
        d = np.sqrt(beta**2 - gamma**2 * (2 * uj * 1j * u - u**2))
        g = (beta - d) / (beta + d)
        e = np.exp(-d * tau)
        C = r * 1j * u * tau + kappa * vbar / gamma**2 * ((beta - d) * tau - 2.0 * np.log((1 - g * e) / (1 - g)))
        D = (beta - d) / gamma**2 * (1 - e) / (1 - g * e)
        return np.exp(C + D * v0 + 1j * u * x)

    with warnings.catch_warnings():                        # quad may warn "roundoff error" near its 1e-13 target;
        warnings.simplefilter("ignore", IntegrationWarning)  # harmless: the COS comparison measures the real error
        P1, P2 = [0.5 + quad(lambda u: np.real(f(u, j) / (1j * u)), 0.0, np.inf,
                             limit=500, epsabs=1e-13, epsrel=1e-11)[0] / np.pi for j in (1, 2)]
    disc = np.exp(-r * tau)
    return (m * P1 - disc * P2) - m + disc                  # put from the call by parity


def fig3_data(cfg=EXP_CONFIG):
    """Smiles of Fig. 3. Returns list of dict rows: panel, value, K, m, price_cos, price_formula, iv_cos, iv_formula.
    Prices are per unit strike (K = 1, m = S0/K); the implied vol is the same as for strike K and spot S0 [p.5]."""
    c = cfg["fig3"]
    ref = c["ref"]
    Ks = np.linspace(*c["K"])
    rows = []
    cases = [("gamma", g, {"gamma": g, "rho": c["gamma_panel_rho"]}) for g in c["gammas"]] + \
            [("rho", r, {"rho": r}) for r in c["rhos"]]     # left: gamma varied (rho see config); right: rho varied
    with np.errstate(all="ignore"):
        for panel, value, change in cases:
            p = {k: ref[k] for k in ("tau", "r", "rho", "kappa", "gamma", "vbar", "v0")}
            p.update(change)
            for K in Ks:
                m = ref["S0"] / K                           # moneyness m = S0/K [p.5]
                pc = heston_put_cos(m, N=c["N_cos"], L=c["L_cos"], **p)
                pf = heston_put_formula(m, **p)
                rows.append({"panel": panel, "value": value, "K": K, "m": m, "price_cos": pc, "price_formula": pf,
                             "iv_cos": implied_vol_put(pc, m, 1.0, p["r"], p["tau"]),
                             "iv_formula": implied_vol_put(pf, m, 1.0, p["r"], p["tau"])})
    return rows


def fig3_check(rows, tol):
    """Largest COS-vs-formula differences. PASS if every price differs by less than tol (our choice)."""
    dp = np.array([abs(r["price_cos"] - r["price_formula"]) for r in rows])
    div = np.array([abs(r["iv_cos"] - r["iv_formula"]) for r in rows])
    return {"max_price_diff": float(dp.max()), "max_iv_diff": float(np.nanmax(div)),
            "n_iv_nan": int(np.isnan([r["iv_cos"] for r in rows]).sum()), "pass": bool(dp.max() < tol)}


def fig3_figure(rows, path, gamma_panel_rho=-0.75):
    """Two panels as in Fig. 3: IV [%] vs K, one line per gamma (left) and per rho (right)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), facecolor=SURFACE)
    for ax, panel, sym in zip(axes, ("gamma", "rho"), ("gamma", "rho")):
        _style(ax)
        values = list(dict.fromkeys(r["value"] for r in rows if r["panel"] == panel))   # legend order = config order
        for k, v in enumerate(values):
            sel = [r for r in rows if r["panel"] == panel and r["value"] == v]
            ax.plot([r["K"] for r in sel], [100 * r["iv_cos"] for r in sel], color=SERIES[k], linewidth=2,
                    marker=MARKERS[k], markersize=5, markevery=2, label=f"{sym} = {v:g}")
        ax.set_xlabel("strike K  (S0 = 100)", color=INK)
        ax.set_ylabel("implied volatility [%]", color=INK)
        ax.set_title(f"Effect of {sym} on implied volatility" +
                     (f"  (rho = {gamma_panel_rho:g})" if panel == "gamma" else "  (gamma = 0.1)"),
                     color=INK, fontsize=10, loc="left")
        ax.legend(frameon=False, labelcolor=INK2, fontsize=8)
    fig.text(0.01, 0.01, "COS + Brent, reference parameters p.14 (paper: Heston PDE solver)", color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


# ============================ 2. Figs. 4-5: loss landscapes ============================
def landscape_axes(plot, cfg=EXP_CONFIG):
    """The two parameter axes of one plot: grid_points equally spaced values in the Table 6 search space."""
    c = cfg["landscapes"]
    n = c["grid_points"]
    return np.linspace(*c["bounds"][plot["x"]], n), np.linspace(*c["bounds"][plot["y"]], n)


def landscape_setup(plot, cfg=EXP_CONFIG, cal_cfg=CAL_CONFIG):
    """Market quotes sigma* at the true parameters (COS + Brent, 35 quotes, exactly as in calibrate.py) and the
    dict of the 3 fixed parameters + r. Returns (true dict, sigma_star (35,), tau (35,), m (35,))."""
    mk = cal_cfg["market"]
    tau, m = market_grid(cal_cfg)                         # 7 moneyness x 5 maturities [Figs. 8-9, p.13]
    true = {"r": mk["r"], **cfg["landscapes"]["base"], **plot["true"]}
    sigma_star = market_quotes(true, tau, m, "heston", mk["N_cos"], mk["L_cos"])
    return true, sigma_star, tau, m


def landscape_cos(plot, cfg=EXP_CONFIG, cal_cfg=CAL_CONFIG, log=print):
    """log10 MSE on the grid with model IVs from COS + Brent [Fig. 4 caption: objective = MSE over 35 quotes].
    Returns Z (ny, nx) with Z[i, j] at (x[j], y[i]); nan where a model IV could not be inverted (counted)."""
    mk = cal_cfg["market"]
    xs, ys = landscape_axes(plot, cfg)
    true, sigma_star, tau, m = landscape_setup(plot, cfg, cal_cfg)
    Z = np.full((len(ys), len(xs)), np.nan)
    with np.errstate(all="ignore"):
        for i, yv in enumerate(ys):
            for j, xv in enumerate(xs):
                p = {**true, plot["x"]: xv, plot["y"]: yv}        # move only the two plotted parameters
                iv = np.array([implied_vol_put(heston_put_cos(mi, ti, N=mk["N_cos"], L=mk["L_cos"], **p),
                                               mi, 1.0, p["r"], ti) for ti, mi in zip(tau, m)])
                Z[i, j] = np.log10(np.mean((iv - sigma_star) ** 2))   # nan if any IV failed
            if (i + 1) % 10 == 0:
                log(f"  {plot['name']} COS: row {i + 1}/{len(ys)}")
    return Z


def landscape_network(plot, predict, input_names, cfg=EXP_CONFIG, cal_cfg=CAL_CONFIG):
    """Same log10 MSE, but model IVs from the frozen network: exactly the objective DE minimises in calibrate.py
    (weights 1, lambda_bar 0, divided by N). All grid points go through the network in ONE call [Sect. 3.4.3]."""
    xs, ys = landscape_axes(plot, cfg)
    true, sigma_star, tau, m = landscape_setup(plot, cfg, cal_cfg)
    X, Y = np.meshgrid(xs, ys)                             # X[i, j] = xs[j], Y[i, j] = ys[i]
    pop = np.column_stack([X.ravel(), Y.ravel()])          # one "candidate" per grid point
    free = [plot["x"], plot["y"]]
    fixed = {k: v for k, v in true.items() if k not in free}  # r and the 3 fixed model parameters
    iv = predict(build_inputs(pop, free, fixed, tau, m, input_names)).reshape(len(pop), len(tau))
    return np.log10(np.mean((iv - sigma_star) ** 2, axis=1)).reshape(X.shape)


def landscape_stats(Z, plot, cfg=EXP_CONFIG):
    """Where the grid minimum is versus the truth, and how flat the valley is along each axis (ours, for the text)."""
    xs, ys = landscape_axes(plot, cfg)
    i, j = np.unravel_index(np.nanargmin(Z), Z.shape)
    tx, ty = plot["true"][plot["x"]], plot["true"][plot["y"]]
    it, jt = int(np.argmin(np.abs(ys - ty))), int(np.argmin(np.abs(xs - tx)))   # grid point nearest the truth
    return {"min_log10_mse": float(Z[i, j]), "argmin_x": float(xs[j]), "argmin_y": float(ys[i]),
            "true_x": tx, "true_y": ty,
            "range_along_x": float(np.nanmax(Z[it, :]) - np.nanmin(Z[it, :])),   # spread when only x moves
            "range_along_y": float(np.nanmax(Z[:, jt]) - np.nanmin(Z[:, jt])),   # spread when only y moves
            "n_nan": int(np.isnan(Z).sum())}


def landscape_figure(plot, Z_cos, Z_net, path, cfg=EXP_CONFIG):
    """Left: COS (paper Figs. 4-5). Right: frozen network (our extra). Same colour levels, star = truth."""
    xs, ys = landscape_axes(plot, cfg)
    panels = [("COS + Brent (paper Figs. 4-5)", Z_cos)] + ([("frozen network (our extra)", Z_net)]
                                                            if Z_net is not None else [])
    allz = np.concatenate([z[np.isfinite(z)] for _, z in panels])
    levels = np.arange(np.floor(allz.min()), np.ceil(allz.max()) + 0.5, 0.5)   # shared levels, every 0.5 decade
    fig, axes = plt.subplots(1, len(panels), figsize=(5.4 * len(panels) + 0.8, 4.4), facecolor=SURFACE,
                             squeeze=False)
    for ax, (title, Z) in zip(axes[0], panels):
        ax.set_facecolor(SURFACE)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=INK2)
        cf = ax.contourf(xs, ys, Z, levels=levels, cmap=SEQ, extend="both")
        ax.contour(xs, ys, Z, levels=levels, colors=SURFACE, linewidths=0.4)
        ax.plot(plot["true"][plot["x"]], plot["true"][plot["y"]], marker="*", markersize=13, color=SERIES[1],
                markeredgecolor=SURFACE, markeredgewidth=1.2, linestyle="none", label="true value")
        ax.set_xlabel(plot["x"], color=INK)
        ax.set_ylabel(plot["y"], color=INK)
        ax.set_title(title, color=INK, fontsize=10, loc="left")
        ax.legend(frameon=False, labelcolor=INK2, fontsize=8, loc="upper right")
    cb = fig.colorbar(cf, ax=axes[0].tolist(), shrink=0.9)
    cb.set_label("log10 MSE of implied vol (35 quotes)", color=INK)
    cb.ax.tick_params(colors=INK2)
    fig.savefig(path, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def save_grid_csv(path, plot, Z_cos, Z_net, cfg=EXP_CONFIG):
    """Long table behind each landscape figure: x, y, log10 MSE (COS), log10 MSE (network or empty)."""
    xs, ys = landscape_axes(plot, cfg)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([plot["x"], plot["y"], "log10_mse_cos", "log10_mse_network"])
        for i, yv in enumerate(ys):
            for j, xv in enumerate(xs):
                w.writerow([f"{xv:.6g}", f"{yv:.6g}", f"{Z_cos[i, j]:.6g}",
                            "" if Z_net is None else f"{Z_net[i, j]:.6g}"])


# ============================ 3. summary: ours vs paper ============================
def newest_run(results_dir, prefix, preset):
    """Newest folder results/<prefix>_<stamp>/ whose report.txt says 'preset <preset>' (dated names sort by time)."""
    for d in sorted(glob.glob(os.path.join(results_dir, f"{prefix}_20*")), reverse=True):
        rep = os.path.join(d, "report.txt")
        if os.path.exists(rep) and re.search(rf"preset\s+{preset}\b", open(rep).read()):
            return d
    return None


def read_csv(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def network_test_metrics(results_dir, model, preset):
    """Our Table 4 'test' row from network.py's report.txt (first 'test' line = ours; the paper's comes after)."""
    latest = os.path.join(results_dir, f"network_{model}_{preset}_LATEST.txt")
    if not os.path.exists(latest):
        return None, None
    run_dir = open(latest).read().strip()
    rep = os.path.join(run_dir, "report.txt")
    if not os.path.exists(rep):
        return None, run_dir
    for line in open(rep):
        parts = line.split()
        if len(parts) == 5 and parts[0] == "test":
            return dict(zip(("MSE", "MAE", "MAPE", "R2"), map(float, parts[1:]))), run_dir
    return None, run_dir


def build_summary(preset, results_dir="results", cal_cfg=CAL_CONFIG):
    """Rows (table, quantity, ours, paper, source) for Tables 4, 7, 8, 9, 10, 11. Missing runs give 'not run'."""
    rows = []
    add = lambda t, q, o, p, s: rows.append({"table": t, "quantity": q, "ours": o, "paper": p, "source": s})
    E = cal_cfg["experiments"]
    paper4 = {"MSE": 1.23e-7, "MAE": 2.40e-4, "MAPE": 7.20e-4, "R2": 0.9999903}   # paper [Table 4, p.18], test row
    for model in ("heston", "bates"):
        met, src = network_test_metrics(results_dir, model, preset)
        for k in ("MSE", "MAE", "MAPE", "R2"):
            add(f"Table 4 ({model} network, test)", k, met[k] if met else "not run",
                paper4[k] if model == "heston" else "NOT IN PAPER", src or "-")
    for exp in ("heston3", "heston5"):                     # Tables 7 and 8: means over cases x seeds
        P, d = E[exp]["paper"], newest_run(results_dir, f"calibration_{exp}", preset)
        s = {r["quantity"]: float(r["value"]) for r in read_csv(os.path.join(d, "summary.csv"))} if d else {}
        for p in E[exp]["free"]:
            add(P["table"], f"mean abs. deviation {p}", s.get(f"mean_absdev_{p}", "not run"), P["absdev"][p], d or "-")
        for q, key, pv in (("J", "mean_J", P["J"]), ("MJ = J/N", "mean_MJ", P["MJ"]),
                           ("function evaluations", "mean_fe_quotes", P["fe"]),
                           ("seconds per calibration", "mean_seconds", f"{P['cpu_s']} CPU / {P['gpu_s']} GPU")):
            add(P["table"], q, s.get(key, "not run"), pv, d or "-")
    P, d = E["hessian"]["paper"], newest_run(results_dir, "calibration_hessian", preset)   # Table 9: ratios
    if d:
        H = np.loadtxt(os.path.join(d, "hessian.csv"), delimiter=",", skiprows=1)
        names = list(E["hessian"]["free"])
        k, v0, vb = names.index("kappa"), names.index("v0"), names.index("vbar")
        r1, r2 = H[v0, v0] / H[k, k], H[vb, vb] / H[k, k]
    else:
        r1 = r2 = "not run"
    add(P["table"], "H[v0,v0] / H[kappa,kappa]", r1, P["ratio_v0_kappa"], d or "-")
    add(P["table"], "H[vbar,vbar] / H[kappa,kappa]", r2, P["ratio_vbar_kappa"], d or "-")
    seed = str(cal_cfg["seeds"]["figure_seed"])           # paper [Table 11]: seed 2; Table 10 seed NOT IN PAPER, same
    for exp, table in (("bates_on_heston", "Table 10, p.22"), ("bates", "Table 11, p.24")):
        d = newest_run(results_dir, f"calibration_{exp}", preset)
        by_case = {r["case"]: r for r in read_csv(os.path.join(d, "cases.csv")) if r["seed"] == seed} if d else {}
        for case in E[exp]["cases"]:
            r, P = by_case.get(case["name"]), case["paper"]
            for p in E[exp]["free"]:
                add(f"{table} {case['name']} (seed {seed})", p, float(r[f"cal_{p}"]) if r else "not run",
                    P[p], d or "-")
            for q, key, pv in (("total squared error (ground)", "tse_ground", P["tse"]),
                               ("function evaluations", "fe_quotes", P["fe"]),
                               ("seconds", "seconds", f"{P['gpu_s']} GPU")):
                add(f"{table} {case['name']} (seed {seed})", q, float(r[key]) if r else "not run", pv, d or "-")
    return rows


def _fmt(v, digits=4):
    """Number -> text with `digits` significant digits (R^2 needs more: 0.9999903 would show as 1)."""
    return f"{v:.{digits}g}" if isinstance(v, float) else str(v)


def _digits(quantity):
    """8 significant digits for R^2 rows (Table 4 reports 7 decimals), 4 for everything else."""
    return 8 if quantity == "R2" else 4

def write_summary(rows, run_dir, preset):
    """summary.csv (all rows) and summary.md (one table per paper table) for Viktor's report."""
    csv_path, md_path = os.path.join(run_dir, "summary.csv"), os.path.join(run_dir, "summary.md")
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["table", "quantity", "ours", "paper", "source"])
        w.writeheader()
        w.writerows({**r, "ours": _fmt(r["ours"], _digits(r["quantity"])),
                     "paper": _fmt(r["paper"], _digits(r["quantity"]))} for r in rows)    
    L = [f"# Ours vs paper (preset {preset})", "",
         "Our numbers come from the newest run of each block with this preset (folder in 'source' of summary.csv).",
         "Paper timings are on an Intel i5 CPU / NVIDIA Tesla P100 GPU [Table 7 caption]; ours are on this machine.", ""]
    for table in dict.fromkeys(r["table"] for r in rows):
        L += [f"## {table}", "", "| quantity | ours | paper |", "|---|---|---|"]
        L += [f"| {r['quantity']} | {_fmt(r['ours'], _digits(r['quantity']))} | "
              f"{_fmt(r['paper'], _digits(r['quantity']))} |" for r in rows if r["table"] == table]
        L.append("")
    with open(md_path, "w") as fh:
        fh.write("\n".join(L))
    return csv_path, md_path


# ============================ main ============================
def run(cfg=EXP_CONFIG, preset=None, what="all", log=print):
    """Run fig3 / landscapes / summary (or all) and write report.txt. Returns (run_dir, results dict)."""
    preset = preset or cfg["preset"]
    if preset not in cfg["presets"] or what not in ("all", "fig3", "landscapes", "summary"):
        raise ValueError("usage: python experiments.py [demo|full] [all|fig3|landscapes|summary]")
    stamp, start_iso = now_stamp()
    t0 = time.perf_counter()
    run_dir = os.path.join(cfg["results_dir"], f"experiments_{preset}_{stamp}")   # new folder, nothing overwritten
    os.makedirs(run_dir, exist_ok=True)
    L = [f"EXPERIMENTS REPORT   run {os.path.basename(run_dir)}", f"started        : {start_iso}",
         f"preset {preset}   parts: {what}", f"environment    : {environment_line()}", ""]
    out, files = {}, []

    if what in ("all", "fig3"):
        log("Fig. 3 ...")
        rows = fig3_data(cfg)
        chk = fig3_check(rows, cfg["fig3"]["tol_price"])
        p_csv, p_png = os.path.join(run_dir, "fig3_data.csv"), os.path.join(run_dir, "fig3_smiles.png")
        with open(p_csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        fig3_figure(rows, p_png, cfg["fig3"]["gamma_panel_rho"])
        files += [p_csv, p_png]
        out["fig3"] = chk
        L += ["FIG. 3 [p.14]: COS + Brent at the p.14 reference parameters (paper: Heston PDE solver; our choice)",
              f"  gamma panel uses rho = {cfg['fig3']['gamma_panel_rho']:g} (p.14 text says 0, the figure matches -0.75)",
              f"  independent check vs Heston (1993) formula, {len(rows)} prices:",
              f"  max |price COS - price formula| = {chk['max_price_diff']:.2e}  (per unit strike; tolerance "
              f"{cfg['fig3']['tol_price']:g}, our choice)  -> {'PASS' if chk['pass'] else 'FAIL'}",
              f"  max |IV COS - IV formula|       = {chk['max_iv_diff']:.2e}",
              f"  IVs not invertible             : {chk['n_iv_nan']}", ""]

    if what in ("all", "landscapes"):
        try:                                               # right panel needs a trained Heston network
            net, names, ck, model_path = load_network("heston", cfg["presets"][preset]["network_preset"])
            predict, net_note = make_predictor(net), f"network {model_path}"
        except (FileNotFoundError, ImportError) as e:       # no network yet, or torch not installed
            predict, names, net_note = None, None, f"network panel SKIPPED ({type(e).__name__}: {e})"
        L += ["FIGS. 4-5 [p.16]: log10 MSE over 35 quotes [Fig. 4 caption]; fixed parameters = Table 6 centre, "
              "axes = Table 6 search spaces, " f"{cfg['landscapes']['grid_points']}^2 grid (all our choice)",
              f"  {net_note}"]
        out["landscapes"] = {}
        for plot in cfg["landscapes"]["plots"]:
            log(f"{plot['name']} ...")
            Z_cos = landscape_cos(plot, cfg, log=log)
            Z_net = landscape_network(plot, predict, names, cfg) if predict else None
            p_png, p_csv = (os.path.join(run_dir, f"{plot['name']}.png"), os.path.join(run_dir, f"{plot['name']}.csv"))
            landscape_figure(plot, Z_cos, Z_net, p_png, cfg)
            save_grid_csv(p_csv, plot, Z_cos, Z_net, cfg)
            files += [p_png, p_csv]
            st = {"cos": landscape_stats(Z_cos, plot, cfg)}
            if Z_net is not None:
                st["network"] = landscape_stats(Z_net, plot, cfg)
                st["max_abs_diff_log10"] = float(np.nanmax(np.abs(Z_net - Z_cos)))
            out["landscapes"][plot["name"]] = st
            L.append(f"  {plot['name']}: true {plot['x']}={plot['true'][plot['x']]}, {plot['y']}={plot['true'][plot['y']]}")
            for src in [k for k in ("cos", "network") if k in st]:
                s = st[src]
                L.append(f"    {src:8s} grid minimum log10 MSE {s['min_log10_mse']:7.2f} at {plot['x']}={s['argmin_x']:.4g}, "
                         f"{plot['y']}={s['argmin_y']:.4g}; spread of log10 MSE when only {plot['x']} moves "
                         f"{s['range_along_x']:.2f}, only {plot['y']} moves {s['range_along_y']:.2f}; nan {s['n_nan']}")
            if "max_abs_diff_log10" in st:
                L.append(f"    max |log10 MSE network - log10 MSE COS| = {st['max_abs_diff_log10']:.2f}")
        L.append("")

    if what in ("all", "summary"):
        log("summary ...")
        rows = build_summary(preset, cfg["results_dir"])
        files += list(write_summary(rows, run_dir, preset))
        n_missing = sum(r["ours"] == "not run" for r in rows)
        out["summary"] = rows
        L += [f"SUMMARY: {len(rows)} rows (Tables 4, 7, 8, 9, 10, 11), {n_missing} without a run for preset {preset}", ""]

    _, end_iso = now_stamp()
    L += [f"finished       : {end_iso}   wall time {time.perf_counter() - t0:.1f} s", "files:"] + [f"  {p}" for p in files]
    with open(os.path.join(run_dir, "report.txt"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    log("\n".join(L))
    return run_dir, out


if __name__ == "__main__":
    a = sys.argv[1:] + [None, None]
    run(EXP_CONFIG, a[0], a[1] or "all")