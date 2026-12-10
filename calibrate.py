"""calibrate.py - Block D: the backward pass of the CaNN (calibration with the frozen network).

What this file does (paper p.2, p.9-10, Fig. 2(b), Fig. 7, Sect. 3.3, 3.4.2-3.4.3, 4.3, 4.4):
    The trained network from network.py is FROZEN. The unknowns are now the model parameters Theta that enter
    the network as inputs. Differential Evolution (DE) searches Theta inside a box so that the network implied
    vols match 35 "market" implied vols as well as possible, objective Eq. (19) p.19:
        J(Theta) = sum_i w_i (sigma_ANN(tau_i, m_i; Theta) - sigma*(tau_i, m_i))^2 + lambda_bar * ||Theta||
    The market vols are synthetic: COS + Brent (pricing.py) at known true parameters Theta* [p.18-19, Fig. 7],
    so every calibration can be checked against the truth.
    DE = scipy.optimize.differential_evolution with the Table 1 settings, vectorized=True: the whole population
    goes through the network in ONE call per generation [Sect. 3.4.3].

Experiments (paper order, Chinmae's decision):
    heston3          Table 7  : 3 free (rho, vbar, gamma), kappa and v0 fixed at the true values, grid of Table 6
    heston5          Table 8  : 5 free, grid of Table 6
    hessian          Table 9  : Hessian of the MSE w.r.t. the 5 Heston parameters at one Theta*, from the network
    bates_on_heston  Table 10, Fig. 8 : Bates quotes calibrated with the HESTON network (rare / common jump / ATM weight)
    bates            Table 11, Fig. 9 : Bates quotes calibrated with the BATES network (8 free)

Run:  python calibrate.py <experiment> [demo|full] [path/to/model.pt]
      e.g.  python calibrate.py heston3          python calibrate.py heston5 full
Needs a trained network: results/network_<model>_<preset>_LATEST.txt (written by network.py) points to it,
or give the model.pt path as third argument.

Every run writes a NEW folder  results/calibration_<experiment>_<YYYY-MM-DD_HH-MM-SS>/  with
report.txt, cases.csv (one row per calibration), summary.csv / quotes.csv / hessian.csv, and figures.
"""
import os
import sys
import json
import time
import itertools
import multiprocessing
import platform
import datetime
import numpy as np
from scipy.optimize import differential_evolution          # the DE solver (SciPy, course environment)
import matplotlib
matplotlib.use("Agg")                                       # draw to files only, no window needed
import matplotlib.pyplot as plt

from pricing import heston_iv, bates_iv                     # slow "true" solver: COS + Brent [p.18-19]

# Paper values that several experiments share
TABLE6_SEARCH = {"rho": (-0.85, -0.05), "vbar": (0.05, 0.45), "gamma": (0.05, 0.75),   # paper [Table 6, p.20]
                 "v0": (0.05, 0.45), "kappa": (0.1, 2.0)}                              # CaNN search space column
BATES_SEARCH = {"rho": (-0.9, 0.0), "kappa": (0.1, 3.0), "vbar": (0.01, 0.5),          # paper [Table 10 p.22 and
                "gamma": (0.01, 0.8), "v0": (0.01, 0.5),                                #  Table 11 p.24]
                "lambdaJ": (0.0, 3.0), "muJ": (0.0, 0.4), "nuJ2": (0.0, 0.3)}         # paper [Table 11]
DIFFUSION_TRUE = {"rho": -0.3, "kappa": 1.0, "vbar": 0.1, "gamma": 0.7, "v0": 0.1}      # paper [Tables 10, 11]

# =============================== CONFIG (one place) ===============================
CAL_CONFIG = {
    "experiment": "heston3",                                # our choice: default = first experiment of the order
    "preset": "demo",                                       # our choice: quick run first
    "presets": {
        "demo": {"n_cases": 100, "network_preset": "demo"},   # our choice (NOT IN PAPER): 100 random grid cases
        "full": {"n_cases": None, "network_preset": "full"},  # paper [p.19-20]: all 5^5 = 3125 cases
    },
    # ---- market data: 35 quotes ----
    # Paper conflict: Table 5 / p.19 text say 5 moneyness x 7 maturities, but list SIX moneyness levels.
    # Fig. 8 and Fig. 9 (p.23-24) show 7 moneyness points 0.85, 0.90, ..., 1.15 and 5 maturities
    # 0.5, 0.8, 1.0, 1.5, 2.0, and p.13 says "7 strike prices K and 5 time points". We use the figures' grid:
    # it is the only one the paper specifies completely, and it gives 35 quotes.
    "market": {
        "r": 0.03,                                          # paper [Table 5, p.19]: r = 3%, fixed
        "m": (0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15),    # paper [Fig. 8, Fig. 9 axis markers; p.13 "7 strikes"]
        "tau": (0.5, 0.8, 1.0, 1.5, 2.0),                   # paper [Fig. 8, Fig. 9 legends; p.13 "5 time points"]
        "N_cos": 1500, "L_cos": 50.0,                       # paper [p.17]: COS defaults, used for the market quotes
        "iv_range_paper": (0.2, 0.5),                       # paper [Table 5]: market IVs in (0.2, 0.5), report only
    },
    # ---- Differential Evolution: paper [Table 1, p.12]; SciPy names ----
    "de": {
        "strategy": "best1bin",                             # paper [Table 1, p.11]
        "mutation": (0.5, 1.0),                             # paper [Table 1]; SciPy draws F ~ U[0.5, 1) per generation
        "recombination": 0.7,                               # paper [Table 1] (SciPy: per coordinate, see report)
        "tol": 0.01,                                        # paper [Table 1]; SciPy rule std(J) <= atol + tol*|mean(J)|
        "atol": 0.0,                                        # NOT IN PAPER: SciPy default
        "maxiter": 1000,                                    # NOT IN PAPER: SciPy default cap on generations
        "polish": False,                                    # NOT IN PAPER: our choice, paper describes pure DE
        "init": "latinhypercube",                           # NOT IN PAPER: SciPy default (paper: "random positions", p.11)
    },
    "norm": "L1",                                           # NOT IN PAPER: ||Theta|| = sum |Theta_j| (p.20: "sum of their magnitude")
    "seeds": {
        "de": (0, 1, 2, 3, 4),                              # paper [p.19-20]: 5 DE seeds; the values are our choice
        "cases": 2026,                                      # our choice: which 100 grid cases the demo preset uses
        "figure_seed": 2,                                   # paper [Table 11, Fig. 9]: "the random seed is 2"
    },
    "heston_grid": {                                        # paper [Table 6, p.20]: 5 equally spaced points each
        "rho": (-0.75, -0.25), "vbar": (0.15, 0.35), "gamma": (0.3, 0.5), "v0": (0.15, 0.35), "kappa": (0.5, 1.0),
        "points": 5,
    },
    "experiments": {
        "heston3": {
            "kind": "grid", "network": "heston", "market_model": "heston",
            "free": ("rho", "vbar", "gamma"),               # paper [p.19-20, Table 7]: rho, vbar, gamma calibrated
            "from_case": ("kappa", "v0"),                   # paper [p.19-20]: "fixed kappa", "known v0";
                                                            #   set to each case's TRUE value: NOT IN PAPER, our reading
            "bounds": TABLE6_SEARCH,                        # paper [Table 6]
            "popsize": 15,                                  # paper [p.20]: 15 x Nv = 45
            "lam": 0.0,                                     # paper [footnote d, p.20]: lambda_bar = 0 for 3 parameters
            "atm_weight": 1.0,                              # paper [p.20]: all quotes weight 1
            "paper": {"table": "Table 7, p.20",
                      "absdev": {"vbar": 1.60e-3, "gamma": 1.79e-2, "rho": 2.44e-2},
                      "J": 1.45e-6, "MJ": 4.14e-8, "cpu_s": 0.29, "gpu_s": 0.15, "fe": 59221},
        },
        "heston5": {
            "kind": "grid", "network": "heston", "market_model": "heston",
            "free": ("rho", "kappa", "vbar", "gamma", "v0"),   # paper [p.20, Table 8]: all five
            "from_case": (),
            "bounds": TABLE6_SEARCH,                        # paper [Table 6]
            "popsize": 10,                                  # paper [p.20]: 10 x 5 = 50
            "lam": 1e-6,                                    # paper [p.20, footnote d]: 1.0e-6
            "atm_weight": 1.0,                              # paper [p.20]
            "paper": {"table": "Table 8, p.20",
                      "absdev": {"v0": 4.39e-4, "vbar": 4.54e-3, "gamma": 3.28e-2, "rho": 4.84e-2, "kappa": 4.88e-2},
                      "J": 2.52e-6, "MJ": 7.18e-8, "cpu_s": 0.85, "gpu_s": 0.48, "fe": 193249},
        },
        "hessian": {
            "kind": "hessian", "network": "heston", "market_model": "heston",
            "free": ("rho", "kappa", "gamma", "vbar", "v0"),   # paper [Table 9]: row/column order
            # NOT IN PAPER: which Theta* Table 9 uses. Our choice: the centre of the Table 6 grid.
            "theta_star": {"rho": -0.5, "kappa": 0.75, "gamma": 0.4, "vbar": 0.25, "v0": 0.25},
            "paper": {"table": "Table 9, p.21",
                      "lower": [[2.79e-2], [1.14e-2, 8.20e-3], [-2.88e-2, -1.76e-2, 4.11e-2],
                                [7.45e-2, 5.51e-2, -1.19e-1, 3.76e-1], [2.16e-1, 1.27e-1, -3.10e-1, 8.77e-1, 2.66]],
                      "ratio_v0_kappa": 323, "ratio_vbar_kappa": 45},   # paper [p.21]: "around 323", "around 45"
        },
        "bates_on_heston": {
            "kind": "single", "network": "heston", "market_model": "bates", "calib_model": "heston",
            "free": ("rho", "kappa", "vbar", "gamma", "v0"),
            "bounds": {k: BATES_SEARCH[k] for k in ("rho", "kappa", "vbar", "gamma", "v0")},   # paper [Table 10]
            "popsize": 10,                                  # paper [p.19 -> Table 1]: population 50 = 10 x 5
            "lam": 1e-6,                                    # paper [footnote d]: more than 3 parameters
            "cases": [                                      # paper [Table 10, p.22]; nuJ2 = 0.1^2 (rendered PDF)
                {"name": "rare_jump", "atm_weight": 1.0,
                 "true": {**DIFFUSION_TRUE, "lambdaJ": 0.1, "muJ": 0.1, "nuJ2": 0.01},
                 "paper": {"rho": -0.284, "kappa": 1.140, "vbar": 0.100, "gamma": 0.728, "v0": 0.103,
                           "fe": 162890, "gpu_s": 0.45, "tse": 1.38e-6}},
                {"name": "common_jump", "atm_weight": 1.0,
                 "true": {**DIFFUSION_TRUE, "lambdaJ": 1.0, "muJ": 0.1, "nuJ2": 0.01},
                 "paper": {"rho": -0.135, "kappa": 1.050, "vbar": 0.120, "gamma": 0.701, "v0": 0.119,
                           "fe": 155680, "gpu_s": 0.40, "tse": 5.19e-6}},
                {"name": "weighting_atm", "atm_weight": 5000.0,   # paper [Fig. 8(c) caption]: omega_ATM = 5000
                 "true": {**DIFFUSION_TRUE, "lambdaJ": 1.0, "muJ": 0.1, "nuJ2": 0.01},
                 "paper": {"rho": -0.164, "kappa": 1.205, "vbar": 0.114, "gamma": 0.604, "v0": 0.115,
                           "fe": 258300, "gpu_s": 0.7, "tse": 5.95e-5}},
            ],
        },
        "bates": {
            "kind": "single", "network": "bates", "market_model": "bates", "calib_model": "bates",
            "free": ("rho", "kappa", "vbar", "gamma", "v0", "lambdaJ", "muJ", "nuJ2"),   # 8 parameters [p.23]
            "bounds": BATES_SEARCH,                         # paper [Table 11]
            "popsize": 10,                                  # paper [Table 11]: 10 x Nv = 80
            "lam": 1e-6,                                    # paper [p.24]
            "cases": [
                {"name": "table11", "atm_weight": 1.0,      # paper [p.24]: "All the samples have equal weight"
                 "true": {**DIFFUSION_TRUE, "lambdaJ": 1.0, "muJ": 0.1, "nuJ2": 0.160},   # paper [Table 11]
                 "paper": {"lambdaJ": 1.065, "muJ": 0.087, "nuJ2": 0.146, "rho": -0.228, "kappa": 0.598,
                           "vbar": 0.128, "gamma": 0.776, "v0": 0.102, "fe": 842800, "gpu_s": 1.8, "tse": 4.95e-6}},
            ],
        },
    },
    "results_dir": "results",                               # project rule: tables and figures for Viktor go here
    "workers": 1,                                           # our choice: processes for the grid (1 = serial)
    "progress_every": 20,                                   # our choice: print a line every 20 grid cases
}


# ============================ small helpers ============================
def now_stamp():
    """Local date and time, for file names (no ':' on Windows) and as readable ISO text."""
    t = datetime.datetime.now().astimezone()
    return t.strftime("%Y-%m-%d_%H-%M-%S"), t.isoformat(timespec="seconds")


def get_pricer(model):
    """COS + Brent implied-vol function of the model (pricing.py)."""
    if model == "heston":
        return heston_iv
    if model == "bates":
        return bates_iv
    raise ValueError(f"unknown model '{model}' (use 'heston' or 'bates')")


def l1_norm(pop):
    """||Theta|| for every candidate (row). NOT IN PAPER which norm; our choice L1 = sum |Theta_j| (p.20 wording)."""
    return np.abs(pop).sum(axis=1)


# ============================ market data (Table 5, Figs. 8-9) ============================
def market_grid(cfg=CAL_CONFIG):
    """The 35 (tau, m) points of one implied-vol surface. Order: maturity outer, moneyness inner,
    so  values.reshape(n_tau, n_m)  gives one smile per row. Returns tau (35,), m (35,)."""
    taus = np.asarray(cfg["market"]["tau"], dtype=np.float64)
    ms = np.asarray(cfg["market"]["m"], dtype=np.float64)
    tau, m = np.meshgrid(taus, ms, indexing="ij")           # (n_tau, n_m) each
    return tau.ravel(), m.ravel()                           # 5 x 7 = 35 points


def market_quotes(params, tau, m, model, N, L):
    """Synthetic market implied vols sigma* at the TRUE parameters [p.18-19, Fig. 7]: COS price of the put,
    then Brent. Put and call give the same IV [p.18], so the put pricer serves OTM calls too [p.19].
    params: dict with r and the model parameters. Returns (35,) float64; raises if a quote cannot be inverted."""
    iv_fn = get_pricer(model)
    out = np.array([iv_fn(m=mi, tau=ti, N=N, L=L, **params) for ti, mi in zip(tau, m)])
    if not np.all(np.isfinite(out)):                        # a nan would poison J silently
        raise ValueError(f"market quote not invertible for {params}")
    return out


def quote_weights(m, atm_weight):
    """omega_i of Eq. (19): 1 for every quote [p.20], atm_weight for the ATM quotes m = 1 [p.19, Fig. 8(c)]."""
    return np.where(np.isclose(m, 1.0), atm_weight, 1.0)


# ============================ test design (Table 6) ============================
def heston_test_cases(cfg=CAL_CONFIG):
    """All 5^5 = 3125 true parameter sets of Table 6: 5 equally spaced points per parameter [p.19-20].
    Returns a list of dicts (r included)."""
    g = cfg["heston_grid"]
    names = ("rho", "vbar", "gamma", "v0", "kappa")         # Table 6 row order
    axes = [np.linspace(g[k][0], g[k][1], g["points"]) for k in names]   # e.g. rho: -0.75, -0.625, ..., -0.25
    return [dict(zip(names, vals), r=cfg["market"]["r"]) for vals in itertools.product(*axes)]


def select_cases(cases, n, seed):
    """All cases (n None, full preset) or n random distinct ones (demo preset, our choice), in grid order."""
    if n is None or n >= len(cases):
        return list(range(len(cases)))
    idx = np.random.default_rng(seed).choice(len(cases), size=n, replace=False)
    return sorted(int(i) for i in idx)


# ============================ the network as a fast pricer ============================
def load_network(model, net_preset, model_path=None, cfg=CAL_CONFIG):
    """Frozen network + its input names. Default path: the newest run of network.py for this model and preset
    (results/network_<model>_<preset>_LATEST.txt). Returns (net, input_names, checkpoint dict, path)."""
    import network as NET                                   # imported here: torch is only needed from this point on
    if model_path is None:
        latest = os.path.join(cfg["results_dir"], f"network_{model}_{net_preset}_LATEST.txt")
        if not os.path.exists(latest):
            raise FileNotFoundError(f"{latest} not found. Train first: python network.py {net_preset} {model}, "
                                    f"or pass the model.pt path as third argument.")
        model_path = os.path.join(open(latest).read().strip(), "model.pt")
    if not os.path.exists(model_path):                      # wrong path given, or model.pt moved/deleted
        raise FileNotFoundError(f"{model_path} not found (wrong path given, or the run folder was moved "
                                f"or model.pt deleted). Retrain: python network.py {net_preset} {model}")
    net, ck = NET.load_model(model_path)                    # frozen [p.2, p.9]: weights never change below
    if ck["model"] != model:                                # e.g. a Bates network given to a Heston experiment
        raise ValueError(f"{model_path} is a '{ck['model']}' network, this experiment needs '{model}'")
    return net, [str(s) for s in ck["input_names"]], ck, model_path


def make_predictor(net):
    """predict(X) -> implied vols (n,) float64. One call = one forward pass of all rows [Sect. 3.4.3]."""
    import network as NET
    return lambda X: NET.predict_iv(net, X)


def check_search_box(bounds, free, ck):
    """Warn where the DE search box leaves the box the network was trained on (extrapolation, NOT IN PAPER check)."""
    names = [str(s) for s in ck["input_names"]]
    msgs = []
    for p in free:
        lo, hi = ck["lo"][names.index(p)], ck["hi"][names.index(p)]
        b_lo, b_hi = bounds[p]
        if b_lo < lo - 1e-6 or b_hi > hi + 1e-6:
            msgs.append(f"{p}: search box [{b_lo}, {b_hi}] leaves training box [{lo:g}, {hi:g}] -> network extrapolates")
    return msgs


# ============================ objective Eq. (19) ============================
def build_inputs(pop, free, fixed, tau, m, input_names):
    """Network input rows for a whole population [Sect. 3.4.3].
    pop: (S, Nv) candidate Theta's, columns in the order of `free`; fixed: dict of known inputs (r, and fixed
    model parameters); tau, m: (n,) market grid. Returns X (S*n, d), columns in the network input order;
    rows s*n ... s*n+n-1 belong to candidate s."""
    pop = np.atleast_2d(pop)
    S, n, d = len(pop), len(tau), len(input_names)
    X = np.empty((S, n, d))
    for j, name in enumerate(input_names):                  # fill column by NAME: no order mix-up possible
        if name in free:
            X[:, :, j] = pop[:, free.index(name)][:, None]  # same Theta for all n quotes of a candidate
        elif name == "tau":
            X[:, :, j] = tau[None, :]                       # contract data: same for every candidate
        elif name == "m":
            X[:, :, j] = m[None, :]
        elif name in fixed:
            X[:, :, j] = fixed[name]                        # r, and e.g. kappa, v0 in the 3-parameter case
        else:
            raise KeyError(f"network input '{name}' is neither free, fixed, tau nor m")
    return X.reshape(S * n, d)


def objective_parts(pop, predict, sigma_star, weights, lam, free, fixed, tau, m, input_names):
    """Eq. (19) for every candidate. Returns J (S,), misfit (S,) = weighted squared errors, penalty (S,)."""
    pop = np.atleast_2d(pop)
    n = len(tau)
    iv = predict(build_inputs(pop, free, fixed, tau, m, input_names)).reshape(len(pop), n)   # ONE network call
    misfit = (weights * (iv - sigma_star) ** 2).sum(axis=1)  # sum_i w_i (sigma_ANN - sigma*)^2
    penalty = lam * l1_norm(pop)                            # lambda_bar * ||Theta||
    return misfit + penalty, misfit, penalty


def calibrate_one(predict, sigma_star, weights, free, bounds, fixed, tau, m, input_names,
                  popsize, lam, seed, de_cfg):
    """One calibration with DE [Sect. 3.4.2, Table 1]: argmin_Theta J(Theta), Eq. (7) + (19).
    Returns dict: theta (dict), J, misfit, penalty, MJ = J/N [Table 7 caption], nfev = candidates evaluated
    (counted HERE: with vectorized=True SciPy's own res.nfev counts calls of f, i.e. network calls),
    fe_quotes = N * nfev (paper's "function evaluations", our reading of p.20), network_calls, nit, converged,
    seconds."""
    counter = {"candidates": 0, "first_S": None}

    def f(x):                                               # SciPy vectorized: x has shape (Nv, S)
        pop = np.asarray(x).reshape(len(free), -1).T        # -> (S, Nv): one candidate per row
        counter["candidates"] += len(pop)                   # candidates evaluated (SciPy counts calls instead)
        counter["first_S"] = counter["first_S"] or len(pop) # size of the first population (test: popsize x Nv)
        return objective_parts(pop, predict, sigma_star, weights, lam, free, fixed, tau, m, input_names)[0]

    t0 = time.perf_counter()
    res = differential_evolution(
        f, bounds=[bounds[p] for p in free], strategy=de_cfg["strategy"], maxiter=de_cfg["maxiter"],
        popsize=popsize, tol=de_cfg["tol"], atol=de_cfg["atol"], mutation=de_cfg["mutation"],
        recombination=de_cfg["recombination"], rng=seed, polish=de_cfg["polish"], init=de_cfg["init"],
        updating="deferred", vectorized=True)               # whole population per call [Sect. 3.4.3]
    seconds = time.perf_counter() - t0
    J, misfit, penalty = (float(v[0]) for v in
                          objective_parts(res.x, predict, sigma_star, weights, lam, free, fixed, tau, m, input_names))
    return {"theta": dict(zip(free, (float(v) for v in res.x))), "J": J, "misfit": misfit, "penalty": penalty,
            "MJ": J / len(tau), "nfev": counter["candidates"], "fe_quotes": counter["candidates"] * len(tau),
            "network_calls": int(res.nfev),                 # vectorized: 1 per generation + 1 for the start population
            "nit": int(res.nit), "converged": bool(res.success), "seconds": seconds, "first_S": counter["first_S"]}


# ============================ experiments ============================
def _csv_line(values):
    return ",".join(f"{v:.10g}" if isinstance(v, float) else str(v) for v in values) + "\n"


_WORKER = {}                                                # one frozen network per worker process


def _init_worker(model_path):
    """Runs once in every worker: load the network on the CPU with one thread, so workers do not compete."""
    import torch
    import network as NET
    torch.set_num_threads(1)
    net, ck = NET.load_model(model_path, torch.device("cpu"))
    _WORKER["predict"] = make_predictor(net)


def _grid_case(task, predict=None):
    """All DE seeds for ONE grid case (independent of every other case). Returns (case id, rows or None)."""
    cid, true, exp, cfg, names, tau, m = task
    predict = _WORKER["predict"] if predict is None else predict
    free, mk = list(exp["free"]), cfg["market"]
    weights = quote_weights(m, exp["atm_weight"])
    try:
        sigma_star = market_quotes(true, tau, m, exp["market_model"], mk["N_cos"], mk["L_cos"])
    except ValueError:                                      # quote not invertible: counted as skipped
        return cid, None
    fixed = {"r": true["r"], **{p: true[p] for p in exp["from_case"]}}   # known inputs of this case
    rows = []
    for seed in cfg["seeds"]["de"]:                         # DE is seeded, so the order of cases does not matter
        res = calibrate_one(predict, sigma_star, weights, free, exp["bounds"], fixed, tau, m, names,
                            exp["popsize"], exp["lam"], seed, cfg["de"])
        rows.append({"case": cid, "seed": seed,
                     **{f"true_{p}": float(true[p]) for p in ("rho", "vbar", "gamma", "v0", "kappa")},
                     **{f"cal_{p}": res["theta"][p] for p in free},
                     **{f"absdev_{p}": float(abs(res["theta"][p] - true[p])) for p in free},
                     **{c: res[c] for c in ("J", "misfit", "penalty", "MJ", "nfev", "fe_quotes", "network_calls",
                                            "nit", "converged", "seconds")}})
    return cid, rows


def run_grid(exp, cfg, predict, names, case_ids, cases, tau, m, csv_path, log=print, model_path=None,
             partial_path=None):
    """Tables 7 / 8: calibrate every selected grid case with every DE seed.
    cfg["workers"] > 1: cases run in parallel processes (needs model_path; networks then run on the CPU).
    partial_path: every finished case is appended there, and a later call with the same network skips it."""
    free = list(exp["free"])
    cols = (["case", "seed"] + [f"true_{p}" for p in ("rho", "vbar", "gamma", "v0", "kappa")]
            + [f"cal_{p}" for p in free] + [f"absdev_{p}" for p in free]
            + ["J", "misfit", "penalty", "MJ", "nfev", "fe_quotes", "network_calls", "nit", "converged", "seconds"])
    done = {}                                               # case id -> rows (None = skipped)
    if partial_path and os.path.exists(partial_path):
        with open(partial_path) as fh:
            for line in fh:
                try:
                    item = json.loads(line)
                except ValueError:                          # a half-written last line after a disconnect
                    continue
                if item["model_path"] == model_path:        # results of another network are ignored
                    done[item["case"]] = item["rows"]
    todo = [c for c in case_ids if c not in done]
    log(f"  {len(case_ids) - len(todo)} cases already done, {len(todo)} to run")
    if partial_path:
        os.makedirs(os.path.dirname(partial_path) or ".", exist_ok=True)
        with open(partial_path, "a") as fh:
            fh.write("\n")                                  # start on a fresh line
    tasks = [(c, cases[c], exp, cfg, names, tau, m) for c in todo]
    workers, pool, t_start = cfg.get("workers", 1), None, time.perf_counter()
    if workers > 1 and tasks:
        if model_path is None:
            raise ValueError("workers > 1 needs model_path")
        pool = multiprocessing.get_context("spawn").Pool(workers, _init_worker, (model_path,))   # safe on every OS
        results = pool.imap_unordered(_grid_case, tasks)
    else:
        results = (_grid_case(t, predict) for t in tasks)
    try:
        for k, (cid, rows_c) in enumerate(results):
            done[cid] = rows_c
            if partial_path:                                # only the main process writes files
                with open(partial_path, "a") as fh:
                    fh.write(json.dumps({"model_path": model_path, "case": cid, "rows": rows_c}) + "\n")
            if (k + 1) % cfg["progress_every"] == 0 or k + 1 == len(tasks):
                el = time.perf_counter() - t_start
                log(f"  case {k + 1}/{len(tasks)}  ({el / 60:.1f} min, about "
                    f"{el / (k + 1) * (len(tasks) - k - 1) / 60:.1f} min left)")
    finally:
        if pool:
            pool.terminate()
            pool.join()
    rows = [r for c in case_ids for r in (done[c] or [])]   # grid order, whatever order the workers finished in
    with open(csv_path, "w") as fh:
        fh.write(",".join(cols) + "\n")
        for r in rows:
            fh.write(_csv_line([r[c] for c in cols]))
    return rows, sum(done[c] is None for c in case_ids)


def summarize_grid(rows, free):
    """Means as reported in Tables 7 / 8, plus median / max deviation and the share of runs stopped by tol (ours)."""
    a = lambda c: np.array([r[c] for r in rows], dtype=float)
    s = {"n_runs": len(rows), "converged_share": float(a("converged").mean())}
    for p in free:
        s[f"mean_absdev_{p}"] = float(a(f"absdev_{p}").mean())
        s[f"median_absdev_{p}"] = float(np.median(a(f"absdev_{p}")))
        s[f"max_absdev_{p}"] = float(a(f"absdev_{p}").max())
    for c in ("J", "misfit", "penalty", "MJ", "seconds", "nfev", "fe_quotes", "network_calls", "nit"):
        s[f"mean_{c}"] = float(a(c).mean())
    return s


def run_single(exp, cfg, predict, names, tau, m, csv_path, log=print):
    """Tables 10 / 11: each case once per DE seed. Also the 'ground' total squared error [Table 10 caption]:
    sum_i (sigma*_i - sigma_COS(Theta_dagger)_i)^2, with COS + Brent at the calibrated parameters."""
    free, mk = list(exp["free"]), cfg["market"]
    calib_iv = get_pricer(exp["calib_model"])
    cols = ["case", "seed"] + [f"cal_{p}" for p in free] + ["J", "misfit", "penalty", "MJ", "tse_ground",
                                                            "nfev", "fe_quotes", "network_calls", "nit", "converged", "seconds"]
    with open(csv_path, "w") as fh:
        fh.write(",".join(cols) + "\n")
    out = []
    for case in exp["cases"]:
        true = {"r": mk["r"], **case["true"]}
        sigma_star = market_quotes(true, tau, m, exp["market_model"], mk["N_cos"], mk["L_cos"])
        weights = quote_weights(m, case["atm_weight"])
        runs = []
        for seed in cfg["seeds"]["de"]:
            res = calibrate_one(predict, sigma_star, weights, free, exp["bounds"], {"r": mk["r"]}, tau, m, names,
                                exp["popsize"], exp["lam"], seed, cfg["de"])
            p = {"r": mk["r"], **res["theta"]}
            sigma_cal = np.array([calib_iv(m=mi, tau=ti, N=mk["N_cos"], L=mk["L_cos"], **p) for ti, mi in zip(tau, m)])
            res["tse_ground"] = float(np.sum((sigma_star - sigma_cal) ** 2))   # unweighted, as in Table 10
            res["sigma_cal"], res["seed"] = sigma_cal, seed
            runs.append(res)
            with open(csv_path, "a") as fh:
                fh.write(_csv_line([case["name"], seed] + [res["theta"][q] for q in free]
                                   + [res[c] for c in cols[2 + len(free):]]))
            log(f"  {case['name']}  seed {seed}: J {res['J']:.3e}  ground TSE {res['tse_ground']:.3e}  "
                f"FE {res['fe_quotes']:,}  {res['seconds']:.2f} s")
        out.append({"case": case, "sigma_star": sigma_star, "runs": runs})
    return out


def hessian_mse(net, theta_star, free, fixed, tau, m, input_names, sigma_star):
    """Table 9 [p.21]: Hessian of the MSE (no regularization) w.r.t. the free parameters at theta_star,
    by automatic differentiation through the frozen network [p.8: chain rule through Eq. (10)].
    Computed on a float64 copy of the network so the second derivatives are not float32 noise.
    Returns H (Nv, Nv) numpy and the MSE value."""
    import copy
    import torch
    net64 = copy.deepcopy(net).double().cpu()               # same weights, float64; the original stays untouched
    theta0 = np.array([[theta_star[p] for p in free]])
    base = torch.tensor(build_inputs(theta0, free, fixed, tau, m, input_names), dtype=torch.float64)
    idx = torch.tensor([input_names.index(p) for p in free])
    target = torch.tensor(sigma_star, dtype=torch.float64)

    def mse(theta):                                         # theta (Nv,) -> scalar MSE over the 35 quotes
        X = base.clone()
        X[:, idx] = theta.expand(len(base), -1)             # put theta into the free columns of every row
        return torch.mean((net64(X) - target) ** 2)

    th = torch.tensor(theta0[0], dtype=torch.float64)
    H = torch.autograd.functional.hessian(mse, th)
    return H.numpy(), float(mse(th))


# ============================ figures ============================
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e3e2de", "#fcfcfb"   # same chart style as network.py
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4")       # categorical slots 1-5 (validated)
MARKERS = ("o", "s", "^", "D", "v")                                     # second cue next to colour


def _style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK2)


def figure_grid(rows, exp, path):
    """Histogram of log10 |Theta_dagger - Theta*| per calibrated parameter; dashed line = paper mean."""
    free = list(exp["free"])
    fig, axes = plt.subplots(1, len(free), figsize=(3.2 * len(free), 3.4), facecolor=SURFACE)
    for ax, p in zip(np.atleast_1d(axes), free):
        _style(ax)
        dev = np.array([r[f"absdev_{p}"] for r in rows])
        ax.hist(np.log10(np.maximum(dev, 1e-12)), bins=30, color=SERIES[0], edgecolor=SURFACE, linewidth=0.5)
        if p in exp["paper"]["absdev"]:
            x = np.log10(exp["paper"]["absdev"][p])
            ax.axvline(x, color=INK2, linestyle="--", linewidth=1)
            ax.text(x, ax.get_ylim()[1] * 0.95, " paper mean", color=INK2, fontsize=8, va="top")
        ax.axvline(np.log10(dev.mean()), color=SERIES[1], linewidth=1.5)
        ax.text(np.log10(dev.mean()), ax.get_ylim()[1] * 0.80, " our mean", color=INK2, fontsize=8, va="top")
        ax.set_xlabel(f"log10 |{p} calibrated - {p} true|", color=INK, fontsize=9)
    np.atleast_1d(axes)[0].set_ylabel("number of calibrations", color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def figure_smiles(sigma_star, sigma_cal, tau, m, title, path):
    """Fig. 8 / Fig. 9 style: market IV (solid) and IV from COS at the calibrated parameters (dashed), per maturity."""
    taus = np.unique(tau)
    S, C = sigma_star.reshape(len(taus), -1), sigma_cal.reshape(len(taus), -1)
    ms = m.reshape(len(taus), -1)[0]
    fig, ax = plt.subplots(figsize=(7.5, 4.6), facecolor=SURFACE)
    _style(ax)
    for k, t in enumerate(taus):
        c = SERIES[k % len(SERIES)]
        ax.plot(ms, S[k], color=c, linewidth=2, marker=MARKERS[k % 5], markersize=5, label=f"tau = {t:g}")
        ax.plot(ms, C[k], color=c, linewidth=1.5, linestyle="--", marker=MARKERS[k % 5], markersize=5,
                markerfacecolor=SURFACE)
    # 5 lines often lie close together: identity comes from the legend + marker shape, not from end labels
    ax.set_xlabel("moneyness  m = S0/K", color=INK)
    ax.set_ylabel("implied volatility", color=INK)
    ax.set_title(title + "\nsolid = market (COS + Brent at true parameters), dashed = calibrated", color=INK,
                 fontsize=10, loc="left")
    ax.legend(frameon=False, labelcolor=INK2, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


# ============================ report ============================
def _header(info):
    de = info["cfg"]["de"]
    return [f"CALIBRATION REPORT (backward pass)   run {info['run_id']}",
            f"experiment           : {info['experiment']}   preset {info['preset']}",
            f"started / finished   : {info['start_iso']}  /  {info['end_iso']}   wall time {info['wall_s']:.1f} s",
            f"environment          : {info['env']}",
            f"network              : {info['model_path']}",
            f"network test metrics : {info['net_test']}",
            f"market grid          : tau {info['cfg']['market']['tau']} x m {info['cfg']['market']['m']} = "
            f"{info['n_quotes']} quotes, r = {info['cfg']['market']['r']}  [Figs. 8-9, p.13; Table 5 lists 5 x 7 the other way]",
            f"market quotes        : COS (N={info['cfg']['market']['N_cos']}, L={info['cfg']['market']['L_cos']}) + Brent [p.17-19]",
            f"DE (SciPy)           : {de['strategy']}, popsize multiplier {info['exp'].get('popsize', '-')}, mutation "
            f"{de['mutation']}, recombination {de['recombination']}, tol {de['tol']}  [Table 1]; atol {de['atol']}, "
            f"maxiter {de['maxiter']}, polish {de['polish']}, init {de['init']} (NOT IN PAPER)",
            f"                       vectorized=True, updating='deferred' (whole population per network call, Sect. 3.4.3)",
            f"objective            : Eq. (19), lambda_bar {info['exp'].get('lam', '-')}, norm {info['cfg']['norm']} (NOT IN PAPER)",
            f"DE seeds             : {info['cfg']['seeds']['de']} (paper: 5 seeds, values NOT IN PAPER)",
            "function evaluations : nfev = candidates evaluated (counted by us); FE = 35 x nfev = comparisons with "
            "quotes (our reading of p.20); network calls = SciPy res.nfev in vectorized mode",
            "differences to the paper's DE text: SciPy crossover is per coordinate (Eq. (15) is per candidate); "
            "stopping rule std(J) <= tol*|mean(J)| (paper: 'diversity', p.12)"] + \
           [f"WARNING              : {w}" for w in info["warnings"]] + [""]


def report_grid(info, summary, skipped):
    exp, free, P = info["exp"], list(info["exp"]["free"]), info["exp"]["paper"]
    L = _header(info) + [
        f"cases                : {info['n_cases']} of 3125 grid cases [Table 6] x {len(info['cfg']['seeds']['de'])} seeds "
        f"= {summary['n_runs']} calibrations; skipped (quote not invertible): {skipped}",
        f"fixed per case       : {', '.join(exp['from_case']) or 'none'} at the case's true value (our reading of p.19-20)"
        if exp["from_case"] else "fixed per case       : none (5 free parameters)",
        f"converged by tol     : {100 * summary['converged_share']:.1f} % of runs (rest stopped at maxiter)", "",
        f"RESULTS vs {P['table']}            ours (mean)     paper"]
    for p in free:
        L.append(f"  |{p:5s} dagger - true|      {summary[f'mean_absdev_{p}']:12.3e}   {P['absdev'].get(p, float('nan')):10.3e}"
                 f"     (median {summary[f'median_absdev_{p}']:.2e}, max {summary[f'max_absdev_{p}']:.2e})")
    L += [f"  J(Theta)                   {summary['mean_J']:12.3e}   {P['J']:10.3e}",
          f"    of which misfit          {summary['mean_misfit']:12.3e}",
          f"    of which penalty         {summary['mean_penalty']:12.3e}",
          f"  MJ = J/N                   {summary['mean_MJ']:12.3e}   {P['MJ']:10.3e}",
          f"  time per calibration (s)   {summary['mean_seconds']:12.3f}   {P['cpu_s']:10.2f} CPU / {P['gpu_s']:.2f} GPU",
          f"  function evaluations (FE)  {summary['mean_fe_quotes']:12.0f}   {P['fe']:10d}",
          f"  nfev (candidates)          {summary['mean_nfev']:12.0f}",
          f"  network calls              {summary['mean_network_calls']:12.0f}",
          f"  generations (nit)          {summary['mean_nit']:12.1f}", ""]
    return L


def report_single(info, results):
    exp, free = info["exp"], list(info["exp"]["free"])
    L = _header(info)
    for res in results:
        case, P = res["case"], res["case"]["paper"]
        L += [f"CASE {case['name']}  (ATM weight {case['atm_weight']:g})   true: "
              + ", ".join(f"{k}={v:g}" for k, v in case["true"].items()),
              f"  {'param':8s} {'true':>8s} {'paper':>8s} " + " ".join(f"{'seed ' + str(r['seed']):>9s}" for r in res["runs"])]
        for p in free:
            L.append(f"  {p:8s} {case['true'][p]:8.3f} {P.get(p, float('nan')):8.3f} "
                     + " ".join(f"{r['theta'][p]:9.3f}" for r in res["runs"]))
        L += [f"  {'J':8s} {'':8s} {'':8s} " + " ".join(f"{r['J']:9.2e}" for r in res["runs"]),
              f"  {'TSE grd':8s} {'':8s} {P['tse']:8.2e} " + " ".join(f"{r['tse_ground']:9.2e}" for r in res["runs"]),
              f"  {'FE':8s} {'':8s} {P['fe']:8d} " + " ".join(f"{r['fe_quotes']:9d}" for r in res["runs"]),
              f"  {'time s':8s} {'':8s} {P['gpu_s']:8.2f} " + " ".join(f"{r['seconds']:9.2f}" for r in res["runs"]),
              f"  (paper time is GPU; TSE grd = sum (sigma* - sigma_COS(calibrated))^2, Table 10 caption)", ""]
    return L


def report_hessian(info, H, mse_value):
    free, P = list(info["exp"]["free"]), info["exp"]["paper"]
    L = _header(info) + [f"Theta* (NOT IN PAPER, our choice: Table 6 grid centre): {info['exp']['theta_star']}",
                         f"MSE at Theta* (network vs COS quotes): {mse_value:.3e}", "",
                         "OURS (lower triangle, d^2 MSE / d a d b)        " + "  ".join(f"{p:>9s}" for p in free)]
    for i, p in enumerate(free):
        L.append(f"  {p:6s}" + "".join(f"{H[i, j]:11.3e}" for j in range(i + 1)))
    L += ["", f"PAPER {P['table']}"]
    for i, p in enumerate(free):
        L.append(f"  {p:6s}" + "".join(f"{v:11.3e}" for v in P["lower"][i]))
    k, v0, vb = free.index("kappa"), free.index("v0"), free.index("vbar")
    L += ["", f"ratio H[v0,v0]/H[kappa,kappa]  ours {H[v0, v0] / H[k, k]:.1f}   paper about {P['ratio_v0_kappa']}",
          f"ratio H[vbar,vbar]/H[kappa,kappa] ours {H[vb, vb] / H[k, k]:.1f}   paper about {P['ratio_vbar_kappa']}",
          "note: compare ratios and signs; the paper does not say whether its MSE is a mean or a sum", ""]
    return L


# ============================ main ============================
def run(cfg=CAL_CONFIG, experiment=None, preset=None, model_path=None, log=print):
    """One experiment end to end. Returns (run_dir, result object)."""
    experiment = experiment or cfg["experiment"]
    preset = preset or cfg["preset"]
    if experiment not in cfg["experiments"]:
        raise ValueError(f"unknown experiment '{experiment}', use one of {list(cfg['experiments'])}")
    exp, pr = cfg["experiments"][experiment], cfg["presets"][preset]
    stamp, start_iso = now_stamp()
    t_start = time.perf_counter()
    run_id = f"calibration_{experiment}_{stamp}"
    run_dir = os.path.join(cfg["results_dir"], run_id)        # one new folder per run: nothing is overwritten
    os.makedirs(run_dir, exist_ok=True)

    import network as NET
    net, names, ck, model_path = load_network(exp["network"], pr["network_preset"], model_path, cfg)
    predict = make_predictor(net)
    tau, m = market_grid(cfg)
    env, env_check = NET.environment_line()
    bounds_free = exp["bounds"] if "bounds" in exp else {p: (exp["theta_star"][p],) * 2 for p in exp["free"]}
    info = {"run_id": run_id, "experiment": experiment, "preset": preset, "start_iso": start_iso, "cfg": cfg,
            "exp": exp, "env": f"{env}  device {next(net.parameters()).device}  ({env_check})",
            "model_path": model_path, "n_quotes": len(tau),
            "net_test": json.loads(ck.get("meta_json", "{}")).get("test_metrics", "not stored"),
            "warnings": check_search_box(bounds_free, exp["free"], ck)}
    log(f"run {run_id}\n  network {model_path}\n  " + "\n  ".join(info["warnings"]))
    files = [os.path.join(run_dir, "report.txt")]

    if exp["kind"] == "grid":
        cases = heston_test_cases(cfg)
        case_ids = select_cases(cases, pr["n_cases"], cfg["seeds"]["cases"])
        info["n_cases"] = len(case_ids)
        csv_path = os.path.join(run_dir, "cases.csv")
        partial = (os.path.join(cfg["results_dir"], "checkpoints", f"grid_{experiment}_{preset}.jsonl")
                   if preset == "full" else None)
        rows, skipped = run_grid(exp, cfg, predict, names, case_ids, cases, tau, m, csv_path, log,
                                 model_path=model_path, partial_path=partial)
        summary = summarize_grid(rows, list(exp["free"]))
        with open(os.path.join(run_dir, "summary.csv"), "w") as fh:
            fh.write("quantity,value\n" + "".join(f"{k},{v:.10g}\n" for k, v in summary.items()))
        fig = os.path.join(run_dir, "abs_deviation_hist.png")
        figure_grid(rows, exp, fig)
        files += [csv_path, os.path.join(run_dir, "summary.csv"), fig]
        body, result = (lambda: report_grid(info, summary, skipped)), summary
    elif exp["kind"] == "single":
        csv_path = os.path.join(run_dir, "cases.csv")
        results = run_single(exp, cfg, predict, names, tau, m, csv_path, log)
        with open(os.path.join(run_dir, "quotes.csv"), "w") as fh:          # table view behind the figures
            fh.write("case,tau,m,sigma_market," + ",".join(f"sigma_cal_seed{s}" for s in cfg["seeds"]["de"]) + "\n")
            for res in results:
                for i in range(len(tau)):
                    fh.write(_csv_line([res["case"]["name"], float(tau[i]), float(m[i]), float(res["sigma_star"][i])]
                                       + [float(r["sigma_cal"][i]) for r in res["runs"]]))
        files += [csv_path, os.path.join(run_dir, "quotes.csv")]
        fs = cfg["seeds"]["figure_seed"]
        for res in results:
            run_fig = next((r for r in res["runs"] if r["seed"] == fs), res["runs"][0])
            fig = os.path.join(run_dir, f"smiles_{res['case']['name']}.png")
            figure_smiles(res["sigma_star"], run_fig["sigma_cal"], tau, m,
                          f"{experiment}, {res['case']['name']}, DE seed {run_fig['seed']}", fig)
            files.append(fig)
        body, result = (lambda: report_single(info, results)), results
    else:                                                    # hessian
        exp_t = exp["theta_star"]
        fixed = {"r": cfg["market"]["r"]}
        sigma_star = market_quotes({**fixed, **exp_t}, tau, m, exp["market_model"],
                                   cfg["market"]["N_cos"], cfg["market"]["L_cos"])
        H, mse_value = hessian_mse(net, exp_t, list(exp["free"]), fixed, tau, m, names, sigma_star)
        hpath = os.path.join(run_dir, "hessian.csv")
        np.savetxt(hpath, H, delimiter=",", fmt="%.6e", header=",".join(exp["free"]), comments="")
        files.append(hpath)
        body, result = (lambda: report_hessian(info, H, mse_value)), H

    _, info["end_iso"] = now_stamp()
    info["wall_s"] = time.perf_counter() - t_start
    text = "\n".join(body() + ["files:"] + [f"  {p}" for p in files]) + "\n"
    with open(os.path.join(run_dir, "report.txt"), "w") as fh:
        fh.write(text)
    log(text)
    return run_dir, result


if __name__ == "__main__":
    a = sys.argv[1:] + [None] * 3                           # python calibrate.py [experiment] [preset] [model.pt]
    run(CAL_CONFIG, a[0], a[1], a[2])