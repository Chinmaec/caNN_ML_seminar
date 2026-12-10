"""test_calibrate.py - standalone checks for calibrate.py.   Run: python test_calibrate.py

Every run writes  results/tests/test_calibrate_<YYYY-MM-DD_HH-MM-SS>.txt  with date, time, library versions and
PASS / FAIL (+ error) for every test. Tests 1-12 need only NumPy/SciPy; the last two need PyTorch + network.py.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # project root: modules live there
import copy
import time
import platform
import tempfile
import traceback
import numpy as np
import scipy
import calibrate as C
from calibrate import (CAL_CONFIG, market_grid, market_quotes, quote_weights, heston_test_cases, select_cases,
                       build_inputs, objective_parts, calibrate_one)
from pricing import heston_iv

HESTON_NAMES = ["r", "rho", "kappa", "vbar", "gamma", "v0", "tau", "m"]      # network input order [p.18]
BATES_NAMES = HESTON_NAMES + ["lambdaJ", "muJ", "nuJ2"]                     # our order (network.py)


def toy_predict(X):
    """A smooth KNOWN function of the 8 Heston inputs (not a pricer): every free parameter changes the smile
    differently, so the true parameters are the unique minimum of J. Used to test DE without a network."""
    r, rho, kappa, vbar, gamma, v0, tau, m = X.T
    x = m - 1.0
    return 0.1 + 0.4 * vbar + 0.3 * rho * x + 5.0 * gamma * x**2 + 0.2 * v0 / (1 + tau) + 0.05 * kappa * tau


def _fast_cfg():
    cfg = copy.deepcopy(CAL_CONFIG)
    cfg["market"]["N_cos"], cfg["market"]["L_cos"] = 300, 20.0   # test only: faster COS (data_gen demo setting)
    return cfg


# ---------------------------------------------------------------- market grid and test design
def test_market_grid_35_points():
    tau, m = market_grid()
    assert tau.shape == m.shape == (35,)                               # 7 x 5 = 35 quotes [p.13, p.19]
    assert sorted(set(np.round(m, 10))) == [0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15]   # Figs. 8-9
    assert sorted(set(tau)) == [0.5, 0.8, 1.0, 1.5, 2.0]
    assert np.all(tau.reshape(5, 7) == tau.reshape(5, 7)[:, :1])      # one maturity per row (smile layout)


def test_heston_test_cases_table6():
    cases = heston_test_cases()
    assert len(cases) == 3125                                         # 5^5 [p.19]
    g = CAL_CONFIG["heston_grid"]
    for p in ("rho", "vbar", "gamma", "v0", "kappa"):
        vals = sorted(set(round(c[p], 12) for c in cases))
        assert np.allclose(vals, np.linspace(*g[p], 5))               # 5 equally spaced points [Table 6]
        lo, hi = C.TABLE6_SEARCH[p]
        assert all(lo < c[p] < hi for c in cases)                     # truth strictly inside the search space
    assert all(c["r"] == 0.03 for c in cases)


def test_select_cases():
    cases = list(range(3125))
    a, b = select_cases(cases, 100, 7), select_cases(cases, 100, 7)
    assert a == b and len(set(a)) == 100 and a == sorted(a)            # reproducible, distinct, in grid order
    assert select_cases(cases, None, 7) == list(range(3125))           # full preset = everything


# ---------------------------------------------------------------- objective Eq. (19)
def test_build_inputs_columns_by_name():
    tau, m = market_grid()
    pop = np.array([[-0.5, 0.25, 0.4], [-0.3, 0.15, 0.6]])            # 2 candidates of (rho, vbar, gamma)
    X = build_inputs(pop, ["rho", "vbar", "gamma"], {"r": 0.03, "kappa": 0.75, "v0": 0.2}, tau, m, HESTON_NAMES)
    assert X.shape == (70, 8)
    X = X.reshape(2, 35, 8)
    assert np.all(X[1, :, 1] == -0.3) and np.all(X[1, :, 3] == 0.15) and np.all(X[1, :, 4] == 0.6)
    assert np.all(X[:, :, 0] == 0.03) and np.all(X[:, :, 2] == 0.75) and np.all(X[:, :, 5] == 0.2)
    assert np.all(X[0, :, 6] == tau) and np.all(X[0, :, 7] == m)


def test_quote_weights_atm():
    tau, m = market_grid()
    w = quote_weights(m, 5000.0)                                       # Fig. 8(c): omega_ATM = 5000
    assert (w == 5000.0).sum() == 5 and np.all(m[w == 5000.0] == 1.0)  # one ATM quote per maturity
    assert np.all(quote_weights(m, 1.0) == 1.0)


def test_objective_zero_at_truth_and_penalty_is_l1():
    tau, m = market_grid()
    free, fixed = ["rho", "vbar", "gamma"], {"r": 0.03, "kappa": 0.75, "v0": 0.2}
    truth = np.array([[-0.5, 0.25, 0.4]])
    sigma_star = toy_predict(build_inputs(truth, free, fixed, tau, m, HESTON_NAMES))
    w = np.ones(35)
    J, mis, pen = objective_parts(truth, toy_predict, sigma_star, w, 0.0, free, fixed, tau, m, HESTON_NAMES)
    assert J[0] == 0.0 and mis[0] == 0.0
    J, mis, pen = objective_parts(truth, toy_predict, sigma_star, w, 1e-6, free, fixed, tau, m, HESTON_NAMES)
    assert np.isclose(pen[0], 1e-6 * (0.5 + 0.25 + 0.4)) and np.isclose(J[0], pen[0])   # L1 norm (our choice)
    off = truth + np.array([[0.0, 0.01, 0.0]])                         # vbar + 0.01 -> every IV + 0.004
    J, _, _ = objective_parts(off, toy_predict, sigma_star, w, 0.0, free, fixed, tau, m, HESTON_NAMES)
    assert np.isclose(J[0], 35 * 0.004**2)                             # sum of 35 squared errors


# ---------------------------------------------------------------- DE (SciPy) behaviour
def _toy_calibration(free, truth, popsize, seed, maxiter=1000):
    tau, m = market_grid()
    fixed = {"r": 0.03, "kappa": 0.75, "v0": 0.2}
    for p in free:
        fixed.pop(p, None)
    sigma_star = toy_predict(build_inputs(np.array([truth]), free, fixed, tau, m, HESTON_NAMES))
    de = dict(CAL_CONFIG["de"], maxiter=maxiter)
    return calibrate_one(toy_predict, sigma_star, np.ones(35), free, C.TABLE6_SEARCH, fixed, tau, m,
                         HESTON_NAMES, popsize, 0.0, seed, de)


def test_de_recovers_known_parameters_toy():
    res = _toy_calibration(["rho", "vbar", "gamma"], [-0.5, 0.25, 0.4], 15, seed=0)
    assert res["converged"]                                            # stopped by tol, not by maxiter
    for p, v in zip(["rho", "vbar", "gamma"], [-0.5, 0.25, 0.4]):
        assert abs(res["theta"][p] - v) < 1e-2, (p, res["theta"][p])


def test_population_size_and_function_evaluation_count():
    r3 = _toy_calibration(["rho", "vbar", "gamma"], [-0.5, 0.25, 0.4], 15, seed=1)
    assert r3["first_S"] == 45                                         # 15 x 3 [p.20]: SciPy popsize is a multiplier
    assert r3["nfev"] == 45 * (r3["nit"] + 1)                          # initial population + one per generation
    assert r3["network_calls"] == r3["nit"] + 1                        # vectorized SciPy counts CALLS, not candidates
    assert r3["fe_quotes"] == 35 * r3["nfev"]                          # paper FE (our reading of p.20)
    r5 = _toy_calibration(["rho", "kappa", "vbar", "gamma", "v0"], [-0.5, 0.75, 0.25, 0.4, 0.2], 10, seed=1, maxiter=3)
    assert r5["first_S"] == 50                                         # 10 x 5 [p.20, Table 1]


def test_same_seed_same_result():
    a = _toy_calibration(["rho", "vbar", "gamma"], [-0.5, 0.25, 0.4], 15, seed=3, maxiter=20)
    b = _toy_calibration(["rho", "vbar", "gamma"], [-0.5, 0.25, 0.4], 15, seed=3, maxiter=20)
    c = _toy_calibration(["rho", "vbar", "gamma"], [-0.5, 0.25, 0.4], 15, seed=4, maxiter=20)
    assert a["theta"] == b["theta"] and a["nfev"] == b["nfev"]          # reproducible
    assert a["theta"] != c["theta"]                                    # the seed matters (5 seeds, p.19-20)


# ---------------------------------------------------------------- market quotes and config
def test_market_quotes_match_pricing():
    cfg = _fast_cfg()
    tau, m = market_grid(cfg)
    p = {"r": 0.03, "rho": -0.5, "kappa": 0.75, "vbar": 0.25, "gamma": 0.4, "v0": 0.25}   # Table 6 centre
    q = market_quotes(p, tau, m, "heston", 300, 20.0)
    assert q.shape == (35,) and np.all(np.isfinite(q))
    assert np.isclose(q[3], heston_iv(m=m[3], tau=tau[3], N=300, L=20.0, **p))
    assert np.all((0.2 < q) & (q < 0.6))                               # near Table 5's (0.2, 0.5) region


def test_bates_quotes_lambda0_equal_heston():
    tau, m = market_grid()
    p = {"r": 0.03, "rho": -0.3, "kappa": 1.0, "vbar": 0.1, "gamma": 0.7, "v0": 0.1}
    qh = market_quotes(p, tau, m, "heston", 300, 20.0)
    qb = market_quotes({**p, "lambdaJ": 0.0, "muJ": 0.1, "nuJ2": 0.01}, tau, m, "bates", 300, 20.0)
    assert np.allclose(qh, qb, atol=1e-10)                             # no jumps -> Bates = Heston


def test_config_matches_paper():
    E = CAL_CONFIG["experiments"]
    assert E["heston3"]["popsize"] * len(E["heston3"]["free"]) == 45 and E["heston3"]["lam"] == 0.0
    assert E["heston5"]["popsize"] * len(E["heston5"]["free"]) == 50 and E["heston5"]["lam"] == 1e-6
    assert E["bates"]["popsize"] * len(E["bates"]["free"]) == 80 and E["bates"]["lam"] == 1e-6
    assert [c["atm_weight"] for c in E["bates_on_heston"]["cases"]] == [1.0, 1.0, 5000.0]
    assert all(c["true"]["nuJ2"] == 0.01 for c in E["bates_on_heston"]["cases"])   # 0.1^2, Table 10
    assert E["bates"]["cases"][0]["true"]["nuJ2"] == 0.160                          # Table 11
    de = CAL_CONFIG["de"]
    assert (de["strategy"], de["mutation"], de["recombination"], de["tol"]) == ("best1bin", (0.5, 1.0), 0.7, 0.01)


# ---------------------------------------------------------------- PyTorch parts (need network.py)
# def test_hessian_autograd_matches_finite_differences():
#     import torch
#     import network as N
#     N.set_seeds(0)
#     net = N.freeze(N.build_network("heston"))                          # untrained is fine: we test the derivative
#     tau, m = market_grid()
#     free, fixed = ["rho", "kappa", "gamma", "vbar", "v0"], {"r": 0.03}
#     theta = {"rho": -0.5, "kappa": 0.75, "gamma": 0.4, "vbar": 0.25, "v0": 0.25}
#     sigma_star = np.full(35, 0.3)
#     H, _ = C.hessian_mse(net, theta, free, fixed, tau, m, HESTON_NAMES, sigma_star)
#     assert H.shape == (5, 5) and np.allclose(H, H.T, atol=1e-12)        # a Hessian is symmetric
#     net64 = copy.deepcopy(net).double()

#     def mse(v):                                                         # same objective, plain forward passes
#         X = build_inputs(np.array([v]), free, fixed, tau, m, HESTON_NAMES)
#         with torch.no_grad():
#             return float(torch.mean((net64(torch.tensor(X)) - torch.tensor(sigma_star)) ** 2))

#     v0, h = np.array([theta[p] for p in free]), 1e-4
#     Hfd = np.zeros((5, 5))
#     for i in range(5):
#         for j in range(5):
#             ei, ej = np.eye(5)[i] * h, np.eye(5)[j] * h
#             Hfd[i, j] = (mse(v0 + ei + ej) - mse(v0 + ei - ej) - mse(v0 - ei + ej) + mse(v0 - ei - ej)) / (4 * h * h)
#     assert np.allclose(H, Hfd, atol=1e-4 * np.abs(H).max()), (H, Hfd)

def test_hessian_autograd_matches_finite_differences():
    """hessian_mse (autograd) checked in two ways.
    (a) Real ReLU network: ReLU has kinks, its second derivative is 0 almost everywhere, so the Hessian of the MSE
        is only the Gauss-Newton part (2/N) J^T J: symmetric and positive semi-definite.
    (b) Finite differences are only valid on a smooth function (a step across a ReLU kink measures a jump in the
        gradient, not a curvature). Test only: the ReLUs of a copy are replaced by tanh, then autograd vs FD."""
    import torch
    import torch.nn as nn
    import network as N
    N.set_seeds(0)
    net = N.freeze(N.build_network("heston"))                          # untrained is fine: we test the derivative
    tau, m = market_grid()
    free, fixed = ["rho", "kappa", "gamma", "vbar", "v0"], {"r": 0.03}
    theta = {"rho": -0.5, "kappa": 0.75, "gamma": 0.4, "vbar": 0.25, "v0": 0.25}
    sigma_star = np.full(35, 0.3)

    # (a) real ReLU network: symmetric and positive semi-definite
    H, _ = C.hessian_mse(net, theta, free, fixed, tau, m, HESTON_NAMES, sigma_star)
    assert H.shape == (5, 5) and np.allclose(H, H.T, atol=1e-12)        # a Hessian is symmetric
    assert np.linalg.eigvalsh(H).min() > -1e-10 * np.abs(H).max()      # PSD up to round-off

    # (b) smooth copy (tanh instead of ReLU): autograd Hessian == finite-difference Hessian
    smooth = copy.deepcopy(net)
    for i, layer in enumerate(smooth.mlp):
        if isinstance(layer, nn.ReLU):
            smooth.mlp[i] = nn.Tanh()                                   # test only, the real network keeps ReLU
    H, _ = C.hessian_mse(smooth, theta, free, fixed, tau, m, HESTON_NAMES, sigma_star)
    net64 = copy.deepcopy(smooth).double()

    def mse(v):                                                         # same objective, plain forward passes
        X = build_inputs(np.array([v]), free, fixed, tau, m, HESTON_NAMES)
        with torch.no_grad():
            return float(torch.mean((net64(torch.tensor(X)) - torch.tensor(sigma_star)) ** 2))

    v0, h = np.array([theta[p] for p in free]), 1e-4
    Hfd = np.zeros((5, 5))
    for i in range(5):
        for j in range(5):
            ei, ej = np.eye(5)[i] * h, np.eye(5)[j] * h
            Hfd[i, j] = (mse(v0 + ei + ej) - mse(v0 + ei - ej) - mse(v0 - ei + ej) + mse(v0 - ei - ej)) / (4 * h * h)
    assert np.allclose(H, Hfd, atol=1e-4 * np.abs(H).max()), (H, Hfd)
    
def test_end_to_end_all_experiments_tiny():
    import network as N
    from data_gen import CONFIG as DCFG, generate
    with tempfile.TemporaryDirectory() as tmp:
        dcfg = copy.deepcopy(DCFG)
        dcfg["data_dir"], dcfg["results_dir"] = os.path.join(tmp, "data"), os.path.join(tmp, "results")
        dcfg["presets"]["tiny"] = {"n_samples": 100, "N_cos": 300, "L_cos": 20.0}
        ncfg = copy.deepcopy(N.NET_CONFIG)
        ncfg["results_dir"] = os.path.join(tmp, "results")
        ncfg["presets"]["tiny"] = {"epochs": 3, "lr_halve_every": 2, "data_preset": "tiny"}
        for model in ("heston", "bates"):
            generate(dcfg, "tiny", model)
            N.run(ncfg, "tiny", model, os.path.join(tmp, "data", f"{model}_iv_tiny.npz"))
        cfg = _fast_cfg()
        cfg["results_dir"] = os.path.join(tmp, "results")
        cfg["presets"]["tiny"] = {"n_cases": 2, "network_preset": "tiny"}
        cfg["de"]["maxiter"], cfg["seeds"]["de"] = 3, (0,)              # test only: 3 generations, 1 seed
        expected = {"heston3": ["cases.csv", "summary.csv", "abs_deviation_hist.png"],
                    "heston5": ["cases.csv", "summary.csv", "abs_deviation_hist.png"],
                    "hessian": ["hessian.csv"],
                    "bates_on_heston": ["cases.csv", "quotes.csv", "smiles_rare_jump.png", "smiles_weighting_atm.png"],
                    "bates": ["cases.csv", "quotes.csv", "smiles_table11.png"]}
        for exp, files in expected.items():
            run_dir, _ = C.run(cfg, exp, "tiny", log=lambda s: None)
            assert os.path.basename(run_dir).startswith(f"calibration_{exp}_20")   # dated folder
            for f in ["report.txt"] + files:
                assert os.path.getsize(os.path.join(run_dir, f)) > 0, (exp, f)
        n_rows = len(open(os.path.join(cfg["results_dir"], [d for d in os.listdir(cfg["results_dir"])
                                                            if d.startswith("calibration_heston3")][0],
                                       "cases.csv")).read().strip().splitlines())
        assert n_rows == 1 + 2                                          # header + 2 cases x 1 seed


# ---------------------------------------------------------------- runner with dated log
if __name__ == "__main__":
    stamp, iso = C.now_stamp()
    try:
        import torch
        tv = torch.__version__
    except ImportError:
        tv = "not installed"
    env = (f"python {platform.python_version()} | numpy {np.__version__} | scipy {scipy.__version__} | torch {tv}")
    out_dir = os.path.join(CAL_CONFIG["results_dir"], "tests")
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, f"test_calibrate_{stamp}.txt")
    lines = [f"test_calibrate.py   started {iso}", f"environment: {env}", ""]
    tests = [(k, f) for k, f in list(globals().items()) if k.startswith("test_") and callable(f)]
    n_fail = 0
    for name, fn in tests:
        t0 = time.perf_counter()
        try:
            fn()
            res = "PASS"
        except Exception:
            res = "FAIL\n" + traceback.format_exc()
            n_fail += 1
        line = f"{res.splitlines()[0]:4s}  {name}  ({time.perf_counter() - t0:.1f} s)" + \
               ("\n" + "\n".join(res.splitlines()[1:]) if res != "PASS" else "")
        print(line)
        lines.append(line)
    _, end_iso = C.now_stamp()
    lines += ["", f"finished {end_iso}   {len(tests) - n_fail}/{len(tests)} passed"]
    with open(log_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n{len(tests) - n_fail}/{len(tests)} passed.  log: {log_path}")
    raise SystemExit(1 if n_fail else 0)