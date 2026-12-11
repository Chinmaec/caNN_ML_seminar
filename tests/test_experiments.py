"""test_experiments.py - checks for experiments.py: the independent price check behind Fig. 3, the objective
landscapes over the Table 6 search spaces, and the summary table. No PyTorch: the network is replaced by known
functions. Writes results/tests/test_experiments_<YYYY-MM-DD_HH-MM-SS>.txt with PASS / FAIL for every test.
Run: python tests/test_experiments.py
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import copy
import time
import tempfile
import traceback
import numpy as np
import experiments as E
from experiments import (EXP_CONFIG, heston_put_formula, fig3_data, fig3_check, landscape_axes, landscape_setup,
                         landscape_cos, landscape_network, landscape_stats, build_summary, write_summary)
from pricing import heston_put_cos, heston_iv, bs_put_price
from calibrate import CAL_CONFIG

HESTON_NAMES = ["r", "rho", "kappa", "vbar", "gamma", "v0", "tau", "m"]      # network input order [p.18]


def _small_cfg(n=5):
    """EXP_CONFIG copy with an n x n landscape grid and 5 strikes for Fig. 3 (test only)."""
    cfg = copy.deepcopy(EXP_CONFIG)
    cfg["landscapes"]["grid_points"] = n
    cfg["fig3"]["K"] = (40.0, 200.0, 5)
    return cfg


# ---- independent price check ----
def test_formula_equals_cos():
    """COS price equals the independent Heston formula to 1e-8 for three parameter sets and five moneyness values."""
    cases = [dict(tau=2.0, r=0.05, rho=-0.75, kappa=0.1, gamma=0.1, vbar=0.1, v0=0.05),    # p.14 reference
             dict(tau=0.5, r=0.03, rho=-0.5, kappa=0.75, gamma=0.4, vbar=0.25, v0=0.25),   # Table 6 centre
             dict(tau=2.0, r=0.03, rho=-0.3, kappa=1.0, gamma=0.7, vbar=0.1, v0=0.1)]      # Table 10 diffusion
    for p in cases:
        for m in (0.6, 0.85, 1.0, 1.15, 1.4):
            assert abs(heston_put_cos(m, **p) - heston_put_formula(m, **p)) < 1e-8, (p, m)


def test_formula_black_scholes_limit():
    """gamma -> 0, rho = 0, v0 = vbar = s^2: the variance stays constant, so Heston = Black-Scholes with vol s."""
    s = 0.2
    for m in (0.8, 1.0, 1.2):
        # rho = 0 is needed for a tight check: with rho != 0 the price still moves by order rho * gamma
        h = heston_put_formula(m, tau=1.0, r=0.03, rho=0.0, kappa=1.0, gamma=1e-3, vbar=s**2, v0=s**2)
        assert abs(h - bs_put_price(m, 1.0, 0.03, 1.0, s)) < 1e-7, m


def test_check_catches_low_N():
    """The check flags a non-converged COS price: gamma = 0.9 line of Fig. 3 at the default N = 1500."""
    p = dict(tau=2.0, r=0.05, rho=-0.75, kappa=0.1, gamma=0.9, vbar=0.1, v0=0.05)
    assert abs(heston_put_cos(100 / 120, N=1500, **p) - heston_put_formula(100 / 120, **p)) > 1e-7
    assert abs(heston_put_cos(100 / 120, N=4000, **p) - heston_put_formula(100 / 120, **p)) < 1e-9


def test_fig3_data_and_check():
    """Fig. 3 data: every line and strike priced, price check passes, gamma = 0.9 smile as in [Fig. 3]."""
    cfg = _small_cfg()
    rows = fig3_data(cfg)
    n_lines = len(cfg["fig3"]["gammas"]) + len(cfg["fig3"]["rhos"])
    assert len(rows) == n_lines * 5
    assert all(np.isfinite(r["iv_cos"]) for r in rows)
    chk = fig3_check(rows, cfg["fig3"]["tol_price"])
    assert chk["pass"] and chk["max_price_diff"] < 1e-7
    gamma_rows = [r for r in rows if r["panel"] == "gamma" and r["value"] == 0.9]
    k120 = next(r for r in gamma_rows if r["K"] == 120.0)                    # K grid 40, 80, 120, 160, 200
    assert abs(100 * k120["iv_cos"] - 9.7) < 0.2                             # Fig. 3 left: minimum about 10% at K = 120


# ---- landscapes ----
def test_landscape_axes_are_table6():
    """Landscape axes are 41-point grids over the Table 6 search spaces, here kappa and v0 [Table 6]."""
    xs, ys = landscape_axes(EXP_CONFIG["landscapes"]["plots"][0])
    assert len(xs) == len(ys) == 41
    assert (xs[0], xs[-1]) == (0.1, 2.0) and (ys[0], ys[-1]) == (0.05, 0.45)


def test_landscape_truth_is_minimum():
    """On a grid that contains the truth, the MSE there is about 0 and is the grid minimum."""
    cfg = _small_cfg(5)
    plot = {"name": "t", "x": "kappa", "y": "v0", "true": {"kappa": 1.0, "v0": 0.25}}
    cfg["landscapes"]["bounds"] = {**cfg["landscapes"]["bounds"], "kappa": (0.5, 1.5), "v0": (0.15, 0.35)}
    Z = landscape_cos(plot, cfg, log=lambda s: None)                         # 5 points: 0.5, 0.75, 1.0, ...
    st = landscape_stats(Z, plot, cfg)
    assert (st["argmin_x"], st["argmin_y"]) == (1.0, 0.25)
    assert st["min_log10_mse"] < -20                                         # exactly the market quotes


def test_landscape_network_path_matches_cos():
    """A 'network' that is the COS pricer must give the COS landscape: checks input columns and reshaping."""
    cfg = _small_cfg(3)
    plot = EXP_CONFIG["landscapes"]["plots"][2]                              # gamma vs kappa

    def cos_as_network(X):
        return np.array([heston_iv(**dict(zip(HESTON_NAMES, row))) for row in X])

    Z_net = landscape_network(plot, cos_as_network, HESTON_NAMES, cfg)
    Z_cos = landscape_cos(plot, cfg, log=lambda s: None)
    assert Z_net.shape == Z_cos.shape == (3, 3)
    assert np.allclose(Z_net, Z_cos, atol=1e-9)


def test_landscape_setup_uses_table6_centre_and_r():
    """landscape_setup returns the configured true parameters with r = 0.03 and 35 finite market quotes."""
    true, sigma_star, tau, m = landscape_setup(EXP_CONFIG["landscapes"]["plots"][1])
    assert true == {"r": 0.03, "rho": -0.5, "vbar": 0.2, "gamma": 0.4, "v0": 0.25, "kappa": 1.0}
    assert sigma_star.shape == (35,) and np.all(np.isfinite(sigma_star))


# ---- summary ----
def test_summary_reads_runs():
    """build_summary picks the run of the right preset and the LATEST network, and fills the paper tables."""
    with tempfile.TemporaryDirectory() as tmp:
        net_dir = os.path.join(tmp, "network_heston_demo_2026-01-01_00-00-00")
        os.makedirs(net_dir)
        with open(os.path.join(net_dir, "report.txt"), "w") as f:            # the two 'test' lines of network.py
            f.write("split MSE MAE MAPE R2\ntest 2.000e-06 1.000e-03 3.000e-03 0.9990000\n"
                    "paper\ntest 1.230e-07 2.400e-04 7.200e-04 0.9999903\n")
        with open(os.path.join(tmp, "network_heston_demo_LATEST.txt"), "w") as f:
            f.write(net_dir + "\n")
        for stamp, preset, val in (("2026-01-01_00-00-00", "demo", 0.5), ("2026-01-02_00-00-00", "full", 9.0)):
            d = os.path.join(tmp, f"calibration_heston3_{stamp}")
            os.makedirs(d)
            with open(os.path.join(d, "report.txt"), "w") as f:
                f.write(f"experiment           : heston3   preset {preset}\n")
            with open(os.path.join(d, "summary.csv"), "w") as f:
                f.write(f"quantity,value\nmean_absdev_rho,{val}\nmean_J,1e-6\n")
        d = os.path.join(tmp, "calibration_bates_2026-01-01_00-00-00")
        os.makedirs(d)
        with open(os.path.join(d, "report.txt"), "w") as f:
            f.write("experiment           : bates   preset demo\n")
        free = CAL_CONFIG["experiments"]["bates"]["free"]
        with open(os.path.join(d, "cases.csv"), "w") as f:
            f.write("case,seed," + ",".join(f"cal_{p}" for p in free) + ",tse_ground,fe_quotes,seconds\n")
            for seed in (0, 2):
                f.write(f"table11,{seed}," + ",".join([str(seed + 0.1)] * len(free)) + ",1e-6,1000,1.5\n")
        rows = build_summary("demo", tmp)
        get = lambda t, q: next(r for r in rows if r["table"].startswith(t) and r["quantity"] == q)
        assert get("Table 4 (heston", "MSE")["ours"] == 2e-6 and get("Table 4 (heston", "MSE")["paper"] == 1.23e-7
        assert get("Table 7", "mean abs. deviation rho")["ours"] == 0.5            # the demo run, not the newer full run
        assert get("Table 8", "J")["ours"] == "not run"
        assert get("Table 11", "lambdaJ")["ours"] == 2.1                     # seed 2 row [Table 11]
        csv_p, md_p = write_summary(rows, tmp, "demo")
        assert "| mean abs. deviation rho | 0.5 | 0.0244 |" in open(md_p).read()

# ---- runner with dated log ----
if __name__ == "__main__":
    import platform
    stamp, iso = E.now_stamp()
    out_dir = os.path.join(EXP_CONFIG["results_dir"], "tests")
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, f"test_experiments_{stamp}.txt")
    lines = [f"test_experiments.py   started {iso}", f"environment: {E.environment_line()}", ""]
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
    _, end_iso = E.now_stamp()
    lines += ["", f"finished {end_iso}   {len(tests) - n_fail}/{len(tests)} passed"]
    with open(log_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n{len(tests) - n_fail}/{len(tests)} passed.  log: {log_path}")
    raise SystemExit(1 if n_fail else 0)