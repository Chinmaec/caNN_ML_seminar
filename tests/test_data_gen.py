"""test_data_gen.py - tiny standalone checks for data_gen.py.   Run: python test_data_gen.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # project root: modules live there
import copy
import numpy as np
from data_gen import CONFIG, sample_parameters, split_indices, build_dataset, price_and_iv
from pricing import bs_put_price, heston_put_cos
from data_gen import get_ranges

R = CONFIG["ranges"]
LO = np.array([v[0] for v in R.values()])
HI = np.array([v[1] for v in R.values()])


def test_input_order_matches_paper():
    # paper p.18: network input order (r, rho, kappa, vbar, gamma, v0, tau, m)
    assert list(R) == ["r", "rho", "kappa", "vbar", "gamma", "v0", "tau", "m"]


def test_lhs_one_point_per_slice():
    n = 100
    X, _ = sample_parameters(n, R, seed=1)
    u = (X - LO) / (HI - LO)                           # back to [0,1)
    for j in range(8):                                 # each column: exactly one point in each slice [i/n, (i+1)/n)
        assert np.array_equal(np.sort(np.floor(u[:, j] * n).astype(int)), np.arange(n))


def test_inside_ranges_and_kappa_positive():
    X, names = sample_parameters(5000, R, seed=2)
    assert (X >= LO).all() and (X <= HI).all()
    assert X[:, names.index("kappa")].min() > 0.0


def test_reproducible():
    a, _ = sample_parameters(50, R, seed=7)
    b, _ = sample_parameters(50, R, seed=7)
    c, _ = sample_parameters(50, R, seed=8)
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_split_80_10_10_disjoint():
    tr, va, te = split_indices(1000, CONFIG["split"], seed=3)
    assert (len(tr), len(va), len(te)) == (800, 100, 100)
    assert len(set(tr) | set(va) | set(te)) == 1000    # disjoint and covering


def test_end_to_end_small():
    d = build_dataset(CONFIG, n=200, N=300, L=20.0)
    assert len(d["X"]) + d["n_iv_failed"] + d["n_cos_failed"] == 200
    assert d["n_iv_failed"] == 0 and d["n_cos_failed"] == 0
    m, tau, r = (d["X"][:, d["names"].index(k)] for k in ("m", "tau", "r"))
    back = bs_put_price(m, 1.0, r, tau, d["iv"])       # IV fed back into Black-Scholes must return the COS price
    assert np.abs(back - d["price"]).max() < 1e-9
    assert (d["iv"] > 0).all()


def test_demo_settings_close_to_paper_settings():
    X, names = sample_parameters(30, R, seed=5)
    _, iv_demo, _ = price_and_iv(X, names, N=300, L=20.0)
    _, iv_paper, _ = price_and_iv(X, names, N=1500, L=50.0)
    assert np.abs(iv_demo - iv_paper).max() < 1e-4     # data error far below the paper's test RMSE (~3.5e-4)


# ============================ model switch: heston / bates (Stage 0 item 0.2) ============================
RB = CONFIG["ranges_bates"]
LOB = np.array([v[0] for v in RB.values()])
HIB = np.array([v[1] for v in RB.values()])
JUMP_NAMES = ["lambdaJ", "muJ", "nuJ2"]


def test_default_model_is_heston():
    assert CONFIG["model"] == "heston"
    assert get_ranges(CONFIG, "heston") is CONFIG["ranges"] and get_ranges(CONFIG, "bates") is CONFIG["ranges_bates"]


def test_unknown_model_raises():
    for bad in ("hestons", "merton", ""):
        try:
            get_ranges(CONFIG, bad)
        except ValueError:
            continue
        raise AssertionError(f"model '{bad}' should have been rejected")


def test_bates_input_order_and_box():
    # 11 inputs: the 8 Heston inputs in paper order [p.18] first, then the 3 jump inputs (our choice, NOT IN PAPER)
    assert list(RB) == list(R) + JUMP_NAMES
    # Table 11 (p.24) search spaces used as training box (our choice); r, tau, m = Table 3 (p.18)
    table11 = {"rho": (-0.9, 0.0), "kappa": (0.1, 3.0), "vbar": (0.01, 0.5), "gamma": (0.01, 0.8), "v0": (0.01, 0.5),
               "lambdaJ": (0.0, 3.0), "muJ": (0.0, 0.4), "nuJ2": (0.0, 0.3)}
    for k, box in table11.items():
        assert RB[k] == box
    for k in ("r", "tau", "m"):
        assert RB[k] == R[k]


def test_bates_lhs_one_point_per_slice_and_inside_box():
    n = 100
    X, names = sample_parameters(n, RB, seed=1)
    assert X.shape == (n, 11) and names == list(RB)
    u = (X - LOB) / (HIB - LOB)
    for j in range(11):                                # same LHS property as in the Heston test, now in 11-D
        assert np.array_equal(np.sort(np.floor(u[:, j] * n).astype(int)), np.arange(n))
    assert (X >= LOB).all() and (X <= HIB).all()


def test_heston_through_switch_equals_old_direct_call():
    # the switch must not change Heston numbers: price_and_iv(model="heston") == the old positional call, bit for bit
    X, names = sample_parameters(25, R, seed=21)
    price, _, status = price_and_iv(X, names, N=300, L=20.0, model="heston")
    assert (status == 0).all()
    for i in range(len(X)):
        p = dict(zip(names, X[i]))
        old = heston_put_cos(p["m"], p["tau"], p["r"], p["rho"], p["kappa"], p["gamma"], p["vbar"], p["v0"], 300, 20.0)
        assert price[i] == old
    a = build_dataset(CONFIG, n=50, N=300, L=20.0)                       # default model
    b = build_dataset(CONFIG, n=50, N=300, L=20.0, model="heston")       # explicit
    assert np.array_equal(a["X"], b["X"]) and np.array_equal(a["iv"], b["iv"]) and a["names"] == list(R)


def test_bates_lambda0_equals_heston_through_switch():
    # Heston rows + (lambdaJ = 0, muJ, nuJ2 arbitrary) priced with model="bates" must give the Heston numbers
    X, names = sample_parameters(20, R, seed=22)
    jumps = np.column_stack([np.zeros(len(X)), np.full(len(X), 0.2), np.full(len(X), 0.1)])
    _, iv_h, _ = price_and_iv(X, names, N=300, L=20.0, model="heston")
    price_b, iv_b, st = price_and_iv(np.hstack([X, jumps]), names + JUMP_NAMES, N=300, L=20.0, model="bates")
    price_h, _, _ = price_and_iv(X, names, N=300, L=20.0, model="heston")
    assert (st == 0).all()
    assert np.abs(price_b - price_h).max() < 1e-13 and np.abs(iv_b - iv_h).max() < 1e-12


def test_bates_end_to_end_small():
    d = build_dataset(CONFIG, n=200, N=300, L=20.0, model="bates")
    assert d["model"] == "bates" and d["names"] == list(RB) and d["X"].shape[1] == 11
    assert len(d["X"]) + d["n_iv_failed"] + d["n_cos_failed"] == 200
    assert d["n_iv_failed"] == 0 and d["n_cos_failed"] == 0
    assert (d["X"] >= LOB).all() and (d["X"] <= HIB).all()
    m, tau, r = (d["X"][:, d["names"].index(k)] for k in ("m", "tau", "r"))
    back = bs_put_price(m, 1.0, r, tau, d["iv"])       # IV fed back into Black-Scholes must return the COS price
    assert np.abs(back - d["price"]).max() < 1e-9
    assert (d["iv"] > 0).all()
    lower = np.maximum(np.exp(-r * tau) - m, 0.0)      # no-arbitrage bounds for a put with K = 1
    assert (d["price"] > lower).all() and (d["price"] < np.exp(-r * tau)).all()


def test_bates_demo_settings_close_to_paper_settings():
    X, names = sample_parameters(30, RB, seed=5)
    _, iv_demo, _ = price_and_iv(X, names, N=300, L=20.0, model="bates")
    _, iv_paper, _ = price_and_iv(X, names, N=1500, L=50.0, model="bates")
    assert np.abs(iv_demo - iv_paper).max() < 1e-4     # same standard as the Heston test


def test_generate_writes_files_for_both_models():
    # smoke test of save_dataset / sanity_report / make_figure / file names, in a temp folder, tiny preset
    import os
    import tempfile
    from data_gen import generate
    with tempfile.TemporaryDirectory() as tmp:
        cfg = copy.deepcopy(CONFIG)
        cfg["data_dir"], cfg["results_dir"] = os.path.join(tmp, "data"), os.path.join(tmp, "results")
        cfg["presets"]["tiny"] = {"n_samples": 100, "N_cos": 300, "L_cos": 20.0}
        generate(cfg, "tiny", "heston")
        generate(cfg, "tiny", "bates")
        for f in ("data/heston_iv_tiny.npz", "data/heston_iv_tiny_preview.csv", "results/data_gen_tiny_report.txt",
                  "results/data_gen_tiny_iv_overview.png", "data/bates_iv_tiny.npz", "data/bates_iv_tiny_preview.csv",
                  "results/data_gen_bates_tiny_report.txt", "results/data_gen_bates_tiny_iv_overview.png"):
            assert os.path.getsize(os.path.join(tmp, f)) > 0, f
        # z = np.load(os.path.join(tmp, "data/bates_iv_tiny.npz"))
        # assert list(z["input_names"]) == list(RB) and z["X_train"].shape[1] == 11
        # assert z["X_train"].shape[0] + z["X_val"].shape[0] + z["X_test"].shape[0] == 100
        # assert np.load(os.path.join(tmp, "data/heston_iv_tiny.npz"))["X_train"].shape[1] == 8
        with np.load(os.path.join(tmp, "data/bates_iv_tiny.npz")) as z:       # 'with' closes the file -> Windows can delete tmp
            assert list(z["input_names"]) == list(RB) and z["X_train"].shape[1] == 11
            assert z["X_train"].shape[0] + z["X_val"].shape[0] + z["X_test"].shape[0] == 100
        with np.load(os.path.join(tmp, "data/heston_iv_tiny.npz")) as z:
            assert z["X_train"].shape[1] == 8


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)