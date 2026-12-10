"""test_pricing_bates.py - standalone checks for the Bates part of pricing.py (Stage 0 item 0.1).
Run:   python test_pricing_bates.py
The Heston functions are not tested here (your 19 pricing tests do that); we only check that
Bates reduces to them (tests 1-2) and that the new jump pieces are right (tests 3-8).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # project root: modules live there
from math import factorial
import numpy as np
from scipy.stats import qmc
from pricing import (bs_put_price, implied_vol_put, heston_cf, heston_put_cos, heston_iv, heston_cumulants,
                     bates_cf, bates_cumulants, bates_put_cos, bates_iv)

# Bates sampling box = Table 11 (p.24) for the 8 model parameters; r, tau, m from Table 3 (p.18). Our choice, see Step 1.
BOX = {
    "r": (0.0, 0.05), "rho": (-0.9, 0.0), "kappa": (0.1, 3.0), "vbar": (0.01, 0.5), "gamma": (0.01, 0.8),
    "v0": (0.01, 0.5), "tau": (0.05, 3.0), "m": (0.6, 1.4), "lambdaJ": (0.0, 3.0), "muJ": (0.0, 0.4), "nuJ2": (0.0, 0.3),
}
N_FAST, L_FAST = 300, 20.0        # demo COS settings (as in data_gen.py), used for the sweeps over many samples


def sample_box(n, seed):
    """n LHS points in BOX, returned as a list of dicts name -> float (keys match the pricing argument names)."""
    names = list(BOX)
    lo = np.array([BOX[k][0] for k in names])
    hi = np.array([BOX[k][1] for k in names])
    X = qmc.scale(qmc.LatinHypercube(d=len(names), rng=np.random.default_rng(seed)).random(n), lo, hi)
    return [dict(zip(names, row)) for row in X]


# a few hand-picked parameter sets, including corners of the box
HAND = [
    dict(m=1.0, tau=1.0, r=0.03, rho=-0.3, kappa=1.0, gamma=0.7, vbar=0.1, v0=0.1),     # Table 11 "true" diffusion part
    dict(m=0.6, tau=3.0, r=0.05, rho=-0.9, kappa=0.1, gamma=0.8, vbar=0.5, v0=0.5),     # extreme corner
    dict(m=1.4, tau=0.05, r=0.0, rho=0.0, kappa=3.0, gamma=0.01, vbar=0.01, v0=0.01),   # other extreme corner
    dict(m=0.85, tau=0.5, r=0.03, rho=-0.5, kappa=2.0, gamma=0.3, vbar=0.2, v0=0.15),
]
JUMPS = dict(lambdaJ=1.0, muJ=0.1, nuJ2=0.16)   # Table 11 "Bates" column [p.24]


def test_cf_lambda0_equals_heston():
    # lambdaJ = 0 must switch the jumps off whatever muJ, nuJ2 are; also at complex u (needed by COS and by test 3)
    u = np.concatenate([np.linspace(0.0, 80.0, 60), [-1j, 0.5 - 0.3j, 2.0 + 0.7j]])
    for p in HAND:
        q = {k: v for k, v in p.items() if k != "m"}
        h = heston_cf(u, **q)
        b = bates_cf(u, **q, lambdaJ=0.0, muJ=0.3, nuJ2=0.2)
        assert np.abs(h - b).max() < 1e-15


def test_put_and_iv_lambda0_equals_heston():
    for p in HAND + sample_box(30, seed=11):
        base = {k: p[k] for k in ("m", "tau", "r", "rho", "kappa", "gamma", "vbar", "v0")}
        ph = heston_put_cos(**base, N=N_FAST, L=L_FAST)
        pb = bates_put_cos(**base, lambdaJ=0.0, muJ=0.3, nuJ2=0.2, N=N_FAST, L=L_FAST)
        assert abs(ph - pb) < 1e-13
    base = HAND[0]
    assert abs(heston_iv(**base) - bates_iv(**base, lambdaJ=0.0, muJ=0.3, nuJ2=0.2)) < 1e-12   # paper-size N, L


def test_martingale_and_test_has_power():
    # E[S_T] = S0 e^{r tau}  <=>  phi(-i) = e^{r tau}. This is the only test that fails for a wrong compensator.
    for p in sample_box(200, seed=12):
        phi = bates_cf(-1j, p["r"], p["tau"], p["rho"], p["kappa"], p["gamma"], p["vbar"], p["v0"],
                       p["lambdaJ"], p["muJ"], p["nuJ2"])
        assert abs(phi - np.exp(p["r"] * p["tau"])) < 1e-10
    # power: with the Eq. (4) reading omega' = e^{muJ} - 1 the same quantity would be off by exp(lambda tau (e^{mu+nu/2} - e^{mu}))
    lam, tau, mu, nu = 1.0, 1.0, 0.1, 0.16
    wrong = np.exp(lam * tau * (np.exp(mu + nu / 2) - np.exp(mu)))
    assert abs(wrong - 1.0) > 5e-2                     # about 9.6 % here, so the 1e-10 check above would catch it


def merton_put(m, tau, r, v, lam, mu, nu2, nmax=80):
    """Merton (1976) jump-diffusion put, K=1, constant variance v. Conditional on n jumps the log price is normal:
    forward m e^{(r - lam omega) tau + n (mu + nu2/2)}, total variance v tau + n nu2; n ~ Poisson(lam tau)."""
    omega = np.exp(mu + 0.5 * nu2) - 1.0
    price = 0.0
    for n in range(nmax):
        weight = np.exp(-lam * tau) * (lam * tau) ** n / factorial(n)
        s_eff = m * np.exp(-lam * omega * tau + n * (mu + 0.5 * nu2))     # BS spot that gives the right forward at rate r
        price += weight * bs_put_price(s_eff, 1.0, r, tau, np.sqrt(v + n * nu2 / tau))
    return price


def test_vs_merton_closed_form():
    # gamma -> 0 and rho = 0 freeze the variance at v0 = vbar = v, so Bates -> Merton. Residual is O(gamma^2) (about 6e-9 at 1e-3).
    v = 0.09
    cases = [(1.0, 1.0, 0.03, 1.0, 0.1, 0.16), (0.8, 0.5, 0.05, 2.0, 0.2, 0.05), (1.3, 2.0, 0.0, 3.0, 0.4, 0.3),
             (1.0, 0.25, 0.02, 0.5, 0.0, 0.01)]
    for m, tau, r, lam, mu, nu2 in cases:
        pb = bates_put_cos(m, tau, r, 0.0, 1.5, 1e-3, v, v, lam, mu, nu2)
        assert abs(pb - merton_put(m, tau, r, v, lam, mu, nu2)) < 5e-8


def test_cumulants_closed_form_vs_derivatives():
    # c1, c2 are the first two derivatives of ln phi at 0; compare the closed forms with central differences of ln phi_B
    h = 1e-4
    for p in HAND + sample_box(20, seed=13):
        a = {k: p[k] for k in ("tau", "r", "rho", "kappa", "gamma", "vbar", "v0")}
        j = {k: p.get(k, JUMPS[k]) for k in ("lambdaJ", "muJ", "nuJ2")}
        c1, c2 = bates_cumulants(**a, **j)
        lp = np.log(bates_cf(np.array([h, -h]), a["r"], a["tau"], a["rho"], a["kappa"], a["gamma"], a["vbar"],
                             a["v0"], j["lambdaJ"], j["muJ"], j["nuJ2"]))
        c1_fd = np.imag(lp[0] - lp[1]) / (2 * h)                  # c1 = (ln phi)'(0) / i
        assert abs(c1 - c1_fd) < 1e-6
        _, c2_heston = heston_cumulants(**a)
        c2_closed = c2_heston + j["lambdaJ"] * a["tau"] * (j["muJ"] ** 2 + j["nuJ2"])   # jump part: lambda tau E[J^2]
        assert abs(c2 - c2_closed) < 1e-5 * max(1.0, c2_closed)
        assert c2 > 0.0


def test_no_arbitrage_bounds():
    # max(e^{-r tau} - m, 0) < put < e^{-r tau}   (K = 1),  for 300 random points of the whole Bates box
    for p in sample_box(300, seed=14):
        price = bates_put_cos(**p, N=N_FAST, L=L_FAST)
        lower = max(np.exp(-p["r"] * p["tau"]) - p["m"], 0.0)
        upper = np.exp(-p["r"] * p["tau"])
        assert lower < price < upper


def test_put_decreasing_and_convex_in_m():
    # for fixed other parameters the put is decreasing in S0 with slope in (-1, 0) and convex (Breeden-Litzenberger)
    m_grid = np.linspace(0.6, 1.4, 81)
    for p in [dict(HAND[0], **JUMPS), dict(HAND[1], **JUMPS), dict(HAND[3], lambdaJ=3.0, muJ=0.4, nuJ2=0.3)]:
        base = {k: v for k, v in p.items() if k != "m"}
        prices = np.array([bates_put_cos(m, **base) for m in m_grid])      # paper-size N, L
        slope = np.diff(prices) / np.diff(m_grid)
        assert (slope > -1.0).all() and (slope < 1e-9).all()
        assert (np.diff(slope) > -1e-7).all()


def test_iv_round_trip():
    # BS(IV(price)) must return the COS price, and no sample may fail inversion
    for p in sample_box(200, seed=15):
        price = bates_put_cos(**p, N=N_FAST, L=L_FAST)
        iv = implied_vol_put(price, p["m"], 1.0, p["r"], p["tau"])
        assert np.isfinite(iv) and iv > 0.0
        assert abs(bs_put_price(p["m"], 1.0, p["r"], p["tau"], iv) - price) < 1e-10
    p = dict(HAND[0], **JUMPS)                                              # bates_iv is the same chain
    assert abs(bates_iv(**p) - implied_vol_put(bates_put_cos(**p), p["m"], 1.0, p["r"], p["tau"])) < 1e-14


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)