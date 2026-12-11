"""pricing.py - the "true" solver: COS prices of European puts under Heston and Bates [Appendix, Eq. (23)-(24),
p.26] and Black-Scholes implied volatility by Brent's method [p.5, p.18]. Prices are per unit strike (K = 1)."""
import numpy as np
from scipy.special import ndtr
from scipy.optimize import brentq

L_COS = 50.0        # truncation width, paper [p.17]
N_COS = 1500        # number of cosine terms, paper [p.17]
L_STEP = 10.0       # how much L grows until a < 0 < b [p.17-18]
SIGMA_LO = 1e-6     # implied-vol search bracket
SIGMA_HI = 5.0      # implied-vol search bracket
H_FD = 1e-3         # finite-difference step for the cumulant c2


# ---- Black-Scholes and implied volatility ----
def bs_put_price(S0, K, r, tau, sigma):
    """Black-Scholes European put price. Inputs may be numpy arrays (broadcast)."""
    sqrt_tau = np.sqrt(tau)
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * tau) / (sigma * sqrt_tau)
    d2 = d1 - sigma * sqrt_tau
    P = K * np.exp(-r * tau) * ndtr(-d2) - S0 * ndtr(-d1)
    return P


def implied_vol_put(price, S0, K, r, tau, sigma_lo=1e-6, sigma_hi=5.0, xtol=1e-12):
    """Implied vol of a European put by Brent [p.5, p.18]. np.nan if the price breaks the no-arbitrage
    bounds or no root is bracketed."""
    lower = max(K * np.exp(-r * tau) - S0, 0.0)        # price as sigma -> 0
    upper = K * np.exp(-r * tau)                       # price as sigma -> infinity
    if not (lower < price < upper):
        return np.nan
    f = lambda s: bs_put_price(S0, K, r, tau, s) - price
    try:
        return brentq(f, sigma_lo, sigma_hi, xtol=xtol)
    except ValueError:                                 # same sign at both ends: price too close to a bound
        return np.nan


# ---- Heston ----
def heston_cf(u, r, tau, rho, kappa, gamma, vbar, v0):
    """Characteristic function of ln(S_T/S0) under Heston, in the stable form g = (b-d)/(b+d)."""
    u = np.asarray(u, dtype=complex)
    b = kappa - rho * gamma * 1j * u
    d = np.sqrt(b**2 + gamma**2 * (1j * u + u**2))
    g = (b - d) / (b + d)
    e = np.exp(-d * tau)
    C = r * 1j * u * tau + kappa * vbar / gamma**2 * ((b - d) * tau - 2.0 * np.log((1 - g * e) / (1 - g)))
    D = (b - d) / gamma**2 * (1 - e) / (1 - g * e)
    return np.exp(C + D * v0)


def cos_put_coefficients(a, b, N):
    """Cosine coefficients H_k of the put payoff max(1 - e^y, 0) on [a, b], Eq. (24) p.26. Needs a < 0 < b.
    Closed form from Fang & Oosterlee (ref [10]): the payoff is zero for y > 0, so integrate on [a, 0]."""
    k = np.arange(N)
    w = k * np.pi / (b - a)
    chi = (np.cos(w * a) - np.exp(a) - w * np.sin(w * a)) / (1.0 + w**2)   # int_a^0 e^y cos(w (y - a)) dy
    psi = np.empty(N)                                                       # int_a^0 cos(w (y - a)) dy
    psi[0] = -a
    psi[1:] = -np.sin(w[1:] * a) / w[1:]
    return 2.0 / (b - a) * (psi - chi)


def heston_cumulants(tau, r, rho, kappa, gamma, vbar, v0, h=H_FD):
    """Mean c1 and variance c2 of ln(S_T/S0), used to size [a, b] [p.26]. c1 in closed form
    (Fang & Oosterlee, ref [10]), c2 = -(ln phi)''(0) by central finite difference."""
    c1 = r * tau + (1 - np.exp(-kappa * tau)) * (vbar - v0) / (2 * kappa) - 0.5 * vbar * tau
    lp = np.log(heston_cf(np.array([h, -h]), r, tau, rho, kappa, gamma, vbar, v0))
    c2 = -np.real(lp[0] + lp[1]) / h**2
    return c1, c2


def cos_truncation_range(x, tau, r, rho, kappa, gamma, vbar, v0, L=L_COS):
    """[a, b] = x + c1 -/+ L sqrt(c2), with L enlarged until a < 0 < b [p.17-18, p.26]."""
    c1, c2 = heston_cumulants(tau, r, rho, kappa, gamma, vbar, v0)
    for _ in range(100):
        a = x + c1 - L * np.sqrt(c2)
        b = x + c1 + L * np.sqrt(c2)
        if a < 0.0 < b:
            return a, b
        L += L_STEP
    raise ValueError("could not find a<0<b")


def heston_put_cos(m, tau, r, rho, kappa, gamma, vbar, v0, N=N_COS, L=L_COS):
    """Heston put price per unit strike, moneyness m = S0/K, COS method Eq. (23) p.26."""
    x = np.log(m)
    a, b = cos_truncation_range(x, tau, r, rho, kappa, gamma, vbar, v0, L)
    k = np.arange(N)
    w = k * np.pi / (b - a)
    f_hat = np.exp(1j * w * x) * heston_cf(w, r, tau, rho, kappa, gamma, vbar, v0)
    terms = np.real(f_hat * np.exp(-1j * w * a)) * cos_put_coefficients(a, b, N)
    terms[0] *= 0.5                                    # first term of the COS sum is halved
    return np.exp(-r * tau) * terms.sum()


def heston_iv(m, tau, r, rho, kappa, gamma, vbar, v0, N=N_COS, L=L_COS):
    """Implied vol of the Heston put (K = 1, S0 = m). np.nan if the price cannot be inverted."""
    price = heston_put_cos(m, tau, r, rho, kappa, gamma, vbar, v0, N, L)
    return implied_vol_put(price, m, 1.0, r, tau)


# ---- Bates: Heston + lognormal jumps, Eq. (3a)-(3c) p.4 ----
# J ~ N(muJ, nuJ2), nuJ2 = variance of the log-jump. The compensator follows Eq. (3a):
# omega = E[e^J - 1] = exp(muJ + nuJ2/2) - 1 (Eq. (4) writes exp(muJ) - 1; not used, see report).

def bates_jump_compensator(muJ, nuJ2):
    """omega = E[e^J - 1] for J ~ N(muJ, nuJ2), the drift correction in Eq. (3a)."""
    return np.exp(muJ + 0.5 * nuJ2) - 1.0


def bates_cf(u, r, tau, rho, kappa, gamma, vbar, v0, lambdaJ, muJ, nuJ2):
    """Characteristic function under Bates = Heston CF x jump factor (jumps independent of W, p.4).
    Closed form from Bates (1996, ref [1])."""
    u = np.asarray(u, dtype=complex)
    omega = bates_jump_compensator(muJ, nuJ2)
    jump = lambdaJ * tau * (np.exp(1j * u * muJ - 0.5 * u**2 * nuJ2) - 1.0 - 1j * u * omega)
    return heston_cf(u, r, tau, rho, kappa, gamma, vbar, v0) * np.exp(jump)   # lambdaJ = 0 gives Heston


def bates_cumulants(tau, r, rho, kappa, gamma, vbar, v0, lambdaJ, muJ, nuJ2, h=H_FD):
    """c1, c2 of ln(S_T/S0) under Bates, for [a, b]: c1 = Heston c1 + lambdaJ tau (muJ - omega),
    c2 by the same finite difference as Heston."""
    c1_heston, _ = heston_cumulants(tau, r, rho, kappa, gamma, vbar, v0, h)
    omega = bates_jump_compensator(muJ, nuJ2)
    c1 = c1_heston + lambdaJ * tau * (muJ - omega)
    lp = np.log(bates_cf(np.array([h, -h]), r, tau, rho, kappa, gamma, vbar, v0, lambdaJ, muJ, nuJ2))
    c2 = -np.real(lp[0] + lp[1]) / h**2
    return c1, c2


def cos_truncation_range_bates(x, tau, r, rho, kappa, gamma, vbar, v0, lambdaJ, muJ, nuJ2, L=L_COS):
    """[a, b] under Bates, same rule as cos_truncation_range [p.17-18]."""
    c1, c2 = bates_cumulants(tau, r, rho, kappa, gamma, vbar, v0, lambdaJ, muJ, nuJ2)
    for _ in range(100):
        a = x + c1 - L * np.sqrt(c2)
        b = x + c1 + L * np.sqrt(c2)
        if a < 0.0 < b:
            return a, b
        L += L_STEP
    raise ValueError("could not find a<0<b")


def bates_put_cos(m, tau, r, rho, kappa, gamma, vbar, v0, lambdaJ, muJ, nuJ2, N=N_COS, L=L_COS):
    """Bates put price per unit strike, COS method Eq. (23) p.26 (only the CF and the cumulants differ)."""
    x = np.log(m)
    a, b = cos_truncation_range_bates(x, tau, r, rho, kappa, gamma, vbar, v0, lambdaJ, muJ, nuJ2, L)
    k = np.arange(N)
    w = k * np.pi / (b - a)
    f_hat = np.exp(1j * w * x) * bates_cf(w, r, tau, rho, kappa, gamma, vbar, v0, lambdaJ, muJ, nuJ2)
    terms = np.real(f_hat * np.exp(-1j * w * a)) * cos_put_coefficients(a, b, N)
    terms[0] *= 0.5
    return np.exp(-r * tau) * terms.sum()


def bates_iv(m, tau, r, rho, kappa, gamma, vbar, v0, lambdaJ, muJ, nuJ2, N=N_COS, L=L_COS):
    """Implied vol of the Bates put (K = 1, S0 = m). np.nan if the price cannot be inverted."""
    price = bates_put_cos(m, tau, r, rho, kappa, gamma, vbar, v0, lambdaJ, muJ, nuJ2, N, L)
    return implied_vol_put(price, m, 1.0, r, tau)