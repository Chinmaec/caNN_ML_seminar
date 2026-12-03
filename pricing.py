"""pricing.py - Block A: the slow "true" solver. COS pricing of European puts under Heston and Bates
[Appendix, Eq. (23)-(24), p.26] and Black-Scholes implied volatility by Brent's method [p.5, p.18]."""
import numpy as np
from scipy.special import ndtr          # standard normal CDF, fast and vectorised
from scipy.optimize import brentq       # Brent's root finder (paper [p. 5, p. 18])
def bs_put_price(S0, K, r, tau, sigma): 
    """Black-Scholes European put price.
    Inputs: S0, K, r, tau, sigma - floats or broadcastable numpy arrays. Output: put price."""    
    sqrt_tau = np.sqrt(tau) 
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * tau) / (sigma * sqrt_tau)
    d2 = d1 - sigma * sqrt_tau
    P = K * np.exp(-r * tau) * ndtr(-d2) - S0 * ndtr(-d1)  
    return P 

def implied_vol_put(price, S0, K, r, tau, sigma_lo=1e-6, sigma_hi=5.0, xtol=1e-12):
    """Black-Scholes implied vol of a European put using Brent's method.
    Returns float sigma, or np.nan if the price violates no-arbitrage bounds or no root is bracketed."""
    lower = max(K * np.exp(-r * tau) - S0, 0.0)                        # intrinsic value (sigma -> 0)
    upper = K * np.exp(-r * tau)                                       # sup of put price (sigma -> inf)
    if not (lower < price < upper):                                    
        return np.nan
    f = lambda s: bs_put_price(S0, K, r, tau, s) - price              # root of this = implied vol
    try:
        return brentq(f, sigma_lo, sigma_hi, xtol=xtol)                # bracketing root finder, guaranteed convergence
    except ValueError:                                                 # f has same sign at both ends (price too close to a bound)
        return np.nan

# ----------------------------- settings (one place) -----------------------------
L_COS = 50.0        # truncation width multiplier      paper p.17 (default L_COS = 50)
N_COS = 1500        # number of cosine terms           paper p.17 (default N_COS = 1500)
L_STEP = 10.0       # how much to enlarge L if a<0<b fails   NOT IN PAPER, our choice
SIGMA_LO = 1e-6     # implied-vol bracket, low         NOT IN PAPER, our choice
SIGMA_HI = 5.0      # implied-vol bracket, high        NOT IN PAPER, our choice
H_FD = 1e-3         # step for finite-difference cumulant c2   NOT IN PAPER, our choice

# ------------------------------------ A-2 ---------------------------------------
def heston_cf(u, r, tau, rho, kappa, gamma, vbar, v0):
    """phi(u) = E[exp(i u ln(S_T/S0))] under Heston. u: real or complex array (N,).
    table form g = (b-d)/(b+d), exp(-d tau). Returns complex array (N,)."""
    u = np.asarray(u, dtype=complex)                      # complex so sqrt/log work on every u
    b = kappa - rho * gamma * 1j * u                      # mean-reversion speed seen through e^{iu.}
    d = np.sqrt(b**2 + gamma**2 * (1j * u + u**2))        # effective decay rate (principal root, Re d >= 0)
    g = (b - d) / (b + d)                                 # ratio that keeps the exponentials decaying
    e = np.exp(-d * tau)                                  # computed once, used twice
    C = r * 1j * u * tau + kappa * vbar / gamma**2 * ((b - d) * tau - 2.0 * np.log((1 - g * e) / (1 - g)))
    D = (b - d) / gamma**2 * (1 - e) / (1 - g * e)
    return np.exp(C + D * v0)                             # log phi is linear in today's variance v0

# ------------------------------------ A-3 ---------------------------------------
def cos_put_coefficients(a, b, N):
    """H_k, k=0..N-1: cosine coefficients of the put payoff max(1-e^y, 0) [K=1] on [a,b], Eq. (24) p.26.
    Closed form NOT IN PAPER (Fang & Oosterlee, ref [10]); the payoff is zero for y>0, so integrate on [a,0].
    Needs a < 0 < b. Returns real array (N,)."""
    k = np.arange(N)
    w = k * np.pi / (b - a)                               # frequencies omega_k
    # chi_k = integral_a^0 e^y cos(w (y-a)) dy
    chi = (np.cos(w * a) - np.exp(a) - w * np.sin(w * a)) / (1.0 + w**2)
    # psi_k = integral_a^0 cos(w (y-a)) dy ;  k=0 is the special case (0 - a)
    psi = np.empty(N)
    psi[0] = -a
    psi[1:] = -np.sin(w[1:] * a) / w[1:]
    return 2.0 / (b - a) * (psi - chi)                    # payoff = 1 - e^y  ->  psi - chi

# ------------------------------------ A-4 ---------------------------------------
def heston_cumulants(tau, r, rho, kappa, gamma, vbar, v0, h=H_FD):
    """First two cumulants (mean c1, variance c2) of ln(S_T/S0) under Heston. Used to size [a,b].
    The paper only says [a,b] is chosen 'with help of the cumulants' [p.26]; the formulas are NOT IN PAPER.
    c1: closed form (Fang & Oosterlee). c2: central finite difference of ln phi at u=0 (our choice)."""
    c1 = r * tau + (1 - np.exp(-kappa * tau)) * (vbar - v0) / (2 * kappa) - 0.5 * vbar * tau
    lp = np.log(heston_cf(np.array([h, -h]), r, tau, rho, kappa, gamma, vbar, v0))   # ln phi(+-h); ln phi(0) = 0
    c2 = -np.real(lp[0] + lp[1]) / h**2                   # second derivative: c2 = -(ln phi)''(0)
    return c1, c2


def cos_truncation_range(x, tau, r, rho, kappa, gamma, vbar, v0, L=L_COS):
    """Integration interval [a,b] for y = ln(S_T/K):  x + c1 -/+ L*sqrt(c2).
    Paper p.17-18: if needed, enlarge L until a and b have different signs. Interval formula NOT IN PAPER."""
    c1, c2 = heston_cumulants(tau, r, rho, kappa, gamma, vbar, v0)
    for _ in range(100):
        a = x + c1 - L * np.sqrt(c2)
        b = x + c1 + L * np.sqrt(c2)
        if a < 0.0 < b:
            return a, b
        L += L_STEP                                       # increase step NOT IN PAPER
    raise ValueError("could not find a<0<b")


# ------------------------------------ A-5 ---------------------------------------
def heston_put_cos(m, tau, r, rho, kappa, gamma, vbar, v0, N=N_COS, L=L_COS):
    """Heston European put price per unit strike (V/K, K=1) with moneyness m = S0/K, via COS Eq. (23), p.26."""
    x = np.log(m)                                         # x = ln(S0/K)
    a, b = cos_truncation_range(x, tau, r, rho, kappa, gamma, vbar, v0, L)
    k = np.arange(N)
    w = k * np.pi / (b - a)                               # omega_k = k pi / (b-a)
    f_hat = np.exp(1j * w * x) * heston_cf(w, r, tau, rho, kappa, gamma, vbar, v0)   # Eq. (22): shift by x
    terms = np.real(f_hat * np.exp(-1j * w * a)) * cos_put_coefficients(a, b, N)     # Re{...} H_k
    terms[0] *= 0.5                                       # the prime on the sum: first term halved
    return np.exp(-r * tau) * terms.sum()                 # discount


# ------------------------------------ A-6 ---------------------------------------
def heston_iv(m, tau, r, rho, kappa, gamma, vbar, v0, N=N_COS, L=L_COS):
    """Black-Scholes implied vol of the Heston put (K=1, S0=m). np.nan if the price cannot be inverted."""
    price = heston_put_cos(m, tau, r, rho, kappa, gamma, vbar, v0, N, L)
    return implied_vol_put(price, m, 1.0, r, tau)




# =====================================================================================
# Block A, Bates extension (Stage 0 item 0.1). Everything below is APPENDED; the Heston
# functions above are unchanged. Reuses bs_put_price, implied_vol_put, cos_put_coefficients,
# heston_cf, heston_cumulants as they are.
#
# Model: Heston + compound-Poisson lognormal jumps, paper Eq. (3a)-(3c), p.4.
#     dS/S = (r - lambdaJ*E[e^J - 1]) dt + sqrt(v) dW + (e^J - 1) dX_P,   J ~ N(muJ, nuJ2)
# Jump parametrization = Eq. (3a) read literally (our choice, see Eq. (4) mismatch on p.4):
#     omega := E[e^J - 1] = exp(muJ + nuJ2/2) - 1
# Parameter names: lambdaJ (intensity), muJ (mean of log-jump), nuJ2 (VARIANCE of log-jump,
# paper "nu_J^2" p.4 and Tables 10-11 label; p.5 writes sigma_J). Order: Heston args first, jumps last.
# =====================================================================================

# ------------------------------------ B-1 ---------------------------------------
def bates_jump_compensator(muJ, nuJ2):
    """omega = E[e^J - 1] for J ~ N(muJ, nuJ2): the compensator inside the drift of Eq. (3a), p.4.
    omega = exp(muJ + nuJ2/2) - 1 (lognormal mean). Eq. (4) writes exp(muJ) - 1: NOT used, see header."""
    return np.exp(muJ + 0.5 * nuJ2) - 1.0


def bates_cf(u, r, tau, rho, kappa, gamma, vbar, v0, lambdaJ, muJ, nuJ2):
    """phi_B(u) = E[exp(i u ln(S_T/S0))] under Bates. u: real or complex array (N,). Returns complex (N,).
    CF definition: paper Eq. (22), p.26. Closed form NOT IN PAPER: Bates (1996, paper ref [1]);
    Heston factor Heston (1993, ref [17]); jump factor = lognormal compound Poisson (Merton 1976).
    phi_B = phi_Heston * exp( lambdaJ*tau*[ e^{i u muJ - u^2 nuJ2/2} - 1 - i u omega ] ).
    It is a product because the Poisson process is independent of the Brownian motions and the
    jump sizes [p.4]; the term -i u omega is the drift compensator lambdaJ*omega of Eq. (3a)."""
    u = np.asarray(u, dtype=complex)                      # complex so u = -i (martingale check) works
    omega = bates_jump_compensator(muJ, nuJ2)             # compensator, Eq. (3a)
    jump = lambdaJ * tau * (np.exp(1j * u * muJ - 0.5 * u**2 * nuJ2) - 1.0 - 1j * u * omega)
    return heston_cf(u, r, tau, rho, kappa, gamma, vbar, v0) * np.exp(jump)   # lambdaJ = 0 -> exp(0) = 1 -> Heston


# ------------------------------------ B-2 ---------------------------------------
def bates_cumulants(tau, r, rho, kappa, gamma, vbar, v0, lambdaJ, muJ, nuJ2, h=H_FD):
    """First two cumulants (c1, c2) of ln(S_T/S0) under Bates. Used to size [a,b]. Formulas NOT IN PAPER.
    c1 = Heston c1 + lambdaJ*tau*(muJ - omega): closed form, derived by us from phi_B (cumulants of the
         independent diffusion and jump parts add); Heston c1 from Fang & Oosterlee (ref [10]).
    c2 = central finite difference of ln phi_B at u = 0 (same method and step as the Heston code).
    (Closed-form jump part of c2 is lambdaJ*tau*(muJ^2 + nuJ2); used only as a test.)"""
    c1_heston, _ = heston_cumulants(tau, r, rho, kappa, gamma, vbar, v0, h)    # only c1 is used from here
    omega = bates_jump_compensator(muJ, nuJ2)
    c1 = c1_heston + lambdaJ * tau * (muJ - omega)        # jumps shift the mean by lambdaJ*tau*(E[J] - omega)
    lp = np.log(bates_cf(np.array([h, -h]), r, tau, rho, kappa, gamma, vbar, v0, lambdaJ, muJ, nuJ2))
    c2 = -np.real(lp[0] + lp[1]) / h**2                   # c2 = -(ln phi)''(0), jumps included through phi_B
    return c1, c2


def cos_truncation_range_bates(x, tau, r, rho, kappa, gamma, vbar, v0, lambdaJ, muJ, nuJ2, L=L_COS):
    """Integration interval [a,b] for y = ln(S_T/K) under Bates: x + c1 -/+ L*sqrt(c2).
    Same rule as the Heston version (paper p.17-18: enlarge L until a<0<b; interval formula NOT IN PAPER)."""
    c1, c2 = bates_cumulants(tau, r, rho, kappa, gamma, vbar, v0, lambdaJ, muJ, nuJ2)
    for _ in range(100):
        a = x + c1 - L * np.sqrt(c2)
        b = x + c1 + L * np.sqrt(c2)
        if a < 0.0 < b:
            return a, b
        L += L_STEP                                       # increase step NOT IN PAPER
    raise ValueError("could not find a<0<b")


# ------------------------------------ B-3 ---------------------------------------
def bates_put_cos(m, tau, r, rho, kappa, gamma, vbar, v0, lambdaJ, muJ, nuJ2, N=N_COS, L=L_COS):
    """Bates European put price per unit strike (V/K, K=1), moneyness m = S0/K, via COS Eq. (23), p.26.
    Identical to heston_put_cos except for the CF and the cumulants."""
    x = np.log(m)                                         # x = ln(S0/K)
    a, b = cos_truncation_range_bates(x, tau, r, rho, kappa, gamma, vbar, v0, lambdaJ, muJ, nuJ2, L)
    k = np.arange(N)
    w = k * np.pi / (b - a)                               # omega_k = k pi / (b-a)
    f_hat = np.exp(1j * w * x) * bates_cf(w, r, tau, rho, kappa, gamma, vbar, v0, lambdaJ, muJ, nuJ2)   # Eq. (22)
    terms = np.real(f_hat * np.exp(-1j * w * a)) * cos_put_coefficients(a, b, N)     # Re{...} H_k
    terms[0] *= 0.5                                       # the prime on the sum: first term halved
    return np.exp(-r * tau) * terms.sum()                 # discount


# ------------------------------------ B-4 ---------------------------------------
def bates_iv(m, tau, r, rho, kappa, gamma, vbar, v0, lambdaJ, muJ, nuJ2, N=N_COS, L=L_COS):
    """Black-Scholes implied vol of the Bates put (K=1, S0=m). np.nan if the price cannot be inverted."""
    price = bates_put_cos(m, tau, r, rho, kappa, gamma, vbar, v0, lambdaJ, muJ, nuJ2, N, L)
    return implied_vol_put(price, m, 1.0, r, tau)
