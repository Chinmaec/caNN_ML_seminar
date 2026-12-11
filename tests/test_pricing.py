"""test_pricing.py - checks for the Heston part of pricing.py: Black-Scholes and implied vol, characteristic
function, COS coefficients and cumulants, COS price vs an independent Gil-Pelaez integral, limits and bounds.
Run: python tests/test_pricing.py
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import time
import numpy as np
from scipy.integrate import quad
from pricing import *


def ok(name, cond, info=""):
    """Print PASS / FAIL for one check and return the result."""
    print(("PASS " if cond else "FAIL ") + name, info); return cond

# ---- Black-Scholes and implied vol ----
ok("BS 100/100", abs(bs_put_price(100,100,.05,1,.2)-5.5735)<1e-4)
ok("BS K=1", abs(bs_put_price(1,1,.05,1,.2)-0.055735)<1e-6)
p = bs_put_price(.9,1,.03,1,.31)
ok("BS 0.153781", abs(p-0.153781)<1e-6)
ok("IV round trip", abs(implied_vol_put(p,.9,1,.03,1)-.31)<1e-9)
ok("IV below floor -> nan", np.isnan(implied_vol_put(.05,.9,1,.03,1)))

# ---- characteristic function ----
P = dict(r=.03,tau=1.0,rho=-.7,kappa=1.5,gamma=.5,vbar=.1,v0=.08)
ok("phi(0)=1", abs(heston_cf(0.0,**P)-1)<1e-12)
ok("phi(-i)=exp(r tau)", abs(heston_cf(-1j,**P)-np.exp(P['r']*P['tau']))<1e-12)
ok("phi(0.5) worked example", abs(heston_cf(0.5,**P)-(0.987595-0.006565j))<2e-6)
uu = np.linspace(0,400,4001)
ok("|phi|<=1", np.abs(heston_cf(uu,**P)).max()<=1+1e-12)
s2=.04; u=np.array([.5,2.,5.])
bsl=np.exp(1j*u*(.03-s2/2)-u**2*s2/2)
ok("BS limit (gamma=1e-3)", np.abs(heston_cf(u,.03,1.0,-.7,1.5,1e-3,s2,s2)-bsl).max()<1e-3)

# ---- COS put coefficients H_k vs numerical integral of payoff * cos ----
a,b,N=-3.0,2.5,8
H=cos_put_coefficients(a,b,N)
Hnum=np.array([2/(b-a)*quad(lambda y:(1-np.exp(y))*np.cos(k*np.pi*(y-a)/(b-a)),a,0)[0] for k in range(N)])
ok("H_k vs quad", np.abs(H-Hnum).max()<1e-12, "max err %.1e"%np.abs(H-Hnum).max())

# ---- cumulants and truncation range ----
c1,c2=heston_cumulants(**P)
h=1e-3
lp=np.log(heston_cf(np.array([h,-h]),**P))
c1fd=np.imag((lp[0]-lp[1])/(2*h))
ok("c1 closed form = finite difference", abs(c1-c1fd)<1e-8, "c1=%.8f fd=%.8f"%(c1,c1fd))
c2b,_=heston_cumulants(**P,h=1e-2)[1],0
ok("c2 stable in h", abs(c2-c2b)/c2<1e-4, "c2(h=1e-3)=%.8f c2(h=1e-2)=%.8f"%(c2,c2b))
a_,b_=cos_truncation_range(np.log(.9),P['tau'],P['r'],P['rho'],P['kappa'],P['gamma'],P['vbar'],P['v0'])
ok("a<0<b", a_<0<b_, "a=%.3f b=%.3f"%(a_,b_))

# ---- COS price vs independent Gil-Pelaez price ----
def put_gil_pelaez(m,tau,r,rho,kappa,gamma,vbar,v0):
    """Reference put from Gil-Pelaez inversion of the same CF with SciPy quad (no COS involved)."""
    S0=m; K=1.0; phi=lambda u: np.exp(1j*u*np.log(S0))*heston_cf(u,r,tau,rho,kappa,gamma,vbar,v0)
    f2=lambda u: np.real(np.exp(-1j*u*np.log(K))*phi(u)/(1j*u))
    f1=lambda u: np.real(np.exp(-1j*u*np.log(K))*phi(u-1j)/(1j*u*phi(-1j)))
    P2=.5+quad(f2,1e-10,200,limit=800)[0]/np.pi
    P1=.5+quad(f1,1e-10,200,limit=800)[0]/np.pi
    return K*np.exp(-r*tau)*(1-P2)-S0*(1-P1)
rng=np.random.default_rng(0); worst=0
for _ in range(8):
    m=rng.uniform(.6,1.4); q=dict(tau=rng.uniform(.05,3),r=rng.uniform(0,.05),rho=rng.uniform(-.9,0),
        kappa=rng.uniform(.05,3),gamma=rng.uniform(.01,.8),vbar=rng.uniform(.01,.5),v0=rng.uniform(.05,.5))
    c=heston_put_cos(m,**q); g=put_gil_pelaez(m,**q); worst=max(worst,abs(c-g))
ok("COS vs Gil-Pelaez (8 random Table-3 sets)", worst<1e-7, "max abs err %.1e"%worst)

# ---- Black-Scholes limit of the price (gamma -> 0) ----
sig=.2; pb=heston_put_cos(.9,1.0,.03,-.7,1.5,1e-3,sig**2,sig**2)
ok("COS price ~ BS (gamma=1e-3)", abs(pb-bs_put_price(.9,1,.03,1.0,sig))<1e-4, "diff %.1e"%abs(pb-bs_put_price(.9,1,.03,1.0,sig)))
ok("heston_iv ~ sigma (gamma=1e-3)", abs(heston_iv(.9,1.0,.03,-.7,1.5,1e-3,sig**2,sig**2)-sig)<1e-3)

# ---- bounds and monotonicity: put above intrinsic and decreasing in m ----
ms=np.linspace(.6,1.4,17); pr=np.array([heston_put_cos(m,**P) for m in ms])
ok("put decreasing in m", (np.diff(pr)<0).all())
ok("put above intrinsic", (pr>np.maximum(np.exp(-P['r']*P['tau'])-ms,0)-1e-12).all())

# ---- timing at paper COS settings (N = 1500, L = 50) ----
t=time.time(); n=200
for _ in range(n): heston_iv(1.0,**P)
print("time per heston_iv at N=1500, L=50: %.2f ms"%((time.time()-t)/n*1e3))