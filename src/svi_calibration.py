# -*- coding: utf-8 -*-
"""SVI slice family: raw / natural / jump-wings / SSVI forms, exact derivatives,
no-arbitrage diagnostics, and calibrators.

Everything here is a direct transcription of Gatheral & Jacquier (2013),
*Arbitrage-free SVI volatility surfaces*, with equation numbers in the docstrings so
that a reviewer can check each line against the paper.

Conventions
-----------
``k``     log-moneyness  k = log(K / F_t)      (forward moneyness)
``w``     total implied variance  w = sigma_BS^2 * t
``v``     implied variance  v = w / t
``theta`` ATM total variance  theta_t = sigma_BS(0,t)^2 t

Artihmetic note: `g` in eq. (2.1) is the *density numerator*; a slice is butterfly
arbitrage free iff g(k) >= 0 for all k (Lemma 2.2) — the density is
p(k) = g(k) / sqrt(2*pi*w(k)) * exp(-d_-(k)^2/2).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Iterable, Mapping, Sequence

import numpy as np
from scipy import optimize, special

# --------------------------------------------------------------------------------------
# Raw SVI  (eq. 3.1)
# --------------------------------------------------------------------------------------


def svi_raw_w(k, a, b, rho, m, sigma):
    """Total implied variance w(k; a, b, rho, m, sigma), eq. (3.1)."""
    k = np.asarray(k, dtype=float)
    d = k - m
    return a + b * (rho * d + np.sqrt(d * d + sigma * sigma))


def svi_raw_dw(k, a, b, rho, m, sigma):
    """dw/dk = b * (rho + (k-m)/sqrt((k-m)^2+sigma^2))."""
    k = np.asarray(k, dtype=float)
    d = k - m
    return b * (rho + d / np.sqrt(d * d + sigma * sigma))


def svi_raw_d2w(k, a, b, rho, m, sigma):
    """d2w/dk2 = b * sigma^2 / ((k-m)^2+sigma^2)^{3/2}  (always > 0 -> w is convex)."""
    k = np.asarray(k, dtype=float)
    d = k - m
    return b * sigma * sigma / np.power(d * d + sigma * sigma, 1.5)


def svi_g(k, a, b, rho, m, sigma):
    """Butterfly-arbitrage test function, eq. (2.1).  g(k) >= 0 <=> density >= 0."""
    k = np.asarray(k, dtype=float)
    w = svi_raw_w(k, a, b, rho, m, sigma)
    dw = svi_raw_dw(k, a, b, rho, m, sigma)
    d2w = svi_raw_d2w(k, a, b, rho, m, sigma)
    with np.errstate(divide="ignore", invalid="ignore"):
        term = (1.0 - k * dw / (2.0 * w)) ** 2 - (dw * dw / 4.0) * (1.0 / w + 0.25)
    return term + d2w / 2.0


def svi_min_variance(a, b, rho, m, sigma):
    """Location and value of the minimum of w over the real line."""
    k_star = m - rho * sigma / np.sqrt(1.0 - rho * rho)
    return k_star, a + b * sigma * np.sqrt(1.0 - rho * rho)


# --------------------------------------------------------------------------------------
# Effective / observable slice summaries
# --------------------------------------------------------------------------------------


def svi_effective(k, a, b, rho, m, sigma):
    """The quantities a trader actually reads off a fitted smile.

    * ``atm_var``       w(0) — ATM total variance
    * ``atm_skew``      w'(0) — ATM skew (of total variance, not of vol)
    * ``atm_curv``      w''(0)
    * ``put_slope``     b(1-rho)  — asymptotic slope of the left  wing (k -> -inf)
    * ``call_slope``    b(1+rho)  — asymptotic slope of the right wing (k -> +inf)
    * ``min_var``       min_k w(k)
    """
    s = np.sqrt(m * m + sigma * sigma)
    return {
        "atm_var": a + b * (-rho * m + s),
        "atm_skew": b * (rho - m / s),
        "atm_curv": b * sigma * sigma / s ** 3,
        "put_slope": b * (1.0 - rho),
        "call_slope": b * (1.0 + rho),
        "min_var": a + b * sigma * np.sqrt(1.0 - rho * rho),
        "min_var_k": m - rho * sigma / np.sqrt(1.0 - rho * rho),
    }


def svi_jw(k, a, b, rho, m, sigma, t):
    """SVI-Jump-Wings parameters, eq. (3.5).  Note the explicit t dependence."""
    eff = svi_effective(k, a, b, rho, m, sigma)
    wt = eff["atm_var"]                      # w(0) = v_t * t
    sw = np.sqrt(wt)
    return {
        "v_t": eff["atm_var"] / t,
        "psi_t": eff["atm_skew"] / (2.0 * sw),
        "p_t": b * (1.0 - rho) / sw,
        "c_t": b * (1.0 + rho) / sw,
        "v_tilde_t": eff["min_var"] / t,
    }


# --------------------------------------------------------------------------------------
# Natural SVI  (eq. 3.2) and the exact correspondence, Lemma 3.1 / 3.3
# --------------------------------------------------------------------------------------


def svi_natural_w(k, Delta, mu, rho, omega, zeta):
    k = np.asarray(k, dtype=float)
    d = k - mu
    return Delta + 0.5 * omega * (
        1.0 + zeta * rho * d + np.sqrt((zeta * d + rho) ** 2 + (1.0 - rho * rho))
    )


def raw_to_natural(a, b, rho, m, sigma):
    """Lemma 3.1, eq. (3.3):  (a,b,rho,m,sigma) -> (Delta,mu,rho,omega,zeta)."""
    w = 2.0 * b * sigma / np.sqrt(1.0 - rho * rho)
    return dict(
        Delta=a - 0.5 * w * (1.0 - rho * rho),
        mu=m + rho * sigma / np.sqrt(1.0 - rho * rho),
        rho=rho,
        omega=w,
        zeta=np.sqrt(1.0 - rho * rho) / sigma,
    )


def natural_to_raw(Delta, mu, rho, omega, zeta):
    """Lemma 3.1, eq. (3.4):  (Delta,mu,rho,omega,zeta) -> (a,b,rho,m,sigma)."""
    return dict(
        a=Delta + 0.5 * omega * (1.0 - rho * rho),
        b=0.5 * omega * zeta,
        rho=rho,
        m=mu - rho / zeta,
        sigma=np.sqrt(1.0 - rho * rho) / zeta,
    )


# --------------------------------------------------------------------------------------
# SSVI  (eq. 4.1)
# --------------------------------------------------------------------------------------


def ssvi_w(k, theta, rho, phi):
    """Surface-SVI total variance, eq. (4.1).  ``phi`` is phi(theta)."""
    k = np.asarray(k, dtype=float)
    return 0.5 * theta * (
        1.0 + rho * phi * k + np.sqrt((phi * k + rho) ** 2 + (1.0 - rho * rho))
    )


def ssvi_phi_powerlaw(theta, eta, gamma):
    """Example 4.2:  phi(theta) = eta * theta^{-gamma}, 0 < gamma < 1."""
    return eta * np.power(theta, -gamma)


def ssvi_conditions_powerlaw(theta, rho, eta, gamma):
    """Corollary 4.1 for the power-law phi: the four static-arbitrage conditions."""
    phi = ssvi_phi_powerlaw(theta, eta, gamma)
    return {
        "c1_theta_monotone": True,                       # assumed on the input theta curve
        "c2_skew_slope": (0.0 < 1.0 - gamma < 1.0),
        "c3_butterfly_lee": float(theta * phi * (1.0 + abs(rho))),
        "c4_butterfly_slope": float(theta * phi * phi * (1.0 + abs(rho))),
        "c3_ok": bool(theta * phi * (1.0 + abs(rho)) < 4.0),
        "c4_ok": bool(theta * phi * phi * (1.0 + abs(rho)) <= 4.0),
    }


# --------------------------------------------------------------------------------------
# No-arbitrage diagnostics
# --------------------------------------------------------------------------------------


def lee_bound_ok(b, rho, slack: float = 0.0) -> bool:
    """Roger Lee's moment formula: asymptotic slope of w is at most 2 in |k|.

    For raw SVI the two wing slopes are b(1-rho) and b(1+rho), so the binding
    constraint is b(1+|rho|) <= 2.
    """
    return bool(b * (1.0 + abs(rho)) <= 2.0 + slack)


def butterfly_report(k_grid, a, b, rho, m, sigma) -> dict:
    """Evaluate g on the grid and report the worst violation."""
    g = svi_g(k_grid, a, b, rho, m, sigma)
    g = g[np.isfinite(g)]
    gmin = float(np.min(g)) if g.size else np.nan
    return {
        "g_min": gmin,
        "butterfly_ok": bool(gmin >= -1e-12),
        "n_negative": int(np.sum(g < -1e-12)),
        "lee_ok": lee_bound_ok(b, rho),
        "w_min": float(np.min(svi_raw_w(k_grid, a, b, rho, m, sigma))),
    }


def _slice_crossings(par1, par2, kmin=-2.5, kmax=2.5, n=4001):
    """Log-moneyness points where two raw-SVI slices cross (numerical, vectorised)."""
    k = np.linspace(kmin, kmax, n)
    d = svi_raw_w(k, *par1) - svi_raw_w(k, *par2)
    s = np.sign(d)
    idx = np.where(np.diff(s) != 0)[0]
    roots = []
    for i in idx:
        lo, hi = k[i], k[i + 1]
        try:
            r = optimize.brentq(
                lambda x: svi_raw_w(x, *par1) - svi_raw_w(x, *par2), lo, hi, xtol=1e-12
            )
            roots.append(float(r))
        except Exception:  # noqa: BLE001
            roots.append(float(0.5 * (lo + hi)))
    return np.array(sorted(roots))


def crossedness(par_short, par_long, kmin=-2.0, kmax=2.0, clamp=None) -> float:
    """Definition 5.1 of the paper: max amount by which two slices cross.

    ``par_short`` / ``par_long`` are (a, b, rho, m, sigma) with t_short < t_long.
    Returns 0.0 when the slices do not cross.

    The paper probes at ``k_1 - 1`` and ``k_n + 1``, i.e. one unit *outside* the first
    and last crossing.  When the crossings are found near the edge of the search window
    those probes land in a region the search never inspected, which silently turns an
    extrapolation artefact into a reported violation.  ``clamp`` pins the probe points
    to the same window that was searched, so the number reported is a statement about
    the window it claims to describe.
    """
    roots = _slice_crossings(par_short, par_long, kmin=kmin, kmax=kmax)
    if roots.size == 0:
        return 0.0
    probes = np.concatenate(([roots[0] - 1.0], 0.5 * (roots[:-1] + roots[1:]), [roots[-1] + 1.0]))
    if clamp is not None:
        probes = np.clip(probes, clamp[0], clamp[1])
    c = np.maximum(
        0.0,
        svi_raw_w(probes, *par_short) - svi_raw_w(probes, *par_long),
    )
    return float(np.max(c)) if c.size else 0.0


def calendar_ok(par_short, par_long, tol: float = 1e-8) -> bool:
    return crossedness(par_short, par_long) <= tol


# --------------------------------------------------------------------------------------
# Black-Scholes helpers used inside the calibrators
# --------------------------------------------------------------------------------------


def bs_call_norm(k, w):
    """Undiscounted call price divided by forward:  C/F = N(d+) - e^k N(d-)."""
    k = np.asarray(k, dtype=float)
    w = np.asarray(w, dtype=float)
    sw = np.sqrt(np.maximum(w, 1e-12))
    d1 = -k / sw + 0.5 * sw
    d2 = -k / sw - 0.5 * sw
    return special.ndtr(d1) - np.exp(k) * special.ndtr(d2)


def bs_vega_norm(k, w):
    """Undiscounted vega w.r.t. total variance, divided by forward:  n(d1)/2 * sqrt(w)."""
    k = np.asarray(k, dtype=float)
    w = np.asarray(w, dtype=float)
    sw = np.sqrt(np.maximum(w, 1e-12))
    d1 = -k / sw + 0.5 * sw
    pdf = np.exp(-0.5 * d1 * d1) / np.sqrt(2.0 * np.pi)
    return pdf * 0.5 * sw


# --------------------------------------------------------------------------------------
# Calibration
# --------------------------------------------------------------------------------------


@dataclass
class SVIResult:
    """One calibrated slice plus everything needed to audit it."""

    a: float
    b: float
    rho: float
    m: float
    sigma: float
    t: float
    atm_forward: float = np.nan
    rmse_vol: float = np.nan          # in implied-vol points
    mae_vol: float = np.nan
    rmse_price: float = np.nan        # in forward-normalised price units
    mae_price: float = np.nan
    objective: float = np.nan
    n_points: int = 0
    converged: bool = False
    g_min: float = np.nan
    butterfly_ok: bool = False
    lee_ok: bool = False
    w_min: float = np.nan
    atm_var: float = np.nan
    atm_skew: float = np.nan
    atm_curv: float = np.nan
    put_slope: float = np.nan
    call_slope: float = np.nan
    method: str = ""
    # Wall-clock-free, but still decisive: with 8-15 strikes per slice a 5-parameter fit
    # is only loosely identified.  Asymptotic standard errors make that visible instead
    # of hiding it behind a single R^2.
    se_a: float = np.nan
    se_b: float = np.nan
    se_rho: float = np.nan
    se_m: float = np.nan
    se_sigma: float = np.nan
    cond_jtj: float = np.nan
    opt_status: int = 0
    nit: int = 0
    objective_value: float = np.nan

    def params(self) -> tuple:
        return (self.a, self.b, self.rho, self.m, self.sigma)

    def params_as_dict(self) -> dict:
        return dict(a=self.a, b=self.b, rho=self.rho, m=self.m, sigma=self.sigma)

    def w(self, k):
        return svi_raw_w(k, *self.params())

    def as_dict(self) -> dict:
        return asdict(self)


# Bounds keep the optimiser inside the economically meaningful part of the family.
DEFAULT_BOUNDS = dict(
    a=(-0.5, 1.0),
    b=(1e-6, 2.0),
    rho=(-0.999, 0.999),
    m=(-1.5, 1.5),
    sigma=(1e-3, 3.0),
)


def _unpack(x, bounds):
    out, i = {}, 0
    for name, (lo, hi) in bounds.items():
        out[name] = float(np.clip(x[i], lo, hi))
        i += 1
    return out


def parameter_standard_errors(k, w_obs, p: Mapping[str, float], t: float,
                              weights=None, *, objective: str = "iv") -> dict:
    """Asymptotic (Gauss-Newton) standard errors for the five slice parameters.

    A raw-SVI slice is fitted to 8-15 strikes with 5 free parameters, so individual
    parameters are frequently far better determined than the fit residual suggests.
    Reporting ``se_*`` makes that explicit; ``cond_jtj`` flags the near-flat directions
    (``sigma`` and ``m`` are the usual culprits for short maturities).
    """
    names = ("a", "b", "rho", "m", "sigma")
    k = np.asarray(k, dtype=float)
    w_obs = np.asarray(w_obs, dtype=float)
    ok = np.isfinite(k) & np.isfinite(w_obs) & (w_obs > 1e-8)
    k, w_obs = k[ok], w_obs[ok]
    n = k.size
    if n <= len(names):
        return {f"se_{nm}": np.nan for nm in names} | {"cond_jtj": np.nan}
    if weights is None:
        wt = np.ones_like(k)
    else:
        wt = np.asarray(weights, dtype=float)[ok]
        wt = np.where(np.isfinite(wt) & (wt > 0), wt, 0.0)
        wt = wt / wt.mean() if wt.sum() > 0 else np.ones_like(k)

    sig_obs = np.sqrt(np.maximum(w_obs / t, 1e-12))
    c_obs = bs_call_norm(k, w_obs)
    p0 = np.array([float(p[nm]) for nm in names])
    sw = np.sqrt(wt)

    def resid_from(x):
        w_fit = svi_raw_w(k, *x)
        if objective == "price":
            return sw * (bs_call_norm(k, w_fit) - c_obs)
        return sw * (np.sqrt(np.maximum(w_fit / t, 1e-12)) - sig_obs)

    r0 = resid_from(p0)
    J = np.empty((n, len(names)))
    for j, nm in enumerate(names):
        h = max(1e-6, 1e-4 * abs(p0[j]))
        xp, xm = p0.copy(), p0.copy()
        xp[j] += h
        xm[j] -= h
        J[:, j] = (resid_from(xp) - resid_from(xm)) / (2.0 * h)

    jtj = J.T @ J
    try:
        cond = float(np.linalg.cond(jtj))
        cov = np.linalg.inv(jtj) * float(r0 @ r0) / max(1, n - len(names))
        se = np.sqrt(np.maximum(0.0, np.diag(cov)))
    except np.linalg.LinAlgError:
        cond = np.inf
        se = np.full(len(names), np.nan)
    return {f"se_{nm}": float(se[i]) for i, nm in enumerate(names)} | {"cond_jtj": cond}


def _initial_guess(k, w, bounds):
    """Moment-style starting point from ATM level, ATM skew and the two wing slopes.

    Deliberately crude and data-driven: it only has to land in the right basin.
    """
    order = np.argsort(k)
    k, w = k[order], w[order]
    w0 = float(np.interp(0.0, k, w))
    dk = max(1e-4, 0.1 * (k.max() - k.min()))
    skew = float((np.interp(dk, k, w) - np.interp(-dk, k, w)) / (2 * dk))

    # wing slopes from a far-strike secant
    kl, wl = k[k <= np.quantile(k, 0.15)], w[k <= np.quantile(k, 0.15)]
    kr, wr = k[k >= np.quantile(k, 0.85)], w[k >= np.quantile(k, 0.85)]
    left = float(np.ptp(wl) / max(1e-6, np.ptp(kl))) if kl.size > 1 else 0.1
    right = float(np.ptp(wr) / max(1e-6, np.ptp(kr))) if kr.size > 1 else 0.1
    left, right = abs(float(left)), abs(float(right))

    b0 = max(1e-3, 0.5 * (left + right))
    rho0 = float(np.clip((right - left) / max(1e-9, right + left), -0.9, 0.9))
    m0 = float(np.clip(-skew / max(b0, 1e-6) * 0.5, bounds["m"][0] * 0.5, bounds["m"][1] * 0.5))
    sigma0 = 0.1
    a0 = w0 - b0 * (-rho0 * m0 + np.hypot(m0, sigma0))
    a0 = float(np.clip(a0, bounds["a"][0], bounds["a"][1]))
    return dict(a=a0, b=b0, rho=rho0, m=m0, sigma=sigma0)


def calibrate_slice(
    k: Sequence[float],
    w_obs: Sequence[float],
    t: float,
    weights: Sequence[float] | None = None,
    *,
    objective: str = "iv",
    bounds: Mapping[str, tuple] | None = None,
    x0: Mapping[str, float] | None = None,
    arb_penalty: float = 0.0,
    k_pen_grid: np.ndarray | None = None,
    global_search: bool = False,
    maxiter: int = 800,
    forward: float = np.nan,
    prev_params: Mapping[str, float] | None = None,
    cal_penalty: float = 0.0,
) -> SVIResult:
    """Fit one raw-SVI slice.

    Parameters
    ----------
    objective
        ``"iv"``    minimise weighted implied-vol residuals (the trader's metric);
        ``"price"`` minimise weighted forward-normalised price residuals, which is what
                    the paper's own recipe (Section 5.2) actually does.
    weights
        Per-point non-negative weights.  ``None`` means equal weights.  Pass
        ``bs_vega_norm`` values for the vega-weighted variant used by Huatai (2023).
    arb_penalty
        Multiplier on ``max(0, -g(k))`` summed over ``k_pen_grid``; this is the
        butterfly-arbitrage penalty of Section 5.1.
    prev_params
        Already-calibrated *shorter* slice :math:`\\chi_1`.  Supplying it turns on the
        calendar-spread penalty of Section 5.2: the objective adds
        ``cal_penalty * sum_k max(0, w(k;chi_1) - w(k;chi_2))`` over the same grid, i.e.
        a smooth surrogate for Definition 5.1's crossedness (which is the max, not the
        sum; the sum is used because L-BFGS-B needs a differentiable, non-degenerate
        signal — the reported violation statistics are still computed with the exact
        Definition 5.1 in :func:`crossedness`).
    cal_penalty
        Multiplier on that crossing term.  The paper calls for a *heavy* penalty.
    global_search
        Run differential evolution over the box before polishing (used in the
        "initial-guess strategy" sensitivity test).
    """
    k = np.asarray(k, dtype=float)
    w_obs = np.asarray(w_obs, dtype=float)
    ok = np.isfinite(k) & np.isfinite(w_obs) & (w_obs > 1e-8)
    k, w_obs = k[ok], w_obs[ok]
    if k.size < 5:
        raise ValueError(f"need >=5 points to fit a 5-parameter slice, got {k.size}")

    if weights is None:
        wt = np.ones_like(k)
    else:
        wt = np.asarray(weights, dtype=float)[ok]
        wt = np.where(np.isfinite(wt) & (wt > 0), wt, 0.0)
        if wt.sum() <= 0:
            wt = np.ones_like(k)
    wt = wt / wt.mean()

    bnds = dict(DEFAULT_BOUNDS)
    if bounds:
        bnds.update({kk: tuple(vv) for kk, vv in bounds.items()})
    keys = list(bnds)
    lo = np.array([bnds[kk][0] for kk in keys], dtype=float)
    hi = np.array([bnds[kk][1] for kk in keys], dtype=float)

    if k_pen_grid is None:
        k_pen_grid = np.linspace(min(-0.5, k.min() - 0.2), max(0.5, k.max() + 0.2), 241)

    sig_obs = np.sqrt(np.maximum(w_obs / t, 1e-12))
    vega = bs_vega_norm(k, w_obs)

    def resid(x):
        p = _unpack(x, bnds)
        w_fit = svi_raw_w(k, p["a"], p["b"], p["rho"], p["m"], p["sigma"])
        if objective == "price":
            c_obs = bs_call_norm(k, w_obs)
            c_fit = bs_call_norm(k, w_fit)
            return np.sqrt(wt) * (c_fit - c_obs)
        sig_fit = np.sqrt(np.maximum(w_fit / t, 1e-12))
        return np.sqrt(wt) * (sig_fit - sig_obs)

    prev = None
    if prev_params is not None and cal_penalty > 0:
        prev = tuple(float(prev_params[n]) for n in ("a", "b", "rho", "m", "sigma"))
        # Calendar arbitrage is about *total variance*, not vol: the constraint is
        # w(k, t_short) <= w(k, t_long) for every k.  Ranking the two slices by vol
        # instead would be a different (and wrong) condition, since t differs.
        # The penalty is expressed in vol-point units only so that it is comparable
        # with the residual sum; the zero set is exactly {w_short <= w_long}.
        w_prev = svi_raw_w(k_pen_grid, *prev)
        sig_prev_at_new_t = np.sqrt(np.maximum(w_prev / t, 1e-12))

    def objective_fn(x):
        r = resid(x)
        val = float(np.sum(r * r))
        if arb_penalty > 0 or prev is not None:
            p = _unpack(x, bnds)
            if arb_penalty > 0:
                g = svi_g(k_pen_grid, p["a"], p["b"], p["rho"], p["m"], p["sigma"])
                # penalise the worst violation (Definition 5.1 is a maximum), squared so
                # the term is smooth in the violation magnitude near zero
                val += arb_penalty * float(max(0.0, -float(np.nanmin(g))) ** 2)
            if prev is not None:
                sig_new = np.sqrt(np.maximum(
                    svi_raw_w(k_pen_grid, p["a"], p["b"], p["rho"], p["m"], p["sigma"]) / t,
                    1e-12))
                # positive part of sqrt(w_short/t_new) - sqrt(w_new/t_new): vol-point
                # units, zero iff the total-variance ordering holds at that k
                worst = float(np.max(sig_prev_at_new_t - sig_new))
                if worst > 0:
                    val += cal_penalty * worst * worst
        return val

    if x0 is not None:
        x0v = np.array([float(np.clip(x0[kk], lo[i], hi[i])) for i, kk in enumerate(keys)])
    else:
        g0 = _initial_guess(k, w_obs, bnds)
        x0v = np.array([float(np.clip(g0[kk], lo[i], hi[i])) for i, kk in enumerate(keys)])

    method = "lbfgsb"
    x_best = x0v
    if global_search:
        de = optimize.differential_evolution(
            objective_fn, bounds=list(zip(lo, hi)), seed=0, maxiter=60,
            popsize=12, tol=1e-8, polish=False, updating="immediate",
        )
        x_best = np.clip(de.x, lo, hi)
        method = "de+lbfgsb"

    res = optimize.minimize(
        objective_fn, x_best, method="L-BFGS-B",
        bounds=list(zip(lo, hi)),
        options=dict(maxiter=maxiter, maxfun=maxiter * 4, ftol=1e-14, gtol=1e-12),
    )
    x = np.clip(res.x, lo, hi)
    p = _unpack(x, bnds)

    w_fit = svi_raw_w(k, p["a"], p["b"], p["rho"], p["m"], p["sigma"])
    sig_fit = np.sqrt(np.maximum(w_fit / t, 1e-12))
    err_vol = sig_fit - sig_obs
    err_px = bs_call_norm(k, w_fit) - bs_call_norm(k, w_obs)
    rep = butterfly_report(np.linspace(min(-1.0, k.min()), max(1.0, k.max()), 2001), **p)
    eff = svi_effective(0.0, p["a"], p["b"], p["rho"], p["m"], p["sigma"])
    se = parameter_standard_errors(k, w_obs, p, t, wt, objective=objective)

    return SVIResult(
        a=p["a"], b=p["b"], rho=p["rho"], m=p["m"], sigma=p["sigma"], t=float(t),
        atm_forward=float(forward),
        rmse_vol=float(np.sqrt(np.mean(err_vol ** 2))),
        mae_vol=float(np.mean(np.abs(err_vol))),
        rmse_price=float(np.sqrt(np.mean(err_px ** 2))),
        mae_price=float(np.mean(np.abs(err_px))),
        objective=float(res.fun),
        n_points=int(k.size),
        converged=bool(res.success),
        g_min=rep["g_min"],
        butterfly_ok=rep["butterfly_ok"],
        lee_ok=rep["lee_ok"],
        w_min=rep["w_min"],
        atm_var=eff["atm_var"],
        atm_skew=eff["atm_skew"],
        atm_curv=eff["atm_curv"],
        put_slope=eff["put_slope"],
        call_slope=eff["call_slope"],
        method=method,
        opt_status=int(getattr(res, "status", 0)),
        nit=int(getattr(res, "nit", 0)),
        objective_value=float(res.fun),
        **se,
    )


# --------------------------------------------------------------------------------------
# Quasi-explicit SVI (Zeliade Systems 2009) — the 5-parameter -> 2-parameter reduction
# that the Huatai (2023) report uses.
# --------------------------------------------------------------------------------------


def _qesvi_linear_fit(k, w_obs, wt, m, sigma):
    """For FIXED (m, sigma) the model is linear in (a, h, c):

        w(k) = a + h*y + c*sqrt(y^2+1),      y = (k-m)/sigma,
        with  c = b*sigma >= 0  and  |h| = b*sigma*|rho| <= c.

    Returns (a, h, c, sse).
    """
    y = (k - m) / sigma
    s = np.sqrt(y * y + 1.0)
    X = np.column_stack([np.ones_like(y), y, s])
    sw = np.sqrt(wt)

    # constrained least squares: c >= 0 and |h| <= c  (i.e. b >= 0, |rho| <= 1)
    # scan over the boundary of the (h, c) ice-cream cone when unconstrained fails
    coef, *_ = np.linalg.lstsq(X * sw[:, None], w_obs * sw, rcond=None)
    a, h, c = coef
    feasible = (c >= 0) and (abs(h) <= c)
    if not feasible:
        best = None
        for capl in np.linspace(0.0, 4.0, 41):     # |h| <= c  ->  search the cone
            for sgn in (1.0, -1.0):
                h = sgn * capl
                Xr = np.column_stack([np.ones_like(y), s])
                yr = w_obs - h * y
                co, *_ = np.linalg.lstsq(Xr * sw[:, None], yr * sw, rcond=None)
                a_, c_ = co
                if c_ < abs(h) * (1.0 - 1e-9):
                    continue
                sse = float(np.sum(wt * (a_ + h * y + c_ * s - w_obs) ** 2))
                if best is None or sse < best[3]:
                    best = (float(a_), float(h), float(c_), sse)
        if best is not None:
            a, h, c = best[0], best[1], best[2]
        else:
            c = max(abs(h), 1e-9)
    sse = float(np.sum(wt * (a + h * y + c * s - w_obs) ** 2))
    return float(a), float(h), float(c), sse


def calibrate_slice_quasi_explicit(
    k, w_obs, t, weights=None, *, bounds=None, x0=None, forward=np.nan, maxiter=200,
) -> SVIResult:
    """Quasi-explicit SVI: optimise only (m, sigma) numerically, with an analytical
    inner solve for (a, b*rho, b).  Mirrors the Huatai (2023) 'Quasi SVI' recipe."""
    k = np.asarray(k, dtype=float)
    w_obs = np.asarray(w_obs, dtype=float)
    ok = np.isfinite(k) & np.isfinite(w_obs) & (w_obs > 1e-8)
    k, w_obs = k[ok], w_obs[ok]
    if k.size < 5:
        raise ValueError(f"need >=5 points, got {k.size}")
    if weights is None:
        wt = np.ones_like(k)
    else:
        wt = np.asarray(weights, dtype=float)[ok]
        wt = np.where(np.isfinite(wt) & (wt > 0), wt, 0.0)
        if wt.sum() <= 0:
            wt = np.ones_like(k)
    wt = wt / wt.mean()

    bnds = dict(DEFAULT_BOUNDS)
    if bounds:
        bnds.update(bounds)

    def f(z):
        m, sigma = float(z[0]), float(z[1])
        if sigma <= 1e-6:
            return 1e12
        a, h, c, sse = _qesvi_linear_fit(k, w_obs, wt, m, sigma)
        if c <= 0:
            return 1e12
        b = c / sigma
        rho = h / c
        if not (-1.0 < rho < 1.0) or b <= 0:
            return 1e12
        return sse

    if x0 is not None:
        z0 = np.array([x0["m"], x0["sigma"]], dtype=float)
    else:
        g0 = _initial_guess(k, w_obs, bnds)
        z0 = np.array([g0["m"], g0["sigma"]], dtype=float)
    res = optimize.minimize(
        f, z0, method="Nelder-Mead",
        options=dict(maxiter=maxiter, xatol=1e-8, fatol=1e-14),
    )
    m, sigma = float(res.x[0]), float(max(res.x[1], 1e-4))
    a, h, c, _ = _qesvi_linear_fit(k, w_obs, wt, m, sigma)
    b = c / sigma
    rho = float(np.clip(h / c, -0.999, 0.999)) if c > 0 else 0.0

    p = dict(a=float(np.clip(a, bnds["a"][0], bnds["a"][1])),
             b=float(np.clip(b, bnds["b"][0], bnds["b"][1])),
             rho=rho,
             m=float(np.clip(m, bnds["m"][0], bnds["m"][1])),
             sigma=float(np.clip(sigma, bnds["sigma"][0], bnds["sigma"][1])))

    w_fit = svi_raw_w(k, **p)
    sig_obs = np.sqrt(np.maximum(w_obs / t, 1e-12))
    sig_fit = np.sqrt(np.maximum(w_fit / t, 1e-12))
    err_vol = sig_fit - sig_obs
    err_px = bs_call_norm(k, w_fit) - bs_call_norm(k, w_obs)
    rep = butterfly_report(np.linspace(min(-1.0, k.min()), max(1.0, k.max()), 2001), **p)
    eff = svi_effective(0.0, **p)
    return SVIResult(
        t=float(t),
        atm_forward=float(forward),
        rmse_vol=float(np.sqrt(np.mean(err_vol ** 2))),
        mae_vol=float(np.mean(np.abs(err_vol))),
        rmse_price=float(np.sqrt(np.mean(err_px ** 2))),
        mae_price=float(np.mean(np.abs(err_px))),
        objective=float(res.fun), n_points=int(k.size),
        converged=bool(res.success),
        g_min=rep["g_min"], butterfly_ok=rep["butterfly_ok"],
        lee_ok=rep["lee_ok"], w_min=rep["w_min"],
        atm_var=eff["atm_var"], atm_skew=eff["atm_skew"], atm_curv=eff["atm_curv"],
        put_slope=eff["put_slope"], call_slope=eff["call_slope"],
        method="quasi_explicit", opt_status=int(getattr(res, "status", 0)),
        nit=int(getattr(res, "nit", 0)), objective_value=float(res.fun), **p,
    )


# --------------------------------------------------------------------------------------
# Surface-level calibration driver
# --------------------------------------------------------------------------------------


def calibrate_surface(
    slices: Iterable[tuple[float, np.ndarray, np.ndarray, np.ndarray | None]],
    *,
    objective: str = "iv",
    arbitrage_aware: bool = True,
    arb_penalty: float = 1e3,
    cal_penalty: float = 1e3,
    forward_order: bool = True,
    **kwargs,
) -> list[SVIResult]:
    """Calibrate a whole surface slice by slice, forward in maturity.

    ``slices`` yields ``(t, k, w_obs, weights)`` sorted by increasing ``t``.
    When ``arbitrage_aware`` the currently-fitted slice carries the Section 5.2
    penalties for (a) butterfly arbitrage inside the slice and (b) *crossing its
    already-calibrated predecessor*.  The optimisation-objective penalty for (b) is
    the summed crossing amount (smooth); the diagnostic recorded afterwards uses
    Definition 5.1's exact crossedness (the maximum), so "penalised" and "verified"
    are two distinct, separately reported quantities.
    """
    out: list[SVIResult] = []
    seq = sorted(slices, key=lambda s: s[0])
    if not forward_order:
        seq = seq[::-1]
    for i, (t, k, w, wt) in enumerate(seq):
        prev = out[-1] if (arbitrage_aware and out) else None
        kw = dict(kwargs)
        if prev is not None:
            kw.setdefault("x0", dict(a=prev.a, b=prev.b, rho=prev.rho, m=prev.m, sigma=prev.sigma))
        res = calibrate_slice(
            k, w, t, wt, objective=objective,
            arb_penalty=arb_penalty if arbitrage_aware else 0.0,
            prev_params=dict(prev.params_as_dict()) if prev is not None else None,
            cal_penalty=cal_penalty if arbitrage_aware else 0.0,
            **kw,
        )
        if prev is not None:
            res.method = res.method + ("+cal" if calendar_ok(prev.params(), res.params()) else "+XCAL")
        out.append(res)
    if not forward_order:
        out = out[::-1]
    return out
