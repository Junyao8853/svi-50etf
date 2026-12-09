# -*- coding: utf-8 -*-
"""Performance metrics, HAC (Newey-West) inference, and multiple-testing control.

The statistical layer is deliberately self-contained — no statsmodels dependency — so
that the exact estimator is inspectable and testable:

* ``newey_west_se``      Bartlett-kernel HAC standard errors with Andrews (1991)
                         automatic bandwidth, or a fixed lag.
* ``hac_regression``     OLS with HAC covariance, including the overlapping-label case
                         that arises when holding periods exceed the sampling interval.
* ``benjamini_hochberg`` / ``holm``  step-up and step-down corrections.
* ``deflated_sharpe``    Bailey & Lopez de Prado's multiple-testing-aware Sharpe ratio.

Everything returns plain floats/arrays so results can be written straight to CSV.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

TRADING_DAYS = 244.0        # SSE ~244 trading days per year over 2016-2026


# --------------------------------------------------------------------------------------
# Performance
# --------------------------------------------------------------------------------------


def drawdown_series(nav: Sequence[float]) -> np.ndarray:
    nav = np.asarray(nav, dtype=float)
    peak = np.maximum.accumulate(nav)
    with np.errstate(invalid="ignore", divide="ignore"):
        return nav / peak - 1.0


def performance_stats(
    returns: Sequence[float],
    nav: Sequence[float] | None = None,
    *,
    freq: float = TRADING_DAYS,
    turnover: Sequence[float] | None = None,
    rf: float = 0.0,
) -> dict:
    """Annualised performance block for a daily return series.

    Sharpe uses the sample standard deviation with ``ddof=1``; ``psr`` is the
    probabilistic Sharpe ratio (Bailey & Lopez de Prado 2012) which penalises short,
    skewed or fat-tailed track records.
    """
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    n = r.size
    if n < 2:
        return dict(n=n, ann_return=np.nan, ann_vol=np.nan, sharpe=np.nan,
                    sortino=np.nan, max_drawdown=np.nan, calmar=np.nan,
                    hit_rate=np.nan, skew=np.nan, kurtosis=np.nan, psr=np.nan,
                    turnover=np.nan)
    mu = float(np.mean(r))
    sd = float(np.std(r, ddof=1))
    downside = r[r < 0]
    dsd = float(np.std(downside, ddof=1)) if downside.size > 1 else np.nan
    ann_ret = (1.0 + mu) ** freq - 1.0 if mu > -1 else np.nan
    ann_vol = sd * math.sqrt(freq)
    sharpe = (mu * freq) / ann_vol if ann_vol > 0 else np.nan
    sortino = (mu * freq) / (dsd * math.sqrt(freq)) if dsd and dsd > 0 else np.nan

    if nav is not None and len(nav) > 1:
        dd = drawdown_series(nav)
        mdd = float(np.min(dd))
    else:
        eq = np.cumprod(1.0 + r)
        mdd = float(np.min(drawdown_series(np.concatenate(([1.0], eq)))))
    calmar = (ann_ret / abs(mdd)) if mdd < 0 else np.nan

    sk = float(pd.Series(r).skew())
    ku = float(pd.Series(r).kurt() + 3.0)
    psr = probabilistic_sharpe(mu / sd if sd > 0 else np.nan, n, sk, ku)
    return dict(
        n=n, ann_return=ann_ret, ann_vol=ann_vol, sharpe=sharpe, sortino=sortino,
        max_drawdown=mdd, calmar=calmar, hit_rate=float(np.mean(r > 0)),
        skew=sk, kurtosis=ku, psr=psr,
        turnover=float(np.mean(np.abs(turnover))) if turnover is not None and len(turnover) else np.nan,
    )


def probabilistic_sharpe(sr: float, n: int, skew: float = 0.0, kurt: float = 3.0) -> float:
    """PSR: P(true SR > 0) given the observed per-period SR, skew and kurtosis."""
    if not np.isfinite(sr) or n < 2 or not np.isfinite(kurt) or kurt <= 1:
        return np.nan
    denom = math.sqrt(max(1e-12, 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr))
    z = sr * math.sqrt(n - 1.0) / denom
    return float(0.5 * (1.0 + math.erf(z / math.sqrt(2.0))))


def deflated_sharpe(sr_obs: float, n: int, n_trials: int, *,
                    skew: float = 0.0, kurt: float = 3.0) -> dict:
    """Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014).

    Corrects the observed per-period Sharpe for (a) the number of trials and
    (b) non-normality of returns.
    """
    if n_trials < 1 or n < 2:
        return dict(sr0=np.nan, dsr=np.nan)
    e = 0.5772156649015329
    gamma = 1.0 - e
    z = (1.0 - gamma) * _norm_ppf(1.0 - 1.0 / n_trials) + \
        gamma * _norm_ppf(1.0 - 1.0 / (n_trials * math.e))
    sr0 = z * math.sqrt(max(1e-12, 1.0 - skew * 0.0 + (kurt - 1.0) / 4.0)) / math.sqrt(n - 1.0)
    dsr = probabilistic_sharpe(sr_obs - sr0, n, skew, kurt)
    return dict(sr0=float(sr0), dsr=float(dsr))


def _norm_ppf(p: float) -> float:
    """Inverse standard normal CDF (Acklam's rational approximation, |err| < 1e-9)."""
    from scipy import special
    return float(special.ndtri(min(max(p, 1e-12), 1 - 1e-12)))


# --------------------------------------------------------------------------------------
# HAC / Newey-West
# --------------------------------------------------------------------------------------


def newey_west_lags(n: int, max_lags: int = 12) -> int:
    """Andrews (1991) automatic bandwidth for a Bartlett kernel.

    ``L = floor(1.1447 * (alpha*T)^{1/3})`` with ``alpha = 4*(rho/(1-rho)^2)`` for an
    AR(1) with first-order autocorrelation ``rho`` — we use the common ``rho=0.5``
    plug-in, which yields ``L ~ 1.1447 * T^{1/3}``.
    """
    l = int(math.floor(1.1447 * (max(n, 1) ** (1.0 / 3.0))))
    return max(1, min(max_lags, l))


def newey_west_se(X: np.ndarray, resid: np.ndarray, XtX_inv: np.ndarray,
                  lags: int) -> np.ndarray:
    """Bartlett-kernel HAC covariance of OLS coefficients."""
    n, k = X.shape
    S = (X * resid[:, None]).T @ (X * resid[:, None])
    for l in range(1, lags + 1):
        w = 1.0 - l / (lags + 1.0)
        Xl = X[l:] * resid[l:, None]
        X0 = X[:-l] * resid[:-l, None]
        G = Xl.T @ X0
        S += w * (G + G.T)
    V = XtX_inv @ S @ XtX_inv
    return np.sqrt(np.maximum(0.0, np.diag(V)))


@dataclass
class HACResult:
    coef: np.ndarray
    se: np.ndarray
    tstat: np.ndarray
    pvalue: np.ndarray
    n: int
    lags: int
    r2: float
    names: list[str]

    def as_rows(self) -> list[dict]:
        out = []
        for i, nm in enumerate(self.names):
            out.append(dict(term=nm, coef=float(self.coef[i]), se=float(self.se[i]),
                            t=float(self.tstat[i]), p=float(self.pvalue[i]),
                            n=self.n, hac_lags=self.lags, r2=self.r2))
        return out


def hac_regression(y: Sequence[float], X: np.ndarray, names: Sequence[str] | None = None,
                   *, lags: int | None = None, max_lags: int = 12,
                   add_const: bool = True) -> HACResult:
    """OLS with Newey-West standard errors.

    ``X`` is a 2-D array of regressors (no constant needed; one is appended).  This is
    the estimator used for every predictive regression in the report, because the
    holding-period returns overlap and therefore carry serial correlation.
    """
    y = np.asarray(y, dtype=float).ravel()
    X = np.atleast_2d(np.asarray(X, dtype=float))
    if X.shape[0] != y.size:
        X = X.T
    ok = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    y, X = y[ok], X[ok]
    if add_const:
        X = np.column_stack([np.ones(X.shape[0]), X])
        nm = ["const"] + list(names or [f"x{i}" for i in range(X.shape[1] - 1)])
    else:
        nm = list(names or [f"x{i}" for i in range(X.shape[1])])
    n, k = X.shape
    if n <= k:
        nan = np.full(k, np.nan)
        return HACResult(nan, nan, nan, nan, n, 0, np.nan, nm)
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    resid = y - X @ beta
    L = lags if lags is not None else min(newey_west_lags(n, max_lags), max(1, n // 4))
    se = newey_west_se(X, resid, XtX_inv, L)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = beta / se
    from scipy import stats
    p = 2.0 * stats.t.sf(np.abs(t), df=max(1, n - k))
    ss_res = float(resid @ resid)
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    return HACResult(beta, se, t, p, n, L, r2, nm)


def hac_mean_tstat(x: Sequence[float], *, lags: int | None = None,
                   max_lags: int = 12) -> tuple[float, float, float, int]:
    """HAC t-test that the mean of ``x`` is zero (the workhorse for return series)."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = x.size
    if n < 3:
        return np.nan, np.nan, np.nan, n
    mu = float(x.mean())
    xc = x - mu
    L = lags if lags is not None else min(newey_west_lags(n, max_lags), max(1, n // 4))
    gamma0 = float(xc @ xc) / n
    s = gamma0
    for l in range(1, L + 1):
        w = 1.0 - l / (L + 1.0)
        g = float(xc[l:] @ xc[:-l]) / n
        s += 2.0 * w * g
    s = max(s, 1e-18)
    se = math.sqrt(s / n)
    t = mu / se
    from scipy import stats
    p = float(2.0 * stats.t.sf(abs(t), df=n - 1))
    return mu, t, p, n


# --------------------------------------------------------------------------------------
# Multiple testing
# --------------------------------------------------------------------------------------


def benjamini_hochberg(pvals: Sequence[float]) -> np.ndarray:
    """BH step-up FDR adjusted q-values (monotone, capped at 1)."""
    p = np.asarray(pvals, dtype=float)
    n = p.size
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(q, 1.0)
    return out


def holm(pvals: Sequence[float]) -> np.ndarray:
    """Holm step-down adjusted p-values (FWER control)."""
    p = np.asarray(pvals, dtype=float)
    n = p.size
    order = np.argsort(p)
    ranked = p[order]
    adj = np.maximum.accumulate(ranked * (n - np.arange(n)))
    out = np.empty(n)
    out[order] = np.minimum(adj, 1.0)
    return out


def apply_multiplicity(df: pd.DataFrame, p_col: str = "p",
                       group_cols: Iterable[str] = ("window",)) -> pd.DataFrame:
    """Attach ``q_bh`` and ``p_holm`` within each pre-registered family.

    The family is defined by ``group_cols`` and fixed in the protocol; families are
    never redefined after seeing which grouping gives the nicest answer.
    """
    df = df.copy()
    group_cols = list(group_cols)
    df["q_bh"] = np.nan
    df["p_holm"] = np.nan
    if not group_cols:
        df["q_bh"] = benjamini_hochberg(df[p_col].to_numpy(float))
        df["p_holm"] = holm(df[p_col].to_numpy(float))
        return df
    for _, idx in df.groupby(group_cols).groups.items():
        sub = df.loc[idx, p_col].to_numpy(float)
        df.loc[idx, "q_bh"] = benjamini_hochberg(sub)
        df.loc[idx, "p_holm"] = holm(sub)
    return df


# --------------------------------------------------------------------------------------
# Bootstrap
# --------------------------------------------------------------------------------------


def stationary_block_bootstrap_index(n: int, block: float, rng: np.random.Generator) -> np.ndarray:
    """Politis-Romano stationary bootstrap index sequence (geometric block lengths)."""
    p = 1.0 / max(2.0, block)
    idx = np.empty(n, dtype=int)
    idx[0] = rng.integers(0, n)
    for i in range(1, n):
        if rng.random() < p:
            idx[i] = rng.integers(0, n)
        else:
            idx[i] = (idx[i - 1] + 1) % n
    return idx


def bootstrap_sharpe_ci(returns: Sequence[float], reps: int = 2000, block: int = 20,
                        seed: int = 20261208, alpha: float = 0.05) -> dict:
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    n = r.size
    if n < 20:
        return dict(sharpe=np.nan, lo=np.nan, hi=np.nan, p_two_sided=np.nan)
    rng = np.random.default_rng(seed)
    freq = TRADING_DAYS
    obs = float(np.mean(r) / np.std(r, ddof=1) * math.sqrt(freq)) if np.std(r, ddof=1) > 0 else np.nan
    stats_ = np.empty(reps)
    for b in range(reps):
        idx = stationary_block_bootstrap_index(n, block, rng)
        s = r[idx]
        sd = np.std(s, ddof=1)
        stats_[b] = np.mean(s) / sd * math.sqrt(freq) if sd > 0 else 0.0
    lo, hi = np.quantile(stats_, [alpha / 2, 1 - alpha / 2])
    p = 2.0 * min(np.mean(stats_ <= 0), np.mean(stats_ >= 0))
    return dict(sharpe=obs, lo=float(lo), hi=float(hi), p_two_sided=float(min(1.0, p)))
