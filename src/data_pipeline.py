# -*- coding: utf-8 -*-
"""Option-chain construction: forward, discount factor, log-moneyness, total variance.

Design principle — everything must be knowable at the trading timestamp
-----------------------------------------------------------------------
Every quantity used by a calibration on day ``d`` is computed **only** from
observations stamped on day ``d`` (the 15:00 SSE close).  No forward-looking
information, no full-sample dividend schedule, no full-sample rate curve.

The forward ``F_t`` is not taken from a vendor.  It is recovered, per expiry, from the
put-call parity that holds on that very day:

    C(K) - P(K) = D_t (F_t - K)        with   D_t = exp(-r_t * tau)

so one weighted regression of ``C-P`` on ``K`` yields both the discount factor
(``-slope``) and the forward (``intercept / discount``, i.e. ``-intercept / slope``).  This is the identity used by
Gatheral-Jacquier (2013, Section 5) and it is immune to stale dividend forecasts.

Known limitation of free SSE data (stated up front, never papered over)
-----------------------------------------------------------------------
The historical per-contract feed carries close and volume only — **no bid, no ask**.
Therefore:

* the paper's "bid vs offered implied volatility" scatter cannot be reproduced from
  this source, and a genuine quoted-spread liquidity filter is impossible;
* liquidity filtering falls back to ``volume > 0`` plus validity of the exchange's own
  settlement price;
* execution frictions are an *explicit, pre-registered parameter* (a multiple of a
  conservatively estimated effective half-spread) rather than observed quotes.  The
  substitution is declared in the report's limitations section and in README.

All log-moneyness ``k`` is measured w.r.t. the parity-implied forward, so that the SVI
slice is written in the same coordinates as the paper.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, special

# --------------------------------------------------------------------------------------
# Black-Scholes
# --------------------------------------------------------------------------------------


def bs_price_norm(k, w, cp: str):
    """Undiscounted option price divided by forward.  ``cp`` in {'C','P'}."""
    k = np.asarray(k, dtype=float)
    w = np.maximum(np.asarray(w, dtype=float), 1e-12)
    sw = np.sqrt(w)
    d1 = -k / sw + 0.5 * sw
    d2 = d1 - sw
    if cp == "C":
        return special.ndtr(d1) - np.exp(k) * special.ndtr(d2)
    return np.exp(k) * special.ndtr(-d2) - special.ndtr(-d1)


def bs_vega_norm(k, w):
    """d(price/F)/d(w) = n(d1) * sqrt(w) / 2."""
    k = np.asarray(k, dtype=float)
    w = np.maximum(np.asarray(w, dtype=float), 1e-12)
    sw = np.sqrt(w)
    d1 = -k / sw + 0.5 * sw
    return np.exp(-0.5 * d1 * d1) / np.sqrt(2.0 * np.pi) * 0.5 * sw


def implied_total_variance(price_norm: float, k: float, cp: str) -> tuple[float, str]:
    """Invert Black-Scholes for total variance ``w`` given a forward-normalised price.

    Returns ``(w, status)`` where status is one of
    ``ok | below_intrinsic | above_bound | tiny_price | no_convergence``.
    Out-of-bracket quotes carry no vol information, so they are *flagged* rather than
    silently dropped or clipped.
    """
    w, st = implied_total_variance_vec(np.array([price_norm]), np.array([k]),
                                       np.array([cp]))
    return float(w[0]), str(st[0])


def implied_total_variance_vec(price_norm, k, cp):
    """Vectorised Black-Scholes inversion — Newton on w with several safeguards.

    Per-quote ``brentq`` costs ~100 us and dominated the whole pipeline; this runs the
    same inversion for an entire slice at once.  Newton is used on ``log w`` so the
    iterate stays positive, guarded by a backward step that keeps the residual
    decreasing and a bisection fallback where Newton stalls.  Results are validated
    against a high-accuracy brentq reference in ``tests/``.
    """
    p = np.asarray(price_norm, dtype=float)
    k = np.asarray(k, dtype=float)
    cp = np.asarray(cp).astype(str)
    n = p.size
    is_call = (cp == "C")
    expk = np.exp(k)

    intrinsic = np.where(is_call, np.maximum(0.0, 1.0 - expk), np.maximum(0.0, expk - 1.0))
    upper = np.where(is_call, 1.0, expk)

    status = np.full(n, "ok", dtype=object)
    bad = ~np.isfinite(p) | (p <= 0)
    status[bad & np.isfinite(p)] = "tiny_price"
    status[bad & ~np.isfinite(p)] = "tiny_price"
    status[p <= intrinsic + 1e-9] = "below_intrinsic"
    status[p >= upper - 1e-9] = "above_bound"
    ok = status == "ok"

    w = np.full(n, np.nan)
    if ok.any():
        kk = k[ok]
        pp = p[ok]
        cc = cp[ok] == "C"
        dn = np.where(cc, 1.0, -1.0)

        def price(wv, kv=None, cv=None):
            # ``kv``/``cv`` default to the full ok-subset; the bisection fallback below
            # passes a further sub-selection, so the closure cannot hard-code kk/cc
            # (mismatched shapes only bite when the fallback fires on a strict subset —
            # which the OTM-only close chain never did, but a full ITM+OTM chain does).
            kv = kk if kv is None else kv
            cv = cc if cv is None else cv
            sw = np.sqrt(np.maximum(wv, 1e-300))
            d1 = -kv / sw + 0.5 * sw
            d2 = d1 - sw
            c = special.ndtr(d1) - np.exp(kv) * special.ndtr(d2)
            q = np.exp(kv) * special.ndtr(-d2) - special.ndtr(-d1)
            return np.where(cv, c, q)

        def vega(wv):
            sw = np.sqrt(np.maximum(wv, 1e-300))
            d1 = -kk / sw + 0.5 * sw
            return np.exp(-0.5 * d1 * d1) / np.sqrt(2.0 * np.pi) * 0.5 * sw

        # bracket
        lo = np.full(kk.size, 1e-8)
        hi = np.full(kk.size, 25.0)
        flo, fhi = price(lo) - pp, price(hi) - pp
        bracket_fail = (flo * fhi) > 0
        if bracket_fail.any():
            status[np.flatnonzero(ok)[bracket_fail]] = "no_convergence"

        x = np.clip(pp * 2.0, 1e-6, 20.0)          # initial guess, refined below
        x = np.where(np.isfinite(x) & (x > 0), x, 0.05)

        for _ in range(80):
            f = price(x) - pp
            v = vega(x)
            with np.errstate(divide="ignore", invalid="ignore"):
                step = f / np.where(v > 1e-14, v, np.nan)
            xn = np.clip(x - step, lo, hi)
            # keep Newton inside the bracket; fall back to bisection on a stalled step
            stall = ~np.isfinite(xn) | (np.abs(xn - x) < 1e-15)
            if stall.all():
                break
            bad_step = ~np.isfinite(step) | (np.abs(step) > 0.5 * x)
            xn = np.where(bad_step, 0.5 * (lo + hi), xn)
            fxn = price(xn) - pp
            # shrink bracket
            hi = np.where(np.sign(fxn) == np.sign(flo), hi, xn)
            lo = np.where(np.sign(fxn) == np.sign(flo), xn, lo)
            x = np.where(np.isfinite(xn), xn, x)

        f = price(x) - pp
        # tighten with bisection where Newton left a residual
        loose = (np.abs(f) > 1e-12) & ~bracket_fail
        if loose.any():
            a, b = lo[loose].copy(), hi[loose].copy()
            kl, cl = kk[loose], cc[loose]
            fa = price(a, kl, cl) - pp[loose]
            for _ in range(100):
                m = 0.5 * (a + b)
                fm = price(m, kl, cl) - pp[loose]
                same = np.sign(fm) == np.sign(fa)
                a = np.where(same, m, a)
                fa = np.where(same, fm, fa)
                b = np.where(same, b, m)
            x = x.copy()
            x[loose] = 0.5 * (a + b)
            f = price(x) - pp

        resolved = (np.abs(f) < 1e-9) & ~bracket_fail
        ww = np.full(kk.size, np.nan)
        ww[resolved] = x[resolved]
        idx_ok = np.flatnonzero(ok)
        w[idx_ok] = ww
        status[idx_ok[~resolved]] = np.where(
            bracket_fail[~resolved], "no_convergence", "no_convergence")

    return w, status


# --------------------------------------------------------------------------------------
# Filters — fixed once, upstream of every result
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ChainFilters:
    """Hard, pre-registered cleaning rules.  Frozen: never tuned per day or per result."""

    min_tau_days: float = 7.0
    max_tau_days: float = 400.0
    max_abs_k: float = 2.0
    fit_abs_k: float = 0.5
    min_volume: float = 0.0
    min_points: int = 8
    otm_only: bool = True
    max_w_ratio: float = 4.0          # |k|-based sanity ceiling on w

    def as_dict(self) -> dict:
        return dict(self.__dict__)


# --------------------------------------------------------------------------------------
# Per-expiry forward
# --------------------------------------------------------------------------------------


def forward_from_parity(calls: pd.DataFrame, puts: pd.DataFrame, tau: float,
                        min_pairs: int = 6, price_col: str = "close") -> dict:
    """Recover ``(F, D, r)`` for one expiry from put-call parity.

    Weighted LS of ``C-P`` on ``K``:  slope ``= -D``,  intercept ``= D*F``.
    Pairs far from ATM are down-weighted because deep-ITM parity is numerically noisy.

    ``price_col`` selects which price column the identity is applied to.  It defaults to
    the close (the calibration snapshot); passing ``"open"`` recovers the *opening*
    forward from the same identity on the opening prints, which is what a trade
    executed at the open has to hedge against.
    """
    j = calls.merge(puts, on="strike", suffixes=("_c", "_p"))
    j = j[(j[f"{price_col}_c"] > 0) & (j[f"{price_col}_p"] > 0)]
    n_pairs = int(len(j))
    empty = dict(forward=np.nan, discount=np.nan, implied_rate=np.nan,
                 n_pairs=n_pairs, n_used=0, residual_rms=np.nan, method="insufficient")
    if n_pairs < min_pairs:
        return empty

    K = j["strike"].to_numpy(float)
    y = (j[f"{price_col}_c"] - j[f"{price_col}_p"]).to_numpy(float)
    scale = max(1e-9, float(np.nanstd(y)))
    wt = np.clip(np.exp(-0.5 * ((y - np.median(y)) / (2.0 * scale)) ** 2), 1e-3, 1.0)

    A = np.column_stack([np.ones_like(K), K])
    sw = np.sqrt(wt)
    coef, *_ = np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)
    b0, b1 = float(coef[0]), float(coef[1])
    if b1 >= 0:
        return {**empty, "method": "bad_slope"}
    D = -b1
    F = b0 / D
    if not (0.2 < D <= 1.5) or not np.isfinite(F) or F <= 0:
        return {**empty, "method": "bad_range"}
    resid = A @ coef - y
    rms = float(np.sqrt(np.average(resid ** 2, weights=wt)))
    r = -np.log(D) / tau if tau > 0 else np.nan
    return dict(forward=float(F), discount=float(D), implied_rate=float(r),
                n_pairs=n_pairs, n_used=n_pairs, residual_rms=rms,
                method="put_call_parity")


# --------------------------------------------------------------------------------------
# One expiry -> one slice
# --------------------------------------------------------------------------------------


def build_slice(calls: pd.DataFrame, puts: pd.DataFrame, tau: float,
                filters: ChainFilters) -> tuple[pd.DataFrame, dict]:
    """Turn one expiry's raw chain into a calibration-ready smile."""
    fwd = forward_from_parity(calls, puts, tau)
    meta = dict(tau=float(tau), **fwd)
    if not np.isfinite(fwd["forward"]):
        meta.update(n_points=0, status="no_forward")
        return pd.DataFrame(), meta

    F, D = fwd["forward"], fwd["discount"]
    cp = pd.concat([calls.assign(option_type="C"), puts.assign(option_type="P")],
                   ignore_index=True)
    cp["k"] = np.log(cp["strike"] / F)
    cp["price_norm"] = cp["close"] / (F * D)     # forward-normalised, undiscounted

    if filters.min_volume > 0:
        cp = cp[cp["volume"].fillna(0) >= filters.min_volume]
    if filters.otm_only:
        keep = ((cp["option_type"] == "C") & (cp["k"] >= 0)) | \
               ((cp["option_type"] == "P") & (cp["k"] < 0))
        cp = cp[keep]

    cp = cp[np.abs(cp["k"]) <= filters.max_abs_k]
    cp = cp.sort_values("k").drop_duplicates(subset=["k"], keep="first")
    if not len(cp):
        meta.update(n_points=0, status="no_forward")
        return pd.DataFrame(), meta

    w, st = implied_total_variance_vec(
        cp["price_norm"].to_numpy(float), cp["k"].to_numpy(float),
        cp["option_type"].to_numpy())
    cp["w"] = w
    cp["iv_status"] = st
    cp = cp[np.isfinite(cp["w"]) & (cp["w"] > 1e-8)]
    # model-free sanity: Lee's bound gives w(k) <~ 2|k| for large |k|
    cp = cp[cp["w"] <= 2.0 * np.abs(cp["k"]) + filters.max_w_ratio]

    cp["t"] = tau
    cp["iv"] = np.sqrt(cp["w"] / tau)
    cp["mid"] = cp["close"]
    cp["vega"] = bs_vega_norm(cp["k"].to_numpy(float), cp["w"].to_numpy(float))
    meta["n_points"] = int(len(cp))
    meta["status"] = "ok" if len(cp) >= filters.min_points else "too_few_points"
    return cp.reset_index(drop=True), meta


# --------------------------------------------------------------------------------------
# Panel assembly
# --------------------------------------------------------------------------------------


def merge_quotes(univ: pd.DataFrame, contracts: pd.DataFrame,
                 ohlc_dir: Path, *, apply_filters: bool = True) -> pd.DataFrame:
    """Join the exchange IV/Greeks table with per-contract close and volume.

    ``apply_filters=False`` keeps rows that have no matching price row (``close`` NaN)
    and non-positive closes.  The dataset builder needs that raw form to report an
    honest cleaning funnel: if this function silently dropped those rows, the funnel's
    first row would no longer reconcile with the exchange row count.
    """
    ohlc_dir = Path(ohlc_dir)
    univ = univ.copy()
    # The exchange tables arrive with upper-case names; normalise once here so every
    # downstream module can rely on one schema.
    univ = univ.rename(columns={
        "CONTRACT_ID": "contract_id", "SECURITY_ID": "security_id",
        "TRADE_DATE": "trade_date_xt", "IMPLC_VOLATLTY": "iv_sse",
        "DELTA_VALUE": "delta_sse", "VEGA_VALUE": "vega_sse",
        "THETA_VALUE": "theta_sse", "GAMMA_VALUE": "gamma_sse", "RHO_VALUE": "rho_sse",
        "CONTRACT_SYMBOL": "contract_symbol",
    })
    recs = []
    for f in sorted(ohlc_dir.glob("*.parquet")):
        d = pd.read_parquet(f)
        d["security_id"] = int(f.stem)
        recs.append(d[["security_id", "date", "close", "volume"]])
    if not recs:
        raise FileNotFoundError(f"no per-contract files under {ohlc_dir}")
    px = pd.concat(recs, ignore_index=True)
    px["date"] = pd.to_datetime(px["date"])
    # Defensive de-duplication: the price feed is known to repeat whole date ranges
    # verbatim.  A duplicated (security_id, date) key would fan out the merge and
    # inflate every downstream quote count, so collapse it here even if the cache on
    # disk was written before the fetch-side fix existed.
    n_px = len(px)
    px = px.drop_duplicates(subset=["security_id", "date"], keep="first")
    if len(px) != n_px:
        print(f"[pipeline] dropped {n_px - len(px):,} duplicate price rows", flush=True)

    df = univ.copy()
    df["security_id"] = df["security_id"].astype(int)
    # Join on (contract_id, security_id), NOT contract_id alone.  On a dividend
    # adjustment the SSE re-codes one instrument (M -> A, new strike) while keeping its
    # security id, and may simultaneously re-list a fresh contract under the old M code
    # with a new security id.  A single-key join would bind the adjusted instrument's
    # prices to the newly listed one; the composite key is the only correct mapping.
    key = ["contract_id", "security_id"]
    cat = contracts[["contract_id", "security_id", "strike", "expiry", "cp", "root",
                     "raw_strike", "strike_ratio"]].copy()
    cat["security_id"] = cat["security_id"].astype(int)
    df = df.merge(cat, on=key, how="inner")
    df = df.merge(px, left_on=["security_id", "trade_date"],
                  right_on=["security_id", "date"], how="left")
    df["tau"] = (df["expiry"] - df["trade_date"]).dt.days / 365.0
    for c in ("strike", "close", "volume"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    if not apply_filters:
        return df
    df = df.dropna(subset=["strike", "close"])
    return df[(df["close"] > 0) & (df["tau"] > 0)]


def assemble_daily_chains(
    df: pd.DataFrame,
    filters: ChainFilters,
    *,
    start: str | None = None,
    end: str | None = None,
    roots: list[str] | None = None,
    verbose: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build one SVI-ready slice per ``(day, expiry, root)``.

    Returns ``(panel_long, slice_meta)``.  ``slice_meta`` keeps every rejected expiry and
    the reason, so the sample selection is auditable rather than implicit.
    """
    d = df.copy()
    if start:
        d = d[d["trade_date"] >= pd.Timestamp(start)]
    if end:
        d = d[d["trade_date"] <= pd.Timestamp(end)]
    if roots:
        d = d[d["root"].isin(roots)]
    days = d["tau"] * 365.0
    d = d[(days >= filters.min_tau_days) & (days <= filters.max_tau_days)]

    slices, metas = [], []
    groups = d.groupby(["trade_date", "expiry", "root"], sort=True)
    n = len(groups)
    if verbose:
        print(f"[pipeline] {n} (day, expiry, root) groups", flush=True)
    for i, ((day, expiry, root), g) in enumerate(groups, 1):
        calls = g.loc[g["cp"] == "C", ["strike", "close", "volume"]]
        puts = g.loc[g["cp"] == "P", ["strike", "close", "volume"]]
        sl, meta = build_slice(calls, puts, float(g["tau"].iloc[0]), filters)
        meta.update(trade_date=day, expiry=expiry, root=root, n_raw=int(len(g)))
        metas.append(meta)
        if len(sl):
            sl["trade_date"] = day
            sl["expiry"] = expiry
            sl["root"] = root
            slices.append(sl)
        if verbose and i % 3000 == 0:
            print(f"[pipeline]   {i}/{n} -> kept {len(slices)}", flush=True)

    panel = pd.concat(slices, ignore_index=True) if slices else pd.DataFrame()
    meta_df = pd.DataFrame(metas)
    return panel, meta_df


def tenor_bucket(tau_years: float) -> str:
    days = tau_years * 365.0
    if days < 45:
        return "1_short"
    if days < 120:
        return "2_medium"
    return "3_long"
