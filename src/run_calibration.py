# -*- coding: utf-8 -*-
"""Drive SVI calibration across the whole panel and archive every slice.

This is the script that produces ``results/tables/calibration_slices.csv`` — one row
per (day, expiry) with the parameters, the fit errors, and the no-arbitrage verdict.
Every downstream table in the report is derived from that file, so a reader can
re-derive any figure from first principles.

Usage
-----
    python src/run_calibration.py --start 2016-01-04 --end 2017-12-29 --tag anchor
    python src/run_calibration.py --start 2018-01-02 --end 2026-12-07 --tag oos
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

import data_pipeline as DP            # noqa: E402
import svi_calibration as SC          # noqa: E402

ROOT = SRC.parent
CACHE = ROOT / "cache"
OUT = ROOT / "results" / "tables"
OUT.mkdir(parents=True, exist_ok=True)


def load_protocol() -> dict:
    import yaml
    with open(ROOT / "configs" / "protocol.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def weights_for(panel: pd.DataFrame, scheme: str) -> np.ndarray | None:
    if scheme == "equal":
        return None
    if scheme == "vega":
        v = panel["vega"].to_numpy(float)
        v = np.where(np.isfinite(v) & (v > 0), v, 0.0)
        return v if v.sum() > 0 else None
    raise ValueError(scheme)


def calibrate_panel(
    panel: pd.DataFrame,
    *,
    objective: str = "iv",
    weighting: str = "vega",
    arbitrage_aware: bool = True,
    calendar_penalty: float = 1e3,
    butterfly_penalty: float = 0.0,
    fit_abs_k: float = 0.5,
    min_points: int = 8,
    model: str = "raw_svi",
    initial_guess: str = "moment",
    bounds: dict | None = None,
    verbose: bool = True,
    progress_every: int = 1000,
) -> pd.DataFrame:
    """Calibrate every slice in ``panel`` and return a tidy result table."""
    rows: list[dict] = []
    groups = list(panel.groupby(["trade_date", "expiry"], sort=True))
    n = len(groups)
    if verbose:
        print(f"[calib] {n} slices  objective={objective} weights={weighting} "
              f"arb={arbitrage_aware} model={model}", flush=True)
    t0 = time.time()

    for i, ((day, expiry), g) in enumerate(groups, 1):
        sub = g[np.abs(g["k"]) <= fit_abs_k]
        if len(sub) < min_points:
            rows.append(dict(trade_date=day, expiry=expiry, status="too_few_points",
                             n_points=int(len(sub)), t=float(g["t"].iloc[0]),
                             forward=float("nan")))
            continue
        k = sub["k"].to_numpy(float)
        w = sub["w"].to_numpy(float)
        t = float(sub["t"].iloc[0])
        wt = weights_for(sub, weighting)

        try:
            if model == "quasi_explicit_svi":
                res = SC.calibrate_slice_quasi_explicit(
                    k, w, t, wt, bounds=bounds,
                    forward=float(g["forward"].iloc[0]) if "forward" in g else np.nan)
            else:
                kw = {}
                if initial_guess == "de":
                    kw["global_search"] = True
                res = SC.calibrate_slice(
                    k, w, t, wt, objective=objective, bounds=bounds,
                    arb_penalty=butterfly_penalty,
                    k_pen_grid=np.linspace(min(-0.8, k.min()), max(0.8, k.max()), 321),
                    **kw)
        except Exception as e:  # noqa: BLE001
            rows.append(dict(trade_date=day, expiry=expiry, status=f"error:{type(e).__name__}",
                             n_points=int(len(sub)), t=t))
            continue

        d = dict(trade_date=day, expiry=expiry, status="ok", n_points=res.n_points,
                 t=t, forward=float(g["forward"].iloc[0]) if "forward" in g else np.nan,
                 a=res.a, b=res.b, rho=res.rho, m=res.m, sigma=res.sigma,
                 rmse_vol=res.rmse_vol, mae_vol=res.mae_vol,
                 rmse_price=res.rmse_price, mae_price=res.mae_price,
                 g_min=res.g_min, butterfly_ok=res.butterfly_ok, lee_ok=res.lee_ok,
                 w_min=res.w_min, atm_var=res.atm_var, atm_skew=res.atm_skew,
                 atm_curv=res.atm_curv, put_slope=res.put_slope, call_slope=res.call_slope,
                 converged=res.converged, method=res.method,
                 root=str(g["root"].iloc[0]) if "root" in g else "")
        rows.append(d)
        if verbose and i % progress_every == 0:
            el = time.time() - t0
            print(f"[calib]   {i}/{n}  {el:.0f}s  eta {el / i * (n - i):.0f}s", flush=True)

    df = pd.DataFrame(rows)
    if verbose:
        print(f"[calib] done in {time.time() - t0:.0f}s", flush=True)
    return df


def add_calendar_diagnostics(df: pd.DataFrame, kmin=-1.0, kmax=1.0) -> pd.DataFrame:
    """Mark slices whose fitted curve crosses the previous maturity's curve.

    Calendar arbitrage is a *surface* property, so it must be evaluated after all
    slices of a day exist.  Uses the paper's Definition 5.1 crossedness.
    """
    out = []
    for day, g in df[df["status"] == "ok"].groupby("trade_date"):
        g = g.sort_values("expiry")
        prev = None
        for _, r in g.iterrows():
            rec = r.to_dict()
            if prev is None:
                rec["crossedness_prev"] = 0.0
                rec["calendar_ok"] = True
            else:
                try:
                    c = SC.crossedness(
                        (prev["a"], prev["b"], prev["rho"], prev["m"], prev["sigma"]),
                        (r["a"], r["b"], r["rho"], r["m"], r["sigma"]),
                        kmin=kmin, kmax=kmax)
                except Exception:  # noqa: BLE001
                    c = np.nan
                rec["crossedness_prev"] = c
                rec["calendar_ok"] = bool(np.isfinite(c) and c <= 1e-8)
            out.append(rec)
            prev = r
    return pd.DataFrame(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    ap.add_argument("--tag", default="all")
    ap.add_argument("--objective", default=None)
    ap.add_argument("--weighting", default=None)
    ap.add_argument("--model", default="raw_svi")
    ap.add_argument("--arbitrage-aware", dest="arb", action="store_true", default=None)
    ap.add_argument("--no-arbitrage-aware", dest="arb", action="store_false")
    ap.add_argument("--butterfly-penalty", type=float, default=None)
    ap.add_argument("--initial-guess", default="moment")
    ap.add_argument("--limit-slices", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    proto = load_protocol()
    cal = proto["calibration"]
    filt = proto["filters"]

    objective = args.objective or cal["objective"]
    weighting = args.weighting or cal["weighting"]
    arb = cal["arbitrage_aware"] if args.arb is None else args.arb
    bpen = cal["butterfly_penalty"] if args.butterfly_penalty is None else args.butterfly_penalty

    filters = DP.ChainFilters(
        min_tau_days=filt["min_tau_days"], max_tau_days=filt["max_tau_days"],
        max_abs_k=filt["max_abs_k"], fit_abs_k=filt["fit_abs_k"],
        min_volume=filt["min_volume"], min_points=filt["min_points"],
        otm_only=filt["otm_only"], max_w_ratio=filt["max_w_ratio"],
    )

    contracts = pd.read_csv(CACHE / "contracts.csv", parse_dates=["expiry"])
    frames = [pd.read_parquet(f) for f in sorted((CACHE / "universe").glob("*.parquet"))]
    univ = pd.concat(frames, ignore_index=True)
    univ["trade_date"] = pd.to_datetime(univ["trade_date"])
    available = {int(p.stem) for p in (CACHE / "ohlc").glob("*.parquet")}
    have_all = set(univ["SECURITY_ID"].astype(int).unique()).issubset(available)
    print(f"[load] universe rows={len(univ)} contracts={len(contracts)} "
          f"price files={len(available)} complete={have_all}", flush=True)

    df = DP.merge_quotes(univ, contracts, CACHE / "ohlc")
    df = df.dropna(subset=["close"])
    if args.start:
        df = df[df["trade_date"] >= pd.Timestamp(args.start)]
    if args.end:
        df = df[df["trade_date"] <= pd.Timestamp(args.end)]
    panel, meta = DP.assemble_daily_chains(
        df, filters, start=args.start, end=args.end, roots=[proto["asset"]["option_root"]])
    print(f"[load] panel rows={len(panel)} slices={panel.groupby(['trade_date','expiry']).ngroups if len(panel) else 0}", flush=True)
    print(f"[load] reject reasons:\n{meta['status'].value_counts().to_string()}", flush=True)

    if args.limit_slices:
        keep = sorted(panel["trade_date"].unique())[: args.limit_slices]
        panel = panel[panel["trade_date"].isin(keep)]

    res = calibrate_panel(
        panel, objective=objective, weighting=weighting, arbitrage_aware=arb,
        calendar_penalty=cal["calendar_penalty"], butterfly_penalty=bpen,
        fit_abs_k=filt["fit_abs_k"], min_points=filt["min_points"], model=args.model,
        initial_guess=args.initial_guess, bounds=cal["bounds"])

    ok = res[res["status"] == "ok"].copy()
    if len(ok):
        ok = add_calendar_diagnostics(ok)
        res = res.merge(ok[["trade_date", "expiry", "crossedness_prev", "calendar_ok"]],
                        on=["trade_date", "expiry"], how="left")

    name = args.out or f"calibration_slices_{args.tag}.csv"
    path = OUT / name
    res.to_csv(path, index=False)
    meta.to_csv(OUT / f"slice_selection_{args.tag}.csv", index=False)
    print(f"[write] {path}  ({len(res)} rows)", flush=True)

    a = res[res["status"] == "ok"]
    if len(a):
        print(f"[summary] ok={len(a)} median RMSE(vol)={a['rmse_vol'].median():.5f} "
              f"butterfly_ok={a['butterfly_ok'].mean():.3f} calendar_ok={a['calendar_ok'].mean():.3f} "
              f"lee_ok={a['lee_ok'].mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
