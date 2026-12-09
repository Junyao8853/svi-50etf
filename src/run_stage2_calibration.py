# -*- coding: utf-8 -*-
"""Stage 2 deliverables: calibrate every slice, then audit fit quality and static
no-arbitrage (butterfly / calendar / Lee bound).

Outputs (under ``results/``).  With ``--tag full`` (the default) the names are the
canonical ones; any other tag appends ``_<tag>`` so a sensitivity run never overwrites
the primary result::

    tables/svi_calibrated_params.csv        one row per (day, expiry): the five raw-SVI
                                            parameters, fit errors, smile greeks, SVI-JW
                                            parameters, parameter S.E.s, every
                                            no-arbitrage verdict
    tables/svi_calibrated_params.parquet    the same, memory-efficient twin
    tables/svi_jw_params.csv                SVI-JW v_t / psi_t / p_t / c_t (eq. 3.5)
    tables/calibration_diagnostics.csv      per-slice RMSE / MAE / max error / runtime
    tables/arbitrage_diagnostics.csv        per-slice butterfly + Lee verdicts
    tables/calendar_arbitrage_pairs.csv     per (day, adjacent expiry pair) crossedness
    tables/no_arbitrage_violation_summary.csv  headline rates by window / tenor bucket
    meta/calibration_manifest.json          protocol echo, counts, hashes, runtimes

Concurrency is organised by day, not by slice
---------------------------------------------
The paper's recipe (Section 5.2) fits a *surface*: the slice at ``t_j`` carries a penalty
for crossing the already-fitted slice at ``t_(j-1)``.  Slices within one day are therefore
sequentially dependent, so the unit of parallelism is ``(day)``.  Each worker walks its
day's expiries in increasing maturity.  Rows are sorted before writing, so the output is
byte-identical for any pool size.

Three nested verification windows, reported separately
------------------------------------------------------
50ETF quotes stop at ``|k| ~ 0.44``; anything beyond is SVI extrapolation.  Collapsing the
three windows into one "violation rate" would hide exactly the number a reviewer needs:

* ``inrange`` — quoted strikes +5%.  The only region where a violation is a statement
  about observable prices.
* ``check``   — ``|k| <= 1``, the paper's own plotting range.
* ``wide``    — ``|k| <= 3``, pure wing extrapolation.

Same idea for calendar arbitrage, which needs two numbers rather than one:

* **penalty support** — the union of the two slices' quoted strikes + 5%.  This is where
  the constraint can actually be enforced without asking a slice to chase an unsupported
  wing (see ``CAL_MIN_OVERLAP``).
* **verification** — crossedness is searched and probed out to ``|k| <= 3`` with the probe
  points clamped to that window, so the number reported describes a window that was
  actually inspected.  In-range crossedness is reported next to it.

Usage
-----
    python src/run_stage2_calibration.py                          # primary, full panel
    python src/run_stage2_calibration.py --tag nopen --calendar-penalty 0
    python src/run_stage2_calibration.py --limit-days 20          # smoke test
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

import svi_calibration as SC  # noqa: E402

ROOT = SRC.parent
TAB = ROOT / "results" / "tables"
META = ROOT / "results" / "meta"
TAB.mkdir(parents=True, exist_ok=True)
META.mkdir(parents=True, exist_ok=True)

G_WIDE = np.linspace(-3.0, 3.0, 1201)
G_CHECK = np.linspace(-1.0, 1.0, 801)

# Calendar-arbitrage search / verification windows.  Crossings are searched out to
# |k| = 3 (where the wings are pure extrapolation) and reported on three windows, but
# the *penalty* is applied where the constraint is data-relevant: the union of the two
# slices' quoted strike ranges plus a small buffer.  Penalising a short-dated slice's
# extrapolated wing forces the next maturity to chase a number no quote supports, which
# shows up as 30+ vol-point RMSE blow-ups (probed: |k| <= 1.5 penalty).
CAL_SEARCH_WINDOW = 3.0
# Minimum overlap for the calendar penalty to act on the quoted intersection; below it
# the two smiles share too little strike range and the union is used instead.
CAL_MIN_OVERLAP = 0.05


# --------------------------------------------------------------------------------------
# One trading day
# --------------------------------------------------------------------------------------


def _fit_day(task: tuple) -> list[dict]:
    """Calibrate every expiry of one trading day, shortest maturity first.

    Module-level so it pickles into a process pool.
    """
    (day, model, objective, weighting, bounds, butterfly_penalty, cal_penalty,
     slices) = task

    rows: list[dict] = []
    prev = None
    prev_kr = None
    for (expiry, t, k_arr, w_arr, vega_arr) in slices:
        k = np.asarray(k_arr, dtype=float)
        w = np.asarray(w_arr, dtype=float)
        vega = np.asarray(vega_arr, dtype=float)
        wt = vega if weighting == "vega" else None
        kmin, kmax = float(k.min()), float(k.max())

        base = dict(trade_date=day, expiry=expiry, model=model, t=float(t),
                    t_days=float(t) * 365.0, n_points=int(k.size),
                    k_min=kmin, k_max=kmax, status="ok")

        t0 = time.perf_counter()
        if prev is not None:
            # Penalty support = the *overlap* of what the two slices actually quote.
            # Rationale: w_short(k) <= w_long(k) is a statement about observable prices
            # only where both slices have quotes.  Penalising over the union (or worse,
            # |k| <= 1.5) forces the next maturity above the previous slice's
            # *extrapolated* wing, and that is what produced 30-vol-point RMSE blow-ups
            # on ~1.6% of slices (probed: union support, p99 552 bp).
            lo = max(prev_kr[0], kmin)
            hi = min(prev_kr[1], kmax)
            if hi - lo < CAL_MIN_OVERLAP:   # no usable overlap -> fall back to the union
                lo, hi = min(prev_kr[0], kmin), max(prev_kr[1], kmax)
            pen_grid = np.linspace(lo, hi, 241)
        else:
            pen_grid = np.linspace(-1.0, 1.0, 121)
        try:
            res = SC.calibrate_slice(
                k, w, float(t), wt, objective=objective, bounds=bounds,
                arb_penalty=butterfly_penalty,
                k_pen_grid=pen_grid,
                prev_params=prev.params_as_dict() if prev is not None else None,
                cal_penalty=cal_penalty if prev is not None else 0.0,
                forward=np.nan)
        except Exception as exc:  # noqa: BLE001
            rows.append({**base, "status": f"error:{type(exc).__name__}",
                         "runtime_ms": (time.perf_counter() - t0) * 1000.0})
            prev, prev_kr = None, None
            continue
        base["runtime_ms"] = (time.perf_counter() - t0) * 1000.0

        p = res.params_as_dict()
        w_fit = SC.svi_raw_w(k, **p)
        sig_obs = np.sqrt(np.maximum(w / float(t), 1e-12))
        sig_fit = np.sqrt(np.maximum(w_fit / float(t), 1e-12))
        err = sig_fit - sig_obs

        gm_in = float(np.nanmin(SC.svi_g(np.linspace(kmin - 0.05, kmax + 0.05, 401), **p)))
        gm_chk = float(np.nanmin(SC.svi_g(G_CHECK, **p)))
        gm_wid = float(np.nanmin(SC.svi_g(G_WIDE, **p)))

        jw = SC.svi_jw(0.0, t=float(t), **p)
        eff = SC.svi_effective(0.0, **p)

        base.update(
            **p,
            rmse_vol=float(np.sqrt(np.mean(err ** 2))),
            mae_vol=float(np.mean(np.abs(err))),
            max_abs_err_vol=float(np.max(np.abs(err))) if err.size else np.nan,
            rmse_price=res.rmse_price,
            mae_price=res.mae_price,
            objective_value=res.objective_value,
            converged=bool(res.converged),
            opt_status=int(res.opt_status),
            nit=int(res.nit),
            method=res.method,
            g_min_inrange=gm_in, g_min_check=gm_chk, g_min_wide=gm_wid,
            butterfly_ok_inrange=bool(gm_in >= -1e-9),
            butterfly_ok_check=bool(gm_chk >= -1e-9),
            butterfly_ok_wide=bool(gm_wid >= -1e-9),
            lee_ok=bool(res.lee_ok),
            lee_slope=float(res.b * (1.0 + abs(res.rho))),
            w_min=float(res.w_min),
            w_min_positive=bool(res.w_min > 0),
            atm_var=eff["atm_var"], atm_skew=eff["atm_skew"], atm_curv=eff["atm_curv"],
            atm_total_vol=float(np.sqrt(max(eff["atm_var"], 0.0))),
            put_slope=eff["put_slope"], call_slope=eff["call_slope"],
            jw_v_t=jw["v_t"], jw_psi_t=jw["psi_t"], jw_p_t=jw["p_t"],
            jw_c_t=jw["c_t"], jw_v_tilde_t=jw["v_tilde_t"],
            se_a=res.se_a, se_b=res.se_b, se_rho=res.se_rho, se_m=res.se_m,
            se_sigma=res.se_sigma, cond_jtj=res.cond_jtj,
            rel_se_rho=(float(res.se_rho / max(1e-12, abs(res.rho)))
                        if np.isfinite(res.se_rho) else np.nan),
            rel_se_m=(float(res.se_m / max(1e-12, abs(res.m)))
                      if np.isfinite(res.se_m) else np.nan),
            rel_se_sigma=(float(res.se_sigma / max(1e-12, abs(res.sigma)))
                          if np.isfinite(res.se_sigma) else np.nan),
        )

        if prev is None:
            base.update(crossedness_prev=0.0, crossedness_inrange_prev=0.0,
                        calendar_ok=True, is_shortest_expiry=True)
        else:
            try:
                c_prev = SC.crossedness(prev.params(), res.params(),
                                        kmin=-CAL_SEARCH_WINDOW,
                                        kmax=CAL_SEARCH_WINDOW,
                                        clamp=(-CAL_SEARCH_WINDOW, CAL_SEARCH_WINDOW))
            except Exception:  # noqa: BLE001
                c_prev = np.nan
            lo, hi = max(prev_kr[0], kmin), min(prev_kr[1], kmax)
            if hi - lo > 0.05:
                try:
                    c_in = SC.crossedness(prev.params(), res.params(),
                                          kmin=lo, kmax=hi, clamp=(lo, hi))
                except Exception:  # noqa: BLE001
                    c_in = np.nan
            else:
                c_in = np.nan
            base.update(crossedness_prev=c_prev, crossedness_inrange_prev=c_in,
                        calendar_ok=bool(np.isfinite(c_prev) and c_prev <= 1e-8),
                        is_shortest_expiry=False)

        rows.append(base)
        prev, prev_kr = res, (kmin, kmax)

    return rows


# --------------------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------------------


def window_of(day, windows: dict) -> str:
    """Map a trading date to the pre-registered window/regime name.

    ``protocol.yaml`` nests the sub-regimes under ``windows.regimes``; flatten first so a
    date belongs to exactly one name, with the broad anchor/oos pair checked last (they
    overlap the regimes by construction).
    """
    d = pd.Timestamp(day).normalize()
    regimes = windows.get("regimes", {})
    for name, w in regimes.items():
        if pd.Timestamp(w["start"]) <= d <= pd.Timestamp(w["end"]):
            return name
    for name in ("anchor", "oos"):
        w = windows.get(name)
        if w and pd.Timestamp(w["start"]) <= d <= pd.Timestamp(w["end"]):
            return name
    return "outside"


def period_of(day, windows: dict) -> str:
    """Coarse pre-registered split: ``anchor`` (first two years) vs ``oos`` (rest)."""
    d = pd.Timestamp(day).normalize()
    w = windows.get("anchor")
    if w and pd.Timestamp(w["start"]) <= d <= pd.Timestamp(w["end"]):
        return "anchor"
    return "oos"


def summarise(params: pd.DataFrame, windows: dict) -> pd.DataFrame:
    p = params[params["status"] == "ok"].copy()
    p["window"] = p["trade_date"].map(lambda d: window_of(d, windows))
    p["period"] = p["trade_date"].map(lambda d: period_of(d, windows))
    p["tau_bucket"] = pd.cut(p["t_days"], [0, 30, 60, 91, 180, 400],
                             labels=["1_1-30d", "2_31-60d", "3_61-91d",
                                     "4_92-180d", "5_181-400d"])
    rows = []
    scopes = [("ALL", p)]
    scopes += [(f"period:{v}", g) for v, g in p.groupby("period")]
    scopes += [(f"win:{w}", g) for w, g in p.groupby("window")]
    scopes += [(f"tau:{b}", g) for b, g in p.groupby("tau_bucket", observed=True)]
    for label, sub in scopes:
        for model, g in sub.groupby("model"):
            pairs = g[~g["is_shortest_expiry"]]
            rows.append(dict(
                scope=label, model=model, n_slices=int(len(g)),
                n_days=int(g["trade_date"].nunique()),
                rmse_vol_median=float(g["rmse_vol"].median()),
                rmse_vol_mean=float(g["rmse_vol"].mean()),
                rmse_vol_p90=float(g["rmse_vol"].quantile(0.90)),
                rmse_vol_p99=float(g["rmse_vol"].quantile(0.99)),
                rmse_vol_median_bp=float(g["rmse_vol"].median() * 1e4),
                mae_vol_median=float(g["mae_vol"].median()),
                rmse_price_median=float(g["rmse_price"].median()),
                butterfly_viol_inrange=float((~g["butterfly_ok_inrange"]).mean()),
                butterfly_viol_check=float((~g["butterfly_ok_check"]).mean()),
                butterfly_viol_wide=float((~g["butterfly_ok_wide"]).mean()),
                g_min_inrange_p01=float(g["g_min_inrange"].quantile(0.01)),
                lee_violation_rate=float((~g["lee_ok"]).mean()),
                w_min_negative_rate=float((~g["w_min_positive"]).mean()),
                converged_rate=float(g["converged"].mean()),
                calendar_violation_rate=float((~pairs["calendar_ok"]).mean()) if len(pairs) else np.nan,
                calendar_violation_rate_inrange=(
                    float((pairs["crossedness_inrange_prev"].dropna() > 1e-8).mean())
                    if pairs["crossedness_inrange_prev"].notna().any() else np.nan),
                calendar_violation_rate_material=(
                    float((pairs["crossedness_prev"] > 1e-5).mean()) if len(pairs) else np.nan),
                crossedness_p50=float(pairs["crossedness_prev"].median()) if len(pairs) else np.nan,
                crossedness_p95=float(pairs["crossedness_prev"].quantile(0.95)) if len(pairs) else np.nan,
                crossedness_max=float(pairs["crossedness_prev"].max()) if len(pairs) else np.nan,
                n_calendar_pairs=int(len(pairs)),
                median_runtime_ms=float(g["runtime_ms"].median()),
            ))
    return pd.DataFrame(rows)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(TAB / "cleaned_option_surface_data.csv"))
    ap.add_argument("--models", default="raw_svi")
    ap.add_argument("--objective", default=None)
    ap.add_argument("--weighting", default=None)
    ap.add_argument("--butterfly-penalty", type=float, default=None)
    ap.add_argument("--calendar-penalty", type=float, default=None)
    ap.add_argument("--limit-days", type=int, default=0)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--tag", default="full")
    ap.add_argument("--reuse-raw", action="store_true",
                    help="skip fitting and rebuild the report from _raw_fits<tag>.parquet")
    args = ap.parse_args()

    import yaml
    proto = yaml.safe_load(open(ROOT / "configs" / "protocol.yaml", encoding="utf-8"))
    cal_cfg = proto["calibration"]
    objective = args.objective or cal_cfg["objective"]
    weighting = args.weighting or cal_cfg["weighting"]
    bpen = cal_cfg["butterfly_penalty"] if args.butterfly_penalty is None else args.butterfly_penalty
    cpen = cal_cfg["calendar_penalty"] if args.calendar_penalty is None else args.calendar_penalty
    bounds = {k: tuple(v) for k, v in cal_cfg["bounds"].items()}
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    suffix = "" if args.tag == "full" else f"_{args.tag}"

    panel = pd.read_csv(args.data, parse_dates=["trade_date", "expiry"])
    panel = panel[np.abs(panel["k"]) <= proto["filters"]["fit_abs_k"]]
    panel = panel[panel.groupby(["trade_date", "expiry"])["k"].transform("size")
                  >= proto["filters"]["min_points"]]
    if args.limit_days:
        keep = sorted(panel["trade_date"].unique())[: args.limit_days]
        panel = panel[panel["trade_date"].isin(keep)]
    print(f"[load] {len(panel):,} quotes  "
          f"{panel.groupby(['trade_date', 'expiry']).ngroups:,} slices  "
          f"{panel['trade_date'].nunique():,} days", flush=True)

    tasks = []
    for day, gd in panel.groupby("trade_date", sort=True):
        slices = []
        for expiry, g in gd.groupby("expiry", sort=True):
            slices.append((expiry, float(g["tau"].iloc[0]),
                           g["k"].to_numpy(), g["w"].to_numpy(), g["vega"].to_numpy()))
        slices.sort(key=lambda s: s[1])
        for model in models:
            tasks.append((day, model, objective, weighting, bounds, bpen, cpen, slices))
    print(f"[todo] {len(tasks):,} day tasks  models={models}  "
          f"cal_penalty={cpen}  bfly_penalty={bpen}", flush=True)

    workers = args.workers or max(1, (os.cpu_count() or 2) - 1)
    t0 = time.time()
    rows: list[dict] = []

    ck = TAB / f"_raw_fits{suffix}.parquet"
    if args.reuse_raw and ck.exists():
        print(f"[fit] reusing {ck.name}", flush=True)
        params = pd.read_parquet(ck)
    else:
        if workers > 1:
            import multiprocessing as mp
            with mp.Pool(workers) as pool:
                for i, part in enumerate(pool.imap_unordered(_fit_day, tasks, chunksize=8), 1):
                    rows.extend(part)
                    if i % 200 == 0:
                        el = time.time() - t0
                        print(f"[fit] {i}/{len(tasks)} days  {el:.0f}s  "
                              f"eta {el / i * (len(tasks) - i):.0f}s", flush=True)
        else:
            for tk in tasks:
                rows.extend(_fit_day(tk))
        print(f"[fit] {len(rows):,} slice records in {time.time() - t0:.0f}s", flush=True)

        params = pd.DataFrame(rows).sort_values(
            ["model", "trade_date", "expiry"]).reset_index(drop=True)
        params["status"] = params["status"].fillna("ok")
        print(f"[fit] status: {params['status'].value_counts().to_dict()}", flush=True)

        # Checkpoint the raw fit output before any aggregation.  A 9-minute fit should
        # never be lost to a bug in the reporting step.
        try:
            params.to_parquet(ck, index=False)
        except Exception:  # noqa: BLE001
            ck = TAB / f"_raw_fits{suffix}.csv"
            params.to_csv(ck, index=False)
        print(f"[ckpt] {ck.name}", flush=True)

    for c in ("trade_date", "expiry"):
        params[c] = pd.to_datetime(params[c])

    ok = params[params["status"] == "ok"].copy()
    summary = summarise(ok, proto["windows"])

    pairs = ok[["trade_date", "model", "expiry", "t", "crossedness_prev",
                "crossedness_inrange_prev", "calendar_ok", "is_shortest_expiry"]].copy()
    pairs["expiry_short"] = pairs.groupby(["trade_date", "model"])["expiry"].shift(1)
    pairs["tau_short"] = pairs.groupby(["trade_date", "model"])["t"].shift(1)
    pairs = pairs[~pairs["is_shortest_expiry"]].rename(
        columns={"expiry": "expiry_long", "t": "tau_long"})
    pairs = pairs[["trade_date", "model", "expiry_short", "expiry_long", "tau_short",
                   "tau_long", "crossedness_prev", "crossedness_inrange_prev",
                   "calendar_ok"]]
    pairs.to_csv(TAB / f"calendar_arbitrage_pairs{suffix}.csv", index=False)

    diag_cols = ["trade_date", "expiry", "model", "t", "t_days", "n_points", "rmse_vol",
                 "mae_vol", "max_abs_err_vol", "rmse_price", "mae_price",
                 "objective_value", "converged", "opt_status", "nit", "method", "runtime_ms"]
    ok[diag_cols].to_csv(TAB / f"calibration_diagnostics{suffix}.csv", index=False)

    arb_cols = ["trade_date", "expiry", "model", "t", "n_points", "g_min_inrange",
                "g_min_check", "g_min_wide", "butterfly_ok_inrange", "butterfly_ok_check",
                "butterfly_ok_wide", "lee_ok", "lee_slope", "w_min", "w_min_positive",
                "crossedness_prev", "crossedness_inrange_prev", "calendar_ok",
                "is_shortest_expiry"]
    ok[arb_cols].to_csv(TAB / f"arbitrage_diagnostics{suffix}.csv", index=False)

    jw_cols = ["trade_date", "expiry", "model", "t", "t_days", "atm_total_vol",
               "jw_v_t", "jw_psi_t", "jw_p_t", "jw_c_t", "jw_v_tilde_t",
               "atm_skew", "atm_curv", "put_slope", "call_slope"]
    ok[jw_cols].to_csv(TAB / f"svi_jw_params{suffix}.csv", index=False)

    summary.to_csv(TAB / f"no_arbitrage_violation_summary{suffix}.csv", index=False)

    keep = ["trade_date", "expiry", "model", "status", "t", "t_days", "n_points",
            "k_min", "k_max", "a", "b", "rho", "m", "sigma",
            "rmse_vol", "mae_vol", "max_abs_err_vol", "rmse_price", "mae_price",
            "objective_value", "converged", "opt_status", "nit", "method",
            "g_min_inrange", "g_min_check", "g_min_wide", "butterfly_ok_inrange",
            "butterfly_ok_check", "butterfly_ok_wide", "lee_ok", "lee_slope",
            "w_min", "w_min_positive", "crossedness_prev", "crossedness_inrange_prev",
            "calendar_ok", "is_shortest_expiry", "atm_var", "atm_skew", "atm_curv",
            "atm_total_vol", "put_slope", "call_slope", "jw_v_t", "jw_psi_t",
            "jw_p_t", "jw_c_t", "jw_v_tilde_t", "se_a", "se_b", "se_rho", "se_m",
            "se_sigma", "cond_jtj", "rel_se_rho", "rel_se_m", "rel_se_sigma",
            "runtime_ms"]
    out = ok[[c for c in keep if c in ok.columns]].copy()
    out.to_csv(TAB / f"svi_calibrated_params{suffix}.csv", index=False)
    try:
        out.to_parquet(TAB / f"svi_calibrated_params{suffix}.parquet", index=False)
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] parquet write skipped: {exc}", flush=True)

    manifest = dict(
        generated_at=pd.Timestamp.now().isoformat(timespec="seconds"),
        stage="stage2_svi_calibration",
        tag=args.tag,
        data_file=Path(args.data).name,
        data_sha256=sha256_of(Path(args.data)),
        protocol=dict(objective=objective, weighting=weighting,
                      butterfly_penalty=bpen, calendar_penalty=cpen, bounds=bounds,
                      fit_abs_k=proto["filters"]["fit_abs_k"],
                      min_points=proto["filters"]["min_points"]),
        models=models,
        n_day_tasks=int(len(tasks)),
        n_slice_records=int(len(params)),
        n_slices_ok=int(len(ok)),
        n_days=int(ok["trade_date"].nunique()),
        n_calendar_pairs=int(len(pairs)),
        calendar_window=[-CAL_SEARCH_WINDOW, CAL_SEARCH_WINDOW],
        calendar_penalty_support="intersection of the two slices' quoted strike ranges "
                                 f"(union fallback below {CAL_MIN_OVERLAP} overlap)",
        verification_windows=dict(inrange="quoted strikes +5%",
                                  check="|k| <= 1.0", wide="|k| <= 3.0"),
        calendar_penalty_form="squared worst vol-point crossing vs. the shorter slice on the "
                              "penalty support; zero iff w(k,t_short) <= w(k,t_long) there",
        runtime_seconds=round(time.time() - t0, 1),
        outputs={p.name: dict(sha256=sha256_of(p), bytes=p.stat().st_size)
                 for p in sorted(TAB.glob(f"*{suffix}.csv"))
                 + sorted(TAB.glob(f"*{suffix}.parquet"))
                 if not p.name.startswith("_") and
                 (suffix or not p.name.endswith(("_smoke.csv", "_smoke.parquet")))},
    )
    name = "calibration_manifest.json" if not suffix else f"calibration_manifest{suffix}.json"
    (META / name).write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, default=float), encoding="utf-8")

    print("\n=== STAGE 2 SUMMARY ===", flush=True)
    for model in models:
        s = summary[(summary["scope"] == "ALL") & (summary["model"] == model)]
        if not len(s):
            continue
        s = s.iloc[0]
        print(f"[{model}]")
        print(f"  slices / days          : {int(s['n_slices']):,} / {int(s['n_days']):,}")
        print(f"  median RMSE (vol pts)  : {s['rmse_vol_median']:.5f} "
              f"({s['rmse_vol_median_bp']:.1f} bp)   p90 {s['rmse_vol_p90']:.5f}")
        print(f"  butterfly viol inrange : {s['butterfly_viol_inrange']:.4f}   "
              f"check {s['butterfly_viol_check']:.4f}   wide {s['butterfly_viol_wide']:.4f}")
        print(f"  calendar viol (pairs)  : {s['calendar_violation_rate']:.4f} "
              f"({int(s['n_calendar_pairs']):,} pairs)   p95 crossedness "
              f"{s['crossedness_p95']:.2e}")
        print(f"  Lee-bound viol         : {s['lee_violation_rate']:.4f}   "
              f"converged {s['converged_rate']:.3f}")


if __name__ == "__main__":
    main()
