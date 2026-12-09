# -*- coding: utf-8 -*-
"""Stage 1 deliverable: build the cleaned option-surface dataset and its audit tables.

Outputs (all under ``results/``):

    tables/cleaned_option_surface_data.csv   one row per (day, expiry, strike) usable quote
    tables/data_coverage.csv                 panel coverage by month
    tables/cleaning_funnel.csv               quote counts at every filtering step
    tables/reject_reasons.csv                why whole expiries were dropped
    tables/structure_diagnostics.csv         per-slice parity residual, spread of strikes
    meta/dataset_manifest.json               hashes + row counts for reproducibility

The funnel is the point of this script: for each stage we record how many quotes
survive and why the rest died, so the sample selection is auditable line by line
instead of being an unexplained drop from N to n.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
import data_pipeline as DP  # noqa: E402

ROOT = SRC.parent
CACHE = ROOT / "cache"
TAB = ROOT / "results" / "tables"
META = ROOT / "results" / "meta"
TAB.mkdir(parents=True, exist_ok=True)
META.mkdir(parents=True, exist_ok=True)

# The complete, closed set of files this stage owns.  Declared up front so the manifest
# can distinguish "my output" from "someone else's file that happens to sit here".
STAGE1_OUTPUTS = (
    "cleaned_option_surface_data.csv",
    "cleaning_funnel.csv",
    "reject_reasons.csv",
    "data_coverage.csv",
    "structure_diagnostics.csv",
    "missing_price_contracts.csv",
    "never_traded_contracts.csv",
)


def load_protocol() -> dict:
    import yaml
    with open(ROOT / "configs" / "protocol.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main() -> None:
    proto = load_protocol()
    filt_cfg = proto["filters"]
    root_code = proto["asset"]["option_root"]

    filters = DP.ChainFilters(
        min_tau_days=filt_cfg["min_tau_days"],
        max_tau_days=filt_cfg["max_tau_days"],
        max_abs_k=filt_cfg["max_abs_k"],
        fit_abs_k=filt_cfg["fit_abs_k"],
        min_volume=filt_cfg["min_volume"],
        min_points=filt_cfg["min_points"],
        otm_only=filt_cfg["otm_only"],
        max_w_ratio=filt_cfg["max_w_ratio"],
    )

    print("[1/6] loading raw panel ...", flush=True)
    contracts = pd.read_csv(CACHE / "contracts.csv", parse_dates=["expiry"])
    # root is a numeric-looking exchange code; keep it a string everywhere or the
    # protocol filter silently matches nothing
    contracts["root"] = contracts["root"].astype(str).str.zfill(6)
    frames = [pd.read_parquet(f) for f in sorted((CACHE / "universe").glob("*.parquet"))]
    univ = pd.concat(frames, ignore_index=True)
    univ["trade_date"] = pd.to_datetime(univ["trade_date"])
    print(f"      universe rows = {len(univ):,}   contracts = {len(contracts):,}", flush=True)

    raw_all = DP.merge_quotes(univ, contracts, CACHE / "ohlc", apply_filters=False)
    raw_all["root"] = raw_all["root"].astype(str).str.zfill(6)
    print(f"      merged rows   = {len(raw_all):,}  (unfiltered, all roots)", flush=True)

    # ---------------------------------------------------------------- funnel
    funnel = []

    def step(name: str, n: int, note: str = "") -> None:
        funnel.append(dict(step=name, quotes=int(n), note=note))
        print(f"      {name:<34} {n:>10,}  {note}", flush=True)

    step("0_raw_exchange_rows", len(raw_all),
         "all SSE option rows across all underlying roots")

    root_str = str(root_code).zfill(6)
    scoped = raw_all[raw_all["root"] == root_str]
    step("1_scope_lock_single_underlying", len(scoped),
         f"keep root={root_str} only; other SSE underlyings excluded by protocol")

    priced = scoped[scoped["close"].notna()]
    n_nopx = int(scoped["close"].isna().sum())
    # Distinguish "the instrument never appears in any price file" from "listed but
    # did not trade that particular day".  The Sina history feed only publishes days
    # on which the contract actually traded, so a missing row is a non-traded session,
    # NOT missing data — conflating the two would misstate the sample quality.
    files_present = {int(p.stem) for p in (CACHE / "ohlc").glob("*.parquet")}
    nopx = scoped[scoped["close"].isna()]
    truly_absent = nopx[~nopx["security_id"].astype(int).isin(files_present)]
    no_trade_days = n_nopx - len(truly_absent)
    step("2_has_traded_price", len(priced),
         f"{no_trade_days:,} listed-but-not-traded rows; "
         f"{len(truly_absent)} rows from {truly_absent['contract_id'].nunique()} "
         f"contract(s) with no price file at all")

    pos = priced[priced["close"] > 0]
    step("3_after_positive_close", len(pos),
         f"close > 0; drops {len(priced) - len(pos)} zero/negative closes")

    d = pos[pos["tau"] > 0]
    days = d["tau"] * 365.0
    d = d[(days >= filters.min_tau_days) & (days <= filters.max_tau_days)]
    step("4_after_maturity_window", len(d),
         f"{filters.min_tau_days}d <= tau <= {filters.max_tau_days}d")

    stage = d.copy()
    stage["k_proxy"] = np.log(stage["strike"] / stage["strike"].groupby(
        [stage["trade_date"], stage["expiry"]]).transform("median"))
    d2 = stage[np.abs(stage["k_proxy"]) <= filters.max_abs_k]
    step("5_after_outer_wing_cut", len(d2), f"|k| <= {filters.max_abs_k} (median-strike proxy)")
    d = d2

    panel, meta = DP.assemble_daily_chains(
        d.drop(columns=["k_proxy"]), filters, roots=[root_code], verbose=False)
    n_slices = panel.groupby(["trade_date", "expiry"]).ngroups if len(panel) else 0
    step("6_after_slice_construction", len(panel),
         f"{n_slices:,} eligible (day, expiry) slices, OTM-only, parity forward")

    fit = panel[np.abs(panel["k"]) <= filters.fit_abs_k] if len(panel) else panel
    step("7_after_fit_window", len(fit), f"|k| <= {filters.fit_abs_k} (calibration window)")
    if not len(fit):
        raise SystemExit("no quotes survived cleaning — refusing to emit an empty dataset")

    # Two distinct audit artefacts, because they mean different things:
    #   missing_price_contracts.csv  -> instrument absent from the feed entirely (a gap)
    #   never_traded_contracts.csv   -> listed but zero traded sessions (a real illiquid
    #                                   contract, and legal to exclude from a price-based
    #                                   calibration)
    if len(truly_absent):
        failed = (truly_absent.groupby("contract_id")
                  .agg(security_id=("security_id", "first"),
                       trade_date_min=("trade_date", "min"),
                       trade_date_max=("trade_date", "max"),
                       n_rows=("trade_date", "size"))
                  .reset_index())
        failed["reason"] = "security_id has no price file in the feed"
    else:
        failed = pd.DataFrame(columns=["contract_id", "security_id", "trade_date_min",
                                       "trade_date_max", "n_rows", "reason"])
    failed.to_csv(TAB / "missing_price_contracts.csv", index=False)

    listed = scoped.groupby(["contract_id", "security_id"]).size().rename("n_listed").reset_index()
    traded = priced.groupby(["contract_id", "security_id"]).size().rename("n_traded").reset_index()
    never = listed.merge(traded, on=["contract_id", "security_id"], how="left")
    never["n_traded"] = never["n_traded"].fillna(0).astype(int)
    never = never[never["n_traded"] == 0].sort_values("n_listed", ascending=False)
    never["reason"] = "listed by the exchange but never traded in the window"
    never.to_csv(TAB / "never_traded_contracts.csv", index=False)

    print(f"      NOTE price-file gaps : {len(failed)} contract(s) -> missing_price_contracts.csv",
          flush=True)
    print(f"      NOTE never traded    : {len(never)} contract(s) -> never_traded_contracts.csv",
          flush=True)

    # ---------------------------------------------------------------- cleaned table
    print("[2/6] writing cleaned dataset ...", flush=True)
    cols = ["trade_date", "expiry", "root", "t", "strike", "k", "w", "iv",
            "close", "volume", "vega", "option_type", "iv_status"]
    cleaned = fit[[c for c in cols if c in fit.columns]].copy()
    cleaned = cleaned.rename(columns={"t": "tau"})
    cleaned["tau_days"] = cleaned["tau"] * 365.0
    cleaned["iv_status"] = cleaned["iv_status"].fillna("ok")
    cleaned = cleaned.sort_values(["trade_date", "expiry", "k"]).reset_index(drop=True)
    out = TAB / "cleaned_option_surface_data.csv"
    cleaned.to_csv(out, index=False, float_format="%.10g")
    print(f"      {out}  ({len(cleaned):,} rows, {out.stat().st_size/1e6:.1f} MB)", flush=True)

    # ---------------------------------------------------------------- funnel table
    print("[3/6] cleaning funnel ...", flush=True)
    fdf = pd.DataFrame(funnel)
    fdf["pct_of_raw"] = (fdf["quotes"] / fdf["quotes"].iloc[0] * 100).round(3)
    fdf["retention_vs_prev"] = (fdf["quotes"] / fdf["quotes"].shift(1) * 100).round(3)
    fdf.to_csv(TAB / "cleaning_funnel.csv", index=False)
    print(fdf.to_string(index=False), flush=True)

    # ---------------------------------------------------------------- reject reasons
    print("[4/6] slice selection audit ...", flush=True)
    rej = meta["status"].value_counts().rename_axis("status").reset_index(name="n_slices")
    rej["pct"] = (rej["n_slices"] / rej["n_slices"].sum() * 100).round(2)
    rej.to_csv(TAB / "reject_reasons.csv", index=False)
    print(rej.to_string(index=False), flush=True)

    # ---------------------------------------------------------------- coverage
    print("[5/6] coverage + structure diagnostics ...", flush=True)
    cov = (cleaned.assign(month=cleaned["trade_date"].dt.to_period("M").astype(str))
           .groupby("month")
           .agg(days=("trade_date", "nunique"), slices=("expiry", "nunique"),
                quotes=("k", "size"), median_k_span=("k", lambda s: float(np.ptp(s))))
           .reset_index())
    cov.to_csv(TAB / "data_coverage.csv", index=False)

    struct = (panel.groupby(["trade_date", "expiry"])
              .agg(n_strikes=("k", "size"), k_min=("k", "min"), k_max=("k", "max"),
                   iv_med=("iv", "median"), iv_std=("iv", "std"),
                   vol_sum=("volume", "sum"), vol_zero_pct=("volume", lambda s: float((s == 0).mean())))
              .reset_index())
    fm = meta.set_index(["trade_date", "expiry"])
    struct = struct.merge(
        fm[["forward", "discount", "implied_rate", "n_pairs", "residual_rms", "tau"]].reset_index(),
        on=["trade_date", "expiry"], how="left")
    struct.to_csv(TAB / "structure_diagnostics.csv", index=False)

    # ---------------------------------------------------------------- manifest
    print("[6/6] manifest ...", flush=True)
    manifest = dict(
        generated_at=pd.Timestamp.now().isoformat(timespec="seconds"),
        source="SSE via akshare option_risk_indicator_sse + option_sse_daily_sina",
        underlying=proto["asset"]["underlying"],
        window=dict(start=str(cleaned["trade_date"].min().date()),
                    end=str(cleaned["trade_date"].max().date())),
        n_days=int(cleaned["trade_date"].nunique()),
        n_expiries=int(cleaned["expiry"].nunique()),
        n_slices=int(cleaned.groupby(["trade_date", "expiry"]).ngroups),
        n_quotes=int(len(cleaned)),
        n_contract_pairs=int(len(contracts)),
        n_contract_codes=int(contracts["contract_id"].nunique()),
        n_security_ids=int(contracts["security_id"].nunique()),
        n_reused_contract_codes=int(
            (contracts.groupby("contract_id")["security_id"].nunique() > 1).sum()),
        n_contracts_scoped=int(scoped["contract_id"].nunique()),
        n_contracts_no_price_file=int(truly_absent["contract_id"].nunique()),
        n_contracts_never_traded=int(len(never)),
        n_listed_but_not_traded_rows=int(no_trade_days),
        n_raw_exchange_rows=int(len(raw_all)),
        funnel=list(funnel),
        has_bid_ask=False,
        bid_ask_note="free SSE history carries close+volume only; no quoted spread available",
        price_gap_note="Sina publishes only sessions in which a contract traded; "
                       "rows absent from a price file are non-traded sessions, not gaps",
        key_note="contracts are keyed by (contract_id, security_id): on a dividend "
                 "adjustment the SSE re-codes an instrument M->A while keeping its "
                 "security id and may re-list the old M code under a new security id",
        filters=filters.as_dict(),
        # Hash ONLY the artefacts this script owns, named explicitly.  A glob would
        # silently absorb anything else that happens to be in results/tables (e.g. a
        # concurrent Stage-2 run) and make the dataset manifest un-reproducible.
        files={name: dict(sha256=sha256_of(TAB / name), bytes=(TAB / name).stat().st_size)
               for name in STAGE1_OUTPUTS if (TAB / name).exists()},
        owned_outputs=list(STAGE1_OUTPUTS),
        unowned_files_present=sorted(
            p.name for p in TAB.glob("*.csv") if p.name not in STAGE1_OUTPUTS),
    )
    (META / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== STAGE 1 SUMMARY ===", flush=True)
    print(f"window            : {manifest['window']['start']} .. {manifest['window']['end']}")
    print(f"trading days      : {manifest['n_days']:,}")
    print(f"expiries          : {manifest['n_expiries']:,}")
    print(f"(day,expiry) slice: {manifest['n_slices']:,}")
    print(f"cleaned quotes    : {manifest['n_quotes']:,}")
    print(f"contract codes    : {manifest['n_contract_codes']:,} "
          f"({manifest['n_reused_contract_codes']} re-used by >1 security id)")
    print(f"security ids      : {manifest['n_security_ids']:,}")
    print(f"(code,security)   : {manifest['n_contract_pairs']:,}")


if __name__ == "__main__":
    main()
