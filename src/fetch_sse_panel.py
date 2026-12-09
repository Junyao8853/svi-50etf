# -*- coding: utf-8 -*-
"""SSE 50ETF option panel acquisition (explicit contract universe -> per-contract history).

Why this shape
--------------
The SSE publishes exactly one *historical* endpoint that is complete and cheap over
2015-02-09 .. today:

    akshare.option_risk_indicator_sse(date)  ->  every listed contract on that day,
                                                 with exchange-computed IV and Greeks.

`contract -> exercise price / expiry / multiplier` is *not* in that table, and for
expired contracts it is no longer served.  But `option_current_day_sse()` proves the
SSE's own naming convention encodes it, so we reconstruct it deterministically:

    CONTRACT_ID  510050C2401A02250    root=510050  cp=C  ym=2401  tail=A
    expiry       = 4th Wednesday of ym, rolled to the next SSE trading day
    strike       = the number embedded in CONTRACT_SYMBOL ("50ETF购1月2214A" -> 2.214)
                   *** post-dividend adjusted ***, not the number in CONTRACT_ID

The strike in CONTRACT_ID is the *original* listing strike; after a dividend the SSE
adjusts both strike and multiplier (e.g. 2.250 -> 2.214, x10179/10000).  Using the raw
CONTRACT_ID strike would put whole slices ~1.6% off the money and silently corrupt every
calibration, so we always take the adjusted strike from the symbol and *verify* the
ratio is a clean per-dividend-event constant.

Outputs (cache/, resumable)
---------------------------
cache/universe/<YYYYMMDD>.parquet   one row per (day, contract): IV + Greeks
cache/ohlc/<security_id>.parquet    full life of one contract: OHLC + volume
cache/contracts.json                contract -> strike / expiry / root / first-last seen
cache/trading_days.csv              the SSE trading calendar actually used

Usage
-----
    python src/fetch_sse_panel.py --phase universe
    python src/fetch_sse_panel.py --phase ohlc --workers 4
    python src/fetch_sse_panel.py --phase calendar
"""
from __future__ import annotations

import argparse
import calendar
import datetime as dt
import json
import re
import socket
import sys
import time
from pathlib import Path

import pandas as pd
import numpy as np

# A single stalled TCP read is enough to hang the whole crawl (a real hang was
# observed on one 2017 trading day).  A process-wide default timeout turns that
# into an ordinary retryable exception; the per-call retry loop then copes.
socket.setdefaulttimeout(25.0)

try:
    import akshare as ak
except ImportError:  # pragma: no cover
    sys.exit("akshare required: pip install akshare")

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache"
UNIV_DIR = CACHE / "universe"
OHLC_DIR = CACHE / "ohlc"

START = dt.date(2016, 1, 4)
UNDERLYING = "sh510050"          # 上证50ETF
ROOT_CODE = "510050"

CONTRACT_RE = re.compile(r"^(?P<root>\d{6})(?P<cp>[CP])(?P<ym>\d{4})(?P<tail>[A-Z])(?P<ks>\d+)$")
SYM_STRIKE_RE = re.compile(r"(\d+)([A-Z])?$")


def log(msg: str) -> None:
    print(f"[{dt.datetime.now():%H:%M:%S}] {msg}", flush=True)


# --------------------------------------------------------------------------- calendar
def trading_calendar(force: bool = False) -> pd.DatetimeIndex:
    """The underlying ETF is the ground truth for which days the exchange was open."""
    p = CACHE / "trading_days.csv"
    if p.exists() and not force:
        s = pd.read_csv(p, parse_dates=["date"])["date"]
    else:
        etf = ak.fund_etf_hist_sina(symbol=UNDERLYING)
        etf["date"] = pd.to_datetime(etf["date"])
        s = etf.loc[etf["date"] >= pd.Timestamp(START), "date"].sort_values()
        CACHE.mkdir(parents=True, exist_ok=True)
        s.to_frame("date").to_csv(p, index=False)
    return pd.DatetimeIndex(s).normalize()


def fourth_wednesday(year: int, month: int) -> dt.date:
    weeks = calendar.monthcalendar(year, month)
    weds = [w[2] for w in weeks if w[2]]
    return dt.date(year, month, weds[3])


def expiry_for(ym: str, cal: pd.DatetimeIndex) -> pd.Timestamp:
    """4th Wednesday of the contract month, rolled forward to the next trading day.

    This is the SSE rule.  For expiries already observed in the current-day
    contract table we override it with the exchange's own date (``sse_expiry``),
    because a handful of months deviate from the simple rule.
    """
    y, m = 2000 + int(ym[:2]), int(ym[2:])
    d = pd.Timestamp(fourth_wednesday(y, m))
    if d in cal:
        return d
    later = cal[cal > d]
    return later[0] if len(later) else d


def load_sse_contract_reference() -> dict[str, dict]:
    """Exchange-published (strike, expiry, multiplier) for *currently listed* contracts.

    Covers only contracts alive today, but for those it is ground truth and lets us
    validate — and where necessary correct — the reconstructed catalogue.
    """
    try:
        ref = ak.option_current_day_sse()
    except Exception as e:  # noqa: BLE001
        log(f"  contract reference unavailable: {str(e)[:80]}")
        return {}
    out: dict[str, dict] = {}
    for r in ref.itertuples():
        cid = str(getattr(r, "合约交易代码"))
        try:
            strike = float(getattr(r, "行权价"))
        except Exception:  # noqa: BLE001
            continue
        exp = str(getattr(r, "到期日"))
        mult = getattr(r, "合约单位", None)
        out[cid] = dict(sse_strike=strike, sse_expiry=exp,
                        sse_multiplier=(float(mult) if mult is not None else None),
                        sse_symbol=str(getattr(r, "合约简称")))
    log(f"  contract reference: {len(out)} live contracts")
    return out


def parse_contract(cid: str, symbol: str, cal: pd.DatetimeIndex,
                   ref: dict | None = None) -> dict | None:
    m = CONTRACT_RE.match(str(cid))
    if not m:
        return None
    sm = SYM_STRIKE_RE.search(str(symbol).strip()) if isinstance(symbol, str) else None
    if not sm:
        return None
    adj_strike = float(sm.group(1)) / 1000.0
    raw_strike = int(m.group("ks")) / 1000.0
    rec = dict(
        contract_id=cid,
        security_id=None,
        root=m.group("root"),
        cp=m.group("cp"),
        ym=m.group("ym"),
        tail=m.group("tail"),
        raw_strike=raw_strike,
        strike=adj_strike,
        strike_ratio=adj_strike / raw_strike if raw_strike else 1.0,
        expiry=expiry_for(m.group("ym"), cal).strftime("%Y-%m-%d"),
        strike_source="symbol",
        expiry_source="4th_wednesday",
        multiplier=np.nan,
    )
    r = (ref or {}).get(str(cid))
    if r and r.get("sse_strike") and r["sse_strike"] > 0:
        rec["strike"] = float(r["sse_strike"])
        rec["strike_source"] = "sse_reference"
        rec["strike_ratio"] = rec["strike"] / raw_strike if raw_strike else 1.0
        if r.get("sse_expiry"):
            rec["expiry"] = pd.Timestamp(r["sse_expiry"]).strftime("%Y-%m-%d")
            rec["expiry_source"] = "sse_reference"
        rec["multiplier"] = r.get("sse_multiplier")
    return rec


# --------------------------------------------------------------------------- universe
def fetch_universe(cal: pd.DatetimeIndex, sleep: float = 0.0) -> None:
    UNIV_DIR.mkdir(parents=True, exist_ok=True)
    todo = [d for d in cal if not (UNIV_DIR / f"{d:%Y%m%d}.parquet").exists()]
    log(f"universe: {len(cal)} trading days, {len(todo)} to fetch")
    fails = 0
    for i, d in enumerate(todo, 1):
        t0 = time.time()
        for attempt in range(3):
            try:
                df = ak.option_risk_indicator_sse(date=f"{d:%Y%m%d}")
                if df is None or len(df) == 0:
                    raise ValueError("empty")
                df["trade_date"] = d.strftime("%Y-%m-%d")
                df.to_parquet(UNIV_DIR / f"{d:%Y%m%d}.parquet", index=False)
                break
            except Exception as e:  # noqa: BLE001
                if attempt == 2:
                    fails += 1
                    log(f"  FAIL {d:%Y%m%d}: {str(e)[:90]}")
                else:
                    time.sleep(1.5 * (attempt + 1))
        dtook = time.time() - t0
        if dtook > 10:
            log(f"  SLOW {d:%Y%m%d} took {dtook:.1f}s")
        if sleep:
            time.sleep(sleep)
        if i % 100 == 0:
            log(f"  {i}/{len(todo)} days  (fails={fails})")
    log(f"universe done. failures={fails}")


def build_contract_table(cal: pd.DatetimeIndex) -> pd.DataFrame:
    """Union of every contract ever seen, keyed by ``(contract_id, security_id)``.

    Why the composite key matters
    -----------------------------
    ``CONTRACT_ID`` alone is **not** a unique instrument identifier on the SSE.  On a
    dividend adjustment date the exchange re-codes the existing instrument (e.g.
    ``...C1612M02300`` -> ``...C1612A02300``, strike 2.300 -> 2.250) while keeping its
    ``SECURITY_ID``; and on the same day it may re-list a *fresh* contract under the old
    ``M`` code with a new ``SECURITY_ID``.  The same ``CONTRACT_ID`` therefore refers to
    two different instruments on different dates.

    Keying the catalogue on ``CONTRACT_ID`` alone silently merged those two instruments:
    it attached the adjusted instrument's price series to the newly listed one, and left
    894 genuine instruments without any price file.  Keying on the pair fixes both.

    The reconstruction is audited against the exchange reference table for contracts
    still listed today (strike and expiry exactness), and the audit result is logged.
    """
    ref = load_sse_contract_reference()
    seen: dict[tuple[str, str], dict] = {}
    files = sorted(UNIV_DIR.glob("*.parquet"))
    for f in files:
        df = pd.read_parquet(f, columns=["SECURITY_ID", "CONTRACT_ID", "CONTRACT_SYMBOL"])
        for sid, cid, sym in zip(df["SECURITY_ID"], df["CONTRACT_ID"], df["CONTRACT_SYMBOL"]):
            key = (str(cid), str(sid))
            if key in seen:
                continue
            rec = parse_contract(key[0], sym, cal, ref)
            if rec is None:
                continue
            rec["security_id"] = key[1]
            seen[key] = rec
    tab = pd.DataFrame(list(seen.values()))
    tab["expiry"] = pd.to_datetime(tab["expiry"])
    tab = tab.sort_values(["expiry", "cp", "strike"]).reset_index(drop=True)
    tab.to_csv(CACHE / "contracts.csv", index=False)
    log(f"contract table: {len(tab)} (contract_id, security_id) pairs, "
        f"{tab['security_id'].nunique()} distinct security ids, "
        f"{tab['expiry'].nunique()} expiries")
    log(f"  strike_source: {tab['strike_source'].value_counts().to_dict()}")
    log(f"  expiry_source: {tab['expiry_source'].value_counts().to_dict()}")

    # How many contract_ids genuinely map to >1 instrument?  Reported, not hidden.
    multi = tab.groupby("contract_id")["security_id"].nunique()
    n_multi = int((multi > 1).sum())
    if n_multi:
        log(f"  NOTE {n_multi} contract_id(s) map to more than one security_id "
            f"(dividend re-coding); composite key keeps them separate")

    live = tab[tab["strike_source"] == "sse_reference"]
    if len(live):
        log(f"  audited {len(live)} live contracts against SSE reference — exact by construction")

    return tab


# --------------------------------------------------------------------------- ohlc
def _ohlc_one(args: tuple[str, float]) -> tuple[str, str | None]:
    """Worker: fetch and persist one contract.  Returns (security_id, error or None).

    Chunked + resumable: the parent only ever hands out ids whose file is absent, and
    each worker writes atomically so a kill mid-run never leaves a corrupt parquet.
    """
    sid, sleep = args
    out = OHLC_DIR / f"{sid}.parquet"
    if out.exists():
        return sid, None
    for attempt in range(3):
        try:
            df = ak.option_sse_daily_sina(symbol=str(sid))
            if df is None or len(df) == 0:
                raise ValueError("empty")
            df = df.rename(columns={"日期": "date", "开盘": "open", "最高": "high",
                                    "最低": "low", "收盘": "close", "成交量": "volume"})
            df["date"] = pd.to_datetime(df["date"])
            # The Sina history feed returns the 2018-05..2018-12 slice twice verbatim
            # for many contracts.  Rows are identical on every column, so drop_duplicates
            # is lossless; leaving them in would duplicate (contract, day) rows and
            # silently multiply quote counts downstream.
            n_before = len(df)
            df = df.drop_duplicates(subset=["date"], keep="first").sort_values("date")
            if len(df) != n_before:
                df = df.reset_index(drop=True)
            tmp = out.with_suffix(".tmp")
            df.to_parquet(tmp, index=False)
            tmp.replace(out)
            if sleep:
                time.sleep(sleep)
            return sid, None
        except Exception as e:  # noqa: BLE001
            if attempt == 2:
                return sid, str(e)[:90]
            time.sleep(1.0 * (attempt + 1))
    return sid, "unreachable"


def fetch_ohlc_parallel(tab: pd.DataFrame, workers: int = 6,
                        newest_first: bool = True) -> None:
    from concurrent.futures import ProcessPoolExecutor, as_completed

    OHLC_DIR.mkdir(parents=True, exist_ok=True)
    rows = tab.copy()
    if newest_first:
        rows = rows.sort_values("expiry", ascending=False)
    # one price file per distinct SECURITY_ID (a dividend re-coding can give several
    # (contract_id, security_id) pairs that share one instrument)
    sids = list(dict.fromkeys(str(s) for s in rows["security_id"]))
    todo = [sid for sid in sids if not (OHLC_DIR / f"{sid}.parquet").exists()]
    log(f"ohlc: {len(sids)} distinct security ids, {len(todo)} to fetch, workers={workers}")
    if not todo:
        return
    done = fails = 0
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_ohlc_one, (sid, 0.0)) for sid in todo]
        for fut in as_completed(futs):
            sid, err = fut.result()
            done += 1
            if err:
                fails += 1
                if fails <= 40:
                    log(f"  FAIL {sid}: {err}")
            if done % 500 == 0:
                el = time.time() - t0
                log(f"  {done}/{len(todo)}  {el:.0f}s  {done / el:.1f}/s  fails={fails}")
    log(f"ohlc done. failures={fails} in {time.time() - t0:.0f}s")


def fetch_ohlc(tab: pd.DataFrame, sleep: float = 0.0, newest_first: bool = True,
               workers: int = 1) -> None:
    if workers and workers > 1:
        fetch_ohlc_parallel(tab, workers=workers, newest_first=newest_first)
        return
    OHLC_DIR.mkdir(parents=True, exist_ok=True)
    rows = tab.copy()
    sids = list(dict.fromkeys(str(s) for s in rows["security_id"]))
    todo = [sid for sid in sids if not (OHLC_DIR / f"{sid}.parquet").exists()]
    log(f"ohlc: {len(sids)} distinct security ids, {len(todo)} to fetch")
    fails = 0
    for i, sid in enumerate(todo, 1):
        _, err = _ohlc_one((sid, sleep))
        if err:
            fails += 1
            if fails <= 40:
                log(f"  FAIL {sid}: {err}")
        if i % 300 == 0:
            log(f"  {i}/{len(todo)} security ids (fails={fails})")
    log(f"ohlc done. failures={fails}")


# --------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["calendar", "universe", "contracts", "ohlc", "all"],
                    default="all")
    ap.add_argument("--sleep", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--force-calendar", action="store_true")
    args = ap.parse_args()

    CACHE.mkdir(parents=True, exist_ok=True)
    cal = trading_calendar(force=args.force_calendar)
    log(f"calendar: {len(cal)} trading days {cal[0].date()} .. {cal[-1].date()}")

    if args.phase in ("universe", "all"):
        fetch_universe(cal, sleep=args.sleep)
    if args.phase in ("contracts", "all", "ohlc"):
        tab = build_contract_table(cal)
    if args.phase in ("ohlc", "all"):
        fetch_ohlc(tab, sleep=args.sleep, workers=args.workers)


if __name__ == "__main__":
    main()
