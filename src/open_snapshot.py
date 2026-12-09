# -*- coding: utf-8 -*-
"""Opening snapshot: per-contract opening price, opening forward and opening IV.

Why this module exists
----------------------
Stage 1..3 are built on the 15:00 close: the exchange risk-indicator table carries the
closing IV/Greeks and the Sina feed carries ``open``/``close``.  The stage-4 protocol
wanted execution at the **open of d+1**, but only the close was plumbed through, so the
first backtest had to enter at ``close(d+1)`` — a known, unfavourable deviation.

The opening price is *not* missing from the raw feed: every per-contract file in
``cache/ohlc`` carries ``open``.  What was missing is the transformation chain — an
opening price only becomes an IV once you know the opening forward, and the "close"
pipeline recovers the forward from the close prints.

So this module rebuilds, for the **opening print of each day**, exactly what
:mod:`data_pipeline` builds for the close:

    opening prints  --put-call parity-->  (F_open, D_open)  --BS inversion-->  (k_open, iv_open)

Everything comes from that day's own opening prints (no look-ahead, no vendor forward).
The forward must be recovered from the *full* traded chain (ITM and OTM): the cleaned
dataset is OTM-only, and OTM-only chains share almost no strikes between calls and puts,
so parity is unidentified there.

Known caveats, carried into the report
--------------------------------------
* The SSE does not publish a *quoted* open.  ``open`` is the first traded print of the
  session (the opening call auction if the contract participates, otherwise a later first
  trade).  For illiquid wings the "open" can be stamped well after 09:30.
* No bid/ask exists in this feed at any timestamp, opening or closing
  (see ``bidask_availability``), so the spread layer stays a pre-registered parameter.

Output
------
``cache/open_chain.parquet``      full opening chain (every contract that printed an open)
``cache/open_snapshot.parquet``   the same, restricted to the cleaned quote universe
``results/tables/open_snapshot_audit.csv``
"""
from __future__ import annotations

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
OUT = CACHE / "open_snapshot.parquet"
CHAIN = CACHE / "open_chain.parquet"


def log(msg: str) -> None:
    print(msg, flush=True)


# --------------------------------------------------------------------------- inputs
def load_prices() -> pd.DataFrame:
    """Tall (security_id, date) -> open/close panel from the per-contract cache."""
    recs = []
    for f in sorted((CACHE / "ohlc").glob("*.parquet")):
        d = pd.read_parquet(f, columns=["date", "open", "close"])
        d["security_id"] = int(f.stem)
        recs.append(d)
    px = pd.concat(recs, ignore_index=True)
    px["date"] = pd.to_datetime(px["date"])
    return px.drop_duplicates(subset=["security_id", "date"], keep="first").reset_index(drop=True)


def load_open_chain(contracts: pd.DataFrame, px: pd.DataFrame, min_pairs: int = 6) -> pd.DataFrame:
    """Full opening chain: one row per (day, instrument) that printed an open.

    The instrument -> strike mapping is taken **per day** from the exchange's own
    security-id table, not from the static catalogue: on a dividend adjustment the same
    ``security_id`` carries two different strikes (pre/post adjustment) in
    ``contracts.csv``, and using the static table would double-count that instrument and
    attach the wrong strike to one of the two rows.
    """
    ctr = contracts.copy()
    ctr["root"] = ctr["root"].astype(str).str.zfill(6)
    ctr = ctr[ctr["root"] == "510050"][["contract_id", "security_id", "strike", "expiry", "cp"]]
    ctr["security_id"] = ctr["security_id"].astype(int)

    frames = [pd.read_parquet(f, columns=["SECURITY_ID", "CONTRACT_ID", "trade_date"])
              for f in sorted((CACHE / "universe").glob("*.parquet"))]
    univ = pd.concat(frames, ignore_index=True)
    univ = univ.rename(columns={"SECURITY_ID": "security_id", "CONTRACT_ID": "contract_id"})
    univ["security_id"] = univ["security_id"].astype(int)
    univ["trade_date"] = pd.to_datetime(univ["trade_date"])
    univ = univ.merge(ctr, on=["contract_id", "security_id"], how="inner")
    log(f"  universe rows={len(univ):,}")

    p = px[px["open"] > 0]
    m = univ.merge(p[["security_id", "date", "open"]],
                   left_on=["security_id", "trade_date"], right_on=["security_id", "date"],
                   how="inner")
    m = m.drop_duplicates(subset=["trade_date", "security_id"], keep="first")
    log(f"  daily open chain rows={len(m):,} instruments={m.security_id.nunique():,}")

    out = []
    for (day, expiry), g in m.groupby(["trade_date", "expiry"], sort=True):
        tau = (expiry - day).days / 365.0
        if tau <= 0:           # expiry session: no remaining variance to invert
            continue
        calls = g.loc[g["cp"] == "C", ["strike", "open"]]
        puts = g.loc[g["cp"] == "P", ["strike", "open"]]
        fwd = DP.forward_from_parity(calls, puts, tau, min_pairs=min_pairs, price_col="open")
        if not np.isfinite(fwd["forward"]):
            continue
        F, D = fwd["forward"], fwd["discount"]
        k = np.log(g["strike"].to_numpy(float) / F)
        pn = g["open"].to_numpy(float) / (F * D)
        w, st = DP.implied_total_variance_vec(pn, k, g["cp"].to_numpy())
        with np.errstate(divide="ignore", invalid="ignore"):
            iv = np.sqrt(np.maximum(w, 1e-12) / tau)
        gg = g[["security_id", "strike", "cp", "open"]].copy()
        gg["trade_date"] = day
        gg["expiry"] = expiry
        gg["tau"] = tau
        gg["F_open"] = F
        gg["D_open"] = D
        gg["n_pairs_open"] = fwd["n_pairs"]
        gg["rms_open"] = fwd["residual_rms"]
        gg["k_open"] = k
        gg["iv_open"] = np.where(np.isfinite(w) & (w > 0), iv, np.nan)
        gg["iv_status_open"] = st
        out.append(gg)
    return pd.concat(out, ignore_index=True)


def resolve_security_ids(q: pd.DataFrame, contracts: pd.DataFrame,
                         px: pd.DataFrame) -> pd.DataFrame:
    """Attach the exchange ``security_id`` to every cleaned quote.

    The cleaned table is keyed by economics (expiry / strike / type) and carries no
    instrument id.  One triple can map to two security ids (dividend re-coding: the same
    instrument keeps its id but changes strike, and the vacated code is re-listed on a
    new id), so the id is resolved by price identity — among the candidates, the one
    whose **close** on that day equals the cleaned close.  That is exact, because both
    numbers come from the same price file.
    """
    ctr = contracts.copy()
    ctr["root"] = ctr["root"].astype(str).str.zfill(6)
    ctr = ctr[ctr["root"] == "510050"]
    ctr["skey"] = ctr["strike"].round(4)
    cand = ctr.groupby(["expiry", "skey", "cp"])["security_id"].apply(
        lambda s: tuple(sorted(set(s.astype(int)))))

    q = q.copy()
    q["skey"] = q["strike"].round(4)
    q["cands"] = [cand.get((e, s, t), ()) for e, s, t in zip(q["expiry"], q["skey"],
                                                            q["option_type"])]
    n_cand = q["cands"].map(len)
    log(f"  candidates per quote: unique={int((n_cand == 1).sum()):,} "
        f"multi={int((n_cand > 1).sum()):,} none={int((n_cand == 0).sum()):,}")

    close_lookup = px.set_index(["security_id", "date"])["close"]
    resolved = np.full(len(q), np.nan)
    amb = amb_ok = 0
    for i, (row, cds) in enumerate(zip(q.itertuples(), q["cands"])):
        if len(cds) == 0:
            continue
        if len(cds) == 1:
            resolved[i] = cds[0]
            continue
        amb += 1
        for sid in cds:
            try:
                c = close_lookup[(int(sid), row.trade_date)]
            except KeyError:
                continue
            if np.isfinite(c) and abs(float(c) - float(row.close)) <= 1e-12:
                resolved[i] = sid
                amb_ok += 1
                break
    log(f"  ambiguous quotes={amb:,}  resolved by close identity={amb_ok:,}")
    q["security_id"] = resolved
    return q.drop(columns=["cands", "skey"])


def build(q: pd.DataFrame, chain: pd.DataFrame) -> pd.DataFrame:
    """Attach opening IV / moneyness to every cleaned quote."""
    q = q[np.isfinite(q["security_id"])].copy()
    q["security_id"] = q["security_id"].astype(int)
    q = q.drop(columns=[c for c in ("tau",) if c in q.columns])
    m = q.merge(chain.drop(columns=["strike", "cp", "expiry"]),
                on=["trade_date", "security_id"], how="left", suffixes=("", "_o"))
    if len(m) != len(q):
        raise RuntimeError(f"open merge fanned out: {len(q)} -> {len(m)}")
    m["tau"] = (m["expiry"] - m["trade_date"]).dt.days / 365.0
    return m


def audit(m: pd.DataFrame) -> pd.DataFrame:
    ok_fwd = m["F_open"].notna()
    return pd.DataFrame([
        dict(item="quotes", value=len(m)),
        dict(item="has_open_print", value=int(m["open"].notna().sum())),
        dict(item="open_forward_ok", value=int(ok_fwd.sum())),
        dict(item="iv_open_ok", value=int(m["iv_open"].notna().sum())),
        dict(item="median_open_pairs", value=float(m.loc[ok_fwd, "n_pairs_open"].median())),
        dict(item="median_open_parity_rms", value=float(m.loc[ok_fwd, "rms_open"].median())),
        dict(item="p90_open_parity_rms", value=float(m.loc[ok_fwd, "rms_open"].quantile(0.9))),
    ])


def main() -> None:
    q = pd.read_csv(TAB / "cleaned_option_surface_data.csv",
                    parse_dates=["trade_date", "expiry"], low_memory=False)
    contracts = pd.read_csv(CACHE / "contracts.csv", parse_dates=["expiry"])
    px = load_prices()
    log(f"[open] cleaned quotes={len(q):,}  price rows={len(px):,}")

    chain = load_open_chain(contracts, px)
    chain.to_parquet(CHAIN, index=False)
    q2 = resolve_security_ids(q, contracts, px)
    m = build(q2, chain)
    a = audit(m)

    cols = ["trade_date", "expiry", "strike", "option_type", "security_id", "tau",
            "open", "F_open", "D_open", "n_pairs_open", "rms_open",
            "k_open", "iv_open", "iv_status_open"]
    m[cols].to_parquet(OUT, index=False)
    a.to_csv(TAB / "open_snapshot_audit.csv", index=False)
    log(a.to_string(index=False))
    log(f"[open] wrote {OUT} rows={len(m):,}")
    print(m[["iv_open", "k_open", "open"]].describe().to_string())


if __name__ == "__main__":
    main()
