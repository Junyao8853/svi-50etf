# Data

**No market data is committed to this repository.** Everything is rebuilt from public
endpoints by `src/fetch_sse_panel.py`, then cached under `cache/` (git-ignored, ≈150 MB).

## Sources

| Dataset | Endpoint | Granularity | Coverage |
|---|---|---|---|
| Option daily bars (OHLCV) | akshare `option_sse_daily_sina` | one contract × one day | from listing to delisting |
| Exchange risk indicators | akshare `option_risk_indicator_sse` | every listed contract, one day | 2016-01-04 → today |
| Underlying 50ETF bars | akshare `fund_etf_hist_sina` | one day | 2015 → today |

The risk-indicator table carries the exchange's own **implied volatility and Greeks** but
**no prices**; the daily-bar table carries **prices but no IV**. They are joined on
`(contract_id, security_id)`, never on `contract_id` alone — on a dividend adjustment the
exchange re-codes an instrument (`M` → `A`, adjusted strike) while keeping its
`security_id`, and may re-list the vacated code under a new id.

## What gets cached

```
cache/
├── universe/<YYYYMMDD>.parquet   # every listed contract that day: IV, Greeks
├── ohlc/<security_id>.parquet    # per-contract life: open, high, low, close, volume
├── contracts.csv                 # (contract_id, security_id) -> strike/expiry/root
├── trading_days.csv              # the SSE calendar actually used
└── open_snapshot.parquet         # opening prints -> opening IV (derived, reproducible)
```

## Rebuild

```bash
python src/fetch_sse_panel.py --phase calendar
python src/fetch_sse_panel.py --phase universe
python src/fetch_sse_panel.py --phase ohlc --workers 6   # ~1 h, ~12.6k files
```

The crawler is resumable: it only fetches files that are absent, and writes each file
atomically. A process-wide socket timeout turns a stalled TCP read into a retryable error
(this was a real hang on one 2017 trading day).

## Bid/ask

There is **no** free historical bid/ask for SSE options. This is not an assumption, it is
an audit — see `results/tables/bidask_availability.csv` and §7 of the report:

| Endpoint | Has quotes? | History? |
|---|---|---|
| `option_risk_indicator_sse(date)` | no (contracts + Greeks only) | daily since 2016 |
| `option_sse_daily_sina(symbol)` | no (OHLCV only) | full contract life |
| `option_current_day_sse()` | no | current day only |
| `option_sse_spot_price_sina(symbol)` | **yes** (bid/ask/size) | **snapshot only — no date parameter** |

Consequently every spread number in this project is a pre-registered parameter
(`max(25 bp of premium, 1 tick)`), not an observed quote. If you have Level-2 data, the
spread layer is the first thing to replace.

## Redistribution

Market data remains the property of the Shanghai Stock Exchange / Sina. Do not commit
`cache/`. If you publish results derived from it, cite the exchange as the source and
keep this repository's data-free status.
