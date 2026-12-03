"""
main.py - Web version of the Options Scanner (FastAPI).

Vercel picks this file up automatically (FastAPI preset, top-level `app`).
The page itself is public/index.html, served by Vercel's CDN.

Local run:  uvicorn main:app --reload   then open http://127.0.0.1:8000
"""

from __future__ import annotations

import math
import re
import time
from functools import lru_cache
from pathlib import Path

import pandas as pd

from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles

from market_calendar import (LATE_CLOSE, equity_option_cutoff, is_trading_day, last_trading_day, market_open_at, session_quotes_at,
                             previous_session, session_close)
from scanner_core import (BUCKETS, DIVIDEND_YIELD, MAX_DTE, MODES, RISK_FREE_RATE, TICKER_RE,  # noqa: F401
                          FORWARD_PRICED, INDEX_ROOTS, ScanConfig, contract_terms, deliverable_ok, fetch_chain, one_series_per_expiry,  # noqa: F401
                          series_root,
                           format_summary, normalize_ticker, run_scans,
                          validate_settings)

app = FastAPI(title="Options Scanner")

PUBLIC = Path(__file__).parent / "public"
CACHE_TTL = 120  # seconds; warm instances reuse a fetched chain for re-filtering
_cache: dict = {}

COLUMNS = ["type", "expiry", "dte", "strike", "bid", "ask", "last", "mid", "volume", "oi",
           "vol_oi", "iv", "iv_yahoo", "iv_source", "quote", "otm", "spot_used", "spot_source", "moneyness", "ref_method", "ref_supported", "edge_note", "delta", "gamma", "theta", "vega", "ref_iv", "theo", "edge_pct",
           "spread_pct", "bucket", "signal", "contractSymbol", "fetched_at", "lastTradeDate"]


def _clean(v):
    if v is None:
        return None
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    if hasattr(v, "item"):  # numpy scalar -> python
        return _clean(v.item())
    return v


def _get_chain(ticker: str, min_dte: int, max_dte: int):
    """Returns (data, cached, fetched_at): fetched_at is when the quotes were fetched (epoch s)."""
    key = (ticker, min_dte, max_dte)
    hit = _cache.get(key)
    if hit and time.time() - hit[0] < CACHE_TTL:
        return hit[1], True, hit[0]
    data = fetch_chain(ticker, min_dte, max_dte)
    _cache.clear()  # keep memory small: one chain per instance
    now = time.time()
    _cache[key] = (now, data)
    return data, False, now


QUOTE_EVIDENCE_S = 30 * 60  # a near-the-money trade at most this long before retrieval
QUOTE_MAX_AGE_MS = 15 * 60 * 1000  # tickets stop showing entry figures this long after the fetch


def _ms(ts) -> int:
    return int(ts.timestamp() * 1000)


def trade_end(ticker: str, expiry: str, symbol=None) -> dict:
    """When the contract stops trading, as a range, and the closing exercise reference (epoch ms).

    trade_end_earliest .. trade_end: the last trading moment lies in this window. Equity/ETF and
    PM-settled index options: from the expiry session's close (4 p.m. ET, 1 p.m. on early closes;
    the previous session when the exchange is shut) to 15 minutes later (products on Cboe's
    extended session). trade_end_known: True when that upper bound is known. AM-settled index
    series (or an unresolved one): upper bound unknown, earliest = the close of the session
    before expiry.
    exercise_ref: the expiry-day close. For American equity/ETF options it sets the DEFAULT exercise
    decision (holders may instruct otherwise until their broker's deadline); for PM index series it
    fixes the cash settlement. None for AM series (settled on the next morning's opening print).
    """
    am = ticker.lstrip("^").upper() in INDEX_ROOTS and contract_terms(ticker, symbol)["settlement"] != "PM"
    end, known, earliest, ref = _schedule(str(expiry), am)
    return {"trade_end": end, "trade_end_known": known, "trade_end_earliest": earliest, "exercise_ref": ref}


@lru_cache(maxsize=4096)
def _schedule(expiry: str, am_settled: bool) -> tuple:
    """(trade_end, known, earliest, exercise_ref) for one expiry and settlement kind, computed once:
    a broad scan has thousands of rows but only a few expiries. The latest cutoff is derived from
    the close already computed."""
    if am_settled:
        return None, False, _ms(session_close(previous_session(last_trading_day(expiry)))), None
    close = equity_option_cutoff(expiry)
    return _ms(close + LATE_CLOSE), True, _ms(close), _ms(close)


def _chart_chain(chain) -> tuple[list, list]:
    """Compact per-contract arrays for the smile and activity charts."""
    if chain.empty:
        return [], []
    # Chart rows AND per-expiry metadata come from the same single series per expiry, so a smile
    # never joins SPX (AM-settled) and SPXW (PM-settled) points into one curve.
    chain = one_series_per_expiry(chain)
    exp = chain["expiry"].dt.strftime("%Y-%m-%d")
    rows = [
        [e, t[0], round(float(k), 2), round(float(iv), 4), int(v), int(o), round(float(d), 3)]
        for e, t, k, iv, v, o, d in zip(exp, chain["type"], chain["strike"], chain["iv"],
                                        chain["volume"], chain["oi"], chain["delta"])
    ]
    # Per-expiry price and at-the-money IV, so charts for a later expiry use that expiry's own
    # option-implied price (it differs from the summary expiry's) and its own strike window.
    expiries = []
    for (e, dte), g in chain.assign(e=exp).groupby(["e", "dte"], sort=False):
        spot = float(g["spot_used"].iloc[0])
        atm_k = g.loc[(g["strike"] - spot).abs().idxmin(), "strike"]
        atm_iv = float(g.loc[g["strike"] == atm_k, "iv"].mean())
        expiries.append({"expiry": e, "dte": int(dte), "spot": round(spot, 4),
                         "series": (str(g["series"].iloc[0]) if "series" in g and isinstance(g["series"].iloc[0], str) else None),
                         "spot_source": str(g["spot_source"].iloc[0]),
                         "atm_iv": round(atm_iv, 6) if math.isfinite(atm_iv) else None})
    return rows, sorted(expiries, key=lambda x: x["dte"])


def _summary_window(ticker: str, summary: dict, fetched_at: float) -> dict:
    """Adds when the summary's (ATM) quotes were retrieved and until when its market read may be
    shown: the earlier of 15 minutes after retrieval and the summary expiry's earliest cutoff."""
    s = dict(summary)
    got = s.pop("fetched_at", None)
    got = got if isinstance(got, (int, float)) and math.isfinite(got) else fetched_at
    s["asof"] = int(got * 1000)
    until = s["asof"] + QUOTE_MAX_AGE_MS
    if s.get("expiry"):
        t = trade_end(ticker, s["expiry"], s.get("symbol"))
        cut = t["trade_end_earliest"] or t["trade_end"]
        if cut:
            until = min(until, cut)
    s["valid_until"] = until
    # VIX options price off VIX futures; the realised volatility comes from spot VIX history
    s["forward_priced"] = ticker.lstrip("^").upper() in FORWARD_PRICED
    # Was the session open when the summary's quotes were retrieved? A closed-session snapshot
    # (evening, weekend, holiday) is the last session's market, not today's.
    # False until 15 minutes after the open: Yahoo's delayed quotes may still be the prior session's.
    s["market_open"] = session_quotes_at(pd.Timestamp(got, unit="s", tz="UTC"))
    # Evidence the quotes are current: a near-the-money trade in the SAME session as the retrieval,
    # at most 30 minutes before it (15 of them Yahoo's delay). Without it (no recent trades, or
    # a degraded response carrying an old snapshot) the market read is withheld.
    last = s.pop("atm_last_trade", None)
    if isinstance(last, (int, float)) and math.isfinite(last):
        s["atm_last_trade"] = int(last * 1000)
    s["quotes_evidenced"] = _evidenced(got, last)
    return s


def _evidenced(got, last) -> bool:
    """A trade at `last` (epoch s) is evidence that quotes retrieved at `got` are current: same New
    York session day, after the open, and at most QUOTE_EVIDENCE_S before the retrieval."""
    if not (isinstance(last, (int, float)) and math.isfinite(last) and isinstance(got, (int, float))):
        return False
    t_got = pd.Timestamp(got, unit="s", tz="UTC").tz_convert("America/New_York")
    t_last = pd.Timestamp(last, unit="s", tz="UTC").tz_convert("America/New_York")
    return bool(t_last.normalize() == t_got.normalize() and 0 <= got - last <= QUOTE_EVIDENCE_S
                and t_last.hour * 60 + t_last.minute >= 9 * 60 + 30)


def _session_close_ms(ts):
    day = pd.Timestamp(ts, unit="s", tz="UTC").tz_convert("America/New_York").tz_localize(None).normalize()
    return _ms(session_close(day)) if is_trading_day(day) else None


def _last_trades(chain) -> dict:
    """Latest trade time (epoch s) per (expiry, settlement series), from Yahoo's lastTradeDate."""
    if chain.empty or "lastTradeDate" not in chain:
        return {}
    lt = pd.to_datetime(chain["lastTradeDate"], utc=True, errors="coerce")
    exp = chain["expiry"].dt.strftime("%Y-%m-%d")
    series = chain["series"].fillna("") if "series" in chain else pd.Series("", index=chain.index)
    out = {}
    for key, g in lt.groupby([exp, series]):
        g = g.dropna()
        if len(g):
            out[key] = float(g.max().timestamp())
    return out


@app.get("/api/meta")
def meta():
    return {"modes": MODES, "buckets": BUCKETS, "defaults": ScanConfig().__dict__}


@app.get("/api/scan")
def scan(
    # The symbol rule (1-12 characters after trimming) is checked by normalize_ticker; the
    # raw length cap here only stops absurd inputs, so padded "  spy " is still accepted.
    ticker: str = Query(..., min_length=1, max_length=40),
    mode: str = MODES[0],
    bucket: str = "All",
    min_dte: int = Query(0, ge=0, le=MAX_DTE),
    max_dte: int = Query(45, ge=0, le=MAX_DTE),
    min_volume: int = Query(50, ge=0),
    min_oi: int = Query(10, ge=0),
    uoa_ratio: float = Query(1.0, ge=0, allow_inf_nan=False),
    edge_pct: float = Query(5.0, ge=0, allow_inf_nan=False),
    max_spread_pct: float = Query(10.0, ge=0, allow_inf_nan=False),
    min_price: float = Query(0.10, ge=0, allow_inf_nan=False),
):
    # Same validation as the desktop tab (scanner_core), checked before any data is fetched.
    if mode not in MODES:
        raise HTTPException(400, f"Unknown scan type '{mode}'.")
    cfg = ScanConfig(min_volume, min_oi, uoa_ratio, edge_pct, max_spread_pct, min_price, bucket)
    try:
        ticker = normalize_ticker(ticker)
        validate_settings(min_dte, max_dte, cfg)
    except ValueError as exc:
        raise HTTPException(400, str(exc))

    try:
        (spot, chain, summary), cached, fetched_at = _get_chain(ticker, min_dte, max_dte)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except Exception as exc:  # network / Yahoo errors
        raise HTTPException(502, f"Data fetch failed: {exc}")

    result = run_scans(chain, cfg, mode)

    chart_rows, expiries = _chart_chain(chain)
    rows, open_at = [], {}
    last_by_series = _last_trades(chain)
    for rec in result.reindex(columns=COLUMNS).to_dict("records"):
        rec["expiry"] = rec["expiry"].strftime("%Y-%m-%d") if rec["expiry"] is not None else None
        if rec["expiry"]:
            rec.update(trade_end(ticker, rec["expiry"], rec.get("contractSymbol")))
        rec["deliverable_ok"] = deliverable_ok(ticker, rec.get("contractSymbol"))
        rec.update(contract_terms(ticker, rec.get("contractSymbol")))
        # Per-row retrieval time (this expiry's fetch), else the scan's; the session label follows it.
        got = rec.pop("fetched_at", None)
        got = got if isinstance(got, (int, float)) and math.isfinite(got) else fetched_at
        rec["asof"] = int(got * 1000)
        if got not in open_at:
            open_at[got] = session_quotes_at(pd.Timestamp(got, unit="s", tz="UTC"))
        rec["market_open"] = open_at[got]
        # Evidence these quotes are from the current session: a trade in the same expiry and
        # series shortly before retrieval (Yahoo sends no quote time). Without it a ticket shows
        # the figures as unverified, never as a cost to enter.
        # Activity in the series is reported separately; quote freshness needs THIS contract's own
        # last trade (one strike trading says nothing about another strike's bid and ask).
        last = last_by_series.get((rec["expiry"], rec.get("series") or ""))
        rec["series_last_trade"] = int(last * 1000) if last is not None else None
        own = pd.to_datetime(rec.pop("lastTradeDate", None), utc=True, errors="coerce")
        own = float(own.timestamp()) if own is not None and not pd.isna(own) else None
        rec["last_trade_at"] = int(own * 1000) if own is not None else None
        rec["session_evidenced"] = _evidenced(got, own)
        # VIX: the undiscounted forward implied by parity (spot_used is discounted by e^(-rT))
        if rec.get("forward_priced") and rec.get("spot_source") == "parity" and isinstance(rec.get("spot_used"), (int, float)):
            T = max(rec["dte"], 0.5) / 365.0
            rec["forward_level"] = rec["spot_used"] * math.exp((RISK_FREE_RATE - DIVIDEND_YIELD) * T)
        rows.append({k: _clean(v) for k, v in rec.items()})

    return {
        "ticker": ticker,
        "summary": {k: _clean(v) for k, v in _summary_window(ticker, summary, fetched_at).items()},
        "summary_text": format_summary(ticker, summary),
        "contracts": len(chain),
        "two_sided": int((chain["quote"] == "live").sum()) if len(chain) else 0,  # same rule as pricing
        "cached": cached,
        # Oldest retrieval time among the rows (each row also carries its own expiry's): freshness
        # is judged per row. Retrieval time, not quote time: Yahoo sends no quote timestamp.
        "asof": min([r["asof"] for r in rows], default=int(fetched_at * 1000)),
        "served_at": int(time.time() * 1000),  # when this response was built: eligibility is judged from here on
        # Yahoo gives no quote timestamp: these are delayed snapshots, shown as indicative and
        # withdrawn after QUOTE_MAX_AGE_MS. market_open says whether the session was open at the fetch.
        "market_open": session_quotes_at(pd.Timestamp(fetched_at, unit="s", tz="UTC")),
        # Close of the regular session on the retrieval day (None when the exchange was shut):
        # after it, quotes are a snapshot at the close, not a price you could enter at now.
        "session_close": _session_close_ms(fetched_at),
        "quote_max_age_ms": QUOTE_MAX_AGE_MS,
        "r": RISK_FREE_RATE,
        "q": DIVIDEND_YIELD,
        "config": {**cfg.__dict__, "mode": mode},
        "rows": rows,
        "chain": chart_rows,  # [expiry, c/p, strike, iv, volume, oi, delta]
        "expiries": expiries,
    }


# Local development: serve public/ (index.html, charts.js). Registered last so /api routes win.
# On Vercel, public/ is served by the CDN before requests reach this app.
if PUBLIC.is_dir():
    app.mount("/", StaticFiles(directory=PUBLIC, html=True), name="public")
