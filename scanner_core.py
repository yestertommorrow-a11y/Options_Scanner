"""
scanner_core.py - UI-free logic shared by the Tkinter tab and the web API.

Layers:
    1. Pricing      - bs_model()                    (Black-Scholes price/delta/gamma)
    2. Data         - fetch_chain()                 (yfinance -> prepared chain + summary)
    3. Preparation  - prepare_chain(), summarize()  (mid, spread, delta, ref IV, edge)
    4. Scanners     - scan_uoa / scan_mispricing / scan_tight_spreads / scan_delta_bucket

No tkinter import here, so this module runs on servers (e.g. Vercel) too.
Requires: pandas, numpy, yfinance (yfinance imported lazily, only when fetching).
"""

from __future__ import annotations

import math
import os
import re
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

RISK_FREE_RATE = float(os.environ.get("RISK_FREE_RATE", "0.045"))
DIVIDEND_YIELD = float(os.environ.get("DIVIDEND_YIELD", "0.0"))

BUCKETS = ["Lotto", "Sensible", "Directional", "Deep ITM"]
MAX_DTE = 730
# One symbol rule for every client: after trimming and upper-casing, 1-12 characters in total
# (a leading ^ counts), letters/digits first, then letters, digits, '.', '-' or '='.
TICKER_RE = re.compile(r"(?=.{1,12}$)\^?[A-Z0-9][A-Z0-9.\-=]*")
TICKER_HELP = ("Please enter a ticker symbol such as SPY, AAPL, BRK-B or ^SPX "
               "(up to 12 characters: letters, digits, '.', '-', '^' or '=').")
MODES = [
    "UOA + Mispricing",
    "Unusual Activity",
    "Mispricing",
    "Tight Spreads",
    "Delta Bucket",
]


def normalize_ticker(raw) -> str:
    """Trim and upper-case a symbol; raise ValueError(TICKER_HELP) if it is not a valid symbol.

    Yahoo silently ignores junk such as "SPY;X" and returns SPY, which would put SPY data
    under the wrong name, so anything outside the symbol alphabet is rejected up front.
    """
    t = str(raw or "").strip().upper()
    if not TICKER_RE.fullmatch(t):
        raise ValueError(TICKER_HELP)
    return t


def validate_settings(min_dte, max_dte, cfg: "ScanConfig") -> None:
    """Field-by-field checks shared by the web API and the desktop tab. Raises ValueError."""
    def num(label, v, integer=False):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError(f"{label}: enter a finite number.")
        if integer and v != int(v):
            raise ValueError(f"{label}: enter a whole number.")
        if v < 0:
            raise ValueError(f"{label}: must be at least 0.")
    num("Min DTE", min_dte, True)
    num("Max DTE", max_dte, True)
    if max_dte > MAX_DTE:
        raise ValueError(f"Max DTE: must be at most {MAX_DTE}.")
    if min_dte > max_dte:
        raise ValueError("Min DTE must not exceed Max DTE.")
    num("Min Volume", cfg.min_volume, True)
    num("Min Open Interest", cfg.min_oi, True)
    num("UOA Vol/OI", cfg.uoa_ratio)
    num("Edge %", cfg.edge_pct)
    num("Max Spread %", cfg.max_spread_pct)
    num("Min Mid Price", cfg.min_price)
    if cfg.bucket != "All" and cfg.bucket not in BUCKETS:
        raise ValueError(f"Unknown delta bucket '{cfg.bucket}'.")


# --------------------------------------------------------------------------
# 1. Pricing
# --------------------------------------------------------------------------
_erf = np.vectorize(math.erf, otypes=[float])


def _ncdf(x):
    return 0.5 * (1.0 + _erf(np.asarray(x, dtype=float) / math.sqrt(2.0)))


def _npdf(x):
    x = np.asarray(x, dtype=float)
    return np.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def bs_model(S, K, T, r, q, sigma, is_call):
    """Vectorised Black-Scholes. Returns (price, delta, gamma)."""
    K = np.asarray(K, dtype=float)
    T = np.asarray(T, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    is_call = np.asarray(is_call, dtype=bool)
    with np.errstate(all="ignore"):
        sqrt_t = np.sqrt(T)
        d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * sqrt_t)
        d2 = d1 - sigma * sqrt_t
        disc_r, disc_q = np.exp(-r * T), np.exp(-q * T)
        call = S * disc_q * _ncdf(d1) - K * disc_r * _ncdf(d2)
        put = K * disc_r * _ncdf(-d2) - S * disc_q * _ncdf(-d1)
        price = np.where(is_call, call, put)
        delta = np.where(is_call, disc_q * _ncdf(d1), disc_q * (_ncdf(d1) - 1.0))
        gamma = disc_q * _npdf(d1) / (S * sigma * sqrt_t)
    return price, delta, gamma


def bs_theta_vega(S, K, T, r, q, sigma, is_call):
    """Theta per calendar day and vega per 1 vol point (both in option-price units)."""
    K = np.asarray(K, dtype=float)
    T = np.asarray(T, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    is_call = np.asarray(is_call, dtype=bool)
    with np.errstate(all="ignore"):
        sqrt_t = np.sqrt(T)
        d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * sqrt_t)
        d2 = d1 - sigma * sqrt_t
        disc_r, disc_q = np.exp(-r * T), np.exp(-q * T)
        decay = -S * disc_q * _npdf(d1) * sigma / (2.0 * sqrt_t)
        call = decay - r * K * disc_r * _ncdf(d2) + q * S * disc_q * _ncdf(d1)
        put = decay + r * K * disc_r * _ncdf(-d2) - q * S * disc_q * _ncdf(-d1)
        theta = np.where(is_call, call, put) / 365.0
        vega = S * disc_q * _npdf(d1) * sqrt_t / 100.0
    return theta, vega


def implied_vol(price, S, K, T, r, q, is_call, lo=1e-4, hi=5.0, iters=48):
    """Vectorised Black-Scholes implied volatility by bisection.

    Returns NaN where the price is outside what any volatility in [lo, hi] can produce
    (for example below intrinsic value).
    """
    price = np.asarray(price, dtype=float)
    K = np.broadcast_to(np.asarray(K, dtype=float), price.shape)
    T = np.broadcast_to(np.asarray(T, dtype=float), price.shape)
    is_call = np.broadcast_to(np.asarray(is_call, dtype=bool), price.shape)
    a, b = np.full(price.shape, lo), np.full(price.shape, hi)
    p_lo = bs_model(S, K, T, r, q, a, is_call)[0]
    p_hi = bs_model(S, K, T, r, q, b, is_call)[0]
    ok = np.isfinite(price) & (price > p_lo) & (price < p_hi)
    for _ in range(iters):
        m = (a + b) / 2.0
        below = bs_model(S, K, T, r, q, m, is_call)[0] < price
        a, b = np.where(below, m, a), np.where(below, b, m)
    return np.where(ok, (a + b) / 2.0, np.nan)


# --------------------------------------------------------------------------
# 2. Data
# --------------------------------------------------------------------------
def market_today() -> pd.Timestamp:
    """Today's date in New York, where US options trade and expire.

    Using the computer's local date is wrong outside the US: during the US session
    it is already tomorrow in Australia, which would shift every DTE by one day and
    drop options expiring today.
    """
    return pd.Timestamp.now(tz="America/New_York").normalize().tz_localize(None)


def pick_expiries(expiries: list, max_expiries: int) -> list:
    """Choose up to max_expiries dates spread across the whole window.

    Tickers like SPY list an expiry every trading day; taking only the first N would
    silently stop the scan a week or two out even when Max DTE is 45. Keep the two
    nearest (most active) and spread the rest evenly to the far end of the window.
    """
    if max_expiries < 1:
        raise ValueError("max_expiries must be at least 1.")
    if len(expiries) <= max_expiries:
        return list(expiries)
    if max_expiries == 1:
        return [expiries[0]]  # one slot: the nearest, most active expiry
    # Space by calendar date, not list position: near-term dates are daily, later ones
    # weekly or monthly, so spacing by position would bunch the picks near the start.
    # With 2+ slots the farthest expiry is always included, so the whole window is covered.
    days = np.array([pd.Timestamp(e).value for e in expiries], dtype=float) if isinstance(expiries[0], str) \
        else np.asarray(expiries, dtype=float)
    head = min(2, max_expiries - 1)
    keep = set(range(head))
    slots = max_expiries - head
    targets = [days[-1]] if slots == 1 else np.linspace(days[head], days[-1], slots)
    for target in targets:
        free = [i for i in range(head, len(days)) if i not in keep]
        keep.add(min(free, key=lambda i: abs(days[i] - target)))
    return [expiries[i] for i in sorted(keep)]


# Contract series: a standard series trades under the underlying's own root (index weeklies and
# PM series add W or P: SPXW, NDXP, RUTW). An adjusted series (after a split, merger or special
# dividend) trades under a root such as AAPL1 and may not deliver 100 shares, so it must never be
# priced, paired or averaged together with standard contracts.
# Every option series root listed on each index, with its settlement: "AM" = the next morning's
# opening print, "PM" = the expiry-day close. SPXO is the AM-settled SPX weekly listed alongside
# SPXW on some dates. A root not in the map is rejected as unverified.
INDEX_SERIES = {
    "SPX": {"SPX": "AM", "SPXW": "PM", "SPXO": "AM", "SPXP": "PM"},
    "NDX": {"NDX": "AM", "NDXP": "PM"},
    "RUT": {"RUT": "AM", "RUTW": "PM"},
    "VIX": {"VIX": "AM", "VIXW": "AM"},
    "XSP": {"XSP": "PM"},
    "DJX": {"DJX": "AM", "DJXW": "PM"},
    "OEX": {"OEX": "PM"},
    "XEO": {"XEO": "PM"},
    "XND": {"XND": "PM"},
    "MRUT": {"MRUT": "PM"},
}
INDEX_ROOTS = set(INDEX_SERIES)
FORWARD_PRICED = {"VIX"}  # underlyings whose options price off a futures level, not spot
ROOT_SETTLEMENT = {root: s for roots in INDEX_SERIES.values() for root, s in roots.items()}
OCC_RE = re.compile(r"^([A-Z]+\d?)(\d{6})[CP]\d{8}$")  # root (adjusted series end in a digit), YYMMDD, C/P, strike


def series_root(symbol) -> str | None:
    m = OCC_RE.match(str(symbol or "").strip().upper())
    return m.group(1) if m else None


def deliverable_ok(ticker: str, symbol) -> bool:
    """True only for a standard series (100 shares, or index cash x 100, per contract)."""
    root = series_root(symbol)
    if root is None:
        return False
    base = re.sub(r"[^A-Z0-9]", "", ticker.lstrip("^").upper())
    allowed = set(INDEX_SERIES[base]) if base in INDEX_SERIES else {base}
    return root in allowed


def standard_only(raw: pd.DataFrame, ticker: str) -> tuple[pd.DataFrame, int]:
    """Drop adjusted / unverifiable series before any pricing step (parity spot, paired IV,
    smile). Returns (kept rows, number dropped). Without a contractSymbol column nothing can be
    checked, so rows are kept and the API flags them unverified."""
    if "contractSymbol" not in raw:
        return raw, 0
    ok = raw["contractSymbol"].map(lambda s: deliverable_ok(ticker, s)).astype(bool)
    kept = raw[ok].reset_index(drop=True)
    return kept, int(len(raw) - len(kept))


# Index series that settle on the next morning's opening print (the rest settle at the close).
# Index options are European-style (no early exercise) except OEX.
AMERICAN_INDEX = {"OEX"}


def contract_terms(ticker: str, symbol) -> dict:
    """Series root, settlement and exercise style of one contract (None when unknown)."""
    root = series_root(symbol)
    if ticker.lstrip("^").upper() not in INDEX_ROOTS:
        return {"series": root, "settlement": "physical", "exercise_style": "american", "forward_priced": False}
    if root is None:
        return {"series": None, "settlement": None, "exercise_style": None,
                "forward_priced": ticker.lstrip("^").upper() in FORWARD_PRICED}
    return {"series": root, "settlement": ROOT_SETTLEMENT.get(root),
            "exercise_style": "american" if root in AMERICAN_INDEX else "european",
            # VIX options are priced off the expiry's VIX FUTURE, which can sit far from spot VIX
            "forward_priced": ticker.lstrip("^").upper() in FORWARD_PRICED}


def prepare_by_series(raw: pd.DataFrame, spot: float, today=None) -> pd.DataFrame:
    """prepare_chain run separately for each contract series, so contracts that settle at
    different times (SPX at the open, SPXW at the close, same expiry and strike) are never
    averaged, paired or fitted together. Each row keeps its `series` root."""
    if "contractSymbol" not in raw:
        return prepare_chain(raw, spot, today)
    series = raw["contractSymbol"].map(series_root).fillna("")
    parts = [prepare_chain(g.assign(series=s or None), spot, today) for s, g in raw.groupby(series, sort=True)]
    parts = [p for p in parts if not p.empty]
    return pd.concat(parts, ignore_index=True) if parts else prepare_chain(raw.iloc[:0], spot, today)


def one_series_per_expiry(chain: pd.DataFrame) -> pd.DataFrame:
    """Rows of a single settlement series per expiry (the PM series, e.g. SPXW, when an expiry also
    lists an AM one; else its most common series), for anything that draws or summarises an expiry
    as one curve: smile chart, skew, per-expiry price and ATM IV."""
    if chain.empty or "series" not in chain or chain["series"].nunique() < 2:
        return chain
    keep = []
    for _, g in chain.groupby("expiry", sort=False):
        if g["series"].nunique() > 1:
            pm = g["series"].map(ROOT_SETTLEMENT).eq("PM")
            g = g[pm] if pm.any() else g[g["series"] == g["series"].value_counts().index[0]]
        keep.append(g)
    return pd.concat(keep)


def primary_series(chain: pd.DataFrame, ticker: str):
    """The series the ticker-level summary is built from: the PM index series (SPXW) when listed,
    else the most common one. None when the chain carries no series."""
    if "series" not in chain or chain["series"].isna().all():
        return None
    counts = chain["series"].value_counts()
    base = ticker.lstrip("^").upper()
    pm = [s for s in counts.index if ROOT_SETTLEMENT.get(s) == "PM" and s != base] or \
         [s for s in counts.index if ROOT_SETTLEMENT.get(s) == "PM"]
    return pm[0] if pm else counts.index[0]


def drop_report(raw: pd.DataFrame, ticker: str) -> dict:
    """Why rows were rejected: adjusted series (the root plus a digit, e.g. AAPL1) versus roots
    this app doesn't recognise for the ticker (reported by name, so a missing series can be added)."""
    out = {"adjusted": 0, "unrecognized": {}}
    if "contractSymbol" not in raw:
        return out
    base = re.sub(r"[^A-Z0-9]", "", ticker.lstrip("^").upper())
    for sym in raw["contractSymbol"]:
        if deliverable_ok(ticker, sym):
            continue
        root = series_root(sym)
        if root is not None and re.fullmatch(re.escape(base) + r"[A-Z]?\d", root):
            out["adjusted"] += 1
        else:
            key = root or "unparsed"
            out["unrecognized"][key] = out["unrecognized"].get(key, 0) + 1
    return out


def fetch_chain(ticker: str, min_dte: int, max_dte: int, max_expiries: int = 12):
    """Fetch option chains from yfinance. Returns (spot, chain, summary)."""
    import yfinance as yf  # lazy import so the logic layer is testable offline

    t = yf.Ticker(ticker)
    hist = t.history(period="3mo")
    if hist.empty:
        raise ValueError(f"No price data found for '{ticker}'.")
    spot = float(hist["Close"].iloc[-1])
    try:
        live = t.fast_info["last_price"]
        if live and live > 0:
            spot = float(live)
    except Exception:
        pass

    today = market_today()
    in_window = [
        e for e in t.options
        if min_dte <= (pd.Timestamp(e) - today).days <= max_dte
    ]
    if not in_window:
        raise ValueError(f"No expiries for '{ticker}' between {min_dte} and {max_dte} DTE.")
    expiries = pick_expiries(in_window, max_expiries)

    # Yahoo sometimes returns nothing (or None) for one expiry or one side of it. Keep what
    # did arrive and report the real coverage instead of failing the whole scan.
    # Coverage is counted after preparation (below): a side Yahoo returned whose rows were all
    # unusable is as missing as a side Yahoo never sent.
    frames, returned = [], {}
    for exp in expiries:
        try:
            oc = t.option_chain(exp)
        except Exception:
            oc = None
        # When THIS expiry's quotes were retrieved (expiries are fetched one by one, so a scan can
        # span the opening bell). Yahoo gives no quote timestamp: this is retrieval time, not quote time.
        got_at = time.time()
        sides = []
        for kind in ("call", "put"):
            frame = getattr(oc, kind + "s", None) if oc is not None else None
            if isinstance(frame, pd.DataFrame) and not frame.empty:
                f = frame.copy()
                f["type"] = kind
                f["expiry"] = exp
                f["fetched_at"] = got_at
                frames.append(f)
                sides.append(kind)
        returned[exp] = sides
    if not frames:
        raise ValueError(f"Yahoo returned no option data for '{ticker}' between {min_dte} and {max_dte} DTE.")
    raw = pd.concat(frames, ignore_index=True)
    report = drop_report(raw, ticker)
    raw, dropped = standard_only(raw, ticker)
    if raw.empty:
        unk = ", ".join(sorted(report["unrecognized"]))
        raise ValueError(f"Yahoo returned no standard contracts for '{ticker}': "
                         + (f"{report['adjusted']} adjusted; " if report["adjusted"] else "")
                         + (f"unrecognized series {unk}." if unk else "none usable."))

    chain = prepare_by_series(raw, spot, today)
    main_series = primary_series(chain, ticker)
    base = chain if main_series is None else chain[chain["series"] == main_series]
    summary = summarize(base, spot, hist["Close"])
    summary.update(coverage(chain, returned, len(in_window)))
    summary["nonstandard_dropped"] = dropped
    summary["adjusted_dropped"] = report["adjusted"]
    summary["unrecognized_series"] = report["unrecognized"]
    summary["series"] = main_series
    summary["series_list"] = sorted(chain["series"].dropna().unique().tolist()) if "series" in chain else []
    return spot, chain, summary


def coverage(chain: pd.DataFrame, returned: dict, in_window: int) -> dict:
    """What was actually scanned, from the prepared chain (not from what Yahoo sent).

    returned maps each requested expiry to the sides Yahoo sent. An expiry counts as scanned
    only if usable contracts survived preparation; a side with no usable contracts is listed in
    expiries_one_sided with the reason ("not returned" or "no usable quotes": no live quote and no
    traded price), so an absent side
    is never read as "no signals". expiries_quote_spot lists expiries priced from Yahoo's stock
    quote because the option quotes did not confirm a price (Rich/Cheap withheld there).
    """
    have: dict = {}
    quote_spot = []
    multi = False
    if not chain.empty:
        exp = chain["expiry"].dt.strftime("%Y-%m-%d")
        # A side is usable if some contract on it has a live quote or a traded price; rows that
        # survive only by borrowing the other side's IV (no quote, no last) do not count.
        usable = (chain["quote"] == "live") | (chain["mid"] > 0)
        # Sides are tracked per settlement series: usable SPX calls and SPXW puts on one expiry
        # are not "both sides" (each series is priced and charted on its own).
        series = chain["series"].fillna("") if "series" in chain else pd.Series("", index=chain.index)
        multi = series.nunique() > 1   # name the series only when an expiry can hold more than one
        for (e, sr), g in chain.groupby([exp, series]):
            have.setdefault(e, {})[sr] = set(g.loc[usable[g.index], "type"])
        for e, g in chain.groupby(exp):
            if (g["spot_source"] == "quote").any():
                quote_spot.append(e)
    scanned, missing, one_sided = [], [], []
    for e, sent in returned.items():
        by_series = {sr: sides for sr, sides in have.get(e, {}).items() if sides}
        if not by_series:
            missing.append(e)
            continue
        scanned.append(e)
        for sr, sides in sorted(by_series.items()):
            for kind in ("call", "put"):
                if kind not in sides:
                    one_sided.append({"expiry": e, "missing": kind, **({"series": sr} if multi and sr else {}),
                                      "reason": "no usable quotes" if kind in sent else "not returned"})
    return {"expiries_scanned": len(scanned), "expiries_in_window": in_window,
            "expiries_missing": missing, "expiries_one_sided": one_sided,
            "expiries_quote_spot": sorted(quote_spot)}


# --------------------------------------------------------------------------
# 3. Preparation
# --------------------------------------------------------------------------
PARITY_MAX_WIDTH = 0.02    # a pair whose bid/ask allow a spot range wider than 2% of spot is ignored
PARITY_MAX_RANGE = 0.01    # the agreeing pairs must pin the spot to within 1% of spot


def parity_spot(df: pd.DataFrame, spot: float, r: float, q: float) -> tuple[pd.Series, pd.Series]:
    """Underlying price implied by each expiry's option quotes (put-call parity).

    C - P = S*e^(-qT) - K*e^(-rT)  =>  S = (C - P + K*e^(-rT)) * e^(qT). Yahoo's stock quote can
    be stale (outside US hours it is the previous close while option quotes are not), and a spot
    that is off by 1% skews every IV: puts look expensive and calls cheap.

    The estimate moves every contract in the expiry, so it must be backed by the quotes, not by
    one midpoint. Each strike with live call and put quotes allows a range of spots:
    low = (call bid - put ask + K*e^(-rT))*e^(qT), high = (call ask - put bid + ...)*e^(qT).
    1. Ignore pairs whose range is wider than 2% of spot; take the 5 nearest the money.
    2. Median of their mid-based spots; the pairs whose range contains it agree with it.
    3. Accept only if a majority of the selected pairs agree (a single eligible pair counts as
       its own majority), the agreeing ranges share a common interval (nonempty) no wider than
       1% of spot, and the estimate is within 10% of the quote.
    4. The spot is the median clipped into that common interval, so it is a price every
       agreeing bid and ask allows.
    One very tight pair can pass; one wide pair, several wide or disjoint ones, or a minority
    cannot. Otherwise the quoted spot is kept (and Rich/Cheap is withheld for that expiry).
    Returns (spot per row, source per row: "parity" or "quote").
    """
    out = pd.Series(float(spot), index=df.index)
    src = pd.Series("quote", index=df.index, dtype=object)
    live = df[df["quote"] == "live"]  # crossed or missing quotes never move the spot
    for exp, g in live.groupby("expiry"):
        T = max(float(g["dte"].iloc[0]), 0.5) / 365.0
        disc, grow = math.exp(-r * T), math.exp(q * T)
        c = g[g["type"] == "call"].groupby("strike")[["bid", "ask", "mid"]].mean()
        p = g[g["type"] == "put"].groupby("strike")[["bid", "ask", "mid"]].mean()
        both = c.index.intersection(p.index)
        if len(both) == 0:
            continue
        c, p = c.loc[both], p.loc[both]
        k = both.to_numpy(dtype=float) * disc
        lo = (c["bid"] - p["ask"] + k) * grow
        hi = (c["ask"] - p["bid"] + k) * grow
        mid = (c["mid"] - p["mid"] + k) * grow
        tight = (hi - lo) <= PARITY_MAX_WIDTH * spot
        if not tight.any():
            continue
        near = (c["mid"] - p["mid"])[tight].abs().nsmallest(5).index
        med = float(np.median(mid[near]))
        agree = near[(lo[near] <= med) & (hi[near] >= med)]
        if 2 * len(agree) <= len(near) and not (len(near) == 1 and len(agree) == 1):
            continue  # no majority of the selected quotes supports the estimate
        floor, ceil = float(lo[agree].max()), float(hi[agree].min())
        if not (floor <= ceil and ceil - floor <= PARITY_MAX_RANGE * spot):
            continue  # agreeing ranges have no common price, or pin it only loosely
        est = min(max(med, floor), ceil)
        if 0.9 * spot < est < 1.1 * spot:
            rows = df["expiry"] == exp
            out[rows] = est
            src[rows] = "parity"
    return out, src


SMILE_MIN_STRIKES = 6


def smile_points(e: pd.DataFrame) -> pd.DataFrame:
    """Rows of one expiry that may shape its smile: out-of-the-money, live quote, IV solved
    from that quote, |delta| 0.05-0.95 and a spread of at most 25%."""
    return e[e["otm"] & (e["quote"] == "live") & (e["iv_source"] == "mid")
             & e["delta"].abs().between(0.05, 0.95) & (e["spread_pct"] <= 25)]


OUTLIER_FLOOR = 0.005  # 0.5 vol point: residuals smaller than this are never called outliers


def _fit(k, iv, w, strikes, min_strikes=SMILE_MIN_STRIKES):
    """Vega-weighted quadratic IV(k). Returns (coef, k_min, k_max) of the points used, or None
    if fewer than min_strikes distinct strikes support it (the verdict is then withheld)."""
    if len(k) == 0 or len(np.unique(strikes)) < min_strikes:
        return None
    coef = np.polyfit(k, iv, 2, w=w)
    return coef, float(k.min()), float(k.max())


def smile_inliers(k, iv, w, strikes, max_out=3):
    """Outlier screen, run once per expiry before any reference is built.

    Drop each point in turn and keep the drop that leaves the cleanest fit (smallest weighted
    RMS of the rest). If that point sits far off the clean curve (more than 4x the remaining
    scatter and more than 0.5 vol point), it is an outlier: remove it from every fit and repeat,
    up to max_out times while enough strikes remain. With few points a plain residual test fails,
    because every fit that contains the outlier is bent by it.
    """
    n = len(k)
    keep = np.ones(n, dtype=bool)
    for _ in range(max_out):
        idx = np.flatnonzero(keep)
        if len(np.unique(strikes[idx])) <= SMILE_MIN_STRIKES:
            break  # dropping one more would leave too little support to judge anything
        best = None
        for j in idx:
            m = keep.copy()
            m[j] = False
            res = _fit(k[m], iv[m], w[m], strikes[m], min_strikes=3)
            if res is None:
                continue
            fitted = np.polyval(res[0], k[m])
            rms = math.sqrt(np.average((iv[m] - fitted) ** 2, weights=w[m] ** 2))
            r_j = abs(iv[j] - np.polyval(res[0], k[j]))
            if best is None or rms < best[0]:
                best = (rms, j, r_j)
        if best is None:
            break
        rms, j, r_j = best
        if r_j > max(4 * rms, OUTLIER_FLOOR):
            keep[j] = False
        else:
            break
    return keep


def fit_smile(e: pd.DataFrame, exclude=None):
    """Quadratic smile IV(k), k = ln(K/S), through one expiry's out-of-the-money live IVs.

    Outliers found by smile_inliers() are removed first. exclude: an index label to leave out,
    so a contract never helps build its own reference (an overpriced option would otherwise drag
    the curve toward itself and push its fairly priced neighbours off it).
    Returns (coef, k_min, k_max) or None without enough support. prepare_chain uses the same steps.
    """
    pts = smile_points(e)
    if pts.empty:
        return None
    w = np.sqrt(np.maximum(pts["vega"].to_numpy(), 1e-8))
    pts = pts[smile_inliers(pts["moneyness"].to_numpy(), pts["iv"].to_numpy(), w, pts["strike"].to_numpy())]
    if exclude is not None:
        pts = pts.drop(index=exclude, errors="ignore")
    if pts.empty:
        return None
    return _fit(pts["moneyness"].to_numpy(), pts["iv"].to_numpy(),
                np.sqrt(np.maximum(pts["vega"].to_numpy(), 1e-8)), pts["strike"].to_numpy())


def prepare_chain(raw: pd.DataFrame, spot: float, today=None,
                  r: float = RISK_FREE_RATE, q: float = DIVIDEND_YIELD) -> pd.DataFrame:
    """Normalise a yfinance-style chain and add mid, spread, delta, reference IV, edge."""
    today = (market_today() if today is None else pd.Timestamp(today)).normalize()
    df = raw.copy()
    df["expiry"] = pd.to_datetime(df["expiry"])
    for c in ("strike", "bid", "ask", "lastPrice", "volume", "openInterest", "impliedVolatility"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df[["volume", "openInterest"]] = df[["volume", "openInterest"]].fillna(0)
    df = df.rename(columns={"openInterest": "oi", "impliedVolatility": "iv", "lastPrice": "last"})

    df["dte"] = (df["expiry"] - today).dt.days
    df = df[(df["dte"] >= 0) & (df["strike"] > 0)].copy()
    if df.empty:
        return df.reset_index(drop=True)

    # One quote rule for everything quote-driven (spread, parity spot, IV, smile, Rich/Cheap):
    # "live" = finite bid and ask, both > 0, ask >= bid (a locked quote, ask == bid, is fine).
    # A crossed quote (bid > ask) is not a market; it falls back to the last trade like a
    # missing quote, so it can never pass Tight Spreads or move the implied spot.
    bid, ask = df["bid"].to_numpy(dtype=float), df["ask"].to_numpy(dtype=float)
    with np.errstate(invalid="ignore"):
        priced = np.isfinite(bid) & np.isfinite(ask) & (bid > 0) & (ask > 0)
        two_sided = priced & (ask >= bid)
        crossed = priced & (ask < bid)
    df["quote"] = np.select([two_sided, crossed], ["live", "crossed"], default="none")
    df["mid"] = np.where(two_sided, (bid + ask) / 2.0, df["last"])
    with np.errstate(all="ignore"):
        df["spread_pct"] = np.where(two_sided, (ask - bid) / df["mid"] * 100.0, np.nan)
        df["vol_oi"] = np.where(df["oi"] > 0, df["volume"] / df["oi"], np.nan)

    # IV per strike, taken from the OUT-of-the-money option's live mid and shared with the
    # in-the-money option at the same strike (standard practice for an IV surface):
    # - solving from the mid keeps IV, greeks and edge consistent with the price shown
    #   (Yahoo's impliedVolatility comes from other prices and can be points off the mid);
    # - in-the-money US options are American and trade above European value, so IV solved
    #   from their own price is inflated (often 100%+), which would also distort delta.
    T = np.maximum(df["dte"].to_numpy(dtype=float), 0.5) / 365.0
    is_call = (df["type"] == "call").to_numpy()
    df["spot_used"], df["spot_source"] = parity_spot(df, spot, r, q)
    S = df["spot_used"].to_numpy()
    otm = np.where(is_call, df["strike"] >= S, df["strike"] <= S)
    df["otm"] = otm
    df["iv_yahoo"] = df["iv"]
    own = implied_vol(np.where(two_sided, df["mid"], np.nan), S, df["strike"], T, r, q, is_call)
    pair = (pd.Series(np.where(otm, own, np.nan), index=df.index)
            .groupby([df["expiry"], df["strike"]]).transform("mean").to_numpy())
    # Provenance: mid = solved from this quote; pair = from the OTM option at this strike;
    # rejected = live quote whose mid no volatility can produce (e.g. $150 for a $5 option);
    # crossed = bid above ask; yahoo = no usable quote. Only "mid" can be judged Rich/Cheap.
    src = np.select([otm & np.isfinite(own), ~otm & np.isfinite(pair), np.isfinite(own),
                     two_sided, crossed],
                    ["mid", "pair", "mid", "rejected", "crossed"], default="yahoo")
    df["iv_source"] = src
    df["iv"] = np.select([src == "pair", src == "mid"], [pair, own], default=df["iv_yahoo"])
    # yfinance returns near-zero or huge IVs for dead contracts; drop them.
    keep = ((df["iv"] > 0.01) & (df["iv"] < 5)).to_numpy()
    df, T, is_call, S = df[keep].copy(), T[keep], is_call[keep], S[keep]
    if df.empty:
        return df.reset_index(drop=True)
    _, delta, gamma = bs_model(S, df["strike"], T, r, q, df["iv"], is_call)
    df["delta"], df["gamma"] = delta, gamma
    df["theta"], df["vega"] = bs_theta_vega(S, df["strike"], T, r, q, df["iv"], is_call)

    # Reference IV = the expiry's smile, fitted through its out-of-the-money live IVs and read at
    # this contract's own strike. Comparing with one at-the-money level instead flags every far
    # call "Cheap" and every far put "Rich", because IV slopes along the curve (skew).
    # A contract that helps shape the smile is judged against a fit WITHOUT itself, and only
    # inside the strike range the remaining points cover (no extrapolation to the wings).
    k = np.log(df["strike"].to_numpy() / S)
    df["moneyness"] = k
    ref = np.full(len(df), np.nan)
    supported = np.zeros(len(df), dtype=bool)
    method = np.full(len(df), "", dtype=object)
    pos = {label: i for i, label in enumerate(df.index)}
    for _, idx in df.groupby("expiry").groups.items():
        e = df.loc[idx]
        pts = smile_points(e)
        pk, piv = pts["moneyness"].to_numpy(), pts["iv"].to_numpy()
        pw, pstrike = np.sqrt(np.maximum(pts["vega"].to_numpy(), 1e-8)), pts["strike"].to_numpy()
        clean = smile_inliers(pk, piv, pw, pstrike)  # outliers leave every fit, not just their own
        pts = pts[clean]
        pk, piv, pw, pstrike = pk[clean], piv[clean], pw[clean], pstrike[clean]
        full = _fit(pk, piv, pw, pstrike)
        in_fit = {label: j for j, label in enumerate(pts.index)}
        for label in idx:
            if label in in_fit:
                m = np.ones(len(pts), dtype=bool)
                m[in_fit[label]] = False
                res = _fit(pk[m], piv[m], pw[m], pstrike[m])
            else:
                res = full
            if res is None:
                continue
            coef, lo, hi = res
            i = pos[label]
            ref[i] = float(np.clip(np.polyval(coef, k[i]), 0.01, 5.0))
            method[i] = "smile"
            supported[i] = lo <= k[i] <= hi
    df["ref_iv"], df["ref_method"], df["ref_supported"] = ref, method, supported
    # Without a smile, show a near-the-money median for the worked example only; it is never
    # used for a Rich/Cheap verdict.
    core = df[df["delta"].abs().between(0.3, 0.7) & df["otm"] & (df["iv_source"] == "mid")]
    med = core.groupby(["expiry", "type"])["iv"].median()
    fallback = pd.MultiIndex.from_arrays([df["expiry"], df["type"]]).map(med.get).astype(float)
    need = df["ref_iv"].isna().to_numpy() & np.isfinite(fallback)
    df.loc[need, "ref_iv"] = fallback[need]
    df.loc[need, "ref_method"] = "median"
    theo, _, _ = bs_model(S, df["strike"], T, r, q, df["ref_iv"], is_call)
    df["theo"] = theo
    # Rich/Cheap only for out-of-the-money options with a live quote, an IV solved from that
    # quote, a supported smile reference, and a spot confirmed by the expiry's own option quotes.
    # With Yahoo's stock quote instead, a stale quote shifts every IV in one direction and the
    # smile cannot absorb it (calls look cheap, puts rich), so no verdict is given.
    # edge_note says why any other row has no edge.
    confirmed = (df["spot_source"] == "parity").to_numpy()
    eligible = (df["otm"] & (df["iv_source"] == "mid") & (df["ref_method"] == "smile")
                & df["ref_supported"] & (df["mid"] > 0)).to_numpy() & confirmed
    with np.errstate(all="ignore"):
        df["edge_pct"] = np.where(eligible, (df["theo"] - df["mid"]) / df["mid"] * 100.0, np.nan)
    src = df["iv_source"].to_numpy()
    df["edge_note"] = np.select(
        [eligible, src == "crossed", src == "rejected", ~df["otm"].to_numpy(), src == "yahoo", ~confirmed],
        ["", "crossed quote", "price outside model bounds", "in the money", "no live quote",
         "stock price not confirmed by option quotes"],
        default="smile lacks support at this strike")

    ad = df["delta"].abs()
    df["bucket"] = np.select(
        [ad < 0.15, ad < 0.35, ad < 0.65],
        ["Lotto", "Sensible", "Directional"],
        default="Deep ITM",
    )
    return df.reset_index(drop=True)


def summarize(chain: pd.DataFrame, spot: float, closes: pd.Series | None = None) -> dict:
    """Ticker-level read: ATM IV, 1-sigma expected move, 25-delta skew, IV vs realised vol."""
    out: dict = {"spot": spot, "spot_quoted": spot}
    if chain.empty:
        return out
    dtes = sorted(chain["dte"].unique())
    pick = next((d for d in dtes if d >= 7), dtes[-1])
    e = chain[chain["dte"] == pick]
    out["dte"] = int(pick)
    out["expiry"] = pd.Timestamp(e["expiry"].iloc[0]).strftime("%Y-%m-%d")
    if "fetched_at" in e and e["fetched_at"].notna().any():
        out["fetched_at"] = float(e["fetched_at"].min())  # when the summary expiry's quotes were retrieved
    if "contractSymbol" in e:
        out["symbol"] = str(e["contractSymbol"].iloc[0])
    if "spot_used" in e:
        spot = float(e["spot_used"].iloc[0])  # option-implied price for this expiry
        out["spot"] = spot
        out["spot_source"] = str(e["spot_source"].iloc[0]) if "spot_source" in e else "quote"

    atm_strike = e.loc[(e["strike"] - spot).abs().idxmin(), "strike"]
    atm_iv = float(e.loc[e["strike"] == atm_strike, "iv"].mean())
    out["atm_strike"] = float(atm_strike)
    out["atm_iv"] = atm_iv
    # True only when every contract at the ATM strike has a live two-sided quote and an IV solved
    # from quotes (its own mid, or the out-of-the-money option's at that strike), not Yahoo's IV.
    at = e[e["strike"] == atm_strike]
    out["atm_iv_verified"] = bool(
        len(at) and "iv_source" in at and "quote" in at
        and at["iv_source"].isin(["mid", "pair"]).all() and (at["quote"] == "live").all()
        # IV solved against Yahoo's possibly stale stock price is not verified either
        and out.get("spot_source") == "parity")
    out["exp_move"] = spot * atm_iv * math.sqrt(max(pick, 0.5) / 365.0)
    # Provider evidence of quote age: Yahoo sends no quote time, but it does send each contract's
    # last trade time. The latest trade within 2% of the price is the freshest proof these
    # near-the-money quotes belong to a live market.
    # The evidence must come from the EXACT contracts behind ATM IV: the call and put at the ATM
    # strike (a paired IV comes from the out-of-the-money one of these two). The OLDEST of their
    # last trades is what counts, so one fresh leg can't vouch for a stale one, and a missing trade
    # means no evidence at all.
    if "lastTradeDate" in e:
        lt = pd.to_datetime(at["lastTradeDate"], utc=True, errors="coerce")
        if len(lt) and lt.notna().all():
            out["atm_last_trade"] = float(lt.min().timestamp())

    puts, calls = e[e["type"] == "put"], e[e["type"] == "call"]
    if not puts.empty and not calls.empty:
        p25 = puts.iloc[(puts["delta"] + 0.25).abs().to_numpy().argmin()]
        c25 = calls.iloc[(calls["delta"] - 0.25).abs().to_numpy().argmin()]
        out["skew_25d"] = float(p25["iv"] - c25["iv"]) * 100.0  # vol points
        out.update(p25_strike=float(p25["strike"]), p25_iv=float(p25["iv"]), p25_delta=float(p25["delta"]),
                   c25_strike=float(c25["strike"]), c25_iv=float(c25["iv"]), c25_delta=float(c25["delta"]))

    if closes is not None and len(closes) > 21:
        rv = float(np.log(closes).diff().tail(20).std() * math.sqrt(252))
        out["rv20"] = rv
        if rv > 0:
            out["iv_rv"] = atm_iv / rv
    return out


def format_summary(ticker: str, s: dict) -> str:
    parts = [f"{ticker} {s.get('spot', 0):.2f}"]
    if "atm_iv" in s:
        parts.append(f"ATM IV {s['atm_iv'] * 100:.1f}% ({s['dte']}d)")
        parts.append(f"1-sigma move +/-{s['exp_move']:.2f}")
    if "skew_25d" in s:
        parts.append(f"25d skew {s['skew_25d']:+.1f} vol pts")
    if "rv20" in s:
        parts.append(f"20d RV {s['rv20'] * 100:.1f}%")
    if "iv_rv" in s:
        parts.append(f"IV/RV {s['iv_rv']:.2f}")
    cov = coverage_note(s)
    if cov:
        parts.append(cov)
    return "   |   ".join(parts)


def coverage_note(s: dict) -> str:
    """Plain-text data-coverage warning, or "" when every expiry in the window arrived with both
    sides. Missing expiries and one-sided expiries are named so absent signals are not misread."""
    notes = []
    scanned, window = s.get("expiries_scanned"), s.get("expiries_in_window")
    if s.get("expiries_missing"):
        n = len(s["expiries_missing"])
        notes.append(f"no data for {n} expir{'y' if n == 1 else 'ies'}")
    for side in ("put", "call"):
        gone = [o["expiry"] + (f" ({o['series']})" if o.get("series") else "")
                for o in s.get("expiries_one_sided", []) if o["missing"] == side]
        if gone:
            notes.append(f"{side}s missing for {', '.join(gone)}")
    if s.get("expiries_quote_spot"):
        notes.append(f"stock quote used (Rich/Cheap withheld) for {', '.join(s['expiries_quote_spot'])}")
    if not notes and not (scanned is not None and window is not None and window > scanned):
        return ""
    head = f"Scanned {scanned} of {window} expiries in the DTE window" if scanned is not None and window is not None else "Data gaps"
    return head + (": " + "; ".join(notes) if notes else "")


# --------------------------------------------------------------------------
# 4. Scanners  (each returns a Series of signal text indexed like the chain)
# --------------------------------------------------------------------------
@dataclass
class ScanConfig:
    min_volume: int = 50
    min_oi: int = 10
    uoa_ratio: float = 1.0       # volume / open interest
    edge_pct: float = 5.0        # |theo - mid| / mid, versus the fitted smile
    max_spread_pct: float = 10.0
    min_price: float = 0.10
    bucket: str = "All"


def scan_uoa(df: pd.DataFrame, cfg: ScanConfig) -> pd.Series:
    m = (df["volume"] >= cfg.min_volume) & (df["vol_oi"] >= cfg.uoa_ratio)
    sub = df[m]
    return sub["vol_oi"].map(lambda v: f"UOA {v:.1f}x")


def scan_mispricing(df: pd.DataFrame, cfg: ScanConfig) -> pd.Series:
    m = (
        df["delta"].abs().between(0.2, 0.8)
        & (df["mid"] >= cfg.min_price)
        & (df["spread_pct"] <= cfg.max_spread_pct)
        & (df["edge_pct"].abs() >= cfg.edge_pct)
    )
    sub = df[m]
    return sub["edge_pct"].map(lambda v: f"Cheap vs ref IV (+{v:.0f}%)" if v > 0 else f"Rich vs ref IV ({v:.0f}%)")


def scan_tight_spreads(df: pd.DataFrame, cfg: ScanConfig) -> pd.Series:
    m = (
        (df["spread_pct"] <= cfg.max_spread_pct)
        & (df["volume"] >= cfg.min_volume)
        & (df["mid"] >= cfg.min_price)
    )
    return df.loc[m, "spread_pct"].map(lambda v: f"Tight spread {v:.1f}%")


def scan_delta_bucket(df: pd.DataFrame, cfg: ScanConfig) -> pd.Series:
    m = df["mid"] >= cfg.min_price
    if cfg.bucket in BUCKETS:
        m &= df["bucket"] == cfg.bucket
    return df.loc[m, "bucket"].map(lambda b: f"Bucket: {b}")


def run_scans(chain: pd.DataFrame, cfg: ScanConfig, mode: str) -> pd.DataFrame:
    """Apply liquidity filters, run the selected scanners, merge signals per contract."""
    if chain.empty:
        return chain.assign(signal=pd.Series(dtype=str))
    df = chain[(chain["volume"] >= cfg.min_volume) & (chain["oi"] >= cfg.min_oi)]

    scanners = {
        "UOA + Mispricing": [scan_uoa, scan_mispricing],
        "Unusual Activity": [scan_uoa],
        "Mispricing": [scan_mispricing],
        "Tight Spreads": [scan_tight_spreads],
        "Delta Bucket": [scan_delta_bucket],
    }[mode]
    parts = [fn(df, cfg) for fn in scanners]
    parts = [p for p in parts if len(p)]
    if not parts:
        return chain.iloc[0:0].assign(signal="")
    signals = pd.concat(parts).groupby(level=0).agg("; ".join)
    out = df.loc[signals.index].copy()
    out["signal"] = signals
    return out.sort_values("volume", ascending=False)
