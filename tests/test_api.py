"""
Deterministic API tests: FastAPI driven in-process (no server, no network), Yahoo stubbed.

Run:  .venv\\Scripts\\python -B tests\\test_api.py      (exit code 1 on any failure)

Checks exact statuses, field-specific errors (before any fetch), exact returned rows, the
live-quote count, per-expiry chart data and partial provider responses.
"""

from __future__ import annotations

import asyncio
import json
import time
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import urlencode

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import main  # noqa: E402
import scanner_core as sc  # noqa: E402
from test_scanner import TODAY, fair_row, raw_row  # noqa: E402

FAILS: list[str] = []


def check(cond, msg):
    if not cond:
        FAILS.append(msg)


async def _get(path, params):
    events, sent = [], False

    async def receive():
        nonlocal sent
        if sent:
            await asyncio.Event().wait()
        sent = True
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(ev):
        events.append(ev)

    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "GET", "scheme": "http",
             "path": path, "root_path": "", "query_string": urlencode(params).encode(), "headers": [],
             "client": ("test", 0), "server": ("test", 80)}
    await main.app(scope, receive, send)
    status = next(e["status"] for e in events if e["type"] == "http.response.start")
    body = b"".join(e.get("body", b"") for e in events if e["type"] == "http.response.body")
    return status, json.loads(body)


def get(**params):
    return asyncio.run(_get("/api/scan", {"ticker": "TEST", **params}))


def fixture(ticker, min_dte, max_dte):
    """Stub for main.fetch_chain."""
    if ticker == "TEST":
        rows = [raw_row(dte=7), raw_row(k=104, dte=30), raw_row(k=106, bid=4.2, ask=3.8, dte=30)]  # last one crossed
    elif ticker == "EXPIRY":  # two expiries whose quotes imply different prices: $100 and $109
        rows = [fair_row(k, kind, dte=dte, spot=spot, iv=iv)
                for dte, spot, iv, ks in ((7, 100.0, .11, range(96, 105)), (45, 109.0, .22, range(103, 116)))
                for k in ks for kind in ("call", "put")]
    elif ticker == "FLAT":
        rows = [fair_row(k, kind) for k in range(94, 108, 2) for kind in ("call", "put")]
    elif ticker == "TRADED":  # REVIEW 20: one strike traded recently, another carries an old quote
        got = pd.Timestamp("2026-12-02 10:00", tz="America/New_York").timestamp()
        rows = [dict(raw_row(dte=7), fetched_at=got,
                     lastTradeDate=pd.Timestamp("2026-12-02 09:55", tz="America/New_York").tz_convert("UTC")),
                dict(raw_row(k=104, dte=7), fetched_at=got,
                     lastTradeDate=pd.Timestamp("2026-12-01 15:40", tz="America/New_York").tz_convert("UTC"))]
    elif ticker == "BELL":  # REVIEW 10: a scan that crosses the opening bell (expiries fetched one by one)
        rows = [dict(raw_row(dte=7), fetched_at=pd.Timestamp("2026-12-02 09:29:50", tz="America/New_York").timestamp()),
                dict(raw_row(k=104, dte=30), fetched_at=pd.Timestamp("2026-12-02 09:45:20", tz="America/New_York").timestamp())]
    else:
        raise ValueError(f"No price data found for '{ticker}'.")
    rows = [r for r in rows if min_dte <= (pd.Timestamp(r["expiry"]) - TODAY).days <= max_dte]
    if not rows:
        raise ValueError("No expiries in window.")
    ch = sc.prepare_chain(pd.DataFrame(rows), 100.0, TODAY)
    closes = pd.Series([100.0] * 25) if ticker == "FLAT" else None
    return 100.0, ch, sc.summarize(ch, 100.0, closes)


def run():
    main._cache.clear()
    with patch.object(main, "fetch_chain", side_effect=fixture) as fetch:
        # exact rows: the crossed 106 call is not live, so Tight Spreads returns only the two live calls
        st, b = get(mode="Tight Spreads")
        check(st == 200 and sorted((r["strike"], r["dte"]) for r in b["rows"]) == [(100, 7), (104, 30)],
              f"Tight Spreads rows {[(r['strike'], r['dte']) for r in b.get('rows', [])]}")
        check(b["two_sided"] == 2 and b["contracts"] == 3, f"live quote count {b.get('two_sided')} of {b.get('contracts')}")
        crossed = next((r for r in b["chain"] if r[2] == 106), None)
        check(isinstance(b.get("asof"), int) and all(isinstance(r.get("trade_end"), int) and r.get("trade_end_known") is True
              for r in b["rows"]), "scan time and per-contract trading cutoff are sent")
        ny = lambda t: int(pd.Timestamp(t, tz="America/New_York").timestamp() * 1000)
        check(isinstance(b.get("served_at"), int) and b["served_at"] >= b["asof"], "response time sent, not before the snapshot")
        win = lambda t, e, s=None: (main.trade_end(t, e, s)["trade_end_earliest"], main.trade_end(t, e, s)["trade_end"],
                                    main.trade_end(t, e, s)["trade_end_known"])
        # REVIEW 9, FINDING 4: equity/ETF cutoff is a window, close .. close + 15 min (extended session
        # membership isn't verified here), with the close as the exercise reference
        check(win("AAPL", "2026-12-04") == (ny("2026-12-04 16:00"), ny("2026-12-04 16:15"), True), "AAPL: 4:00-4:15 p.m. window")
        check(win("SPY", "2026-12-04") == (ny("2026-12-04 16:00"), ny("2026-12-04 16:15"), True), "SPY: 4:00-4:15 p.m. window")
        check(main.trade_end("SPY", "2026-12-04")["exercise_ref"] == ny("2026-12-04 16:00"), "default exercise reference: the 4 p.m. close")
        # exchange calendar: early closes and holidays
        check(win("SPY", "2026-11-27") == (ny("2026-11-27 13:00"), ny("2026-11-27 13:15"), True), "day after Thanksgiving: 1:00-1:15 p.m.")
        check(win("AAPL", "2026-12-24")[0] == ny("2026-12-24 13:00"), "Christmas Eve: 1 p.m. close")
        check(win("AAPL", "2027-03-26")[0] == ny("2027-03-25 16:00"), "Good Friday expiry: previous session")
        check(win("AAPL", "2027-06-18")[0] == ny("2027-06-17 16:00"), "Juneteenth observed Friday: previous session")
        # index series: PM (SPXW, XSP) trade on expiry day like equities; AM (SPX) or unresolved:
        # upper bound unknown, earliest = the session before
        check(win("^SPX", "2026-12-18", "SPXW261218C05000000") == (ny("2026-12-18 16:00"), ny("2026-12-18 16:15"), True)
              and main.trade_end("^SPX", "2026-12-18", "SPXW261218C05000000")["exercise_ref"] == ny("2026-12-18 16:00"), "SPXW: expiry-day window")
        check(win("^XSP", "2026-12-02", "XSP261202P00500000")[2] is True, "XSP is PM-settled")
        for sym in ("SPX261218C05000000", None):
            s = main.trade_end("^SPX", "2026-12-18", sym)
            check(s["trade_end"] is None and s["trade_end_known"] is False and s["exercise_ref"] is None
                  and s["trade_end_earliest"] == ny("2026-12-17 16:00"), f"AM/unresolved index schedule for {sym}: {s}")
        check(main.trade_end("^SPX", "2026-12-07", "SPX261207C05000000")["trade_end_earliest"] == ny("2026-12-04 16:00"), "Monday expiry: earliest is Friday")
        check(main.trade_end("^SPX", "2026-11-30")["trade_end_earliest"] == ny("2026-11-27 13:00"), "earliest after an early close")
        # contract terms on every row
        check(main.contract_terms("^SPX", "SPX261218C05000000") == {"series": "SPX", "settlement": "AM", "exercise_style": "european", "forward_priced": False}
              and main.contract_terms("^SPX", "SPXW261218C05000000")["settlement"] == "PM"
              and main.contract_terms("AAPL", "AAPL261218C00200000")["exercise_style"] == "american"
              and main.contract_terms("^SPX", None)["exercise_style"] is None, "series, settlement and exercise style")
        # deliverable: standard roots only
        check(main.deliverable_ok("AAPL", "AAPL261218C00200000") and main.deliverable_ok("BRK-B", "BRKB261218C00500000")
              and main.deliverable_ok("^SPX", "SPXW261202C05000000") and main.deliverable_ok("^SPX", "SPX261218C05000000"),
              "standard series accepted")
        check(not main.deliverable_ok("AAPL", "AAPL1261218C00200000") and not main.deliverable_ok("SPY", None)
              and not main.deliverable_ok("AAPL", "MSFT261218C00200000"), "adjusted, missing or foreign roots rejected")
        check(isinstance(b.get("market_open"), bool) and b.get("quote_max_age_ms") == 15 * 60 * 1000, "snapshot metadata sent")
        # REVIEW 21: the regular session's close on the retrieval day
        t_wed = pd.Timestamp("2026-12-02 15:00", tz="America/New_York").timestamp()
        t_sat = pd.Timestamp("2026-12-05 11:00", tz="America/New_York").timestamp()
        t_bf = pd.Timestamp("2026-11-27 11:00", tz="America/New_York").timestamp()
        check(main._session_close_ms(t_wed) == ny("2026-12-02 16:00") and main._session_close_ms(t_sat) is None
              and main._session_close_ms(t_bf) == ny("2026-11-27 13:00"), "session close for the retrieval day")
        import market_calendar as mc
        check(mc.market_open_at(pd.Timestamp("2026-12-02 10:00", tz="America/New_York"))
              and not mc.market_open_at(pd.Timestamp("2026-12-02 20:00", tz="America/New_York"))
              and not mc.market_open_at(pd.Timestamp("2026-12-05 11:00", tz="America/New_York"))
              and not mc.market_open_at(pd.Timestamp("2026-11-27 13:30", tz="America/New_York")), "session open/closed")
        check(crossed is not None, "crossed contract still listed in chart data")
        st, b = get(ticker="  test ", mode="Delta Bucket", min_price=0)
        check(st == 200 and b["ticker"] == "TEST" and len(b["rows"]) == 3 and b["cached"], "normalised ticker hits the cache")
        st, b = get(min_price=0.12, uoa_ratio=1.25, edge_pct=5.2, max_spread_pct=9.9)
        check(st == 200 and b["config"]["edge_pct"] == 5.2 and b["config"]["max_spread_pct"] == 9.9, "decimal settings")
        st, b = get(min_volume=0, min_oi=0, uoa_ratio=0, edge_pct=0, max_spread_pct=0, min_price=0)
        check(st == 200, "zero thresholds must be accepted")

        calls = fetch.call_count
        bad = [({"uoa_ratio": "inf"}, 422, "uoa_ratio"), ({"edge_pct": "inf"}, 422, "edge_pct"),
               ({"max_spread_pct": "1e309"}, 422, "max_spread_pct"), ({"min_price": "-inf"}, 422, "min_price"),
               ({"uoa_ratio": "nan"}, 422, "uoa_ratio"), ({"min_volume": -1}, 422, "min_volume"),
               ({"min_oi": ""}, 422, "min_oi"), ({"max_dte": 731}, 422, "max_dte"), ({"min_dte": 30, "max_dte": 7}, 400, None),
               ({"ticker": "SPY;X"}, 400, None), ({"ticker": "ABCDEFGHIJKLM"}, 400, None),
               ({"ticker": "^ABCDEFGHIJKL"}, 400, None), ({"ticker": "   "}, 400, None),
               ({"mode": "Magic"}, 400, None), ({"bucket": "Moonshot"}, 400, None)]
        for params, want, field in bad:
            st, b = get(**params)
            ok = st == want and (field is None or any(e["loc"][-1] == field for e in b.get("detail", [])))
            check(ok, f"{params}: HTTP {st} {str(b.get('detail'))[:120]}, expected {want} on {field}")
        check(fetch.call_count == calls, "invalid input reached the provider")
        for t in ("ABCDEFGHIJKL", "^ABCDEFGHIJK", "  abcdefghijkl  "):  # 12 characters after trimming: accepted
            st, b = get(ticker=t)
            check(st == 400 and "No price data" in str(b.get("detail")), f"{t!r} should pass validation and reach the stub")

        # per-expiry price and ATM IV for the dropdown charts
        st, b = get(ticker="EXPIRY")
        by = {e["dte"]: e for e in b["expiries"]}
        check(abs(by[7]["spot"] - 100) < 0.01 and abs(by[45]["spot"] - 109) < 0.01, f"per-expiry spots {by}")
        check(abs(by[7]["atm_iv"] - .11) < .002 and abs(by[45]["atm_iv"] - .22) < .002, "per-expiry ATM IV")

        # REVIEW 10, FINDING 3: each row carries its own expiry's retrieval time and session state
        st, b = get(ticker="BELL", mode="Delta Bucket", min_price=0)
        by = {r["dte"]: r for r in b.get("rows", [])}
        pre, post = by.get(7), by.get(30)
        check(st == 200 and pre and post and pre["market_open"] is False and post["market_open"] is True
              and post["asof"] - pre["asof"] == 930000 and b["asof"] == pre["asof"],
              f"per-expiry retrieval time and session label: {[(r['dte'], r.get('asof'), r.get('market_open')) for r in b.get('rows', [])]}")
        # REVIEW 20: quote freshness comes from each contract's OWN last trade
        st, b = get(ticker="TRADED", mode="Delta Bucket", min_price=0)
        by = {r["strike"]: r for r in b.get("rows", [])}
        check(st == 200 and by.get(100, {}).get("session_evidenced") is True and by.get(104, {}).get("session_evidenced") is False
              and by[104]["series_last_trade"] == by[100]["last_trade_at"],
              f"per-contract evidence: {[(k, r.get('session_evidenced'), r.get('last_trade_at')) for k, r in by.items()]}")
        # REVIEW 10, FINDING 1: chart rows come from one settlement series per expiry
        idx = sc.prepare_by_series(pd.DataFrame(
            [dict(fair_row(k, kind, dte=7), contractSymbol=f"{root}{(TODAY + pd.Timedelta(days=7)).strftime('%y%m%d')}{kind[0].upper()}{k * 1000:08d}")
             for root in ("SPX", "SPXW") for k in range(96, 105) for kind in ("call", "put")]), 100.0, TODAY)
        rows, exps = main._chart_chain(idx)
        check(len(rows) == len(idx[idx["series"] == "SPXW"]) and len(exps) == 1, f"chart rows {len(rows)} from one series of {len(idx)}")

        # REVIEW 11, FINDING 2: an explicit per-product series map (SPXO is AM-settled, kept)
        check(main.deliverable_ok("^SPX", "SPXO261216C05000000") and not main.deliverable_ok("^SPX", "SPXZ261216C05000000"),
              "SPXO accepted, unknown roots rejected")
        check(main.contract_terms("^SPX", "SPXO261216C05000000")["settlement"] == "AM"
              and main.trade_end("^SPX", "2026-12-16", "SPXO261216C05000000")["trade_end_known"] is False, "SPXO: AM-settled schedule")
        mix = pd.DataFrame([dict(fair_row(k, kind, dte=7), contractSymbol=f"{root}{(TODAY + pd.Timedelta(days=7)).strftime('%y%m%d')}{kind[0].upper()}{k * 1000:08d}")
                            for root in ("SPXO", "SPXW") for k in range(96, 105) for kind in ("call", "put")])
        kept, n = sc.standard_only(mix, "^SPX")
        both = sc.prepare_by_series(kept, 100.0, TODAY)
        check(n == 0 and set(both["series"]) == {"SPXO", "SPXW"} and set(sc.one_series_per_expiry(both)["series"]) == {"SPXW"}
              and sc.primary_series(both, "^SPX") == "SPXW", "mixed SPXO/SPXW expiry: both priced, charts/summary use SPXW")
        # REVIEW 11, FINDING 3: the summary carries its own retrieval time and validity window
        t0 = pd.Timestamp("2026-12-04 15:50", tz="America/New_York").timestamp()
        w = main._summary_window("AAPL", {"expiry": "2026-12-04", "fetched_at": t0}, t0 + 60)
        check(w["asof"] == int(t0 * 1000) and w["valid_until"] == ny("2026-12-04 16:00"), f"summary window ends at the cutoff: {w}")
        w2 = main._summary_window("AAPL", {"expiry": "2026-12-11", "fetched_at": t0}, t0 + 60)
        check(w2["valid_until"] == int(t0 * 1000) + 15 * 60000, "otherwise 15 minutes after retrieval")
        # REVIEW 19: last trade per (expiry, series) and the undiscounted VIX forward
        lt_chain = sc.prepare_by_series(pd.DataFrame(
            [dict(fair_row(k, "call", dte=7), contractSymbol=f"{root}{(TODAY + pd.Timedelta(days=7)).strftime('%y%m%d')}C{k * 1000:08d}",
                  lastTradeDate=pd.Timestamp(ts, tz="UTC"))
             for root, ts in (("SPX", "2026-12-04 15:00"), ("SPXW", "2026-12-04 20:40")) for k in range(98, 102)]), 100.0, TODAY)
        lts = main._last_trades(lt_chain)
        e7 = (TODAY + pd.Timedelta(days=7)).strftime("%Y-%m-%d")
        check(lts[(e7, "SPXW")] == pd.Timestamp("2026-12-04 20:40", tz="UTC").timestamp()
              and lts[(e7, "SPX")] == pd.Timestamp("2026-12-04 15:00", tz="UTC").timestamp(), f"last trade per series {lts}")
        # REVIEW 18: a near-the-money trade in the same session, at most 30 min before retrieval
        ev = lambda last: main._summary_window("AAPL", {"fetched_at": t0, "atm_last_trade": last}, t0)["quotes_evidenced"]
        check(ev(t0 - 10 * 60) is True and ev(t0 - 45 * 60) is False and ev(t0 - 24 * 3600) is False and ev(t0 + 60) is False
              and main._summary_window("AAPL", {"fetched_at": t0}, t0)["quotes_evidenced"] is False, "quote-age evidence window")
        check(main._summary_window("^VIX", {"fetched_at": t0}, t0)["forward_priced"] is True
              and main._summary_window("AAPL", {"fetched_at": t0}, t0)["forward_priced"] is False, "VIX summary flagged forward-priced")
        # REVIEW 14: delayed quotes are the current session's only from open + 15 min to close + 15 min
        import market_calendar as mc2
        at = lambda t: mc2.session_quotes_at(pd.Timestamp(t, tz="America/New_York"))
        check(not at("2026-12-02 09:31") and at("2026-12-02 09:46") and at("2026-12-02 16:10") and not at("2026-12-02 16:20")
              and not at("2026-12-05 11:00"), "delayed-session window")
        # REVIEW 14: DJXW is a standard PM-settled Dow series; unknown roots are reported by name
        check(main.deliverable_ok("^DJX", "DJXW261218C00450000") and main.contract_terms("^DJX", "DJXW261218C00450000")["settlement"] == "PM",
              "DJXW accepted as PM-settled")
        djxw = pd.DataFrame([dict(fair_row(k, kind, dte=7), contractSymbol=f"DJXW{(TODAY + pd.Timedelta(days=7)).strftime('%y%m%d')}{kind[0].upper()}{k * 1000:08d}")
                             for k in range(96, 105) for kind in ("call", "put")])
        check(sc.standard_only(djxw, "^DJX")[1] == 0, "a DJXW-only chain keeps every row")
        rep = sc.drop_report(pd.DataFrame({"contractSymbol": ["AAPL1261218C00200000", "AAPLZ261218C00200000", "AAPL261218C00200000", "junk"]}), "AAPL")
        check(rep == {"adjusted": 1, "unrecognized": {"AAPLZ": 1, "unparsed": 1}}, f"drop report {rep}")
        check(main.contract_terms("^VIX", "VIX261216C00020000")["forward_priced"] is True
              and main.contract_terms("SPY", "SPY261218C00600000")["forward_priced"] is False, "VIX flagged as forward-priced")
        # REVIEW 13: the summary's own session state; a Saturday retrieval is a closed session
        sat = pd.Timestamp("2026-12-05 11:00", tz="America/New_York").timestamp()
        check(w["market_open"] is True and main._summary_window("AAPL", {"expiry": "2026-12-11", "fetched_at": sat}, sat)["market_open"] is False,
              "summary market_open follows its own retrieval time")
        # REVIEW 13: cutoffs are memoized per expiry and settlement kind, holidays per year
        main._schedule.cache_clear()
        t1 = time.perf_counter()
        for i in range(5000):
            main.trade_end("^SPX", ("2026-12-18", "2027-01-15", "2026-12-04")[i % 3], ("SPXW261218C05000000", "SPX261218C05000000")[i % 2])
        dt = time.perf_counter() - t1
        info = main._schedule.cache_info()
        check(info.misses <= 6 and info.hits >= 4990 and dt < 1.0, f"5000 cutoffs: {dt:.3f}s, {info}")
        check(isinstance(b.get("summary", {}).get("valid_until"), int) or st != 200, "every response's summary has a validity window")

        # flat price history: RV 0, ratio omitted, still a valid 200
        st, b = get(ticker="FLAT")
        check(st == 200 and b["summary"]["rv20"] == 0 and "iv_rv" not in b["summary"], "flat history summary")

    # partial provider responses through the real fetch_chain
    e1, e2 = (TODAY + pd.Timedelta(days=7)).strftime("%Y-%m-%d"), (TODAY + pd.Timedelta(days=30)).strftime("%Y-%m-%d")
    good = pd.DataFrame([raw_row()]).drop(columns=["type", "expiry"])
    for label, chains, want in (("missing first expiry", {e1: SimpleNamespace(calls=None, puts=None), e2: SimpleNamespace(calls=good, puts=good)}, 200),
                                ("all missing", {e1: SimpleNamespace(calls=None, puts=None), e2: None}, 400),
                                ("calls only", {e1: SimpleNamespace(calls=good, puts=None), e2: SimpleNamespace(calls=good, puts=pd.DataFrame())}, 200)):
        class T:
            fast_info = {"last_price": 100.0}
            options = [e1, e2]
            def history(self, period):
                return pd.DataFrame({"Close": [100.0] * 25})
            def option_chain(self, exp, c=chains):
                return c[exp]
        main._cache.clear()
        with patch.dict(sys.modules, {"yfinance": SimpleNamespace(Ticker=lambda _: T())}), \
                patch.object(sc, "market_today", return_value=TODAY):
            st, b = get(ticker="PART")
        check(st == want, f"{label}: HTTP {st} {str(b.get('detail'))[:100]}")
        if st == 200 and label == "calls only":
            sm = b["summary"]
            check(sm["expiries_scanned"] == sm["expiries_in_window"] == 2 and
                  sm["expiries_one_sided"] == [{"expiry": e1, "missing": "put", "reason": "not returned"},
                                               {"expiry": e2, "missing": "put", "reason": "not returned"}] and
                  sm["expiries_quote_spot"] == [e1, e2], f"{label} coverage {sm}")
            check(all(r["edge_note"] in ("stock price not confirmed by option quotes", "in the money", "smile lacks support at this strike")
                      for r in b["rows"]), f"{label}: a fallback row got a verdict")
            check(all(e["spot_source"] == "quote" for e in b["expiries"]), f"{label}: calls alone cannot imply a spot {b['expiries']}")
        elif st == 200:
            check(b["summary"]["expiries_scanned"] == 1 and b["summary"]["expiries_missing"] == [e1], f"{label} coverage {b['summary']}")
            check(b["summary"]["expiries_one_sided"] == [], f"{label} one-sided {b['summary']}")


if __name__ == "__main__":
    run()
    if FAILS:
        print(f"{len(FAILS)} FAILED")
        for f in FAILS:
            print(" -", f)
        sys.exit(1)
    print("All API tests passed.")
