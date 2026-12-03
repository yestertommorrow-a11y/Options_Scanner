// Ticket maths and analogy gating for public/tickets.js (no dependencies).
// Run:  node tests/test_tickets.js      (exit code 1 on any failure)
"use strict";
const fs = require("fs");
const path = require("path");
const vm = require("vm");

const root = path.join(__dirname, "..");
const sandbox = { window: {}, Math, isFinite, Number, String, JSON };
vm.runInNewContext(fs.readFileSync(path.join(root, "public", "tickets.js"), "utf8"), sandbox);
const T = sandbox.window.ScanTickets;

const fails = [];
const check = (ok, msg) => { if (!ok) fails.push(msg); };
const near = (a, b, tol = 1e-6) => Math.abs(a - b) <= tol;

// Independent reference maths: a different erfc approximation (Numerical Recipes erfcc, ~1e-7)
// from the Abramowitz-Stegun one in tickets.js, so a shared bug can't hide.
function NR(x) {  // N(x) = 1 - erfc(x / sqrt 2) / 2
  const z = Math.abs(x) / Math.SQRT2, t = 1 / (1 + 0.5 * z);
  const erfc = t * Math.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 +
    t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
  return x >= 0 ? 1 - erfc / 2 : erfc / 2;
}
function bsRef(S, K, Ty, r, q, s, call) {
  if (Ty <= 0) return Math.max(call ? S - K : K - S, 0);
  const d1 = (Math.log(S / K) + (r - q + s * s / 2) * Ty) / (s * Math.sqrt(Ty)), d2 = d1 - s * Math.sqrt(Ty);
  return call ? S * Math.exp(-q * Ty) * NR(d1) - K * Math.exp(-r * Ty) * NR(d2)
              : K * Math.exp(-r * Ty) * NR(-d2) - S * Math.exp(-q * Ty) * NR(-d1);
}
const pAboveRef = (S, X, Ty, r, q, s) => NR((Math.log(S / X) + (r - q - s * s / 2) * Ty) / (s * Math.sqrt(Ty)));

const NOW = Date.UTC(2026, 11, 1, 15, 0);           // scan time: Tue 1 Dec 2026, 10:00 a.m. ET
const H = 3.6e6;                                      // one hour in ms
// The current API shape: snapshot time sent, clock pinned to it (real time is past these cutoffs).
const data = { ticker: "TEST", r: 0.045, q: 0.0, summary: { spot: 100 }, asof: NOW, clock: () => NOW };
const timed = (hours, known = true) => ({ trade_end: NOW + hours * H, trade_end_known: known });
// market weather with a current validity window (the API's valid_until), on the pinned clock
const W = (s, analogyOn) => T.weather({ valid_until: NOW + H, market_open: true, quotes_evidenced: true, ...s }, analogyOn, data);
const dataNow = { ...data, asof: NOW, clock: () => NOW };   // clock pinned: real time is past these cutoffs
const row = (o) => Object.assign({ type: "call", strike: 105, mid: 2, iv: 0.25, dte: 30, spot_used: 100, spot_source: "parity",
  bid: 1.95, ask: 2.05, last: 2, quote: "live", iv_source: "mid", spread_pct: 5, signal: "UOA 2.0x", bucket: "Sensible",
  delta: 0.3, edge_pct: null, theo: null, deliverable_ok: true, trade_end_known: true, exercise_style: "american", session_evidenced: true }, o,
  // default cutoff: dte days ahead (half a day for 0DTE), matching the model's T = max(dte, 0.5) / 365
  "trade_end" in o || "trade_end_earliest" in o ? {} : { trade_end: NOW + Math.max(o.dte ?? 30, 0.5) * 24 * H });

// 1. call: cost, max loss, break-even, chance of profit, toll
{
  const t = T.ticket(row({}), data), Ty = 30 / 365;
  check(t && near(t.cost, 200) && near(t.maxLoss, 200), "call cost / max loss");
  check(near(t.be, 107) && near(t.move, 0.07), `call break-even ${t.be} move ${t.move}`);
  check(near(t.pProfit, pAboveRef(100, 107, Ty, 0.045, 0, 0.25), 1e-5), `call chance of profit ${t.pProfit}`);
  check(near(t.toll, 10, 1e-9) && near(t.tollPct, 0.05), "toll = (ask - bid) x 100");
}
// 2. put: break-even below, chance of profit is the lower tail; break-even <= 0 means 0
{
  const t = T.ticket(row({ type: "put", strike: 95, mid: 1.5 }), data);
  check(near(t.be, 93.5) && t.move < 0, "put break-even");
  check(near(t.pProfit, 1 - pAboveRef(100, 93.5, 30 / 365, 0.045, 0, 0.25), 1e-5), `put chance of profit ${t.pProfit}`);
  check(T.ticket(row({ type: "put", strike: 2, mid: 2, bid: 1.99, ask: 2.01 }), data).pProfit === 0, "put with break-even at zero has no chance of profit");
}

// 3. FINDING 1 (high): no entry figures from rejected, crossed, stale or non-quote prices
{
  const cases = [
    [{ iv_source: "rejected", mid: 150, bid: 149.5, ask: 150.5 }, /outside what any volatility/],
    [{ quote: "crossed", iv_source: "crossed", bid: 4.2, ask: 3.8, mid: 4 }, /Crossed quote/],
    [{ quote: "none", iv_source: "yahoo", bid: 0, ask: 0, mid: 2, last: 2 }, /No live bid and ask: the last trade \(\$2\.00\)/],
    [{ quote: "live", iv_source: "yahoo" }, /No IV could be derived/],
    [{ mid: 0 }, /No usable price/],
    [{ iv: null }, /No usable price/],
  ];
  for (const [o, re] of cases) {
    const r = row(o), st = T.ticketStatus(r, data);
    check(!st.ok && re.test(st.reason), `${JSON.stringify(o)}: status ${JSON.stringify(st)}`);
    check(T.ticket(r, data) === null, `${JSON.stringify(o)}: ticket figures must be withheld`);
    check(T.stepAnalogy(3, r, data) === "" && T.stepAnalogy(8, r, data) === "", `${JSON.stringify(o)}: no analogy on an untradable price`);
  }
  check(T.ticketStatus(row({ iv_source: "pair" }), data).ok, "paired IV with a live quote is usable");
  check(T.ticket(row({ spot_used: null }), { ...data, summary: { spot: null } }) === null, "no figures without a stock price");
}

// 4. FINDING 3: melt is measured on the quoted premium and never exceeds its time value
{
  // live ITM 1-day call, paired IV far above what the quote implies: model mark >> mid
  const r = row({ strike: 100, mid: 1.10, iv_source: "pair", iv: 1.5, dte: 1, spot_used: 101, bid: 1.05, ask: 1.15 });
  const t = T.ticket(r, data);
  check(near(t.tv, 10, 1e-9), `quoted time value ${t.tv}`);
  check(t.theta <= 0 && -t.theta <= t.tv + 1e-9, `melt ${-t.theta} exceeds quoted time value ${t.tv}`);
  check(-t.thetaPct <= t.tv / t.cost + 1e-9, `melt share ${-t.thetaPct} exceeds time-value share`);
  for (const dte of [0, 1, 2, 30, 365]) {
    const u = T.ticket(row({ dte, strike: 101, mid: 1.2, iv: 0.3 }), data);
    check(-u.theta <= u.tv + 1e-9 && -u.thetaPct <= 1 + 1e-9, `dte ${dte}: melt ${-u.theta} vs time value ${u.tv}`);
  }
  // the share comes from the model: same as the model's own one-day share of time value
  const v = T.ticket(row({}), data), Ty = 30 / 365, intr = 0;
  const share = (bsRef(100, 105, Ty, 0.045, 0, 0.25, true) - bsRef(100, 105, Ty - 1 / 365, 0.045, 0, 0.25, true)) /
                (bsRef(100, 105, Ty, 0.045, 0, 0.25, true) - intr);
  check(near(-v.theta, share * v.tv, 1e-3), `melt ${-v.theta} vs model share x quoted time value ${share * v.tv}`);
  // deep ITM with no quoted time value: nothing to melt, and no positive "gain" from a European artefact
  const w = T.ticket(row({ type: "put", strike: 130, mid: 30, bid: 29.9, ask: 30.1, iv_source: "pair", iv: 0.2, dte: 7 }), data);
  check(w.tv === 0 && w.theta === 0, `deep ITM put melt ${w.theta}, time value ${w.tv}`);
}

// 5. FINDING 4: delta chips describe sensitivity, never odds
{
  for (const b of ["Lotto", "Sensible", "Directional", "Deep ITM"]) {
    const c = T.chips(row({ bucket: b })).find(x => /Δ/.test(x.text));
    check(c && !/coin flip|long shot|odds|chance/i.test(c.text) && /sensitivity, not the chance/.test(c.title), `${b} chip: ${c && c.text}`);
  }
  // a long-dated, high-IV call: delta near 0.5 but low odds; the ticket must not call it a coin flip
  const r = row({ bucket: "Directional", delta: 0.5, dte: 365, iv: 1.2, strike: 100, mid: 45, bid: 44.5, ask: 45.5 });
  const t = T.ticket(r, data);
  const words = T.chips(r).map(c => c.text).join(" ") + " " + T.analogies(r, t, data).join(" ");
  check(!/coin flip/i.test(words), "no coin-flip wording");
  check(t.pProfit < 0.3, `model chance of profit ${t.pProfit} should be low here`);
  check(/about \d+% chance/.test(T.analogies(row({ bucket: "Lotto", signal: "" }), T.ticket(row({ bucket: "Lotto", signal: "" }), data), data).join(" ")),
        "Lotto analogy quotes the model chance, not 'usually worthless'");
}

// 6. FINDING 2: presets state what the selected scan enforces on every result
{
  const p = T.PRESETS.cautious;
  const combined = T.presetText("cautious", false, "UOA + Mispricing", p);
  check(/every result has volume ≥ 500, open interest ≥ 500\./.test(combined), `combined: ${combined}`);
  check(/not filtered by spread or price/.test(combined), "combined scan must warn that UOA matches skip spread/price");
  check(!/every result has[^.]*spread/.test(combined), "combined scan must not promise a spread limit on every result");
  const tight = T.presetText("cautious", false, "Tight Spreads", p);
  check(/every result has volume ≥ 500, open interest ≥ 500, spread ≤ 5%, price ≥ \$0\.50\./.test(tight), `tight: ${tight}`);
  check(/Spread and price limits do not apply/.test(T.presetText("cautious", false, "Unusual Activity", p)), "UOA scan text");
  check(/Spread limits do not apply/.test(T.presetText("bold", false, "Delta Bucket", T.PRESETS.bold)), "bucket scan text");
  check(!/every one trades in a deep, cheap market/.test(T.presetText("cautious", true, "UOA + Mispricing", p)), "no overclaiming analogy");
  // every mode the page offers has a rule
  const html = fs.readFileSync(path.join(root, "public", "index.html"), "utf8");
  for (const m of ["UOA + Mispricing", "Unusual Activity", "Mispricing", "Tight Spreads", "Delta Bucket"])
    check(T.APPLIES[m] && html.includes(`"${m}"`), `rule for mode ${m}`);
}

// 7. analogy gating: bargain / insurance lines only on contracts flagged Cheap or Rich
{
  const lines = (r) => T.analogies(r, T.ticket(r, data), data).join(" | ");
  check(!/dollar for|flood insurance/.test(lines(row({ edge_pct: 1.2, theo: 2.02 }))), "UOA-only row must not get a bargain/insurance line");
  const cheap = row({ signal: "Cheap vs ref IV (+20%)", edge_pct: 20, theo: 2.4 });
  check(/a dollar for 83 cents/.test(lines(cheap)), `cheap line: ${lines(cheap)}`);
  const rich = row({ signal: "Rich vs ref IV (-20%)", edge_pct: -20, theo: 1.6 });
  check(/\$1\.25 for a dollar/.test(lines(rich)), `rich line: ${lines(rich)}`);
  check(T.analogies(row({}), T.ticket(row({}), data), data).length <= 2, "at most two analogy lines per ticket");
}
// 8. unconfirmed price: chip and caution line
{
  const r = row({ spot_source: "quote" });
  check(T.chips(r).some(c => c.text === "Price unconfirmed"), "Price unconfirmed chip");
  check(/may not have updated/.test(T.analogies(r, T.ticket(r, data), data)[0] || ""), "unconfirmed-price analogy comes first");
  check(!T.chips(row({})).some(c => c.text === "Price unconfirmed"), "no chip when parity confirmed the price");
}
// 9. market weather
{
  const s = { atm_iv: 0.25, rv20: 0.32, iv_rv: 0.78, atm_iv_verified: true };
  check(W(s, true).tone === "success" && /umbrellas look cheap/.test(W(s, true).text), "cheap weather");
  check(W({ atm_iv: 0.3, rv20: 0.2, iv_rv: 1.5, atm_iv_verified: true }, true).tone === "warning", "pricey weather");
  check(/IV ÷ RV 0\.78/.test(W(s, false).text), "plain weather text");
  check(W({ atm_iv: 0.25, rv20: 0, iv_rv: undefined, atm_iv_verified: true }, true).tone === "neutral", "zero RV handled");
  check(W({}, true) === null, "no ATM IV -> no weather line");
}
// 10. worked-example analogies
{
  check(/about a dollar for a dollar/.test(T.stepAnalogy(12, row({ edge_pct: 1, theo: 2.02 }), data)), "small edge reads as fair");
  check(/so that's all of it/.test(T.stepAnalogy(8, row({ dte: 0, strike: 101, mid: 1.2, ...timed(6) }), dataNow)), "last-day rent wording");
  check(T.stepAnalogy(5, row({}), data) === "", "steps without an analogy return empty");
}
// 11. Balanced preset equals the page's default inputs (so the default view is "Balanced")
{
  const html = fs.readFileSync(path.join(root, "public", "index.html"), "utf8");
  const val = (name) => +html.match(new RegExp(`name="${name}"[^>]*value="([^"]+)"`))[1];
  const b = T.PRESETS.balanced;
  for (const k of Object.keys(b)) check(val(k) === b[k], `balanced preset ${k}=${b[k]} but the form default is ${val(k)}`);
}

// 12. FINDING 5: hidden invalid advanced fields are revealed, without re-entrant validation
{
  const html = fs.readFileSync(path.join(root, "public", "index.html"), "utf8");
  const fn = (html.match(/function revealInvalid\(\) \{[\s\S]*?\n\}/) || [""])[0];
  check(fn && /\.adv input/.test(fn) && /setAdvanced\(true\)/.test(fn) && /\.focus\(\)/.test(fn), "revealInvalid opens settings and focuses the field");
  check(/validity\.valid/.test(fn) && !/checkValidity\(\)/.test(fn),
        "revealInvalid must read validity.valid: checkValidity() fires 'invalid' and re-enters the listener (stack overflow)");
  check(/addEventListener\("invalid"[\s\S]{0,80}revealInvalid/.test(html) && /\$\("scan"\)\.addEventListener\("click"[\s\S]{0,60}revealInvalid/.test(html),
        "revealInvalid is wired to the scan button and to invalid events");
}

// 13. REVIEW 2, FINDING 1 (high): paired IV never vouches for an impossible premium
{
  const cases = [
    [{ iv_source: "pair", strike: 90, mid: 125, bid: 124, ask: 126 }, /more than the stock itself costs/],   // call above the stock
    [{ iv_source: "pair", type: "put", strike: 110, mid: 130, bid: 129, ask: 131 }, /more than the strike pays out/],
    [{ iv_source: "pair", strike: 80, mid: 12, bid: 11.9, ask: 12.1 }, /below the \$20\.00 the option is already worth/],
  ];
  for (const [o, re] of cases) {
    const r = row(o), st = T.ticketStatus(r, data);
    check(!st.ok && re.test(st.reason), `${JSON.stringify(o)}: status ${JSON.stringify(st)}`);
    check(T.ticket(r, data) === null, `${JSON.stringify(o)}: no cost / break-even / melt from an impossible quote`);
  }
  // spot falls back to the summary when the row has none
  check(!T.ticketStatus(row({ iv_source: "pair", spot_used: undefined, strike: 90, mid: 125 }), data).ok, "bounds use the summary spot as fallback");
  const okItm = row({ iv_source: "pair", strike: 90, mid: 10.6, bid: 10.5, ask: 10.7, delta: 0.8 });
  check(T.ticketStatus(okItm, data).ok && T.ticket(okItm, data), "a sane in-the-money paired-IV quote still gets a ticket");
}
// 14. REVIEW 2, FINDING 2: no cheap/expensive weather from Yahoo-fallback ATM IV, and no profit forecasts
{
  for (const v of [false, undefined]) {
    const w = W({ atm_iv: 0.08, rv20: 0.22, iv_rv: 0.36, atm_iv_verified: v }, true);
    check(w.tone === "neutral" && /Yahoo's estimate/.test(w.text) && !/cheap/.test(w.text), `unverified ATM IV (${v}) -> neutral, ${w.text}`);
    check(/no IV vs realised comparison/.test(W({ atm_iv: 0.08, rv20: 0.22, iv_rv: 0.36, atm_iv_verified: v }, false).text), "plain unverified text");
  }
  for (const ratio of [0.5, 1.5]) {
    const t = W({ atm_iv: 0.2, rv20: 0.2 / ratio, iv_rv: ratio, atm_iv_verified: true }, true).text;
    check(!/win|collect|profit/i.test(t) && /doesn't forecast/.test(t), `weather must not predict who profits: ${t}`);
  }
}
// 15. REVIEW 2, FINDING 3: worked example uses the same Cheap/Rich gate as the card
{
  const actOnly = row({ signal: "UOA 3.0x", edge_pct: 20, theo: 2.4, mid: 2, bid: 1.4, ask: 2.6, spread_pct: 60 });
  const a = T.stepAnalogy(12, actOnly, data);
  check(!/for 83 cents|dollar for \d+ cents|insurance/.test(a) && /didn't flag/.test(a), `activity-only row must not read as a bargain: ${a}`);
  const richOnly = row({ signal: "UOA 3.0x", edge_pct: -20, theo: 1.6, mid: 2 });
  check(!/insurance/.test(T.stepAnalogy(12, richOnly, data)), "activity-only rich edge must not read as overpaying");
  const flagged = row({ signal: "Cheap vs ref IV (+20%)", edge_pct: 20, theo: 2.4, mid: 2 });
  check(/buying a dollar for 83 cents/.test(T.stepAnalogy(12, flagged, data)), "flagged Cheap row keeps the bargain line");
  check(!T.analogies(actOnly, T.ticket(actOnly, data), data).some(l => /dollar for/.test(l)), "card and worked example agree");
}

// 16. REVIEW 3, FINDING 1 (high): a whole quote below intrinsic is never a ticket
{
  const d600 = { ...data, summary: { spot: 600 } };
  const below = row({ iv_source: "pair", spot_used: 600, strike: 595, mid: 2.1, bid: 2.0, ask: 2.2, delta: 0.9 });
  const st = T.ticketStatus(below, d600);
  check(!st.ok && /below the \$5\.00/.test(st.reason) && T.ticket(below, d600) === null, `quote under intrinsic: ${JSON.stringify(st)}`);
  const tick = row({ iv_source: "pair", spot_used: 600, strike: 595, mid: 4.99, bid: 4.9, ask: 5.08, delta: 0.9 });
  check(T.ticketStatus(tick, d600).ok, "a mid one cent under intrinsic is within a tick and still usable");
}
// 17. REVIEW 3, FINDING 2: weather stays neutral when the stock price wasn't confirmed
{
  const w = W({ atm_iv: 0.39, rv20: 0.2, iv_rv: 1.95, atm_iv_verified: false, spot_source: "quote" }, true);
  check(w.tone === "neutral" && /didn't confirm/.test(w.text) && !/cost more|cheap/.test(w.text), `stale spot weather: ${w.text}`);
  check(/unconfirmed stock price/.test(W({ atm_iv: 0.39, rv20: 0.2, iv_rv: 1.95, atm_iv_verified: false, spot_source: "quote" }, false).text), "plain stale-spot text");
}
// 18. REVIEW 3, FINDING 3: melt through expiry is the whole quoted time value; unknown when the model can't split it
{
  const d600 = { ...data, asof: NOW, clock: () => NOW, summary: { spot: 600 } };
  const put1 = row({ type: "put", iv_source: "pair", spot_used: 600, strike: 610, mid: 10.15, bid: 10.05, ask: 10.25, iv: 0.149, dte: 0, delta: -0.9, bucket: "Deep ITM", ...timed(6) });
  const t1 = T.ticket(put1, d600);
  check(t1 && near(t1.tv, 15, 1e-6) && near(t1.theta, -15, 1e-6), `1-day put loses all $15 of time value, got ${t1 && t1.theta}`);
  check(/\$15 per contract of the \$15 time value/.test(T.stepAnalogy(8, put1, d600)), "step 8 states the full loss at expiry");
  const put5 = row({ type: "put", iv_source: "pair", spot_used: 600, strike: 700, mid: 101, bid: 100.8, ask: 101.2, iv: 0.05, dte: 30, delta: -1, bucket: "Deep ITM" });  // European value ~ $97 < $100 intrinsic
  const t5 = T.ticket(put5, d600);
  check(t5 && t5.theta === null && t5.thetaPct === null, `model at/below intrinsic before expiry -> melt unknown, got ${t5 && t5.theta}`);
  check(/can't be read/.test(T.stepAnalogy(8, put5, d600)), "step 8 says melt is unknown");
  check(!T.analogies(put5, t5, d600).some(l => /NaN|null/.test(l)), "no NaN/null text when melt is unknown");
}

// 19. REVIEW 4, FINDING 1 (high): timing comes from the trading cutoff, not the calendar date
{
  const ended = row({ dte: 0, ...timed(-1) });
  const st = T.ticketStatus(ended, dataNow);
  check(!st.ok && /Trading in this contract ended Tue, Dec 1/.test(st.reason) && T.ticket(ended, dataNow) === null,
        `quotes after the cutoff: ${JSON.stringify(st)}`);
  // REVIEW 5, FINDING 1: eligibility is judged NOW, not at the snapshot time
  const atClose = row({ dte: 0, ...timed(1) });                     // cutoff 11:00 a.m.
  const cachedAfter = { ...data, asof: NOW, clock: () => NOW + 2 * H }; // 10:00 snapshot shown at 12:00
  check(!T.ticketStatus(atClose, cachedAfter).ok && T.ticket(atClose, cachedAfter) === null, "cached snapshot served after the cutoff: no ticket");
  // REVIEW 7, FINDING 5: a slow browser clock can't extend eligibility (server time + monotonic elapsed)
  {
    let wall = NOW - 30 * 60000, perf = 1000;             // browser clock 30 minutes slow
    class SlowDate extends Date { static now() { return wall; } }
    const sb = { window: {}, Math, isFinite, Number, String, JSON, Date: SlowDate, performance: { now: () => perf } };
    vm.runInNewContext(fs.readFileSync(path.join(root, "public", "tickets.js"), "utf8"), sb);
    const T2 = sb.window.ScanTickets;
    const { clock: _c, ...noHook } = data;              // no test clock: exercise the real one
    const resp = { ...noHook, asof: NOW + 55 * 60000, served_at: NOW + 55 * 60000, recv_perf: 1000 };  // received 5 min before an 11:00 cutoff
    check(T2.ticketStatus(atClose, resp).ok, "before the cutoff (server time)");
    perf += 6 * 60000; wall += 6 * 60000;                  // 6 minutes pass on both clocks
    check(!T2.ticketStatus(atClose, resp).ok, "slow wall clock: cutoff still applies on server-anchored time");
    check(near(T2.now(resp), NOW + 61 * 60000, 1), "now = served_at + monotonic elapsed");
  }
  let clockNow = NOW;
  const openPage = { ...data, asof: NOW, clock: () => clockNow };
  check(T.ticketStatus(atClose, openPage).ok, "before the cutoff: ticket shown");
  check(T.nextCutoff([atClose, row({ ...timed(5) }), row({})], openPage) === NOW + 15 * 60000, "next redraw: the quotes' 15-minute freshness deadline");
  check(T.nextCutoff([atClose], { ...data, asof: NOW + 50 * 60000, clock: () => NOW + 50 * 60000 }) === NOW + H,
        "cutoff before the freshness deadline: redraw at the cutoff");
  clockNow = NOW + H;
  check(!T.ticketStatus(atClose, openPage).ok && T.nextCutoff([atClose], openPage) === null, "page left open across the cutoff: figures withdrawn");
  const html = fs.readFileSync(path.join(root, "public", "index.html"), "utf8");
  check(/const now = ScanTickets\.now\(data\);[\s\S]{0,700}nextCutoff\(rows, data, now\)[\s\S]{0,200}setTimeout\(refreshTimed, [^;]*next - now/.test(html),
        "page schedules the redraw on the same server-anchored clock");
  check(/d\.recv_perf = performance\.now\(\)/.test(html), "response arrival is anchored with performance.now()");
  // REVIEW 5, FINDING 2: an unresolved index series is not suppressed; it says the cutoff is unknown
  const unknown = row({ dte: 1, trade_end: null, trade_end_known: false, trade_end_earliest: NOW + 5 * H });
  const tu = T.ticket(unknown, dataNow);
  check(T.ticketStatus(unknown, dataNow).ok && tu && !tu.byExpiry && tu.hoursLeft === null, "unknown cutoff: ticket shown, no expiry claim");
  const unknown0 = row({ dte: 0, trade_end: null, trade_end_known: false });
  check(/didn't say when this contract stops trading/.test(T.ticketStatus(unknown0, dataNow).reason) && T.ticket(unknown0, dataNow) === null,
        "unknown cutoff on expiry day: not shown as tradable");
  // REVIEW 7, FINDING 3: AM-settled index after its possible final session (Thu 5:05 p.m., Friday expiry)
  const amFri = row({ dte: 1, trade_end: null, trade_end_known: false, trade_end_earliest: NOW + 6 * H });  // Thu 4 p.m.
  const thu505 = { ...data, asof: NOW + 7 * H + 5 * 60000, clock: () => NOW + 7 * H + 5 * 60000 };
  const sAm = T.ticketStatus(amFri, thu505);
  check(!sAm.ok && /may have stopped trading/.test(sAm.reason) && T.ticket(amFri, thu505) === null, `index after its earliest cutoff: ${JSON.stringify(sAm)}`);
  check(T.ticketStatus(amFri, { ...data, asof: NOW, clock: () => NOW }).ok, "index before its earliest cutoff: shown");
  check(T.nextCutoff([amFri], { ...data, asof: NOW + 5.9 * H, clock: () => NOW }) === NOW + 6 * H, "redraw at the earliest plausible cutoff");
  check(T.chips(unknown).some(c => c.text === "Cutoff unknown"), "unknown cutoff chip");
  check(!T.chips(row({ ...timed(5) })).some(c => c.text === "Cutoff unknown"), "no chip when the cutoff is known");
  // 9:30 a.m. scan, expiry tomorrow at 4 p.m.: 30.5 hours left, so NOT all time value goes "by tomorrow"
  const d930 = { ...data, asof: NOW - 0.5 * H, clock: () => NOW - 0.5 * H };
  const t30 = T.ticket(row({ dte: 1, ...timed(30) }), d930);
  check(t30 && !t30.byExpiry && near(t30.hoursLeft, 30.5) && t30.theta >= -t30.tv - 1e-9, `30.5h left: no "by expiry" claim: ${t30 && t30.theta} of ${t30 && t30.tv}`);
  const t6 = T.ticket(row({ dte: 0, strike: 101, mid: 1.2, ...timed(6) }), dataNow);
  check(t6.byExpiry && near(t6.theta, -t6.tv, 1e-9), "under 24h of trading: all quoted time value melts by expiry");
  // REVIEW 8, FINDING 1 (high): a main-branch API response (no deliverable flag, snapshot time or
  // cutoff) never produces entry tickets, even an hour after expiry, and schedules no redraw
  const legacyRow = { type: "call", strike: 105, mid: 2, iv: 0.25, dte: 0, spot_used: 100, spot_source: "parity", bid: 1.95, ask: 2.05,
    last: 2, quote: "live", iv_source: "mid", spread_pct: 5, signal: "UOA 2.0x", bucket: "Sensible", delta: 0.3, expiry: "2026-12-01" };
  const legacyData = { ticker: "TEST", r: 0.045, q: 0.0, summary: { spot: 100 }, rows: [legacyRow], clock: () => NOW + 7 * H };
  const sl = T.ticketStatus(legacyRow, legacyData);
  check(!sl.ok && /didn't confirm this is a standard/.test(sl.reason) && T.ticket(legacyRow, legacyData) === null, `legacy row: ${JSON.stringify(sl)}`);
  check(/didn't say when these quotes were taken/.test(T.ticketStatus({ ...legacyRow, deliverable_ok: true }, legacyData).reason), "no snapshot time: withheld");
  check(/didn't say when this contract stops trading/.test(T.ticketStatus({ ...legacyRow, deliverable_ok: true }, { ...legacyData, asof: NOW + 7 * H }).reason),
        "no cutoff: withheld");
  check(T.stepAnalogy(8, legacyRow, legacyData) === "", "legacy row: no analogy figures either");
}
// 20. REVIEW 4, FINDING 2: presets are next-scan settings; results name the settings they used
{
  const cfg = { mode: "UOA + Mispricing", min_volume: 10, min_oi: 0, uoa_ratio: 0.5, edge_pct: 3, max_spread_pct: 25, min_price: 0.05 };
  check(T.sameSettings(cfg, { ...T.PRESETS.bold, mode: "UOA + Mispricing" }), "bold config matches the bold preset");
  check(!T.sameSettings(cfg, { ...T.PRESETS.cautious, mode: "UOA + Mispricing" }), "cautious form differs from a bold scan");
  check(!T.sameSettings(cfg, { ...T.PRESETS.bold, mode: "Mispricing" }), "mode change counts as different");
  check(/^UOA \+ Mispricing: volume ≥ 10, open interest ≥ 0, Vol\/OI ≥ 0\.5, spread ≤ 25%, price ≥ \$0\.05, edge ≥ 3%\.$/.test(T.appliedText(cfg)), T.appliedText(cfg));
  const html = fs.readFileSync(path.join(root, "public", "index.html"), "utf8");
  const sp = (html.match(/function showPreset\(\) \{[\s\S]*?\n\}/) || [""])[0];
  check(/Next scan/.test(sp) && /sameSettings\(data\.config/.test(sp) && /appliedText\(data\.config\)/.test(sp), "showPreset labels next-scan settings and shows applied ones");
  check(/data = d; rows = d\.rows;[^\n]*\n\s*showPreset\(\);/.test(html), "showPreset re-runs when a response (possibly in flight during a preset change) arrives");
  check(/id="applied"/.test(html), "applied-settings line exists");
}
// 21. REVIEW 4, FINDING 3: the IV ÷ RV card gives no verdict from unverified ATM IV
{
  const html = fs.readFileSync(path.join(root, "public", "index.html"), "utf8");
  const card = (html.match(/cards\.push\(\["IV ÷ RV"[\s\S]*?\]\);/) || [""])[0];
  check(/marketRead\(s, data\)/.test(card) && card.indexOf("Not compared") < card.indexOf("favours buyers"), "IV/RV verdict gated on the shared market-read gate");
  check(T.marketRead({ valid_until: NOW + H, market_open: true, quotes_evidenced: true, atm_iv_verified: false, spot_source: "quote" }, data).ok === false,
        "the gate includes ATM IV verification");
}

// 22. REVIEW 6, FINDING 2 (high): quote snapshots expire; labels say indicative
{
  const at = (min) => ({ ...data, asof: NOW, clock: () => NOW + min * 60000 });
  check(T.ticketStatus(row({}), at(10)).ok, "10-minute-old snapshot still shown");
  const old = T.ticketStatus(row({}), at(22 * 60));
  check(!old.ok && /fetched 1320 minutes ago/.test(old.reason) && T.ticket(row({}), at(22 * 60)) === null, `22-hour-old snapshot withheld: ${old.reason}`);
  check(!T.ticketStatus(row({}), { ...at(16), quote_max_age_ms: 15 * 60000 }).ok, "past the server's freshness limit");
  const src = fs.readFileSync(path.join(root, "public", "tickets.js"), "utf8");
  check(/Cost at last session's quote/.test(src) && /Cost to enter \(indicative\)/.test(src) && /indicative, not a live price/.test(src),
        "cost is labelled indicative, or last session's when the market was closed");
}
// 23. REVIEW 6, FINDING 3 (high): adjusted / non-standard deliverables get no payoff figures
{
  const adj = row({ type: "put", strike: 5, mid: 4.6, bid: 4.5, ask: 4.7, deliverable_ok: false });
  const st = T.ticketStatus(adj, data);
  check(!st.ok && /adjusted or non-standard/.test(st.reason) && T.ticket(adj, data) === null, `adjusted series withheld: ${JSON.stringify(st)}`);
  check(T.ticketStatus(row({ deliverable_ok: true }), data).ok, "standard series still shown");
}
// 24. REVIEW 6, FINDING 4: an index series (no known cutoff, may settle next morning) gets no expiry-melt claim
{
  const am = row({ dte: 1, strike: 101, mid: 1.2, trade_end: null, trade_end_known: false, trade_end_earliest: NOW + 5 * H });
  const t = T.ticket(am, dataNow);
  check(t && !t.byExpiry && t.theta === null && /settlement time isn't known/.test(t.meltWhy), `index last-day melt withheld, not forced to 100%: ${t && t.theta}`);
  const am5 = T.ticket(row({ dte: 5, strike: 101, mid: 1.2, trade_end: null, trade_end_known: false, trade_end_earliest: NOW + 90 * H }), dataNow);
  // equity: decay runs to settlement (the 4 p.m. close), not to the 4:15 option close
  const spy = T.ticket(row({ dte: 0, strike: 101, mid: 1.2, trade_end: NOW + 6.25 * H, exercise_ref: NOW + 6 * H }), dataNow);
  check(spy && near(spy.hoursLeft, 6) && spy.byExpiry, "hours run to the closing exercise reference, not the 4:15 option close");
  // REVIEW 8, FINDING 3: between the 4 p.m. close (default exercise reference) and the 4:15 option
  // close, a snapshot gets no "all time value gone" claim: after-hours moves still matter
  const after = { ...data, asof: NOW + 6.1 * H, clock: () => NOW + 6.1 * H };
  const tAfter = T.ticket(row({ dte: 0, strike: 101, mid: 1.2, trade_end: NOW + 6.25 * H, exercise_ref: NOW + 6 * H }), after);
  check(tAfter && tAfter.theta === null && !tAfter.byExpiry && /after-hours moves/.test(tAfter.meltWhy), `after the closing reference: ${tAfter && tAfter.meltWhy}`);
  check(/unless the stock moves after hours/.test(T.stepAnalogy(8, row({ dte: 0, strike: 101, mid: 1.2, trade_end: NOW + 6.25 * H, exercise_ref: NOW + 6 * H }), dataNow)),
        "expiry-day wording names the close as the default exercise reference");
  check(am5 && am5.theta !== null && am5.theta > -am5.tv + 1e-9, "index series further out: model daily melt still shown");
  check(!/stops trading within a day/.test(T.stepAnalogy(8, am, dataNow)), "no 'all of it' wording for an index series");
}

// 25. REVIEW 7, FINDING 2 (high): the worked example refuses adjusted / unverified series
{
  const html = fs.readFileSync(path.join(root, "public", "index.html"), "utf8");
  const sw = (html.match(/function showWorking\(r\) \{[\s\S]{0,1500}/) || [""])[0];
  check(/if \(r\.deliverable_ok !== true\)/.test(sw) && /return;/.test(sw) && sw.indexOf("deliverable_ok") > -1 && sw.indexOf("deliverable_ok") < sw.indexOf("const S ="),
        "showWorking checks the deliverable before any standard-contract formula");
}

// 26. REVIEW 8, FINDING 4: the open worked example is redrawn when the cards' timer fires
{
  const html = fs.readFileSync(path.join(root, "public", "index.html"), "utf8");
  const fn = (html.match(/function refreshTimed\(\) \{[\s\S]*?\n\}/) || [""])[0];
  check(/renderTickets\(\)/.test(fn) && /showWorking\(selected\)/.test(fn), "timer refreshes the cards and the selected worked example");
  const rt = (html.match(/function renderTickets\(\) \{[\s\S]*?\n\}/) || [""])[0];
  check(/ScanTickets\.render\(/.test(rt) && !/ScanTickets\.render\(/.test(fn), "renderTickets itself draws the cards (refreshTimed only re-calls it)");
  const sw = (html.match(/function showWorking\(r\) \{[\s\S]*?\n\}/) || [""])[0];
  check(/ticketStatus\(r, data\)/.test(sw) && /Historical snapshot/.test(sw), "worked example marks an expired / stale contract's figures as historical");
}

// 27. REVIEW 9, FINDING 1 (high): no model odds once the exercise reference has passed, or with an unknown horizon
{
  const r0 = row({ dte: 0, strike: 101, mid: 1.2, trade_end: NOW + 6.25 * H, trade_end_earliest: NOW + 6 * H, exercise_ref: NOW + 6 * H });
  const before = T.ticket(r0, { ...data, asof: NOW + 5.9 * H, clock: () => NOW + 5.9 * H });
  check(before && before.pProfit != null, "odds shown before the closing reference");
  const lateNow = { ...data, asof: NOW + 5.9 * H, clock: () => NOW + 6.1 * H };   // snapshot 5 min before, viewed 6 min after
  check(!T.ticketStatus(r0, lateNow).ok, "after the close, inside the 4:00-4:15 window: not shown as tradable");
  const tLate = T.ticket(r0, { ...lateNow, clock: () => NOW + 5.95 * H, asof: NOW + 5.95 * H });
  check(tLate && tLate.pProfit != null, "still before the reference: odds");
  // reference passed (window not yet relevant because earliest is later in this artificial row)
  const r1 = row({ dte: 0, strike: 101, mid: 1.2, trade_end: NOW + 6.25 * H, trade_end_earliest: NOW + 6.2 * H, exercise_ref: NOW + 6 * H });
  const t1 = T.ticket(r1, { ...data, asof: NOW + 5.9 * H, clock: () => NOW + 6.1 * H });
  check(t1 && t1.pProfit === null && /closing price that decides the payoff/.test(t1.oddsWhy), `odds withheld after the reference: ${t1 && t1.oddsWhy}`);
  check(!/model gives/.test(T.analogies(row({ ...r1, bucket: "Lotto" }), t1, data).join(" ")), "no odds in the analogies either");
  check(T.nextCutoff([r1], { ...data, asof: NOW + 5.9 * H, clock: () => NOW + 5.95 * H }) === NOW + 6 * H, "redraw at the exercise reference");
  const idx1 = row({ dte: 1, trade_end: null, trade_end_known: false, trade_end_earliest: NOW + 5 * H });
  check(T.ticket(idx1, data).pProfit === null, "index series with a day left and unknown settlement: no odds");
  check(T.ticket(row({ dte: 5, trade_end: null, trade_end_known: false, trade_end_earliest: NOW + 90 * H }), data).pProfit != null,
        "index series further out: odds shown");
}
// 28. REVIEW 9, FINDING 3: European floor is the discounted exercise value, not the immediate one
{
  const d6k = { ...data, r: 0.045, q: 0, summary: { spot: 6000 } };
  const eu = (mid, style) => row({ type: "put", strike: 6600, spot_used: 6000, mid, bid: mid - 0.5, ask: mid + 0.5, dte: 90, iv: 0.2,
    iv_source: "pair", delta: -0.9, exercise_style: style, trade_end: NOW + 90 * 24 * H });
  check(T.ticketStatus(eu(530, "european"), d6k).ok, "European put at $530 (floor ~$527) is valid");
  check(/least a European option can be worth/.test(T.ticketStatus(eu(520, "european"), d6k).reason), "European put below its discounted floor rejected");
  check(/already worth if exercised/.test(T.ticketStatus(eu(530, "american"), d6k).reason), "American put below immediate exercise value rejected");
  check(T.ticketStatus(eu(530, null), d6k).ok, "unknown style: the weaker (European) floor, never a false data-error verdict");
}
// 29. REVIEW 9, FINDING 4: the 4:00-4:15 window is "may have stopped", not "ended"
{
  const eq = row({ dte: 0, trade_end: NOW + 6.25 * H, trade_end_earliest: NOW + 6 * H, exercise_ref: NOW + 6 * H });
  const at = mins => ({ ...data, asof: NOW + 6 * H + mins * 60000 - 60000, clock: () => NOW + 6 * H + mins * 60000 });
  const s5 = T.ticketStatus(eq, at(5));
  check(!s5.ok && /may have stopped/.test(s5.reason) && /extended session/.test(s5.reason) && !/contract ended/.test(s5.reason), `4:05 p.m.: ${s5.reason}`);
  check(/Trading in this contract ended/.test(T.ticketStatus(eq, at(16)).reason), "after 4:15 p.m.: ended");
}
// 30. the card names the actual contract and its settlement
{
  const src = fs.readFileSync(path.join(root, "public", "tickets.js"), "utf8");
  check(/row\.contractSymbol\) el\("div", "t-series"/.test(src) && /AM-settled/.test(src) && /PM-settled/.test(src), "series and settlement shown on the card");
}

// 31. REVIEW 10, FINDING 2: European puts below "strike minus spot" still have time value and decay
{
  const d6k = { ...data, r: 0.045, q: 0, summary: { spot: 6000 } };
  const Ty = 90 / 365, model = bsRef(6000, 6600, Ty, 0.045, 0, 0.2, false);
  const eu = row({ type: "put", strike: 6600, spot_used: 6000, mid: model, bid: model - 0.5, ask: model + 0.5, dte: 90, iv: 0.2,
    iv_source: "pair", delta: -0.9, exercise_style: "european", trade_end: NOW + 90 * 24 * H });
  const t = T.ticket(eu, d6k);
  const floor = 6600 * Math.exp(-0.045 * Ty) - 6000;
  check(t && near(t.tv, (model - floor) * 100, 1e-6) && t.tv > 1000, `European time value over the discounted floor: ${t && t.tv}`);
  const modelDay = (bsRef(6000, 6600, Ty, 0.045, 0, 0.2, false) - bsRef(6000, 6600, Ty - 1 / 365, 0.045, 0, 0.2, false)) * 100;
  check(t && t.theta < -5 && Math.abs(-t.theta - modelDay) < 15, `European decay ~ model's $${modelDay.toFixed(0)}/day, got ${t && t.theta}`);
  const am = T.ticket({ ...eu, exercise_style: "american", mid: 601, bid: 600.5, ask: 601.5 }, d6k);
  check(am && near(am.tv, 100, 1e-6), "American baseline unchanged (exercise value now)");
}
// 32. REVIEW 10, FINDING 3: freshness and the session label follow each row's own retrieval time
{
  const d = { ...data, asof: NOW, clock: () => NOW + 12 * 60000, market_open: true, quotes_evidenced: true };
  const early = row({ asof: NOW - 5 * 60000, market_open: false });   // fetched before the bell, 17 min ago
  const late = row({ asof: NOW, market_open: true, quotes_evidenced: true });
  check(!T.ticketStatus(early, d).ok && /17 minutes ago/.test(T.ticketStatus(early, d).reason), "an earlier-fetched expiry expires first");
  check(T.ticketStatus(late, d).ok, "a later-fetched expiry is still fresh");
  check(T.nextCutoff([early, late], { ...d, clock: () => NOW }) === NOW + 10 * 60000, "redraw at the earliest row's freshness deadline");
  const src = fs.readFileSync(path.join(root, "public", "tickets.js"), "utf8");
  check(/openAt\(row, d\) === false \? "Cost at last session's quote"/.test(src) && /true age is unknown/.test(src),
        "per-row session label; retrieval time is not presented as quote time");
}

// 33. REVIEW 11, FINDING 1: a same-day European put priced below its cash payoff shows a gain, not a loss
{
  const d6k = { ...data, r: 0.045, q: 0, summary: { spot: 6000 } };
  const eu = row({ type: "put", strike: 6100, spot_used: 6000, mid: 99.85, bid: 99.6, ask: 100.1, dte: 0, iv: 0.15, iv_source: "pair",
    delta: -0.95, exercise_style: "european", trade_end: NOW + 6.25 * H, trade_end_earliest: NOW + 6 * H, exercise_ref: NOW + 6 * H });
  const t = T.ticket(eu, d6k);
  check(t && t.byExpiry && near(t.theta, 15, 1e-6), `cash payoff $100 vs mid $99.85: +$15 per contract, got ${t && t.theta}`);
  check(/negative rent/.test(T.stepAnalogy(8, eu, d6k)) && /gains about \$15/.test(T.stepAnalogy(8, eu, d6k)), "worked example says it gains");
  const am = T.ticket({ ...eu, exercise_style: "american", mid: 100.6, bid: 100.4, ask: 100.8 }, d6k);
  check(am && near(am.theta, -60, 1e-6), `American same-day: minus the time value, got ${am && am.theta}`);
}
// 34. REVIEW 11, FINDING 3: market weather and the IV ÷ RV verdict expire with their quotes
{
  const s = { atm_iv: 0.25, rv20: 0.32, iv_rv: 0.78, atm_iv_verified: true, asof: NOW, market_open: true, quotes_evidenced: true };
  check(/umbrellas look cheap/.test(T.weather({ ...s, valid_until: NOW + 15 * 60000 }, true, data).text), "current read shown");
  const stale = T.weather({ ...s, valid_until: NOW + 15 * 60000 }, true, { ...data, clock: () => NOW + 16 * 60000 });
  check(stale.tone === "neutral" && /no longer current/.test(stale.text) && !/cheap/.test(stale.text), `stale read withdrawn: ${stale.text}`);
  check(/didn't say when/.test(T.weather(s, true, data).text), "no validity window (older server): no verdict");
  check(T.nextCutoff([], { ...data, summary: { valid_until: NOW + 9 * 60000 } }) === NOW + 9 * 60000, "page redraws when the market read expires");
  const html = fs.readFileSync(path.join(root, "public", "index.html"), "utf8");
  const fn = (html.match(/function refreshTimed\(\) \{[\s\S]*?\n\}/) || [""])[0];
  check(/renderSummary\(/.test(fn), "timer redraws the summary (weather and IV ÷ RV card)");
  const card = (html.match(/cards\.push\(\["IV ÷ RV"[\s\S]*?\]\);/) || [""])[0];
  check(/marketRead\(s, data\)/.test(card) && card.indexOf("marketRead") < card.indexOf("favours buyers"), "IV ÷ RV verdict gated on freshness");
}

// 35. REVIEW 12: zero-match timer, unverified worked example, European step 3
{
  const html = fs.readFileSync(path.join(root, "public", "index.html"), "utf8");
  const rt = (html.match(/function renderTickets\(\) \{[\s\S]*?\n\}/) || [""])[0];
  check(rt.indexOf("scheduleDeadlines()") > -1 && rt.indexOf("scheduleDeadlines()") < rt.indexOf("if (!data || !rows.length)"),
        "the timer is armed before the zero-match early return");
  check(T.nextCutoff([], { ...data, summary: { valid_until: NOW + 5 * 60000 } }) === NOW + 5 * 60000, "zero rows: the market read's deadline still schedules a redraw");
  const sw = (html.match(/function showWorking\(r\) \{[\s\S]*?\n\}/) || [""])[0];
  check(/didn't confirm this is a standard 100-share contract/.test(sw), "missing deliverable flag: unverified-contract message");
  check(/const euro = r\.exercise_style !== "american"/.test(sw) && /K \* dr - S \* dq/.test(sw) && /per contract\)/.test(sw),
        "step 3 uses the discounted European baseline and states its units");
  // the ticket's time value uses the same discounted baseline as step 3
  const d6k = { ...data, r: 0.045, q: 0, summary: { spot: 6000 } };
  const eu = row({ type: "put", strike: 6100, spot_used: 6000, mid: 99.85, bid: 99.6, ask: 100.1, dte: 0, iv: 0.15, iv_source: "pair",
    delta: -0.95, exercise_style: "european", trade_end: NOW + 6.25 * H, trade_end_earliest: NOW + 6 * H, exercise_ref: NOW + 6 * H });
  const Ty = 0.5 / 365, base = 6100 * Math.exp(-0.045 * Ty) - 6000;
  const t = T.ticket(eu, d6k);
  check(t && near(t.tv, Math.max(99.85 - base, 0) * 100, 1e-6), `ticket time value ${t && t.tv} = (mid - discounted baseline) x 100`);
}

// 36. REVIEW 13: one gate for banner, card and chart; closed-session snapshots give no verdict
{
  // closed session (a Saturday fetch): verified, fresh, but the last session's prices
  const sat = { atm_iv: 0.2, rv20: 0.3, iv_rv: 0.67, atm_iv_verified: true, asof: NOW, valid_until: NOW + 15 * 60000, market_open: false };
  const w = T.weather(sat, true, data);
  check(w.tone === "neutral" && /market was closed/.test(w.text) && !/cheap/.test(w.text), `closed-session weather: ${w.text}`);
  check(!T.marketRead(sat, data).ok && T.marketRead({ ...sat, market_open: true, quotes_evidenced: true }, data).ok, "gate: closed vs open session");
  check(/didn't say whether the market was open/.test(T.weather({ ...sat, market_open: undefined }, true, data).text), "no session flag: no verdict");
  // the chart's caption uses the same gate (charts.js loaded with tickets.js in one sandbox)
  const charts = fs.readFileSync(path.join(root, "public", "charts.js"), "utf8");
  check(/ScanTickets\.marketRead\(s, d\)/.test(charts) && /caption: !read\.ok/.test(charts), "IV vs RV chart caption gated by marketRead");
  const html = fs.readFileSync(path.join(root, "public", "index.html"), "utf8");
  check(/marketGateDrawn !== gate/.test(html) && /querySelectorAll\("select"\)\]\.map\(x => x\.value\)/.test(html),
        "charts redraw when the gate changes, keeping the selected expiry");
  check(/<script src="charts\.js\?v=\w+"><\/script>/.test(html) && /<script src="tickets\.js\?v=\w+"><\/script>/.test(html),
        "script links carry a version tag, so a new page never runs cached older scripts");
}

// 37. REVIEW 14: contract identity, delayed opening, VIX forward
{
  const html = fs.readFileSync(path.join(root, "public", "index.html"), "utf8");
  check(/const COLS = \[\s*\["contract_label", "Contract"/.test(html), "results table shows the contract first");
  check(/function contractLabel\(r\)/.test(html) && /AM-settled/.test(html) && /PM-settled/.test(html), "contract label carries the settlement");
  const sw = (html.match(/function showWorking\(r\) \{[\s\S]*?\n\}/) || [""])[0];
  check(/workTitle"\)\.textContent = `How the numbers were worked out[\s\S]{0,200}contractLabel\(r\)/.test(sw), "worked-example title names the contract");
  // delayed opening: a 9:31 a.m. snapshot (market_open false from the server) gives no verdict, and the reason says why
  const early = T.weather({ atm_iv: 0.2, rv20: 0.3, iv_rv: 0.67, atm_iv_verified: true, asof: NOW, valid_until: NOW + 15 * 60000, market_open: false }, true, data);
  check(/within 15 minutes of the open/.test(early.text) && !/cheap/.test(early.text), `delayed opening: ${early.text}`);
  const ok = T.weather({ atm_iv: 0.2, rv20: 0.3, iv_rv: 0.67, atm_iv_verified: true, asof: NOW, valid_until: NOW + 15 * 60000, market_open: true, quotes_evidenced: true }, true, data);
  check(/umbrellas look cheap/.test(ok.text) && /delayed quotes, retrieved/.test(ok.text), "a current verdict is labelled as a delayed snapshot");
  // VIX with an unverified forward: no odds, no model decay, no spot-relative move
  const vix = row({ strike: 20, mid: 1.5, bid: 1.45, ask: 1.55, spot_used: 17, spot_source: "quote", forward_priced: true, exercise_style: "european", iv: 0.9, dte: 30 });
  const dv = { ...data, summary: { spot: 17 } };
  const tv = T.ticket(vix, dv);
  check(tv && tv.pProfit === null && tv.theta === null && tv.move === null && /VIX future/.test(tv.oddsWhy) && /VIX future/.test(tv.meltWhy),
        `VIX without a confirmed forward: ${JSON.stringify(tv && { p: tv.pProfit, th: tv.theta, mv: tv.move })}`);
  const tp = T.ticket({ ...vix, spot_source: "parity", forward_level: 17 * Math.exp(0.045 * 30 / 365) }, dv);
  check(tp && tp.pProfit != null && tp.move != null, "VIX with a parity-confirmed level: figures shown");
  check(!/NaN|null|undefined/.test(T.analogies({ ...vix, bucket: "Sensible" }, tv, dv).join(" ")), "no broken text in VIX analogies");
}

// 38. REVIEW 15: one variance-consistent horizon; VIX gate on every model output; shared IV/RV class
{
  // (a) a real 30-minute quote: odds come from its own total variance over the real horizon
  const sig = 0.25, Th = 0.5 / 8760, Ts = 0.5 / 365;          // true vol, 30 minutes, scanner's 12-hour floor
  const mid30 = bsRef(100, 101, Th, 0.045, 0, sig, true);
  const ivScanner = sig * Math.sqrt(Th / Ts);                  // what the scanner solves with its 12-hour T
  const r30 = row({ dte: 0, strike: 101, mid: mid30, bid: mid30 * 0.99, ask: mid30 * 1.01, iv: ivScanner,
    trade_end: NOW + 0.75 * H, trade_end_earliest: NOW + 0.5 * H, exercise_ref: NOW + 0.5 * H });
  const t30 = T.ticket(r30, data);
  const want = pAboveRef(100, 101 + mid30, Th, 0.045, 0, sig);
  check(t30 && near(t30.pProfit, want, 1e-4), `30-minute odds on the real horizon: ${t30 && t30.pProfit} vs ${want}`);
  // (b) same contract, 6 hours left and a 6-hour quote: different (higher) odds
  const T6 = 6 / 8760, mid6 = bsRef(100, 101, T6, 0.045, 0, sig, true);
  const r6 = row({ ...r30, mid: mid6, bid: mid6 * 0.99, ask: mid6 * 1.01, iv: sig * Math.sqrt(T6 / Ts),
    trade_end: NOW + 6.25 * H, trade_end_earliest: NOW + 6 * H, exercise_ref: NOW + 6 * H });
  const t6 = T.ticket(r6, data);
  check(t6 && t30 && near(t6.pProfit, pAboveRef(100, 101 + mid6, T6, 0.045, 0, sig), 1e-4) && t6.pProfit !== t30.pProfit,
        "odds follow each quote's own horizon");
  // (c) expires today with no settlement time from the server: no odds
  const noClock = row({ dte: 0, trade_end: null, trade_end_known: false, trade_end_earliest: NOW + 5 * H });
  const tn = T.ticket(noClock, data);
  check(tn && tn.pProfit === null && /time left isn't known/.test(tn.oddsWhy), `same-day contract without a settlement time: ${tn && tn.oddsWhy}`);

  // VIX: half-life decay withheld too; the worked example shows quote steps only
  const vix = row({ strike: 20, mid: 1.5, bid: 1.45, ask: 1.55, spot_used: 17, spot_source: "quote", forward_priced: true,
    exercise_style: "european", iv: 0.9, dte: 30, bucket: "Lotto" });
  const tv = T.ticket(vix, { ...data, summary: { spot: 17 } });
  check(tv && tv.halfLost === null && !/melts in the first half/.test(T.analogies(vix, tv, data).join(" ")), "VIX: no half-life decay claim");
  const html = fs.readFileSync(path.join(root, "public", "index.html"), "utf8");
  const sw = (html.match(/function showWorking\(r\) \{[\s\S]*?\n\}/) || [""])[0];
  check(/const gap = ScanTickets\.modelGap\(r, data\)/.test(sw) && /Model steps withheld/.test(sw) &&
        sw.indexOf("Model steps withheld") < sw.indexOf("ScanCharts.contract"), "VIX worked example: quote steps only, no model chart");

  // shared IV/RV classification, boundaries included
  check(T.ivrvClass(1.0) === "fair" && T.ivrvClass(0.9) === "fair" && T.ivrvClass(1.1) === "fair"
        && T.ivrvClass(0.89) === "cheap" && T.ivrvClass(1.11) === "rich" && T.ivrvClass(undefined) === null, "ivrvClass bands");
  check(W({ atm_iv: 0.3, rv20: 0.3, iv_rv: 1.0, atm_iv_verified: true }, true).tone === "neutral", "banner: equal IV and RV is about right");
  const card = (html.match(/cards\.push\(\["IV ÷ RV"[\s\S]*?\]\);/) || [""])[0];
  const charts = fs.readFileSync(path.join(root, "public", "charts.js"), "utf8");
  check(/ivrvClass\(s\.iv_rv\) === "rich"/.test(card) && /ivrvClass\(s\.iv_rv\) === "cheap"/.test(card) && /neither side has an edge/.test(card),
        "IV ÷ RV card uses the shared class and has a neutral verdict");
  check(/ivrvClass\(ratio\) === "rich"/.test(charts) && /ivrvClass\(ratio\) === "cheap"/.test(charts) && /neither side has an edge/.test(charts),
        "IV vs RV chart uses the shared class and has a neutral verdict");
  check(!/ratio > 1\n/.test(charts) && !/s\.iv_rv > 1 \?/.test(html), "no separate 1.0 threshold left");
}

// 39. REVIEW 16: page-level fake-clock test of the deadline scheduler (sort between a deadline and its callback)
{
  const html = fs.readFileSync(path.join(root, "public", "index.html"), "utf8");
  const grab = name => (html.match(new RegExp(`function ${name}\\(\\) \\{[\\s\\S]*?\\n\\}`)) || [""])[0];
  const src = ["scheduleDeadlines", "renderTickets", "refreshTimed"].map(grab).join("\n");
  check(src.split("function ").length === 4, "scheduler functions found in index.html");
  let clock = NOW;
  const timers = [], calls = { summary: 0, working: 0 };
  const el = () => ({ hidden: false, textContent: "", classList: { contains: () => false } });
  const els = {};
  const ctx = {
    ScanTickets: { now: () => clock, nextCutoff: (rs, d) => T.nextCutoff(rs, { ...d, clock: () => clock }),
                   render: () => 1 },
    $: id => (els[id] ||= el()), setTimeout: (fn, ms) => { timers.push({ fn, at: clock + ms }); return timers.length; },
    clearTimeout: () => {}, renderSummary: () => { calls.summary++; }, showWorking: () => { calls.working++; }, pickRow: () => {},
    data: { ...data, asof: NOW, summary: { valid_until: NOW + 15 * 60000 } },
    rows: [row({ asof: NOW })], selected: null, ticketLimit: 6, cutoffTimer: null, pendingDeadline: null, Math,
  };
  vm.runInNewContext(src + "\nrenderTickets();", ctx);
  check(timers.length === 1 && Math.abs(timers[0].at - (NOW + 15 * 60000 + 1000)) < 5, `armed at the 15-minute deadline: ${timers.map(t => t.at - NOW)}`);
  // the deadline passes, but before its callback fires the user sorts the table (renderTickets again)
  clock = NOW + 15 * 60000 + 500;
  vm.runInNewContext("renderTickets();", ctx);
  check(calls.summary === 1, `sorting after the deadline runs the full refresh (summary redrawn ${calls.summary}x)`);
  // and the old callback, if it still fires, refreshes again harmlessly
  timers[0].fn();
  check(calls.summary === 2, "the original callback still refreshes everything");
}

// 40. REVIEW 16: VIX without a confirmed forward: quote and expiry-payoff figures only
{
  // Codex's case: 30-day $15 call, spot VIX 16, mid $5.10 (the future is at 20, unknown here)
  const vix = row({ strike: 15, mid: 5.1, bid: 5.0, ask: 5.2, spot_used: 16, spot_source: "quote", forward_priced: true,
    exercise_style: "european", iv: 0.8, dte: 30, bucket: "Deep ITM", delta: 0.8 });
  const dv = { ...data, summary: { spot: 16 } };
  check(T.ticketStatus(vix, dv).ok, "spot-based price bounds aren't applied without the future");
  const t = T.ticket(vix, dv);
  check(t && t.tv === null && t.tvShare === null && t.pProfit === null && t.theta === null && t.halfLost === null && t.move === null,
        `no time value or model figures: ${JSON.stringify(t && { tv: t.tv, p: t.pProfit })}`);
  check(t && near(t.cost, 510) && near(t.be, 20.1), "cost and break-even settlement still shown");
  check(!T.chips(vix).some(c => /Δ/.test(c.text)), "no delta-bucket chip (spot sensitivity)");
  check(!T.analogies(vix, t, dv).some(l => /dollar for dollar|half as much|lottery|melts/.test(l)), "no bucket analogies");
  check(T.stepAnalogy(3, vix, dv) === "" && T.stepAnalogy(7, vix, dv) === "" && T.stepAnalogy(8, vix, dv) === "", "no model step analogies");
  const src = fs.readFileSync(path.join(root, "public", "tickets.js"), "utf8");
  check(/if \(t\.fwdUnverified\) \{/.test(src) && /At expiry it pays/.test(src), "card shows the expiry payoff instead of the melt block");
  // with parity confirming the level, everything is back
  const tp = T.ticket({ ...vix, spot_source: "parity" }, dv);
  check(tp && tp.tv != null && tp.pProfit != null, "confirmed level: full figures");
}

// 41. REVIEW 17
{
  // (1) expanded charts are released before a chart area is cleared or redrawn
  const charts = fs.readFileSync(path.join(root, "public", "charts.js"), "utf8");
  check(/function release\(root\)/.test(charts) && /function market\(root, d\) \{\s*release\(root\);/.test(charts)
        && /function contract\(root, d, row\) \{\s*release\(root\);/.test(charts) && /ScanCharts = \{ market, contract, release \}/.test(charts),
        "market() and contract() close an expanded chart before replacing it");
  const html = fs.readFileSync(path.join(root, "public", "index.html"), "utf8");
  check(!/[^;] \$\("(contract|market)Charts"\)\.textContent = ""/.test(html.replace(/ScanCharts\.release\(\$\("(contract|market)Charts"\)\); \$\("(contract|market)Charts"\)\.textContent = ""/g, "")),
        "every direct clear of a chart area releases it first");

  // (2) one deadline predicate: at exactly asof + max age the ticket is withdrawn AND not rescheduled
  const at = { ...data, asof: NOW, clock: () => NOW + 15 * 60000 };
  const r = row({ asof: NOW, trade_end: NOW + 600 * H });
  check(!T.ticketStatus(r, at).ok && /too old/.test(T.ticketStatus(r, at).reason), "withdrawn at exactly the freshness deadline");
  check(T.ticketStatus(r, { ...at, clock: () => NOW + 15 * 60000 - 1 }).ok, "still shown 1 ms before it");
  check(T.nextCutoff([r], at) === NOW + 600 * H, "at the deadline, only later deadlines are scheduled (no stranded figures)");

  // (3) VIX: no IV/RV verdict (futures-priced options vs spot VIX realised volatility)
  const vs = { atm_iv: 0.8, rv20: 1.2, iv_rv: 0.67, atm_iv_verified: true, asof: NOW, valid_until: NOW + 15 * 60000, market_open: true, quotes_evidenced: true, forward_priced: true };
  const rd = T.marketRead(vs, data);
  check(!rd.ok && /VIX futures/.test(rd.why) && /aren't comparable/.test(T.weather(vs, true, data).text), `VIX market read withheld: ${rd.why}`);
  check(T.marketRead({ ...vs, forward_priced: false }, data).ok, "other underlyings unaffected");

  // (4) European daily change keeps its sign before the last day (Codex: ~+$35/contract)
  const d6k = { ...data, r: 0.045, q: 0, summary: { spot: 6000 } };
  const Ty = 30 / 365, model = bsRef(6000, 6600, Ty, 0.045, 0, 0.18, false);
  const eu = row({ type: "put", strike: 6600, spot_used: 6000, mid: model, bid: model - 0.5, ask: model + 0.5, dte: 30, iv: 0.18,
    iv_source: "pair", delta: -0.95, exercise_style: "european", trade_end: NOW + 30 * 24 * H });
  const t = T.ticket(eu, d6k);
  const gain = (bsRef(6000, 6600, Ty - 1 / 365, 0.045, 0, 0.18, false) - model) * 100;
  check(t && !t.byExpiry && t.theta > 20 && Math.abs(t.theta - gain) < 1, `European daily gain ${t && t.theta} vs model ${gain.toFixed(1)}`);
  check(/negative rent/.test(T.stepAnalogy(8, eu, d6k)) && /a day/.test(T.stepAnalogy(8, eu, d6k)) && !/to the close/.test(T.stepAnalogy(8, eu, d6k)),
        "daily gain wording (not the expiry-close wording)");
  const src = fs.readFileSync(path.join(root, "public", "tickets.js"), "utf8");
  check(/gains about \$\{usd\(t\.theta\)\} a day at an unchanged price/.test(src), "card shows a daily gain separately from an expiry-close gain");
  const am = T.ticket({ ...eu, exercise_style: "american", mid: 601, bid: 600.5, ask: 601.5 }, d6k);
  check(am && am.theta <= 0, "American options never show a daily gain");
}

// 42. REVIEW 18
{
  // (1) no verdict without a recent near-the-money trade (provider evidence the quotes are current)
  const base = { atm_iv: 0.2, rv20: 0.3, iv_rv: 0.67, atm_iv_verified: true, asof: NOW, valid_until: NOW + 15 * 60000, market_open: true };
  const noEv = T.weather({ ...base, quotes_evidenced: false, atm_last_trade: NOW - 3 * H }, true, data);
  check(/no near-the-money trade/.test(noEv.text) && /the last one was/.test(noEv.text) && !/cheap/.test(noEv.text), `no evidence: ${noEv.text}`);
  check(T.marketRead({ ...base }, data).ok === false, "evidence flag missing (older server): no verdict");
  check(T.marketRead({ ...base, quotes_evidenced: true }, data).ok, "with evidence: verdict allowed");

  // (2) VIX summary without a confirmed forward: no expected move, no probability curve
  check(T.summaryForwardGap({ forward_priced: true, spot_source: "quote" }) && !T.summaryForwardGap({ forward_priced: true, spot_source: "parity" })
        && !T.summaryForwardGap({ forward_priced: false, spot_source: "quote" }), "summaryForwardGap");
  const charts = fs.readFileSync(path.join(root, "public", "charts.js"), "utf8");
  check(/ScanTickets\.summaryForwardGap\(s\)\) \{\s*htmlEl\("p", "note", emHost, "No probability curve/.test(charts), "probability curve withheld");
  const html = fs.readFileSync(path.join(root, "public", "index.html"), "utf8");
  check(/if \(ScanTickets\.summaryForwardGap\(s\)\) cards\.push\(\["Expected move \(1 sigma\)", "n\/a"/.test(html), "expected-move card withheld");

  // (3) the clock crosses the deadline between two reads: the deadline is kept, not dropped
  const grab = name => (html.match(new RegExp(`function ${name}\\(\\) \\{[\\s\\S]*?\\n\\}`)) || [""])[0];
  const src = ["scheduleDeadlines", "renderTickets", "refreshTimed"].map(grab).join("\n");
  const D = NOW + 15 * 60000;
  let clock = D - 1;
  const timers = [], calls = { summary: 0 };
  const el = () => ({ hidden: false, textContent: "" });
  const els = {};
  const ctx = {
    ScanTickets: { now: () => (clock += 2, clock - 2), nextCutoff: (rs, d, at) => T.nextCutoff(rs, { ...d, clock: () => clock }, at), render: () => 1 },
    $: id => (els[id] ||= el()), setTimeout: (fn, ms) => { timers.push({ fn, ms }); return timers.length; }, clearTimeout: () => {},
    renderSummary: () => { calls.summary++; }, showWorking: () => {}, pickRow: () => {},
    data: { ...data, asof: NOW, summary: { valid_until: D } }, rows: [row({ asof: NOW })], selected: null, ticketLimit: 6,
    cutoffTimer: null, pendingDeadline: D, Math,
  };
  vm.runInNewContext(src + "\nrenderTickets();", ctx);
  check(ctx.pendingDeadline === D && timers.length === 1 && timers[0].ms <= 1001,
        `deadline crossed mid-redraw is still armed (pending ${ctx.pendingDeadline - NOW}, timer ${timers[0] && timers[0].ms} ms)`);
  timers[0].fn();
  check(calls.summary === 1, "and its refresh runs");
}

// 43. REVIEW 19
{
  // (1) tickets need current-session trade evidence for their expiry and series
  const old = row({ session_evidenced: false, last_trade_at: NOW - 20 * H, series_last_trade: NOW - 0.1 * H });
  const st = T.ticketStatus(old, data);
  check(!st.ok && /Unverified quote/.test(st.reason) && /its last trade/.test(st.reason) && T.ticket(old, data) === null,
        `old snapshot fetched fresh: ${st.reason}`);
  check(/Unverified quote/.test(T.ticketStatus(row({ session_evidenced: undefined }), data).reason), "no evidence flag (older server): unverified");
  check(T.ticketStatus(row({}), data).ok, "evidenced quote: ticket shown");

  // (2) the scheduler is armed before the first render; a deadline crossed during it is consumed
  const html = fs.readFileSync(path.join(root, "public", "index.html"), "utf8");
  const h = html.indexOf("pendingDeadline = null; scheduleDeadlines();");
  check(h > 0 && h < html.indexOf("renderSummary(d.ticker, d.summary);", h), "scheduleDeadlines runs before the first renderSummary");
  const grab = name => (html.match(new RegExp(`function ${name}\\(\\) \\{[\\s\\S]*?\\n\\}`)) || [""])[0];
  const src = ["scheduleDeadlines", "renderTickets", "refreshTimed"].map(grab).join("\n");
  const D = NOW + 15 * 60000;
  let clock = D - 1;
  const timers = [], calls = { summary: 0 };
  const ctx = {
    ScanTickets: { now: () => clock, nextCutoff: (rs, d, at) => T.nextCutoff(rs, { ...d, clock: () => clock }, at), render: () => 1 },
    $: () => ({ hidden: false, textContent: "" }), setTimeout: (fn, ms) => { timers.push({ fn, ms }); return timers.length; }, clearTimeout: () => {},
    renderSummary: () => { calls.summary++; }, showWorking: () => {}, pickRow: () => {},
    data: { ...data, asof: NOW, summary: { valid_until: D } }, rows: [], selected: null, ticketLimit: 6, cutoffTimer: null, pendingDeadline: null, Math,
  };
  // first response, zero matching rows: arm, then the deadline passes during the first render
  vm.runInNewContext(src + "\npendingDeadline = null; scheduleDeadlines();", ctx);
  check(ctx.pendingDeadline === D && timers.length === 1, "armed for the market read's deadline before rendering");
  clock = D + 1;
  vm.runInNewContext("renderTickets();", ctx);
  check(calls.summary === 1, "a deadline crossed during the first render is refreshed (zero rows)");

  // (3) VIX break-even move from the undiscounted forward (Codex: future 20, 6 months, break-even 20.25 -> +1.25%)
  const T6 = 182 / 365, fwd = 20, disc = fwd * Math.exp(-0.045 * T6);
  const v = row({ strike: 20, mid: 0.25, bid: 0.2, ask: 0.3, dte: 182, iv: 0.9, spot_used: disc, spot_source: "parity",
    forward_priced: true, forward_level: fwd, exercise_style: "european", trade_end: NOW + 182 * 24 * H });
  const tv = T.ticket(v, { ...data, summary: { spot: disc } });
  check(tv && near(tv.move, 20.25 / 20 - 1, 1e-9), `VIX move from the forward: ${tv && tv.move}`);
  check(T.ticket({ ...v, forward_level: undefined }, { ...data, summary: { spot: disc } }).move === null, "no forward level sent: no move");
}

// 44. REVIEW 20
{
  // (2) one day left, AM-settled index series (settlement time unknown): no half-life claim either
  const am = row({ dte: 1, strike: 110, mid: 0.3, bid: 0.25, ask: 0.35, delta: 0.08, bucket: "Lotto", exercise_style: "european",
    trade_end: null, trade_end_known: false, trade_end_earliest: NOW + 5 * H });
  const t = T.ticket(am, data);
  check(t && t.theta === null && t.pProfit === null && t.halfLost === null, `no melt, odds or half-life: ${JSON.stringify(t && { th: t.theta, p: t.pProfit, h: t.halfLost })}`);
  check(!/melts in the first half|model gives/.test(T.analogies(am, t, data).join(" ")), "Lotto analogy makes no timing or odds claim");
  const later = T.ticket(row({ ...am, dte: 10, trade_end_earliest: NOW + 200 * H }), data);
  check(later && later.halfLost != null, "further out: half-life shown");

  // (3) VIX tickets name VRO and the forward the move is measured from
  const src = fs.readFileSync(path.join(root, "public", "tickets.js"), "utf8");
  check(/VRO, a special opening quotation on expiry morning/.test(src) && /not spot VIX/.test(src), "VIX bet names VRO, not spot VIX");
  check(/Move from the implied forward \(\$\{usd\(row\.forward_level, 2\)\}\)/.test(src), "move labelled with the implied forward level");
}

// 45. REVIEW 21
{
  // (2) after the regular close, figures are labelled a snapshot at the close; redraw at the close
  const close = NOW + 6 * H;
  const before = { ...data, asof: NOW, session_close: close, clock: () => close - 60000 };
  const after = { ...before, clock: () => close + 5 * 60000, asof: close - 5 * 60000 };
  check(!T.afterClose(before) && T.afterClose(after), "afterClose flips at the session close");
  check(T.nextCutoff([], { ...data, session_close: close, clock: () => NOW }) === close, "the page redraws at the close");
  const src = fs.readFileSync(path.join(root, "public", "tickets.js"), "utf8");
  check(/afterClose\(d\) \? `Snapshot at the /.test(src), "ticket cost relabelled as a snapshot at the close");

  // (3) the worked example uses the ticket's horizon check (one-day AM-settled index contract)
  const am = row({ dte: 1, trade_end: null, trade_end_known: false, trade_end_earliest: NOW + 5 * H, exercise_style: "european" });
  check(/settlement time isn't known/.test(T.modelGap(am, data)), "modelGap: unknown settlement horizon");
  check(/expires today/.test(T.modelGap(row({ dte: 0, trade_end: undefined, exercise_ref: undefined, trade_end_known: true }), data)),
        "modelGap: same-day contract without a settlement time");
  check(T.modelGap(row({}), data) === "", "ordinary contract: model steps shown");
  check(/VIX future/.test(T.modelGap(row({ forward_priced: true, spot_source: "quote" }), data)), "modelGap: VIX without a forward");
  const html = fs.readFileSync(path.join(root, "public", "index.html"), "utf8");
  const sw = (html.match(/function showWorking\(r\) \{[\s\S]*?\n\}/) || [""])[0];
  check(sw.indexOf("if (gap) {") > -1 && sw.indexOf("if (gap) {") < sw.indexOf('add("3. Intrinsic') && sw.indexOf("if (gap) {") < sw.indexOf("ScanCharts.contract("),
        "the gap check runs before any model step or model chart");
}

if (fails.length) {
  console.log(`${fails.length} FAILED`);
  fails.forEach(f => console.log(" -", f));
  process.exit(1);
}
console.log("All ticket tests passed.");
