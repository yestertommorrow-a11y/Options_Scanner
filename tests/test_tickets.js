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

const data = { ticker: "TEST", r: 0.045, q: 0.0, summary: { spot: 100 } };
const row = (o) => Object.assign({ type: "call", strike: 105, mid: 2, iv: 0.25, dte: 30, spot_used: 100, spot_source: "parity",
  bid: 1.95, ask: 2.05, quote: "live", spread_pct: 5, signal: "UOA 2.0x", bucket: "Sensible", edge_pct: null, theo: null }, o);

// 1. call: cost, max loss, break-even, chance of profit, one-day melt
{
  const r = row({});
  const t = T.ticket(r, data), Ty = 30 / 365;
  check(t && near(t.cost, 200) && near(t.maxLoss, 200), "call cost / max loss");
  check(near(t.be, 107) && near(t.move, 0.07), `call break-even ${t.be} move ${t.move}`);
  check(near(t.pProfit, pAboveRef(100, 107, Ty, 0.045, 0, 0.25), 1e-5), `call chance of profit ${t.pProfit}`);
  const day = (bsRef(100, 105, Ty - 1 / 365, 0.045, 0, 0.25, true) - bsRef(100, 105, Ty, 0.045, 0, 0.25, true)) * 100;
  check(near(t.theta, day, 1e-3) && t.theta < 0, `call one-day change ${t.theta} vs ${day}`);
  check(near(t.toll, 10, 1e-9) && near(t.tollPct, 0.05), "toll = (ask - bid) x 100");
}
// 2. put: break-even below, chance of profit is the lower tail; break-even <= 0 means 0
{
  const t = T.ticket(row({ type: "put", strike: 95, mid: 1.5 }), data);
  check(near(t.be, 93.5) && t.move < 0, "put break-even");
  check(near(t.pProfit, 1 - pAboveRef(100, 93.5, 30 / 365, 0.045, 0, 0.25), 1e-5), `put chance of profit ${t.pProfit}`);
  const z = T.ticket(row({ type: "put", strike: 1, mid: 2 }), data);
  check(z.pProfit === 0, "put with break-even below zero has no chance of profit");
}
// 3. melt is capped: with about a day left it can't exceed what's left of the price
for (const dte of [0, 1]) {
  const t = T.ticket(row({ dte, strike: 101, mid: 1.2, iv: 0.3 }), data);
  check(t.theta <= 0 && -t.theta <= t.cost + 1e-9 && -t.thetaPct <= 1 + 1e-9, `dte ${dte}: melt ${t.theta} exceeds cost ${t.cost}`);
}
// 4. unusable rows give no ticket
for (const bad of [{ mid: null }, { mid: 0 }, { iv: null }, { iv: 0 }, { spot_used: null, summary: true }]) {
  const d = bad.summary ? { ...data, summary: { spot: null } } : data;
  check(T.ticket(row(bad), d) === null, `no ticket for ${JSON.stringify(bad)}`);
}
// 5. toll unknown without a live quote
check(T.ticket(row({ quote: "none" }), data).toll === null, "toll must be unknown without a live quote");

// 6. analogy gating: bargain / insurance lines only on contracts flagged Cheap or Rich
{
  const lines = (r) => T.analogies(r, T.ticket(r, data), data).join(" | ");
  const uoaOnly = row({ edge_pct: 1.2, theo: 2.02 });
  check(!/dollar for|flood insurance/.test(lines(uoaOnly)), "UOA-only row must not get a bargain/insurance line");
  const cheap = row({ signal: "Cheap vs ref IV (+20%)", edge_pct: 20, theo: 2.4 });
  check(/a dollar for 83 cents/.test(lines(cheap)), `cheap line: ${lines(cheap)}`);
  const rich = row({ signal: "Rich vs ref IV (-20%)", edge_pct: -20, theo: 1.6 });
  check(/\$1\.25 for a dollar/.test(lines(rich)), `rich line: ${lines(rich)}`);
  check(T.analogies(row({}), T.ticket(row({}), data), data).length <= 2, "at most two analogy lines per ticket");
}
// 7. unconfirmed price: chip and caution line
{
  const r = row({ spot_source: "quote" });
  check(T.chips(r).some(c => c.text === "Price unconfirmed"), "Price unconfirmed chip");
  check(/may not have updated/.test(T.analogies(r, T.ticket(r, data), data)[0] || ""), "unconfirmed-price analogy comes first");
  check(!T.chips(row({})).some(c => c.text === "Price unconfirmed"), "no chip when parity confirmed the price");
}
// 8. market weather
{
  const s = { atm_iv: 0.25, rv20: 0.32, iv_rv: 0.78 };
  check(T.weather(s, true).tone === "success" && /umbrellas look cheap/.test(T.weather(s, true).text), "cheap weather");
  check(T.weather({ atm_iv: 0.3, rv20: 0.2, iv_rv: 1.5 }, true).tone === "warning", "pricey weather");
  check(/IV ÷ RV 0\.78/.test(T.weather(s, false).text), "plain weather text");
  check(T.weather({ atm_iv: 0.25, rv20: 0, iv_rv: undefined }, true).tone === "neutral", "zero RV handled");
  check(T.weather({}, true) === null, "no ATM IV -> no weather line");
}
// 9. worked-example analogies
{
  check(/about a dollar for a dollar/.test(T.stepAnalogy(12, row({ edge_pct: 1, theo: 2.02 }), data)), "small edge reads as fair");
  check(/rest of its time value/.test(T.stepAnalogy(8, row({ dte: 1, strike: 101, mid: 1.2 }), data)), "1-day rent wording");
  check(T.stepAnalogy(5, row({}), data) === "", "steps without an analogy return empty");
}
// 10. Balanced preset equals the page's default inputs (so the default view is "Balanced")
{
  const html = fs.readFileSync(path.join(root, "public", "index.html"), "utf8");
  const val = (name) => +html.match(new RegExp(`name="${name}"[^>]*value="([^"]+)"`))[1];
  const b = T.PRESETS.balanced;
  for (const k of Object.keys(b)) check(val(k) === b[k], `balanced preset ${k}=${b[k]} but the form default is ${val(k)}`);
}

if (fails.length) {
  console.log(`${fails.length} FAILED`);
  fails.forEach(f => console.log(" -", f));
  process.exit(1);
}
console.log("All ticket tests passed.");
