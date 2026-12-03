/*
 * tickets.js - "trade ticket" cards, signal chips, market weather and analogy text.
 *
 * ScanTickets.render(root, data, rows, opts)  cards for the listed contracts
 * ScanTickets.weather(summary, analogyOn)     one-line market read
 * ScanTickets.presetText(name, analogyOn)     help line for the risk presets
 * ScanTickets.stepAnalogy(stepNo, row, data)  analogy line for a worked-example step
 *
 * Every figure assumes you BUY one contract (100 shares) at the mid price. Analogies are
 * built from each contract's own numbers, so they change with the data.
 */
(function () {
  "use strict";

  // ---------- maths (same model as charts.js / scanner_core.py) ----------
  function erf(x) {
    const s = Math.sign(x); x = Math.abs(x);
    const t = 1 / (1 + 0.3275911 * x);
    return s * (1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x));
  }
  const N = x => 0.5 * (1 + erf(x / Math.SQRT2));
  function bs(S, K, T, r, q, s, isCall) {
    if (T <= 1e-9 || s <= 0) return Math.max(isCall ? S - K : K - S, 0);
    const sq = Math.sqrt(T), d1 = (Math.log(S / K) + (r - q + s * s / 2) * T) / (s * sq), d2 = d1 - s * sq;
    return isCall ? S * Math.exp(-q * T) * N(d1) - K * Math.exp(-r * T) * N(d2)
                  : K * Math.exp(-r * T) * N(-d2) - S * Math.exp(-q * T) * N(-d1);
  }
  // Model (risk-neutral) chance the price ends above X at expiry.
  function pAbove(S, X, T, r, q, s) {
    if (!(X > 0)) return 1;
    const v = s * Math.sqrt(T);
    return N((Math.log(S / X) + (r - q - s * s / 2) * T) / v);
  }

  const fin = v => v != null && isFinite(v);
  const usd = (v, d = 0) => (v < 0 ? "−$" : "$") + Math.abs(v).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
  const pc = (v, d = 0) => (v * 100).toFixed(d) + "%";
  const sgnPc = (v, d = 1) => (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v * 100).toFixed(d) + "%";
  // "$37 a day", or "$341 by expiry" when trading ends within a day (it can't melt for longer).
  const meltWords = t => `${usd(Math.abs(t.theta))} ${t.byExpiry ? "by the expiry close" : "a day"}`;
  // Hours from when the quotes were fetched (d.asof) to the contract's last trading moment
  // (row.trade_end, from the API). null when either is missing: no precise timing is claimed then.
  // Earliest moment ahead at which a ticket changes (a contract's cutoff or the quotes' freshness
  // deadline), as epoch ms, so the page can re-render then.
  function nextCutoff(rows, d, at) {
    const now = fin(at) ? at : nowMs(d);   // callers pass one clock sample to decide and schedule with
    let best = null;
    for (const r of rows) {                                    // each row's freshness deadline
      const at = snapAt(r, d);
      if (fin(at) && at + FRESH_MS(d) > now && (best == null || at + FRESH_MS(d) < best)) best = at + FRESH_MS(d);
    }
    for (const r of rows)
      for (const t of [r.trade_end, r.trade_end_earliest, r.exercise_ref])
        if (fin(t) && t > now && (best == null || t < best)) best = t;
    const vu = d && d.summary ? d.summary.valid_until : null;       // the market read's own deadline
    if (fin(vu) && vu > now && (best == null || vu < best)) best = vu;
    const sc = d ? d.session_close : null;                            // relabel tickets at the close
    if (fin(sc) && sc > now && (best == null || sc < best)) best = sc;
    return best;
  }
  // Hours from the quote snapshot to the expiry-day closing price (row.exercise_ref): for American
  // equity/ETF options it sets the DEFAULT exercise decision (holders may still instruct otherwise
  // until their broker's deadline). Falls back to the trading cutoff.
  // When this row's quotes were retrieved: its own expiry's fetch time when the API sends it, else
  // the scan's. Retrieval time only: Yahoo doesn't say when the quote itself was made.
  const snapAt = (row, d) => (fin(row.asof) ? row.asof : d && fin(d.asof) ? d.asof : null);
  const openAt = (row, d) => (typeof row.market_open === "boolean" ? row.market_open : d ? d.market_open : undefined);
  function hoursLeft(row, d) {
    const end = fin(row.exercise_ref) ? row.exercise_ref : row.trade_end;
    const at = snapAt(row, d);
    return fin(end) && fin(at) ? (end - at) / 3.6e6 : null;
  }
  // Is it past the contract's cutoff NOW? Judged against the current time (never earlier than the
  // response time), not the quote snapshot: a cached 3:59 p.m. snapshot served at 4:01 p.m. is
  // already untradable, and an open page crosses the cutoff with no new response. d.clock is a
  // test hook.
  // Current time for eligibility. The server's response time is advanced by MONOTONIC elapsed time
  // (performance.now() since the response arrived, d.recv_perf), so a browser clock that is slow
  // can't keep stale figures up; a fast one only withdraws them earlier (max of the two).
  const perfNow = () => (typeof performance !== "undefined" && performance.now ? performance.now() : null);
  const nowMs = d => {
    if (d && typeof d.clock === "function") return d.clock();  // test hook
    const wall = Date.now(), p = perfNow();
    const server = d && fin(d.served_at) && fin(d.recv_perf) && p != null ? d.served_at + (p - d.recv_perf)
      : d && fin(d.served_at) ? d.served_at : -Infinity;
    return Math.max(wall, server);
  };
  const etTime = ms => new Date(ms).toLocaleString("en-US", { timeZone: "America/New_York", weekday: "short", month: "short", day: "numeric", hour: "numeric", minute: "2-digit" }) + " ET";
  function el(tag, cls, parent, text) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  }

  // ---------- can this row be shown as a trade ticket? ----------
  // Figures need a live, non-crossed quote (the mid is a price you could deal near) and an IV
  // derived from quotes ("mid": this contract's own; "pair": the out-of-the-money option at the
  // same strike). A last trade, a crossed quote, a rejected price or Yahoo's IV is never shown
  // as an entry cost: the card says why instead.
  // A premium must sit between the contract's intrinsic value and the most it could ever be worth
  // (a call never above the stock, a put never above the strike). Checked on the contract's OWN
  // quote, because a paired IV (borrowed from the out-of-the-money option) says nothing about it.
  // The floor depends on exercise style: an American option is worth at least its exercise value
  // now; a European one (index options) only the DISCOUNTED value at expiry, which can be lower
  // (a deep put at 6,600 on a 6,000 index, 90 days at 4.5%: about $527, not $600). When the style
  // is unknown the European floor is used, since it holds for both.
  function premiumBoundsReason(row, S, d) {
    const K = row.strike, mid = row.mid, isCall = row.type === "call";
    if (!(fin(S) && S > 0 && fin(K) && fin(mid))) return "";
    // One or two quote ticks of slack only: a spot-scaled allowance let a whole quote sit below
    // intrinsic value (e.g. a $595 call quoted $2.00/$2.20 with the stock at $600).
    const tol = 0.02;
    const cap = isCall ? S : K;
    const american = row.exercise_style === "american";
    const T = Math.max(row.dte, 0.5) / 365, r = d && fin(d.r) ? d.r : 0, q = d && fin(d.q) ? d.q : 0;
    const floor = american ? Math.max(isCall ? S - K : K - S, 0)
      : Math.max(isCall ? S * Math.exp(-q * T) - K * Math.exp(-r * T) : K * Math.exp(-r * T) - S * Math.exp(-q * T), 0);
    if (mid > cap + tol)
      return `The quoted price (${usd(mid, 2)}) is more than the ${isCall ? "stock itself costs" : "strike pays out"} (${usd(cap, 2)}), which no option can be worth: almost certainly a data error.`;
    if (mid < floor - tol)
      return american
        ? `The quoted price (${usd(mid, 2)}) is below the ${usd(floor, 2)} the option is already worth if exercised, which almost always means a data error.`
        : `The quoted price (${usd(mid, 2)}) is below ${usd(floor, 2)}, the least a European option can be worth (its exercise value at expiry, discounted to today), which almost always means a data error.`;
    return "";
  }

  // VIX options price off the expiry's VIX future; spot_source "parity" means the quotes confirmed it.
  const fwdGap = row => row.forward_priced === true && row.spot_source !== "parity";
  // The regular session has closed since these quotes were retrieved: the figures are a snapshot
  // at the close, not a price you could enter at now (delayed quotes run 15 minutes past the close).
  const afterClose = d => !!(d && fin(d.session_close) && nowMs(d) >= d.session_close);
  // Why the model steps (odds, greeks, decay, model charts) can't be shown for a contract, or "":
  // the same horizon and forward checks the ticket applies.
  function modelGap(row, d) {
    if (fwdGap(row)) return "VIX options are valued against the VIX future for the same expiry, and these quotes didn't confirm its level";
    if (row.trade_end_known === false && row.dte <= 1) return "its settlement time isn't known (some index series settle at the next morning's open), so the time left can't be measured";
    if (row.dte === 0 && hoursLeft(row, d) == null) return "it expires today and the server didn't say when it settles, so the time left can't be measured";
    return "";
  }
  const FRESH_MS = d => (d && fin(d.quote_max_age_ms) ? d.quote_max_age_ms : 15 * 60 * 1000);

  function ticketStatus(row, d) {
    const live = row.quote ? row.quote === "live" : (row.bid > 0 && row.ask > 0 && row.ask >= row.bid);
    if (fin(row.trade_end) && nowMs(d) >= row.trade_end)
      return { ok: false, reason: `Trading in this contract ended ${etTime(row.trade_end)}, so the quote can't be dealt any more.` };
    // Every safeguard below needs metadata the API must send explicitly. A response without it
    // (an older server, a rollback) is shown as scan rows only, never as entry tickets.
    if (row.deliverable_ok === false)
      return { ok: false, reason: "This looks like an adjusted or non-standard contract (it may not deliver 100 shares), so cost, break-even and odds can't be worked out the usual way." };
    if (row.deliverable_ok !== true)
      return { ok: false, reason: "The server didn't confirm this is a standard 100-share contract, so no ticket figures are shown." };
    const at = snapAt(row, d);
    if (!fin(at))
      return { ok: false, reason: "The server didn't say when these quotes were taken, so they can't be shown as a cost to enter." };
    if (!fin(row.trade_end) && !(row.trade_end_known === false && fin(row.trade_end_earliest)))
      return { ok: false, reason: "The server didn't say when this contract stops trading, so it isn't shown as tradable." };
    if (row.session_evidenced !== true)
      return { ok: false, reason: `Unverified quote: Yahoo gives no quote time, and this contract hasn't traded in the 30 minutes before retrieval, so nothing confirms its bid and ask are from the current session` +
        (fin(row.last_trade_at) ? ` (its last trade: ${etTime(row.last_trade_at)})` : " (no trade on record)") + ". It isn't shown as a cost to enter." };
    if (nowMs(d) >= at + FRESH_MS(d))          // same predicate as the scheduler: reached at >=
      return { ok: false, reason: `These quotes were fetched ${Math.round((nowMs(d) - at) / 60000)} minutes ago, so they are too old to show as a cost to enter. Press Fetch & Scan for current prices.` };
    if (fin(row.trade_end_earliest) && nowMs(d) >= row.trade_end_earliest)
      return { ok: false, reason: row.trade_end_known === false
        ? `This index series may have stopped trading ${etTime(row.trade_end_earliest)} (series settled at the next morning's open stop the session before), and its exact cutoff isn't verified, so it isn't shown as tradable.`
        : `Trading may have stopped ${etTime(row.trade_end_earliest)}: most expiring options stop at the close, and only products on the exchange's extended session trade until ${etTime(row.trade_end)}. Which ones isn't verified here, so it isn't shown as tradable in that window.` };
    if (row.quote === "crossed" || row.iv_source === "crossed")
      return { ok: false, reason: "Crossed quote (bid above ask), so there is no tradable price." };
    if (row.iv_source === "rejected")
      return { ok: false, reason: "The quoted price is outside what any volatility can produce, which almost always means a data error." };
    if (!live)
      return { ok: false, reason: `No live bid and ask${fin(row.last) && row.last > 0 ? `: the last trade (${usd(row.last, 2)}) may be stale` : ""}.` };
    if (row.iv_source !== "mid" && row.iv_source !== "pair")
      return { ok: false, reason: "No IV could be derived from the quotes, so the model figures would rest on Yahoo's estimate." };
    if (!(fin(row.mid) && row.mid > 0 && fin(row.iv) && row.iv > 0))
      return { ok: false, reason: "No usable price for this contract." };
    // Price bounds are relative to the underlying; for VIX that is the expiry's future, so without a
    // confirmed level they can't be checked (spot-based ones would wrongly reject valid quotes).
    const bad = fwdGap(row) ? "" : premiumBoundsReason(row, row.spot_used ?? (d && d.summary ? d.summary.spot : null), d);
    if (bad) return { ok: false, reason: bad };
    return { ok: true, reason: "" };
  }

  // ---------- the numbers on one ticket ----------
  function ticket(row, d) {
    const S = row.spot_used ?? d.summary.spot, r = d.r, q = d.q, K = row.strike, isCall = row.type === "call";
    const mid = row.mid, iv = row.iv, T = Math.max(row.dte, 0.5) / 365;
    if (!ticketStatus(row, d).ok || !fin(S)) return null;
    const be = isCall ? K + mid : K - mid;
    // Exercise-value baseline. American: what exercising now pays. European (index options, which
    // can't be exercised early): the exercise value at expiry discounted to the horizon's start, so a
    // deep put legitimately priced below "strike minus spot" still has time value. Unknown style:
    // European (it is the weaker floor the bounds check also uses).
    const american = row.exercise_style === "american";
    const exVal = Tx => american ? Math.max(isCall ? S - K : K - S, 0)
      : Math.max(isCall ? S * Math.exp(-q * Tx) - K * Math.exp(-r * Tx) : K * Math.exp(-r * Tx) - S * Math.exp(-q * Tx), 0);
    const intr = exVal(T);
    const tv = Math.max(mid - intr, 0);
    const live = row.quote ? row.quote === "live" : (row.bid > 0 && row.ask >= row.bid);
    // Melt runs on the time left until trading ends when the API supplies it (a 9:30 a.m. scan of a
    // contract expiring tomorrow has 30.5 hours, not 24); otherwise on the scanner's day count.
    const hl = hoursLeft(row, d);
    const Tm = hl != null ? Math.max(hl, 0) / 8760 : T;
    // One horizon for odds AND decay: the real time from the snapshot to settlement when the API
    // gives it, else the scanner's day count. The IV was solved over the scanner's T, so it is
    // rescaled to keep the quote's total variance (iv² × T) on the real horizon: the quote implies
    // that much movement whatever clock is used. (So the SAME mid at 6 hours or 30 minutes left
    // implies the same odds; at 30 minutes a real quote would be far cheaper.)
    const ivm = Tm > 1e-9 ? iv * Math.sqrt(T / Tm) : iv;
    const sameDayUnknown = row.dte === 0 && hl == null;   // intraday horizon unknown: no odds
    const pUp = Tm > 1e-9 ? pAbove(S, be, Tm, r, q, ivm) : (isCall ? (S > be ? 1 : 0) : (S >= be ? 1 : 0));
    // share of time value gone after half the remaining time, price and IV unchanged
    const vNow = bs(S, K, Tm, r, q, ivm, isCall);
    // Melt = the drop in the option's PRICE (spot and IV held), as a share of its time value. For an
    // American option that equals the time-value drop; for a European one the discounted floor itself
    // moves with time, so only the price change is what the holder actually loses.
    const tvNow = vNow - exVal(Tm), vHalf = bs(S, K, Tm / 2, r, q, ivm, isCall);
    // Melt is measured on the QUOTED premium: the model says what share of its own time value goes
    // over the next calendar day (price and IV unchanged); that share is applied to the time value
    // in the quoted mid. Using the model's dollars directly broke when the model mark differs from
    // the quote (e.g. paired IV), and theta overstates the loss with about a day left. The result
    // can never exceed the time value you actually pay for.
    const vTomorrow = Math.max(bs(S, K, Math.max(Tm - 1 / 365, 0), r, q, ivm, isCall), exVal(Math.max(Tm - 1 / 365, 0)));
    // If trading ends within the next 24 hours, all quoted time value is gone by then, whatever the
    // model says. Only claimed when the cutoff is known, which is only for equity/ETF options: they
    // settle on that session's close, so the last trade and the payoff coincide. Index series (some
    // settle at the NEXT morning's open) have no known cutoff, so their decay is the model's. Otherwise a model mark at or below
    // intrinsic (European value of an American option, or a paired IV that doesn't fit this quote)
    // gives no usable share: melt is unknown.
    // Snapshot taken at or after the closing reference (SPY options trade until 4:15): the close is
    // in, and what is left depends on after-hours moves and exercise instructions: no melt claim.
    const pastRef = (hl != null && hl <= 0) || (fin(row.exercise_ref) && nowMs(d) >= row.exercise_ref);
    const atExpiry = hl != null && hl > 0 && hl <= 24;
    // With a day or less left and no known settlement time (index series: some settle at the next
    // morning's open), the last-day decay can't be placed in time, so it is withheld.
    const horizonUnknown = !atExpiry && hl == null && row.trade_end_known === false && row.dte <= 1;
    // VIX options price off the expiry's VIX future. Unless parity confirmed that level for this
    // expiry, the spot used here can be far from it: no odds, model decay or spot-relative move.
    const fwdUnverified = row.forward_priced === true && row.spot_source !== "parity";
    const meltShareRaw = pastRef ? (tv > 0.005 ? null : 0)
      : atExpiry ? 1
      : horizonUnknown ? (tv > 0.005 ? null : 0)
      : tvNow > 1e-9 ? Math.max(0, Math.min(1, (vNow - vTomorrow) / tvNow))
      : tv > 0.005 ? null : 0;
    // Expiry within the day: the change is from the quoted mid to the payoff at an unchanged price.
    // For American options that is minus the time value; a European (cash-settled) option can be
    // priced BELOW its payoff (its floor is discounted), so the change can be a gain.
    const payoff = Math.max(isCall ? S - K : K - S, 0);
    const meltShare = fwdUnverified && tv > 0.005 ? null : meltShareRaw;
    // A European option's price can RISE as time passes at an unchanged price (deep puts: the
    // discounted payoff grows). That daily gain is kept, scaled to the quoted price, not clamped to 0.
    const euroGain = !american && meltShare != null && !atExpiry && !pastRef && vNow > 1e-9 && vTomorrow > vNow
      ? (vTomorrow - vNow) / vNow * mid * 100 : null;
    const dayChange = meltShare == null ? null
      : atExpiry && !pastRef ? (payoff - mid) * 100
      : euroGain != null ? euroGain
      : -meltShare * tv * 100;
    // Odds need the price-movement horizon to expiry. After the closing exercise reference the price
    // that decides the payoff is (by default) already in, and an index series with a day or less and
    // no known settlement time has no reliable horizon: the model odds are withheld in both cases.
    const oddsWhy = fwdUnverified ? "VIX options price off the expiry's VIX future, and these quotes didn't confirm that level"
      : sameDayUnknown ? "it expires today and the server didn't say when it settles, so the time left isn't known"
      : pastRef ? "the expiry-day closing price that decides the payoff is already in"
      : horizonUnknown || (row.trade_end_known === false && row.dte <= 1)
      ? "its settlement time isn't known (some index series settle at the next morning's open)" : "";
    const meltWhy = fwdUnverified && meltShareRaw != null ? "VIX options price off the expiry's VIX future, which these quotes didn't confirm"
      : meltShare != null ? "" : pastRef
      ? "the closing price that sets the default exercise decision is already in; what's left depends on after-hours moves and exercise instructions"
      : horizonUnknown
      ? "its settlement time isn't known (some index series settle at the next morning's open)"
      : "the model values it at or below exercise value";
    return {
      S, K, isCall, mid, T, days: Math.max(row.dte, 0), hoursLeft: hl, byExpiry: atExpiry, meltWhy,
      // VIX: the move is measured from the expiry's (undiscounted) forward, not the discounted level
      cost: mid * 100, maxLoss: mid * 100, be,
      move: fwdUnverified ? null : row.forward_priced === true ? (fin(row.forward_level) && row.forward_level > 0 ? be / row.forward_level - 1 : null) : be / S - 1,
      pProfit: oddsWhy ? null : isCall ? pUp : (be > 0 ? 1 - pUp : 0), oddsWhy,
      theta: dayChange,                     // $ per contract over the next day, <= 0, |.| <= time value; null = unknown
      thetaPct: dayChange == null ? null : dayChange / (mid * 100),    // share of the quoted premium
      // VIX without a confirmed forward: time value needs the future's level, so it isn't given
      tv: fwdUnverified ? null : tv * 100, tvShare: fwdUnverified ? null : Math.min(1, tv / mid), fwdUnverified,
      // same horizon gate as daily melt and odds: no half-life claim without a reliable horizon
      halfLost: fwdUnverified || horizonUnknown || sameDayUnknown || pastRef || (row.trade_end_known === false && row.dte <= 1) ? null
        : tvNow > 1e-6 ? Math.max(0, Math.min(1, (vNow - Math.max(vHalf, exVal(Tm / 2))) / tvNow)) : null,
      toll: live && fin(row.ask) && fin(row.bid) ? (row.ask - row.bid) * 100 : null,
      tollPct: live && fin(row.spread_pct) ? row.spread_pct / 100 : null,
    };
  }

  // ---------- signal chips ----------
  // Delta groups are PRICE SENSITIVITY (cents per $1 in the stock), not odds: a long-dated, high-IV
  // option can have delta 0.5 and a 10% model chance of profit. Odds live only in the explicitly
  // risk-neutral "Model chance of profit" figure.
  const BUCKET_CHIP = {
    "Lotto": ["Lotto · Δ under 0.15", "danger", "ticket"],
    "Sensible": ["Low sensitivity · Δ 0.15–0.35", "neutral", "target"],
    "Directional": ["Half-speed · Δ 0.35–0.65", "accent", "arrows-up-down"],
    "Deep ITM": ["Stock-like · Δ over 0.65", "neutral", "building-bank"],
  };
  function chips(row) {
    const out = [];
    const sig = String(row.signal || "");
    let m;
    if (row.trade_end_known === false)
      out.push({ text: "Cutoff unknown", tone: "neutral", icon: "clock",
                 title: "This index series' last trading time could not be identified, so no expiry timing is claimed." });
    if ((m = sig.match(/UOA ([\d.]+)x/))) out.push({ text: `Unusual activity ${m[1]}×`, tone: "warning", icon: "footprints" });
    if ((m = sig.match(/Cheap vs ref IV \(\+(\d+)%\)/))) out.push({ text: `Cheap vs neighbours +${m[1]}%`, tone: "success", icon: "tag" });
    if ((m = sig.match(/Rich vs ref IV \(-(\d+)%\)/))) out.push({ text: `Rich vs neighbours −${m[1]}%`, tone: "danger", icon: "flame" });
    if ((m = sig.match(/Tight spread ([\d.]+)%/))) out.push({ text: `Tight spread ${m[1]}%`, tone: "accent", icon: "arrows-minimize" });
    const b = fwdGap(row) ? null : BUCKET_CHIP[row.bucket];   // delta from spot VIX isn't the contract's sensitivity
    if (b) out.push({ text: b[0], tone: b[1], icon: b[2],
                      title: `Delta group ${row.bucket}: moves about ${fin(row.delta) ? Math.round(Math.abs(row.delta) * 100) : "?"} cents per $1 in the stock. This is sensitivity, not the chance of profit.` });
    // The expiry's option quotes did not confirm a price, so Yahoo's (possibly stale) stock quote
    // was used: break-even move, chance of profit and melt all lean on that price.
    if (row.spot_source === "quote")
      out.push({ text: "Price unconfirmed", tone: "warning", icon: "alert-triangle",
                 title: "This expiry's call and put quotes did not agree on a price, so Yahoo's stock quote was used. " +
                        "It can be stale, so the break-even move, chance of profit and melt are less reliable." });
    return out;
  }

  // ---------- analogies, built from the contract's own numbers ----------
  // Bargain / insurance wording is allowed only for contracts the scan itself flagged Cheap or Rich.
  const flaggedEdge = row => /Cheap vs ref IV|Rich vs ref IV/.test(String(row.signal || "")) && fin(row.edge_pct) && row.theo > 0;

  function analogies(row, t, d) {
    const lines = [];
    const und = d.ticker || "the stock";
    const sig = String(row.signal || "");
    let m;
    if (row.spot_source === "quote")
      lines.push(`Like reading a price board that may not have updated: the options didn't confirm ${und}'s price for this expiry, so treat these figures as rough.`);
    if ((m = sig.match(/UOA ([\d.]+)x/)))
      lines.push(`Like following footprints in the snow: ${m[1]}× more contracts traded today than were open yesterday, so someone moved money here. Footprints show where people went, not who was right.`);
    // Bargain / insurance analogies only for contracts the scan actually flagged Cheap or Rich.
    if (flaggedEdge(row)) {
      const cents = Math.round(row.mid / row.theo * 100);
      if (row.edge_pct > 0) lines.push(`Like buying a dollar for ${cents} cents: the market price sits below what the options around it imply. Bargains like this can also mean the crowd knows something the model doesn't.`);
      else lines.push(`Like paying $${(cents / 100).toFixed(2)} for a dollar of protection, the way people overpay for flood insurance after the river rises. Sellers of rich options collect that extra; buyers need a bigger move to win.`);
    }
    if (t.fwdUnverified) { /* bucket lines describe spot sensitivity and decay: withheld */ }
    else if (row.bucket === "Lotto")
      lines.push(`Like a lottery ticket: cheap at ${usd(t.cost)}` + (t.pProfit == null ? ". " : `, and the model gives it about ${pc(t.pProfit)} chance of finishing past break-even. `) +
        (t.halfLost != null ? `If ${und} stays put, about ${pc(t.halfLost)} of the time value melts in the first half of the ${t.days <= 1 ? "time" : t.days + " days"} left, so the move has to come soon.` : ""));
    else if (row.bucket === "Directional")
      lines.push(`Like riding alongside the stock with a smaller deposit: it moves about half as much as ${und}, but the ice cube still melts ${t.theta != null && t.theta < -0.5 ? meltWords(t) : "every day"} while you wait.`);
    else if (row.bucket === "Deep ITM")
      lines.push(`Like owning the stock on a deposit: it moves almost dollar for dollar with ${und}, and most of the price is real value rather than melting time value.`);
    else if (row.bucket === "Sensible")
      lines.push(`Like a bet that only pays if ${und} moves ${t.move == null ? "past break-even" : sgnPc(t.move)} by expiry` +
        (t.pProfit == null ? ", and the clock is against it." : `: the model gives that about ${pc(t.pProfit)}, and the clock is against it.`));
    if (t.tollPct != null && t.tollPct > 0.05)
      lines.push(`Toll booth: buying at the ask and selling at the bid costs about ${usd(t.toll)} (${pc(t.tollPct, 1)}) before you've made a cent, like a currency exchange's buy/sell gap.`);
    return lines.slice(0, 2);
  }

  // ---------- render the cards ----------
  function render(root, d, rows, opts) {
    root.textContent = "";
    const limit = opts.limit || 6;
    let shown = 0;
    for (const row of rows) {
      if (shown >= limit) break;
      shown++;
      const status = ticketStatus(row, d);
      const t = status.ok ? ticket(row, d) : null;
      const card = el("button", "ticket" + (row === opts.selected ? " sel" : "") + (t ? "" : " limited"), root);
      card.type = "button";
      card.setAttribute("aria-label", `Open the worked example for ${row.expiry} ${row.strike} ${row.type}`);
      card.addEventListener("click", () => opts.onPick(row));

      const head = el("div", "t-head", card);
      const left = el("div", "", head);
      el("div", "t-title", left, `${d.ticker} ${usd(row.strike, row.strike % 1 ? 2 : 0)} ${row.type} · ${row.expiry} (${row.dte === 0 ? "expires today" : row.dte === 1 ? "1 day" : row.dte + " days"})`);
      if (row.contractSymbol) el("div", "t-series", left, `${row.contractSymbol} · ` + ({
        AM: "AM-settled (next morning's opening print)", PM: "PM-settled (expiry-day close)", physical: "settles in shares" }[row.settlement] || "settlement unknown") +
        (row.exercise_style ? ` · ${row.exercise_style === "european" ? "European" : "American"}` : ""));
      if (t) el("div", "t-bet", left, row.forward_priced === true
        ? `Bet: the VIX settlement value (VRO, a special opening quotation on expiry morning) ${t.isCall ? "above" : "below"} ${usd(t.be, 2)}, not spot VIX`
        : t.isCall ? `Bet: ${d.ticker} above ${usd(t.be, 2)} at expiry` : `Bet: ${d.ticker} below ${usd(t.be, 2)} at expiry`);
      const chipRow = el("div", "t-chips", head);
      for (const c of chips(row)) {
        const ch = el("span", `chip chip-${c.tone}`, chipRow);
        const ic = el("span", "chip-dot", ch); ic.setAttribute("aria-hidden", "true");
        ch.appendChild(document.createTextNode(c.text));
        if (c.title) ch.title = c.title;
      }
      if (!t) {
        // No entry cost, break-even, odds or melt from a price you could not trade at.
        el("p", "t-limited", card, `No ticket figures: ${status.reason || "no reliable price for this contract."} ` +
          "It is listed because it passed the scan's filters. Click for the worked example.");
        continue;
      }

      const grid = el("div", "t-grid", card);
      const metric = (k, v, tone) => { const m = el("div", "t-m", grid); el("div", "t-k", m, k); el("div", "t-v" + (tone ? " " + tone : ""), m, v); };
      metric(openAt(row, d) === false ? "Cost at last session's quote"
        : afterClose(d) ? `Snapshot at the ${etTime(d.session_close).replace(/^\w+, \w+ \d+, /, "")} close` : "Cost to enter (indicative)", usd(t.cost));
      metric("Most you can lose", usd(t.maxLoss), "neg");
      if (row.forward_priced === true)
        metric(fin(row.forward_level) ? `Move from the implied forward (${usd(row.forward_level, 2)})` : "Move to break even", t.move == null ? "n/a" : sgnPc(t.move));
      else metric("Move to break even", t.move == null ? "n/a" : sgnPc(t.move));
      metric("Model chance of profit", t.pProfit == null ? "n/a" : pc(t.pProfit));
      if (t.pProfit == null) el("p", "t-snap", card, `No model odds: ${t.oddsWhy}.`);

      if (t.fwdUnverified) {
        el("p", "t-snap", card, `No time value, decay or odds: VIX options price off the ${row.expiry} VIX future, and these quotes didn't confirm its level. ` +
          `At expiry it pays ${t.isCall ? `max(settlement − ${usd(t.K, 2)}, 0)` : `max(${usd(t.K, 2)} − settlement, 0)`} × 100; break-even is a settlement of ${usd(t.be, 2)}.`);
        const bot = el("div", "t-row", card);
        el("span", "", bot, t.toll != null ? `Round-trip toll ${usd(t.toll)} (${pc(t.tollPct, 1)})` : "No live quote: toll unknown");
        if (fin(snapAt(row, d))) el("p", "t-snap", card, `Mid of a Yahoo ${openAt(row, d) === false ? "last-session" : "delayed"} quote retrieved ${etTime(snapAt(row, d))}: indicative, not a live price.`);
        for (const line of analogies(row, t, d)) el("p", "analogy t-an", card, line);
        continue;
      }
      const melt = el("div", "t-melt", card);
      const top = el("div", "t-row", melt);
      el("span", "", top, t.byExpiry ? "Melt by the expiry close (time decay)" : "Daily melt (time decay)");
      el("span", "", top, t.tv < 0.5 ? "no time value left to melt"
        : t.theta == null ? `can't be estimated: ${t.meltWhy}`
        : t.theta > 0.5 ? (t.byExpiry ? `gains ${usd(t.theta)} by the expiry close at an unchanged price (the cash payoff is above the price)`
          : `gains about ${usd(t.theta)} a day at an unchanged price (a European option's discounted payoff rises as time passes)`)
        : t.theta < -0.5 ? `${meltWords(t)} · ${pc(-t.thetaPct, 0)} of price` : "under $1 a day");
      const bar = el("div", "t-bar", melt);
      const fill = el("div", "t-fill" + (row.bucket === "Lotto" ? " hot" : ""), bar);
      fill.style.width = (t.tvShare * 100).toFixed(1) + "%";
      bar.setAttribute("role", "img");
      bar.setAttribute("aria-label", `${pc(t.tvShare)} of the price is time value`);
      const bot = el("div", "t-row", melt);
      el("span", "", bot, t.tvShare >= 0.995 ? `All ${usd(t.cost)} is time value` : `${usd(t.tv)} of ${usd(t.cost)} is time value`);
      el("span", "", bot, t.toll != null ? `Round-trip toll ${usd(t.toll)} (${pc(t.tollPct, 1)})` : "No live quote: toll unknown");

      if (fin(snapAt(row, d))) el("p", "t-snap", card, `Mid of a Yahoo ${openAt(row, d) === false ? "last-session" : "delayed"} quote retrieved ${etTime(snapAt(row, d))}. Yahoo doesn't say when the quote itself was made, so its true age is unknown: indicative, not a live price.`);
      for (const line of analogies(row, t, d)) el("p", "analogy t-an", card, line);
    }
    return shown;
  }

  // ---------- one-line market weather ----------
  // Is the summary's market read still current? Same clock and freshness rule as the tickets: it
  // needs the server's valid_until (15 minutes after the ATM quotes were retrieved, or the summary
  // expiry's cutoff if sooner). Without it (older server) no verdict is given.
  function summaryCurrent(s, d) {
    if (!s || !fin(s.valid_until)) return { ok: false, why: "the server didn't say when these quotes were retrieved" };
    if (nowMs(d) >= s.valid_until)
      return { ok: false, why: `the quotes behind it were retrieved ${fin(s.asof) ? etTime(s.asof) : "earlier"} and are no longer current` };
    if (s.market_open === false)
      return { ok: false, why: `the quotes were retrieved ${fin(s.asof) ? etTime(s.asof) : ""} while the market was closed or within 15 minutes of the open (Yahoo's quotes are delayed), so they may be the last session's prices, not today's market` };
    if (s.market_open !== true) return { ok: false, why: "the server didn't say whether the market was open when these quotes were retrieved" };
    if (s.quotes_evidenced !== true)
      return { ok: false, why: `Yahoo gives no quote time, and no near-the-money trade in the 30 minutes before the ${fin(s.asof) ? etTime(s.asof) : ""} retrieval confirms these quotes are current` +
        (fin(s.atm_last_trade) ? ` (the last one was ${etTime(s.atm_last_trade)})` : "") };
    return { ok: true, why: "" };
  }
  // The single gate for every cheap/expensive verdict (weather banner, IV ÷ RV card, IV vs RV chart):
  // current quotes from an open session AND a verified ATM IV.
  // Spot-based summary figures (expected move, probability curve) need the underlying the options
  // price off; for VIX that is the expiry's future, confirmed only when parity priced the expiry.
  const summaryForwardGap = s => s && s.forward_priced === true && s.spot_source !== "parity";
  function marketRead(s, d) {
    const cur = summaryCurrent(s, d);
    if (!cur.ok) return cur;
    if (s.forward_priced === true)
      return { ok: false, why: "these options price off VIX futures, while the realised volatility is spot VIX's, so the two aren't comparable" };
    if (s.atm_iv_verified !== true)
      return { ok: false, why: s.spot_source === "quote"
        ? "the ATM IV was solved against a stock price the option quotes didn't confirm"
        : "the ATM IV isn't backed by live two-sided quotes (part of it is Yahoo's estimate)" };
    return { ok: true, why: "" };
  }

  // One IV ÷ RV classification for the weather banner, the IV ÷ RV card and the IV vs RV chart:
  // within 10% either way counts as "about right".
  const ivrvClass = ratio => !fin(ratio) ? null : ratio > 1.1 ? "rich" : ratio < 0.9 ? "cheap" : "fair";

  function weather(s, analogyOn, d) {
    const w = weatherRead(s, analogyOn, d);
    if (w && marketRead(s, d).ok && fin(s.asof)) w.text += ` (From Yahoo's delayed quotes, retrieved ${etTime(s.asof)}.)`;
    return w;
  }
  function weatherRead(s, analogyOn, d) {
    if (s.atm_iv == null) return null;
    const iv = s.atm_iv, rv = s.rv20, ratio = s.iv_rv;
    const cur = summaryCurrent(s, d);
    if (!cur.ok) return { tone: "neutral",
      text: `No market read: ${cur.why}. Press Fetch & Scan for a current one.` };
    if (s.forward_priced === true) return { tone: "neutral",   // same rule as marketRead (card and chart)
      text: `No market read: ${marketRead(s, d).why}.` };
    // No cheap/expensive read unless the ATM IV came from live quotes (older servers send no flag).
    if (s.atm_iv_verified !== true && s.spot_source === "quote") return {
      tone: "neutral",
      text: analogyOn ? `The insurance price (${pc(iv)}) was worked out against a stock price the options didn't confirm, so it isn't compared with the recent weather.`
                      : `ATM IV ${pc(iv, 1)} was solved against an unconfirmed stock price (parity failed), so no IV vs realised comparison is drawn.`,
    };
    if (s.atm_iv_verified !== true) return {
      tone: "neutral",
      text: analogyOn ? `The insurance price (${pc(iv)}) comes from Yahoo's estimate, not live quotes, so it isn't compared with the recent weather.`
                      : `ATM IV ${pc(iv, 1)} is Yahoo's estimate (no live quotes at that strike), so no IV vs realised comparison is drawn.`,
    };
    if (!fin(rv) || !fin(ratio)) return {
      tone: "neutral",
      text: analogyOn ? `Insurance is priced for ${pc(iv)} storms; there is no recent weather to compare with (the price has not moved).`
                      : `ATM IV ${pc(iv, 1)} · realised volatility unavailable`,
    };
    const cls = ivrvClass(ratio);
    if (!analogyOn) return { tone: cls === "rich" ? "warning" : cls === "cheap" ? "success" : "neutral",
      text: `ATM IV ${pc(iv, 1)} vs 20-day realised ${pc(rv, 1)} · IV ÷ RV ${ratio.toFixed(2)}` };
    if (cls === "cheap") return { tone: "success",
      text: `Insurance is priced for ${pc(iv)} storms, but the weather has been ${pc(rv)}: umbrellas look cheap next to recent rain. That compares with the past; it doesn't forecast the next storm.` };
    if (cls === "rich") return { tone: "warning",
      text: `Insurance is priced for ${pc(iv)} storms while the weather has been ${pc(rv)}: umbrellas cost more than recent rain would suggest. That compares with the past; it doesn't forecast calm or storms.` };
    return { tone: "neutral", text: `Insurance is priced for ${pc(iv)} storms and the weather has been ${pc(rv)}: umbrellas are priced about right.` };
  }

  // ---------- risk presets ----------
  const PRESETS = {
    cautious: { min_volume: 500, min_oi: 500, uoa_ratio: 2, edge_pct: 8, max_spread_pct: 5, min_price: 0.5 },
    balanced: { min_volume: 50, min_oi: 10, uoa_ratio: 1, edge_pct: 5, max_spread_pct: 10, min_price: 0.1 },
    bold: { min_volume: 10, min_oi: 0, uoa_ratio: 0.5, edge_pct: 3, max_spread_pct: 25, min_price: 0.05 },
  };
  // Which thresholds the scanner applies to EVERY result of a scan type (mirrors run_scans in
  // scanner_core.py: liquidity for all; UOA adds Vol/OI only; spread and price are checked only by
  // Mispricing, Tight Spreads and, for price, Delta Bucket).
  const APPLIES = {
    "UOA + Mispricing": { all: ["min_volume", "min_oi"], note: "Unusual-activity matches are not filtered by spread or price, so a wide or cheap contract can still appear; mispricing matches also need spread ≤ {max_spread_pct}%, price ≥ ${min_price} and edge ≥ {edge_pct}%." },
    "Unusual Activity": { all: ["min_volume", "min_oi", "uoa_ratio"], note: "Spread and price limits do not apply to this scan." },
    "Mispricing": { all: ["min_volume", "min_oi", "max_spread_pct", "min_price", "edge_pct"], note: "" },
    "Tight Spreads": { all: ["min_volume", "min_oi", "max_spread_pct", "min_price"], note: "" },
    "Delta Bucket": { all: ["min_volume", "min_oi", "min_price"], note: "Spread limits do not apply to this scan." },
  };
  const LIMIT_TEXT = {
    min_volume: v => `volume ≥ ${v}`, min_oi: v => `open interest ≥ ${v}`, uoa_ratio: v => `Vol/OI ≥ ${v}`,
    max_spread_pct: v => `spread ≤ ${v}%`, min_price: v => `price ≥ $${Number(v).toFixed(2)}`, edge_pct: v => `edge ≥ ${v}%`,
  };
  function presetText(name, analogyOn, mode, values) {
    const vals = values || PRESETS[name] || PRESETS.balanced;
    const rule = APPLIES[mode] || APPLIES["UOA + Mispricing"];
    const every = rule.all.map(k => LIMIT_TEXT[k](vals[k])).join(", ");
    const note = rule.note.replace(/\{(\w+)\}/g, (_, k) => k === "min_price" ? Number(vals[k]).toFixed(2) : vals[k]);
    const label = { cautious: "Cautious", balanced: "Balanced", bold: "Bold", custom: "Custom" }[name];
    const plain = `${label}: every result has ${every}.` + (note ? " " + note : "");
    const ana = {
      cautious: "Like sticking to blue chips: fewer finds in busier markets.",
      balanced: "Like a mixed portfolio: the default trade-off between finding signals and avoiding thin markets.",
      bold: "Like hunting penny stocks: more finds, but wide tolls and stale prices can eat the profit before you start.",
      custom: "Your own mix of filters.",
    };
    return (analogyOn ? ana[name] + " " : "") + plain;
  }

  // Settings a response was scanned with (its config) vs. the form: mode and the six limits.
  function sameSettings(a, b) {
    return a.mode === b.mode && Object.keys(LIMIT_TEXT).every(k => +a[k] === +b[k]);
  }
  // "Unusual Activity: volume ≥ 10, open interest ≥ 0, Vol/OI ≥ 0.5." for the applied-settings line.
  function appliedText(cfg) {
    const rule = APPLIES[cfg.mode] || APPLIES["UOA + Mispricing"];
    const keys = cfg.mode === "UOA + Mispricing" ? Object.keys(LIMIT_TEXT) : rule.all;
    return `${cfg.mode || "UOA + Mispricing"}: ${keys.map(k => LIMIT_TEXT[k](cfg[k])).join(", ")}.`;
  }

  // ---------- analogy lines for the worked example ----------
  function stepAnalogy(stepNo, row, d) {
    const t = ticket(row, d);
    if (!t) return "";  // no analogy built on a price you could not trade at
    if (t.fwdUnverified && stepNo !== 2) return "";  // only the quote-based toll survives without the VIX future
    switch (stepNo) {
      case 2: return t.toll != null ? `Analogy: a toll booth you pay on the way in and again on the way out: about ${usd(t.toll)} per contract here.` : "";
      case 3: return `Analogy: time value is an ice cube. Intrinsic value is the part that doesn't melt; the ${usd(t.tv)} of time value melts to zero by expiry.`;
      case 7: return `Analogy: delta is how tightly you're roped to the stock. At ${Math.abs(row.delta).toFixed(2)} you move about ${Math.round(Math.abs(row.delta) * 100)} cents for every $1 it moves.`;
      case 8: return t.tv < 0.5 ? "Analogy: there is almost no ice left to melt: the price is nearly all intrinsic value."
        : t.theta != null && t.theta > 0.5 ? (t.byExpiry
          ? `Analogy: negative rent. At an unchanged price the cash payoff is above today's price, so holding to the close gains about ${usd(t.theta)} per contract.`
          : `Analogy: negative rent. This European option can't be exercised early, and at an unchanged price its value creeps up toward the payoff: about ${usd(t.theta)} per contract a day.`)
        : t.theta == null ? `Analogy: rent on a bet, but the meter can't be read here: ${t.meltWhy}, so there's no saying how fast the ${usd(t.tv)} of time value melts.`
        : `Analogy: rent on a bet. Holding it one more day costs about ${usd(-t.theta)} per contract of the ${usd(t.tv)} time value you paid, if nothing else changes` +
          (t.byExpiry ? " (the expiry-day close sets the default exercise decision within a day, so that's all of it unless the stock moves after hours)." : ".");
      case 12: {
        if (!(fin(row.edge_pct) && row.theo > 0)) return "";
        const cents = Math.round(row.mid / row.theo * 100);
        if (Math.abs(row.edge_pct) < 2) return `Analogy: paying about a dollar for a dollar (${cents} cents): priced in line with the options around it.`;
        // Same gate as the ticket card: bargain/insurance wording only when the scan flagged it.
        if (!flaggedEdge(row)) return "Analogy: a price tag that differs from the neighbours', but the scan didn't flag it (spread, price or reference checks failed), so it's not a bargain or overpay signal.";
        return row.edge_pct > 0 ? `Analogy: buying a dollar for ${cents} cents.`
                                : `Analogy: paying $${(cents / 100).toFixed(2)} for a dollar, like insurance bought after the flood.`;
      }
      default: return "";
    }
  }

  window.ScanTickets = { render, nextCutoff, summaryForwardGap, modelGap, afterClose, now: nowMs, summaryCurrent, marketRead, ivrvClass, weather, presetText, sameSettings, appliedText, stepAnalogy, PRESETS, APPLIES, ticket, ticketStatus, chips, analogies };
})();
