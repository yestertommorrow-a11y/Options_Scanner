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
  // "$37 a day", or "$341 by tomorrow" when about a day is left (it can't melt for longer).
  const meltWords = t => `${usd(Math.abs(t.theta))} ${t.days <= 1 ? "by tomorrow" : "a day"}`;
  function el(tag, cls, parent, text) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  }

  // ---------- the numbers on one ticket ----------
  function ticket(row, d) {
    const S = row.spot_used ?? d.summary.spot, r = d.r, q = d.q, K = row.strike, isCall = row.type === "call";
    const mid = row.mid, iv = row.iv, T = Math.max(row.dte, 0.5) / 365;
    if (!(fin(mid) && mid > 0 && fin(iv) && iv > 0 && fin(S))) return null;
    const be = isCall ? K + mid : K - mid;
    const pUp = pAbove(S, be, T, r, q, iv);
    const intr = Math.max(isCall ? S - K : K - S, 0);
    const tv = Math.max(mid - intr, 0);
    const live = row.quote ? row.quote === "live" : (row.bid > 0 && row.ask >= row.bid);
    // share of time value gone after half the remaining days, price and IV unchanged
    const vNow = bs(S, K, T, r, q, iv, isCall);
    const tvNow = vNow - intr, tvHalf = bs(S, K, T / 2, r, q, iv, isCall) - intr;
    // Actual change over the next calendar day (price and IV unchanged). Theta is an instant
    // rate and, for options with about a day left, overstates what can still be lost.
    const dayChange = (bs(S, K, Math.max(T - 1 / 365, 0), r, q, iv, isCall) - vNow) * 100;
    return {
      S, K, isCall, mid, T, days: Math.max(row.dte, 0),
      cost: mid * 100, maxLoss: mid * 100, be, move: be / S - 1,
      pProfit: isCall ? pUp : (be > 0 ? 1 - pUp : 0),
      theta: dayChange,                                            // $ per contract over the next day
      thetaPct: dayChange / (mid * 100),
      tv: tv * 100, tvShare: Math.min(1, tv / mid),
      halfLost: tvNow > 1e-6 ? Math.max(0, Math.min(1, (tvNow - tvHalf) / tvNow)) : null,
      toll: live && fin(row.ask) && fin(row.bid) ? (row.ask - row.bid) * 100 : null,
      tollPct: live && fin(row.spread_pct) ? row.spread_pct / 100 : null,
    };
  }

  // ---------- signal chips ----------
  const BUCKET_CHIP = {
    "Lotto": ["Lotto ticket", "danger", "ticket"],
    "Sensible": ["Long shot", "neutral", "target"],
    "Directional": ["Coin flip", "accent", "arrows-up-down"],
    "Deep ITM": ["Stock-like", "neutral", "building-bank"],
  };
  function chips(row) {
    const out = [];
    const sig = String(row.signal || "");
    let m;
    if ((m = sig.match(/UOA ([\d.]+)x/))) out.push({ text: `Unusual activity ${m[1]}×`, tone: "warning", icon: "footprints" });
    if ((m = sig.match(/Cheap vs ref IV \(\+(\d+)%\)/))) out.push({ text: `Cheap vs neighbours +${m[1]}%`, tone: "success", icon: "tag" });
    if ((m = sig.match(/Rich vs ref IV \(-(\d+)%\)/))) out.push({ text: `Rich vs neighbours −${m[1]}%`, tone: "danger", icon: "flame" });
    if ((m = sig.match(/Tight spread ([\d.]+)%/))) out.push({ text: `Tight spread ${m[1]}%`, tone: "accent", icon: "arrows-minimize" });
    const b = BUCKET_CHIP[row.bucket];
    if (b) out.push({ text: b[0], tone: b[1], icon: b[2], title: `Delta group: ${row.bucket}` });
    // The expiry's option quotes did not confirm a price, so Yahoo's (possibly stale) stock quote
    // was used: break-even move, chance of profit and melt all lean on that price.
    if (row.spot_source === "quote")
      out.push({ text: "Price unconfirmed", tone: "warning", icon: "alert-triangle",
                 title: "This expiry's call and put quotes did not agree on a price, so Yahoo's stock quote was used. " +
                        "It can be stale, so the break-even move, chance of profit and melt are less reliable." });
    return out;
  }

  // ---------- analogies, built from the contract's own numbers ----------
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
    if (/Cheap vs ref IV|Rich vs ref IV/.test(sig) && fin(row.edge_pct) && row.theo > 0) {
      const cents = Math.round(row.mid / row.theo * 100);
      if (row.edge_pct > 0) lines.push(`Like buying a dollar for ${cents} cents: the market price sits below what the options around it imply. Bargains like this can also mean the crowd knows something the model doesn't.`);
      else lines.push(`Like paying $${(cents / 100).toFixed(2)} for a dollar of protection, the way people overpay for flood insurance after the river rises. Sellers of rich options collect that extra; buyers need a bigger move to win.`);
    }
    if (row.bucket === "Lotto")
      lines.push(`Like a weekly lottery ticket: cheap at ${usd(t.cost)}, and usually worthless at expiry. ` +
        (t.halfLost != null ? `If ${und} stays put, about ${pc(t.halfLost)} of the time value melts in the first half of the ${t.days <= 1 ? "time" : t.days + " days"} left, so the move has to come soon.` : ""));
    else if (row.bucket === "Directional")
      lines.push(`Like riding alongside the stock with a smaller deposit: it moves about half as much as ${und}, but the ice cube still melts ${t.theta != null && t.theta < -0.5 ? meltWords(t) : "every day"} while you wait.`);
    else if (row.bucket === "Deep ITM")
      lines.push(`Like owning the stock on a deposit: it moves almost dollar for dollar with ${und}, and most of the price is real value rather than melting time value.`);
    else if (row.bucket === "Sensible")
      lines.push(`Like backing a long-shot horse at fair odds: it needs a real move (${sgnPc(t.move)}) to pay, and the clock is against it.`);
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
      const t = ticket(row, d);
      if (!t) continue;
      shown++;
      const card = el("button", "ticket" + (row === opts.selected ? " sel" : ""), root);
      card.type = "button";
      card.setAttribute("aria-label", `Open the worked example for ${row.expiry} ${row.strike} ${row.type}`);
      card.addEventListener("click", () => opts.onPick(row));

      const head = el("div", "t-head", card);
      const left = el("div", "", head);
      el("div", "t-title", left, `${d.ticker} ${usd(row.strike, row.strike % 1 ? 2 : 0)} ${row.type} · ${row.expiry} (${row.dte === 0 ? "expires today" : row.dte === 1 ? "1 day" : row.dte + " days"})`);
      el("div", "t-bet", left, t.isCall ? `Bet: ${d.ticker} above ${usd(t.be, 2)} at expiry` : `Bet: ${d.ticker} below ${usd(t.be, 2)} at expiry`);
      const chipRow = el("div", "t-chips", head);
      for (const c of chips(row)) {
        const ch = el("span", `chip chip-${c.tone}`, chipRow);
        const ic = el("span", "chip-dot", ch); ic.setAttribute("aria-hidden", "true");
        ch.appendChild(document.createTextNode(c.text));
        if (c.title) ch.title = c.title;
      }

      const grid = el("div", "t-grid", card);
      const metric = (k, v, tone) => { const m = el("div", "t-m", grid); el("div", "t-k", m, k); el("div", "t-v" + (tone ? " " + tone : ""), m, v); };
      metric("Cost to enter", usd(t.cost));
      metric("Most you can lose", usd(t.maxLoss), "neg");
      metric("Move to break even", sgnPc(t.move));
      metric("Model chance of profit", pc(t.pProfit));

      const melt = el("div", "t-melt", card);
      const top = el("div", "t-row", melt);
      el("span", "", top, t.days <= 1 ? "Melt by tomorrow (time decay)" : "Daily melt (time decay)");
      el("span", "", top, t.theta == null ? "n/a"
        : t.theta < -0.5 ? `${meltWords(t)} · ${pc(-t.thetaPct, 0)} of price`
        : t.theta > 0.5 ? `gains ${meltWords(t)} (model value below intrinsic)` : "under $1 a day");
      const bar = el("div", "t-bar", melt);
      const fill = el("div", "t-fill" + (row.bucket === "Lotto" ? " hot" : ""), bar);
      fill.style.width = (t.tvShare * 100).toFixed(1) + "%";
      bar.setAttribute("role", "img");
      bar.setAttribute("aria-label", `${pc(t.tvShare)} of the price is time value`);
      const bot = el("div", "t-row", melt);
      el("span", "", bot, t.tvShare >= 0.995 ? `All ${usd(t.cost)} is time value` : `${usd(t.tv)} of ${usd(t.cost)} is time value`);
      el("span", "", bot, t.toll != null ? `Round-trip toll ${usd(t.toll)} (${pc(t.tollPct, 1)})` : "No live quote: toll unknown");

      for (const line of analogies(row, t, d)) el("p", "analogy t-an", card, line);
    }
    return shown;
  }

  // ---------- one-line market weather ----------
  function weather(s, analogyOn) {
    if (s.atm_iv == null) return null;
    const iv = s.atm_iv, rv = s.rv20, ratio = s.iv_rv;
    if (!fin(rv) || !fin(ratio)) return {
      tone: "neutral",
      text: analogyOn ? `Insurance is priced for ${pc(iv)} storms; there is no recent weather to compare with (the price has not moved).`
                      : `ATM IV ${pc(iv, 1)} · realised volatility unavailable`,
    };
    if (!analogyOn) return { tone: ratio > 1.1 ? "warning" : ratio < 0.9 ? "success" : "neutral",
      text: `ATM IV ${pc(iv, 1)} vs 20-day realised ${pc(rv, 1)} · IV ÷ RV ${ratio.toFixed(2)}` };
    if (ratio < 0.9) return { tone: "success",
      text: `Insurance is priced for ${pc(iv)} storms, but the weather has been ${pc(rv)}: umbrellas look cheap after recent rain. Buyers win if the rain keeps coming.` };
    if (ratio > 1.1) return { tone: "warning",
      text: `Insurance is priced for ${pc(iv)} storms while the weather has been ${pc(rv)}: umbrellas cost more than recent rain justifies. If calm continues, the people selling insurance collect.` };
    return { tone: "neutral", text: `Insurance is priced for ${pc(iv)} storms and the weather has been ${pc(rv)}: umbrellas are priced about right.` };
  }

  // ---------- risk presets ----------
  const PRESETS = {
    cautious: { min_volume: 500, min_oi: 500, uoa_ratio: 2, edge_pct: 8, max_spread_pct: 5, min_price: 0.5 },
    balanced: { min_volume: 50, min_oi: 10, uoa_ratio: 1, edge_pct: 5, max_spread_pct: 10, min_price: 0.1 },
    bold: { min_volume: 10, min_oi: 0, uoa_ratio: 0.5, edge_pct: 3, max_spread_pct: 25, min_price: 0.05 },
  };
  function presetText(name, analogyOn) {
    const plain = {
      cautious: "Only busy, cheap-to-trade contracts: volume ≥ 500, open interest ≥ 500, spread ≤ 5%, price ≥ $0.50, stronger signals.",
      balanced: "The default filters: volume ≥ 50, open interest ≥ 10, spread ≤ 10%, price ≥ $0.10.",
      bold: "Thin and wide-spread contracts included, weaker signals flagged: more results, more traps.",
      custom: "Custom settings: open Advanced settings to see them.",
    };
    const ana = {
      cautious: "Like sticking to blue-chip stocks: fewer finds, but every one trades in a deep, cheap market.",
      balanced: "Like a mixed portfolio: the default trade-off between finding signals and avoiding thin markets.",
      bold: "Like hunting penny stocks: more finds, but wide tolls and stale prices can eat the profit before you start.",
      custom: "Your own mix of filters.",
    };
    return (analogyOn ? ana[name] + " " : "") + plain[name];
  }

  // ---------- analogy lines for the worked example ----------
  function stepAnalogy(stepNo, row, d) {
    const t = ticket(row, d);
    if (!t) return "";
    switch (stepNo) {
      case 2: return t.toll != null ? `Analogy: a toll booth you pay on the way in and again on the way out: about ${usd(t.toll)} per contract here.` : "";
      case 3: return `Analogy: time value is an ice cube. Intrinsic value is the part that doesn't melt; the ${usd(t.tv)} of time value melts to zero by expiry.`;
      case 7: return `Analogy: delta is how tightly you're roped to the stock. At ${Math.abs(row.delta).toFixed(2)} you move about ${Math.round(Math.abs(row.delta) * 100)} cents for every $1 it moves.`;
      case 8: return t.theta == null ? "" : t.theta < 0
        ? `Analogy: rent on a bet. Holding it one more day costs about ${usd(-t.theta)} per contract if nothing else changes` +
          (t.days <= 1 ? " (with a day left, that's the rest of its time value: more than the instant rate above)." : ".")
        : `Analogy: a deposit earning interest. This model value creeps up about ${usd(t.theta)} per contract over the next day toward intrinsic value.`;
      case 12: {
        if (!(fin(row.edge_pct) && row.theo > 0)) return "";
        const cents = Math.round(row.mid / row.theo * 100);
        if (Math.abs(row.edge_pct) < 2) return `Analogy: paying about a dollar for a dollar (${cents} cents): priced in line with the options around it.`;
        return row.edge_pct > 0 ? `Analogy: buying a dollar for ${cents} cents.`
                                : `Analogy: paying $${(cents / 100).toFixed(2)} for a dollar, like insurance bought after the flood.`;
      }
      default: return "";
    }
  }

  window.ScanTickets = { render, weather, presetText, stepAnalogy, PRESETS, ticket, chips, analogies };
})();
