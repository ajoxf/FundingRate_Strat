# Phase 2 — carry and trend backtest

> **PRELIMINARY** — run on a local copy of the same OKX history while the Supabase backfill completes. The final run replaces this file.

Data to 2026-11-30. **Real funding from 2026-08-26** (OKX keeps ~3 months). Everything before that uses **estimated** funding, labelled *estimate* below. Capital $50,000. Returns are time-weighted, on capital, daily, annualised x sqrt(365).

| Window | Dates | Funding |
|---|---|---|
| In-sample (choose here) | 2025-04-02 → 2026-03-31 | estimate |
| Out-of-sample (check here) | 2026-04-01 → 2026-11-30 | estimate to 2026-08-26, then real |
| Real only | 2026-08-26 → 2026-11-30 | real |

## 1. Funding reconstruction (estimate)

Funding per 8h ≈ A + B × mean premium over the 8 hourly closes up to the settlement. Fitted on the first half of the real settlements, scored on the second half.

| Coin | Premium | A | B | OOS corr | OOS error (bp) | OOS mean predicted / actual (bp) |
|---|---|---|---|---|---|---|
| BTC | spot | 0.000227 | 0.397 | 0.710 | 0.235 | 0.497 / 0.516 |
| BTC | index | 0.000271 | 0.503 | 0.796 | 0.188 | 0.507 / 0.516 |
| BTC | mark | 0.000275 | 0.511 | 0.805 | 0.180 | 0.529 / 0.516 |
| BTC | spot (brief A,B) | 0.000227 | 0.400 | 0.710 | 0.230 | 0.485 / 0.516 |
| ETH | spot | 0.000316 | 0.595 | 0.701 | 0.270 | 0.300 / 0.246 |
| ETH | index | 0.000374 | 0.726 | 0.917 | 0.173 | 0.259 / 0.246 |
| ETH | mark | 0.000393 | 0.765 | 0.933 | 0.153 | 0.257 / 0.246 |
| ETH | spot (brief A,B) | 0.000316 | 0.600 | 0.701 | 0.269 | 0.253 / 0.246 |

Used: **BTC: mark, ETH: mark** (best out-of-sample).

## 2. Carry: always-on (the default)

| Window | Days | Funding | of which real | Basis | Fees | Slippage | Net | Gross (before fees) | Net % of capital | Avg notional |
|---|---|---|---|---|---|---|---|---|---|---|
| In-sample | 364 | $5,575 | $0 | $24 | $58 | $7 | $5,534 | $5,599 | 11.20% | $61,140 |
| Out-of-sample | 243 | $1,304 | $602 | $-7 | $58 | $7 | $1,232 | $1,297 | 2.59% | $46,597 |
| Real only | 95 | $520 | $520 | $-5 | $58 | $7 | $450 | $515 | 1.02% | $43,616 |

Always-on holds fixed coin quantities, so its notional moves with price: it averaged $61,140 in-sample (prices rose) and $46,597 out-of-sample. Part of its in-sample lead is that drift in exposure, not edge.

| Window | Days | Annualised | Sharpe | Sortino | Calmar | Max DD | Trades |
|---|---|---|---|---|---|---|---|
| In-sample | 364 | 11.25% | 11.12 | 54.87 | 59.00 | 0.19% | 2 |
| Out-of-sample | 243 | 3.93% | 15.27 | 60.65 | 115.61 | 0.03% | 2 |
| Real only | 95 | 3.97% | 19.14 | 63.34 | 132.28 | 0.03% | 2 |

Simplified calculations: annualised = (end/start)^(365/days) − 1; Sharpe = mean(daily) / stdev(daily) × √365; Sortino = mean(daily) / √mean(min(daily,0)²) × √365; Calmar = annualised / max DD. Carry's daily returns are tiny and steady, so its Sharpe is very high; it says the return is smooth, not large.

### Fees: days of real funding to earn back one round trip

| Coin, tier | Round trip (bp, incl. slippage) | Real funding (bp/day) | Days |
|---|---|---|---|
| BTC standard | 29.0 | 1.45 | 20 |
| BTC VIP 4 | 14.4 | 1.45 | 10 |
| ETH standard | 29.0 | 0.96 | 30 |
| ETH VIP 4 | 14.4 | 0.96 | 15 |

### Every carry variant tried (standard fees)

| Variant | IS ann. | IS Sharpe | IS max DD | OOS ann. | OOS Sharpe | OOS max DD | Real ann. | Trades IS/OOS |
|---|---|---|---|---|---|---|---|---|
| always-on | 11.25% | 11.12 | 0.19% | 3.93% | 15.27 | 0.03% | 3.97% | 2/2 |
| always-on · band 10% | 8.02% | 11.67 | 0.11% | 3.43% | 13.82 | 0.07% | 3.59% | 52/24 |
| always-on · band 25% | 8.51% | 12.02 | 0.11% | 3.81% | 14.54 | 0.06% | 3.87% | 10/6 |
| always-on · scale L21 | 11.25% | 11.12 | 0.19% | 3.93% | 15.27 | 0.03% | 3.97% | 2/2 |
| always-on · scale L21 · band 10% | 5.42% | 7.92 | 0.17% | 0.61% | 2.96 | 0.10% | 0.68% | 276/198 |
| always-on · scale L21 · band 25% | 5.63% | 8.18 | 0.19% | 0.84% | 4.06 | 0.09% | 0.90% | 95/74 |
| exit 3 neg | 6.37% | 5.74 | 1.97% | -1.23% | -1.62 | 1.36% | -0.45% | 60/54 |
| exit 3 neg · band 10% | 4.25% | 4.51 | 2.17% | -1.62% | -2.20 | 1.44% | -0.64% | 98/74 |
| exit 3 neg · band 25% | 4.68% | 4.90 | 2.00% | -1.45% | -1.96 | 1.40% | -0.58% | 65/58 |
| exit 3 neg · scale L21 | 5.72% | 9.04 | 0.33% | -0.38% | -1.60 | 0.40% | 0.47% | 60/54 |
| exit 3 neg · scale L21 · band 10% | 4.27% | 5.89 | 1.09% | -0.67% | -2.23 | 0.59% | -0.45% | 331/227 |
| exit 3 neg · scale L21 · band 25% | 4.42% | 6.24 | 0.93% | -0.38% | -1.30 | 0.47% | -0.37% | 148/107 |
| exit 6 neg | 10.53% | 10.27 | 0.23% | 3.51% | 10.16 | 0.15% | 3.97% | 10/8 |
| exit 6 neg · band 10% | 7.50% | 10.42 | 0.19% | 2.84% | 8.66 | 0.18% | 3.59% | 58/31 |
| exit 6 neg · band 25% | 8.03% | 10.81 | 0.16% | 2.98% | 8.95 | 0.17% | 3.87% | 18/13 |
| exit 6 neg · scale L21 | 10.59% | 10.61 | 0.17% | 2.56% | 12.14 | 0.10% | 3.97% | 10/8 |
| exit 6 neg · scale L21 · band 10% | 5.29% | 7.68 | 0.29% | 0.48% | 2.22 | 0.16% | 0.68% | 282/204 |
| exit 6 neg · scale L21 · band 25% | 5.54% | 8.06 | 0.22% | 0.74% | 3.49 | 0.11% | 0.90% | 99/75 |
| exit 9 neg | 11.25% | 11.12 | 0.19% | 4.04% | 12.78 | 0.15% | 3.97% | 2/4 |
| exit 9 neg · band 10% | 8.02% | 11.67 | 0.11% | 3.19% | 11.05 | 0.19% | 3.59% | 52/25 |
| exit 9 neg · band 25% | 8.51% | 12.02 | 0.11% | 3.62% | 11.92 | 0.20% | 3.87% | 10/7 |
| exit 9 neg · scale L21 | 11.25% | 11.12 | 0.19% | 2.95% | 13.96 | 0.10% | 3.97% | 2/4 |
| exit 9 neg · scale L21 · band 10% | 5.42% | 7.92 | 0.17% | 0.57% | 2.69 | 0.13% | 0.68% | 276/199 |
| exit 9 neg · scale L21 · band 25% | 5.63% | 8.18 | 0.19% | 0.78% | 3.72 | 0.09% | 0.90% | 95/76 |

Chosen in-sample by Sharpe: **always-on · band 25%**. Deflated Sharpe across all 24 variants: **1.000** (probability the true Sharpe beats the best expected from luck). Note: “scale” only sets the size at entry; without a band it never acts again, so those rows equal their unscaled twin. The brief's “rebalance when the hedge drifts” is tested here as notional drift: the hedge itself (coin vs contracts) only drifts by the spot fee taken in coin, ~0.08%, which never reaches a 1% band.

With VIP 4 fees the ranking is the same; chosen: **always-on · band 25%**, deflated Sharpe 1.000.

### Sensitivity: the brief's reconstruction (perp vs spot close)

Always-on with funding estimated from perp vs spot close: in-sample 9.79%, out-of-sample 3.98% (the brief had ~7.6% and ~3.8%).

## 3. Trend sleeve on top of always-on carry

| Variant | IS ann. | IS Sharpe | IS max DD | OOS ann. | OOS Sharpe | OOS max DD | Trend price P&L IS/OOS | Trend funding IS/OOS |
|---|---|---|---|---|---|---|---|---|
| trend 21d · 0.10x | 15.05% | 3.35 | 2.22% | 6.15% | 1.59 | 3.55% | $2,258 / $800 | $-102 / $14 |
| trend 21d · 0.15x | 16.94% | 2.55 | 3.41% | 7.20% | 1.25 | 5.57% | $3,384 / $1,175 | $-153 / $22 |
| trend 21d · 0.20x | 18.82% | 2.13 | 4.58% | 8.20% | 1.07 | 7.56% | $4,507 / $1,533 | $-205 / $30 |
| trend 21d · 0.25x | 20.69% | 1.88 | 5.75% | 9.14% | 0.97 | 9.53% | $5,627 / $1,872 | $-256 / $37 |
| trend 28d · 0.10x | 13.22% | 2.83 | 2.21% | 10.05% | 2.90 | 1.19% | $1,418 / $2,094 | $-164 / $-20 |
| trend 28d · 0.15x | 14.16% | 2.06 | 3.40% | 13.21% | 2.51 | 1.83% | $2,104 / $3,155 | $-246 / $-31 |
| trend 28d · 0.20x | 15.07% | 1.66 | 4.58% | 16.42% | 2.32 | 2.56% | $2,775 / $4,226 | $-328 / $-41 |
| trend 28d · 0.25x | 15.94% | 1.42 | 5.74% | 19.69% | 2.21 | 3.46% | $3,430 / $5,306 | $-410 / $-51 |
| trend 42d · 0.10x | 13.99% | 3.05 | 2.30% | 9.96% | 2.88 | 1.30% | $1,754 / $2,056 | $-143 / $-21 |
| trend 42d · 0.15x | 15.33% | 2.26 | 3.53% | 13.06% | 2.49 | 2.02% | $2,612 / $3,098 | $-214 / $-32 |
| trend 42d · 0.20x | 16.63% | 1.85 | 4.76% | 16.21% | 2.30 | 2.73% | $3,456 / $4,149 | $-284 / $-42 |
| trend 42d · 0.25x | 17.92% | 1.61 | 5.97% | 19.43% | 2.19 | 3.45% | $4,287 / $5,209 | $-354 / $-53 |

**Used: trend 28d · 0.15x** — the trader's choice, made after seeing the out-of-sample results, so its out-of-sample figures are no longer an independent test. The in-sample rule (best Sharpe with in-sample max DD ≤ 3.5%) picked **trend 21d · 0.10x**, which faded out of sample. Deflated Sharpe of the used variant across all 12 tried: **0.860**. Trend longs PAY funding and shorts receive it; that is included.

## 4. Scorecard

| Test | Carry (always-on) | Carry + trend 28d · 0.15x |
|---|---|---|
| Sharpe ≥ 1 out of sample | ✅ 15.27 | ✅ 2.51 |
| Max drawdown within 5% | ✅ 0.03% | ✅ 1.83% |
| Net after fees clearly positive (t-stat of daily mean) | ✅ 3.93%, t=12.46 | ✅ 13.21%, t=2.05 |
| Enough settlements behind it | real: 95 days × 3 per coin; earlier: estimate | same |

## 5. Slippage from the recorded books

| Leg | Minutes recorded | Median half-spread (bp) | Median cost to take $22,500 (bp) |
|---|---|---|---|
| BTC SPOT | 4 | 0.008 | 0.008 |
| BTC SWAP | 4 | 0.008 | 0.008 |
| ETH SPOT | 4 | 0.030 | 0.056 |
| ETH SWAP | 4 | 0.030 | 0.030 |

The backtest charges 0.5 bp on the taken perp leg and 1.0 bp adverse selection on the resting spot leg; the books so far are tighter than that. The sample is the recorder's first hours and will grow.

## 6. What this does not show

- Everything before the first real settlement is **estimated** funding, fitted on the later real data.
- The margin model is simplified (flat discount 0.98, maintenance 0.4–0.5%); the live desk reads OKX's own margin ratio.
- No outage, auto-deleveraging or withdrawal freeze is simulated. Counterparty risk is 100% OKX.
- Hourly closes: a squeeze inside the hour is not seen.
