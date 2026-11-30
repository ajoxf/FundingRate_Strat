# Phase 2 — carry and trend backtest

**Final run** on the completed recorder backfill (60 of 60 jobs). Data to 2026-11-30. **Real funding from 2026-08-26** (OKX keeps ~3 months). Everything before that uses **estimated** funding, labelled *estimate* below. Capital $50,000. Returns are time-weighted, on capital, daily, annualised x sqrt(365).

| Window | Dates | Funding |
|---|---|---|
| In-sample (choose here) | 2025-04-02 → 2026-03-31 | estimate |
| Out-of-sample (check here) | 2026-04-01 → 2026-11-30 | estimate to 2026-08-26, then real |
| Real only | 2026-08-26 → 2026-11-30 | real |

## 1. Funding reconstruction (estimate)

Funding per 8h ≈ A + B × mean premium over the 8 hourly closes up to the settlement. Fitted on the first half of the real settlements, scored on the second half.

| Coin | Premium | A | B | OOS corr | OOS error (bp) | OOS mean predicted / actual (bp) |
|---|---|---|---|---|---|---|
| BTC | spot | 0.000227 | 0.397 | 0.710 | 0.235 | 0.497 / 0.517 |
| BTC | index | 0.000271 | 0.503 | 0.796 | 0.188 | 0.507 / 0.516 |
| BTC | mark | 0.000275 | 0.511 | 0.805 | 0.180 | 0.529 / 0.516 |
| BTC | spot (brief A,B) | 0.000227 | 0.400 | 0.710 | 0.230 | 0.485 / 0.517 |
| ETH | spot | 0.000315 | 0.595 | 0.703 | 0.270 | 0.305 / 0.247 |
| ETH | index | 0.000374 | 0.726 | 0.917 | 0.173 | 0.259 / 0.246 |
| ETH | mark | 0.000393 | 0.765 | 0.933 | 0.153 | 0.257 / 0.246 |
| ETH | spot (brief A,B) | 0.000316 | 0.600 | 0.703 | 0.268 | 0.256 / 0.247 |
| SOL | spot | 0.000277 | 0.440 | 0.672 | 0.398 | 0.157 / 0.262 |
| SOL | index | 0.000302 | 0.532 | 0.859 | 0.325 | 0.121 / 0.262 |
| SOL | mark | 0.000326 | 0.525 | 0.884 | 0.318 | 0.087 / 0.262 |
| ZEC | spot | 0.000103 | 0.089 | -0.137 | 0.598 | 0.323 / 0.789 |
| ZEC | index | 0.000183 | 0.305 | 0.854 | 0.519 | 0.390 / 0.789 |
| ZEC | mark | 0.000190 | 0.319 | 0.873 | 0.480 | 0.440 / 0.789 |
| HYPE | spot | 0.000110 | 0.117 | 0.463 | 0.358 | 0.525 / 0.536 |
| HYPE | index | 0.000171 | 0.251 | 0.613 | 0.333 | 0.420 / 0.536 |
| HYPE | mark | 0.000187 | 0.283 | 0.658 | 0.308 | 0.452 / 0.536 |
| DOGE | spot | 0.000190 | 0.242 | 0.545 | 0.337 | 0.489 / 0.372 |
| DOGE | index | 0.000191 | 0.280 | 0.668 | 0.301 | 0.420 / 0.372 |
| DOGE | mark | 0.000201 | 0.266 | 0.685 | 0.300 | 0.391 / 0.372 |
| XRP | spot | 0.000208 | 0.318 | 0.711 | 0.326 | 0.360 / 0.330 |
| XRP | index | 0.000213 | 0.352 | 0.819 | 0.293 | 0.350 / 0.330 |
| XRP | mark | 0.000232 | 0.359 | 0.863 | 0.283 | 0.330 / 0.330 |
| NEAR | spot | 0.000110 | 0.090 | 0.457 | 0.438 | 0.657 / 0.472 |
| NEAR | index | 0.000149 | 0.156 | 0.597 | 0.397 | 0.650 / 0.472 |
| NEAR | mark | 0.000152 | 0.129 | 0.571 | 0.416 | 0.672 / 0.472 |
| BNB | spot | 0.000177 | 0.241 | 0.399 | 0.498 | 0.602 / 0.339 |
| BNB | index | 0.000262 | 0.450 | 0.824 | 0.361 | 0.438 / 0.339 |
| BNB | mark | 0.000279 | 0.443 | 0.802 | 0.388 | 0.578 / 0.339 |
| UNI | spot | 0.000113 | 0.084 | 0.364 | 0.378 | 0.650 / 0.527 |
| UNI | index | 0.000145 | 0.158 | 0.516 | 0.346 | 0.600 / 0.527 |
| UNI | mark | 0.000162 | 0.165 | 0.572 | 0.328 | 0.584 / 0.527 |
| LIT | spot | 0.000001 | -0.015 | -0.207 | 0.657 | 0.406 / -0.045 |
| LIT | index | 0.000095 | 0.148 | 0.713 | 0.463 | 0.101 / -0.045 |
| LIT | mark | 0.000103 | 0.157 | 0.765 | 0.458 | 0.097 / -0.045 |
| PEPE | spot | 0.000035 | 0.058 | 0.085 | 1.140 | 0.611 / -0.279 |
| PEPE | index | 0.000141 | 0.261 | 0.749 | 0.891 | 0.314 / -0.279 |
| PEPE | mark | 0.000149 | 0.240 | 0.715 | 0.985 | 0.499 / -0.279 |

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
| always-on · scale L21 · band 10% | 5.42% | 7.92 | 0.17% | 0.61% | 2.96 | 0.10% | 0.68% | 276/200 |
| always-on · scale L21 · band 25% | 5.63% | 8.18 | 0.19% | 0.84% | 4.06 | 0.09% | 0.90% | 95/74 |
| exit 3 neg | 6.37% | 5.74 | 1.97% | -1.23% | -1.62 | 1.36% | -0.45% | 60/54 |
| exit 3 neg · band 10% | 4.25% | 4.51 | 2.17% | -1.62% | -2.20 | 1.44% | -0.64% | 98/74 |
| exit 3 neg · band 25% | 4.68% | 4.90 | 2.00% | -1.45% | -1.96 | 1.40% | -0.58% | 65/58 |
| exit 3 neg · scale L21 | 5.72% | 9.04 | 0.33% | -0.38% | -1.60 | 0.40% | 0.47% | 60/54 |
| exit 3 neg · scale L21 · band 10% | 4.27% | 5.89 | 1.09% | -0.67% | -2.23 | 0.59% | -0.45% | 331/229 |
| exit 3 neg · scale L21 · band 25% | 4.42% | 6.24 | 0.93% | -0.38% | -1.30 | 0.47% | -0.37% | 148/108 |
| exit 6 neg | 10.53% | 10.27 | 0.23% | 3.51% | 10.16 | 0.15% | 3.97% | 10/8 |
| exit 6 neg · band 10% | 7.50% | 10.42 | 0.19% | 2.84% | 8.66 | 0.18% | 3.59% | 58/31 |
| exit 6 neg · band 25% | 8.03% | 10.81 | 0.16% | 2.98% | 8.95 | 0.17% | 3.87% | 18/13 |
| exit 6 neg · scale L21 | 10.59% | 10.61 | 0.17% | 2.56% | 12.14 | 0.10% | 3.97% | 10/8 |
| exit 6 neg · scale L21 · band 10% | 5.29% | 7.68 | 0.29% | 0.48% | 2.22 | 0.16% | 0.68% | 282/206 |
| exit 6 neg · scale L21 · band 25% | 5.54% | 8.06 | 0.22% | 0.74% | 3.49 | 0.11% | 0.90% | 99/75 |
| exit 9 neg | 11.25% | 11.12 | 0.19% | 4.04% | 12.78 | 0.15% | 3.97% | 2/4 |
| exit 9 neg · band 10% | 8.02% | 11.67 | 0.11% | 3.19% | 11.05 | 0.19% | 3.59% | 52/25 |
| exit 9 neg · band 25% | 8.51% | 12.02 | 0.11% | 3.62% | 11.92 | 0.20% | 3.87% | 10/7 |
| exit 9 neg · scale L21 | 11.25% | 11.12 | 0.19% | 2.95% | 13.96 | 0.10% | 3.97% | 2/4 |
| exit 9 neg · scale L21 · band 10% | 5.42% | 7.92 | 0.17% | 0.57% | 2.69 | 0.13% | 0.68% | 276/201 |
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

From the Supabase recorder's top-5 books, 2026-11-30 06:49–10:51 UTC (244 minutes, one morning).

| Leg | Minutes | Median half-spread (bp) | Minutes the top 5 levels held $22,500 | Median cost to take $22,500 (bp, when held) | Worst (bp) |
|---|---|---|---|---|---|
| BTC spot (asks) | 244 | 0.008 | 179 (73%) | 0.009 | 0.86 |
| BTC perp (bids) | 244 | 0.008 | 231 (95%) | 0.008 | 0.008 |
| ETH spot (asks) | 244 | 0.030 | 95 (39%) | 0.050 | 1.04 |
| ETH perp (bids) | 244 | 0.030 | 221 (91%) | 0.030 | 0.19 |

The backtest charges 0.5 bp on the taken perp leg and 1.0 bp adverse selection on the resting spot leg. The perp books are well within that. **The spot books are often thinner than one $22,500 order within five levels** (ETH spot in 61% of minutes), so the median cost understates a single sweep. This is why the desk rests spot as a maker and enters in slices; it does not change the backtest's cost assumption, but a full-size market order on spot would cost more than shown. One morning is a small sample; it will grow.

## 6. What this does not show

- Everything before the first real settlement is **estimated** funding, fitted on the later real data.
- The margin model is simplified (flat discount 0.98, maintenance 0.4–0.5%); the live desk reads OKX's own margin ratio.
- No outage, auto-deleveraging or withdrawal freeze is simulated. Counterparty risk is 100% OKX.
- Hourly closes: a squeeze inside the hour is not seen.
- Source: the Supabase recorder's hourly candles and settlements, run here from a local copy of the same OKX history. The two agree hour for hour on BTC and ETH. Supabase started a few days later, after OKX had already dropped BTC's first 11 real settlements (2026-08-26 to 08-30); this run keeps them, so its real window starts 2026-08-26 rather than 08-30.
