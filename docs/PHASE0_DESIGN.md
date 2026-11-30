# OKX funding-carry desk: Phase 0 design note

Status: Phase 0, review only. No trading code yet.
Date: 2026-11-30

## 1. What I read, and what each source is worth

| Source | What it is | Verdict |
|---|---|---|
| `ajoxf/Stat_Arb_W3`, branch `claude/crypto-arbitrage-system-RN3Jr-c2Lx8`, `okxtrader/` (35k lines, ~110 test files) | The Nexus desk. It is not on the default branch. | The engine to build on. Its exchange layer, storage, config, `.env` handling, web/Telegram skeleton and test discipline lift well. Its trading core is built around a two-leg *spread* and does not fit carry. |
| `ajoxf/FundingRate_Strat` (this repo, ~7k lines, no tests) | Mainly a **directional** perp-only trade: a z-score on the funding rate (`core/trading.py:134`, a single-leg market order at `:192`). `core/delta_neutral.py` is a calculator only; it never places a spot order. | Little to reuse. The idea worth keeping is the per-endpoint token-bucket rate limiter (`app/api/rate_limiter.py`, `RateLimiterGroup`), which is better than Nexus's candle-only pacing. Everything else gets replaced (see 1.1). |
| `Stat_Arb_W3/funding_arb_build_prompt.md` (the earlier carry brief) | A spec, never built. | Its OKX quirks section (§4: demo header, spot-market-buy `sz` in quote currency, `ctVal`, `reduceOnly`/51169, 50013 back-off, clock drift, `clOrdId` idempotency) is right and is carried over. Several of its defaults are rejected (see 1.2). |

### 1.1 FundingRate_Strat: what is replaced and why

- **The strategy.** A z-score on funding, trading one perp, is a directional bet on funding mean-reverting. It is not carry. It also overlaps with the "mean reversion doesn't work" finding. It is dropped.
- **`delta_neutral.py`.** It says "No liquidation risk (spot covers perp losses)". That is only true if the account counts spot as collateral for the perp (multi-currency or portfolio margin, see section 3). In single-currency margin mode, a 50% squeeze needs about 0.5 × notional in USDT, or the short is liquidated while the spot gain sits idle. It also charges fees at taker on everything and computes APY on a capital split that ignores the buffer. It is replaced by `carrymath.py`.
- **`okx_client.py` ×2.** These are two duplicate clients. They use `posSide: 'net'` and `tdMode: 'cross'` for everything, have no `clOrdId`, and have no demo/live refusal. They are replaced by Nexus's `okx_api.py` plus `okx_broker.py`.
- **Streamlit plus Flask, two UIs.** Replaced by one Flask desk on the Nexus pattern.

### 1.2 Earlier carry brief: defaults I am not carrying over

| Earlier default | Problem | Instead |
|---|---|---|
| `futures_leverage: 10`, `spot_use_margin: True` (10x cross) | Borrowed spot pays interest and can be liquidated. The new brief says spot is fully paid. | Spot bought with `tdMode=cash` (no borrowing). Perp leverage is chosen from the spike test (section 3). |
| Basis kill: close immediately if \|basis\| > 2% | Closing at the widest basis locks in the mark-to-market loss just before it converges. | Basis widening freezes new entries and alerts. It does not force an exit (section 4.2). |
| VIP 4 fees (spot 3.0/4.5, perp 0.8/2.7) | This conflicts with your new figures (spot ~8 bp, perp 2/5). | Read the real tier from `/account/trade-fee` (Nexus `fees_bps` already does this). Question Q6. |
| Rotating carry across pairs | Depends on altcoin funding, which is untrusted. | Parked. |

## 2. Facts checked against OKX today (2026-11-30, from this container)

- `public/funding-rate` reports `method: "current_period"`, and `nextFundingRate` is **empty**. The "predicted" rate is the current period's rate as it updates before settlement. There is no separate next-period forecast. The recorder stores `fundingRate` every minute and `settFundingRate` at settlement.
- The interval comes from `fundingTime - prevFundingTime`, which is 8 h today for BTC and ETH. OKX changes intervals per instrument, so the code derives it and never hard-codes 00/08/16. Nexus's `telegram.py:73` hard-codes it; that gets fixed in the port.
- Funding caps: BTC ±0.375% and ETH ±0.75% per settlement (`max/minFundingRate`).
- `funding-rate-history` returns `fundingRate` and `realizedRate`.
- BTC-USDT-SWAP `ctVal` is 0.01 BTC. The perp can only match spot to the contract step, and the remaining delta is reported, not hidden.
- **History for reconstruction:** `history-index-candles` and `history-mark-price-candles` both answer at 1H back to Apr 2025. `public/premium-history` returned nothing for Oct 2025.

  OKX's funding premium is measured against the **index** (a multi-venue composite), not against OKX's own spot close. Refitting `A + B × premium` on perp-vs-index (or mark-vs-index), instead of perp-vs-spot-close, is the likely fix for the nonsense altcoin estimates (ATOM −37%, APT −19%). I propose this as a research item in Phase 2, scored out of sample on the real settlements. It stays labelled **estimate**, and altcoins stay out of trading.

## 3. Account mode, and the margin arithmetic behind it

Notation: N = notional per coin (spot value = short perp value), s = price spike.

| Mode (`acctLv`) | Does spot count as perp collateral? | USDT needed to survive a +s spike | Capital for N | Funding return on capital (BTC 5.3%/yr on N) |
|---|---|---|---|---|
| 2: Spot and futures (single-currency) | No | ≈ s·N + MMR | s=50%: ≈ 1.51 N | ≈ 3.5% |
| **3: Multi-currency margin** | Yes, at OKX's discount rate | Haircut and MMR only, plus a buffer | ≈ 1.10–1.15 N | ≈ 4.6–4.8% |
| 4: Portfolio margin | Yes, and the hedge is offset | Lowest | ≈ 1.05–1.10 N | ≈ 4.8–5.0% |

**Recommendation: multi-currency margin (3), on a dedicated sub-account.**
- Spot is bought with `tdMode=cash` and `autoLoan` off, so nothing is ever borrowed.
- The perp is short in cross margin.
- A USDT buffer of about 10–15% of N covers MMR, fees, negative funding and realised perp losses at rebalance. Without that buffer, OKX would quietly turn those debits into an interest-bearing USDT loan.

Portfolio margin is more efficient, but its risk-unit maths is harder to monitor and to simulate honestly. I'd treat it as a later upgrade.

**Spike test (Phase 2, then on demo).** At s = +30%, +50% and +100%, and at a crash of −50%:
- The margin ratio must stay above the alert level, using OKX's actual discount-rate tiers for our size and the tiered MMR.
- In a crash, the short gains while the spot collateral loses value. In mode 3 that roughly nets out, but the discount rate makes it slightly worse. The test shows the number.

**Position mode.** Carry works in either net or long/short mode. Nexus *requires* long/short (`okx_broker.py:829`, diagnostics FAIL). Position mode is account-wide, so if carry shares an account with Nexus it must use long/short. That is one reason for a separate sub-account (Q2).

## 4. The risks in brief §4, answered

### 4.1 Funding negative for weeks
- The default is always-on, as measured.
- Optional exit rule, **off by default**: exit when the *expected* negative funding over a horizon exceeds the round-trip cost.
- Worked cost: a round trip on standard fees is 2 × (8 bp spot + 5 bp perp taker) ≈ 26 bp. At −1 bp per 8h, it takes about 26 settlements (about 9 days) of negative funding to cost one round trip. A trailing "N negative settlements" rule usually exits after the damage and pays 26 bp to re-enter. Phase 2 prices this against the real series.

### 4.2 Basis blow-out
- **Direction (correcting the brief).** For long spot / short perp, P&L from prices = −quantity × change in (perp − spot).
  - A crash in which the perp trades far *below* spot is a mark-to-market **gain**, not a loss.
  - The loss comes when the perp trades far *above* spot: a short squeeze or euphoric rally. That is also when the short perp's margin is most stretched, so the two risks arrive together.
  - Entering at a negative basis (perp below spot, as today, about −4 bp) is a small cost if the basis converges back to zero.
- The basis loss is mark-to-market only while both legs are held. It realises only if we are *forced* out.
- So the design avoids forced exits:
  - a margin buffer sized for the spike test;
  - no basis kill switch;
  - a basis-widening alert;
  - a freeze on entries and adds.
- The open question is how the 5% drawdown kill switch should treat basis mark-to-market (Q9). Flattening at the widest basis is the most expensive moment to exit.

### 4.3 Liquidation of the short in a squeeze
Mode 3 plus the buffer, monitored on `mgnRatio`, in three stages, each **off by default until you approve the levels**:
1. Alert.
2. Move USDT into the account, or stop adds.
3. Auto-reduce both legs together, by ticket, before OKX would liquidate.

Reducing is a close, so no guard may block it.

### 4.4 Legging and partial fills
Port the Nexus `maker.py` state machine, re-keyed to spot and perp and with the spread level removed:
- One leg rests and the other takes.
- `MAKER_LEG_GAP_SEC` caps the time a single leg stands alone.
- The missing amount is then sent at market (IOC, `_cross_the_lag`), else the filled leg is unwound by ticket.
- Orders are sliced (`MAKER_SLICES`, default 2).
- The naked window is measured and logged.

The perp is always sized from the spot quantity *actually received*. On a spot buy, OKX takes the fee in the coin, so we receive about 8 bp less coin than we bought. Hedging the ordered quantity would over-short. Nexus's simulator charges every fee in USDT, so its tests never see this. The new simulator charges spot buy fees in the base coin.

### 4.5 Auto-deleveraging (ADL) and outages
- **ADL.** In a crash, profitable shorts are the ones auto-deleveraged. That leaves us long spot with no hedge. It is detected as a perp position falling with no order of ours, cross-checked against bills.
- The response is your call (Q10): re-hedge, sell the spot, or alert only.
- **Outages.** Stale prices (no tick for 60 s), API error rate, clock drift over 15 s, and `canDep`/`canWd` from `/asset/currencies` all stop new orders and never stop closes.
- An unreadable account is unknown, not flat.

### 4.6 Counterparty risk
- Everything sits on one exchange: OKX insolvency, a withdrawal freeze or a hack can take the whole book.
- This is stated on the client report, with the exposure as % of capital.
- It is not hedgeable inside this design.

### 4.7 Fee-tier reality

Holding period needed to earn back one round trip:

| Fees per side | Round trip | BTC (5.3%/yr ≈ 1.45 bp/day) | ETH (3.5%/yr ≈ 0.96 bp/day) |
|---|---|---|---|
| Standard (spot 8 maker, perp 5 taker) | 26 bp | ~18 days | ~27 days |
| VIP 4 (spot 3.0 maker, perp 2.7 taker) | 11.4 bp | ~8 days | ~12 days |

This is why always-on wins. Fees are always reported from OKX fills (`fillFee`) and bills, never from estimates.

### 4.8 Estimated vs real funding
- Every funding row carries `source = 'real' | 'estimate'`.
- Any chart, table, report or backtest that touches an estimate says so in the figure itself, not only in a footnote.
- The backtest reports real-only and blended results separately.

## 5. Module layout (new package `carrydesk/`)

Lifted from `okxtrader/` (copied with its tests, then edited):
- `okx_api.py`: as is (signing, demo header, clock sync, `OKXError`).
- `okx_broker.py`, with these edits:
  - `tdMode` as a parameter (`cash` for spot);
  - `tgtCcy=base_ccy` on spot market buys;
  - `funding-rate-history`, mark and index price, and `/asset/currencies`;
  - paged `fills-history` and bills (today it reads one 100-row page);
  - a 50011/50013 retry on every endpoint through the per-endpoint limiter from FundingRate_Strat;
  - no requirement for long/short mode.
- `okx_ws.py`: adds the `funding-rate` and `mark-price` channels.
- `okx_sim.py`, which needs:
  - funding settlement into balances and bills;
  - spot fees in the base coin;
  - real VIP tiers;
  - `tdMode cash`;
  - the mode-3 collateral and discount model, for the spike tests;
  - ADL and outage injection.
- `database.py`: the mechanics (WAL, additive migrations, idempotent writes) with a new schema. The `fills`, `account_bills` and `events` tables are reused.
- Small modules: `config.py` (`.env` handling, `write_env_value`; new `CarryConfig`), `atomicfile.py`, `commands.py`, `legs.py`.
- `webapp.py`, `telegram.py`: the skeleton and the "bot goes through the web routes" pattern. Telegram may send `set_algo`, `flatten`, `kill`, and never opens.
- From `analysis.py`: only the pure maths (`sharpe_annual`, the TWR chaining). Nexus books returns only when a trip closes. Carry holds for weeks, so the series here is **daily mark-to-market equity**. The Calmar is real (annualised return / max drawdown); Nexus's "Calmar" is not annualised.

New:
- `recorder.py` (Phase 1): every minute, books top 5 (spot and perp), mark, index, funding and basis, plus each settlement and the backfill.
- `funding.py`: the real series plus the reconstruction, each row labelled.
- `carrymath.py` (pure): the P&L split (funding / basis / fees), the capital model, margin and spike tests, and break-even days.
- `judge.py` (pure): `judge_carry(state, cfg) -> Decision` (enter, hold, exit, rebalance, top-up, reduce, with a reason). It is the same function for backtest, paper and live, as `algodesk.judge_filters` was. Anything expensive is fetched by the caller and passed in. A filter it cannot price **blocks** entries, and never blocks closes.
- `risk.py` (pure): the account-level 5% drawdown, daily loss, margin ratio and health gates. Manual and Algo positions count the same.
- `carrybook.py`: our positions as spot quantity *we bought* plus perp contracts by ticket. It is persisted and recovered at startup.
  - The reconciler auto-closes nothing until recovery marks the book complete.
  - It never sells coin it did not buy, because the account may hold other BTC.
- `carryexec.py`: the **only** module that sends orders, via the coordinator. An AST test fails the build otherwise, as `tests/test_algo.py` does in Nexus.
- `coordinator.py`: a small new poll loop on the Nexus shape (each step in its own try/except, `_calm_gate`-style TTL caches for funding history).
  - Pendings are swept at startup and at shutdown, magic-scoped by `clOrdId` prefix.
  - LIVE is OFF after every restart and confirmed every time it is switched on.
- `backtest.py`, `report.py`, dashboard (Phases 2 and 5).

Rules carried over word for word:
- `positions()` returns None, meaning unknown.
- Unmeasured is not zero.
- A guard never prevents a close.
- A refusal carries the broker's words.
- Credentials live only in `.env`.
- Every guard test has a control.

## 6. Phase 1 plan (once answered)

Coverage: BTC and ETH, plus optionally the next 10 coins by OI, for each of:
- spot and perp `books` (sz=5);
- `mark-price` and `index-tickers`;
- `funding-rate`.

Settlements are caught by polling `funding-rate-history` after each `fundingTime`.

Load: about 5 calls per coin per minute, roughly 60 per minute for 12 coins, which is far under the limits. Storage is about 35k book rows a day.

Backfill:
- funding history for about 3 months;
- 1H spot, perp, index and mark candles back to Apr 2025.

Health on the desk: last write age per stream, gaps, and settlements missed.

This container is reclaimed when idle, so the recorder cannot live here. See Q12.

## 7. UI and UX: built on the Stat_Arb_W3 desk

You asked for the UI and UX to match the Stat_Arb_W3 page exactly or very closely. Plan:

- **The same desk shell:**
  - the same Flask app shape (`webapp.py`, `templates/index.html`, `static/app.js`);
  - the same theme and window layout;
  - the same Exchanges / Test / Settings flow (keys go to `.env` only);
  - the same lock screen;
  - the same Telegram-through-the-routes pattern.
- **Theme files:** `ladder.css` is copied byte for byte and stays untouched, with its hash test (`tests/test_mirror_theme.py`) copied too. Carry-specific styles go in a new `carry.css`.
- **What changes is the content, not the look.** The spread ladder is replaced by a carry panel per coin:
  - spot and perp bid/ask;
  - basis;
  - current-period funding and the countdown;
  - the position in both legs, delta and margin ratio;
  - the Algo/Signals switch;
  - P&L split into funding, basis and fees.
- **Analysis and client report pages:** same layout as the Nexus Trader and Client reports, with carry figures.
- **Screenshots:** every UI change gets Playwright screenshots shown to you before it is pushed, and the Nexus browser-test harness is reused.

Stat_Arb_W3 has two different UIs, both titled "Nexus":
- the old dashboard on the default branch (`templates/dashboard.html`, `analysis.html`, `settings.html`);
- the current desk on branch `claude/crypto-arbitrage-system-RN3Jr-c2Lx8` (`okxtrader/templates/index.html` plus `ladder.css`, `okx.css`, `app.js`).

I assume you mean the current desk (Q13).

## 8. Questions that block Phase 1

1. **Capital.** $275K, as in the volume maths? Is it all for carry, or one slice?
2. **Account.** A dedicated OKX sub-account for carry, or the same account as Nexus? (Position mode and account mode are account-wide.)
3. **Account mode.** Multi-currency margin (recommended), portfolio margin, or single-currency? What is the account set to today?
4. **Leverage limit.** What is the maximum perp leverage you will allow? And confirm the spike target: survive +50% (or +100%) with no liquidation.
5. **Coins.** BTC and ETH only for trading? Should the recorder also cover the next 10 by open interest (record only)?
6. **Fee tier.** Your new figures (spot ~8 bp, perp 2/5) conflict with the earlier brief's VIP 4 (spot 3.0/4.5, perp 0.8/2.7). Which is the account on? I will read it from `/account/trade-fee` once a read-only key exists.
7. **Trend sleeve.** Out of scope for this build (my reading of the brief). Confirm.
8. **Which leg rests.** The brief says "maker on the more liquid leg". The perp is the more liquid leg, but resting the **spot** saves more in fees (standard 8 vs 10 bp; VIP 4 3.0 vs 4.5), against 2 vs 5 on the perp. And the market-making study says a resting order gets the fills that move against it. Which leg do you want resting, or should Phase 2 measure both from the recorded books?
9. **The 5% drawdown kill switch.** For a hedged carry book, what should it do?
   - (a) flatten both legs;
   - (b) freeze entries and adds, and alert;
   - (c) freeze on a mark-to-market drawdown that comes from basis, and flatten only on a realised or margin-driven one.

   It also needs the daily loss limit as a figure.
10. **Auto-deleveraging or a lost hedge.** If the perp is auto-deleveraged and the spot is left naked, should it re-hedge automatically, sell the spot, or alert only?
11. **The USDT buffer.** May the desk move USDT between the funding and trading accounts by itself for margin top-ups (a transfer permission on the key), or alert only?
12. **Where the recorder runs.** This cloud container is reclaimed when idle, so it cannot record every minute. The options are:
    - (a) your machine or VM, next to Nexus;
    - (b) Supabase, which is connected to this session: `pg_cron` plus `pg_net` could call OKX's public endpoints every minute with no machine at all, but your data would sit in that project;
    - (c) a small always-on server.
13. **UI.** Do you mean the current Nexus desk (the `okxtrader` branch, `ladder.css`), or the old dashboard on the Stat_Arb_W3 default branch?
14. **Repo and branch.** The brief's `[EARLIER REPO]` and `[BRANCH]` were blank. I took FundingRate_Strat as the earlier carry repo. Build the new desk here in FundingRate_Strat on `claude/charming-lamport-7qju6n`, replacing the current code, or in a new repo?

## 9. Decisions (2026-11-30)

| # | Decision |
|---|---|
| Capital | **$50K**, all for the desk. Go live small first, then scale. |
| Account | A **dedicated sub-account** for carry, under the same master as Nexus. Nexus trades `BTC-USDT`/`BTC-USDT-SWAP`, so sharing its trading account would merge positions. |
| Account mode | Multi-currency margin. Spot bought with `tdMode=cash`, `autoLoan` off. |
| Leverage | 20× as the OKX setting. Effective perp notional ÷ equity about 1×. Survive +50% with no action; auto-reduce in stages before +100%. |
| Coins | BTC and ETH traded. The next 10 by open interest are recorded only. |
| Fee tier | Read from `/account/trade-fee`. The backtest runs both the standard tier and VIP 4 until then. |
| Trend sleeve | **In scope**, on a **second sub-account** so it can never touch the carry hedge. The 5% account drawdown and the daily loss limit are computed over both sub-accounts. Off by default. |
| Entry legs | Rest the spot leg, take the perp on each spot fill, maximum 5 s with one leg alone. Checked in Phase 2 against the recorded books. |
| Kill switch | A drawdown that is mostly basis mark-to-market, with margin healthy, freezes and alerts. A realised, margin-driven or lost-hedge drawdown flattens both legs. Daily loss limit **1% of capital**, which freezes. |
| Lost hedge | Re-hedge; if that fails within 60 s, sell the unhedged spot; always alert. Off until switched on. |
| USDT top-ups | Alert only. The buffer stays in the trading account. The key stays Read + Trade, never Withdraw. |
| Recorder | A **dedicated Supabase Pro project**. A `pg_cron` schedule calls an Edge Function every minute. Public market data only. |
| Repo | FundingRate_Strat, branch `claude/charming-lamport-7qju6n`. The old code is replaced. |

### Trend sleeve: what the numbers say about the 5% limit
- At 1×, trend alone had drawdowns of −18% to −30%. At 0.15× capital that is about −2.7% to −4.5%, from the sleeve alone.
- The combined book's worst drawdown was −4.2%, which leaves little room under the 5% hard limit.
- Phase 2 therefore sizes the trend sleeve *from* the limit: the largest fraction whose stressed drawdown (worst historical × 1.5) stays under, say, 3.5%. It does not assume 0.15×.
- Trend's test follows the same rules as carry:
  - one `judge` function for live and backtest;
  - choose on an early period, check on a later one;
  - deflated Sharpe across every look-back tried.

### Phase order
1. Recorder.
2. Carry backtest, then the trend backtest and the combined backtest.
3. Paper mode for both.
4. Live (after approval), carry first.
5. Reports.

### Trend on/off (requested 2026-11-30)
- The trend sleeve has its own master switch, **Trend: off / signals / LIVE**, separate from carry.
- It is off by default, off after every restart, and confirmed every time LIVE is switched on.
- With Trend off, the desk is carry-only. The trend sub-account takes no new orders, but closes always work.
- Turning it off asks what to do with an open trend position: flatten it, or hold it and stop adding.

### Trend sleeve setting (decided 2026-11-30)
- **28-day look-back at 0.15× capital** (gross perp notional), equal-volatility sizing, weekly rebalance.
- This is the trader's choice, made after the Phase 2 results. The in-sample rule had picked 21-day at 0.10×, which faded out of sample.
- Its out-of-sample figures are therefore no longer an independent test. Paper mode (Phase 3) is the next clean check.
