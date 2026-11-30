# Nexus Carry: the trader's guide

## What the desk does

It holds **spot BTC/ETH and shorts the same quantity of the perpetual**, so price moves cancel out. It collects the **funding** that leveraged longs pay the short, every 8 hours (00:00, 08:00, 16:00 UTC, read from OKX).

- The real edge so far: about **5% a year on BTC** and **3% a year on ETH**, on the notional held.
- It earns money slowly and steadily. The day-to-day numbers are small. That is normal.

An optional **trend sleeve** (28-day, 0.15× capital) trades BTC/ETH perps on its own sub-account. It is directional, and it is OFF unless you switch it on.

## Setting it up: the Exchanges window

Everything is set inside the application. Nobody needs to open a file.

- On the first start, the **Exchanges** window opens by itself. You can reopen it any time with the **Exchanges** button on the taskbar.
- **Carry sub-account** (required):
  1. Choose **Mode**: *Demo trading* or *LIVE*.
  2. Paste the **API key**, **Secret key** and **Passphrase**.
  3. Press **Test**. Every line should say PASS.
  4. Press **Save**.
- **Test** checks, in OKX's own words:
  - that OKX answers and this PC's clock is right;
  - that the key fits the Mode;
  - that the key can trade and cannot withdraw;
  - multi-currency margin, net position mode, auto-borrow off;
  - the fee tier and equity.
- **Trend sub-account** (optional), **Recorder database** (for paper mode), **Telegram alerts** (optional) and the **paper start date** are set the same way.
- Saved keys are kept on this PC only and never shown again: you see only "saved · ends 7f9e". Leave a field blank to keep what is saved.
- Saving restarts the desk with every coin OFF. Settings **cannot be changed while anything is LIVE**: switch it OFF first.

## Starting and stopping

| To | Do |
|---|---|
| Start | Double-click `START-TRADING.bat`. It runs the safety tests and refuses to start if one fails. The desk opens at **http://127.0.0.1:8050**. |
| Stop | Close the black window (or Ctrl+C). Our working orders are cancelled. **Positions stay on OKX, hedged.** |
| After any restart | Every coin and the trend sleeve are **OFF**. Nothing trades until you switch it on again. |

Leave the black window open while you want the desk running.

## The screen

- **Full screen:** the □ button on any window, or double-click its title bar. Again puts it back. The taskbar, with **KILL ALL**, always stays visible.
- **Text size:** **A− / A+** on the taskbar, remembered on this PC.

- **Carry Algo · BTC** and **Carry Algo · ETH**, one window per coin:
  - **OFF / SIGNALS / LIVE**: see the next section.
  - **What the Algo is doing**, in plain words. For example:
    - "Would buy $900 of BTC and short $900 of the perp. Not sent: SIGNALS only shows what it would do."
    - "Buying $900 of BTC…" while it works.
    - "Holding $899 of BTC, hedged by a $896 short. Collecting funding."
    - "Wanted to…, but held back:" with the reason.

    It also says **why**, and **when it looks again**: at the next funding settlement.
  - **Held by this desk**, in coin **and dollars**:
    - the spot;
    - the perp short (contracts, coin and $);
    - **Net exposure**, spot minus short: what you would gain or lose if the price moved. Near zero is "hedged".

    The desk only ever sells spot that it bought itself.
  - **Order in flight**: an entry or exit still working.
  - Buttons: **Enter (manual)…**, **Close both legs** (patient: spot rests at the ask) and **Close at market** (now: both legs at market).
- **Risk · account**:
  - drawdown against the 5% limit;
  - today's loss against the 1% limit;
  - whether the desk's book matches OKX;
  - the last alerts;
  - **KILL**.
- **Paper book**: what the rules would have made since the paper start, day by day, split into **funding, basis, fees and trend**. Real funding only.
- **Trend sleeve**: its own OFF / SIGNALS / LIVE switch and what it would hold.
- Taskbar tabs reopen **Funding & basis** (live funding and basis for 12 coins) and **Recorder** (is the data arriving).

At the bottom right:
- the **LIVE badge** shows which coins are LIVE;
- the **Recorder badge** turns amber on gaps and red if the data stops;
- **KILL ALL** is always there.

## The three modes

| Mode | What happens |
|---|---|
| **OFF** | Nothing decided, nothing sent. |
| **SIGNALS** | The Algo decides exactly as it would LIVE and **sends nothing**. Use it to watch before trusting it. |
| **LIVE** | The Algo sends orders by itself. You must type `LIVE BTC` (or `LIVE ETH`, `LIVE TREND`) to confirm, every time. |

**LIVE is refused** while:
- the desk has not yet matched its book against OKX after a start;
- an order is still in flight on that coin;
- you hold a **manually opened** position on that coin (close it first);
- risk has the account frozen.

While a coin is LIVE, **you cannot enter it manually**. You can always close it.

## While in a position: the funding tracker

Each coin window shows, while it holds a position:
- **The next payment:** e.g. "+$0.09 expected at 16:00 UTC · in 6h 40m". It is OKX's current-period rate times the value of the short. OKX can still change the rate until the settlement.
- **A progress bar** through the current funding period (8 hours on BTC and ETH).
- **Rate now**, also shown as a yearly rate, and the **value of the short**.
- **Received since entry:** the funding OKX actually paid, from OKX's own account statement, and how many settlements it came from.
- **Fees paid:** from OKX's own fill records.
- **Net so far:** funding received minus fees.
- **A second bar** showing how much of the entry fees funding has earned back, and about how many days are left.

## The Settings window

Every setting the desk trades by is on the **Settings** button on the taskbar, with what each one does and its approved default:
- **Carry:** size per coin; the exit, rebalance and size-scaling rules (OFF).
- **Execution:** slices, the 5-second leg cap, slice timeout, how often to follow the bid, re-hedge (OFF).
- **Trend sleeve:** look-back, size, volatility window.
- **Risk:** drawdown limit, daily loss limit, what counts as mostly basis, stale prices, and the margin alert and close levels (OFF).

**Save settings** restarts the desk with every coin OFF and is refused while anything is LIVE. **Back to approved defaults** restores the values agreed so far. API keys stay on the **Exchanges** window.

## A normal day

1. **Glance at the badges.** Recorder green, no red banner, and the LIVE badge shows what you expect.
2. **After each settlement** (00:00, 08:00, 16:00 UTC), the Algo looks again:
   - **always-on** carry simply **holds**: nothing to do;
   - the first time a coin goes LIVE, it **enters**: 45% of equity per coin, with 10% kept as a USDT buffer.
3. **Check the Paper book now and then.** Funding should be steadily positive. Basis wobbles around zero. Fees appear only when it trades.

## How an entry works (what you will see)

1. A **spot buy rests at the bid** (maker: cheaper). It follows the bid as the bid moves.
2. **Each time it fills, the perp is shorted at market**, sized from the coin actually received (OKX takes the spot fee in coin).
3. The entry is cut into **2 slices**.
4. **If the short cannot be placed within 5 seconds of a spot fill**, that spot is sold back at market. The alert says why, in OKX's own words. A leg never stands alone.

## When something goes wrong

| You see | It means | What to do |
|---|---|---|
| **Risk: FREEZE** | Stale prices, clock drift, OKX errors, OKX deposits or withdrawals suspended, today's loss ≥ 1%, or a drawdown ≥ 5% that is mostly **basis**. | Nothing urgent: no new entries until it clears. Positions are held and closes still work. |
| **Risk: FLATTEN** | A drawdown ≥ 5% that is **not** basis. | The desk has already turned everything OFF and is closing both legs at market. |
| **"naked leg unwound"** | The perp short was refused, so the spot was sold back. | Read the OKX reason in the alert (limits, balance, an outage). |
| **"lost hedge"** | OKX closed some of our short outside the desk (auto-deleveraging, or a close on OKX's site). | The spot is now partly unhedged: re-hedge by hand or close the coin. An automatic re-hedge exists but is OFF until you approve it. |
| **"unexplained"** in Book vs OKX | A position on the sub-account the desk did not open. | The desk never touches it. Decide yourself. |
| **RECORDER DOWN** | The recorded data has stopped. | Trading continues on OKX's live prices. Paper and backtests miss those minutes until it is back. |

**Why basis freezes rather than flattens.** If the perp rises above spot in a squeeze, the hedge shows a paper loss. It disappears as the perp comes back, and funding pays you while you wait. Flattening then would lock the loss in at its worst.

## KILL

Press **KILL ALL** (bottom right) or **KILL** in the Risk window. Every coin and the trend sleeve go OFF. Both legs of everything are closed at market:
- **the perp first**, then the spot;
- if OKX refuses the perp, the spot is **kept** (selling it would leave a naked short) and the close is retried until it works.

## Manual trades

- **Enter (manual)…** asks for a size in USD and uses the same executor as the Algo.
- Manual trades count against the same 5% and 1% limits.
- A coin holding a manual position **cannot go LIVE** until you close it, so the Algo and you never share one position.

## What is still OFF until you set it

- Margin-ratio alert and reduce levels.
- The automatic re-hedge after a lost hedge.
- Exit on negative funding, size scaling, notional rebalancing. The backtest says these cost more than they save.

Ask for any of them by number, e.g. "alert at 300%, reduce at 150%".

## Before real money

1. Run `python tools/okx_demo_check.py` on a **demo** key. Every line should say PASS.
2. Run the desk on demo, with SIGNALS first, then LIVE.
3. Go live **small**, and compare fills and funding with the Paper book before scaling.
