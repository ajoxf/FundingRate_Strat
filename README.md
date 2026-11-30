# Nexus Carry — OKX funding-carry desk

Status: **built through Phase 4 (live execution).** The recorder runs in Supabase; paper mode runs from it.
Live trading needs your keys in `.env`, starts with every coin OFF, and goes LIVE only when you type `LIVE BTC` / `LIVE ETH` on the desk.

A delta-neutral funding-carry desk on OKX:
- Hold spot and short the same quantity of the perpetual, and collect the funding.
- BTC and ETH are traded. Ten more coins are recorded only.
- A trend sleeve on its own sub-account comes later, with its own on/off switch, off by default.

The design and every decision are in [`docs/PHASE0_DESIGN.md`](docs/PHASE0_DESIGN.md). **Traders: start with [`docs/TRADER_GUIDE.md`](docs/TRADER_GUIDE.md).**

## What runs where

| Part | Where | What it does |
|---|---|---|
| `supabase/functions/carry-recorder` | Two Supabase Edge Functions from the same code, `carry-recorder` (minute) and `carry-backfill`, run by `pg_cron` | **Every minute:** spot and perp top-5 books, mark, index and current funding for 12 coins, plus every settlement as OKX makes it. **Every minute until done, 40 pages a call (the Edge Function CPU limit):** backfill of real funding history (~3 months) and hourly spot, perp, index and mark candles back to Apr 2025. |
| `supabase/migrations` | The Supabase database | The `recorder` schema (not exposed through the REST API, RLS on), the read-only `carry_reader` role, and the schedule. |
| `carrydesk/` | Your machine | The desk screen: recorder health and the market it records. It reads only. |

The recorder uses only OKX's public endpoints: no key, nothing about the account.

## Set up the recorder (once)

1. **Make a project.** In Supabase, upgrade the org to Pro and create a project named `carry-recorder`.
2. **Create the schema.** Apply `supabase/migrations/20261130000001_recorder.sql`.
3. **Deploy the function.** Deploy `supabase/functions/carry-recorder` twice, as `carry-recorder` and as `carry-backfill`, with JWT verification on.
4. **Store the three Vault secrets:**
   - `carry_recorder_url`: `https://<project-ref>.supabase.co/functions/v1/carry-recorder`
   - `carry_backfill_url`: `https://<project-ref>.supabase.co/functions/v1/carry-backfill`
   - `carry_recorder_key`: the project's legacy anon key (a JWT)
5. **Start the schedule.** Apply the remaining migrations in order.
6. **Let the desk log in.** In the SQL editor, give the read-only login a password of your own:
   `alter role carry_reader with login password '…';`
   Put the pooler connection string for `carry_reader` in `.env` as `RECORDER_DATABASE_URL`. Never put it in chat or in code.

Deployed: project `carry-recorder` (`cksyaclpvzvzidryarcc`, Singapore), recording since 2026-11-30 06:49 UTC.

## Run the desk

On Windows, double-click **`START-TRADING.bat`**. It finds Python, installs the dependencies, runs the safety tests (and refuses to start if any fails), then starts the desk and opens it at **http://127.0.0.1:8050**. Nexus keeps port 8000, so both can run side by side. Elsewhere, run the steps below by hand.

```bash
pip install -r requirements.txt
```

```bash
cp .env.example .env
```

```bash
python start.py
```

Then open http://127.0.0.1:8050. The **Recorder** window shows, for each coin:
- whether its spot and perp books arrive every minute;
- how much of the last hour was recorded;
- whether every OKX settlement is in.

The badge at the bottom right turns amber on gaps and red if the recorder stops.

## Tests

```bash
pytest tests/ -q
```

It must pass before any commit.
- The Deno tests of the recorder's parsing run when `deno` is installed (or `DENO=/path/to/deno`).
- The store test against a real database runs when `RECORDER_TEST_URL` is set.
- The browser tests run when Chromium is present.


## Going live (runbook)

Run these steps on your own machine. Keys are entered on the desk's **Exchanges** window, which keeps them in `.env` on this PC only. Nobody needs to open the file.

1. **Sub-accounts.** Create one OKX sub-account for **carry**, and optionally a second for **trend**.
   - Account mode: **multi-currency margin**.
   - Position mode: **net**.
   - Turn **autoLoan off**.
   - API keys: Read + Trade only, never Withdraw, with your IP whitelisted.
2. **Demo first.** Make a key under *Demo trading* and enter it on the desk's **Exchanges** window (Mode = Demo trading, then Test and Save). Optionally, also run:
   ```bash
   python tools/okx_demo_check.py
   ```
   It checks the account, the fee tier and the startup sweep, enters about $20 of carry through the real executor, checks the hedge, closes both legs and reads the fills back. Every step must say PASS. It refuses to run on LIVE.
3. **Run the desk on demo:**
   ```bash
   python start.py
   ```
   Then open http://127.0.0.1:8050.
   - Every coin starts OFF.
   - SIGNALS decides and sends nothing.
   - LIVE asks you to type `LIVE BTC`.
   - KILL turns everything OFF and closes at market.
4. **Go live.** On the **Exchanges** window, choose Mode = LIVE, paste the live key, then Test and Save. Start small, and scale after the fills and funding match the paper book.

What is on by default, as approved:
- the 5% account drawdown limit (mostly basis = freeze, otherwise flatten);
- the 1% daily loss limit (freeze);
- spot entry rests at the bid with the perp taken on each fill, at most 5 s apart;
- the trend sleeve at 28-day, 0.15×.

What ships OFF until you set it:
- the margin-ratio alert and reduce levels;
- the lost-hedge re-hedge;
- the exit, scale and band rules.
