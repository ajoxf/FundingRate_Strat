# Nexus Carry — OKX funding-carry desk

Status: **Phase 1, the data recorder.** It places no orders and has no route that could.

A delta-neutral funding-carry desk on OKX:
- Hold spot and short the same quantity of the perpetual, and collect the funding.
- BTC and ETH are traded. Ten more coins are recorded only.
- A trend sleeve on its own sub-account comes later, with its own on/off switch, off by default.

The design and every decision are in [`docs/PHASE0_DESIGN.md`](docs/PHASE0_DESIGN.md).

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

```bash
pip install -r requirements.txt
```

```bash
cp .env.example .env
```

```bash
python start.py
```

Then open http://127.0.0.1:8010. The **Recorder** window shows, for each coin:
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
