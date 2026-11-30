// Carry recorder: public OKX market data into the `recorder` schema.
// POST {"job":"minute"}   every minute (pg_cron): books, mark, index, funding,
//                         and any settlement not yet recorded.
// POST {"job":"backfill"} every minute until done, deployed as its own function
//                         (carry-backfill) so it never shares a worker with
//                         the minute recorder: funding history and hourly
//                         candles, walking backward page by page.
// No API key is used or needed: every endpoint here is public.

import postgres from "npm:postgres@3.4.5";
import {
  advance, type Coin, jobsFor, minuteBucket, OKX, OkxError, pageRequest,
  parseBook, parseCandles, parseFundingHistory, parsePerps, pool, retryable,
  recentRequest, type Series, seriesFor, settlementsDue, topUpDue, unwrap,
} from "./okx.ts";

const sql = postgres(Deno.env.get("SUPABASE_DB_URL")!, { prepare: false, max: 2 });

const PACE_MS = 120;          // gap between paced requests (backfill)
const RETRIES = 3;            // on 50011 / 50013 only
const BACKFILL_BUDGET_MS = 60_000;
// Edge Functions get ~2 s of CPU per request; parsing and writing a page of
// 100 rows costs a few ms, so one call takes at most this many pages. The
// rest waits for the next call (every minute) - the cursor is persisted.
const BACKFILL_MAX_PAGES = 40;

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

async function okx(path: string): Promise<any[]> {
  for (let attempt = 0; ; attempt++) {
    const res = await fetch(OKX + path, { signal: AbortSignal.timeout(10_000) });
    let raw: any = null;
    try { raw = await res.json(); } catch { /* reported below as no JSON */ }
    if (res.status === 429 && attempt < RETRIES) { await sleep(1000 * (attempt + 1)); continue; }
    try {
      return unwrap(path, raw ?? { code: String(res.status), msg: res.statusText });
    } catch (e) {
      if (e instanceof OkxError && retryable(e.code) && attempt < RETRIES) {
        await sleep(1000 * (attempt + 1));
        continue;
      }
      throw e;
    }
  }
}

function errorText(e: unknown, where: string) {
  if (e instanceof OkxError) return { where, path: e.path, code: e.code, message: e.message };
  return { where, message: e instanceof Error ? e.message : String(e) };
}

async function coins(): Promise<Coin[]> {
  return await sql<Coin[]>`
    select coin, spot_id, swap_id, index_id from recorder.universe
    where active order by traded desc, coin`;
}

async function minute() {
  const ts = minuteBucket(Date.now());
  const errors: any[] = [];
  const counts: Record<string, number> = {};
  const universe = await coins();

  // Books: one call per instrument, a few at a time.
  const insts = universe.flatMap((c) => [
    { id: c.spot_id, type: "SPOT" as const },
    { id: c.swap_id, type: "SWAP" as const },
  ]);
  const books = (await pool(insts, 6, async (i) => {
    try {
      return parseBook(i.id, i.type, ts, await okx(`/api/v5/market/books?instId=${i.id}&sz=5`));
    } catch (e) {
      errors.push(errorText(e, `book ${i.id}`));
      return null;
    }
  })).filter((b) => b !== null);
  if (books.length) {
    await sql`insert into recorder.book ${sql(books as any[])} on conflict do nothing`;
  }
  counts.book = books.length;

  // Perp state: three bulk calls cover every coin.
  const bulk = async (path: string) => {
    try { return await okx(path); } catch (e) { errors.push(errorText(e, path)); return []; }
  };
  const [funding, marks, indices] = await Promise.all([
    bulk("/api/v5/public/funding-rate?instId=ANY"),
    bulk("/api/v5/public/mark-price?instType=SWAP"),
    bulk("/api/v5/market/index-tickers?quoteCcy=USDT"),
  ]);
  const perps = parsePerps(universe, ts, funding, marks, indices);
  await sql`insert into recorder.perp ${sql(perps as any[])} on conflict do nothing`;
  counts.perp = perps.length;

  // Settlements: fetch history only for perps with one we have not recorded.
  const last = await sql<{ inst_id: string; t: Date }[]>`
    select inst_id, max(funding_time) as t from recorder.funding group by inst_id`;
  const have = new Map(last.map((r) => [r.inst_id, r.t.toISOString()]));
  let settled = 0;
  for (const id of settlementsDue(perps, have)) {
    try {
      const rows = parseFundingHistory(
        await okx(`/api/v5/public/funding-rate-history?instId=${id}&limit=10`));
      if (rows.length) {
        await sql`insert into recorder.funding ${sql(rows as any[])} on conflict do nothing`;
        settled += rows.length;
      }
    } catch (e) {
      errors.push(errorText(e, `funding history ${id}`));
    }
  }
  counts.funding = settled;

  // Keep the hourly candles current after the backfill (paper mode and
  // the trend sleeve read them). Twice an hour; the upsert is idempotent.
  if (topUpDue(Date.now())) {
    const jobs = universe.flatMap((c) => seriesFor(c));
    const rows = (await pool(jobs, 4, async ([series, inst]) => {
      try {
        return parseCandles(inst, series, "1H", await okx(recentRequest(series, inst)));
      } catch (e) {
        errors.push(errorText(e, `candles ${series} ${inst}`));
        return [];
      }
    })).flat();
    if (rows.length) {
      await sql`insert into recorder.candle ${sql(rows as any[])}
                on conflict (inst_id, series, bar, ts) do update
                set o = excluded.o, h = excluded.h, l = excluded.l, c = excluded.c,
                    vol_quote = excluded.vol_quote, confirmed = excluded.confirmed`;
    }
    counts.candle = rows.length;
  }
  return { counts, errors, ok: errors.length === 0 };
}

async function backfill() {
  const started = Date.now();
  const errors: any[] = [];
  const counts: Record<string, number> = {};
  for (const c of await coins()) {
    const jobs = jobsFor(c).map((j) => ({ ...j, done: false, pages: 0 }));
    await sql`insert into recorder.backfill ${sql(jobs, "job", "stop_ms", "done", "pages")}
              on conflict (job) do nothing`;
  }
  let pages = 0;
  const open = await sql<{ job: string; cursor_ms: string | null; stop_ms: string }[]>`
    select b.job, b.cursor_ms, b.stop_ms from recorder.backfill b
    left join recorder.universe u
      on b.job like '%:' || u.swap_id or b.job like '%:' || u.spot_id || ':%'
      or b.job like '%:' || u.swap_id || ':%'
    where not b.done
    -- Funding history first (OKX keeps only ~3 months, so it rolls off),
    -- then the traded coins, then the rest.
    order by (b.job not like 'funding:%'), coalesce(not u.traded, true), b.job`;
  for (const j of open) {
    let cursor = j.cursor_ms === null ? null : Number(j.cursor_ms);
    const stop = Number(j.stop_ms);
    while (Date.now() - started < BACKFILL_BUDGET_MS && pages < BACKFILL_MAX_PAGES) {
      pages++;
      let data: any[];
      try {
        data = await okx(pageRequest(j.job, cursor));
      } catch (e) {
        errors.push(errorText(e, j.job));
        break;
      }
      let oldest: number | null = null;
      if (j.job.startsWith("funding:")) {
        const rows = parseFundingHistory(data);
        if (rows.length) {
          await sql`insert into recorder.funding ${sql(rows as any[])} on conflict do nothing`;
          oldest = Math.min(...rows.map((r) => Date.parse(r.funding_time)));
        }
        counts.funding = (counts.funding ?? 0) + rows.length;
      } else {
        const [, series, instId, bar] = j.job.split(":");
        const rows = parseCandles(instId, series as Series, bar, data);
        if (rows.length) {
          await sql`insert into recorder.candle ${sql(rows as any[])}
                    on conflict (inst_id, series, bar, ts) do update
                    set o = excluded.o, h = excluded.h, l = excluded.l, c = excluded.c,
                        vol_quote = excluded.vol_quote, confirmed = excluded.confirmed`;
          oldest = Math.min(...rows.map((r) => Date.parse(r.ts)));
        }
        counts.candle = (counts.candle ?? 0) + rows.length;
      }
      const step = advance(oldest, stop);
      cursor = step.cursor_ms ?? cursor;
      await sql`update recorder.backfill
                set cursor_ms = ${cursor}, done = ${step.done}, pages = pages + 1, updated_at = now()
                where job = ${j.job}`;
      if (step.done) break;
      await sleep(PACE_MS);
    }
    if (Date.now() - started >= BACKFILL_BUDGET_MS || pages >= BACKFILL_MAX_PAGES) break;
  }
  counts.pages = pages;
  return { counts, errors, ok: errors.length === 0 };
}

Deno.serve(async (req) => {
  let job = "minute";
  try { job = (await req.json())?.job ?? "minute"; } catch { /* default job */ }
  if (job !== "minute" && job !== "backfill") {
    return new Response(JSON.stringify({ error: `unknown job ${job}` }), { status: 400 });
  }
  // A run that never finished (the function was stopped by a limit or an
  // outage) is closed as abandoned, so the desk shows it rather than
  // leaving it open for ever.
  await sql`update recorder.run set finished_at = now(), ok = false,
            errors = ${sql.json([{ where: "run", message:
              "abandoned: the function stopped before it finished" }])}
            where finished_at is null and started_at < now() - interval '3 minutes'`;
  // A second call while one is running is skipped, not doubled.
  const busy = await sql`
    select 1 from recorder.run where kind = ${job} and finished_at is null
    and started_at > now() - interval '2 minutes' limit 1`;
  if (busy.length) return new Response(JSON.stringify({ skipped: "already running" }));
  const [run] = await sql<{ id: number }[]>`
    insert into recorder.run (kind) values (${job}) returning id`;
  let result;
  try {
    result = job === "minute" ? await minute() : await backfill();
  } catch (e) {
    result = { counts: {}, errors: [errorText(e, job)], ok: false };
  }
  await sql`update recorder.run set finished_at = now(), ok = ${result.ok},
            counts = ${sql.json(result.counts)}, errors = ${sql.json(result.errors)}
            where id = ${run.id}`;
  return new Response(JSON.stringify(result), { headers: { "Content-Type": "application/json" } });
});
