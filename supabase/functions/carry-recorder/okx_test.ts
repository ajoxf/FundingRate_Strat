import { assert, assertEquals, assertThrows } from "jsr:@std/assert@1";
import {
  advance, BACKFILL_FROM_MS, jobsFor, recentRequest, seriesFor, topUpDue, minuteBucket, num, OkxError, pageRequest,
  parseBook, parseCandles, parseFundingHistory, parsePerps, retryable,
  settlementsDue, unwrap,
} from "./okx.ts";

const fx = (name: string) =>
  JSON.parse(Deno.readTextFileSync(new URL(`./fixtures/${name}`, import.meta.url)));

const BTC = { coin: "BTC", spot_id: "BTC-USDT", swap_id: "BTC-USDT-SWAP", index_id: "BTC-USDT" };
const TS = "2026-11-30T10:00:00.000Z";

Deno.test("unwrap returns data on code 0 and refuses in OKX's own words otherwise", () => {
  assertEquals(unwrap("/p", { code: "0", data: [1] }), [1]);
  const e = assertThrows(() => unwrap("/p", { code: "50011", msg: "Too Many Requests" }), OkxError);
  assertEquals(e.code, "50011");
  assertEquals(e.message, "50011 Too Many Requests");
});

Deno.test("only rate-limit and busy codes are retried", () => {
  assert(retryable("50011"));
  assert(retryable("50013"));
  assert(!retryable("51000"));
  assert(!retryable("0"));
});

Deno.test("unmeasured is null, not zero", () => {
  assertEquals(num(""), null);
  assertEquals(num(undefined), null);
  assertEquals(num("abc"), null);
  assertEquals(num("0"), 0);
});

Deno.test("a run's rows share the minute it started", () => {
  assertEquals(minuteBucket(Date.parse("2026-11-30T10:00:59.999Z")), TS);
});

Deno.test("a real spot book parses to best bid/ask and five levels each side", () => {
  const row = parseBook("BTC-USDT", "SPOT", TS, unwrap("/b", fx("books_BTC-USDT.json")))!;
  assertEquals(row.bids.length, 5);
  assertEquals(row.asks.length, 5);
  assertEquals(row.bid, row.bids[0][0]);
  assertEquals(row.ask, row.asks[0][0]);
  assert(row.bid < row.ask);
  assert(row.bids[0][0] > row.bids[4][0], "bids best first");
  assert(row.asks[0][0] < row.asks[4][0], "asks best first");
});

Deno.test("an empty or crossed book is not recorded", () => {
  assertEquals(parseBook("X", "SPOT", TS, [{ bids: [], asks: [["1", "1"]], ts: "1" }]), null);
  assertEquals(parseBook("X", "SPOT", TS, [{ bids: [["2", "1"]], asks: [["1", "1"]], ts: "1" }]), null);
  // Control: the same book uncrossed is recorded.
  assert(parseBook("X", "SPOT", TS, [{ bids: [["1", "1"]], asks: [["2", "1"]], ts: "1" }]) !== null);
});

Deno.test("perp state joins funding, mark and index by instrument", () => {
  const [p] = parsePerps([BTC], TS,
    unwrap("/f", fx("funding_rate.json")), unwrap("/m", fx("mark.json")), unwrap("/i", fx("index.json")));
  assertEquals(p.inst_id, "BTC-USDT-SWAP");
  assert(p.mark! > 0 && p.idx! > 0);
  assert(p.funding_rate !== null);
  assertEquals(p.method, "current_period");
  // The settlement interval is read, not assumed: here 8 hours.
  assertEquals(Date.parse(p.funding_time!) - Date.parse(p.prev_funding_time!), 8 * 3600_000);
});

Deno.test("a coin missing from the bulk replies reads as unknown, not zero", () => {
  const [p] = parsePerps([BTC], TS, [], [], []);
  assertEquals(p.mark, null);
  assertEquals(p.idx, null);
  assertEquals(p.funding_rate, null);
});

Deno.test("real funding history parses every settlement", () => {
  const rows = parseFundingHistory(unwrap("/h", fx("funding_history.json")));
  assertEquals(rows.length, 3);
  assertEquals(rows[0].inst_id, "BTC-USDT-SWAP");
  assert(rows.every((r) => Number.isFinite(r.funding_rate)));
});

Deno.test("settlement history is fetched only when OKX has settled one we lack", () => {
  const perp = { inst_id: "BTC-USDT-SWAP", prev_funding_time: "2026-11-30T08:00:00.000Z" } as any;
  assertEquals(settlementsDue([perp], new Map()), ["BTC-USDT-SWAP"]);
  assertEquals(settlementsDue([perp], new Map([["BTC-USDT-SWAP", "2026-11-30T00:00:00.000Z"]])),
    ["BTC-USDT-SWAP"]);
  // Control: already recorded, nothing to fetch.
  assertEquals(settlementsDue([perp], new Map([["BTC-USDT-SWAP", "2026-11-30T08:00:00.000Z"]])), []);
});

Deno.test("trade candles carry quote volume; index candles do not", () => {
  const perp = parseCandles("BTC-USDT-SWAP", "perp", "1H", unwrap("/c", fx("candles_perp.json")));
  assertEquals(perp.length, 2);
  assert(perp[0].vol_quote! > 0);
  assertEquals(perp[0].confirmed, false, "the newest bar is still forming");
  assertEquals(perp[1].confirmed, true);
  const idx = parseCandles("BTC-USDT", "index", "1H", unwrap("/c", fx("candles_index.json")));
  assertEquals(idx[0].vol_quote, null);
  assert(idx.every((r) => r.l <= r.o && r.o <= r.h));
});

Deno.test("each coin backfills funding plus four candle series, to April 2025", () => {
  const jobs = jobsFor(BTC);
  assertEquals(jobs.map((j) => j.job), [
    "funding:BTC-USDT-SWAP",
    "candle:spot:BTC-USDT:1H",
    "candle:perp:BTC-USDT-SWAP:1H",
    "candle:index:BTC-USDT:1H",
    "candle:mark:BTC-USDT-SWAP:1H",
  ]);
  assert(jobs.every((j) => j.stop_ms === BACKFILL_FROM_MS));
});

Deno.test("pages walk backward from the cursor", () => {
  assertEquals(pageRequest("candle:index:BTC-USDT:1H", 123),
    "/api/v5/market/history-index-candles?instId=BTC-USDT&bar=1H&limit=100&after=123");
  assertEquals(pageRequest("funding:BTC-USDT-SWAP", null),
    "/api/v5/public/funding-rate-history?instId=BTC-USDT-SWAP&limit=100");
});

Deno.test("a job finishes on an empty page or once past its stop", () => {
  assertEquals(advance(null, 100), { cursor_ms: null, done: true });
  assertEquals(advance(50, 100), { cursor_ms: 50, done: true });
  assertEquals(advance(500, 100), { cursor_ms: 500, done: false });
});

Deno.test("the live top-up asks for the newest candles of every series, twice an hour", () => {
  assertEquals(recentRequest("mark", "BTC-USDT-SWAP"),
    "/api/v5/market/mark-price-candles?instId=BTC-USDT-SWAP&bar=1H&limit=3");
  assertEquals(seriesFor(BTC).map(([s]) => s), ["spot", "perp", "index", "mark"]);
  assert(topUpDue(Date.parse("2026-11-30T10:02:30Z")));
  assert(topUpDue(Date.parse("2026-11-30T10:07:00Z")));
  assert(!topUpDue(Date.parse("2026-11-30T10:03:00Z")));
});
