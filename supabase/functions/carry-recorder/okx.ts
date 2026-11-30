// Pure parsing and planning for the carry recorder. No I/O here, so every
// rule is covered by okx_test.ts against real OKX replies.

export const OKX = "https://www.okx.com";

/** Backfill reaches back to here: the start of the reconstructed history. */
export const BACKFILL_FROM_MS = Date.UTC(2025, 3, 1); // 2025-04-01

export type Coin = {
  coin: string;
  spot_id: string;
  swap_id: string;
  index_id: string;
};

export class OkxError extends Error {
  constructor(public code: string, message: string, public path: string) {
    super(message);
  }
}

/** OKX answers HTTP 200 with its own code; anything but "0" is a refusal. */
export function unwrap(path: string, raw: any): any[] {
  if (!raw || typeof raw !== "object") {
    throw new OkxError("", "OKX sent no JSON", path);
  }
  if (String(raw.code) !== "0") {
    throw new OkxError(String(raw.code), `${raw.code} ${raw.msg ?? ""}`.trim(), path);
  }
  return Array.isArray(raw.data) ? raw.data : [];
}

/** Rate-limit (50011) and busy (50013) are worth a paced retry; nothing else is. */
export function retryable(code: string): boolean {
  return code === "50011" || code === "50013";
}

/** A number OKX sent, or null when it sent nothing. Unmeasured is not zero. */
export function num(v: unknown): number | null {
  if (v === null || v === undefined || v === "") return null;
  const n = Number(v);
  return Number.isFinite(n) ? n : null;
}

export function msToIso(v: unknown): string | null {
  const n = num(v);
  return n === null ? null : new Date(n).toISOString();
}

/** The minute a run belongs to; every row of the run carries it. */
export function minuteBucket(nowMs: number): string {
  return new Date(Math.floor(nowMs / 60_000) * 60_000).toISOString();
}

export type BookRow = {
  inst_id: string;
  ts: string;
  inst_type: "SPOT" | "SWAP";
  bid: number;
  ask: number;
  bid_sz: number;
  ask_sz: number;
  bids: [number, number][];
  asks: [number, number][];
  okx_ts: string;
};

/** One /market/books reply. A book with an empty or crossed side is not
 *  recorded: a mid built from it would be a number we did not observe. */
export function parseBook(
  instId: string,
  instType: "SPOT" | "SWAP",
  ts: string,
  data: any[],
): BookRow | null {
  const b = data[0];
  if (!b) return null;
  const side = (rows: any[]): [number, number][] =>
    (rows ?? []).slice(0, 5)
      .map((r: any[]) => [num(r[0]), num(r[1])] as [number | null, number | null])
      .filter((r): r is [number, number] => r[0] !== null && r[1] !== null);
  const bids = side(b.bids);
  const asks = side(b.asks);
  if (!bids.length || !asks.length) return null;
  if (bids[0][0] >= asks[0][0]) return null;
  return {
    inst_id: instId,
    ts,
    inst_type: instType,
    bid: bids[0][0],
    ask: asks[0][0],
    bid_sz: bids[0][1],
    ask_sz: asks[0][1],
    bids,
    asks,
    okx_ts: msToIso(b.ts) ?? ts,
  };
}

export type PerpRow = {
  inst_id: string;
  ts: string;
  mark: number | null;
  idx: number | null;
  funding_rate: number | null;
  funding_time: string | null;
  prev_funding_time: string | null;
  sett_funding_rate: number | null;
  sett_state: string | null;
  premium: number | null;
  interest_rate: number | null;
  max_rate: number | null;
  min_rate: number | null;
  method: string | null;
};

/** Join the three bulk replies (funding-rate ANY, mark-price SWAP,
 *  index-tickers USDT) into one row per perp we record. */
export function parsePerps(
  coins: Coin[],
  ts: string,
  funding: any[],
  marks: any[],
  indices: any[],
): PerpRow[] {
  const byId = (rows: any[]) => new Map(rows.map((r) => [r.instId, r]));
  const f = byId(funding);
  const m = byId(marks);
  const ix = byId(indices);
  return coins.map((c) => {
    const fr = f.get(c.swap_id) ?? {};
    return {
      inst_id: c.swap_id,
      ts,
      mark: num(m.get(c.swap_id)?.markPx),
      idx: num(ix.get(c.index_id)?.idxPx),
      funding_rate: num(fr.fundingRate),
      funding_time: msToIso(fr.fundingTime),
      prev_funding_time: msToIso(fr.prevFundingTime),
      sett_funding_rate: num(fr.settFundingRate),
      sett_state: fr.settState ?? null,
      premium: num(fr.premium),
      interest_rate: num(fr.interestRate),
      max_rate: num(fr.maxFundingRate),
      min_rate: num(fr.minFundingRate),
      method: fr.method ?? null,
    };
  });
}

export type FundingRow = {
  inst_id: string;
  funding_time: string;
  funding_rate: number;
  realized_rate: number | null;
  method: string | null;
  formula_type: string | null;
};

export function parseFundingHistory(data: any[]): FundingRow[] {
  const out: FundingRow[] = [];
  for (const r of data) {
    const t = msToIso(r.fundingTime);
    const rate = num(r.fundingRate);
    if (!t || rate === null) continue;
    out.push({
      inst_id: r.instId,
      funding_time: t,
      funding_rate: rate,
      realized_rate: num(r.realizedRate),
      method: r.method ?? null,
      formula_type: r.formulaType ?? null,
    });
  }
  return out;
}

/** Perps whose latest settlement (prevFundingTime, from this minute's
 *  funding-rate reply) is not yet in our funding table. */
export function settlementsDue(
  perps: PerpRow[],
  lastRecorded: Map<string, string>,
): string[] {
  return perps
    .filter((p) => p.prev_funding_time !== null)
    .filter((p) => {
      const have = lastRecorded.get(p.inst_id);
      return !have || Date.parse(have) < Date.parse(p.prev_funding_time!);
    })
    .map((p) => p.inst_id);
}

export type Series = "spot" | "perp" | "index" | "mark";

export type CandleRow = {
  inst_id: string;
  series: Series;
  bar: string;
  ts: string;
  o: number;
  h: number;
  l: number;
  c: number;
  vol_quote: number | null;
  confirmed: boolean;
};

/** Trade candles are [ts,o,h,l,c,vol,volCcy,volCcyQuote,confirm];
 *  index and mark candles are [ts,o,h,l,c,confirm]. */
export function parseCandles(
  instId: string,
  series: Series,
  bar: string,
  data: any[],
): CandleRow[] {
  const traded = series === "spot" || series === "perp";
  const out: CandleRow[] = [];
  for (const r of data) {
    const [t, o, h, l, c] = [num(r[0]), num(r[1]), num(r[2]), num(r[3]), num(r[4])];
    if (t === null || o === null || h === null || l === null || c === null) continue;
    out.push({
      inst_id: instId,
      series,
      bar,
      ts: new Date(t).toISOString(),
      o, h, l, c,
      vol_quote: traded ? num(r[7]) : null,
      confirmed: String(traded ? r[8] : r[5]) === "1",
    });
  }
  return out;
}

export type Job = { job: string; stop_ms: number };

/** The backfill jobs for one coin: funding history (OKX keeps ~3 months)
 *  and four hourly candle series back to BACKFILL_FROM_MS. */
export function jobsFor(c: Coin): Job[] {
  return [
    { job: `funding:${c.swap_id}`, stop_ms: BACKFILL_FROM_MS },
    { job: `candle:spot:${c.spot_id}:1H`, stop_ms: BACKFILL_FROM_MS },
    { job: `candle:perp:${c.swap_id}:1H`, stop_ms: BACKFILL_FROM_MS },
    { job: `candle:index:${c.index_id}:1H`, stop_ms: BACKFILL_FROM_MS },
    { job: `candle:mark:${c.swap_id}:1H`, stop_ms: BACKFILL_FROM_MS },
  ];
}

const CANDLE_PATH: Record<Series, string> = {
  spot: "/api/v5/market/history-candles",
  perp: "/api/v5/market/history-candles",
  index: "/api/v5/market/history-index-candles",
  mark: "/api/v5/market/history-mark-price-candles",
};

/** The request for the next (older) page of a job. `after` = return rows
 *  older than this timestamp. */
export function pageRequest(job: string, cursorMs: number | null): string {
  const parts = job.split(":");
  const after = cursorMs === null ? "" : `&after=${cursorMs}`;
  if (parts[0] === "funding") {
    return `/api/v5/public/funding-rate-history?instId=${parts[1]}&limit=100${after}`;
  }
  const [, series, instId, bar] = parts;
  return `${CANDLE_PATH[series as Series]}?instId=${instId}&bar=${bar}&limit=100${after}`;
}

const RECENT_PATH: Record<Series, string> = {
  spot: "/api/v5/market/candles",
  perp: "/api/v5/market/candles",
  index: "/api/v5/market/index-candles",
  mark: "/api/v5/market/mark-price-candles",
};

/** The newest few hourly candles of one series (the live top-up). */
export function recentRequest(series: Series, instId: string, bar = "1H", limit = 3): string {
  return `${RECENT_PATH[series]}?instId=${instId}&bar=${bar}&limit=${limit}`;
}

/** The four series to keep current for one coin. */
export function seriesFor(c: Coin): [Series, string][] {
  return [["spot", c.spot_id], ["perp", c.swap_id], ["index", c.index_id], ["mark", c.swap_id]];
}

/** Top up the hourly candles at these minutes past each hour. */
export function topUpDue(nowMs: number): boolean {
  const m = new Date(nowMs).getUTCMinutes();
  return m === 2 || m === 7;
}

/** Where a job stands after one page: the new cursor (oldest ts on the
 *  page) and whether it is finished (empty page, or past stop_ms). */
export function advance(
  oldestMsOnPage: number | null,
  stopMs: number,
): { cursor_ms: number | null; done: boolean } {
  if (oldestMsOnPage === null) return { cursor_ms: null, done: true };
  return { cursor_ms: oldestMsOnPage, done: oldestMsOnPage <= stopMs };
}

/** Run a list of tasks with at most `limit` in flight. */
export async function pool<T, R>(
  items: T[],
  limit: number,
  fn: (t: T) => Promise<R>,
): Promise<R[]> {
  const out: R[] = new Array(items.length);
  let next = 0;
  const workers = Array.from({ length: Math.min(limit, items.length) }, async () => {
    while (next < items.length) {
      const i = next++;
      out[i] = await fn(items[i]);
    }
  });
  await Promise.all(workers);
  return out;
}
