"""Read the recorder's history for the backtest (read-only)."""

from datetime import datetime, timezone

HOUR_MS = 3_600_000


def _ms(ts):
    return int(ts.replace(tzinfo=ts.tzinfo or timezone.utc).timestamp() * 1000)


def load(url, coins=None, since_ms=None):
    """{coin: {'hourly': {close_ms: {'spot','perp','index','mark'}},
               'real': [(settle_ms, rate)], 'swap_id', 'traded'}}.
    Candles are keyed by their CLOSE time (open + 1 hour), the moment the
    price is known."""
    import psycopg
    out = {}
    with psycopg.connect(url, connect_timeout=10) as conn, conn.cursor() as cur:
        cur.execute('select coin, spot_id, swap_id, index_id, traded from recorder.universe')
        uni = {r[0]: r for r in cur.fetchall() if coins is None or r[0] in coins}
        for coin, spot_id, swap_id, index_id, traded in uni.values():
            hourly = {}
            series = (('spot', spot_id), ('perp', swap_id), ('index', index_id), ('mark', swap_id))
            for name, inst in series:
                cur.execute("""select ts, c from recorder.candle
                               where inst_id = %s and series = %s and bar = '1H'
                               and confirmed and ts >= to_timestamp(%s / 1000.0)
                               order by ts""", (inst, name, since_ms or 0))
                for ts, c in cur.fetchall():
                    hourly.setdefault(_ms(ts) + HOUR_MS, {})[name] = float(c)
            cur.execute("""select funding_time, funding_rate from recorder.funding
                           where inst_id = %s order by funding_time""", (swap_id,))
            real = [(_ms(t), float(r)) for t, r in cur.fetchall()]
            out[coin] = {'hourly': hourly, 'real': real, 'swap_id': swap_id,
                         'traded': traded}
    return out


def walk(levels, notional, mid):
    """Cost in bp of taking `notional` through the given levels (best
    first, [[px, sz], ...]) against the mid. None if the five levels do
    not hold the size: unmeasured, not zero."""
    left, cost = notional, 0.0
    for px, sz in levels:
        take = min(left, px * sz)
        cost += take * abs(px / mid - 1)
        left -= take
        if left <= 1e-9:
            return cost / notional * 1e4
    return None


#: Perp book sizes are in contracts; one contract is this much coin.
CT_VAL = {'BTC': 0.01, 'ETH': 0.1}


def book_costs(url, coins, notional=22_500):
    """From the recorded top-5 books, per coin and leg: the median
    half-spread, and the median cost of taking `notional` the way an
    entry would (buying spot at the asks, selling perp into the bids),
    both in bp against the mid, and how many minutes stand behind each.
    The sample starts on the recorder's first day, so it is small; the
    report says how small."""
    import psycopg
    from statistics import median
    out = {}
    with psycopg.connect(url, connect_timeout=10) as conn, conn.cursor() as cur:
        for coin in coins:
            cur.execute("""select b.inst_type, b.bid, b.ask, b.bids, b.asks, b.ts
                   from recorder.book b join recorder.universe u
                     on b.inst_id in (u.spot_id, u.swap_id)
                   where u.coin = %s order by b.ts""", (coin,))
            rows = {}
            for kind, bid, ask, bids, asks, ts in cur.fetchall():
                bid, ask = float(bid), float(ask)
                mid = (bid + ask) / 2
                unit = 1.0 if kind == 'SPOT' else CT_VAL.get(coin, 1.0)
                side = asks if kind == 'SPOT' else bids
                levels = [(float(p), float(q) * unit) for p, q in side]
                rows.setdefault(kind, []).append(
                    ((ask - bid) / mid / 2 * 1e4, walk(levels, notional, mid), ts))
            for kind, rs in rows.items():
                takes = [r[1] for r in rs if r[1] is not None]
                out[(coin, kind)] = {
                    'half_spread_bp': median(r[0] for r in rs),
                    'take_cost_bp': median(takes) if takes else None,
                    'too_thin': len(rs) - len(takes),
                    'minutes': len(rs), 'from': str(rs[0][2]), 'to': str(rs[-1][2]),
                }
    return out


def utc_ms(y, m, d):
    return int(datetime(y, m, d, tzinfo=timezone.utc).timestamp() * 1000)


def load_rest(store, since_ms):
    """The paper book's history through the recorder API: hourly spot,
    perp, index and mark closes (keyed by CLOSE time) and real
    settlements, for the traded coins."""
    h = store.rpc('carry_history', {'since_ms': int(since_ms)}, timeout=60)
    out = {}
    for coin, series, open_ms, close in h.get('candles') or []:
        d = out.setdefault(coin, {'hourly': {}, 'real': []})
        d['hourly'].setdefault(int(open_ms) + HOUR_MS, {})[series] = float(close)
    for coin, t, rate in h.get('funding') or []:
        out.setdefault(coin, {'hourly': {}, 'real': []})['real'].append((int(t), float(rate)))
    for d in out.values():
        d['real'].sort()
    return out
