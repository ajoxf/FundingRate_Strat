"""Phase 3, paper mode: the backtest engine run forward on live data.

Paper P&L is backtest.simulate() from PAPER_START to the last hourly
close the recorder holds, on REAL funding only, with the same judge()
that LIVE will use. So paper can never disagree with the backtest about
what the rules would have done, and a desk that was switched off for a
day replays the gap to exactly the same result.
"""

from datetime import datetime, timezone

from . import backtest as bt
from . import perf
from .judge import CarryConfig, TrendConfig

TRADED = ('BTC', 'ETH')


def paper_data(raw, start_ms):
    """Hourly prices and REAL settlements only, from the paper start."""
    out = {}
    for coin in TRADED:
        d = raw[coin]
        out[coin] = {
            'hourly': {t: v for t, v in d['hourly'].items() if t >= start_ms},
            'funding': [(t, r, 'real') for t, r in d['real'] if t >= start_ms],
        }
    return out


def run(raw, start_ms, capital, carry_cfg=CarryConfig(), trend_cfg=TrendConfig(),
        costs=bt.STANDARD, history_days=90):
    """Paper book from start_ms. The trend sleeve needs its look-back of
    daily closes before the start, so its prices begin history_days
    earlier, while trading and P&L begin at start_ms."""
    data = paper_data(raw, start_ms - history_days * bt.DAY)
    for coin in TRADED:          # no funding paid before the paper start
        data[coin]['funding'] = [f for f in data[coin]['funding'] if f[0] >= start_ms]
    end = max(max(d['hourly']) for d in data.values())
    res = bt.simulate(data, start_ms, end, capital, carry_cfg, trend_cfg, costs,
                      warmup_ms=start_ms - history_days * bt.DAY)
    rows = res['rows']
    daily = []
    # Day one is measured from the opening capital, so the entry fees show.
    prev = {'funding': 0.0, 'basis': 0.0, 'fees': 0.0, 'trend': 0.0}
    for r in rows:
        cur = {
            'day': datetime.fromtimestamp(r['t'] / 1000, timezone.utc).strftime('%Y-%m-%d'),
            'equity': r['equity'],
            'funding': r.get('funding', 0.0), 'basis': r.get('basis', 0.0),
            'fees': r.get('fees', 0.0) + r.get('slip', 0.0),
            'trend': r.get('trend_equity', 0.0) - (capital * trend_cfg.size / 3 if trend_cfg else 0),
        }
        daily.append({'day': cur['day'], 'equity': cur['equity'],
                      **{k: cur[k] - prev[k] for k in ('funding', 'basis', 'fees', 'trend')}})
        prev = cur
    eq = [capital] + [r['equity'] for r in rows]
    return {
        'start': datetime.fromtimestamp(start_ms / 1000, timezone.utc).strftime('%Y-%m-%d'),
        'through': datetime.fromtimestamp(end / 1000, timezone.utc).isoformat(),
        'days': daily,
        'summary': perf.summary(eq, capital) if len(eq) > 2 else None,
        'trades': (res['carry'].trades if res['carry'] else []) +
                  (res['trend'].trades if res['trend'] else []),
        'estimate_used': False,           # paper uses real settlements only
    }
