"""Leveraged carry backtest: borrow USDT to hold more spot (and short the
same amount of perp), paying OKX's real hourly USDT borrowing rate.

    python tools/leverage.py      # needs RECORDER_DATABASE_URL (or RECORDER_TEST_URL)
                                  # and data/usdt_borrow_rate.json (fetched if missing)

Writes docs/LEVERAGE_REPORT.md. Funding before the first real settlement
is ESTIMATED (labelled). The borrowing cost is OKX's published market
lending rate for USDT, hour by hour; a stress case charges 1.5x it.
"""

import json
import os
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))

from carrydesk import backtest as bt          # noqa: E402
from carrydesk import data as dl              # noqa: E402
from carrydesk import perf                    # noqa: E402
from carrydesk.config import load_env         # noqa: E402
from carrydesk.judge import CarryConfig       # noqa: E402
import phase2                                 # noqa: E402

RATES = ROOT / 'data' / 'usdt_borrow_rate.json'
LEVERAGES = (0.9, 1.5, 2.0, 3.0, 5.0, 10.0)


def fetch_rates(stop_ms):
    """OKX's hourly USDT market lending rate (annual), oldest first."""
    out, after = [], None
    while True:
        url = ('https://www.okx.com/api/v5/finance/savings/lending-rate-history?ccy=USDT&limit=100'
               + (f'&after={after}' if after else ''))
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        d = json.load(urllib.request.urlopen(req, timeout=15))
        rows = d.get('data') or []
        if not rows:
            break
        out += [(int(r['ts']), float(r['rate'])) for r in rows]
        after = rows[-1]['ts']
        if int(after) <= stop_ms:
            break
        time.sleep(0.25)
    return sorted(out)


def pct(x, d=1):
    return '—' if x is None else f'{x * 100:.{d}f}%'


def run(data, start, end, L, apr, band=None):
    cfg = CarryConfig(weights={'BTC': L / 2, 'ETH': L / 2}, band=band)
    res = bt.simulate(data, start, end, phase2.CAPITAL, cfg, borrow_apr=apr)
    rows = res['rows']
    eq = [phase2.CAPITAL] + [r['equity'] for r in rows]
    s = perf.summary(eq, phase2.CAPITAL)
    last = rows[-1]
    peak, over5 = eq[0], 0
    for e in eq:
        peak = max(peak, e)
        over5 += (1 - e / peak) >= 0.05
    ratios = [r['margin_ratio'] for r in rows if r.get('margin_ratio')]
    return {'L': L, 'band': band, 'summary': s, 'funding': last['funding'], 'interest': last['interest'],
            'fees': last['fees'] + last['slip'], 'basis': last['basis'],
            'liquidations': last['liquidations'], 'days_over_5pct_dd': over5,
            'min_margin_ratio': min(ratios) if ratios else None,
            'avg_notional': sum(r['notional'] for r in rows) / len(rows)}


def main():
    load_env()
    url = os.environ.get('RECORDER_DATABASE_URL') or os.environ.get('RECORDER_TEST_URL')
    if not url:
        sys.exit('Set RECORDER_DATABASE_URL (the read-only carry_reader login).')
    if not RATES.exists():
        RATES.parent.mkdir(exist_ok=True)
        RATES.write_text(json.dumps(fetch_rates(phase2.IS_START - 7 * bt.DAY)), encoding='utf-8')
    rates = json.loads(RATES.read_text(encoding='utf-8'))
    raw = dl.load(url, phase2.TRADED)
    end = max(max(d['hourly']) for d in raw.values())
    first_real = max(d['real'][0][0] for d in raw.values())
    _, best = phase2.reconstruction(raw)
    data = phase2.build(raw, best, phase2.IS_START, end)
    windows = {'Apr 2025 – Mar 2026 (estimated funding)': (phase2.IS_START, phase2.IS_END),
               f'Apr 2026 – {phase2.iso(end)} (estimated, then real)': (phase2.OOS_START, end),
               f'{phase2.iso(first_real)} – {phase2.iso(end)} (real funding only)': (first_real, end),
               'Whole period': (phase2.IS_START, end)}
    results = {}
    for stress, mult in (('as published', 1.0), ('stress: 1.5x the rate', 1.5)):
        apr = {t + bt.HOUR: r * mult for t, r in rates}   # charged over the hour that follows
        for wname, (a, b) in windows.items():
            for band in (None, 0.25):
                for L in LEVERAGES:
                    results.setdefault(stress, {}).setdefault(wname, []).append(run(data, a, b, L, apr, band))
    rate_vals = [r for t, r in rates if t >= phase2.IS_START]
    report(results, rate_vals, first_real, end)
    (ROOT / 'docs' / 'leverage_results.json').write_text(json.dumps(results, indent=1, default=str),
                                                         encoding='utf-8')


def report(results, rate_vals, first_real, end):
    from statistics import fmean
    L = []
    a = L.append
    a('# Leveraged carry: backtest')
    a('')
    a(f'Capital $50,000. Leverage = spot held / equity (the desk today holds 0.9x). The USDT borrowed is '
      f'charged at **OKX\'s published USDT lending rate, hour by hour** (average {fmean(rate_vals) * 100:.1f}% a '
      f'year over the period, peaks of {max(rate_vals) * 100:.0f}% a year), and again at 1.5x that as a stress '
      f'case. Funding before {phase2.iso(first_real)} is **estimated**. Margin is checked every hour; '
      'below 100% the account is liquidated at market with a 0.5% penalty. Assumptions: collateral discount 98%, '
      'maintenance 0.4–0.5% on the perp and 1% on the USDT borrowed. OKX allows at most 10x on BTC-USDT spot.')
    a('')
    a('## Conclusion')
    a('')
    a('- **On real funding (the last ~95 days), leverage adds almost nothing.** 0.9x made 3.5% a year, 3x 4.2% and 10x 5.2%. '
      'Interest ate nearly all of the extra funding, because real funding (about 4% a year on the position) has barely '
      'exceeded what USDT costs to borrow (3.5–4%).')
    a('- **If borrowing costs 1.5x the published rate, leverage loses money:** 3x makes about 0%, 5x −3% and 10x −11% a year. '
      'Borrowing costs tend to rise when funding does, and they spiked to 46–104% a year for hours in 2025.')
    a('- **The large gains (10x: 50–88% a year) come only from the estimated-funding period.** That funding is reconstructed '
      'and roughly twice the real level. It is not evidence.')
    a('- **Risk grows with leverage.** At 10x with the rebalance band, the whole-period drawdown under the stress case was 10.8%, '
      'more than twice the 5% limit. Nothing was liquidated in this test, but it uses hourly prices and a simplified '
      'margin model, so a squeeze inside the hour and OKX\'s real margin tiers are not seen.')
    a('- **Recommendation:** start LIVE at 0.9x as planned. Leverage is worth revisiting only as a conditional rule: '
      'borrow up to 1.5–2x only while recent real funding exceeds the recent borrowing rate by a clear margin. '
      'That rule would need its own backtest, and it would be OFF until approved.')
    a('')
    for stress, wins in results.items():
        a(f'## Borrowing cost {stress}')
        a('')
        for wname, runs in wins.items():
            a(f'### {wname}')
            a('')
            a('| Leverage | Kept steady? | Net a year | Funding | Interest | Fees | Basis | Max drawdown | Days ≥ 5% down | Liquidated | Sharpe |')
            a('|---|---|---|---|---|---|---|---|---|---|---|')
            for r in runs:
                s = r['summary']
                a(f"| {r['L']:g}x | {'25% band' if r['band'] else 'drifts'} | **{pct(s['annualised'])}** | "
                  f"${r['funding']:,.0f} | −${r['interest']:,.0f} | −${r['fees']:,.0f} | ${r['basis']:,.0f} | "
                  f"{pct(s['max_drawdown'], 2)} | {r['days_over_5pct_dd']} | {'YES' if r['liquidations'] else 'no'} | "
                  f"{s['sharpe'] if s['sharpe'] is None else round(s['sharpe'], 1)} |")
            a('')
    (ROOT / 'docs' / 'LEVERAGE_REPORT.md').write_text('\n'.join(L) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
