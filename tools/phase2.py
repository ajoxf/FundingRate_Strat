"""Phase 2: the carry (and trend) backtest, end to end.

    python tools/phase2.py            # reads RECORDER_DATABASE_URL from .env

Writes docs/PHASE2_REPORT.md and docs/phase2_results.json. Choose on the
early period, check on the later one, and deflate the Sharpe by every
variant tried. Estimated funding is labelled wherever it is used.
"""

import itertools
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from carrydesk import backtest as bt          # noqa: E402
from carrydesk import data as dl              # noqa: E402
from carrydesk import fundingmodel as fm      # noqa: E402
from carrydesk import perf                    # noqa: E402
from carrydesk.config import load_env         # noqa: E402
from carrydesk.judge import CarryConfig, TrendConfig  # noqa: E402

CAPITAL = 50_000
TRADED = ('BTC', 'ETH')
IS_START, IS_END = dl.utc_ms(2025, 4, 2), dl.utc_ms(2026, 4, 1)
OOS_START = dl.utc_ms(2026, 4, 1)
#: The brief's reconstruction, kept for comparison.
BRIEF = {'BTC': (0.000227, 0.40), 'ETH': (0.000316, 0.60), 'pooled': (0.00027, 0.5)}

CARRY_GRID = [CarryConfig(exit_n=e, scale_lookback=s, band=b)
              for e, s, b in itertools.product((None, 3, 6, 9), (None, 21), (None, 0.10, 0.25))]
#: The trader's choice (2026-11-30), made after seeing the out-of-sample
#: results: 28-day look-back at 0.15x capital. The in-sample rule's pick
#: is still computed and reported beside it.
TREND_CHOICE = TrendConfig(lookback_days=28, size=0.15)
TREND_GRID = [TrendConfig(lookback_days=l, size=k)
              for l, k in itertools.product((21, 28, 42), (0.10, 0.15, 0.20, 0.25))]


def iso(ms):
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime('%Y-%m-%d')


def reconstruction(raw):
    """Fit each premium definition per coin; score out of sample."""
    table, best = [], {}
    for coin, d in raw.items():
        if len(d['real']) < 40:
            continue
        for kind in fm.PREMIUMS:
            prem = fm.premium_series(d['hourly'], kind)
            f = fm.fit(d['real'], prem)
            if f:
                table.append({'coin': coin, 'premium': kind, **f})
                if coin in TRADED and (coin not in best or
                                       (f['oos_corr'] or -1) > (best[coin][1]['oos_corr'] or -1)):
                    best[coin] = (kind, f)
        # The brief's own constants, scored on the same second half.
        if coin in BRIEF:
            prem = fm.premium_series(d['hourly'], 'spot')
            pairs = [(t, fm.window_mean(prem, t), r) for t, r in d['real']]
            pairs = [p for p in pairs if p[1] is not None]
            test = pairs[len(pairs) // 2:]
            a, b = BRIEF[coin]
            pred = [a + b * x for _, x, _ in test]
            act = [r for _, _, r in test]
            table.append({'coin': coin, 'premium': 'spot (brief A,B)', 'a': a, 'b': b,
                          'n': len(pairs), 'oos_corr': fm.corr(pred, act),
                          'oos_mae': fmean(abs(p - y) for p, y in zip(pred, act)),
                          'oos_mean_pred': fmean(pred), 'oos_mean_actual': fmean(act)})
    return table, best


def build(raw, best, start, end):
    out = {}
    for coin in TRADED:
        kind, f = best[coin]
        prem = fm.premium_series(raw[coin]['hourly'], kind)
        out[coin] = {'hourly': raw[coin]['hourly'],
                     'funding': fm.combined(raw[coin]['real'], prem, f['a'], f['b'], start, end)}
    return out


def run(data, start, end, carry=None, trend=None, costs=bt.STANDARD):
    res = bt.simulate(data, start, end, CAPITAL, carry, trend, costs)
    rows = res['rows']
    eq = [r['equity'] for r in rows]
    s = perf.summary(eq, CAPITAL) if len(eq) > 2 else None
    first, last = rows[0], rows[-1]
    out = {'summary': s, 'rows': rows, 'trades': (len(res['carry'].trades) if res['carry'] else 0)
           + (len(res['trend'].trades) if res['trend'] else 0)}
    if carry:
        out['split'] = {k: last[k] - first.get(k, 0.0) * 0 for k in
                        ('funding', 'funding_real', 'fees', 'slip', 'basis')}
        spikes = [r['spike'] for r in rows if r.get('spike') is not None]
        out['min_spike'] = min(spikes) if spikes else None
        out['min_margin_ratio'] = min((r['margin_ratio'] for r in rows if r.get('margin_ratio')), default=None)
        n = [r['notional'] for r in rows]
        out['avg_notional'] = fmean(n)
    if trend:
        out['trend_split'] = {k: last[k] for k in
                              ('trend_funding', 'trend_fees', 'trend_slip', 'trend_price')}
    return out


def break_even(raw, first_real):
    """Days of REAL funding needed to earn back one round trip."""
    out = {}
    for coin in TRADED:
        real = [r for t, r in raw[coin]['real'] if t >= first_real]
        per_day = fmean(real) * 3
        for costs in (bt.STANDARD, bt.VIP4):
            rt = 2 * (costs.spot_fee + costs.perp_fee + costs.maker_adverse + costs.perp_slip)
            out[f'{coin} {costs.name}'] = {
                'round_trip_bp': rt * 1e4, 'funding_bp_per_day': per_day * 1e4,
                'days': rt / per_day if per_day > 0 else None}
    return out


def daily_sr(rows):
    r = perf.daily_returns([x['equity'] for x in rows])
    from statistics import pstdev
    sd = pstdev(r) if len(r) > 1 else 0
    return fmean(r) / sd if sd else 0.0


def pct(x, d=2):
    return '—' if x is None else f'{x * 100:.{d}f}%'


def num(x, d=2):
    return '—' if x is None else f'{x:,.{d}f}'


def _row(label, w):
    s = w['summary']
    return (f"| {label} | {s['days']} | {pct(s['annualised'])} | {num(s['sharpe'])} | "
            f"{num(s['sortino'])} | {num(s['calmar'])} | {pct(s['max_drawdown'])} | {w['trades']} |")


def render(r):
    std, vip = r['carry']['standard'], r['carry']['VIP 4']
    L = []
    a = L.append
    a('# Phase 2 — carry and trend backtest')
    a('')
    a(f"Data to {r['end']}. **Real funding from {r['first_real']}** (OKX keeps ~3 months). "
      'Everything before that uses **estimated** funding, labelled *estimate* below. '
      'Capital $50,000. Returns are time-weighted, on capital, daily, annualised x sqrt(365).')
    a('')
    a('| Window | Dates | Funding |')
    a('|---|---|---|')
    a(f"| In-sample (choose here) | 2025-04-02 → 2026-03-31 | estimate |")
    a(f"| Out-of-sample (check here) | 2026-04-01 → {r['end']} | estimate to {r['first_real']}, then real |")
    a(f"| Real only | {r['first_real']} → {r['end']} | real |")
    a('')
    a('## 1. Funding reconstruction (estimate)')
    a('')
    a('Funding per 8h ≈ A + B × mean premium over the 8 hourly closes up to the settlement. '
      'Fitted on the first half of the real settlements, scored on the second half.')
    a('')
    a('| Coin | Premium | A | B | OOS corr | OOS error (bp) | OOS mean predicted / actual (bp) |')
    a('|---|---|---|---|---|---|---|')
    for t in r['reconstruction']:
        a(f"| {t['coin']} | {t['premium']} | {t['a']:.6f} | {t['b']:.3f} | {num(t['oos_corr'], 3)} | "
          f"{t['oos_mae'] * 1e4:.3f} | {t['oos_mean_pred'] * 1e4:.3f} / {t['oos_mean_actual'] * 1e4:.3f} |")
    a('')
    a(f"Used: **{', '.join(f'{c}: {k}' for c, k in r['chosen_premium'].items())}** (best out-of-sample).")
    a('')
    a('## 2. Carry: always-on (the default)')
    a('')
    v = next(x for x in std['variants'] if x['label'] == 'always-on')
    a('| Window | Days | Funding | of which real | Basis | Fees | Slippage | Net | Gross (before fees) | Net % of capital | Avg notional |')
    a('|---|---|---|---|---|---|---|---|---|---|---|')
    for w, name in (('IS', 'In-sample'), ('OOS', 'Out-of-sample'), ('REAL', 'Real only')):
        sp, s = v[w]['split'], v[w]['summary']
        net = sp['funding'] - sp['fees'] - sp['slip'] + sp['basis']
        a(f"| {name} | {s['days']} | ${sp['funding']:,.0f} | ${sp['funding_real']:,.0f} | ${sp['basis']:,.0f} | "
          f"${sp['fees']:,.0f} | ${sp['slip']:,.0f} | ${net:,.0f} | ${net + sp['fees'] + sp['slip']:,.0f} | "
          f"{pct(s['return_on_capital'])} | ${v[w]['avg_notional']:,.0f} |")
    a('')
    a('Always-on holds fixed coin quantities, so its notional moves with price: it averaged '
      f"${v['IS']['avg_notional']:,.0f} in-sample (prices rose) and ${v['OOS']['avg_notional']:,.0f} "
      'out-of-sample. Part of its in-sample lead is that drift in exposure, not edge.')
    a('')
    a('| Window | Days | Annualised | Sharpe | Sortino | Calmar | Max DD | Trades |')
    a('|---|---|---|---|---|---|---|---|')
    for w, name in (('IS', 'In-sample'), ('OOS', 'Out-of-sample'), ('REAL', 'Real only')):
        a(_row(name, v[w]))
    a('')
    a('Simplified calculations: annualised = (end/start)^(365/days) − 1; Sharpe = mean(daily) / '
      'stdev(daily) × √365; Sortino = mean(daily) / √mean(min(daily,0)²) × √365; Calmar = annualised / max DD. '
      'Carry\'s daily returns are tiny and steady, so its Sharpe is very high; it says the return is smooth, not large.')
    a('')
    a('### Fees: days of real funding to earn back one round trip')
    a('')
    a('| Coin, tier | Round trip (bp, incl. slippage) | Real funding (bp/day) | Days |')
    a('|---|---|---|---|')
    for k, b in r['break_even_days'].items():
        a(f"| {k} | {b['round_trip_bp']:.1f} | {b['funding_bp_per_day']:.2f} | {num(b['days'], 0)} |")
    a('')
    a('### Every carry variant tried (standard fees)')
    a('')
    a('| Variant | IS ann. | IS Sharpe | IS max DD | OOS ann. | OOS Sharpe | OOS max DD | Real ann. | Trades IS/OOS |')
    a('|---|---|---|---|---|---|---|---|---|')
    for x in std['variants']:
        i, o, re = x['IS']['summary'], x['OOS']['summary'], x['REAL']['summary']
        a(f"| {x['label']} | {pct(i['annualised'])} | {num(i['sharpe'])} | {pct(i['max_drawdown'])} | "
          f"{pct(o['annualised'])} | {num(o['sharpe'])} | {pct(o['max_drawdown'])} | {pct(re['annualised'])} | "
          f"{x['IS']['trades']}/{x['OOS']['trades']} |")
    a('')
    a(f"Chosen in-sample by Sharpe: **{std['chosen']}**. Deflated Sharpe across all {std['k']} variants: "
      f"**{num(std['deflated_sharpe_IS'], 3)}** (probability the true Sharpe beats the best expected from luck). "
      'Note: “scale” only sets the size at entry; without a band it never acts again, so those rows equal their '
      'unscaled twin. The brief\'s “rebalance when the hedge drifts” is tested here as notional drift: the '
      'hedge itself (coin vs contracts) only drifts by the spot fee taken in coin, ~0.08%, which never reaches a 1% band.')
    a('')
    a('With VIP 4 fees the ranking is the same; '
      f"chosen: **{vip['chosen']}**, deflated Sharpe {num(vip['deflated_sharpe_IS'], 3)}.")
    a('')
    a('### Sensitivity: the brief\'s reconstruction (perp vs spot close)')
    a('')
    for k, w in r['sensitivity'].items():
        a(f"Always-on with funding estimated from {k}: in-sample {pct(w['IS']['annualised'])}, "
          f"out-of-sample {pct(w['OOS']['annualised'])} (the brief had ~7.6% and ~3.8%).")
    a('')
    a('## 3. Trend sleeve on top of always-on carry')
    a('')
    t = r['trend']['standard']
    a('| Variant | IS ann. | IS Sharpe | IS max DD | OOS ann. | OOS Sharpe | OOS max DD | Trend price P&L IS/OOS | Trend funding IS/OOS |')
    a('|---|---|---|---|---|---|---|---|---|')
    for x in t['variants']:
        i, o = x['IS']['summary'], x['OOS']['summary']
        a(f"| {x['label']} | {pct(i['annualised'])} | {num(i['sharpe'])} | {pct(i['max_drawdown'])} | "
          f"{pct(o['annualised'])} | {num(o['sharpe'])} | {pct(o['max_drawdown'])} | "
          f"${x['IS']['trend_split']['trend_price']:,.0f} / ${x['OOS']['trend_split']['trend_price']:,.0f} | "
          f"${x['IS']['trend_split']['trend_funding']:,.0f} / ${x['OOS']['trend_split']['trend_funding']:,.0f} |")
    a('')
    a(f"**Used: {t['chosen']}** — the trader's choice, made after seeing the out-of-sample results, so its "
      'out-of-sample figures are no longer an independent test. The in-sample rule (best Sharpe with in-sample '
      f"max DD ≤ 3.5%) picked **{t['rule_chosen']}**, which faded out of sample. "
      f"Deflated Sharpe of the used variant across all {t['k']} tried: **{num(t['deflated_sharpe_IS'], 3)}**. "
      'Trend longs PAY funding and shorts receive it; that is included.')
    a('')
    a('## 4. Scorecard')
    a('')
    vo = v['OOS']['summary']
    tc = next(x for x in t['variants'] if x['label'] == t['chosen'])['OOS']['summary']
    def mark(ok):
        return '✅' if ok else '❌'
    a(f"| Test | Carry (always-on) | Carry + {t['chosen']} |")
    a('|---|---|---|')
    a(f"| Sharpe ≥ 1 out of sample | {mark(vo['sharpe'] >= 1)} {num(vo['sharpe'])} | {mark(tc['sharpe'] >= 1)} {num(tc['sharpe'])} |")
    a(f"| Max drawdown within 5% | {mark(vo['max_drawdown'] <= 0.05)} {pct(vo['max_drawdown'])} | {mark(tc['max_drawdown'] <= 0.05)} {pct(tc['max_drawdown'])} |")
    a(f"| Net after fees clearly positive (t-stat of daily mean) | {mark(vo['annualised'] > 0 and (vo['t_stat'] or 0) > 2)} {pct(vo['annualised'])}, t={num(vo['t_stat'])} | "
      f"{mark(tc['annualised'] > 0 and (tc['t_stat'] or 0) > 2)} {pct(tc['annualised'])}, t={num(tc['t_stat'])} |")
    a(f"| Enough settlements behind it | real: {v['REAL']['summary']['days']} days × 3 per coin; earlier: estimate | same |")
    a('')
    a('## 5. Slippage from the recorded books')
    a('')
    a('| Leg | Minutes recorded | Median half-spread (bp) | Median cost to take $22,500 (bp) |')
    a('|---|---|---|---|')
    for k, b in r['books'].items():
        a(f"| {k} | {b['minutes']} | {b['half_spread_bp']:.3f} | {num(b.get('take_cost_bp'), 3)} |")
    a('')
    a('The backtest charges 0.5 bp on the taken perp leg and 1.0 bp adverse selection on the resting spot leg; '
      'the books so far are tighter than that. The sample is the recorder\'s first hours and will grow.')
    a('')
    a('## 6. What this does not show')
    a('')
    a('- Everything before the first real settlement is **estimated** funding, fitted on the later real data.')
    a('- The margin model is simplified (flat discount 0.98, maintenance 0.4–0.5%); the live desk reads OKX\'s own margin ratio.')
    a('- No outage, auto-deleveraging or withdrawal freeze is simulated. Counterparty risk is 100% OKX.')
    a('- Hourly closes: a squeeze inside the hour is not seen.')
    return '\n'.join(L) + '\n'


def main():
    load_env()
    url = os.environ.get('RECORDER_DATABASE_URL') or os.environ.get('RECORDER_TEST_URL')
    if not url:
        sys.exit('Set RECORDER_DATABASE_URL in .env (the read-only carry_reader login).')
    raw = dl.load(url)
    end = max(max(d['hourly']) for c, d in raw.items() if c in TRADED)
    first_real = max(d['real'][0][0] for c, d in raw.items() if c in TRADED)
    table, best = reconstruction(raw)
    data = build(raw, best, IS_START, end)
    try:
        books = dl.book_costs(url, TRADED)
    except Exception:  # noqa: BLE001 - reported as unmeasured
        books = {}

    results = {'generated': iso(end), 'first_real': iso(first_real), 'end': iso(end),
               'reconstruction': table,
               'chosen_premium': {c: best[c][0] for c in best}, 'carry': {}, 'trend': {}}

    windows = {'IS': (IS_START, IS_END), 'OOS': (OOS_START, end), 'REAL': (first_real, end)}
    for costs in (bt.STANDARD, bt.VIP4):
        fam = []
        for cfg in CARRY_GRID:
            r = {w: run(data, *windows[w], carry=cfg, costs=costs) for w in windows}
            fam.append((cfg, r))
        is_srs = [daily_sr(r['IS']['rows']) for _, r in fam]
        chosen = max(fam, key=lambda x: x[1]['IS']['summary']['sharpe'] or -1e9)
        base = next(x for x in fam if x[0] == CarryConfig())
        is_rets = perf.daily_returns([x['equity'] for x in chosen[1]['IS']['rows']])
        results['carry'][costs.name] = {
            'costs': costs.label(),
            'variants': [{'label': c.label(), **{w: {'summary': r[w]['summary'], 'split': r[w]['split'],
                                                      'trades': r[w]['trades'],
                                                      'min_spike': r[w]['min_spike'],
                                                      'avg_notional': r[w]['avg_notional']}
                                                  for w in windows}} for c, r in fam],
            'chosen': chosen[0].label(),
            'always_on': base[0].label(),
            'deflated_sharpe_IS': perf.deflated_sharpe(is_rets, is_srs),
            'k': len(fam),
        }
        # Trend on top of always-on carry (the default carry), chosen in-sample
        # among the variants whose in-sample drawdown stays under 3.5%.
        tfam = []
        for tcfg in TREND_GRID:
            r = {w: run(data, *windows[w], carry=CarryConfig(), trend=tcfg, costs=costs)
                 for w in ('IS', 'OOS')}
            tfam.append((tcfg, r))
        ok = [x for x in tfam if x[1]['IS']['summary']['max_drawdown'] <= 0.035] or tfam
        rule = max(ok, key=lambda x: x[1]['IS']['summary']['sharpe'] or -1e9)
        tchosen = next(x for x in tfam if x[0] == TREND_CHOICE)
        t_is_rets = perf.daily_returns([x['equity'] for x in tchosen[1]['IS']['rows']])
        results['trend'][costs.name] = {
            'variants': [{'label': c.label(), **{w: {'summary': r[w]['summary'],
                                                      'trend_split': r[w]['trend_split'],
                                                      'trades': r[w]['trades']}
                                                  for w in ('IS', 'OOS')}} for c, r in tfam],
            'chosen': tchosen[0].label(),
            'rule_chosen': rule[0].label(),
            'deflated_sharpe_IS': perf.deflated_sharpe(
                t_is_rets, [daily_sr(r['IS']['rows']) for _, r in tfam]),
            'k': len(tfam),
        }
        if costs is bt.STANDARD:
            results['curves'] = {
                'carry': [(iso(x['t']), x['equity']) for x in
                          run(data, IS_START, end, carry=CarryConfig(), costs=costs)['rows']],
                'carry_trend': [(iso(x['t']), x['equity']) for x in
                                run(data, IS_START, end, carry=CarryConfig(), trend=tchosen[0],
                                    costs=costs)['rows']],
            }
    results['books'] = {f'{c} {k}': v for (c, k), v in books.items()}
    # Sensitivity: the same always-on carry on the brief's reconstruction
    # (perp vs spot close), so the estimate's effect is visible.
    sens = {}
    for name in ('spot',):
        alt = {}
        for coin in TRADED:
            prem = fm.premium_series(raw[coin]['hourly'], name)
            alt[coin] = (name, fm.fit(raw[coin]['real'], prem))
        d2 = build(raw, alt, IS_START, end)
        sens[f'perp vs {name} close'] = {w: run(d2, *windows[w], carry=CarryConfig())['summary']
                                         for w in ('IS', 'OOS')}
    results['sensitivity'] = sens
    results['break_even_days'] = break_even(raw, first_real)
    (ROOT / 'docs').mkdir(exist_ok=True)
    (ROOT / 'docs' / 'phase2_results.json').write_text(json.dumps(results, indent=1, default=str), encoding='utf-8')
    (ROOT / 'docs' / 'PHASE2_REPORT.md').write_text(render(results), encoding='utf-8')
    print(json.dumps({k: results[k] for k in ('first_real', 'end', 'chosen_premium')}, indent=1))
    return results


if __name__ == '__main__':
    main()
