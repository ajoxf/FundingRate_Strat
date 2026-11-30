"""The backtester's accounting, and the judge it shares with live."""

import math

import pytest

from carrydesk import backtest as bt
from carrydesk import fundingmodel as fm
from carrydesk import perf
from carrydesk.judge import CarryConfig, TrendConfig, judge_carry, judge_trend

HOUR = bt.HOUR
DAY = bt.DAY


def market(days=40, spot0=60000.0, drift=0.0, basis_bp=0.0, rate=0.0001,
           coins=('BTC', 'ETH'), source='real', basis_path=None):
    """Synthetic hourly market starting at midnight UTC, funding every 8h."""
    data = {}
    t0 = 20_000 * DAY
    for i, c in enumerate(coins):
        hourly, fund = {}, []
        s0 = spot0 / (1 + 30 * i)
        for h in range(days * 24 + 1):
            t = t0 + h * HOUR
            s = s0 * (1 + drift) ** (h / 24)
            b = basis_path(h) if basis_path else basis_bp
            f = s * (1 + b * 1e-4)
            hourly[t] = {'spot': s, 'perp': f, 'index': s, 'mark': f}
            if t % (8 * HOUR) == 0 and h > 0:
                r = rate(h) if callable(rate) else rate
                fund.append((t, r, source))
        data[c] = {'hourly': hourly, 'funding': fund}
    return data, t0, t0 + days * DAY


def identity(row, start):
    return start + row['funding'] - row['fees'] - row['slip'] + row['basis']


def test_equity_is_funding_minus_costs_plus_basis():
    data, a, b = market(drift=0.01, basis_path=lambda h: 5 * math.sin(h / 50))
    res = bt.simulate(data, a, b, 50_000, CarryConfig())
    start = res['carry'].start
    for row in res['rows']:
        assert row['carry_equity'] == pytest.approx(identity(row, start), abs=1e-6)


def test_always_on_collects_funding_and_pays_entry_fees_once():
    data, a, b = market(days=30, rate=0.0001)
    res = bt.simulate(data, a, b, 50_000, CarryConfig())
    last = res['rows'][-1]
    notional = 50_000 * 0.9
    # 90 settlements x 0.01% on ~$45K
    assert last['funding'] == pytest.approx(notional * 0.0001 * 90, rel=0.01)
    assert len(res['carry'].trades) == 2          # one entry per coin, no churn
    assert last['fees'] == pytest.approx(notional * (8 + 5) * 1e-4, rel=0.01)


def test_a_flat_market_with_no_funding_loses_exactly_the_costs():
    data, a, b = market(days=5, rate=0.0)
    res = bt.simulate(data, a, b, 50_000, CarryConfig())
    last = res['rows'][-1]
    assert last['basis'] == pytest.approx(0.0, abs=1e-6)
    assert last['carry_equity'] == pytest.approx(
        50_000 - last['fees'] - last['slip'], abs=1e-6)


def test_a_perp_rising_above_spot_is_a_loss_and_falling_below_a_gain():
    up, a, b = market(days=5, rate=0.0, basis_path=lambda h: 0 if h < 24 else 60)
    down, _, _ = market(days=5, rate=0.0, basis_path=lambda h: 0 if h < 24 else -60)
    assert bt.simulate(up, a, b, 50_000, CarryConfig())['rows'][-1]['basis'] < -200
    assert bt.simulate(down, a, b, 50_000, CarryConfig())['rows'][-1]['basis'] > 200


def test_a_hedged_book_does_not_care_where_price_goes():
    flat, a, b = market(days=20, drift=0.0)
    rally, _, _ = market(days=20, drift=0.02)        # +2% a day
    e1 = bt.simulate(flat, a, b, 50_000, CarryConfig())['rows'][-1]['carry_equity']
    e2 = bt.simulate(rally, a, b, 50_000, CarryConfig())['rows'][-1]['carry_equity']
    # Only the fee-in-coin residual delta (8 bp of spot) moves with price.
    assert abs(e2 - e1) / 50_000 < 0.002


def test_the_exit_rule_is_off_by_default_and_exits_only_when_switched_on():
    neg = lambda h: 0.0001 if h < 10 * 24 else -0.0002
    data, a, b = market(days=20, rate=neg)
    held = bt.simulate(data, a, b, 50_000, CarryConfig())
    assert len(held['carry'].trades) == 2            # control: never exits
    out = bt.simulate(data, a, b, 50_000, CarryConfig(exit_n=3))
    exits = [x for x in out['carry'].trades if x['notional'] < 0]
    assert len(exits) == 2
    assert out['rows'][-1]['notional'] == pytest.approx(0.0, abs=1.0)


def test_judge_re_enters_only_once_funding_is_back():
    cfg = CarryConfig(exit_n=3)
    assert judge_carry('BTC', 0.0, True, [-1, -1, -1], cfg).action == 'wait'
    assert judge_carry('BTC', 0.0, True, [-1, 1, 1], cfg).action == 'enter'


def test_judge_scales_size_with_funding_between_its_floor_and_full():
    cfg = CarryConfig(scale_lookback=3, scale_ref=0.0001, scale_floor=0.25)
    assert judge_carry('BTC', 0, False, [0.00005] * 3, cfg).target == pytest.approx(0.45 * 0.5)
    assert judge_carry('BTC', 0, False, [0.0005] * 3, cfg).target == pytest.approx(0.45)
    assert judge_carry('BTC', 0, False, [-0.001] * 3, cfg).target == pytest.approx(0.45 * 0.25)
    # Control: off by default, full size.
    assert judge_carry('BTC', 0, False, [0.00005] * 3, CarryConfig()).target == 0.45


def test_the_band_resizes_only_outside_it():
    cfg = CarryConfig(band=0.10)
    assert judge_carry('BTC', 0.52, False, [], cfg).action == 'resize'
    assert judge_carry('BTC', 0.47, False, [], cfg).action == 'hold'
    assert judge_carry('BTC', 0.52, False, [], CarryConfig()).action == 'hold'


def test_a_huge_spike_is_survived_with_spot_as_collateral():
    data, a, b = market(days=3)
    res = bt.simulate(data, a, b, 50_000, CarryConfig())
    ratio, spike = res['rows'][-1]['margin_ratio'], res['rows'][-1]['spike']
    assert ratio > 10
    assert spike is None or spike > 1.0               # survives more than +100%


def test_trend_goes_with_the_last_month_and_sizes_by_volatility():
    up = [100 * 1.01 ** i for i in range(80)]
    wobbly = [100 * (1 - 0.003 * i) * (1.05 if i % 2 else 0.95) for i in range(80)]
    t = judge_trend({'BTC': up, 'ETH': wobbly}, TrendConfig())
    assert t['BTC'] > 0 > t['ETH']
    assert abs(t['BTC']) > abs(t['ETH'])              # calmer coin, bigger size
    assert abs(t['BTC']) + abs(t['ETH']) == pytest.approx(0.15)


def test_trend_equity_identity():
    data, a, b = market(days=120, drift=0.01, rate=0.0001,
                        basis_path=lambda h: 40 * math.sin(h / 7))
    res = bt.simulate(data, a, b, 50_000, trend_cfg=TrendConfig(vol_days=20))
    cap = 50_000 * 0.15 / 3
    for row in res['rows']:
        assert row['trend_equity'] == pytest.approx(
            cap + row['trend_funding'] - row['trend_fees'] - row['trend_slip']
            + row['trend_price'], abs=1e-6)
    assert res['trend'].trades, 'a steady rally must put the trend sleeve long'
    assert res['rows'][-1]['trend_price'] > 0


def test_funding_reconstruction_is_labelled_and_never_overlaps_real():
    hourly_prem = {t: 0.001 for t in range(0, 400 * HOUR, HOUR)}
    real = [(t, 0.0003) for t in range(200 * HOUR, 400 * HOUR, 8 * HOUR)]
    rows = fm.combined(real, hourly_prem, 0.0001, 0.2, 10 * HOUR, 399 * HOUR)
    est = [r for r in rows if r[2] == 'estimate']
    assert est and max(t for t, _, _ in est) < 200 * HOUR
    assert all(r[2] == 'real' for r in rows if r[0] >= 200 * HOUR)
    assert est[0][1] == pytest.approx(0.0001 + 0.2 * 0.001)


def test_the_fit_scores_itself_out_of_sample():
    prem = {t: 0.0005 * math.sin(t / (13 * HOUR)) for t in range(0, 2000 * HOUR, HOUR)}
    real = [(t, 0.0002 + 0.5 * fm.window_mean(prem, t)) for t in range(100 * HOUR, 2000 * HOUR, 8 * HOUR)]
    f = fm.fit(real, prem)
    assert f['a'] == pytest.approx(0.0002, abs=1e-9)
    assert f['b'] == pytest.approx(0.5, abs=1e-6)
    assert f['oos_corr'] == pytest.approx(1.0, abs=1e-6)


def test_perf_figures():
    eq = [100, 101, 100, 102]
    s = perf.summary(eq, 100)
    assert s['max_drawdown'] == pytest.approx(1 / 101)
    assert s['twr'] == pytest.approx(0.02)
    assert s['annualised'] is None                 # under 30 days: not annualised
    rets = [0.001] * 50 + [-0.0005] * 50
    assert perf.sharpe(rets) == pytest.approx(0.00025 / 0.00075 * math.sqrt(365))


def test_deflated_sharpe_falls_as_more_variants_are_tried():
    import random
    rnd = random.Random(1)
    rets = [0.0004 + rnd.gauss(0, 0.002) for _ in range(300)]
    few = perf.deflated_sharpe(rets, [0.2, 0.18])
    many = perf.deflated_sharpe(rets, [rnd.gauss(0, 0.1) for _ in range(200)])
    assert few > many


def test_walking_the_book_prices_the_size_and_a_thin_book_is_unmeasured():
    from carrydesk.data import walk
    levels = [(100.0, 1.0), (101.0, 1.0)]          # $100 then $101 of size
    assert walk(levels, 100, 99.5) == pytest.approx(0.5 / 99.5 * 1e4)
    assert walk(levels, 150, 99.5) == pytest.approx((100 * 0.5 + 50 * 1.5) / 99.5 / 150 * 1e4)
    assert walk(levels, 1000, 99.5) is None


def test_paper_is_the_backtest_run_forward_on_real_funding_only():
    from carrydesk import paper
    data, a, b = market(days=120, rate=0.0001, basis_path=lambda h: 20 * math.sin(h / 9))
    raw = {c: {'hourly': d['hourly'], 'real': [(t, r) for t, r, _ in d['funding']]}
           for c, d in data.items()}
    start = a + 100 * DAY
    p = paper.run(raw, start, 50_000)
    same = bt.simulate(paper.paper_data(raw, start - 90 * DAY) | {
        c: {'hourly': {t: v for t, v in raw[c]['hourly'].items() if t >= start - 90 * DAY},
            'funding': [(t, r, 'real') for t, r in raw[c]['real'] if t >= start]}
        for c in raw}, start, b, 50_000, CarryConfig(), TrendConfig(), warmup_ms=start - 90 * DAY)
    assert p['days'][-1]['equity'] == pytest.approx(same['rows'][-1]['equity'])
    assert sum(d['fees'] for d in p['days']) > 0               # the entry fees are shown
    assert any(d['trend'] != 0 for d in p['days'])            # the warm-up lets trend trade
    assert p['estimate_used'] is False
    assert sum(d['funding'] for d in p['days']) > 0


def lev(L):
    return CarryConfig(weights={'BTC': L / 2, 'ETH': L / 2})


def test_leveraged_equity_identity_includes_interest():
    data, a, b = market(days=30, drift=0.01, basis_path=lambda h: 5 * math.sin(h / 50))
    apr = {t: 0.10 for t in data['BTC']['hourly']}
    res = bt.simulate(data, a, b, 50_000, lev(3), borrow_apr=apr)
    start = res['carry'].start
    for row in res['rows']:
        assert row['carry_equity'] == pytest.approx(
            identity(row, start) - row['interest'], abs=1e-6)


def test_interest_is_borrowed_times_rate_times_time():
    data, a, b = market(days=30, rate=0.0)
    apr = {t: 0.10 for t in data['BTC']['hourly']}
    res = bt.simulate(data, a, b, 50_000, lev(2), borrow_apr=apr)
    borrowed = 50_000 * 2 - 50_000                        # about one capital borrowed
    assert res['rows'][-1]['interest'] == pytest.approx(borrowed * 0.10 * 30 / 365, rel=0.03)
    # Control: at 0.9x nothing is borrowed, so no interest.
    res1 = bt.simulate(data, a, b, 50_000, lev(0.9), borrow_apr=apr)
    assert res1['rows'][-1]['interest'] == 0


def test_a_basis_blowout_liquidates_10x_but_not_1x():
    blow = lambda h: 0 if h < 48 else 1200                 # perp 12% over spot
    data, a, b = market(days=5, rate=0.0, basis_path=blow)
    apr = {t: 0.05 for t in data['BTC']['hourly']}
    ten = bt.simulate(data, a, b, 50_000, lev(10), borrow_apr=apr)
    one = bt.simulate(data, a, b, 50_000, lev(0.9), borrow_apr=apr)
    assert ten['carry'].liquidations and ten['rows'][-1]['liquidations'] == 1
    assert not one['carry'].liquidations
