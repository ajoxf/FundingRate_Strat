"""Risk: every limit with a control that shows the same figures inside it."""

from carrydesk import risk
from carrydesk.risk import RiskConfig

HEALTHY = {'equity': 50_000, 'peak': 50_000, 'day_start': 50_000, 'basis_loss': 0.0,
           'margin_ratio': 4.0, 'price_age_sec': 1.0, 'clock_offset_sec': 0.1,
           'error_rate': 0.0, 'transfers_open': True}


def f(**kw):
    return {**HEALTHY, **kw}


def test_healthy_is_ok():
    assert risk.assess(HEALTHY)['action'] == 'OK'


def test_a_drawdown_that_is_mostly_basis_freezes_and_does_not_flatten():
    r = risk.assess(f(equity=47_400, basis_loss=2_000))       # 5.2% DD, 2,000 of 2,600 basis
    assert r['action'] == 'FREEZE' and 'not flatten' in r['reasons'][0]


def test_a_drawdown_that_is_not_basis_flattens():
    r = risk.assess(f(equity=47_400, basis_loss=300))
    assert r['action'] == 'FLATTEN'


def test_inside_the_drawdown_limit_nothing_happens():
    assert risk.assess(f(equity=47_600, day_start=47_700))['action'] == 'OK'   # 4.8% DD, flat day


def test_the_daily_loss_limit_freezes():
    assert risk.assess(f(equity=49_400, day_start=50_000))['action'] == 'FREEZE'   # 1.2%
    assert risk.assess(f(equity=49_600, day_start=50_000))['action'] == 'OK'       # 0.8%


def test_unknown_equity_freezes_rather_than_trading_blind():
    assert risk.assess(f(equity=None))['action'] == 'FREEZE'


def test_stale_prices_clock_errors_and_suspended_transfers_freeze():
    for bad in ({'price_age_sec': 61}, {'price_age_sec': None}, {'clock_offset_sec': 16},
                {'error_rate': 0.3}, {'transfers_open': False}):
        assert risk.assess(f(**bad))['action'] == 'FREEZE', bad


def test_margin_levels_are_off_until_approved():
    assert risk.assess(f(margin_ratio=1.1))['action'] == 'OK'           # off: no action
    cfg = RiskConfig(margin_alert=3.0, margin_reduce=1.5)
    assert risk.assess(f(margin_ratio=2.0), cfg)['alerts']
    assert risk.assess(f(margin_ratio=1.4), cfg)['action'] == 'FLATTEN'
    assert risk.assess(f(margin_ratio=4.0), cfg) == risk.assess(HEALTHY, cfg)   # control
