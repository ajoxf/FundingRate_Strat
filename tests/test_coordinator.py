"""The coordinator against the simulated OKX: the desk's rules end to end."""

import pytest

from carrydesk.broker import CarryBroker
from carrydesk.carrybook import Book
from carrydesk.carry_sim import SimOKX
from carrydesk.coordinator import LIVE, OFF, SIGNALS, Coordinator
from carrydesk.okx_api import OKXClient


def make(**kw):
    sim = SimOKX(usdt=50_000)
    broker = CarryBroker(OKXClient(transport=sim))
    alerts = []
    co = Coordinator(broker, Book(), clock=lambda: sim.now_ms / 1000,
                     alert=lambda k, t: alerts.append((k, t)), **kw)
    return sim, broker, co, alerts


def live_orders(sim):
    return [o for o in sim.orders.values() if o['state'] == 'live']


def started(**kw):
    sim, broker, co, alerts = make(**kw)
    assert co.start()
    co.tick()
    return sim, broker, co, alerts


def test_every_coin_starts_off_and_the_startup_sweep_takes_only_ours():
    sim, broker, co, alerts = make()
    broker.place('BTC-USDT', 'buy', 0.01, 'post_only', price=50_000)   # ours, left from a crash
    sim('POST', '/api/v5/trade/order', {}, {'instId': 'BTC-USDT', 'side': 'buy', 'ordType': 'limit',
                                             'px': '49000', 'sz': '0.01', 'tdMode': 'cash',
                                             'clOrdId': 'manual1'})
    assert co.start()
    assert co.modes == {'BTC': OFF, 'ETH': OFF} and co.trend_mode == OFF
    assert [o['clOrdId'] for o in live_orders(sim)] == ['manual1']


def test_a_wrong_account_mode_keeps_the_desk_from_going_live():
    sim, broker, co, alerts = make()
    sim.acct_lv = '2'
    assert not co.start()
    ok, why = co.set_mode('BTC', LIVE, 'LIVE BTC')
    assert not ok and 'acctLv=2' in why


def test_live_needs_the_typed_confirmation_every_time():
    sim, broker, co, alerts = started()
    assert co.set_mode('BTC', LIVE) == (False, 'type LIVE BTC to confirm')
    assert co.set_mode('BTC', LIVE, 'LIVE ETH')[0] is False
    assert co.set_mode('BTC', LIVE, 'LIVE BTC')[0] is True


def test_signals_decides_and_sends_nothing():
    sim, broker, co, alerts = started()
    co.set_mode('BTC', SIGNALS)
    co.tick()
    sig = co.signals[-1]
    assert sig['action'] == 'enter' and sig['sent'] is False
    assert live_orders(sim) == [] and sim.positions == {}


def test_live_sends_the_same_decision_through_the_executor():
    sim, broker, co, alerts = started()
    co.set_mode('BTC', LIVE, 'LIVE BTC')
    co.tick()
    assert co.signals[-1]['sent'] is True
    o, = live_orders(sim)
    assert o['instId'] == 'BTC-USDT' and o['ordType'] == 'post_only'
    # 45% of equity, half of it in the first slice
    assert o['sz'] * o['px'] == pytest.approx(50_000 * 0.45 / 2, rel=0.01)


def test_live_is_refused_while_a_manual_position_is_held():
    sim, broker, co, alerts = started()
    ok, _ = co.manual_enter('BTC', 1_000)
    assert ok
    ok, why = co.set_mode('BTC', LIVE, 'LIVE BTC')
    assert not ok and ('manually' in why or 'in flight' in why)


def test_a_live_coin_takes_no_manual_entry_but_closes_always_work():
    sim, broker, co, alerts = started()
    co.set_mode('BTC', LIVE, 'LIVE BTC')
    ok, why = co.manual_enter('BTC', 1_000)
    assert not ok and 'LIVE' in why
    assert co.manual_exit('BTC')[0] is True


def test_a_freeze_withholds_the_entry():
    sim, broker, co, alerts = started()
    co.set_mode('BTC', LIVE, 'LIVE BTC')
    sim.deposits_open = False                          # OKX suspends transfers
    co._last['slow'] = -1e18
    co.tick()
    assert co.risk['action'] == 'FREEZE'
    sig = co.signals[-1]
    assert sig['sent'] is False and 'suspended' in sig['withheld']
    assert live_orders(sim) == []


def test_live_is_refused_while_frozen_and_allowed_once_clear():
    sim, broker, co, alerts = started()
    sim.deposits_open = False
    co._last['slow'] = -1e18
    co.tick()
    assert co.set_mode('BTC', LIVE, 'LIVE BTC')[0] is False
    sim.deposits_open = True
    co._last['slow'] = -1e18
    co.tick()
    assert co.set_mode('BTC', LIVE, 'LIVE BTC')[0] is True


def test_kill_turns_everything_off_and_closes_at_market():
    sim, broker, co, alerts = started()
    co.set_mode('BTC', LIVE, 'LIVE BTC')
    co.tick()
    sim.fill_resting(live_orders(sim)[0]['ordId'])
    co.tick()
    assert co.book.contracts('BTC') > 0
    co.kill()
    co.tick()
    assert co.modes['BTC'] == OFF
    assert co.book.spot('BTC') == pytest.approx(0, abs=1e-6)
    assert co.book.contracts('BTC') == 0
    assert any(k == 'KILL' for k, _ in alerts)


def test_a_drawdown_that_is_not_basis_flattens_by_itself():
    sim, broker, co, alerts = started()
    co.set_mode('BTC', LIVE, 'LIVE BTC')
    co.tick()
    sim.fill_resting(live_orders(sim)[0]['ordId'])
    co.tick()
    co.book.put('peak_equity', 60_000)                 # equity now ~50K: a 17% drawdown
    co.book.put('day_start_equity', 50_000)
    co.tick()
    assert co.risk['action'] == 'FLATTEN'
    co.tick()
    assert co.modes['BTC'] == OFF and co.book.contracts('BTC') == 0


def test_shutdown_sweeps_our_working_orders():
    sim, broker, co, alerts = started()
    co.set_mode('BTC', LIVE, 'LIVE BTC')
    co.tick()
    assert live_orders(sim)
    co.stop()
    assert live_orders(sim) == []
    assert co.modes['BTC'] == OFF


def test_live_is_refused_on_an_account_holding_a_short_it_did_not_open_and_says_which():
    sim, broker, co, alerts = make()
    broker.place('BTC-USDT-SWAP', 'sell', 5, 'market')          # opened by hand on OKX
    co.start()
    co.tick()
    ok, why = co.set_mode('BTC', LIVE, 'LIVE BTC')
    assert not ok and 'BTC-USDT-SWAP' in why and 'did not open' in why
    assert sim.positions['BTC-USDT-SWAP']['pos'] == pytest.approx(-5)   # never touched


def test_the_funding_tracker_shows_what_okx_actually_paid_and_charged():
    sim, broker, co, alerts = started()
    co.set_mode('BTC', LIVE, 'LIVE BTC')
    co.tick()
    for _ in range(3):
        for o in live_orders(sim):
            sim.fill_resting(o['ordId'])
        co.tick()
    assert co.funding_view('ETH') is None                       # nothing held: no tracker
    f = co.funding_view('BTC')
    ct = co.book.contracts('BTC')
    mid = sim.mid['BTC-USDT-SWAP']
    assert f['notional'] == pytest.approx(ct * 0.01 * mid, rel=1e-3)
    assert f['expected_next'] == pytest.approx(0.00005 * f['notional'], rel=1e-3)
    assert f['received'] == pytest.approx(0.0) and f['settlements'] == 0
    assert f['fees'] > 0 and f['net'] == pytest.approx(-f['fees'])
    paid = sim.settle_funding('BTC-USDT-SWAP', 0.0001)          # OKX settles
    co._records['at'] = -1e18
    co.tick()
    f = co.funding_view('BTC')
    assert f['received'] == pytest.approx(paid) and f['settlements'] == 1
    assert f['net'] == pytest.approx(paid - f['fees'])
    assert 0 < f['fees_back_frac'] < 1
    assert co.status()['funding']['BTC']['received'] == pytest.approx(paid)


def test_holdings_are_shown_in_dollars_with_the_net_exposure_near_zero():
    sim, broker, co, alerts = started()
    co.set_mode('BTC', LIVE, 'LIVE BTC')
    co.tick()
    for _ in range(3):
        for o in live_orders(sim):
            sim.fill_resting(o['ordId'])
        co.tick()
    v = co.holding_view('BTC')
    smid = sum(co.market['BTC']['spot'][k] for k in ('bid', 'ask')) / 2
    assert v['spot_usd'] == pytest.approx(co.book.spot('BTC') * smid)
    assert v['short_coin'] == pytest.approx(co.book.contracts('BTC') * 0.01)
    assert abs(v['net_coin']) < 0.0001 + 1e-12           # within one perp lot: hedged
    assert abs(v['net_pct']) < 0.01
    assert co.holding_view('ETH')['spot_usd'] == 0        # nothing held: zero, not unknown


def test_fees_include_every_slice_as_soon_as_the_entry_finishes():
    sim, broker, co, alerts = started()
    co.set_mode('BTC', LIVE, 'LIVE BTC')
    co.tick()
    for _ in range(4):
        for o in live_orders(sim):
            sim.fill_resting(o['ordId'])
        co.tick()
    co.tick()
    okx_fees = sum(-float(f['fee']) * (sim.mid['BTC-USDT'] if f['feeCcy'] == 'BTC' else 1)
                   for f in sim.fills)
    assert co.funding_view('BTC')['fees'] == pytest.approx(okx_fees, rel=0.01)


def breached():
    """A flat desk whose risk count is breached by a loss it did not make."""
    sim, broker, co, alerts = started()
    co.book.put('peak_equity', 55_000)                 # equity ~50K: a 9% drawdown
    co.book.put('day_start_equity', 55_000)
    co.tick()
    assert co.risk['action'] == 'FLATTEN'
    return sim, broker, co, alerts


def test_a_breached_risk_count_refuses_entries():
    sim, broker, co, alerts = breached()
    assert co.manual_enter('BTC', 2000)[0] is False


def test_risk_reset_needs_the_typed_word():
    sim, broker, co, alerts = breached()
    for word in (None, '', 'reset', 'yes'):
        assert co.reset_risk(word)[0] is False
    assert float(co.book.get('peak_equity')) == 55_000


def test_control_risk_reset_restarts_the_count_and_entries_work_again():
    sim, broker, co, alerts = breached()
    ok, msg = co.reset_risk('RESET')
    assert ok, msg
    eq = float(co.book.get('peak_equity'))
    assert eq == pytest.approx(50_000, rel=0.01) and float(co.book.get('day_start_equity')) == eq
    co.tick()
    assert co.risk['action'] == 'OK'
    assert any(k == 'risk reset' for k, _ in alerts)
    assert co.risk_cfg.max_drawdown == 0.05            # the limits themselves never change
    assert co.manual_enter('BTC', 2000)[0] is True


def test_risk_reset_is_refused_while_a_coin_is_not_off():
    sim, broker, co, alerts = breached()
    co.modes['BTC'] = SIGNALS
    ok, msg = co.reset_risk('RESET')
    assert not ok and 'OFF' in msg


def test_risk_reset_is_refused_while_the_desk_holds_something():
    sim, broker, co, alerts = started()
    assert co.manual_enter('BTC', 2000)[0]
    co.tick()
    sim.fill_resting(live_orders(sim)[0]['ordId'])
    for _ in range(3):
        co.tick()
    assert co.book.contracts('BTC') > 0
    ok, msg = co.reset_risk('RESET')
    assert not ok and 'holds BTC' in msg


def test_risk_reset_is_refused_while_okx_holds_a_position_the_desk_cannot_explain():
    sim, broker, co, alerts = breached()
    sim.positions['BTC-USDT-SWAP'] = {'pos': 50.96, 'avgPx': 60_000.0}
    co._last['reconcile'] = -1e18
    co.tick()
    ok, msg = co.reset_risk('RESET')
    assert not ok and 'LONG' in msg
