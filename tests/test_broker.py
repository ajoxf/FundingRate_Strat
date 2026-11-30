"""The broker against the simulated OKX: every convention that cost money
on the stat-arb desk, each with a control."""

import pytest

from carrydesk.broker import CarryBroker
from carrydesk.carry_sim import SimOKX
from carrydesk.okx_api import OKXClient, OKXError


@pytest.fixture
def sim():
    return SimOKX(usdt=50_000)


@pytest.fixture
def broker(sim):
    b = CarryBroker(OKXClient(transport=sim))
    b.account()
    return b


def test_an_account_that_cannot_use_spot_as_collateral_is_named(sim, broker):
    assert broker.account_problems() == []
    sim.acct_lv = '2'
    assert 'acctLv=2' in broker.account_problems()[0]


def test_unreadable_positions_are_unknown_not_flat(sim, broker):
    assert broker.positions() == {}                  # control: readable and flat
    sim.unreadable.add('/api/v5/account/positions')
    assert broker.positions() is None


def test_unreadable_orders_are_unknown_not_none_working(sim, broker):
    assert broker.pending() == []
    sim.unreadable.add('/api/v5/trade/orders-pending')
    assert broker.pending() is None
    assert broker.sweep() is None                    # nothing claimed swept


def test_a_spot_buy_pays_its_fee_in_coin(sim, broker):
    broker.place('BTC-USDT', 'buy', 0.1, 'market')
    assert broker.balances()['BTC'] == pytest.approx(0.1 * (1 - 0.0010))


def test_spot_is_bought_in_cash_mode_so_nothing_is_borrowed(sim, broker):
    with pytest.raises(OKXError) as e:
        broker.place('BTC-USDT', 'buy', 10, 'market')     # $600K on a $50K account
    assert '51008' in str(e.value) and 'Insufficient USDT' in str(e.value)
    assert broker.balances()['USDT'] == 50_000


def test_a_reduce_only_close_can_never_open_the_other_side(sim, broker):
    broker.place('BTC-USDT-SWAP', 'sell', 10, 'market')
    with pytest.raises(OKXError) as e:
        broker.place('BTC-USDT-SWAP', 'buy', 12, 'market', reduce_only=True)
    assert '51169' in str(e.value)
    broker.place('BTC-USDT-SWAP', 'buy', 10, 'market', reduce_only=True)   # control
    assert broker.positions() == {}


def test_the_sweep_cancels_ours_and_nothing_else(sim, broker):
    ours = broker.place('BTC-USDT', 'buy', 0.01, 'post_only', price=55_000)
    sim(  # someone else's order on the same account
        'POST', '/api/v5/trade/order', {}, {'instId': 'BTC-USDT', 'side': 'buy',
                                            'ordType': 'limit', 'px': '54000', 'sz': '0.01',
                                            'tdMode': 'cash', 'clOrdId': 'manual1'})
    done, refused = broker.sweep()
    assert done == [ours['ord_id']] and refused == []
    left = [o for o in sim.orders.values() if o['state'] == 'live']
    assert [o['clOrdId'] for o in left] == ['manual1']


def test_a_post_only_that_would_cross_is_cancelled_not_filled(sim, broker):
    _, ask = sim.touch('BTC-USDT')
    o = broker.place('BTC-USDT', 'buy', 0.01, 'post_only', price=ask + 10)
    assert broker.order('BTC-USDT', o['ord_id'])['state'] == 'canceled'
    assert broker.balances().get('BTC', 0) == 0


def test_sizes_are_rounded_down_without_float_dust(broker):
    assert CarryBroker._fmt(0.123456789, 0.00000001) == '0.12345678'
    assert CarryBroker._fmt(44.999999, 0.01) == '44.99'
    assert broker.contracts_for('BTC-USDT-SWAP', 0.43965) == pytest.approx(43.96)
    assert broker.contracts_for('ETH-USDT-SWAP', 10.4999) == pytest.approx(104.99)


def test_funding_lands_in_the_bills(sim, broker):
    broker.place('BTC-USDT-SWAP', 'sell', 10, 'market')
    paid = sim.settle_funding('BTC-USDT-SWAP', 0.0001)
    assert paid > 0                                  # the short receives positive funding
    bills = broker.funding_bills()
    assert len(bills) == 1 and float(bills[0]['balChg']) == pytest.approx(paid)


def test_fills_carry_okx_fee_and_currency(sim, broker):
    broker.place('BTC-USDT', 'buy', 0.1, 'market')
    f, = broker.fills()
    assert f['feeCcy'] == 'BTC' and float(f['fee']) < 0


def test_clordids_are_ours_alphanumeric_and_short(broker):
    i = broker.new_id('e')
    assert broker.is_ours(i) and i.isalnum() and len(i) <= 32
    assert not broker.is_ours('manual1')


def test_tgtccy_is_sent_only_on_a_market_order(sim, broker):
    o = broker.place('BTC-USDT', 'buy', 0.01, 'post_only', price=50_000)   # would be refused with tgtCcy
    assert broker.order('BTC-USDT', o['ord_id'])['state'] == 'live'
    broker.place('BTC-USDT', 'buy', 0.01, 'market')                         # market: sized in coin
    assert broker.balances()['BTC'] == pytest.approx(0.01 * (1 - 0.001))


def test_a_cross_only_account_trades_spot_in_cross_with_autoborrow_off(sim, broker):
    sim.spot_td_mode = 'cross'
    broker.place('BTC-USDT', 'buy', 0.01, 'market')
    assert broker.spot_mode == 'cross'
    assert broker.balances()['BTC'] == pytest.approx(0.01 * (1 - 0.001))


def test_with_autoborrow_on_it_refuses_rather_than_borrow(sim, broker):
    sim.spot_td_mode = 'cross'
    sim.auto_loan = True
    with pytest.raises(OKXError) as e:
        broker.place('BTC-USDT', 'buy', 0.01, 'market')
    assert 'auto-borrow' in str(e.value)
    assert broker.balances().get('BTC', 0) == 0
    assert broker.spot_mode == 'cash'                     # control: nothing switched
