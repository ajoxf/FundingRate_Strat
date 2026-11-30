"""The two-leg executor against the simulated OKX. Every guard has a
control that shows the same path working when the fault is removed."""

import pytest

from carrydesk.broker import CarryBroker
from carrydesk.carrybook import Book
from carrydesk.carry_sim import SimOKX
from carrydesk.carryexec import ExecConfig, Executor
from carrydesk.okx_api import OKXClient


class Clock:
    def __init__(self):
        self.t = 1_000.0

    def __call__(self):
        return self.t


@pytest.fixture
def desk():
    sim = SimOKX(usdt=50_000)
    sim.balances['BTC'] = 1.0                  # coin on the account the desk did NOT buy
    broker = CarryBroker(OKXClient(transport=sim))
    broker.account()
    clock = Clock()
    alerts = []
    ex = Executor(broker, Book(), ExecConfig(slices=2), clock=clock,
                  alert=lambda k, t: alerts.append((k, t)))
    return sim, broker, ex, clock, alerts


def resting(sim):
    return [o for o in sim.orders.values() if o['state'] == 'live']


def enter(sim, ex, clock, qty=0.2):
    assert ex.start_enter('BTC', 'BTC-USDT', 'BTC-USDT-SWAP', qty)
    for _ in range(6):
        ex.step()
        for o in resting(sim):
            sim.fill_resting(o['ordId'])
        clock.t += 1
        ex.step()


def test_entry_rests_the_spot_and_hedges_what_was_received(desk):
    sim, broker, ex, clock, alerts = desk
    ex.start_enter('BTC', 'BTC-USDT', 'BTC-USDT-SWAP', 0.2)
    ex.step()
    o, = resting(sim)
    bid, _ = sim.touch('BTC-USDT')
    assert o['ordType'] == 'post_only' and o['px'] == bid and o['sz'] == pytest.approx(0.1)
    sim.fill_resting(o['ordId'])
    ex.step()
    received = 0.1 * (1 - 0.0008)              # maker fee taken in coin
    assert ex.book.spot('BTC') == pytest.approx(received)
    # Hedged in whole lots of 0.01 contract (0.0001 BTC), never more than received.
    assert sim.positions['BTC-USDT-SWAP']['pos'] == pytest.approx(-9.99)
    assert ex.gap('BTC', 'BTC-USDT-SWAP') == pytest.approx(0, abs=1e-9)
    assert alerts == []


def test_a_full_entry_ends_hedged_in_two_slices(desk):
    sim, broker, ex, clock, alerts = desk
    enter(sim, ex, clock)
    w = ex.works['BTC']
    assert w.state == 'done' and w.slice_no == 2
    assert ex.book.spot('BTC') == pytest.approx(0.2 * (1 - 0.0008))
    assert -sim.positions['BTC-USDT-SWAP']['pos'] * 0.01 == pytest.approx(0.1998, abs=1e-4)


def test_a_hedge_that_will_not_go_on_unwinds_the_spot_within_the_cap(desk):
    sim, broker, ex, clock, alerts = desk
    ex.start_enter('BTC', 'BTC-USDT', 'BTC-USDT-SWAP', 0.2)
    ex.step()
    sim.refuse_inst['BTC-USDT-SWAP'] = ('51004', 'Order amount exceeds current tier limit.')
    sim.fill_resting(resting(sim)[0]['ordId'])
    ex.step()
    assert ex.works['BTC'].state == 'working'          # inside the cap: still trying
    clock.t += 6                                       # past the 5 s cap
    ex.step()
    assert ex.works['BTC'].state == 'failed'
    assert ex.book.spot('BTC') == pytest.approx(0.0, abs=1e-9)
    assert sim.balances['BTC'] == pytest.approx(1.0, abs=1e-8)   # back to only the coin we did not buy
    kinds = [k for k, _ in alerts]
    assert 'naked leg unwound' in kinds
    assert any('51004' in t for _, t in alerts)          # OKX's own words reach the alert


def test_the_control_with_the_perp_accepted_never_unwinds(desk):
    sim, broker, ex, clock, alerts = desk
    enter(sim, ex, clock)
    clock.t += 60
    ex.step()
    assert all(k != 'naked leg unwound' for k, _ in alerts)
    assert ex.book.spot('BTC') > 0.19


def test_an_unreadable_order_is_unknown_not_unfilled(desk):
    sim, broker, ex, clock, alerts = desk
    ex.start_enter('BTC', 'BTC-USDT', 'BTC-USDT-SWAP', 0.2)
    ex.step()
    sim.unreadable.add('/api/v5/trade/order')
    clock.t += 500                                       # past the slice timeout
    ex.step()
    # It neither cancels nor re-places blind: the one resting order stays.
    assert len(resting(sim)) == 1


def test_the_resting_order_follows_the_bid(desk):
    sim, broker, ex, clock, alerts = desk
    ex.start_enter('BTC', 'BTC-USDT', 'BTC-USDT-SWAP', 0.2)
    ex.step()
    sim.mid['BTC-USDT'] += 5                             # the bid moves up, nothing trades
    clock.t += 3
    ex.step()
    o, = resting(sim)
    assert o['px'] == sim.touch('BTC-USDT')[0]


def test_exit_sells_only_what_this_desk_bought_and_buys_back_the_perp(desk):
    sim, broker, ex, clock, alerts = desk
    enter(sim, ex, clock)
    ex.start_exit('BTC', 'BTC-USDT', 'BTC-USDT-SWAP')
    for _ in range(6):
        ex.step()
        for o in resting(sim):
            sim.fill_resting(o['ordId'])
        clock.t += 1
    ex.step()
    assert ex.book.spot('BTC') == pytest.approx(0.0, abs=1e-9)
    assert ex.book.contracts('BTC') == pytest.approx(0.0, abs=1e-9)
    assert 'BTC-USDT-SWAP' not in sim.positions or sim.positions['BTC-USDT-SWAP']['pos'] == 0
    assert sim.balances['BTC'] == pytest.approx(1.0, abs=1e-8)


def test_an_urgent_exit_takes_both_legs_now_even_mid_entry(desk):
    sim, broker, ex, clock, alerts = desk
    ex.start_enter('BTC', 'BTC-USDT', 'BTC-USDT-SWAP', 0.2)
    ex.step()
    sim.fill_resting(resting(sim)[0]['ordId'])
    ex.step()
    ex.step()                                            # second slice now resting
    assert resting(sim)
    assert ex.start_exit('BTC', 'BTC-USDT', 'BTC-USDT-SWAP', urgent=True)
    ex.step()
    assert resting(sim) == []
    assert ex.book.spot('BTC') == pytest.approx(0.0, abs=1e-8)
    assert ex.book.contracts('BTC') == pytest.approx(0.0, abs=1e-9)
    assert sim.balances['BTC'] == pytest.approx(1.0, abs=1e-6)


def test_a_refused_urgent_close_is_retried_not_dropped(desk):
    sim, broker, ex, clock, alerts = desk
    enter(sim, ex, clock)
    sim.refuse_inst['BTC-USDT-SWAP'] = ('50001', 'Service temporarily unavailable')
    ex.start_exit('BTC', 'BTC-USDT', 'BTC-USDT-SWAP', urgent=True)
    ex.step()
    assert ex.works['BTC'].state == 'working'
    assert ex.book.contracts('BTC') > 0
    # The spot is KEPT while the short cannot be closed: no naked short.
    assert ex.book.spot('BTC') > 0.19
    assert sim.balances['BTC'] > 1.19
    del sim.refuse_inst['BTC-USDT-SWAP']
    ex.step()
    assert ex.works['BTC'].state == 'done' and ex.book.contracts('BTC') == 0


def test_the_book_survives_a_restart(tmp_path):
    path = str(tmp_path / 'book.db')
    b = Book(path)
    b.add('BTC', 0.1998, 0, 'spot fill')
    b.add('BTC', 0, 19.98, 'hedge')
    again = Book(path)
    assert again.spot('BTC') == pytest.approx(0.1998)
    assert again.contracts('BTC') == pytest.approx(19.98)


def test_trend_moves_the_perp_to_target_and_flips_by_closing_first():
    sim = SimOKX(usdt=10_000)
    broker = CarryBroker(OKXClient(transport=sim))
    broker.account()
    book = Book()
    ex = Executor(broker, book, ExecConfig(), clock=Clock())
    ex.start_trend('BTC', 'BTC-USDT-SWAP', 5)
    ex.step(); ex.step()
    assert sim.positions['BTC-USDT-SWAP']['pos'] == pytest.approx(5)
    assert ex.start_trend('BTC', 'BTC-USDT-SWAP', -3)
    for _ in range(3):
        ex.step()
    assert sim.positions['BTC-USDT-SWAP']['pos'] == pytest.approx(-3)
    assert book.contracts('BTC') == pytest.approx(-3)
    reduce_only = [o for o in sim.orders.values() if o['reduceOnly']]
    assert len(reduce_only) == 1 and reduce_only[0]['sz'] == pytest.approx(5)


def test_a_slice_that_bounces_or_times_out_unfilled_is_retried_not_lost(desk):
    sim, broker, ex, clock, alerts = desk
    ex.start_enter('BTC', 'BTC-USDT', 'BTC-USDT-SWAP', 0.2)
    ex.step()
    first, = resting(sim)
    broker.cancel('BTC-USDT', first['ordId'])          # OKX bounces the post-only
    ex.step()
    ex.step()
    second, = resting(sim)                             # a new slice rests, same size
    assert second['sz'] == pytest.approx(0.1)
    clock.t += 200                                     # nobody hits it: slice timeout
    ex.step()
    ex.step()
    third, = resting(sim)
    assert third['sz'] == pytest.approx(0.1)
    for _ in range(4):                                 # now it fills, slice by slice
        for o in resting(sim):
            sim.fill_resting(o['ordId'])
        clock.t += 1
        ex.step()
    assert ex.works['BTC'].state == 'done'
    assert ex.book.spot('BTC') == pytest.approx(0.2 * (1 - 0.0008))   # the full size, not part


def test_float_dust_in_the_book_is_not_a_gap_and_never_unwinds_a_full_hedge(desk):
    sim, broker, ex, clock, alerts = desk
    enter(sim, ex, clock)
    ex.book.add('BTC', 0.0, -7.1e-15, 'float dust from many fills')
    assert ex.gap('BTC', 'BTC-USDT-SWAP') == 0
    ex.start_rehedge('BTC', 'BTC-USDT', 'BTC-USDT-SWAP')
    clock.t += 120
    ex.step()
    ex.step()
    assert ex.works['BTC'].state == 'done'
    assert ex.book.spot('BTC') > 0.19                       # nothing sold
    assert all(k != 'naked leg unwound' for k, _ in alerts)
