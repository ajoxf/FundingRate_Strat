"""The reconciler: unknown is not flat, nothing moves before recovery,
nothing unexplained is touched, and one bad read never moves money."""

import pytest

from carrydesk.broker import CarryBroker
from carrydesk.carrybook import Book
from carrydesk.carry_sim import SimOKX
from carrydesk.carryexec import ExecConfig, Executor
from carrydesk.okx_api import OKXClient
from carrydesk.reconcile import STRIKES, Reconciler

PAIRS = {'BTC': ('BTC-USDT', 'BTC-USDT-SWAP')}


class Clock:
    t = 0.0

    def __call__(self):
        return self.t


def hedged_desk(rehedge=False):
    sim = SimOKX(usdt=50_000)
    broker = CarryBroker(OKXClient(transport=sim))
    broker.account()
    book = Book()
    clock = Clock()
    alerts = []
    ex = Executor(broker, book, ExecConfig(), clock=clock, alert=lambda k, t: alerts.append(k))
    broker.place('BTC-USDT', 'buy', 0.2, 'market')
    book.add('BTC', 0.2 * (1 - 0.001), 0, 'buy')
    broker.place('BTC-USDT-SWAP', 'sell', 19.98, 'market')
    book.add('BTC', 0, 19.98, 'hedge')
    rec = Reconciler(broker, book, ex, PAIRS, rehedge=rehedge, alert=lambda k, t: alerts.append(k))
    return sim, broker, book, ex, rec, alerts, clock


def adl(sim, contracts):
    """OKX auto-deleverages part of our short."""
    sim.positions['BTC-USDT-SWAP']['pos'] += contracts


def test_a_matching_book_completes_recovery():
    *_, rec, alerts, _ = hedged_desk()
    assert rec.run() == {'state': 'ok', 'complete': True, 'issues': [], 'unexplained': []}
    assert alerts == []


def test_an_unreadable_account_concludes_nothing():
    sim, broker, book, ex, rec, alerts, _ = hedged_desk()
    sim.unreadable.add('/api/v5/account/positions')
    for _ in range(STRIKES + 2):
        assert rec.run()['state'] == 'unknown'
    assert book.contracts('BTC') == pytest.approx(19.98)
    assert not rec.complete


def test_one_bad_read_never_moves_the_book():
    sim, broker, book, ex, rec, alerts, _ = hedged_desk()
    rec.run()
    adl(sim, 5)
    for _ in range(STRIKES - 1):
        rec.run()
    assert book.contracts('BTC') == pytest.approx(19.98)       # not yet believed
    rec.run()
    assert book.contracts('BTC') == pytest.approx(14.98)       # believed on the 3rd
    assert 'lost hedge' in alerts


def test_a_lost_hedge_is_only_alerted_while_the_rule_is_off():
    sim, broker, book, ex, rec, alerts, _ = hedged_desk(rehedge=False)
    rec.run()
    adl(sim, 5)
    for _ in range(STRIKES):
        rec.run()
    assert not ex.works                                         # control: nothing sent
    assert sim.positions['BTC-USDT-SWAP']['pos'] == pytest.approx(-14.98)


def test_with_the_rule_on_the_hedge_is_put_back():
    sim, broker, book, ex, rec, alerts, _ = hedged_desk(rehedge=True)
    rec.run()
    adl(sim, 5)
    for _ in range(STRIKES):
        rec.run()
    ex.step()
    assert sim.positions['BTC-USDT-SWAP']['pos'] == pytest.approx(-19.98)
    assert book.contracts('BTC') == pytest.approx(19.98)
    assert ex.works['BTC'].state == 'done'


def test_if_the_rehedge_fails_for_60s_the_unhedged_spot_is_sold():
    sim, broker, book, ex, rec, alerts, clock = hedged_desk(rehedge=True)
    rec.run()
    adl(sim, 5)
    sim.refuse_inst['BTC-USDT-SWAP'] = ('51004', 'Order amount exceeds current tier limit.')
    for _ in range(STRIKES):
        rec.run()
    ex.step()
    clock.t += 30
    ex.step()
    assert ex.works['BTC'].state == 'working'                   # inside 60 s: keeps trying
    clock.t += 31
    ex.step()
    assert ex.works['BTC'].state == 'failed'
    # Now hedged again: the spot left matches the contracts left.
    assert book.spot('BTC') == pytest.approx(book.contracts('BTC') * 0.01, abs=1e-4)


def test_no_rehedge_before_recovery_is_complete():
    sim, broker, book, ex, rec, alerts, _ = hedged_desk(rehedge=True)
    adl(sim, 5)                                                 # wrong from the first read
    for _ in range(STRIKES):
        rec.run()
    assert not rec.complete
    assert not ex.works


def test_an_unexplained_short_is_reported_and_never_touched():
    sim, broker, book, ex, rec, alerts, _ = hedged_desk()
    adl(sim, -7)                                                # 7 more contracts short
    for _ in range(STRIKES + 1):
        r = rec.run()
    assert r['unexplained'] and 'did not open' in r['unexplained'][0]
    assert sim.positions['BTC-USDT-SWAP']['pos'] == pytest.approx(-26.98)
    assert not ex.works


def long_outside(sim, contracts):
    """Someone opens a LONG perp on OKX's site, on an account the desk holds nothing on."""
    sim.positions['BTC-USDT-SWAP'] = {'pos': contracts, 'avgPx': 60_000.0}


def flat_desk():
    sim = SimOKX(usdt=10_000)
    broker = CarryBroker(OKXClient(transport=sim))
    broker.account()
    book, alerts = Book(), []
    ex = Executor(broker, book, ExecConfig(), clock=Clock(), alert=lambda k, t: alerts.append(k))
    rec = Reconciler(broker, book, ex, PAIRS, alert=lambda k, t: alerts.append(k))
    return sim, book, rec, alerts


def test_a_long_perp_opened_outside_is_never_booked_as_the_desks():
    sim, book, rec, alerts = flat_desk()
    long_outside(sim, 50.96)
    for _ in range(STRIKES + 2):
        r = rec.run()
    assert book.contracts('BTC') == 0                     # was -50.96 before the fix
    assert any('LONG that the desk did not open' in u for u in r['unexplained'])
    assert sim.positions['BTC-USDT-SWAP']['pos'] == 50.96  # untouched
    assert not rec.complete                               # an unexplained position blocks recovery


def test_control_a_short_closed_outside_is_still_booked_down():
    sim, broker, book, ex, rec, alerts, _ = hedged_desk()
    adl(sim, 5)
    for _ in range(STRIKES):
        rec.run()
    assert book.contracts('BTC') == pytest.approx(14.98)


def test_a_short_flipped_to_long_books_down_to_zero_not_below():
    sim, broker, book, ex, rec, alerts, _ = hedged_desk()
    adl(sim, 19.98 + 10)                                  # the short gone AND a long beside it
    for _ in range(STRIKES):
        r = rec.run()
    assert book.contracts('BTC') == pytest.approx(0)
    assert any('LONG' in u for u in r['unexplained'])


def test_a_book_left_long_by_the_old_bug_is_corrected_without_an_order():
    sim, book, rec, alerts = flat_desk()
    long_outside(sim, 50.96)
    book.add('BTC', 0.0, -50.96, 'closed outside the desk (auto-deleveraging?)')   # what the bug wrote
    orders = len(sim.orders) if hasattr(sim, 'orders') else None
    rec.run()
    assert book.contracts('BTC') == 0
    assert 'book corrected' in alerts
    assert sim.positions['BTC-USDT-SWAP']['pos'] == 50.96
    if orders is not None:
        assert len(sim.orders) == orders
