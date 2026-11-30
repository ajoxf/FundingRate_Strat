"""The ONE module that sends orders, and only when the coordinator steps it.

judge.py decides; this executes. A test fails the build if any other
module places, amends or cancels an order.

Entry (approved 2026-11-30): the SPOT leg rests at the bid (post-only,
re-pegged as the bid moves); on every spot fill the PERP is shorted at
market, sized from the coin actually RECEIVED (OKX takes a spot buy's
fee in coin). A spot fill left without its hedge for longer than
LEG_GAP_SEC is unwound at market and reported: a leg never stands alone
past the cap.

Exit: the spot sells only coin this desk bought (never other coin on
the account) and the perp is bought back reduce-only. An URGENT exit
(kill, flatten, lost margin) takes both legs at market. No guard can
stop a close.

Non-blocking: start_*() queues the work; step() advances every queued
work item a little and never sleeps.
"""

import logging
import time
from dataclasses import dataclass, field

from .okx_api import OKXError

log = logging.getLogger(__name__)


@dataclass
class ExecConfig:
    slices: int = 2                 # entry/exit cut into this many resting orders
    slice_timeout_sec: float = 120  # a resting slice not filled by then is cancelled
    repeg_sec: float = 2.0          # re-check the touch this often
    leg_gap_sec: float = 5.0        # longest a spot fill may stand unhedged
    max_failures: int = 3           # perp refusals before the spot is unwound


@dataclass
class Work:
    kind: str                       # 'enter' | 'exit'
    coin: str
    spot: str
    perp: str
    target: float                   # coin to buy (enter) or sell (exit)
    urgent: bool = False
    done_coin: float = 0.0          # coin received (enter) or sold (exit)
    gross: float = 0.0              # coin bought or sold before fees: what slices count
    slice_no: int = 0
    order: dict = None              # the resting spot order
    order_filled: float = 0.0       # what of it we have already counted
    placed_at: float = 0.0
    last_peg: float = 0.0
    naked_since: float = None
    failures: int = 0
    state: str = 'working'          # 'working' | 'done' | 'failed'
    cap: float = None               # this work's own leg cap (re-hedge: 60 s)
    notes: list = field(default_factory=list)


class Executor:
    def __init__(self, broker, book, cfg=ExecConfig(), clock=time.time, alert=None):
        self.broker = broker
        self.book = book            # carrybook.Book: what this desk holds
        self.cfg = cfg
        self.clock = clock
        self.alert = alert or (lambda kind, text: log.warning('%s: %s', kind, text))
        self.works = {}             # coin -> Work

    def busy(self, coin):
        w = self.works.get(coin)
        return w is not None and w.state == 'working'

    # -- queueing ---------------------------------------------------------------

    def start_enter(self, coin, spot, perp, coin_qty):
        if self.busy(coin):
            return False
        self.works[coin] = Work('enter', coin, spot, perp, coin_qty)
        return True

    def start_rehedge(self, coin, spot, perp, cap_sec=60.0):
        """Lost hedge: short what the spot is missing; if that has not
        worked within cap_sec, sell the unhedged spot. Only the
        reconciler starts this, and only with the rule switched on."""
        if self.busy(coin):
            return False
        w = Work('rehedge', coin, spot, perp, 0.0)
        w.cap = cap_sec
        w.naked_since = self.clock()
        self.works[coin] = w
        return True

    def start_trend(self, coin, perp, target_contracts):
        """Trend sleeve (its own sub-account, its own book): move the perp
        to `target_contracts` (signed, long > 0) at market. A reduction is
        reduce-only; a flip closes first, then opens."""
        if self.busy(coin):
            return False
        self.works[coin] = Work('trend', coin, '', perp, float(target_contracts))
        return True

    def start_exit(self, coin, spot, perp, coin_qty=None, urgent=False):
        """Sell `coin_qty` (default: all this desk holds) and buy back the
        matching contracts. An urgent exit replaces any work in flight."""
        held = self.book.spot(coin)
        qty = held if coin_qty is None else min(coin_qty, held)
        current = self.works.get(coin)
        if current and current.state == 'working':
            if not urgent:
                return False
            self._cancel_resting(current)
        self.works[coin] = Work('exit', coin, spot, perp, qty, urgent=urgent)
        return True

    # -- stepping -------------------------------------------------------------

    def step(self):
        for w in list(self.works.values()):
            if w.state != 'working':
                continue
            try:
                if w.kind == 'enter':
                    self._step_enter(w)
                elif w.kind == 'trend':
                    self._step_trend(w)
                elif w.kind == 'rehedge':
                    self._hedge(w, self.clock())
                    if w.state == 'working' and w.naked_since is None:
                        w.state = 'done'
                else:
                    self._step_exit(w)
            except OKXError as e:            # in OKX's words, never swallowed
                w.notes.append(str(e))
                self.alert('order refused', f'{w.coin} {w.kind}: {e}')
                if w.kind == 'enter' and w.order is None and w.done_coin == 0:
                    w.state = 'failed'

    # -- entry --------------------------------------------------------------------

    def _slice_size(self, w):
        left = w.target - w.gross
        slices_left = max(1, self.cfg.slices - w.slice_no)
        return left / slices_left

    def _step_enter(self, w):
        now = self.clock()
        self._count_spot_fills(w)
        self._hedge(w, now)
        if w.state != 'working':
            return
        if w.order is None:
            left = w.target - w.gross
            m = self.broker.meta(w.spot)
            if left < (m['min'] if m else 0) or w.slice_no >= self.cfg.slices:
                if w.naked_since is None:
                    w.state = 'done'
                return
            book = self.broker.book(w.spot)
            if book is None:
                return                        # no price: wait, never guess
            qty = self._slice_size(w)
            w.order = self.broker.place(w.spot, 'buy', qty, 'post_only', price=book['bid'],
                                        cl_ord_id=self.broker.new_id('e'))
            w.order.update(size=qty, px=book['bid'])
            w.order_filled = 0.0
            w.placed_at = w.last_peg = now
            w.slice_no += 1
            return
        state = self.broker.order(w.spot, w.order['ord_id'])
        if state is None:
            return                            # unknown, not unfilled: look again next step
        if state['state'] in ('filled', 'canceled'):
            if state['filled'] <= 0:
                w.slice_no -= 1          # nothing filled (post-only bounce): try the slice again
            w.order = None
            return
        if now - w.placed_at > self.cfg.slice_timeout_sec:
            self._cancel_resting(w)
            return
        if now - w.last_peg >= self.cfg.repeg_sec:
            w.last_peg = now
            book = self.broker.book(w.spot)
            if book and book['bid'] != w.order['px']:
                self.broker.amend(w.spot, w.order['ord_id'], book['bid'])
                w.order['px'] = book['bid']

    def _count_spot_fills(self, w):
        """Count new fills on the resting spot order: coin RECEIVED (fee
        in coin taken off) for a buy, coin sold for a sell."""
        if w.order is None:
            return
        state = self.broker.order(w.spot, w.order['ord_id'])
        if state is None:
            return
        new = state['filled'] - w.order_filled
        if new <= 0:
            return
        # OKX reports the fee as a negative amount; for a spot buy it is in coin.
        fee_share = (state['fee'] * new / state['filled']) if state['filled'] else 0.0
        got = new + fee_share if w.kind == 'enter' else new
        w.order_filled = state['filled']
        w.gross += new
        w.done_coin += got
        sign = 1 if w.kind == 'enter' else -1
        self.book.add(w.coin, spot=sign * got, contracts=0.0,
                      note=f"spot {'buy' if sign > 0 else 'sell'} fill {state['ord_id']}")

    def gap(self, coin, perp):
        """Contracts to SELL (positive) or BUY BACK (negative) so the
        perp hedges exactly the spot this desk holds - the one invariant
        entry, exit and recovery all restore. None if unknown."""
        want = self.broker.contracts_for(perp, self.book.spot(coin))
        if want is None:
            return None
        # Rounded to the lot: float dust (7e-15 contracts) is not a gap, and
        # treating it as one would "unwind" a hedge that is complete.
        lot = self.broker.meta(perp)['lot']
        return round((want - self.book.contracts(coin)) / lot) * lot

    def _hedge(self, w, now):
        """Restore the invariant after spot fills: short what is unhedged."""
        g = self.gap(w.coin, w.perp)
        if g is None:
            return
        if g <= 0:
            w.naked_since = None
            return
        if w.naked_since is None:
            w.naked_since = now
        try:
            o = self.broker.place(w.perp, 'sell', g, 'market', cl_ord_id=self.broker.new_id('h'))
            st = self.broker.order(w.perp, o['ord_id'])
            if st and st['filled']:
                self.book.add(w.coin, spot=0.0, contracts=st['filled'],
                              note=f"hedge {o['ord_id']}")
            if (self.gap(w.coin, w.perp) or 0) <= 0:
                w.naked_since = None
        except OKXError as e:
            w.failures += 1
            w.notes.append(str(e))
            self.alert('hedge refused', f'{w.coin}: {e}')
        cap = w.cap if w.cap is not None else self.cfg.leg_gap_sec
        if w.naked_since is not None and (now - w.naked_since > cap
                                          or (w.cap is None and w.failures >= self.cfg.max_failures)):
            self._unwind_naked(w)

    def _unwind_naked(self, w):
        """The perp would not go on: sell the unhedged spot at market. A
        leg never stands alone past the cap."""
        self._cancel_resting(w)
        ct_val = self.broker.meta(w.perp)['ct_val']
        naked = self.book.spot(w.coin) - self.book.contracts(w.coin) * ct_val
        naked = float(self.broker._fmt(naked, self.broker.meta(w.spot)['lot'])) if naked > 0 else 0.0
        if naked > 0:
            self.broker.place(w.spot, 'sell', naked, 'market', cl_ord_id=self.broker.new_id('u'))
            self.book.add(w.coin, spot=-naked, contracts=0.0, note='unwind naked spot')
            w.done_coin -= naked
        self.alert('naked leg unwound',
                   f'{w.coin}: perp hedge failed ({"; ".join(w.notes[-2:])}); '
                   f'sold {naked:.8f} {w.coin} spot at market')
        w.naked_since = None
        w.state = 'failed'

    # -- trend ------------------------------------------------------------------

    def _step_trend(self, w):
        m = self.broker.meta(w.perp)
        cur = self.book.contracts(w.coin)
        d = w.target - cur
        if m is None or abs(d) < m['lot']:
            w.state = 'done'
            return
        if cur and (d > 0) != (cur > 0):            # reducing or flipping: close first
            qty = min(abs(d), abs(cur))
            side = 'sell' if cur > 0 else 'buy'
            o = self.broker.place(w.perp, side, qty, 'market', reduce_only=True,
                                  cl_ord_id=self.broker.new_id('t'))
            st = self.broker.order(w.perp, o['ord_id'])
            if st and st['filled']:
                self.book.add(w.coin, 0.0, -st['filled'] if cur > 0 else st['filled'],
                              note=f"trend reduce {o['ord_id']}")
            return
        side = 'buy' if d > 0 else 'sell'
        o = self.broker.place(w.perp, side, abs(d), 'market', cl_ord_id=self.broker.new_id('t'))
        st = self.broker.order(w.perp, o['ord_id'])
        if st and st['filled']:
            self.book.add(w.coin, 0.0, st['filled'] if d > 0 else -st['filled'],
                          note=f"trend {side} {o['ord_id']}")

    # -- exit -------------------------------------------------------------------

    def _step_exit(self, w):
        if w.urgent:
            return self._exit_now(w)
        now = self.clock()
        self._count_spot_fills(w)
        self._buy_back(w)
        if w.state != 'working':
            return
        if w.order is None:
            left = w.target - w.gross
            m = self.broker.meta(w.spot)
            if left < (m['min'] if m else 0) or w.slice_no >= self.cfg.slices:
                self._buy_back(w, final=self.book.spot(w.coin) < (m['min'] if m else 0))
                w.state = 'done'
                return
            book = self.broker.book(w.spot)
            if book is None:
                return
            qty = min(self._slice_size(w), self.book.spot(w.coin))
            w.order = self.broker.place(w.spot, 'sell', qty, 'post_only', price=book['ask'],
                                        cl_ord_id=self.broker.new_id('x'))
            w.order.update(size=qty, px=book['ask'])
            w.order_filled = 0.0
            w.placed_at = w.last_peg = now
            w.slice_no += 1
            return
        state = self.broker.order(w.spot, w.order['ord_id'])
        if state is None:
            return
        if state['state'] in ('filled', 'canceled'):
            if state['filled'] <= 0:
                w.slice_no -= 1          # nothing filled (post-only bounce): try the slice again
            w.order = None
            return
        if now - w.placed_at > self.cfg.slice_timeout_sec:
            self._cancel_resting(w)
        elif now - w.last_peg >= self.cfg.repeg_sec:
            w.last_peg = now
            book = self.broker.book(w.spot)
            if book and book['ask'] != w.order['px']:
                self.broker.amend(w.spot, w.order['ord_id'], book['ask'])
                w.order['px'] = book['ask']

    def _buy_back(self, w, final=False):
        """Restore the invariant after spot sales: buy back the contracts
        the remaining spot no longer needs (all of them when nothing is
        left). Reduce-only: it can never open a long."""
        held_ct = self.book.contracts(w.coin)
        if held_ct <= 0:
            return
        g = self.gap(w.coin, w.perp)
        if g is None:
            return
        want = held_ct if final or self.book.spot(w.coin) <= 0 else -g
        if want <= 0:
            return
        o = self.broker.place(w.perp, 'buy', want, 'market', reduce_only=True,
                              cl_ord_id=self.broker.new_id('b'))
        st = self.broker.order(w.perp, o['ord_id'])
        if st and st['filled']:
            self.book.add(w.coin, spot=0.0, contracts=-st['filled'],
                          note=f"buy back {o['ord_id']}")

    def _exit_now(self, w):
        """Kill / flatten: both legs at market, never re-checked, never
        held back by a guard. The PERP goes first: if OKX refuses it, the
        spot is kept too (selling it would leave a naked short) and the
        close is tried again on the next step - it is never dropped."""
        self._cancel_resting(w)
        ct = self.book.contracts(w.coin)
        if ct > 0:
            try:
                self.broker.place(w.perp, 'buy', ct, 'market', reduce_only=True,
                                  cl_ord_id=self.broker.new_id('k'))
                self.book.add(w.coin, spot=0.0, contracts=-ct, note='urgent close perp')
            except OKXError as e:
                w.notes.append(str(e))
                self.alert('close refused', f'{w.coin} perp: {e} - retrying; spot kept as its hedge')
                return
        held = self.book.spot(w.coin)
        m = self.broker.meta(w.spot)
        qty = float(self.broker._fmt(held, m['lot'])) if m else held
        if m and qty < m['min']:
            if held > 0:
                w.notes.append(f'{held:.8f} {w.coin} left: below OKX minimum order size')
            w.state = 'done'
            return
        try:
            self.broker.place(w.spot, 'sell', qty, 'market', cl_ord_id=self.broker.new_id('k'))
            self.book.add(w.coin, spot=-qty, contracts=0.0, note='urgent close spot')
            w.state = 'done'
        except OKXError as e:
            w.notes.append(str(e))
            self.alert('close refused', f'{w.coin} spot: {e} - retrying')

    def _cancel_resting(self, w):
        if w.order is None:
            return
        filled_before = w.order_filled
        try:
            self.broker.cancel(w.spot, w.order['ord_id'])
        except OKXError as e:
            w.notes.append(str(e))            # already filled or gone; the count reads it
        self._count_spot_fills(w)
        if w.order_filled <= 0 and filled_before <= 0 and w.state == 'working' and not w.urgent:
            w.slice_no -= 1              # timed out unfilled: the slice is tried again, not lost
        w.order = None
