"""Reconcile the book with what OKX holds.

Rules (from the stat-arb desk, where each was paid for):
  - An account that cannot be read is UNKNOWN: nothing is concluded and
    nothing is done.
  - Until recovery has confirmed the book once, nothing is acted on.
  - A position the book cannot explain is reported, never closed.
  - A difference must be seen STRIKES times in a row before it is
    believed: one bad read never moves money.

What it does on a believed difference:
  - perp SHORTER than the book (auto-deleveraging, or closed on OKX's
    site): the book is brought down to OKX's truth and the desk alerts.
    If the lost-hedge rule is ON (off by default, approved 2026-11-30),
    the executor re-hedges, and sells the unhedged spot if that fails.
  - perp LONGER than the book: reported as unexplained. Never touched.
  - a LONG perp on the account: never the carry desk's (it only sells
    perps to open). Reported as unexplained, never booked, never touched.
  - spot coin LESS than the book: the book is brought down (coin we no
    longer hold cannot be sold) and the desk alerts.
  - spot coin MORE than the book: someone else's coin. Ignored.
"""

STRIKES = 3


class Reconciler:
    def __init__(self, broker, book, executor, pairs, rehedge=False, alert=None):
        self.broker = broker
        self.book = book
        self.executor = executor
        self.pairs = pairs                  # {coin: (spot_id, swap_id)}
        self.rehedge = rehedge              # lost-hedge rule: OFF by default
        self.alert = alert or (lambda k, t: None)
        self.complete = False               # recovery has confirmed the book
        self._strikes = {}
        self.report = {}

    def _strike(self, key, seen):
        n = self._strikes.get(key, 0) + 1 if seen else 0
        self._strikes[key] = n
        return n >= STRIKES

    def run(self):
        positions = self.broker.positions()
        balances = self.broker.balances()
        if positions is None or balances is None:
            self.report = {'state': 'unknown', 'why': 'OKX positions or balances could not be read'}
            return self.report
        issues, unexplained = [], []
        differs = False                     # any difference, believed or not yet
        for coin, (spot_id, swap_id) in self.pairs.items():
            if self.executor.busy(coin):
                continue                    # orders in flight: the book is moving
            ct_val = (self.broker.meta(swap_id) or {}).get('ct_val')
            okx_pos = positions.get(swap_id, {}).get('pos', 0.0)
            okx_short = max(-okx_pos, 0.0)          # the carry desk only ever holds a SHORT
            book_ct = self.book.contracts(coin)
            if book_ct < -1e-9:
                # The carry book can never be long. Only the bug fixed on
                # 2026-11-30 wrote this (it booked a LONG opened outside the
                # desk as the desk's own). Ledger only: no order is sent.
                self.book.add(coin, 0.0, -book_ct, note='correction: the carry book is never long')
                self.alert('book corrected', f'{coin}: the desk book showed {book_ct:g} contracts '
                                             '(a long it never opened); reset to 0')
                book_ct = 0.0
            if okx_pos > 1e-9:
                differs = True
                unexplained.append(f'{swap_id}: {okx_pos:g} contracts LONG that the desk did not open '
                                   f'(about {okx_pos * (ct_val or 0):g} {coin}); the desk will not touch it')
            diff_ct = okx_short - book_ct
            differs |= abs(diff_ct) > 1e-9
            if diff_ct < -1e-9 and self._strike(('perp-', coin), True):
                lost = min(-diff_ct, book_ct)       # never books below zero
                self.book.add(coin, 0.0, -lost, note='closed outside the desk (auto-deleveraging?)')
                issues.append(f'{coin}: {lost:g} contracts closed outside the desk')
                self.alert('lost hedge', f'{coin}: OKX holds {okx_short:g} contracts, the desk '
                                         f'had {book_ct:g}. The spot is now unhedged by '
                                         f'{lost * (ct_val or 0):.6f} {coin}.')
                if self.rehedge and self.complete:
                    self.executor.start_rehedge(coin, spot_id, swap_id)
            elif diff_ct >= -1e-9:
                self._strike(('perp-', coin), False)
            if diff_ct > 1e-9:
                unexplained.append(f'{swap_id}: {diff_ct:g} contracts short that the desk did not open')
            coin_bal = balances.get(coin, 0.0)
            book_spot = self.book.spot(coin)
            differs |= coin_bal < book_spot - 1e-9
            if coin_bal < book_spot - 1e-9 and self._strike(('spot-', coin), True):
                gone = book_spot - coin_bal
                self.book.add(coin, -gone, 0.0, note='spot no longer on the account')
                issues.append(f'{coin}: {gone:.8f} spot left the account outside the desk')
                self.alert('spot missing', f'{coin}: the account holds {coin_bal:.8f}, the desk '
                                           f'had bought {book_spot:.8f}.')
            elif coin_bal >= book_spot - 1e-9:
                self._strike(('spot-', coin), False)
        if not differs and not self.complete:
            self.complete = True            # the book matches OKX: recovery is done
        self.report = {'state': 'ok' if not issues and not unexplained else 'issues',
                       'complete': self.complete, 'issues': issues, 'unexplained': unexplained}
        return self.report
