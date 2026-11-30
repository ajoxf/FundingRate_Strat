"""The carry desk's OKX broker. The ONLY module that imports okx_api.

Conventions carried from the stat-arb desk, all tested:
  - A read that fails returns None: UNKNOWN, never "flat" or "no
    orders". Code that treats None as empty would sweep a live account
    clean in its own report while the money sits at the broker.
  - A refusal raises OKXError carrying OKX's own words
    ("51008 Insufficient USDT balance"), never "check the log".
  - Every order carries our clOrdId prefix, so a sweep or a reconcile
    touches ours and nothing else on the account.
  - Spot is traded in `cash` mode: nothing is ever borrowed.
  - Perp closes are reduce-only: they can shrink the position and can
    never open the opposite side.
  - No order ever carries a stop or a take-profit attached at OKX.
"""

import itertools
import logging
import threading
import time

from .okx_api import OKXClient, OKXError

log = logging.getLogger(__name__)

PREFIX = 'cy'          # clOrdId prefix: ours
TAG = 'carrydesk'
FUNDING_BILL = '8'


class CarryBroker:
    def __init__(self, client: OKXClient, prefix=PREFIX):
        self.client = client
        self.prefix = prefix
        self._meta = {}
        self._seq = itertools.count(1)
        self._lock = threading.Lock()
        self.pos_mode = None
        self.auto_loan = None
        #: 'cash' until OKX says this account trades spot only in 'cross'
        #: (multi-currency margin); then 'cross', with auto-borrow OFF.
        self.spot_mode = 'cash'
        self._calls = []          # (ts, ok) of recent requests, for the error rate

    # -- ids ------------------------------------------------------------------

    def new_id(self, kind='x'):
        """clOrdId: our prefix, a kind letter, ms clock and a counter.
        Alphanumeric and at most 32 characters, as OKX requires."""
        with self._lock:
            n = next(self._seq)
        return f'{self.prefix}{kind}{int(time.time() * 1000)}{n:04d}'[:32]

    def is_ours(self, cl_ord_id):
        return bool(cl_ord_id) and str(cl_ord_id).startswith(self.prefix)

    # -- reads that may be unknown -------------------------------------------

    def _note(self, ok):
        now = time.time()
        self._calls.append((now, ok))
        self._calls = [c for c in self._calls if now - c[0] < 60]

    def error_rate(self):
        """Share of OKX requests that failed in the last minute, or None."""
        if len(self._calls) < 10:
            return None
        return sum(1 for _, ok in self._calls if not ok) / len(self._calls)

    def _read(self, path, params=None, private=True):
        try:
            rows = self.client.request('GET', path, params=params, private=private)
            self._note(True)
            return rows
        except OKXError as e:
            self._note(False)
            log.warning('OKX read %s failed: %s', path, e)
            return None

    def meta(self, inst):
        """Tick, lot, minimum and contract value; cached for the session."""
        if inst not in self._meta:
            kind = 'SWAP' if inst.endswith('-SWAP') else 'SPOT'
            rows = self._read('/api/v5/public/instruments',
                              {'instType': kind, 'instId': inst}, private=False)
            if not rows:
                return None
            r = rows[0]
            self._meta[inst] = {
                'type': r['instType'], 'base': r.get('baseCcy') or inst.split('-')[0],
                'tick': float(r['tickSz']), 'lot': float(r['lotSz']),
                'min': float(r['minSz']),
                'ct_val': float(r['ctVal']) if r.get('ctVal') else None,
            }
        return self._meta[inst]

    def account(self):
        rows = self._read('/api/v5/account/config')
        if not rows:
            return None
        r = rows[0]
        self.pos_mode = r.get('posMode')
        self.auto_loan = r.get('autoLoan') in (True, 'true')
        return {'acct_lv': str(r.get('acctLv')), 'pos_mode': r.get('posMode'),
                'auto_loan': r.get('autoLoan') in (True, 'true'), 'level': r.get('level'),
                'uid': r.get('uid')}

    def account_problems(self):
        """What would stop carry trading safely on this account, in OKX's
        terms. None when the account could not be read."""
        a = self.account()
        if a is None:
            return None
        out = []
        if a['acct_lv'] not in ('3', '4'):
            out.append(f"account mode acctLv={a['acct_lv']}: carry needs multi-currency (3) "
                       'or portfolio margin (4) so spot counts as collateral for the short')
        if a['auto_loan']:
            out.append('autoLoan is ON: turn it off so a shortfall can never borrow')
        return out

    def balances(self):
        rows = self._read('/api/v5/account/balance')
        if rows is None:
            return None
        return {d['ccy']: float(d.get('cashBal') or 0) for d in rows[0].get('details', [])}

    def equity(self):
        rows = self._read('/api/v5/account/balance')
        if not rows:
            return None
        r = rows[0]
        ratio = r.get('mgnRatio')
        return {'total_eq': float(r['totalEq']),
                'margin_ratio': float(ratio) if ratio not in (None, '') else None}

    def positions(self):
        """{instId: {'pos': signed contracts, 'avg', 'upl'}} or None."""
        rows = self._read('/api/v5/account/positions', {'instType': 'SWAP'})
        if rows is None:
            return None
        out = {}
        for r in rows:
            pos = float(r.get('pos') or 0)
            if r.get('posSide') == 'short' and pos > 0:
                pos = -pos                     # long/short mode reports size unsigned
            if pos:
                out[r['instId']] = {'pos': pos, 'avg': float(r.get('avgPx') or 0),
                                    'upl': float(r.get('upl') or 0)}
        return out

    def fees(self, inst_type):
        """(maker, taker) as positive costs at this account's tier, or None."""
        params = {'instType': inst_type}
        if inst_type == 'SWAP':
            params['instFamily'] = 'BTC-USDT'
        rows = self._read('/api/v5/account/trade-fee', params)
        if not rows:
            return None
        r = rows[0]
        return -float(r['maker']), -float(r['taker'])

    def book(self, inst):
        rows = self._read('/api/v5/market/books', {'instId': inst, 'sz': '5'}, private=False)
        if not rows:
            return None
        b = rows[0]
        bids = [(float(p), float(q)) for p, q, *_ in b.get('bids', [])]
        asks = [(float(p), float(q)) for p, q, *_ in b.get('asks', [])]
        if not bids or not asks or bids[0][0] >= asks[0][0]:
            return None
        return {'bid': bids[0][0], 'ask': asks[0][0], 'bids': bids, 'asks': asks,
                'ts': int(b.get('ts') or 0)}

    def funding(self, inst):
        rows = self._read('/api/v5/public/funding-rate', {'instId': inst}, private=False)
        if not rows:
            return None
        r = rows[0]
        nxt, prev = int(r['fundingTime']), int(r.get('prevFundingTime') or 0)
        return {'rate': float(r['fundingRate']), 'next_ms': nxt, 'prev_ms': prev,
                'interval_h': (nxt - prev) / 3_600_000 if prev else None}

    def funding_history(self, inst, n=100):
        """Settled funding rates, oldest first, or None."""
        rows = self._read('/api/v5/public/funding-rate-history',
                          {'instId': inst, 'limit': str(n)}, private=False)
        if rows is None:
            return None
        return [float(r.get('realizedRate') or r['fundingRate'])
                for r in sorted(rows, key=lambda r: int(r['fundingTime']))]

    def daily_closes(self, inst, n=100):
        """Confirmed daily closes (00:00 UTC bars), oldest first, or None."""
        rows = self._read('/api/v5/market/history-candles',
                          {'instId': inst, 'bar': '1Dutc', 'limit': str(n)}, private=False)
        if rows is None:
            return None
        return [float(r[4]) for r in sorted(rows, key=lambda r: int(r[0]))
                if str(r[8] if len(r) > 8 else '1') == '1']

    def transfers_open(self, coins=('BTC', 'ETH', 'USDT')):
        """{coin: (can_deposit, can_withdraw)} or None."""
        rows = self._read('/api/v5/asset/currencies')
        if rows is None:
            return None
        out = {}
        for r in rows:
            if r['ccy'] in coins:
                d, w = out.get(r['ccy'], (False, False))
                out[r['ccy']] = (d or r.get('canDep') in (True, 'true'),
                                 w or r.get('canWd') in (True, 'true'))
        return out

    def clock_offset(self):
        try:
            return self.client.sync_clock()
        except OKXError:
            return None

    # -- orders: these RAISE in OKX's words ---------------------------------

    def place(self, inst, side, size, kind, price=None, reduce_only=False, cl_ord_id=None):
        """Place one order. size: coin for spot, contracts for perps.
        kind: 'post_only' (rest, maker only), 'limit', 'ioc' or 'market'.
        Returns {'ord_id', 'cl_ord_id'}."""
        m = self.meta(inst)
        if m is None:
            raise OKXError(f'{inst}: instrument details could not be read from OKX')
        body = {'instId': inst, 'side': side, 'ordType': kind, 'tag': TAG,
                'clOrdId': cl_ord_id or self.new_id(),
                'sz': self._fmt(size, m['lot'])}
        if m['type'] == 'SPOT':
            body['tdMode'] = self.spot_mode    # 'cash': never borrow
            if kind == 'market':
                body['tgtCcy'] = 'base_ccy'    # a market BUY is sized in coin, not USDT
        else:
            body['tdMode'] = 'cross'
            if self.pos_mode == 'long_short_mode':
                body['posSide'] = 'short'      # carry's perp is always the short
            if reduce_only:
                body['reduceOnly'] = True
        if price is not None:
            body['px'] = self._fmt(price, m['tick'])
        try:
            rows = self.client.request('POST', '/api/v5/trade/order', body=body)
        except OKXError as e:
            if m['type'] == 'SPOT' and body['tdMode'] == 'cash' and self._cash_refused(e):
                # Multi-currency margin trades spot in 'cross'. That is only
                # safe with auto-borrow OFF: then a shortfall is refused, never
                # borrowed. Read it fresh; refuse rather than guess.
                self.account()
                if self.auto_loan is not False:
                    raise OKXError(f'{e} - and auto-borrow is not confirmed OFF, so the desk will '
                                   f'not trade spot in cross mode: turn auto-borrow off', e.code, e.s_code)
                log.warning('OKX refused spot tdMode=cash (%s); using cross with auto-borrow off', e)
                self.spot_mode = 'cross'
                body['tdMode'] = 'cross'
                rows = self.client.request('POST', '/api/v5/trade/order', body=body)
            else:
                raise
        return {'ord_id': rows[0]['ordId'], 'cl_ord_id': body['clOrdId']}

    @staticmethod
    def _cash_refused(e):
        text = str(e).lower()
        return (e.s_code in ('51000', '51010') or e.code in ('51000', '51010')) and \
            ('tdmode' in text or 'account mode' in text or 'trade mode' in text)

    def amend(self, inst, ord_id, price):
        m = self.meta(inst)
        self.client.request('POST', '/api/v5/trade/amend-order',
                            body={'instId': inst, 'ordId': ord_id,
                                  'newPx': self._fmt(price, m['tick'])})

    def cancel(self, inst, ord_id):
        """True once the order is gone; OKXError if OKX refuses."""
        self.client.request('POST', '/api/v5/trade/cancel-order',
                            body={'instId': inst, 'ordId': ord_id})
        return True

    def order(self, inst, ord_id=None, cl_ord_id=None):
        """{'state','filled','avg','fee','fee_ccy'} or None (unknown).
        filled is in coin for spot, contracts for perps."""
        params = {'instId': inst}
        if ord_id:
            params['ordId'] = ord_id
        else:
            params['clOrdId'] = cl_ord_id
        rows = self._read('/api/v5/trade/order', params)
        if not rows:
            return None
        r = rows[0]
        return {'ord_id': r['ordId'], 'state': r['state'],
                'filled': float(r.get('accFillSz') or 0),
                'avg': float(r.get('avgPx') or 0) or None,
                'fee': float(r.get('fee') or 0), 'size': float(r.get('sz') or 0)}

    def pending(self):
        """Our working orders, or None when they could not be read."""
        rows = self._read('/api/v5/trade/orders-pending')
        if rows is None:
            return None
        return [{'inst': r['instId'], 'ord_id': r['ordId'], 'cl_ord_id': r.get('clOrdId'),
                 'side': r['side'], 'px': r.get('px')}
                for r in rows if self.is_ours(r.get('clOrdId'))]

    def sweep(self):
        """Cancel every working order of OURS (and only ours). Returns
        (cancelled, refusals) or None when the orders could not be read."""
        working = self.pending()
        if working is None:
            return None
        done, refused = [], []
        for o in working:
            try:
                self.cancel(o['inst'], o['ord_id'])
                done.append(o['ord_id'])
            except OKXError as e:
                refused.append((o['ord_id'], str(e)))
        return done, refused

    # -- records: fills and bills, paged -------------------------------------

    def _paged(self, path, params, pages=20):
        out, after = [], None
        for _ in range(pages):
            p = dict(params, limit='100')
            if after:
                p['after'] = after
            rows = self._read(path, p)
            if rows is None:
                return None if not out else out
            out += rows
            if len(rows) < 100:
                break
            after = rows[-1]['billId']
        return out

    def fills(self):
        """Our fills, newest first, with OKX's own fee and fee currency."""
        rows = self._paged('/api/v5/trade/fills-history', {'instType': 'SPOT'})
        swap = self._paged('/api/v5/trade/fills-history', {'instType': 'SWAP'})
        if rows is None or swap is None:
            return None
        return [r for r in rows + swap if self.is_ours(r.get('clOrdId'))]

    def funding_bills(self):
        return self._paged('/api/v5/account/bills', {'type': FUNDING_BILL})

    # -- sizes ----------------------------------------------------------------

    @staticmethod
    def _fmt(value, step):
        """Round DOWN to the step and print without float dust."""
        n = int(float(value) / step + 1e-9)
        decimals = max(0, len(f'{step:.10f}'.rstrip('0').split('.')[1]))
        return f'{n * step:.{decimals}f}'

    def contracts_for(self, inst, coin_qty):
        """How many contracts hedge `coin_qty`, rounded DOWN to the lot."""
        m = self.meta(inst)
        if m is None or not m['ct_val']:
            return None
        raw = coin_qty / m['ct_val']
        return int(raw / m['lot'] + 1e-9) * m['lot']
