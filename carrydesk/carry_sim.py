"""A simulated OKX for tests and demos: spot (cash), USDT perps (cross),
funding, fills and bills. Plugged into OKXClient as `transport`, so the
broker's code path is the one it runs against OKX, down to the envelope.

What it models because carry depends on it:
  - a spot BUY's fee is taken in the COIN received, a SELL's in USDT;
  - spot in `cash` mode borrows nothing: an under-funded order is refused
    (51008) and a sell of coin not held is refused;
  - perps in net position mode; `reduceOnly` can only reduce (51169);
  - funding settles into USDT and into the bills (type 8);
  - post-only orders that would cross are cancelled, as OKX does;
  - any request can be made to fail once, in OKX's own words.
"""

import itertools
import time

INSTRUMENTS = {
    'BTC-USDT': {'instType': 'SPOT', 'baseCcy': 'BTC', 'tickSz': 0.1,
                 'lotSz': 0.00000001, 'minSz': 0.00001, 'ctVal': None},
    'ETH-USDT': {'instType': 'SPOT', 'baseCcy': 'ETH', 'tickSz': 0.01,
                 'lotSz': 0.000001, 'minSz': 0.0001, 'ctVal': None},
    'BTC-USDT-SWAP': {'instType': 'SWAP', 'baseCcy': 'BTC', 'tickSz': 0.1,
                      'lotSz': 0.01, 'minSz': 0.01, 'ctVal': 0.01},
    'ETH-USDT-SWAP': {'instType': 'SWAP', 'baseCcy': 'ETH', 'tickSz': 0.01,
                      'lotSz': 0.01, 'minSz': 0.01, 'ctVal': 0.1},
}
FEES = {  # (maker, taker) as positive costs
    'standard': {'SPOT': (0.0008, 0.0010), 'SWAP': (0.0002, 0.0005)},
    'VIP4': {'SPOT': (0.0003, 0.00045), 'SWAP': (0.00008, 0.00027)},
}


def _ok(rows):
    return {'code': '0', 'msg': '', 'data': rows}


def _refuse(s_code, s_msg, rows=None):
    row = dict(rows or {})
    row.update({'sCode': s_code, 'sMsg': s_msg})
    return {'code': '1', 'msg': 'Operation failed.', 'data': [row]}


def ord_type_of(body):
    return body.get('ordType')


class SimOKX:
    def __init__(self, usdt=50_000.0, tier='standard', pos_mode='net_mode',
                 acct_lv='3', prices=None):
        self.balances = {'USDT': float(usdt)}
        self.tier = tier
        self.pos_mode = pos_mode
        self.acct_lv = acct_lv
        self.mid = dict(prices or {'BTC-USDT': 60_000.0, 'BTC-USDT-SWAP': 59_975.0,
                                   'ETH-USDT': 1_670.0, 'ETH-USDT-SWAP': 1_669.4})
        self.positions = {}       # instId -> {'pos': signed contracts, 'avgPx'}
        self.orders = {}          # ordId -> order
        self.fills, self.bills = [], []
        self.fail_once = {}       # path -> (sCode, sMsg)
        self.unreadable = set()   # paths that answer with an outage
        self.taker_liquidity = None   # cap on how much a taker order can fill
        self.refuse_inst = {}         # instId -> (sCode, sMsg): every new order refused
        self.funding_rate = {'BTC-USDT-SWAP': 0.00005, 'ETH-USDT-SWAP': 0.00004}
        self.now_ms = int(time.time() * 1000)
        self.deposits_open = True
        self.perm = 'read_only,trade'
        self.spot_td_mode = 'cash'       # set 'cross' to act as a multi-currency account
        self.auto_loan = False
        self.settled = {'BTC-USDT-SWAP': [0.00005] * 30, 'ETH-USDT-SWAP': [0.00004] * 30}
        self.closes = {}              # instId -> [daily closes], oldest first
        self._ids = itertools.count(1000)

    # -- the market ---------------------------------------------------------

    def tick(self, inst):
        return INSTRUMENTS[inst]['tickSz']

    def touch(self, inst):
        m, t = self.mid[inst], self.tick(inst)
        bid = round(round((m - t / 2) / t) * t, 10)
        return bid, round(bid + t, 10)

    def set_mid(self, inst, price):
        self.mid[inst] = float(price)
        self._match_resting()

    def settle_funding(self, inst, rate=None):
        rate = self.funding_rate[inst] if rate is None else rate
        p = self.positions.get(inst)
        if not p or not p['pos']:
            return 0.0
        notional = -p['pos'] * INSTRUMENTS[inst]['ctVal'] * self.mid[inst]
        pay = notional * rate          # a short (pos < 0) receives positive funding
        self.balances['USDT'] += pay
        self.bills.append({'billId': str(next(self._ids)), 'type': '8',
                           'instId': inst, 'ccy': 'USDT', 'balChg': str(pay),
                           'ts': str(self.now_ms)})
        return pay

    # -- dispatch -----------------------------------------------------------

    def __call__(self, method, path, params, body):
        if path in self.unreadable:
            return {'code': '50001', 'msg': 'Service temporarily unavailable', 'data': []}
        if path in self.fail_once:
            s_code, s_msg = self.fail_once.pop(path)
            return _refuse(s_code, s_msg)
        route = {
            ('GET', '/api/v5/public/time'): lambda: _ok([{'ts': str(self.now_ms)}]),
            ('GET', '/api/v5/public/instruments'): lambda: self._instruments(params),
            ('GET', '/api/v5/market/books'): lambda: self._books(params),
            ('GET', '/api/v5/public/funding-rate'): lambda: self._funding(params),
            ('GET', '/api/v5/public/funding-rate-history'): lambda: _ok([
                {'instId': params['instId'], 'fundingRate': str(r), 'realizedRate': str(r),
                 'fundingTime': str(self.now_ms - (len(self.settled[params['instId']]) - i) * 28_800_000)}
                for i, r in enumerate(self.settled.get(params['instId'], []))][::-1]),
            ('GET', '/api/v5/market/history-candles'): lambda: _ok([
                [str(self.now_ms - (len(c) - i) * 86_400_000), str(x), str(x), str(x), str(x),
                 '0', '0', '0', '1'] for i, x in enumerate(c)][::-1])
                if (c := self.closes.get(params['instId'])) is not None else _ok([]),
            ('GET', '/api/v5/account/config'): lambda: _ok([{
                'acctLv': self.acct_lv, 'posMode': self.pos_mode, 'autoLoan': self.auto_loan,
                'uid': '42', 'perm': self.perm, 'level': 'Lv1' if self.tier == 'standard' else 'Lv5'}]),
            ('GET', '/api/v5/account/balance'): self._balance,
            ('GET', '/api/v5/account/positions'): self._positions,
            ('GET', '/api/v5/account/trade-fee'): lambda: self._fee(params),
            ('GET', '/api/v5/asset/currencies'): lambda: _ok([
                {'ccy': c, 'chain': f'{c}-x', 'canDep': self.deposits_open,
                 'canWd': self.deposits_open} for c in ('BTC', 'ETH', 'USDT')]),
            ('POST', '/api/v5/trade/order'): lambda: self._place(body),
            ('POST', '/api/v5/trade/amend-order'): lambda: self._amend(body),
            ('POST', '/api/v5/trade/cancel-order'): lambda: self._cancel(body),
            ('GET', '/api/v5/trade/order'): lambda: self._get_order(params),
            ('GET', '/api/v5/trade/orders-pending'): lambda: _ok(
                [self._row(o) for o in self.orders.values() if o['state'] in ('live', 'partially_filled')]),
            ('GET', '/api/v5/trade/fills-history'): lambda: self._page(self.fills, params),
            ('GET', '/api/v5/account/bills'): lambda: self._page(self.bills, params),
        }.get((method, path))
        if route is None:
            return {'code': '50000', 'msg': f'sim has no {method} {path}', 'data': []}
        return route()

    # -- public -------------------------------------------------------------

    def _instruments(self, params):
        rows = []
        for inst, m in INSTRUMENTS.items():
            if params.get('instId') not in (None, inst):
                continue
            if params.get('instType') not in (None, m['instType']):
                continue
            rows.append({'instId': inst, 'instType': m['instType'], 'baseCcy': m['baseCcy'],
                         'tickSz': str(m['tickSz']), 'lotSz': str(m['lotSz']),
                         'minSz': str(m['minSz']), 'ctVal': str(m['ctVal'] or ''),
                         'state': 'live'})
        return _ok(rows)

    def _books(self, params):
        inst = params['instId']
        bid, ask = self.touch(inst)
        t = self.tick(inst)
        size = 5.0 if INSTRUMENTS[inst]['instType'] == 'SPOT' else 500.0
        return _ok([{'bids': [[str(round(bid - i * t, 10)), str(size), '0', '1'] for i in range(5)],
                     'asks': [[str(round(ask + i * t, 10)), str(size), '0', '1'] for i in range(5)],
                     'ts': str(self.now_ms)}])

    def _funding(self, params):
        inst = params['instId']
        return _ok([{'instId': inst, 'fundingRate': str(self.funding_rate[inst]),
                     'fundingTime': str(self.now_ms + 3_600_000),
                     'prevFundingTime': str(self.now_ms - 7 * 3_600_000),
                     'method': 'current_period'}])

    # -- account ------------------------------------------------------------

    def _upl(self, inst, p):
        return p['pos'] * INSTRUMENTS[inst]['ctVal'] * (self.mid[inst] - p['avgPx'])

    def _balance(self):
        details = [{'ccy': c, 'cashBal': str(v), 'eq': str(v)} for c, v in self.balances.items()]
        upl = sum(self._upl(i, p) for i, p in self.positions.items())
        eq = (self.balances['USDT'] + upl +
              sum(v * self.mid[f'{c}-USDT'] for c, v in self.balances.items() if c != 'USDT'))
        mm = sum(abs(p['pos']) * INSTRUMENTS[i]['ctVal'] * self.mid[i] * 0.004
                 for i, p in self.positions.items())
        return _ok([{'totalEq': str(eq), 'mgnRatio': str(eq / mm) if mm else '',
                     'details': details}])

    def _positions(self):
        return _ok([{'instId': i, 'instType': 'SWAP', 'mgnMode': 'cross',
                     'posSide': 'net', 'pos': str(p['pos']), 'avgPx': str(p['avgPx']),
                     'upl': str(self._upl(i, p)), 'markPx': str(self.mid[i])}
                    for i, p in self.positions.items() if p['pos']])

    def _fee(self, params):
        mk, tk = FEES[self.tier][params.get('instType', 'SPOT')]
        return _ok([{'maker': str(-mk), 'taker': str(-tk), 'level': self.tier}])

    # -- orders -------------------------------------------------------------

    def _row(self, o):
        return {k: (str(v) if isinstance(v, float) else v) for k, v in o.items()
                if not k.startswith('_')}

    def _place(self, body):
        inst = body.get('instId')
        meta = INSTRUMENTS.get(inst)
        if meta is None:
            return _refuse('51001', 'Instrument ID does not exist.')
        if inst in self.refuse_inst:
            return _refuse(*self.refuse_inst[inst])
        spot = meta['instType'] == 'SPOT'
        if spot and body.get('tdMode') != self.spot_td_mode:
            return _refuse('51000', f"Parameter tdMode error (this account trades spot in {self.spot_td_mode}).")
        if spot and body.get('tgtCcy') and ord_type_of(body) != 'market':
            return _refuse('51000', 'Parameter tgtCcy error: only for spot market orders.')
        side, ord_type = body['side'], body['ordType']
        sz = float(body['sz'])
        if sz < meta['minSz'] - 1e-12:
            return _refuse('51020', 'Order amount should be greater than the min available amount.')
        if spot and body.get('tgtCcy') not in (None, 'base_ccy'):
            return _refuse('51000', 'sim expects tgtCcy=base_ccy')
        if not spot and body.get('reduceOnly') in (True, 'true'):
            p = self.positions.get(inst, {'pos': 0.0})
            reduces = (side == 'buy' and p['pos'] < 0) or (side == 'sell' and p['pos'] > 0)
            if not reduces or sz > abs(p['pos']) + 1e-9:
                return _refuse('51169', 'Order failed because you don\'t have any positions '
                                        'in this direction for this contract to reduce or close.')
        if spot and side == 'sell' and sz > self.balances.get(meta['baseCcy'], 0.0) + 1e-12:
            return _refuse('51008', 'Order failed. Insufficient ' + meta['baseCcy'] + ' balance.')
        price = float(body['px']) if body.get('px') else None
        bid, ask = self.touch(inst)
        if spot and side == 'buy':
            need = sz * (price or ask)
            if need > self.balances['USDT'] + 1e-9:
                return _refuse('51008', 'Order failed. Insufficient USDT balance in account.')
        oid = str(next(self._ids))
        o = {'ordId': oid, 'clOrdId': body.get('clOrdId', ''), 'tag': body.get('tag', ''),
             'instId': inst, 'instType': meta['instType'], 'side': side, 'ordType': ord_type,
             'px': price, 'sz': sz, 'accFillSz': 0.0, 'avgPx': 0.0, 'fee': 0.0,
             'state': 'live', 'reduceOnly': body.get('reduceOnly', False), '_cost': 0.0}
        self.orders[oid] = o
        crosses = price is None or (side == 'buy' and price >= ask) or (side == 'sell' and price <= bid)
        if ord_type == 'post_only' and crosses:
            o['state'] = 'canceled'
        elif ord_type in ('market', 'ioc', 'optimal_limit_ioc') or crosses:
            fill_px = ask if side == 'buy' else bid
            qty = sz if self.taker_liquidity is None else min(sz, self.taker_liquidity)
            if qty > 0:
                self._fill(o, qty, fill_px, taker=True)
            if o['state'] != 'filled' and ord_type != 'limit':
                o['state'] = 'canceled'
        return _ok([{'ordId': oid, 'clOrdId': o['clOrdId'], 'sCode': '0', 'sMsg': ''}])

    def _amend(self, body):
        o = self.orders.get(body.get('ordId'))
        if not o or o['state'] not in ('live', 'partially_filled'):
            return _refuse('51503', 'Order modification failed as the order does not exist.')
        if body.get('newPx'):
            o['px'] = float(body['newPx'])
        self._match_resting()
        return _ok([{'ordId': o['ordId'], 'sCode': '0', 'sMsg': ''}])

    def _cancel(self, body):
        o = self.orders.get(body.get('ordId'))
        if not o:
            return _refuse('51400', 'Order cancellation failed as the order does not exist.')
        if o['state'] in ('live', 'partially_filled'):
            o['state'] = 'canceled'
            return _ok([{'ordId': o['ordId'], 'sCode': '0', 'sMsg': ''}])
        return _refuse('51400', 'Order cancellation failed as the order has been filled, '
                                'canceled or does not exist.')

    def _get_order(self, params):
        o = self.orders.get(params.get('ordId')) or next(
            (x for x in self.orders.values() if x['clOrdId'] == params.get('clOrdId')), None)
        if not o:
            return _refuse('51603', 'Order does not exist.')
        return _ok([self._row(o)])

    def _page(self, rows, params):
        after = params.get('after')
        sel = [r for r in reversed(rows) if after is None or int(r['billId']) < int(after)]
        if 'type' in params:
            sel = [r for r in sel if r.get('type') == params['type']]
        if 'instType' in params:
            sel = [r for r in sel if r.get('instType') == params['instType']]
        return _ok(sel[:int(params.get('limit', 100))])

    def _match_resting(self):
        for o in list(self.orders.values()):
            if o['state'] not in ('live', 'partially_filled') or o['px'] is None:
                continue
            # A resting order fills once the market trades through its price.
            m = self.mid[o['instId']]
            if (o['side'] == 'buy' and m < o['px']) or (o['side'] == 'sell' and m > o['px']):
                self._fill(o, o['sz'] - o['accFillSz'], o['px'], taker=False)

    def fill_resting(self, ord_id, qty=None):
        """Test helper: a counterparty hits our resting order now."""
        o = self.orders[ord_id]
        self._fill(o, (o['sz'] - o['accFillSz']) if qty is None else qty, o['px'], taker=False)

    def _fill(self, o, qty, price, taker):
        inst, meta = o['instId'], INSTRUMENTS[o['instId']]
        mk, tk = FEES[self.tier][meta['instType']]
        rate = tk if taker else mk
        fee_ccy = 'USDT'
        if meta['instType'] == 'SPOT':
            coin = meta['baseCcy']
            if o['side'] == 'buy':
                fee = qty * rate                      # taken in COIN
                fee_ccy = coin
                self.balances['USDT'] -= qty * price
                self.balances[coin] = self.balances.get(coin, 0.0) + qty - fee
            else:
                fee = qty * price * rate
                self.balances[coin] = self.balances.get(coin, 0.0) - qty
                self.balances['USDT'] += qty * price - fee
        else:
            fee = qty * meta['ctVal'] * price * rate
            self.balances['USDT'] -= fee
            p = self.positions.setdefault(inst, {'pos': 0.0, 'avgPx': 0.0})
            signed = qty if o['side'] == 'buy' else -qty
            if p['pos'] == 0 or (p['pos'] > 0) == (signed > 0):
                total = p['pos'] + signed
                p['avgPx'] = (p['avgPx'] * abs(p['pos']) + price * qty) / abs(total)
                p['pos'] = total
            else:
                closed = min(qty, abs(p['pos']))
                direction = 1 if p['pos'] > 0 else -1
                self.balances['USDT'] += direction * (price - p['avgPx']) * closed * meta['ctVal']
                p['pos'] += signed
                if abs(p['pos']) < 1e-9:
                    p['pos'], p['avgPx'] = 0.0, 0.0
                elif (p['pos'] > 0) != (direction > 0):
                    p['avgPx'] = price
        o['_cost'] += price * qty
        o['accFillSz'] += qty
        o['avgPx'] = o['_cost'] / o['accFillSz']
        o['fee'] -= fee
        o['state'] = 'filled' if o['accFillSz'] >= o['sz'] - 1e-12 else 'partially_filled'
        bill = str(next(self._ids))
        self.fills.append({'instId': inst, 'instType': meta['instType'], 'ordId': o['ordId'], 'clOrdId': o['clOrdId'],
                           'billId': bill, 'tradeId': bill, 'side': o['side'],
                           'fillPx': str(price), 'fillSz': str(qty),
                           'fee': str(-fee), 'feeCcy': fee_ccy,
                           'execType': 'T' if taker else 'M', 'ts': str(self.now_ms)})
