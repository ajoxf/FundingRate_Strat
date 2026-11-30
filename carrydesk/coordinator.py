"""The desk's loop: read OKX, reconcile, check risk, ask judge(), and in
LIVE hand the order to the executor.

The rules that are easy to lose, all tested:
  - Every coin and the trend sleeve start OFF after every restart.
  - LIVE is per coin, confirmed every time by typing 'LIVE <COIN>', and
    refused until recovery has confirmed the book, while an order is in
    flight, or while a manually opened position is held.
  - SIGNALS (paper) decides exactly as LIVE does and sends nothing.
  - While a coin is LIVE it takes no manual entry; closes always work.
  - Our pending orders are swept at startup and at shutdown.
  - A freeze withholds entries and adds; it never blocks a close.
  - Kill: every coin OFF, both legs of everything closed at market.
"""

import logging
import threading
import time
from datetime import datetime, timezone

from .carryexec import Executor
from .judge import CarryConfig, TrendConfig, judge_carry, judge_trend
from .reconcile import Reconciler
from . import risk as riskmod

log = logging.getLogger(__name__)

OFF, SIGNALS, LIVE = 'OFF', 'SIGNALS', 'LIVE'
PAIRS = {'BTC': ('BTC-USDT', 'BTC-USDT-SWAP'), 'ETH': ('ETH-USDT', 'ETH-USDT-SWAP')}
SLOW_SEC = 300          # clock and deposit/withdrawal checks
RECONCILE_SEC = 20


class Coordinator:
    def __init__(self, broker, book, carry_cfg=CarryConfig(), risk_cfg=riskmod.RiskConfig(),
                 exec_cfg=None, trend_broker=None, trend_book=None, trend_cfg=TrendConfig(),
                 rehedge=False, clock=time.time, alert=None, pairs=PAIRS):
        self.broker, self.book = broker, book
        self.carry_cfg, self.risk_cfg, self.trend_cfg = carry_cfg, risk_cfg, trend_cfg
        self.pairs = pairs
        self.clock = clock
        self._alerts = []
        self._alert_sink = alert
        kwargs = {'clock': clock, 'alert': self.alert}
        if exec_cfg is not None:
            kwargs['cfg'] = exec_cfg
        self.executor = Executor(broker, book, **kwargs)
        self.reconciler = Reconciler(broker, book, self.executor, pairs, rehedge=rehedge,
                                     alert=self.alert)
        self.trend_broker, self.trend_book = trend_broker, trend_book
        self.trend_exec = (Executor(trend_broker, trend_book, **kwargs)
                           if trend_broker and trend_book else None)
        self.modes = {c: OFF for c in pairs}        # OFF after every restart
        self.trend_mode = OFF
        self.lock = threading.RLock()
        self.ready = False
        self.problems = []
        self.signals = []
        self.risk = {'action': 'UNKNOWN', 'reasons': ['not started']}
        self.market = {}
        self._last = {'slow': -1e18, 'reconcile': -1e18}
        self._settled_seen = {}
        self._clock_offset = None
        self._transfers = None
        self._judged_on = {}
        self._records = {'at': -1e18, 'bills': None, 'fills': None}
        self._was_busy = set()
        self.account = {}

    # -- alerts ---------------------------------------------------------------

    def alert(self, kind, text):
        self._alerts.append({'ts': self.clock(), 'kind': kind, 'text': text})
        self._alerts = self._alerts[-200:]
        self.book.event(kind, text)
        if self._alert_sink:
            try:
                self._alert_sink(kind, text)
            except Exception:  # noqa: BLE001 - an alert channel must never stop the desk
                log.exception('alert channel failed')

    # -- start and stop -------------------------------------------------------

    def start(self):
        """Account checks, the startup sweep and recovery. Returns ready."""
        with self.lock:
            self.problems = []
            probs = self.broker.account_problems()
            if probs is None:
                self.problems.append('OKX account could not be read')
            else:
                self.problems += probs
            swept = self.broker.sweep()
            if swept is None:
                self.problems.append('working orders could not be read: startup sweep not done')
            elif swept[0]:
                self.alert('startup sweep', f'cancelled {len(swept[0])} working order(s) of ours')
            if self.trend_broker:
                self.trend_broker.sweep()
            self.book.recover()
            self.reconciler.run()
            self.ready = not self.problems
            return self.ready

    def stop(self):
        """Shutdown: sweep our working orders. Positions are left as they
        are: a hedge is safe held; it is not safe half-closed."""
        with self.lock:
            for m in self.modes:
                self.modes[m] = OFF
            self.trend_mode = OFF
            self.broker.sweep()
            if self.trend_broker:
                self.trend_broker.sweep()

    # -- commands -------------------------------------------------------------

    def set_mode(self, coin, mode, confirm=None):
        with self.lock:
            if coin not in self.modes or mode not in (OFF, SIGNALS, LIVE):
                return False, f'unknown coin or mode: {coin} {mode}'
            if mode == LIVE:
                if confirm != f'LIVE {coin}':
                    return False, f'type LIVE {coin} to confirm'
                why = self._live_refusal(coin)
                if why:
                    return False, why
                self.alert('LIVE on', f'{coin}: the Algo now sends orders')
            elif self.modes[coin] == LIVE:
                self.alert('LIVE off', f'{coin}: the Algo stopped sending; positions are held')
            self.modes[coin] = mode
            self._judged_on.pop(coin, None)     # judge again under the new mode
            return True, f'{coin} {mode}'

    def _live_refusal(self, coin):
        if not self.ready:
            return 'the desk is not ready: ' + '; '.join(self.problems or ['not started'])
        if not self.reconciler.complete:
            rep = self.reconciler.report or {}
            found = (rep.get('unexplained') or []) + (rep.get('issues') or [])
            return ('the desk has not matched its book to OKX yet' +
                    (': ' + '; '.join(found) + ' - close or explain it on OKX first' if found
                     else (' (OKX could not be read)' if rep.get('state') == 'unknown' else '')))
        if self.executor.busy(coin):
            return f'{coin} has an order in flight'
        if self.book.get(f'manual:{coin}') == '1':
            return f'{coin} holds a manually opened position: close it first'
        if self.risk.get('action') in ('FREEZE', 'FLATTEN'):
            return 'risk: ' + '; '.join(self.risk.get('reasons', []))
        return None

    def set_trend_mode(self, mode, confirm=None):
        with self.lock:
            if self.trend_exec is None and mode != OFF:
                return False, 'no trend sub-account key configured'
            if mode == LIVE and confirm != 'LIVE TREND':
                return False, 'type LIVE TREND to confirm'
            if mode == LIVE and not self.ready:
                return False, 'the desk is not ready'
            self.trend_mode = mode
            self.book.put('trend_last_rebalance', '')
            return True, f'trend {mode}'

    def manual_enter(self, coin, usd):
        """A trader's click: the same executor the Algo uses."""
        with self.lock:
            if self.modes.get(coin) == LIVE:
                return False, f'{coin} is LIVE: the Algo owns it; no manual entries'
            if self.risk.get('action') in ('FREEZE', 'FLATTEN'):
                return False, 'risk: ' + '; '.join(self.risk.get('reasons', []))
            spot, perp = self.pairs[coin]
            b = self.broker.book(spot)
            if b is None:
                return False, f'no {spot} price from OKX'
            if not self.executor.start_enter(coin, spot, perp, usd / b['ask']):
                return False, f'{coin} has an order in flight'
            self.book.put(f'manual:{coin}', '1')
            if self.book.spot(coin) <= 0:
                self.book.put(f'entry_ts:{coin}', self.clock())
            return True, f'entering ${usd:,.0f} of {coin} carry'

    def manual_exit(self, coin, urgent=False):
        """Closes always work, LIVE or not, frozen or not."""
        with self.lock:
            spot, perp = self.pairs[coin]
            self.executor.start_exit(coin, spot, perp, urgent=True if urgent else False)
            self.book.put(f'manual:{coin}', '0')
            return True, f'closing {coin}'

    def reset_risk(self, confirm):
        """Start the risk count again from today's equity: the peak and
        the start-of-day figure both become the equity now. The limits
        do not change. Only while every coin and the trend sleeve are OFF,
        nothing is held or in flight, and the book matches OKX; typed
        RESET to confirm. Recorded in the events log."""
        with self.lock:
            if (confirm or '').strip() != 'RESET':
                return False, 'type RESET to confirm'
            if any(m != OFF for m in self.modes.values()) or self.trend_mode != OFF:
                return False, 'turn every coin and the trend sleeve OFF first'
            held = [c for c in self.pairs
                    if abs(self.book.spot(c)) > 1e-12 or abs(self.book.contracts(c)) > 1e-12
                    or (self.trend_book is not None and abs(self.trend_book.contracts(c)) > 1e-12)]
            if held:
                return False, f"the desk still holds {', '.join(held)}: close it first"
            busy = [c for c in self.pairs if self.executor.busy(c)
                    or (self.trend_exec is not None and self.trend_exec.busy(c))]
            if busy:
                return False, f"orders in flight on {', '.join(busy)}"
            rep = self.reconciler.report or {}
            if rep.get('state') != 'ok' or not self.reconciler.complete:
                return False, ('the book does not match OKX yet: '
                               + '; '.join((rep.get('unexplained') or []) + (rep.get('issues') or []))
                               if rep.get('unexplained') or rep.get('issues') else
                               'the book has not been matched with OKX yet: wait a few seconds')
            eq, _ = self._equity()
            if eq is None:
                return False, 'OKX equity could not be read'
            old_peak, old_day = self.book.get('peak_equity'), self.book.get('day_start_equity')
            now = self.clock()
            self.book.put('peak_equity', eq)
            self.book.put('day_start_equity', eq)
            self.book.put('day', datetime.fromtimestamp(now, timezone.utc).strftime('%Y-%m-%d'))
            self.risk = {'action': 'OK', 'reasons': [], 'alerts': []}
            self.alert('risk reset', f'risk count restarted from ${eq:,.2f} (was peak '
                                     f'${float(old_peak or 0):,.2f}, start of day ${float(old_day or 0):,.2f})')
            self._check_risk(now)
            return True, f'risk count restarted from ${eq:,.2f}'

    def kill(self, why='KILL pressed'):
        with self.lock:
            for c in self.modes:
                self.modes[c] = OFF
            self.trend_mode = OFF
            for coin, (spot, perp) in self.pairs.items():
                if self.book.spot(coin) > 0 or self.book.contracts(coin) > 0:
                    self.executor.start_exit(coin, spot, perp, urgent=True)
                if self.trend_exec and self.trend_book.contracts(coin):
                    self.trend_exec.works.pop(coin, None)
                    self.trend_exec.start_trend(coin, perp, 0.0)
            self.alert('KILL', f'{why}: every coin OFF, closing everything at market')

    # -- the loop -------------------------------------------------------------

    def tick(self):
        with self.lock:
            now = self.clock()
            self._read_market(now)
            if now - self._last['slow'] >= SLOW_SEC:
                self._last['slow'] = now
                self._clock_offset = self.broker.clock_offset()
                t = self.broker.transfers_open()
                self._transfers = None if t is None else all(d and w for d, w in t.values())
            if now - self._last['reconcile'] >= RECONCILE_SEC:
                self._last['reconcile'] = now
                self.reconciler.run()
            self._check_risk(now)
            busy = {c for c in self.pairs if self.executor.busy(c)}
            if self._was_busy - busy:
                self._records['at'] = -1e18      # an entry or exit just finished: read its fills now
            self._was_busy = busy
            if any(self.book.contracts(c) > 0 for c in self.pairs):
                self._read_records(now)
            for coin in self.pairs:
                self._decide(coin, now)
            self._trend(now)
            self.executor.step()
            if self.trend_exec:
                self.trend_exec.step()

    def _read_market(self, now):
        for coin, (spot, perp) in self.pairs.items():
            s, p, f = self.broker.book(spot), self.broker.book(perp), self.broker.funding(perp)
            self.market[coin] = {'spot': s, 'perp': p, 'funding': f, 'read_at': now}

    def _equity(self):
        e = self.broker.equity()
        if e is None:
            return None, None
        total = e['total_eq']
        if self.trend_broker:
            t = self.trend_broker.equity()
            if t is None:
                return None, e['margin_ratio']
            total += t['total_eq']
        return total, e['margin_ratio']

    def _basis_loss(self):
        """Open basis mark-to-market loss in $: for each held coin, the
        rise of (perp - spot)/spot since entry, times the notional."""
        loss = 0.0
        for coin, m in self.market.items():
            qty = self.book.spot(coin)
            entry = self.book.get(f'entry_basis:{coin}')
            if qty <= 0 or entry is None or not m.get('spot') or not m.get('perp'):
                continue
            s = (m['spot']['bid'] + m['spot']['ask']) / 2
            f = (m['perp']['bid'] + m['perp']['ask']) / 2
            loss += max(0.0, (f / s - 1) - float(entry)) * qty * s
        return loss

    def _check_risk(self, now):
        eq, margin = self._equity()
        day = datetime.fromtimestamp(now, timezone.utc).strftime('%Y-%m-%d')
        if eq is not None:
            peak = max(float(self.book.get('peak_equity', eq)), eq)
            self.book.put('peak_equity', peak)
            if self.book.get('day') != day:
                self.book.put('day', day)
                self.book.put('day_start_equity', eq)
        ages = [now - m['spot']['ts'] / 1000 for m in self.market.values() if m.get('spot')]
        self.account = {'equity': eq, 'peak': float(self.book.get('peak_equity') or 0) or None,
                        'day_start': float(self.book.get('day_start_equity') or 0) or None,
                        'margin_ratio': margin, 'basis_loss': self._basis_loss(),
                        'max_drawdown': self.risk_cfg.max_drawdown, 'daily_loss': self.risk_cfg.daily_loss}
        r = riskmod.assess({
            'equity': eq, 'peak': float(self.book.get('peak_equity') or 0) or None,
            'day_start': float(self.book.get('day_start_equity') or 0) or None,
            'basis_loss': self._basis_loss(), 'margin_ratio': margin,
            'price_age_sec': max(ages) if len(ages) == len(self.market) else None,
            'clock_offset_sec': self._clock_offset,
            'error_rate': self.broker.error_rate(), 'transfers_open': self._transfers,
        }, self.risk_cfg)
        for a in r['alerts']:
            self.alert('margin', a)
        if r['action'] == 'FLATTEN' and self.risk.get('action') != 'FLATTEN':
            self.kill('risk: ' + '; '.join(r['reasons']))
        if r['action'] == 'FREEZE' and self.risk.get('action') == 'OK':
            self.alert('frozen', '; '.join(r['reasons']))
        self.risk = r

    def _decide(self, coin, now):
        """Ask judge() at startup, on each new settlement and when the mode
        changes. SIGNALS records; LIVE sends (unless frozen)."""
        mode = self.modes[coin]
        f = self.market.get(coin, {}).get('funding')
        if mode == OFF or f is None:
            return
        key = (mode, f['prev_ms'])
        if self._judged_on.get(coin) == key:
            return
        spot, perp = self.pairs[coin]
        hist = self.broker.funding_history(perp)
        s = self.market[coin].get('spot')
        eq = self.broker.equity()
        if hist is None or s is None or eq is None:
            return                                  # unknown: decide nothing, look again
        self._judged_on[coin] = key
        held = self.book.spot(coin) * s['bid'] / eq['total_eq'] if eq['total_eq'] else 0.0
        d = judge_carry(coin, held, self.book.get(f'out:{coin}') == '1', hist, self.carry_cfg)
        sent = False
        why_not = None
        if mode == LIVE and d.action in ('enter', 'resize', 'exit'):
            adding = d.action == 'enter' or (d.action == 'resize' and d.target > held)
            if adding and self.risk.get('action') != 'OK':
                why_not = 'frozen: ' + '; '.join(self.risk.get('reasons', []))
            elif self.executor.busy(coin):
                why_not = 'order in flight'
            else:
                sent = self._act(coin, d, held, eq['total_eq'], s)
        self.signals.append({'ts': now, 'coin': coin, 'mode': mode, 'action': d.action,
                             'target': d.target, 'reason': d.reason, 'sent': sent,
                             'withheld': why_not, 'equity': eq['total_eq'], 'held_frac': held})
        self.signals = self.signals[-500:]

    def _act(self, coin, d, held, equity, s):
        spot, perp = self.pairs[coin]
        if d.action == 'exit':
            self.book.put(f'out:{coin}', '1')
            return self.executor.start_exit(coin, spot, perp)
        delta_usd = (d.target - held) * equity
        if delta_usd > 0:
            if self.book.spot(coin) <= 0:
                self.book.put(f'entry_ts:{coin}', self.clock())
                p = self.market[coin]['perp']
                self.book.put(f'entry_basis:{coin}',
                              ((p['bid'] + p['ask']) / 2) / ((s['bid'] + s['ask']) / 2) - 1)
            self.book.put(f'out:{coin}', '0')
            self.alert('entry', f'{coin}: buying ${delta_usd:,.0f} spot, shorting the perp ({d.reason})')
            return self.executor.start_enter(coin, spot, perp, delta_usd / s['ask'])
        self.alert('reduce', f'{coin}: selling ${-delta_usd:,.0f} ({d.reason})')
        return self.executor.start_exit(coin, spot, perp, coin_qty=-delta_usd / s['bid'])

    def _trend(self, now):
        if self.trend_mode == OFF or self.trend_exec is None:
            return
        day = datetime.fromtimestamp(now, timezone.utc)
        stamp = day.strftime('%Y-%m-%d')
        last = self.book.get('trend_last_rebalance') or ''
        due = not last or (day.weekday() == self.trend_cfg.rebalance_weekday and last != stamp)
        if not due:
            return
        closes = {c: self.trend_broker.daily_closes(perp) for c, (_, perp) in self.pairs.items()}
        eq, _ = self._equity()
        if eq is None or any(v is None for v in closes.values()):
            return
        targets = judge_trend(closes, self.trend_cfg)
        self.book.put('trend_last_rebalance', stamp)
        for coin, (_, perp) in self.pairs.items():
            frac = targets.get(coin, 0.0)
            m = self.trend_broker.meta(perp)
            px = closes[coin][-1]
            contracts = frac * eq / (px * m['ct_val'])
            contracts = int(contracts / m['lot']) * m['lot']
            self.signals.append({'ts': now, 'coin': coin, 'mode': f'TREND {self.trend_mode}',
                                 'action': 'long' if frac > 0 else 'short' if frac < 0 else 'flat',
                                 'target': frac, 'reason': f'{self.trend_cfg.label()}',
                                 'sent': self.trend_mode == LIVE, 'withheld': None})
            if self.trend_mode == LIVE:
                adding = abs(contracts) > abs(self.trend_book.contracts(coin))
                if adding and self.risk.get('action') != 'OK':
                    continue
                self.trend_exec.start_trend(coin, perp, contracts)

    # -- what the screen shows -------------------------------------------------

    RECORDS_SEC = 60

    def _read_records(self, now):
        """Funding bills and our fills from OKX, at most once a minute."""
        if now - self._records['at'] < self.RECORDS_SEC:
            return
        self._records['at'] = now
        bills, fills = self.broker.funding_bills(), self.broker.fills()
        if bills is not None:
            self._records['bills'] = bills
        if fills is not None:
            self._records['fills'] = fills

    def funding_view(self, coin, now=None):
        """What this position earns: the current funding period (expected
        payment, time left) and, since entry, the funding OKX actually paid
        and the fees OKX actually charged. None when nothing is held."""
        now = self.clock() if now is None else now
        ct = self.book.contracts(coin)
        spot_id, perp_id = self.pairs[coin]
        m = self.market.get(coin, {})
        f, p, s = m.get('funding'), m.get('perp'), m.get('spot')
        meta = self.broker.meta(perp_id)
        if ct <= 0 or not f or not p or not meta:
            return None
        mid = (p['bid'] + p['ask']) / 2
        notional = ct * meta['ct_val'] * mid
        interval = (f['next_ms'] - f['prev_ms']) / 1000 if f.get('prev_ms') else None
        elapsed = (now - f['prev_ms'] / 1000) if f.get('prev_ms') else None
        since = float(self.book.get(f'entry_ts:{coin}') or 0) * 1000
        bills, fills = self._records['bills'], self._records['fills']
        received = n = None
        if bills is not None:
            mine = [b for b in bills if b.get('instId') == perp_id and int(b.get('ts', 0)) >= since]
            received = sum(float(b.get('balChg') or b.get('pnl') or 0) for b in mine)
            n = len(mine)
        fees = None
        if fills is not None and s:
            spot_mid = (s['bid'] + s['ask']) / 2
            fees = 0.0
            for x in fills:
                if x.get('instId') not in (spot_id, perp_id) or int(x.get('ts', 0)) < since:
                    continue
                fee = -float(x.get('fee') or 0)            # OKX: negative = paid
                fees += fee * spot_mid if x.get('feeCcy') == coin else fee
        per_settlement = f['rate'] * notional              # short receives positive funding
        per_year = (365 * 24 * 3600 / interval) if interval else None
        return {
            'rate': f['rate'], 'annual': f['rate'] * per_year if per_year else None,
            'notional': notional, 'expected_next': per_settlement,
            'next_ms': f['next_ms'], 'interval_sec': interval,
            'elapsed_frac': (min(1.0, max(0.0, elapsed / interval)) if interval and elapsed is not None else None),
            'received': received, 'settlements': n, 'fees': fees,
            'net': (received - fees) if received is not None and fees is not None else None,
            'fees_back_frac': (min(1.0, max(0.0, received / fees)) if received is not None and fees else None),
            'days_to_fees_back': ((fees - received) / (per_settlement * 86400 / interval)
                                  if fees is not None and received is not None and per_settlement > 0
                                  and interval and fees > received else 0.0 if fees is not None else None),
        }

    def holding_view(self, coin):
        """What the desk holds in coin AND dollars, and the net exposure
        (spot minus short): near zero means hedged. Prices are the mids
        of OKX's books; None where a price is missing."""
        spot_id, perp_id = self.pairs[coin]
        m = self.market.get(coin, {})
        s, p = m.get('spot'), m.get('perp')
        meta = self.broker.meta(perp_id)
        qs, ct = self.book.spot(coin), self.book.contracts(coin)
        short_coin = ct * meta['ct_val'] if meta else None
        smid = (s['bid'] + s['ask']) / 2 if s else None
        pmid = (p['bid'] + p['ask']) / 2 if p else None
        spot_usd = qs * smid if smid is not None else None
        short_usd = short_coin * pmid if short_coin is not None and pmid is not None else None
        net_coin = qs - short_coin if short_coin is not None else None
        net_usd = net_coin * smid if net_coin is not None and smid is not None else None
        return {'spot': qs, 'spot_usd': spot_usd, 'contracts': ct, 'short_coin': short_coin,
                'short_usd': short_usd, 'net_coin': net_coin, 'net_usd': net_usd,
                'net_pct': (net_usd / spot_usd) if net_usd is not None and spot_usd else None}

    def _order_view(self, coin, w):
        """The work in flight on one coin, as the trader should see it."""
        o = w.order or {}
        return {'kind': w.kind, 'urgent': w.urgent, 'slice': w.slice_no, 'slices': self.executor.cfg.slices,
                'side': 'buy' if w.kind == 'enter' else 'sell', 'resting_px': o.get('px'),
                'resting_size': o.get('size'), 'target': w.target, 'done': w.gross,
                'hedged_contracts': self.book.contracts(coin)}


    def status(self):
        with self.lock:
            return {
                'ready': self.ready, 'problems': list(self.problems),
                'modes': dict(self.modes), 'trend_mode': self.trend_mode,
                'risk': self.risk, 'reconcile': self.reconciler.report,
                'holdings': self.book.holdings(),
                'trend_holdings': self.trend_book.holdings() if self.trend_book else {},
                'working': {c: w.state for c, w in self.executor.works.items()},
                'orders': {c: self._order_view(c, w) for c, w in self.executor.works.items()
                           if w.state == 'working'},
                'signals': self.signals[-50:], 'alerts': self._alerts[-50:],
                'funding': {c: self.funding_view(c) for c in self.pairs},
                'values': {c: self.holding_view(c) for c in self.pairs},
                'account': self.account,
                'next_funding_ms': {c: (self.market.get(c, {}).get('funding') or {}).get('next_ms')
                                    for c in self.pairs},
            }
