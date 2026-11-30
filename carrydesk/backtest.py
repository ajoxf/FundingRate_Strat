"""The carry (and trend) backtester. Hour by hour, with decisions from
judge.py, the same function the live desk will call.

Accounting identity, checked by the tests:
    equity = start + funding - fees - slippage + basis
  funding   paid/received at each settlement on the perp notional
  fees      exchange fees at the configured tier
  slippage  execution price vs the hour's close (adverse selection on the
            resting spot leg, spread + impact on the taken perp leg)
  basis     mark-to-market of the held legs: q_spot*dS - q_perp*dF
            (long spot, short perp: a perp rising above spot is a LOSS)

Two sub-accounts, as decided: carry (spot + short perp, multi-currency
margin) and trend (perps only). Their equity is added for the account
limits.
"""

from dataclasses import dataclass, field

from .judge import CarryConfig, TrendConfig, judge_carry, judge_trend

HOUR = 3_600_000
DAY = 24 * HOUR
BP = 1e-4


@dataclass(frozen=True)
class Costs:
    name: str = 'standard'
    spot_fee: float = 8.0 * BP       # spot maker, the resting leg
    perp_fee: float = 5.0 * BP       # perp taker
    maker_adverse: float = 1.0 * BP  # a resting order gets the fills that move against it
    perp_slip: float = 0.5 * BP      # half-spread + impact on the taken leg

    def label(self):
        return (f'{self.name}: spot {self.spot_fee / BP:.1f} bp maker, '
                f'perp {self.perp_fee / BP:.1f} bp taker')


STANDARD = Costs()
VIP4 = Costs('VIP 4', spot_fee=3.0 * BP, perp_fee=2.7 * BP)


@dataclass(frozen=True)
class Margin:
    """OKX multi-currency margin, simplified: spot counts as collateral at
    a discount; the short perp needs maintenance margin."""
    discount: dict = field(default_factory=lambda: {'BTC': 0.98, 'ETH': 0.98})
    mmr: dict = field(default_factory=lambda: {'BTC': 0.004, 'ETH': 0.005})
    trend_leverage: float = 3.0
    #: Maintenance margin on borrowed USDT (leveraged carry only). An
    #: assumption, not OKX's tier table; the leverage report varies it.
    liability_mmr: float = 0.01
    #: Extra cost of a forced liquidation, on top of fees (OKX's penalty).
    liquidation_fee: float = 0.005


STEP = {'BTC': 0.0001, 'ETH': 0.001}     # perp size step in coin (0.01 ct x ctVal)


def _floor(q, step):
    return int(q / step + 1e-9) * step


class Carry:
    """The carry sub-account."""

    def __init__(self, capital, coins, costs, margin):
        self.cash = capital
        self.start = capital
        self.costs, self.margin = costs, margin
        self.qs = {c: 0.0 for c in coins}        # spot held
        self.qp = {c: 0.0 for c in coins}        # perp short (positive)
        self.avgf = {c: 0.0 for c in coins}      # average perp entry
        self.out = {c: False for c in coins}
        self.funding = self.funding_real = self.fees = self.slip = self.basis = 0.0
        self.interest = 0.0
        self.liquidations = []
        self.trades = []

    def charge_interest(self, apr, hours=1.0):
        """Interest on USDT borrowed (cash below zero) for `hours`."""
        if self.cash < 0 and apr:
            cost = -self.cash * apr * hours / (365 * 24)
            self.cash -= cost
            self.interest += cost

    def liquidate(self, px, t):
        """Margin ran out: OKX closes everything at market, with a penalty."""
        for c in self.qs:
            notional = self.qs[c] * px[c]['spot']
            if notional > 0:
                self.trade_to(c, 0.0, px[c], t, 'LIQUIDATED')
                pen = notional * self.margin.liquidation_fee
                self.cash -= pen
                self.fees += pen
        self.liquidations.append(t)

    def equity(self, px):
        return self.cash + sum(self.qs[c] * px[c]['spot'] +
                               self.qp[c] * (self.avgf[c] - px[c]['perp'])
                               for c in self.qs)

    def mark(self, prev, px):
        for c in self.qs:
            self.basis += (self.qs[c] * (px[c]['spot'] - prev[c]['spot'])
                           - self.qp[c] * (px[c]['perp'] - prev[c]['perp']))

    def settle(self, c, rate, source, perp_px):
        pay = self.qp[c] * perp_px * rate
        self.cash += pay
        self.funding += pay
        if source == 'real':
            self.funding_real += pay

    def held_frac(self, c, px, equity):
        return self.qs[c] * px[c]['spot'] / equity if equity > 0 else 0.0

    def trade_to(self, c, target_notional, p, t, why):
        """Move coin c to target spot notional, both legs together."""
        s, f, k = p['spot'], p['perp'], self.costs
        delta = target_notional - self.qs[c] * s
        if abs(delta) < 1.0:
            return
        if delta > 0:                                   # add: buy spot, short perp
            q = delta / s
            got = q * (1 - k.spot_fee)                  # OKX takes the buy fee in coin
            self.cash -= q * s * (1 + k.maker_adverse)
            self.fees += q * s * k.spot_fee
            self.slip += q * s * k.maker_adverse
            self.qs[c] += got
            hedge = _floor(got, STEP.get(c, 1e-6))
            fx = f * (1 - k.perp_slip)
            self.avgf[c] = ((self.avgf[c] * self.qp[c] + fx * hedge) /
                            (self.qp[c] + hedge)) if self.qp[c] + hedge else 0.0
            self.qp[c] += hedge
            self.cash -= hedge * f * k.perp_fee
            self.fees += hedge * f * k.perp_fee
            self.slip += hedge * f * k.perp_slip
        else:                                           # reduce: sell spot, buy back perp
            frac = min(1.0, -delta / (self.qs[c] * s))
            q = self.qs[c] * frac
            h = self.qp[c] * frac
            self.cash += q * s * (1 - k.maker_adverse) - q * s * k.spot_fee
            self.fees += q * s * k.spot_fee + h * f * k.perp_fee
            self.slip += q * s * k.maker_adverse + h * f * k.perp_slip
            fx = f * (1 + k.perp_slip)
            self.cash += h * (self.avgf[c] - fx) - h * f * k.perp_fee
            self.qs[c] -= q
            self.qp[c] -= h
        self.trades.append({'t': t, 'coin': c, 'notional': delta, 'why': why})

    def margin_state(self, px):
        """Margin ratio (adjusted equity / maintenance) and the uniform
        price spike, in %, the account survives with no action."""
        m = self.margin
        adj = self.cash + sum(self.qs[c] * px[c]['spot'] * m.discount.get(c, 0.9)
                              + self.qp[c] * (self.avgf[c] - px[c]['perp'])
                              for c in self.qs)
        mm = sum(self.qp[c] * px[c]['perp'] * m.mmr.get(c, 0.01) for c in self.qs)
        mm += max(0.0, -self.cash) * m.liability_mmr
        if mm <= 0:
            return None, None
        a1 = sum(self.qs[c] * px[c]['spot'] * m.discount.get(c, 0.9)
                 - self.qp[c] * px[c]['perp'] for c in self.qs)
        b1 = mm
        spike = (adj - mm) / (b1 - a1) if b1 > a1 else None
        return adj / mm, spike


class Trend:
    """The trend sub-account: perps only, rebalanced weekly."""

    def __init__(self, capital, coins, costs):
        self.cash = capital
        self.q = {c: 0.0 for c in coins}         # signed perp qty (long > 0)
        self.avg = {c: 0.0 for c in coins}
        self.costs = costs
        self.funding = self.fees = self.slip = self.price = 0.0
        self.trades = []

    def equity(self, px):
        return self.cash + sum(self.q[c] * (px[c]['perp'] - self.avg[c]) for c in self.q)

    def mark(self, prev, px):
        for c in self.q:
            self.price += self.q[c] * (px[c]['perp'] - prev[c]['perp'])

    def settle(self, c, rate, perp_px):
        pay = -self.q[c] * perp_px * rate        # longs pay positive funding
        self.cash += pay
        self.funding += pay

    def trade_to(self, c, target_qty, f, t):
        d = target_qty - self.q[c]
        if abs(d * f) < 1.0:
            return
        k = self.costs
        fx = f * (1 + k.perp_slip) if d > 0 else f * (1 - k.perp_slip)
        fee = abs(d) * f * k.perp_fee
        self.cash -= fee
        self.fees += fee
        self.slip += abs(d) * f * k.perp_slip
        old, new = self.q[c], self.q[c] + d
        if old == 0 or (old > 0) == (d > 0):
            self.avg[c] = (self.avg[c] * old + fx * d) / new
        else:
            closed = min(abs(d), abs(old))
            self.cash += closed * (fx - self.avg[c]) * (1 if old > 0 else -1)
            if abs(d) > abs(old):
                self.avg[c] = fx
            elif new == 0:
                self.avg[c] = 0.0
        self.q[c] = new
        self.trades.append({'t': t, 'coin': c, 'qty': d})


def simulate(data, start_ms, end_ms, capital, carry_cfg=None, trend_cfg=None,
             costs=STANDARD, margin=Margin(), warmup_ms=None, borrow_apr=None):
    """Run the desk over [start, end]. data = {coin: {'hourly': {close_ms:
    {'spot','perp',...}}, 'funding': [(settle_ms, rate, source)]}}.
    borrow_apr: {hour_ms: annual rate} for USDT borrowed (leveraged carry);
    the last known rate carries forward. None = no borrowing cost model.
    warmup_ms: hours from here to start_ms only feed the trend's daily
    closes (its look-back and volatility); nothing trades or accrues.
    Returns daily rows and the final accounts."""
    coins = sorted(data)
    trend_cap = 0.0
    if trend_cfg:
        trend_cap = capital * trend_cfg.size / margin.trend_leverage
    carry = Carry(capital - trend_cap, coins, costs, margin) if carry_cfg else None
    trend = Trend(trend_cap, coins, costs) if trend_cfg else None
    funding = {c: {t: (r, s) for t, r, s in data[c]['funding']} for c in coins}
    hours = sorted(set().union(*(data[c]['hourly'] for c in coins)))
    daily_close = {c: [] for c in coins}
    if warmup_ms is not None:
        for t in hours:
            if warmup_ms <= t < start_ms and t % DAY == 0 and all(
                    data[c]['hourly'].get(t, {}).get('perp') for c in coins):
                for c in coins:
                    daily_close[c].append(data[c]['hourly'][t]['perp'])
    hours = [t for t in hours if start_ms <= t <= end_ms]
    settled = {c: [] for c in coins}
    prev, prev_t, rows = None, None, []
    apr = None
    started = False
    for t in hours:
        if any(t not in data[c]['hourly'] or not data[c]['hourly'][t].get('perp')
               or not data[c]['hourly'][t].get('spot') for c in coins):
            continue                       # a gap: no trade, marks resume after
        px = {c: data[c]['hourly'][t] for c in coins}
        if borrow_apr is not None:
            apr = borrow_apr.get(t, apr)        # the last known rate carries forward
        if prev is not None:
            if carry:
                carry.mark(prev, px)
                if borrow_apr is not None:
                    carry.charge_interest(apr or 0.0, (t - prev_t) / HOUR)
                ratio, _ = carry.margin_state(px)
                holding = any(carry.qs[c] > 0 or carry.qp[c] > 0 for c in coins)
                if holding and ratio is not None and ratio < 1.0:
                    carry.liquidate(px, t)
                    carry.out = {c: True for c in coins}
            if trend:
                trend.mark(prev, px)
        settling = False
        for c in coins:
            hit = funding[c].get(t)
            if hit:
                rate, source = hit
                settled[c].append(rate)
                settling = True
                if carry:
                    carry.settle(c, rate, source, px[c]['perp'])
                if trend:
                    trend.settle(c, rate, px[c]['perp'])
        if carry and carry.liquidations:
            settling = False                   # liquidated: stays out
        if carry and (settling or not started):
            eq = carry.equity(px)
            for c in coins:
                d = judge_carry(c, carry.held_frac(c, px, eq), carry.out[c],
                                settled[c], carry_cfg)
                if d.action in ('enter', 'resize'):
                    carry.out[c] = False
                    carry.trade_to(c, d.target * eq, px[c], t, d.reason)
                elif d.action == 'exit':
                    carry.out[c] = True
                    carry.trade_to(c, 0.0, px[c], t, d.reason)
        started = True
        if t % DAY == 0:
            for c in coins:
                daily_close[c].append(px[c]['perp'])
            if trend and (t // DAY + 3) % 7 == trend_cfg.rebalance_weekday:
                total = (carry.equity(px) if carry else 0) + trend.equity(px)
                targets = judge_trend(daily_close, trend_cfg)
                for c in coins:
                    q = targets.get(c, 0.0) * total / px[c]['perp']
                    trend.trade_to(c, q, px[c]['perp'], t)
            row = {'t': t}
            if carry:
                ratio, spike = carry.margin_state(px)
                row.update(carry_equity=carry.equity(px), funding=carry.funding,
                           interest=carry.interest, liquidations=len(carry.liquidations),
                           funding_real=carry.funding_real, fees=carry.fees,
                           slip=carry.slip, basis=carry.basis,
                           notional=sum(carry.qs[c] * px[c]['spot'] for c in coins),
                           margin_ratio=ratio, spike=spike)
            if trend:
                row.update(trend_equity=trend.equity(px), trend_funding=trend.funding,
                           trend_fees=trend.fees, trend_slip=trend.slip,
                           trend_price=trend.price,
                           trend_gross=sum(abs(trend.q[c]) * px[c]['perp'] for c in coins))
            row['equity'] = row.get('carry_equity', 0.0) + row.get('trend_equity', 0.0)
            rows.append(row)
        prev, prev_t = px, t
    return {'rows': rows, 'carry': carry, 'trend': trend}
