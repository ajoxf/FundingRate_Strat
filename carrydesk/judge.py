"""THE decision. One pure function decides for the backtest, the paper
desk and (after approval) the live Algo, so the backtest judges exactly
what live would do. Same pattern as the stat-arb desk's
algodesk.judge_filters.

It decides; it never sends. Anything expensive to read (settlement
history, prices) is read by the caller and handed in.

Every rule beyond always-on is OFF by default (None), and stays off
until the trader switches it on.
"""

from dataclasses import dataclass, field
from statistics import fmean, pstdev
from typing import Optional


@dataclass(frozen=True)
class CarryConfig:
    #: Share of capital per coin, as spot notional at entry.
    weights: dict = field(default_factory=lambda: {'BTC': 0.45, 'ETH': 0.45})
    #: Exit a coin when its last N settlements were all negative; re-enter
    #: when the mean of the last N is positive and the last one is too.
    exit_n: Optional[int] = None
    #: Scale size with funding: weight * clip(mean of last L / ref, floor, 1).
    scale_lookback: Optional[int] = None
    scale_ref: float = 0.0001          # 0.01% per 8h, ~11%/yr
    scale_floor: float = 0.25
    #: Re-size when notional drifts from target by more than this fraction.
    band: Optional[float] = None

    def label(self):
        parts = ['always-on' if self.exit_n is None else f'exit {self.exit_n} neg']
        if self.scale_lookback:
            parts.append(f'scale L{self.scale_lookback}')
        if self.band:
            parts.append(f'band {self.band:.0%}')
        return ' · '.join(parts)


@dataclass(frozen=True)
class Decision:
    action: str          # 'enter' | 'hold' | 'exit' | 'resize' | 'wait'
    target: float        # target notional as a fraction of capital
    reason: str


def judge_carry(coin, held_frac, out_by_rule, settlements, cfg):
    """What to do with one coin now.

    held_frac:    notional held now / capital (0 when flat)
    out_by_rule:  True if the exit rule took us out and we wait to re-enter
    settlements:  funding rates settled so far, oldest first (no future)
    """
    base = cfg.weights.get(coin, 0.0)
    if base <= 0:
        return Decision('wait', 0.0, 'not traded')

    # Exit / re-entry on settled funding.
    if cfg.exit_n:
        last = settlements[-cfg.exit_n:]
        if len(last) == cfg.exit_n:
            if held_frac > 0 and all(r < 0 for r in last):
                return Decision('exit', 0.0,
                                f'last {cfg.exit_n} settlements negative')
            if out_by_rule:
                if fmean(last) > 0 and last[-1] > 0:
                    out_by_rule = False
                else:
                    return Decision('wait', 0.0, 'funding not back above zero')

    target = base
    if cfg.scale_lookback:
        last = settlements[-cfg.scale_lookback:]
        if len(last) == cfg.scale_lookback:
            ratio = fmean(last) / cfg.scale_ref
            target = base * min(1.0, max(cfg.scale_floor, ratio))

    if held_frac <= 0:
        return Decision('enter', target, 'carry on')
    if cfg.band and abs(held_frac / target - 1) > cfg.band:
        return Decision('resize', target,
                        f'notional {held_frac / target - 1:+.0%} from target')
    return Decision('hold', held_frac, 'collecting funding')


@dataclass(frozen=True)
class TrendConfig:
    lookback_days: int = 28
    #: Gross perp notional as a fraction of total capital.
    size: float = 0.15
    vol_days: int = 60
    #: Weekday the book rebalances (0 = Monday), at 00:00 UTC.
    rebalance_weekday: int = 0

    def label(self):
        return f'trend {self.lookback_days}d · {self.size:.2f}x'


def judge_trend(closes, cfg):
    """Target perp notional per coin as a fraction of capital: long if the
    last `lookback_days` were up, short if down, sized to equal
    volatility, gross = cfg.size. closes: {coin: [daily close, oldest
    first, up to today]}. A coin without enough history gets 0."""
    signals, inv_vol = {}, {}
    for coin, px in closes.items():
        need = max(cfg.lookback_days, cfg.vol_days) + 1
        if len(px) < need:
            continue
        ret = px[-1] / px[-1 - cfg.lookback_days] - 1
        daily = [b / a - 1 for a, b in zip(px[-cfg.vol_days - 1:-1], px[-cfg.vol_days:])]
        sd = pstdev(daily)
        if sd <= 0 or ret == 0:
            continue
        signals[coin] = 1.0 if ret > 0 else -1.0
        inv_vol[coin] = 1 / sd
    total = sum(inv_vol.values())
    return {c: signals[c] * cfg.size * inv_vol[c] / total for c in signals} if total else {}
