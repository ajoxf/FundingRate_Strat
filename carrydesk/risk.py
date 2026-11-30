"""Account-level risk. Pure: the coordinator reads, this decides.

Approved 2026-11-30:
  - Hard limit: drawdown 5% of capital from peak, across BOTH
    sub-accounts (carry + trend), manual trades included.
      * mostly basis mark-to-market (both legs held, margin healthy)
        -> FREEZE new entries and adds; never flatten at the widest basis
      * otherwise (realised, margin-driven, lost hedge) -> FLATTEN
  - Daily loss 1% of capital (from 00:00 UTC) -> FREEZE.
Health (always on): stale prices, clock drift, OKX error rate, deposits
or withdrawals suspended -> FREEZE new entries.
Not yet approved, so OFF (None) until the trader sets them: the margin
ratio levels that alert and that reduce both legs.

A freeze withholds ORDERS that open or add. It never blocks a close.
"""

from dataclasses import dataclass
from typing import Optional

OK, FREEZE, FLATTEN = 'OK', 'FREEZE', 'FLATTEN'


@dataclass(frozen=True)
class RiskConfig:
    max_drawdown: float = 0.05
    daily_loss: float = 0.01
    basis_share: float = 0.5         # "mostly basis": at least this share of the drawdown
    stale_sec: float = 60.0
    clock_max_sec: float = 15.0
    error_rate_max: float = 0.20
    margin_alert: Optional[float] = None    # OFF until approved
    margin_reduce: Optional[float] = None   # OFF until approved


def assess(f, cfg=RiskConfig()):
    """f: figures read this loop (any may be None = unknown):
      equity, peak, day_start, basis_loss (>= 0, $ of open basis MTM loss),
      margin_ratio, price_age_sec, clock_offset_sec, error_rate,
      transfers_open (bool)
    Returns {'action', 'reasons', 'drawdown', 'day_loss', 'alerts'}."""
    reasons, alerts = [], []
    action = OK
    eq, peak, day0 = f.get('equity'), f.get('peak'), f.get('day_start')

    dd = None if eq is None or not peak else max(0.0, 1 - eq / peak)
    day = None if eq is None or not day0 else max(0.0, 1 - eq / day0)

    if eq is None:
        action = FREEZE
        reasons.append('account equity could not be read')

    margin = f.get('margin_ratio')
    if dd is not None and dd >= cfg.max_drawdown:
        loss = peak - eq
        basis = min(f.get('basis_loss') or 0.0, loss)
        margin_ok = margin is None or cfg.margin_reduce is None or margin > cfg.margin_reduce
        if loss > 0 and basis / loss >= cfg.basis_share and margin_ok:
            action = _worse(action, FREEZE)
            reasons.append(f'drawdown {dd:.2%} ≥ {cfg.max_drawdown:.0%}, of which '
                           f'{basis / peak:.2%} is basis mark-to-market: FREEZE, not flatten')
        else:
            action = FLATTEN
            reasons.append(f'drawdown {dd:.2%} ≥ {cfg.max_drawdown:.0%} and not mostly '
                           f'basis: FLATTEN both legs')
    if day is not None and day >= cfg.daily_loss:
        action = _worse(action, FREEZE)
        reasons.append(f"today's loss {day:.2%} ≥ {cfg.daily_loss:.0%}")

    if cfg.margin_reduce is not None and margin is not None and margin <= cfg.margin_reduce:
        action = FLATTEN
        reasons.append(f'margin ratio {margin:.0%} ≤ reduce level {cfg.margin_reduce:.0%}')
    elif cfg.margin_alert is not None and margin is not None and margin <= cfg.margin_alert:
        alerts.append(f'margin ratio {margin:.0%} ≤ alert level {cfg.margin_alert:.0%}')

    age = f.get('price_age_sec')
    if age is None or age > cfg.stale_sec:
        action = _worse(action, FREEZE)
        reasons.append('prices stale' if age is not None else 'no price')
    clock = f.get('clock_offset_sec')
    if clock is None or abs(clock) > cfg.clock_max_sec:
        action = _worse(action, FREEZE)
        reasons.append('clock offset to OKX unknown' if clock is None
                       else f'clock {clock:+.1f} s off OKX')
    err = f.get('error_rate')
    if err is not None and err > cfg.error_rate_max:
        action = _worse(action, FREEZE)
        reasons.append(f'OKX errors {err:.0%} of requests')
    if f.get('transfers_open') is False:
        action = _worse(action, FREEZE)
        reasons.append('OKX deposits or withdrawals suspended')
    return {'action': action, 'reasons': reasons, 'drawdown': dd, 'day_loss': day,
            'alerts': alerts}


_ORDER = {OK: 0, FREEZE: 1, FLATTEN: 2}


def _worse(a, b):
    return a if _ORDER[a] >= _ORDER[b] else b
