"""Every setting the desk trades by, set on the Settings window.

Not secrets, so they live in data/desk_settings.json (keys stay in .env).
Each field has its approved default, its range and a line saying what it
does; anything not yet approved defaults to OFF (0). Saving restarts the
desk with every coin OFF and is refused while anything is LIVE.
"""

import json
import os
from dataclasses import dataclass

from .config import ROOT

PATH = ROOT / 'data' / 'desk_settings.json'


@dataclass(frozen=True)
class Field:
    key: str
    group: str
    label: str
    default: float
    lo: float
    hi: float
    unit: str
    help: str
    integer: bool = False
    off_at_zero: bool = False


FIELDS = [
    # -- carry --------------------------------------------------------------
    Field('weight_btc', 'Carry', 'BTC size', 45, 0, 90, '% of equity',
          'Spot bought (and perp shorted) as a share of the carry account\'s equity.'),
    Field('weight_eth', 'Carry', 'ETH size', 45, 0, 90, '% of equity',
          'The rest of equity stays as USDT: the margin buffer for the short.'),
    Field('exit_n', 'Carry', 'Exit after negative settlements', 0, 0, 30, 'settlements',
          'Exit a coin when its last N settlements were all negative; re-enter when funding is back. '
          'The backtest found this costs more than it saves.', integer=True, off_at_zero=True),
    Field('band', 'Carry', 'Rebalance band', 0, 0, 100, '%',
          'Re-size a coin when its notional drifts this far from its target.', off_at_zero=True),
    Field('scale_lookback', 'Carry', 'Scale size with funding', 0, 0, 90, 'settlements',
          'Size = target x (average of the last N settlements / reference rate), between the floor '
          'and full size. Needs a rebalance band to act after entry.', integer=True, off_at_zero=True),
    Field('scale_ref_bp', 'Carry', 'Scale: reference rate', 1.0, 0.1, 10, 'bp per 8h',
          '1 bp per 8 hours is about 11% a year.'),
    Field('scale_floor', 'Carry', 'Scale: smallest size', 25, 0, 100, '% of target', ''),
    # -- execution ----------------------------------------------------------
    Field('slices', 'Execution', 'Slices per entry or exit', 2, 1, 10, 'orders',
          'The spot leg is worked in this many resting orders, one at a time.', integer=True),
    Field('leg_gap_sec', 'Execution', 'Longest one leg may stand alone', 5, 1, 60, 'seconds',
          'A spot fill not hedged by then is sold back at market, with an alert.'),
    Field('slice_timeout_sec', 'Execution', 'Resting slice timeout', 120, 10, 3600, 'seconds',
          'A slice nobody fills by then is cancelled and posted again at the bid.'),
    Field('repeg_sec', 'Execution', 'Follow the bid every', 2, 1, 60, 'seconds', ''),
    Field('rehedge', 'Execution', 'Re-hedge a lost hedge automatically', 0, 0, 1, 'on/off',
          'If OKX closes part of the short outside the desk (auto-deleveraging), short it again; '
          'if that fails for 60 s, sell the unhedged spot.', integer=True, off_at_zero=True),
    # -- trend --------------------------------------------------------------
    Field('trend_lookback', 'Trend sleeve', 'Look-back', 28, 5, 120, 'days',
          'Long if the coin rose over this many days, short if it fell.', integer=True),
    Field('trend_size', 'Trend sleeve', 'Size', 15, 1, 50, '% of capital (gross)',
          'Gross perp notional across BTC and ETH, split to equal volatility.'),
    Field('trend_vol_days', 'Trend sleeve', 'Volatility window', 60, 10, 180, 'days', '', integer=True),
    # -- risk ---------------------------------------------------------------
    Field('max_drawdown', 'Risk', 'Account drawdown limit', 5, 0.5, 20, '% from peak',
          'Mostly basis: freeze entries. Otherwise: flatten both legs of everything.'),
    Field('daily_loss', 'Risk', 'Daily loss limit', 1, 0.1, 10, '% of equity',
          'From 00:00 UTC. Freezes new entries; closes always work.'),
    Field('basis_share', 'Risk', '"Mostly basis" means at least', 50, 10, 100, '% of the drawdown', ''),
    Field('stale_sec', 'Risk', 'Prices stale after', 60, 5, 600, 'seconds', 'Stale prices freeze new entries.'),
    Field('margin_alert', 'Risk', 'Margin ratio alert', 0, 0, 2000, '%',
          'Alert when OKX\'s margin ratio falls to this. 0 = off (not yet approved).', off_at_zero=True),
    Field('margin_reduce', 'Risk', 'Margin ratio: close both legs', 0, 0, 1000, '%',
          'Close both legs at market at this margin ratio. 0 = off (not yet approved).', off_at_zero=True),
]
BY_KEY = {f.key: f for f in FIELDS}


def defaults():
    return {f.key: f.default for f in FIELDS}


def load(path=None):
    path = path or PATH
    values = defaults()
    try:
        saved = json.loads(open(path, encoding='utf-8').read())
        values.update({k: v for k, v in saved.items() if k in BY_KEY})
    except (OSError, ValueError):
        pass
    return values


def validate(values):
    """Clean values, or ValueError naming the field and its range."""
    out = {}
    for k, raw in values.items():
        f = BY_KEY.get(k)
        if f is None:
            raise ValueError(f'unknown setting {k}')
        try:
            v = float(raw)
        except (TypeError, ValueError):
            raise ValueError(f'{f.label}: a number is required')
        if not (f.lo <= v <= f.hi):
            raise ValueError(f'{f.label}: between {f.lo:g} and {f.hi:g} {f.unit}')
        out[k] = int(round(v)) if f.integer else v
    merged = {**load(), **out}
    if merged['weight_btc'] + merged['weight_eth'] > 95:
        raise ValueError('BTC size + ETH size can be at most 95% of equity: '
                         'the rest is the USDT margin buffer')
    return out


def save(values, path=None):
    path = path or PATH
    clean = validate(values)
    merged = {**load(path), **clean}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = str(path) + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(merged, f, indent=1)
    os.replace(tmp, path)
    return merged


def configs(values=None):
    """The desk's config objects from the saved settings."""
    from .carryexec import ExecConfig
    from .judge import CarryConfig, TrendConfig
    from .risk import RiskConfig
    v = values or load()
    off = lambda x: x or None  # noqa: E731 - 0 means OFF
    carry = CarryConfig(weights={'BTC': v['weight_btc'] / 100, 'ETH': v['weight_eth'] / 100},
                        exit_n=off(int(v['exit_n'])), band=off(v['band'] / 100),
                        scale_lookback=off(int(v['scale_lookback'])),
                        scale_ref=v['scale_ref_bp'] / 1e4, scale_floor=v['scale_floor'] / 100)
    trend = TrendConfig(lookback_days=int(v['trend_lookback']), size=v['trend_size'] / 100,
                        vol_days=int(v['trend_vol_days']))
    risk = RiskConfig(max_drawdown=v['max_drawdown'] / 100, daily_loss=v['daily_loss'] / 100,
                      basis_share=v['basis_share'] / 100, stale_sec=v['stale_sec'],
                      margin_alert=off(v['margin_alert'] / 100), margin_reduce=off(v['margin_reduce'] / 100))
    exe = ExecConfig(slices=int(v['slices']), leg_gap_sec=v['leg_gap_sec'],
                     slice_timeout_sec=v['slice_timeout_sec'], repeg_sec=v['repeg_sec'])
    return {'carry': carry, 'trend': trend, 'risk': risk, 'exec': exe, 'rehedge': bool(v['rehedge'])}


def schema():
    vals = load()
    return [{'key': f.key, 'group': f.group, 'label': f.label, 'value': vals[f.key],
             'default': f.default, 'lo': f.lo, 'hi': f.hi, 'unit': f.unit, 'help': f.help,
             'integer': f.integer, 'off_at_zero': f.off_at_zero} for f in FIELDS]
