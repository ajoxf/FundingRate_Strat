"""Performance maths, the institutional way. Pure; standard library only.

Every ratio works on DAILY returns and is annualised by sqrt(365) (crypto
trades every day). Each function says how it is calculated so the report
can show the simplified calculation next to the number.
"""

import math
from statistics import NormalDist, fmean, pstdev

DAYS = 365
_N = NormalDist()


def daily_returns(equity):
    """Simple returns between consecutive daily equity values."""
    return [b / a - 1 for a, b in zip(equity, equity[1:]) if a]


def twr(returns):
    """Time-weighted return: the product of (1 + r) - 1. No flows here,
    so it equals end equity / start equity - 1."""
    out = 1.0
    for r in returns:
        out *= 1 + r
    return out - 1


def annualised(total, days):
    """(1 + total) ^ (365 / days) - 1. None under 30 days: annualising a
    few days of carry says nothing."""
    if days < 30:
        return None
    return (1 + total) ** (DAYS / days) - 1


def sharpe(returns):
    """mean(daily) / stdev(daily) * sqrt(365). Risk-free taken as 0."""
    if len(returns) < 2:
        return None
    sd = pstdev(returns)
    return None if sd == 0 else fmean(returns) / sd * math.sqrt(DAYS)


def sortino(returns):
    """mean(daily) / downside deviation * sqrt(365); downside deviation =
    sqrt(mean(min(r, 0)^2)) over ALL days."""
    if len(returns) < 2:
        return None
    dd = math.sqrt(fmean([min(r, 0.0) ** 2 for r in returns]))
    return None if dd == 0 else fmean(returns) / dd * math.sqrt(DAYS)


def max_drawdown(equity):
    """Largest fall from a running peak, as a fraction (0.05 = 5%)."""
    peak, worst = -math.inf, 0.0
    for e in equity:
        peak = max(peak, e)
        if peak > 0:
            worst = max(worst, 1 - e / peak)
    return worst


def calmar(equity):
    """Annualised return / max drawdown."""
    days = len(equity) - 1
    ann = annualised(equity[-1] / equity[0] - 1, days) if days else None
    mdd = max_drawdown(equity)
    return None if ann is None or mdd == 0 else ann / mdd


def moments(returns):
    """Skew and (non-excess) kurtosis of daily returns."""
    n = len(returns)
    m = fmean(returns)
    sd = pstdev(returns)
    if n < 3 or sd == 0:
        return 0.0, 3.0
    skew = fmean([((r - m) / sd) ** 3 for r in returns])
    kurt = fmean([((r - m) / sd) ** 4 for r in returns])
    return skew, kurt


def deflated_sharpe(returns, trial_sharpes):
    """Bailey & Lopez de Prado's deflated Sharpe ratio: the probability
    that the TRUE Sharpe of the chosen variant is above the best Sharpe
    we would expect from luck alone, given how many variants were tried.

    Works on per-day (not annualised) Sharpe ratios:
      SR0 = sqrt(Var[SR_k]) * ((1-g) * Z(1 - 1/K) + g * Z(1 - 1/(K e)))
      DSR = Phi( (SR - SR0) * sqrt(T-1) / sqrt(1 - skew*SR + (kurt-1)/4 * SR^2) )
    trial_sharpes: the per-day Sharpe of every variant tried (K of them).
    """
    t = len(returns)
    if t < 3 or not trial_sharpes:
        return None
    sd = pstdev(returns)
    if sd == 0:
        return None
    sr = fmean(returns) / sd
    k = len(trial_sharpes)
    euler = 0.5772156649
    if k > 1:
        v = pstdev(trial_sharpes)
        sr0 = v * ((1 - euler) * _N.inv_cdf(1 - 1 / k)
                   + euler * _N.inv_cdf(1 - 1 / (k * math.e)))
    else:
        sr0 = 0.0
    skew, kurt = moments(returns)
    denom = 1 - skew * sr + (kurt - 1) / 4 * sr ** 2
    if denom <= 0:
        return None
    return _N.cdf((sr - sr0) * math.sqrt(t - 1) / math.sqrt(denom))


def t_stat(returns):
    """mean / (stdev / sqrt(n)): is the average day clearly above zero?"""
    n = len(returns)
    if n < 2:
        return None
    sd = pstdev(returns)
    return None if sd == 0 else fmean(returns) / (sd / math.sqrt(n))


def summary(equity, start_capital):
    """Every headline figure for one daily equity curve."""
    rets = daily_returns(equity)
    days = len(equity) - 1
    total = equity[-1] / equity[0] - 1 if equity else None
    return {
        'days': days,
        'start': equity[0], 'end': equity[-1],
        'return_on_capital': (equity[-1] - equity[0]) / start_capital,
        'twr': twr(rets),
        'annualised': annualised(total, days) if days else None,
        'sharpe': sharpe(rets),
        'sortino': sortino(rets),
        'calmar': calmar(equity) if days else None,
        'max_drawdown': max_drawdown(equity),
        'worst_day': min(rets) if rets else None,
        't_stat': t_stat(rets),
    }
