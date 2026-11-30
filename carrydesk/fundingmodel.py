"""Funding: the real record, and a reconstruction where none exists.

OKX's funding history goes back ~3 months. Before that, funding per
settlement is ESTIMATED as  A + B * (mean premium over the 8 hourly
closes up to the settlement). Every rate this module hands out carries
its source, 'real' or 'estimate', and the backtest keeps the label all
the way to the report.

Three premium definitions are compared, fitted on the first half of the
real settlements and scored on the second half:
  spot  : perp close / spot close - 1   (the stat-arb desk's method)
  index : perp close / index close - 1  (OKX measures its premium
          against the index, a multi-venue composite)
  mark  : mark close / index close - 1
"""

from statistics import fmean

HOUR_MS = 3_600_000
PREMIUMS = ('spot', 'index', 'mark')


def premium_series(hourly, kind):
    """{close_ms: premium} from aligned hourly closes.
    hourly: {close_ms: {'spot','perp','index','mark'}}."""
    num, den = {'spot': ('perp', 'spot'), 'index': ('perp', 'index'),
                'mark': ('mark', 'index')}[kind]
    out = {}
    for t, row in hourly.items():
        a, b = row.get(num), row.get(den)
        if a is not None and b:
            out[t] = a / b - 1
    return out


def window_mean(prem, settle_ms, hours=8):
    """Mean premium over the `hours` hourly closes ending at the
    settlement. None if any close is missing: unmeasured is not zero."""
    vals = [prem.get(settle_ms - i * HOUR_MS) for i in range(hours)]
    if any(v is None for v in vals):
        return None
    return fmean(vals)


def ols(xs, ys):
    """y = a + b x by least squares. Returns (a, b)."""
    mx, my = fmean(xs), fmean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return my, 0.0
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    return my - b * mx, b


def corr(xs, ys):
    mx, my = fmean(xs), fmean(ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    return None if sxx == 0 or syy == 0 else sxy / (sxx * syy) ** 0.5


def fit(real, prem):
    """Fit on the first half of the real settlements, score on the
    second. real: [(settle_ms, rate)] sorted. Returns the fit on ALL real
    settlements (what the reconstruction uses) plus the honest
    out-of-sample score of a fit that never saw the second half."""
    pairs = [(t, window_mean(prem, t), r) for t, r in real]
    pairs = [(t, x, r) for t, x, r in pairs if x is not None]
    if len(pairs) < 20:
        return None
    half = len(pairs) // 2
    a1, b1 = ols([x for _, x, _ in pairs[:half]], [r for _, _, r in pairs[:half]])
    test = pairs[half:]
    pred = [a1 + b1 * x for _, x, _ in test]
    actual = [r for _, _, r in test]
    a, b = ols([x for _, x, _ in pairs], [r for _, _, r in pairs])
    return {
        'a': a, 'b': b, 'n': len(pairs),
        'oos_corr': corr(pred, actual),
        'oos_mae': fmean([abs(p - y) for p, y in zip(pred, actual)]),
        'oos_mean_pred': fmean(pred), 'oos_mean_actual': fmean(actual),
    }


def settlement_times(start_ms, end_ms, interval_h=8):
    """Settlement instants at 00:00/08:00/16:00 UTC (for an 8-hour coin)
    between start and end. Used only for the ESTIMATED period; real
    settlements come with their own times."""
    step = interval_h * HOUR_MS
    t = -(-start_ms // step) * step
    out = []
    while t <= end_ms:
        out.append(t)
        t += step
    return out


def combined(real, prem, a, b, start_ms, end_ms, interval_h=8):
    """Real settlements where they exist; before the first real one,
    the reconstruction. Returns [(settle_ms, rate, source)] sorted."""
    first_real = min((t for t, _ in real), default=None)
    out = []
    for t in settlement_times(start_ms, end_ms, interval_h):
        if first_real is not None and t >= first_real:
            break
        x = window_mean(prem, t)
        if x is not None:
            out.append((t, a + b * x, 'estimate'))
    out += [(t, r, 'real') for t, r in real if start_ms <= t <= end_ms]
    return sorted(out)
