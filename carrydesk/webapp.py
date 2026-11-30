"""The carry desk's web screen. Phase 1: recorder health and the market
the recorder sees. It reads; it never trades. There is no order route.
"""

import os
from datetime import datetime, timezone
from decimal import Decimal

from flask import Flask, jsonify, render_template

from . import health

#: Settlements a year at OKX's current 8-hour interval, for the
#: annualised display only. The interval itself is read from the data.
HOURS_PER_YEAR = 365 * 24


def _plain(value):
    """JSON-safe: Decimal to float, datetime to ISO-8601 UTC."""
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc).isoformat().replace('+00:00', 'Z')
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def market_rows(perps):
    """Per coin: funding now, the real 90-day average, both annualised,
    and the basis. Unmeasured stays None and renders as a dash."""
    rows = []
    for p in perps or []:
        rate = p.get('funding_rate')
        avg = p.get('avg_rate_90d')
        interval_h = None
        if p.get('funding_time') and p.get('prev_funding_time'):
            interval_h = (p['funding_time'] - p['prev_funding_time']
                          ).total_seconds() / 3600
        per_year = HOURS_PER_YEAR / interval_h if interval_h else None

        def annual(r):
            return None if r is None or per_year is None else float(r) * per_year

        rows.append({
            'coin': p.get('coin'),
            'traded': bool(p.get('traded')),
            'funding_rate': rate,
            'funding_annual': annual(rate),
            'avg_rate_90d': avg,
            'avg_annual_90d': annual(avg),
            'settlements_90d': p.get('n_90d'),
            'interval_h': interval_h,
            'funding_time': p.get('funding_time'),
            'basis_mid': p.get('basis_mid'),
            'basis_entry': p.get('basis_entry'),
            'mark': p.get('mark'),
            'index': p.get('idx'),
        })
    return rows


def create_app(store, clock=None):
    app = Flask(__name__)
    app.config['TEMPLATES_AUTO_RELOAD'] = True
    now = clock or (lambda: datetime.now(timezone.utc))
    asset_version = str(int(datetime.now().timestamp()))

    @app.get('/')
    def index():
        return render_template('index.html', asset_version=asset_version)

    @app.get('/api/recorder')
    def recorder():
        t = now()
        snap = store.snapshot()
        report = health.assess(snap, t)
        perps = (snap or {}).get('perps') or []
        return jsonify(_plain({
            'now': t,
            'health': report,
            'market': market_rows(perps),
            'next_settlement': health.next_settlement(perps, t),
            'last_backfill': (snap or {}).get('last_backfill'),
        }))

    return app


def main():
    from .config import load_env
    load_env()
    from .store import RecorderStore
    app = create_app(RecorderStore(os.environ.get('RECORDER_DATABASE_URL', '')))
    app.run(host='127.0.0.1', port=int(os.environ.get('CARRY_PORT', '8010')))


if __name__ == '__main__':
    main()
