"""The carry desk's web screen and its routes.

Reads: recorder health, the market, the desk (modes, risk, holdings,
signals, alerts) and the paper book. Writes: only the desk's own
commands - mode, trend mode, kill, manual enter and exit - and every one
goes through the coordinator, which applies the same checks a click, a
Telegram message or the Algo gets. Nothing here talks to OKX itself.
"""

import os
from datetime import datetime, timezone
from decimal import Decimal

from flask import Flask, jsonify, render_template, request

from . import health

#: Settlements a year at OKX's current 8-hour interval, for the
#: annualised display only. The interval itself is read from the data.
HOURS_PER_YEAR = 365 * 24
#: The carry desk's screen. Nexus uses 8000; this one sits clear of it.
DEFAULT_PORT = '8050'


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


def create_app(store, clock=None, desk=None, paper=None):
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

    @app.get('/api/desk')
    def desk_status():
        if desk is None:
            return jsonify({'connected': False,
                            'why': 'no OKX key in .env: the desk shows the market and paper only'})
        return jsonify(_plain({'connected': True, **desk.status()}))

    @app.get('/api/paper')
    def paper_book():
        p = paper() if paper else None
        return jsonify(_plain(p or {'days': [], 'summary': None, 'why': 'paper not available'}))

    def _answer(result):
        ok, message = result
        return jsonify({'ok': ok, 'message': message}), (200 if ok else 409)

    def _need_desk():
        return (jsonify({'ok': False, 'message': 'no OKX key in .env'}), 409) if desk is None else None

    @app.post('/api/mode')
    def set_mode():
        if (r := _need_desk()):
            return r
        b = request.get_json(force=True, silent=True) or {}
        return _answer(desk.set_mode(b.get('coin'), b.get('mode'), b.get('confirm')))

    @app.post('/api/trend')
    def set_trend():
        if (r := _need_desk()):
            return r
        b = request.get_json(force=True, silent=True) or {}
        return _answer(desk.set_trend_mode(b.get('mode'), b.get('confirm')))

    @app.post('/api/enter')
    def manual_enter():
        if (r := _need_desk()):
            return r
        b = request.get_json(force=True, silent=True) or {}
        try:
            usd = float(b.get('usd'))
        except (TypeError, ValueError):
            return jsonify({'ok': False, 'message': 'size in USD is required'}), 400
        return _answer(desk.manual_enter(b.get('coin'), usd))

    @app.post('/api/exit')
    def manual_exit():
        if (r := _need_desk()):
            return r
        b = request.get_json(force=True, silent=True) or {}
        return _answer(desk.manual_exit(b.get('coin'), urgent=bool(b.get('urgent'))))

    @app.post('/api/kill')
    def kill():
        if (r := _need_desk()):
            return r
        desk.kill('KILL pressed on the desk')
        return jsonify({'ok': True, 'message': 'everything OFF; closing at market'})

    return app


def _paper_cache(url, start_ms, ttl=600):
    """Paper book, recomputed at most every `ttl` seconds."""
    import threading
    import time as _time
    from . import data, paper
    state = {'at': 0.0, 'value': None}
    lock = threading.Lock()

    def get():
        with lock:
            if _time.time() - state['at'] > ttl:
                state['at'] = _time.time()
                try:
                    raw = data.load(url, paper.TRADED, since_ms=start_ms - 100 * 86_400_000)
                    state['value'] = paper.run(raw, start_ms, 50_000)
                except Exception as e:  # noqa: BLE001 - shown on the screen, in words
                    state['value'] = {'days': [], 'summary': None, 'why': f'paper: {e}'}
            return state['value']
    return get


def main():
    import atexit
    import logging
    import sys
    import threading
    import time as _time
    from .carrybook import Book
    from .config import ROOT, ConfigError, load_env, okx_client
    from .store import RecorderStore
    from .telegram import alert_sink
    logging.basicConfig(level=logging.INFO)
    load_env()
    env = os.environ
    url = env.get('RECORDER_DATABASE_URL', '')
    try:
        carry_client = okx_client(env, 'OKX')
        trend_client = okx_client(env, 'OKX_TREND')
    except ConfigError as e:
        sys.exit(f'Not starting: {e}')
    desk = None
    if carry_client:
        from .broker import CarryBroker
        from .coordinator import Coordinator
        (ROOT / 'data').mkdir(exist_ok=True)
        desk = Coordinator(
            CarryBroker(carry_client), Book(str(ROOT / 'data' / 'carry_book.db')),
            trend_broker=CarryBroker(trend_client, prefix='ct') if trend_client else None,
            trend_book=Book(str(ROOT / 'data' / 'trend_book.db')) if trend_client else None,
            alert=alert_sink(env))
        desk.start()
        atexit.register(desk.stop)

        def loop():
            while True:
                try:
                    desk.tick()
                except Exception:  # noqa: BLE001 - the loop must never die
                    logging.exception('desk loop')
                _time.sleep(1.0)
        threading.Thread(target=loop, daemon=True, name='desk').start()
    start = env.get('PAPER_START', '2026-11-30')
    start_ms = int(datetime.strptime(start, '%Y-%m-%d').replace(tzinfo=timezone.utc).timestamp() * 1000)
    app = create_app(RecorderStore(url), desk=desk,
                     paper=_paper_cache(url, start_ms) if url else None)
    port = int(env.get('CARRY_PORT', DEFAULT_PORT))
    if '--no-browser' not in sys.argv:
        import webbrowser
        threading.Timer(1.5, lambda: webbrowser.open(f'http://127.0.0.1:{port}')).start()
    app.run(host='127.0.0.1', port=port)


if __name__ == '__main__':
    main()
