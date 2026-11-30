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


def create_app(store=None, clock=None, desk=None, paper=None, runtime=None):
    app = Flask(__name__)
    app.config['TEMPLATES_AUTO_RELOAD'] = True
    now = clock or (lambda: datetime.now(timezone.utc))
    asset_version = str(int(datetime.now().timestamp()))

    # The engine can be rebuilt (settings saved): always read the current one.
    def _store():
        return runtime.store if runtime else store

    def _desk():
        return runtime.desk if runtime else desk

    def _paper():
        return runtime.paper if runtime else paper

    @app.get('/')
    def index():
        return render_template('index.html', asset_version=asset_version)

    @app.get('/api/recorder')
    def recorder():
        t = now()
        st = _store()
        snap = st.snapshot() if st is not None else None
        report = health.assess(snap, t)
        if st is None or not getattr(st, 'url', ''):
            report['why'] = 'the recorder is not connected yet: restart the desk'
        elif snap is None:
            report['why'] = ('the recorder did not answer: check this PC can reach supabase.co '
                             '(Exchanges > Recorder database > Test)')
        perps = (snap or {}).get('perps') or []
        return jsonify(_plain({
            'now': t,
            'health': report,
            'market': market_rows(perps),
            # The desk's own coins only: a 4-hourly coin we merely record
            # must not move the funding time the trader is shown.
            'next_settlement': health.next_settlement([p for p in perps if p.get('traded')], t),
            'last_backfill': (snap or {}).get('last_backfill'),
        }))

    @app.get('/api/desk')
    def desk_status():
        desk = _desk()
        if desk is None:
            why = (runtime.problem if runtime and runtime.problem else
                   'no OKX key saved: open Exchanges to add one')
            return jsonify({'connected': False, 'why': why})
        return jsonify(_plain({'connected': True, **desk.status()}))

    @app.get('/api/paper')
    def paper_book():
        pf = _paper()
        p = pf() if pf else None
        return jsonify(_plain(p or {'days': [], 'summary': None, 'why': 'paper not available'}))

    def _answer(result):
        ok, message = result
        return jsonify({'ok': ok, 'message': message}), (200 if ok else 409)

    def _need_desk():
        return (jsonify({'ok': False, 'message': 'no OKX key saved: open Exchanges to add one'}),
                409) if _desk() is None else None

    @app.post('/api/mode')
    def set_mode():
        if (r := _need_desk()):
            return r
        b = request.get_json(force=True, silent=True) or {}
        return _answer(_desk().set_mode(b.get('coin'), b.get('mode'), b.get('confirm')))

    @app.post('/api/trend')
    def set_trend():
        if (r := _need_desk()):
            return r
        b = request.get_json(force=True, silent=True) or {}
        return _answer(_desk().set_trend_mode(b.get('mode'), b.get('confirm')))

    @app.post('/api/enter')
    def manual_enter():
        if (r := _need_desk()):
            return r
        b = request.get_json(force=True, silent=True) or {}
        try:
            usd = float(b.get('usd'))
        except (TypeError, ValueError):
            return jsonify({'ok': False, 'message': 'size in USD is required'}), 400
        return _answer(_desk().manual_enter(b.get('coin'), usd))

    @app.post('/api/exit')
    def manual_exit():
        if (r := _need_desk()):
            return r
        b = request.get_json(force=True, silent=True) or {}
        return _answer(_desk().manual_exit(b.get('coin'), urgent=bool(b.get('urgent'))))

    @app.post('/api/kill')
    def kill():
        if (r := _need_desk()):
            return r
        _desk().kill('KILL pressed on the desk')
        return jsonify({'ok': True, 'message': 'everything OFF; closing at market'})

    @app.post('/api/risk/reset')
    def risk_reset():
        if (r := _need_desk()):
            return r
        b = request.get_json(force=True, silent=True) or {}
        return _answer(_desk().reset_risk(b.get('confirm')))

    # -- Exchanges: everything the trader sets, without opening .env -------

    @app.get('/api/settings')
    def get_settings():
        from . import settings
        return jsonify({'values': settings.masked(), 'live': bool(runtime and runtime.anything_live()),
                        'problem': runtime.problem if runtime else None,
                        'ready': bool(_desk() and _desk().ready),
                        'desk_problems': _desk().problems if _desk() else []})

    @app.post('/api/settings/<section>')
    def save_settings(section):
        from . import settings
        if runtime is None:
            return jsonify({'ok': False, 'message': 'settings are saved by the running desk'}), 409
        if runtime.anything_live():
            return jsonify({'ok': False, 'message': 'turn every coin and the trend sleeve OFF '
                                                    'before changing settings'}), 409
        body = request.get_json(force=True, silent=True) or {}
        try:
            settings.save(section, body)
        except ValueError as e:
            return jsonify({'ok': False, 'message': str(e)}), 400
        return _answer(runtime.reload())

    @app.get('/api/desk-settings')
    def get_desk_settings():
        from . import desksettings
        return jsonify({'fields': desksettings.schema(),
                        'live': bool(runtime and runtime.anything_live())})

    @app.post('/api/desk-settings')
    def save_desk_settings():
        from . import desksettings
        if runtime is None:
            return jsonify({'ok': False, 'message': 'settings are saved by the running desk'}), 409
        if runtime.anything_live():
            return jsonify({'ok': False, 'message': 'turn every coin and the trend sleeve OFF '
                                                    'before changing settings'}), 409
        body = request.get_json(force=True, silent=True) or {}
        try:
            desksettings.save(body)
        except ValueError as e:
            return jsonify({'ok': False, 'message': str(e)}), 400
        return _answer(runtime.reload())

    @app.post('/api/settings/<section>/test')
    def test_settings(section):
        from . import checks, settings
        body = request.get_json(force=True, silent=True) or {}
        env = dict(os.environ)
        for field, (name, secret) in settings.FIELDS.get(section, {}).items():
            v = body.get(field)
            if isinstance(v, bool):
                v = 'true' if v else 'false'
            if v not in (None, ''):
                env[name] = str(v).strip()
        if section in ('carry', 'trend'):
            from .config import ConfigError, demo_mode
            factory = runtime.client_factory if runtime else None
            if factory is None:
                from .config import okx_client as factory
            try:
                client = factory(env, 'OKX' if section == 'carry' else 'OKX_TREND')
                demo = demo_mode(env)
            except ConfigError as e:
                return jsonify({'lines': [{'check': 'Settings', 'ok': False, 'level': 'fail',
                                           'detail': str(e)}]})
            if client is None:
                return jsonify({'lines': [{'check': 'Key', 'ok': False, 'level': 'fail',
                                           'detail': 'enter the API key, secret key and passphrase'}]})
            return jsonify({'lines': checks.check_okx(client, demo, role=section)})
        if section == 'recorder':
            return jsonify({'lines': checks.check_recorder(env.get('RECORDER_DATABASE_URL', ''))})
        if section == 'telegram':
            return jsonify({'lines': checks.check_telegram(env.get('TELEGRAM_BOT_TOKEN'),
                                                          env.get('TELEGRAM_ALLOWED_USERS'))})
        return jsonify({'lines': []}), 404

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
                    since = start_ms - 100 * 86_400_000
                    raw = (data.load(url, paper.TRADED, since_ms=since) if isinstance(url, str)
                           else data.load_rest(url, since))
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
    from .config import load_env
    from .runtime import Runtime
    logging.basicConfig(level=logging.INFO)
    load_env()
    runtime = Runtime()
    runtime.build()
    runtime.run_loop()
    atexit.register(runtime.stop)
    app = create_app(runtime=runtime)
    port = int(os.environ.get('CARRY_PORT', DEFAULT_PORT))
    if '--no-browser' not in sys.argv:
        import webbrowser
        threading.Timer(1.5, lambda: webbrowser.open(f'http://127.0.0.1:{port}')).start()
    app.run(host='127.0.0.1', port=port)


if __name__ == '__main__':
    main()
