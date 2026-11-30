from datetime import datetime, timedelta, timezone
from decimal import Decimal

from carrydesk.webapp import create_app, market_rows

NOW = datetime(2026, 11, 30, 10, 0, tzinfo=timezone.utc)


class FakeStore:
    def __init__(self, snap):
        self.snap = snap

    def snapshot(self):
        return self.snap


def perp(**kw):
    row = {'inst_id': 'BTC-USDT-SWAP', 'coin': 'BTC', 'traded': True,
           'funding_rate': Decimal('0.00005'), 'avg_rate_90d': Decimal('0.0000484'),
           'n_90d': 270, 'funding_time': NOW + timedelta(hours=6),
           'prev_funding_time': NOW - timedelta(hours=2),
           'last_settlement': NOW - timedelta(hours=2),
           'basis_mid': Decimal('-0.0004'), 'basis_entry': Decimal('-0.00042'),
           'mark': Decimal('60000'), 'idx': Decimal('60010')}
    row.update(kw)
    return row


def test_funding_is_annualised_on_the_interval_okx_reports():
    eight, = market_rows([perp()])
    assert eight['interval_h'] == 8
    assert abs(eight['funding_annual'] - 0.00005 * 3 * 365) < 1e-12
    four, = market_rows([perp(prev_funding_time=NOW + timedelta(hours=2))])
    assert four['interval_h'] == 4
    assert abs(four['funding_annual'] - 0.00005 * 6 * 365) < 1e-12


def test_unmeasured_stays_none_through_to_the_screen():
    row, = market_rows([perp(funding_rate=None, avg_rate_90d=None,
                             prev_funding_time=None)])
    assert row['funding_rate'] is None
    assert row['funding_annual'] is None
    assert row['avg_annual_90d'] is None


def test_the_api_reports_unknown_when_the_database_cannot_be_read():
    app = create_app(FakeStore(None), clock=lambda: NOW)
    body = app.test_client().get('/api/recorder').get_json()
    assert body['health']['status'] == 'UNKNOWN'
    assert body['market'] == []
    assert body['next_settlement'] is None


def test_the_api_serves_health_and_the_market():
    snap = {'last_ok_minute': NOW - timedelta(seconds=20), 'last_minute': None,
            'last_backfill': None, 'instruments': [], 'perps': [perp()],
            'backfill': {'jobs': 60, 'done': 60, 'pages': 9000}}
    app = create_app(FakeStore(snap), clock=lambda: NOW)
    body = app.test_client().get('/api/recorder').get_json()
    assert body['health']['status'] == 'OK'
    assert body['market'][0]['coin'] == 'BTC'
    assert body['next_settlement'] == '2026-11-30T16:00:00Z'


def test_the_page_loads():
    app = create_app(FakeStore(None), clock=lambda: NOW)
    page = app.test_client().get('/')
    assert page.status_code == 200
    assert b'ladder.css' in page.data and b'carry.css' in page.data


class FakeDesk:
    def __init__(self):
        self.calls = []

    def status(self):
        return {'modes': {'BTC': 'OFF'}}

    def set_mode(self, coin, mode, confirm=None):
        self.calls.append(('mode', coin, mode, confirm))
        return (confirm == f'LIVE {coin}' or mode != 'LIVE'), 'checked by the coordinator'

    def kill(self, why):
        self.calls.append(('kill', why))


def test_live_goes_through_the_coordinators_check_and_its_refusal_comes_back():
    desk = FakeDesk()
    c = create_app(FakeStore(None), clock=lambda: NOW, desk=desk).test_client()
    r = c.post('/api/mode', json={'coin': 'BTC', 'mode': 'LIVE'})
    assert r.status_code == 409 and r.get_json()['ok'] is False
    r = c.post('/api/mode', json={'coin': 'BTC', 'mode': 'LIVE', 'confirm': 'LIVE BTC'})
    assert r.status_code == 200
    assert desk.calls[-1] == ('mode', 'BTC', 'LIVE', 'LIVE BTC')


def test_without_a_key_the_desk_reads_and_refuses_commands_plainly():
    c = create_app(FakeStore(None), clock=lambda: NOW).test_client()
    assert c.get('/api/desk').get_json()['connected'] is False
    r = c.post('/api/kill')
    assert r.status_code == 409 and 'no OKX key' in r.get_json()['message']


def test_the_funding_strip_follows_the_traded_coins_not_a_4_hourly_recorded_one():
    snap = {'last_ok_minute': NOW, 'last_minute': None, 'last_backfill': None, 'instruments': [],
            'perps': [perp(), perp(inst_id='LIT-USDT-SWAP', coin='LIT', traded=False,
                                funding_time=NOW + timedelta(hours=2))],
            'backfill': None}
    body = create_app(FakeStore(snap), clock=lambda: NOW).test_client().get('/api/recorder').get_json()
    assert body['next_settlement'] == '2026-11-30T16:00:00Z'      # BTC's, not LIT's 12:00


def test_without_a_recorder_connection_the_banner_says_how_to_connect():
    from carrydesk.store import RecorderStore
    body = create_app(RecorderStore(''), clock=lambda: NOW).test_client().get('/api/recorder').get_json()
    assert body['health']['status'] == 'UNKNOWN'
    assert 'not connected yet' in body['health']['why']


def test_an_unanswering_recorder_api_says_what_to_check():
    from carrydesk.store import RestRecorderStore

    def boom(name, b):
        raise OSError('no route')
    body = create_app(RestRecorderStore('https://x', 'k', post=boom),
                      clock=lambda: NOW).test_client().get('/api/recorder').get_json()
    assert body['health']['status'] == 'UNKNOWN'
    assert 'supabase.co' in body['health']['why']
