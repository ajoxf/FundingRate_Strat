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
