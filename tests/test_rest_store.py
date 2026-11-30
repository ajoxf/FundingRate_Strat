"""The recorder read through the Supabase API (publishable key)."""

from datetime import datetime, timezone

from carrydesk import data
from carrydesk.store import RestRecorderStore

SNAP = {
    'last_ok_minute': '2026-11-30T12:00:05.1+00:00',
    'last_minute': {'started_at': '2026-11-30T12:00:00+00:00', 'ok': True, 'errors': None},
    'last_backfill': None,
    'instruments': [{'inst_id': 'BTC-USDT', 'inst_type': 'SPOT', 'coin': 'BTC',
                     'first_ts': '2026-11-30T00:00:00+00:00', 'last_ts': None, 'minutes_1h': 60}],
    'perps': [{'inst_id': 'BTC-USDT-SWAP', 'coin': 'BTC', 'traded': True, 'funding_rate': 0.0001,
               'prev_funding_time': '2026-11-30T08:00:00+00:00',
               'funding_time': '2026-11-30T16:00:00+00:00', 'last_settlement': None}],
    'backfill': {'jobs': 4, 'done': 4, 'pages': 100},
}


def test_snapshot_parses_times_to_aware_datetimes():
    s = RestRecorderStore('https://x.supabase.co/', 'k', post=lambda n, b: dict(SNAP)).snapshot()
    assert s['last_ok_minute'] == datetime(2026, 11, 30, 12, 0, 5, 100000, tzinfo=timezone.utc)
    assert s['last_minute']['started_at'].tzinfo is not None
    assert s['perps'][0]['funding_time'] == datetime(2026, 11, 30, 16, tzinfo=timezone.utc)
    assert s['perps'][0]['last_settlement'] is None       # unknown stays unknown
    assert s['instruments'][0]['last_ts'] is None


def test_unreadable_api_is_unknown_not_empty():
    def boom(name, body):
        raise OSError('no route')
    assert RestRecorderStore('https://x', 'k', post=boom).snapshot() is None


def test_control_readable_api_is_not_none():
    assert RestRecorderStore('https://x', 'k', post=lambda n, b: dict(SNAP)).snapshot() is not None


def test_history_keyed_by_close_time():
    h = {'candles': [['BTC', 'spot', 0, 100.0], ['BTC', 'perp', 0, 100.5]],
         'funding': [['BTC', 8 * 3_600_000, 0.0001], ['BTC', 0, 0.0002]]}
    store = RestRecorderStore('https://x', 'k', post=lambda n, b: h)
    raw = data.load_rest(store, 0)
    assert raw['BTC']['hourly'] == {3_600_000: {'spot': 100.0, 'perp': 100.5}}
    assert raw['BTC']['real'] == [(0, 0.0002), (8 * 3_600_000, 0.0001)]


def test_runtime_uses_api_when_no_connection_string(tmp_path):
    from carrydesk.runtime import Runtime
    rt = Runtime(env={}, client_factory=lambda env, p: None, book_dir=tmp_path)
    rt.build()
    assert isinstance(rt.store, RestRecorderStore)
    assert rt.store.key.startswith('sb_publishable_')
