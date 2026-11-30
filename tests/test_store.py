"""The store against a real Postgres with the recorder schema, read through
the read-only role. Set RECORDER_TEST_URL to run it; skipped otherwise."""

import os
from datetime import datetime, timezone

import pytest

from carrydesk import health
from carrydesk.store import RecorderStore

URL = os.environ.get('RECORDER_TEST_URL')


def test_an_unreachable_database_reads_as_none():
    store = RecorderStore('postgresql://nobody@127.0.0.1:1/none')
    assert store.snapshot() is None
    assert health.assess(store.snapshot(), datetime.now(timezone.utc))['status'] == 'UNKNOWN'


def test_no_url_reads_as_none():
    assert RecorderStore('').snapshot() is None


@pytest.mark.skipif(not URL, reason='set RECORDER_TEST_URL to a recorder database')
def test_the_reader_role_reads_every_part_of_the_snapshot():
    snap = RecorderStore(URL).snapshot()
    assert snap is not None
    assert {'last_ok_minute', 'instruments', 'perps', 'backfill'} <= set(snap)
    coins = {p['coin'] for p in snap['perps']}
    assert {'BTC', 'ETH'} <= coins
