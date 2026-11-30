"""Recorder health: every guard that withholds an OK has a control that
turns the condition off and gets the OK back."""

from datetime import datetime, timedelta, timezone

from carrydesk import health

NOW = datetime(2026, 11, 30, 10, 0, tzinfo=timezone.utc)


def snap(last_ok=NOW - timedelta(seconds=30), book_age=timedelta(seconds=30),
         minutes=60, first=NOW - timedelta(hours=3),
         prev=NOW - timedelta(hours=2), have=NOW - timedelta(hours=2),
         errors=None):
    return {
        'last_ok_minute': last_ok,
        'last_minute': {'started_at': last_ok, 'ok': not errors,
                        'errors': errors or []},
        'last_backfill': None,
        'instruments': [{'inst_id': 'BTC-USDT', 'inst_type': 'SPOT', 'coin': 'BTC',
                         'first_ts': first, 'last_ts': NOW - book_age,
                         'minutes_1h': minutes}],
        'perps': [{'inst_id': 'BTC-USDT-SWAP', 'coin': 'BTC',
                   'prev_funding_time': prev, 'last_settlement': have,
                   'funding_rate': 0.00005, 'funding_time': prev + timedelta(hours=8)}],
        'backfill': {'jobs': 5, 'done': 5, 'pages': 700},
    }


def test_a_healthy_recorder_reads_ok():
    r = health.assess(snap(), NOW)
    assert r['status'] == 'OK'
    assert r['recorder'] == {'status': 'OK', 'age_s': 30}
    assert r['instruments'][0]['coverage_1h'] == 1.0


def test_an_unreadable_database_is_unknown_not_ok_and_not_down():
    r = health.assess(None, NOW)
    assert r['status'] == 'UNKNOWN'
    assert r['recorder']['age_s'] is None


def test_a_recorder_that_never_ran_is_down_and_says_so():
    r = health.assess(snap(last_ok=None), NOW)
    assert r['status'] == 'DOWN'
    assert 'never completed' in r['why']


def test_late_then_down_as_the_last_good_run_ages():
    assert health.assess(snap(last_ok=NOW - timedelta(minutes=5)), NOW)['recorder']['status'] == 'LATE'
    assert health.assess(snap(last_ok=NOW - timedelta(minutes=11)), NOW)['recorder']['status'] == 'DOWN'
    # Control: inside the limit it is OK.
    assert health.assess(snap(last_ok=NOW - timedelta(minutes=2)), NOW)['recorder']['status'] == 'OK'


def test_gaps_in_the_last_hour_read_late():
    r = health.assess(snap(minutes=40), NOW)
    assert r['instruments'][0]['status'] == 'LATE'
    assert r['status'] == 'LATE'
    # Control: full coverage is OK.
    assert health.assess(snap(minutes=60), NOW)['instruments'][0]['status'] == 'OK'


def test_a_recorder_that_just_started_is_not_called_gappy():
    """Five minutes in with five rows is 100%, not 8%."""
    r = health.assess(snap(minutes=5, first=NOW - timedelta(minutes=4, seconds=30)), NOW)
    assert r['instruments'][0]['coverage_1h'] == 1.0
    assert r['instruments'][0]['status'] == 'OK'


def test_unmeasured_coverage_is_none_not_zero():
    r = health.assess(snap(minutes=None), NOW)
    assert r['instruments'][0]['coverage_1h'] is None


def test_a_settlement_okx_made_that_we_lack_is_down_after_the_grace():
    missing = snap(prev=NOW - timedelta(minutes=20), have=NOW - timedelta(hours=8, minutes=20))
    assert health.assess(missing, NOW)['settlements'][0]['status'] == 'DOWN'
    # Control: inside the grace the next run fetches it; that is OK.
    fresh = snap(prev=NOW - timedelta(minutes=5), have=NOW - timedelta(hours=8, minutes=5))
    assert health.assess(fresh, NOW)['settlements'][0]['status'] == 'OK'
    # Control: recorded, OK.
    assert health.assess(snap(), NOW)['settlements'][0]['status'] == 'OK'


def test_the_last_runs_errors_are_shown_in_okx_words():
    err = {'where': 'book BTC-USDT', 'code': '50011', 'message': '50011 Too Many Requests'}
    assert health.assess(snap(errors=[err]), NOW)['errors'] == [err]


def test_the_next_settlement_is_read_from_the_data_not_assumed():
    perps = [{'funding_time': NOW + timedelta(hours=3)},
             {'funding_time': NOW + timedelta(hours=1)},   # a 4-hour coin
             {'funding_time': None}]
    assert health.next_settlement(perps, NOW) == NOW + timedelta(hours=1)
    assert health.next_settlement([], NOW) is None
