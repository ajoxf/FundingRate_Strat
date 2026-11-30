"""Recorder health: is the data the backtest will be judged on arriving?

Pure. `assess(snapshot, now)` takes what `store.RecorderStore.snapshot()`
read and returns what the desk shows. A snapshot of None means the
database could not be read: that is UNKNOWN, never OK and never DOWN —
the recorder may be fine and the desk merely cut off from it.
"""

from datetime import timedelta

#: The recorder runs every minute. A last good run older than LATE_AFTER
#: is late; older than DOWN_AFTER, the recorder is down.
LATE_AFTER = timedelta(minutes=2, seconds=30)
DOWN_AFTER = timedelta(minutes=10)
#: OKX settles, then the next minute's run fetches the history. A
#: settlement not recorded this long after it happened is missing.
SETTLEMENT_GRACE = timedelta(minutes=15)
#: Minutes in the coverage window.
WINDOW_MIN = 60
#: Below this share of minutes recorded (since recording began, within
#: the window), the instrument has gaps and reads as LATE.
MIN_COVERAGE = 0.95

OK, LATE, DOWN, UNKNOWN = 'OK', 'LATE', 'DOWN', 'UNKNOWN'
_RANK = {OK: 0, UNKNOWN: 1, LATE: 2, DOWN: 3}


def _age_status(last, now):
    if last is None:
        return DOWN, None
    age = now - last
    if age <= LATE_AFTER:
        return OK, age
    if age <= DOWN_AFTER:
        return LATE, age
    return DOWN, age


def _coverage(minutes, first_ts, now):
    """Share of the minutes we could have recorded in the last hour that
    we did. A recorder that started 5 minutes ago and has 5 rows is at
    100%, not 8%. None (not 0) when nothing was read."""
    if minutes is None or first_ts is None:
        return None
    possible = min(WINDOW_MIN, int((now - first_ts).total_seconds() // 60) + 1)
    return round(min(minutes, possible) / max(possible, 1), 3)


def _worst(*statuses):
    return max(statuses, key=lambda s: _RANK[s])


def assess(snapshot, now):
    """What the desk shows about the recorder.

    snapshot = {
      'last_ok_minute': datetime | None,   # last minute run that finished ok
      'last_minute': {'started_at', 'ok', 'errors'} | None,
      'last_backfill': {'started_at', 'ok', 'errors'} | None,
      'instruments': [{'inst_id', 'inst_type', 'coin', 'first_ts',
                       'last_ts', 'minutes_1h'}],
      'perps': [{'inst_id', 'prev_funding_time', 'last_settlement',
                 'funding_rate', 'funding_time'}],
      'backfill': {'jobs', 'done', 'pages'},
    }
    """
    if snapshot is None:
        return {'status': UNKNOWN,
                'why': 'the recorder database could not be read',
                'recorder': {'status': UNKNOWN, 'age_s': None},
                'instruments': [], 'settlements': [], 'backfill': None,
                'errors': []}

    rec_status, rec_age = _age_status(snapshot.get('last_ok_minute'), now)

    instruments = []
    for row in snapshot.get('instruments') or []:
        status, age = _age_status(row.get('last_ts'), now)
        minutes = row.get('minutes_1h')
        coverage = _coverage(minutes, row.get('first_ts'), now)
        if status == OK and coverage is not None and coverage < MIN_COVERAGE:
            status = LATE
        instruments.append({
            'inst_id': row['inst_id'],
            'inst_type': row.get('inst_type'),
            'coin': row.get('coin'),
            'status': status,
            'age_s': None if age is None else int(age.total_seconds()),
            'coverage_1h': coverage,
        })

    settlements = []
    for p in snapshot.get('perps') or []:
        due = p.get('prev_funding_time')
        have = p.get('last_settlement')
        if due is None:
            state = UNKNOWN
        elif have is not None and have >= due:
            state = OK
        elif now - due <= SETTLEMENT_GRACE:
            state = OK          # just settled; the next run fetches it
        else:
            state = DOWN      # OKX settled it and we do not have it
        settlements.append({
            'inst_id': p['inst_id'], 'coin': p.get('coin'), 'status': state,
            'last_settlement': have, 'due': due,
            'funding_rate': p.get('funding_rate'),
            'funding_time': p.get('funding_time'),
        })

    errors = []
    last = snapshot.get('last_minute')
    if last and last.get('errors'):
        errors = list(last['errors'])

    overall = _worst(rec_status,
                     *(i['status'] for i in instruments),
                     *(s['status'] for s in settlements if s['status'] != UNKNOWN))
    why = {
        OK: 'recording every minute',
        LATE: 'the recorder is running late',
        DOWN: 'the recorder has stopped, or data is missing',
        UNKNOWN: 'some data could not be read',
    }[overall]
    if rec_status == DOWN and snapshot.get('last_ok_minute') is None:
        why = 'the recorder has never completed a run'

    return {
        'status': overall,
        'why': why,
        'recorder': {'status': rec_status,
                     'age_s': None if rec_age is None
                     else int(rec_age.total_seconds())},
        'instruments': instruments,
        'settlements': settlements,
        'backfill': snapshot.get('backfill'),
        'errors': errors,
    }


def next_settlement(perps, now):
    """The soonest funding time OKX has announced, read from the data —
    never a hard-coded 00/08/16 — or None when nothing was read."""
    times = [p['funding_time'] for p in perps or []
             if p.get('funding_time') is not None and p['funding_time'] > now]
    return min(times) if times else None
