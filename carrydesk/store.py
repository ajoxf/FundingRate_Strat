"""Read access to the recorder database (Supabase Postgres).

Read-only, through the `carry_reader` login whose connection string lives
in `.env` as RECORDER_DATABASE_URL and nowhere else. Every read returns
None when the database cannot be read: unknown, never "empty".
"""

import logging

log = logging.getLogger(__name__)

SNAPSHOT_SQL = {
    'last_ok_minute': """
        select max(finished_at) from recorder.run
        where kind = 'minute' and ok""",
    'last_minute': """
        select started_at, ok, errors from recorder.run
        where kind = 'minute' and finished_at is not null
        order by started_at desc limit 1""",
    'last_backfill': """
        select started_at, ok, errors from recorder.run
        where kind = 'backfill' and finished_at is not null
        order by started_at desc limit 1""",
    'instruments': """
        select i.inst_id, i.inst_type, i.coin, b.first_ts, b.last_ts, b.minutes_1h
        from (select spot_id as inst_id, 'SPOT' as inst_type, traded, coin
                from recorder.universe where active
              union all
              select swap_id, 'SWAP', traded, coin
                from recorder.universe where active) i
        left join lateral (
          select min(ts) as first_ts, max(ts) as last_ts,
                 count(*) filter (where ts > now() - interval '60 minutes')
                   as minutes_1h
          from recorder.book where inst_id = i.inst_id
            and ts > now() - interval '1 day') b on true
        order by not i.traded, i.coin, i.inst_type""",
    'perps': """
        select u.swap_id as inst_id, u.coin, u.traded,
               p.prev_funding_time, p.funding_rate, p.funding_time,
               p.mark, p.idx, f.last_settlement, f.avg_rate_90d, f.n_90d,
               bs.basis_mid, bs.basis_entry
        from recorder.universe u
        left join lateral (
          select * from recorder.perp where inst_id = u.swap_id
          order by ts desc limit 1) p on true
        left join lateral (
          select max(funding_time) as last_settlement,
                 avg(funding_rate) filter
                   (where funding_time > now() - interval '90 days') as avg_rate_90d,
                 count(*) filter
                   (where funding_time > now() - interval '90 days') as n_90d
          from recorder.funding where inst_id = u.swap_id) f on true
        left join lateral (
          select basis_mid, basis_entry from recorder.basis
          where coin = u.coin order by ts desc limit 1) bs on true
        where u.active
        order by not u.traded, u.coin""",
    'backfill': """
        select count(*) as jobs, count(*) filter (where done) as done,
               coalesce(sum(pages), 0) as pages from recorder.backfill""",
}

ONE_ROW = {'last_ok_minute', 'last_minute', 'last_backfill', 'backfill'}


class RecorderStore:
    def __init__(self, url, connect=None):
        self.url = url
        self._connect = connect

    def _conn(self):
        if self._connect is not None:
            return self._connect()
        import psycopg
        return psycopg.connect(self.url, connect_timeout=5)

    def snapshot(self):
        """Everything health.assess needs, or None when unreadable."""
        if not self.url and self._connect is None:
            return None
        try:
            with self._conn() as conn, conn.cursor() as cur:
                out = {}
                for key, sql in SNAPSHOT_SQL.items():
                    cur.execute(sql)
                    cols = [d[0] for d in cur.description]
                    rows = [dict(zip(cols, r)) for r in cur.fetchall()]
                    if key == 'last_ok_minute':
                        out[key] = rows[0]['max'] if rows else None
                    elif key in ONE_ROW:
                        out[key] = rows[0] if rows else None
                    else:
                        out[key] = rows
                return out
        except Exception as e:  # noqa: BLE001 - reported, and read as unknown
            log.warning('recorder database unreadable: %s', e)
            return None


def _when(v):
    """ISO-8601 from PostgREST to an aware datetime; None stays None."""
    from datetime import datetime
    if not v:
        return None
    return datetime.fromisoformat(str(v).replace('Z', '+00:00'))


class RestRecorderStore:
    """The recorder through Supabase's web API (the publishable key), so the
    desk needs no database password. Same snapshot() as RecorderStore;
    None when unreadable."""

    def __init__(self, base_url, key, post=None):
        self.base = base_url.rstrip('/')
        self.key = key
        self.url = self.base            # "connected" for the screen
        self._post = post

    def rpc(self, name, body=None, timeout=20):
        if self._post is not None:
            return self._post(name, body or {})
        import requests
        r = requests.post(f'{self.base}/rest/v1/rpc/{name}', json=body or {}, timeout=timeout,
                          headers={'apikey': self.key, 'Content-Type': 'application/json'})
        r.raise_for_status()
        return r.json()

    def snapshot(self):
        try:
            s = self.rpc('carry_snapshot')
        except Exception as e:  # noqa: BLE001 - unreadable reads as unknown
            log.warning('recorder API unreadable: %s', e)
            return None
        s['last_ok_minute'] = _when(s.get('last_ok_minute'))
        for k in ('last_minute', 'last_backfill'):
            if s.get(k):
                s[k]['started_at'] = _when(s[k].get('started_at'))
        for i in s.get('instruments') or []:
            i['first_ts'], i['last_ts'] = _when(i.get('first_ts')), _when(i.get('last_ts'))
        for p in s.get('perps') or []:
            for k in ('prev_funding_time', 'funding_time', 'last_settlement'):
                p[k] = _when(p.get(k))
        return s
