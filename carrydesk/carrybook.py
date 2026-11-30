"""What this desk holds, persisted on every change and recovered at start.

An empty book at startup would make every live position look like an
orphan. So the book is written before it is trusted: every fill is a
ledger row (SQLite, WAL), and the holding is the sum of the ledger.

It knows only what THIS desk bought and shorted. Coin on the account
that the desk did not buy is never sold by it.
"""

import sqlite3
import threading
import time

SCHEMA = """
create table if not exists ledger (
  id integer primary key autoincrement,
  ts real not null,
  coin text not null,
  spot real not null,          -- coin bought (+) or sold (-)
  contracts real not null,     -- perp contracts shorted (+) or bought back (-)
  note text not null
);
create table if not exists kv (
  k text primary key,
  v text not null
);
create table if not exists events (
  id integer primary key autoincrement,
  ts real not null,
  kind text not null,
  text text not null
);
"""


class Book:
    def __init__(self, path=':memory:', clock=time.time):
        self.path = path
        self.clock = clock
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        if path != ':memory:':
            self._db.execute('pragma journal_mode=wal')
        self._db.executescript(SCHEMA)
        self._held = {}
        self.recover()

    def recover(self):
        """Rebuild the holding from the ledger. Called at start."""
        with self._lock:
            rows = self._db.execute(
                'select coin, sum(spot), sum(contracts) from ledger group by coin').fetchall()
            self._held = {c: [s or 0.0, k or 0.0] for c, s, k in rows}
        return self.holdings()

    def add(self, coin, spot, contracts, note):
        with self._lock:
            self._db.execute('insert into ledger (ts, coin, spot, contracts, note) '
                             'values (?, ?, ?, ?, ?)',
                             (self.clock(), coin, float(spot), float(contracts), note))
            h = self._held.setdefault(coin, [0.0, 0.0])
            h[0] += spot
            h[1] += contracts
            # Float dust from many fills is not a holding.
            h[0] = 0.0 if abs(h[0]) < 1e-12 else h[0]
            h[1] = 0.0 if abs(h[1]) < 1e-9 else h[1]

    def spot(self, coin):
        return self._held.get(coin, [0.0, 0.0])[0]

    def contracts(self, coin):
        return self._held.get(coin, [0.0, 0.0])[1]

    def holdings(self):
        return {c: {'spot': s, 'contracts': k} for c, (s, k) in self._held.items()
                if s or k}

    def get(self, key, default=None):
        row = self._db.execute('select v from kv where k = ?', (key,)).fetchone()
        return row[0] if row else default

    def put(self, key, value):
        with self._lock:
            self._db.execute('insert into kv (k, v) values (?, ?) on conflict(k) '
                             'do update set v = excluded.v', (key, str(value)))

    def event(self, kind, text):
        with self._lock:
            self._db.execute('insert into events (ts, kind, text) values (?, ?, ?)',
                             (self.clock(), kind, text))

    def events(self, limit=50):
        return [{'ts': t, 'kind': k, 'text': x} for t, k, x in self._db.execute(
            'select ts, kind, text from events order by id desc limit ?', (limit,))]

    def ledger(self, coin=None):
        q = 'select ts, coin, spot, contracts, note from ledger'
        args = ()
        if coin:
            q += ' where coin = ?'
            args = (coin,)
        return [dict(zip(('ts', 'coin', 'spot', 'contracts', 'note'), r))
                for r in self._db.execute(q + ' order by id', args)]
