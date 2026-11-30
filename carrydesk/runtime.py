"""The running desk, rebuilt when the trader saves settings.

Saving on the Exchanges window rewrites .env and calls reload(): the old
engine is stopped (our working orders swept; positions stay on OKX,
hedged), and a new one is built from the saved settings with every coin
OFF. Saving is refused while any coin or the trend sleeve is LIVE.
"""

import logging
import os
import threading
import time
from datetime import datetime, timezone

from .config import ROOT, ConfigError, okx_client

log = logging.getLogger(__name__)


class Runtime:
    def __init__(self, env=None, client_factory=okx_client, book_dir=None, alert=None,
                 clock=time.time):
        self.env = env if env is not None else os.environ
        self.client_factory = client_factory
        self.book_dir = book_dir or (ROOT / 'data')
        self.alert = alert
        self.clock = clock
        self.lock = threading.RLock()
        self.desk = None
        self.store = None
        self.paper = None
        self.problem = None
        self._thread = None
        self._stop = threading.Event()

    def build(self):
        from .broker import CarryBroker
        from .carrybook import Book
        from .coordinator import Coordinator
        from .store import RecorderStore
        from .telegram import alert_sink
        with self.lock:
            if self.desk is not None:
                self.desk.stop()
            self.desk, self.problem = None, None
            url = self.env.get('RECORDER_DATABASE_URL', '')
            if url:                                       # a direct connection, if one is saved
                self.store = RecorderStore(url)
                self.paper = _paper_cache(url, self._paper_start())
            else:                                         # otherwise the API: nothing to set up
                from .config import RECORDER_API_KEY, RECORDER_API_URL
                from .store import RestRecorderStore
                self.store = RestRecorderStore(self.env.get('RECORDER_API_URL') or RECORDER_API_URL,
                                               self.env.get('RECORDER_API_KEY') or RECORDER_API_KEY)
                self.paper = _paper_cache(self.store, self._paper_start())
            try:
                carry = self.client_factory(self.env, 'OKX')
                trend = self.client_factory(self.env, 'OKX_TREND')
            except ConfigError as e:
                self.problem = str(e)
                return
            if carry is None:
                self.problem = 'no OKX key saved: open Exchanges and add the carry sub-account'
                return
            os.makedirs(self.book_dir, exist_ok=True)
            from . import desksettings
            cfg = desksettings.configs()
            self.desk = Coordinator(
                carry_cfg=cfg['carry'], risk_cfg=cfg['risk'], exec_cfg=cfg['exec'],
                trend_cfg=cfg['trend'], rehedge=cfg['rehedge'],
                broker=CarryBroker(carry), book=Book(str(self.book_dir / 'carry_book.db')),
                trend_broker=CarryBroker(trend, prefix='ct') if trend else None,
                trend_book=Book(str(self.book_dir / 'trend_book.db')) if trend else None,
                alert=self.alert or alert_sink(self.env), clock=self.clock)
            self.desk.start()

    def anything_live(self):
        d = self.desk
        return bool(d) and ('LIVE' in d.modes.values() or d.trend_mode == 'LIVE')

    def reload(self):
        """Rebuild from the saved settings. Refused while anything is LIVE."""
        with self.lock:
            if self.anything_live():
                return False, 'turn every coin and the trend sleeve OFF before changing settings'
            self.build()
            return True, self.problem or 'saved; the desk restarted with every coin OFF'

    def run_loop(self, every=1.0):
        def loop():
            while not self._stop.is_set():
                d = self.desk
                if d is not None:
                    try:
                        d.tick()
                    except Exception:  # noqa: BLE001 - the loop must never die
                        log.exception('desk loop')
                time.sleep(every)
        self._thread = threading.Thread(target=loop, daemon=True, name='desk')
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self.desk is not None:
            self.desk.stop()

    def _paper_start(self):
        start = self.env.get('PAPER_START') or '2026-11-30'
        return int(datetime.strptime(start, '%Y-%m-%d').replace(tzinfo=timezone.utc).timestamp() * 1000)


def _paper_cache(url, start_ms, ttl=600):
    from .webapp import _paper_cache as cache
    return cache(url, start_ms, ttl)
