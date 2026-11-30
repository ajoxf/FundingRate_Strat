"""The desk in a real Chromium. Skips cleanly where no browser exists."""

import glob
import os
import threading
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

playwright_api = pytest.importorskip('playwright.sync_api')

from carrydesk.webapp import create_app  # noqa: E402


class Store:
    snap = None

    def snapshot(self):
        return self.snap


def _chromium():
    root = os.environ.get('PLAYWRIGHT_BROWSERS_PATH', '/opt/pw-browsers')
    found = sorted(glob.glob(f'{root}/chromium-*/chrome-linux*/chrome'))
    return found[0] if found else None


@pytest.fixture(scope='module')
def desk():
    store = Store()
    app = create_app(store)
    from werkzeug.serving import make_server
    httpd = make_server('127.0.0.1', 0, app, threaded=True)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    with playwright_api.sync_playwright() as pw:
        try:
            browser = pw.chromium.launch(executable_path=_chromium())
        except Exception as e:  # noqa: BLE001
            pytest.skip(f'chromium unavailable: {e}')
        page = browser.new_page(viewport={'width': 1400, 'height': 900})
        page.errors = []
        page.on('pageerror', lambda e: page.errors.append(str(e)))
        page.url_base = f'http://127.0.0.1:{httpd.server_port}'
        yield page, store
        browser.close()
    httpd.shutdown()


def load(page):
    page.goto(page.url_base)
    page.wait_for_selector('.carry-recorder .grid table')


def test_an_unreadable_recorder_is_loud_and_unknown(desk):
    page, store = desk
    store.snap = None
    load(page)
    assert page.errors == []
    assert 'UNKNOWN' in page.inner_text('#link-badge')
    banner = page.locator('#recorder-banner')
    assert banner.is_visible() and 'UNKNOWN' in banner.inner_text()


def test_a_healthy_recorder_is_quiet_and_unmeasured_renders_as_a_dash(desk):
    page, store = desk
    now = datetime.now(timezone.utc)
    store.snap = {
        'last_ok_minute': now - timedelta(seconds=10), 'last_minute': None,
        'last_backfill': None,
        'instruments': [{'inst_id': 'BTC-USDT', 'inst_type': 'SPOT', 'coin': 'BTC',
                         'first_ts': now - timedelta(hours=2),
                         'last_ts': now - timedelta(seconds=10), 'minutes_1h': 60}],
        'perps': [{'inst_id': 'BTC-USDT-SWAP', 'coin': 'BTC', 'traded': True,
                   'funding_rate': Decimal('0.00005'), 'avg_rate_90d': None,
                   'n_90d': 0, 'funding_time': now + timedelta(hours=3),
                   'prev_funding_time': now - timedelta(hours=5),
                   'last_settlement': now - timedelta(hours=5),
                   'basis_mid': None, 'basis_entry': None, 'mark': None, 'idx': None}],
        'backfill': {'jobs': 60, 'done': 60, 'pages': 9000},
    }
    load(page)
    page.wait_for_function("() => document.querySelector('#link-badge').textContent.includes('OK')")
    assert page.errors == []
    assert not page.locator('#recorder-banner').is_visible()
    row = page.locator('.carry-market tr[data-coin="BTC"] td')
    cells = row.all_inner_texts()
    assert cells[1] == '0.0050%'           # funding now
    assert cells[3] == '—'                 # 90-day average not measured: a dash, not 0
    assert cells[8] == '—'                 # basis not measured
    assert 'OKX funding' in page.inner_text('#mkt-strip')


def test_closing_a_window_and_tidy_brings_it_back(desk):
    page, store = desk
    load(page)
    page.click('.carry-recorder .winbtn.close')
    assert not page.locator('.carry-recorder').is_visible()
    page.click('#tidy')
    assert page.locator('.carry-recorder').is_visible()
