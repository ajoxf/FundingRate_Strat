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
def browser():
    with playwright_api.sync_playwright() as pw:
        try:
            b = pw.chromium.launch(executable_path=_chromium())
        except Exception as e:  # noqa: BLE001
            pytest.skip(f'chromium unavailable: {e}')
        yield b
        b.close()


@pytest.fixture(scope='module')
def desk(browser):
    store = Store()
    app = create_app(store)
    from werkzeug.serving import make_server
    httpd = make_server('127.0.0.1', 0, app, threaded=True)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    page = browser.new_page(viewport={'width': 1400, 'height': 900})
    page.errors = []
    page.on('pageerror', lambda e: page.errors.append(str(e)))
    page.url_base = f'http://127.0.0.1:{httpd.server_port}'
    yield page, store
    page.close()
    httpd.shutdown()


def load(page):
    page.goto(page.url_base)
    page.wait_for_selector('.carry-recorder .grid table', state='attached')
    page.wait_for_timeout(300)
    if page.locator('.carry-exchanges').is_visible():   # opens by itself with no key
        page.click('.carry-exchanges .winbtn.close')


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
    page.click('#tabs [data-tab="market"]')            # hidden by default; open it
    row = page.locator('.carry-market tr[data-coin="BTC"] td')
    cells = row.all_inner_texts()
    assert cells[1] == '0.0050%'           # funding now
    assert cells[3] == '—'                 # 90-day average not measured: a dash, not 0
    assert cells[8] == '—'                 # basis not measured
    assert 'OKX funding' in page.inner_text('#mkt-strip')


def test_closing_a_window_and_tidy_brings_it_back(desk):
    page, store = desk
    load(page)
    page.click('.carry-algo-BTC .winbtn.close')
    assert not page.locator('.carry-algo-BTC').is_visible()
    page.click('#tidy')
    assert page.locator('.carry-algo-BTC').is_visible()


def test_without_a_key_the_algo_windows_say_so_and_offer_no_live(desk):
    page, store = desk
    load(page)
    page.wait_for_function("() => document.querySelector('.carry-algo-BTC .hint')")
    assert 'no OKX key' in page.inner_text('.carry-algo-BTC')
    assert 'NO KEY' in page.inner_text('#mode-badge')


@pytest.fixture(scope='module')
def live_desk(browser):
    from carrydesk.broker import CarryBroker
    from carrydesk.carrybook import Book
    from carrydesk.carry_sim import SimOKX
    from carrydesk.coordinator import Coordinator
    from carrydesk.okx_api import OKXClient
    from werkzeug.serving import make_server
    sim = SimOKX(usdt=50_000)
    co = Coordinator(CarryBroker(OKXClient(transport=sim)), Book(), clock=lambda: sim.now_ms / 1000)
    co.start()
    co.tick()
    httpd = make_server('127.0.0.1', 0, create_app(Store(), desk=co), threaded=True)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    page = browser.new_page(viewport={'width': 1400, 'height': 900})
    page.url_base = f'http://127.0.0.1:{httpd.server_port}'
    yield page, co
    page.close()
    httpd.shutdown()


def test_live_needs_the_typed_words_on_the_screen_too(live_desk):
    page, co = live_desk
    load(page)
    page.wait_for_selector('.carry-algo-BTC .seg [data-mode=LIVE]')
    page.click('.carry-algo-BTC .seg [data-mode=LIVE]')
    page.fill('.confirm-box input', 'live')                     # not the words
    page.click('.confirm-box [data-a=yes]')
    page.wait_for_selector('.toast.bad')
    assert 'type LIVE BTC' in page.inner_text('.toast.bad')
    assert co.modes['BTC'] == 'OFF'
    page.click('.carry-algo-BTC .seg [data-mode=LIVE]')         # control: the right words
    page.fill('.confirm-box input', 'LIVE BTC')
    page.click('.confirm-box [data-a=yes]')
    page.wait_for_function("() => document.querySelector('#mode-badge').textContent.includes('BTC')")
    assert co.modes['BTC'] == 'LIVE'
    assert page.locator('.carry-algo-BTC [data-act=enter]').count() == 0   # no manual entry while LIVE
    page.click('#taskbar [data-act=kill]')
    page.wait_for_function("() => !document.querySelector('#mode-badge').textContent.includes('BTC')")
    assert co.modes['BTC'] == 'OFF'


def test_keys_are_entered_on_the_exchanges_window_not_in_a_file(browser, tmp_path, monkeypatch):
    import os
    from carrydesk import settings
    from carrydesk.carry_sim import SimOKX
    from carrydesk.okx_api import OKXClient
    from carrydesk.runtime import Runtime
    from werkzeug.serving import make_server
    env_path = tmp_path / '.env'
    env_path.write_text('')
    monkeypatch.setattr(settings, 'ENV_PATH', env_path)
    names = [n for sec in settings.FIELDS.values() for n, _ in sec.values()]
    for n in names:
        monkeypatch.delenv(n, raising=False)
    sim = SimOKX(usdt=50_000)
    rt = Runtime(env=os.environ, book_dir=tmp_path / 'data',
                 client_factory=lambda env, prefix='OKX': (
                     OKXClient('k', 's', 'p', transport=sim) if env.get(f'{prefix}_API_KEY') else None))
    rt.build()
    httpd = make_server('127.0.0.1', 0, create_app(runtime=rt), threaded=True)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    page = browser.new_page(viewport={'width': 1400, 'height': 900})
    try:
        page.goto(f'http://127.0.0.1:{httpd.server_port}')
        # No key yet: Exchanges opens by itself, NOT READY.
        page.wait_for_selector('.carry-exchanges [data-section=carry] input[data-f=api_key]')
        assert 'NOT READY' in page.inner_text('.carry-exchanges')
        sec = '.carry-exchanges [data-section=carry] '
        page.fill(sec + 'input[data-f=api_key]', 'key-abcd')
        page.fill(sec + 'input[data-f=secret]', 'secret-xyz')
        page.fill(sec + 'input[data-f=passphrase]', 'phrase')
        page.click(sec + '[data-x=test]')
        page.wait_for_selector(sec + '.xresult table')
        assert 'FAIL' not in page.inner_text(sec + '.xresult')
        page.click(sec + '[data-x=save]')
        page.wait_for_function("() => document.querySelector('.carry-exchanges').innerText.includes('READY') "
                               "&& !document.querySelector('.carry-exchanges').innerText.includes('NOT READY')")
        assert 'OKX_API_KEY=key-abcd' in env_path.read_text(encoding='utf-8')
        # The secret is never shown back, only that it is saved.
        assert 'secret-xyz' not in page.content()
        assert 'ends abcd' in page.get_attribute(sec + 'input[data-f=api_key]', 'placeholder')
        page.wait_for_function("() => document.querySelector('#mode-badge').textContent.includes('no coin LIVE')")
    finally:
        page.close()
        httpd.shutdown()
        for n in names:
            os.environ.pop(n, None)


def test_the_save_and_test_buttons_line_up_in_every_section(desk):
    page, store = desk
    load(page)
    page.evaluate('() => window.CarryDesk.openExchanges()')
    page.wait_for_selector('.carry-exchanges [data-section=paper] [data-x=save]')
    xs = page.eval_on_selector_all('.carry-exchanges [data-x=save]',
                                   'b => b.map(e => Math.round(e.getBoundingClientRect().right))')
    ts = page.eval_on_selector_all('.carry-exchanges [data-x=test]',
                                   'b => b.map(e => Math.round(e.getBoundingClientRect().left))')
    assert len(xs) == 5 and len(set(xs)) == 1, xs
    assert len(ts) == 4 and len(set(ts)) == 1, ts
    page.click('.carry-exchanges .winbtn.close')


def test_full_screen_never_covers_the_kill_button(desk):
    page, store = desk
    load(page)
    page.evaluate('() => window.CarryDesk.openExchanges()')
    page.wait_for_selector('.carry-exchanges.maximized')
    win = page.eval_on_selector('.carry-exchanges', 'e => e.getBoundingClientRect().bottom')
    bar = page.eval_on_selector('#taskbar', 'e => e.getBoundingClientRect().top')
    assert win <= bar
    assert page.locator('#taskbar [data-act=kill]').is_visible()
    page.click('#zoom-in')
    assert page.inner_text('#zoom-level') == '115%'
    page.click('#zoom-out')
    page.click('.carry-exchanges .winbtn.close')


def test_windows_stack_below_the_one_above_as_it_grows(live_desk):
    page, co = live_desk
    load(page)
    page.wait_for_selector('.carry-algo-BTC .decide, .carry-algo-BTC .algo-head')
    page.wait_for_timeout(2500)
    for upper, lower in (('algo-BTC', 'trend'), ('risk', 'paper')):
        bottom = page.eval_on_selector(f'.carry-{upper}', 'e => e.offsetTop + e.offsetHeight')
        top = page.eval_on_selector(f'.carry-{lower}', 'e => e.offsetTop')
        assert top >= bottom, (upper, lower, bottom, top)


def test_the_badge_is_one_word(live_desk):
    page, co = live_desk
    load(page)
    page.click('.carry-algo-ETH .seg [data-mode=SIGNALS]')
    page.wait_for_timeout(300)
    co.tick()                                  # this test desk has no running loop: one step
    page.wait_for_function("() => document.querySelector('.carry-algo-ETH .verdict').textContent === 'PREVIEW'")
    badge = page.inner_text('.carry-algo-ETH .verdict')
    assert badge in ('OFF', 'PREVIEW', 'ENTERING', 'EXITING', 'HOLDING', 'BLOCKED', 'WAITING') and ' ' not in badge
    page.click('.carry-algo-ETH .seg [data-mode=OFF]')


def test_exchanges_never_stays_blank_when_the_desk_fails(desk):
    page, store = desk
    load(page)
    page.route('**/api/settings', lambda route: route.fulfill(status=500, body='boom'))
    page.evaluate('() => window.CarryDesk.openExchanges()')
    page.wait_for_selector('.carry-exchanges [data-retry]')
    assert 'HTTP 500' in page.inner_text('.carry-exchanges')
    page.unroute('**/api/settings')
    page.click('.carry-exchanges [data-retry]')                 # control: retry fills it
    page.wait_for_selector('.carry-exchanges [data-section=carry]')
    page.click('.carry-exchanges .winbtn.close')
