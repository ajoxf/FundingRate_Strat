"""The rules that are easy to lose: the theme, the no-order rule in this
phase, and credentials only in .env."""

import ast
import hashlib
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / 'carrydesk'
FUNC = ROOT / 'supabase' / 'functions'

#: sha256 of Nexus's okxtrader/static/ladder.css, which is Mirror MT5
#: Trader's byte for byte. The carry desk looks like Nexus: new styles go
#: in carry.css, never in here.
NEXUS_LADDER_CSS = '92b30a1beaac45c4ddc136c042e6dc7fe7eba0e396b6eed827e46dce79f549d9'


def test_the_ladder_and_window_theme_is_nexus_byte_for_byte():
    # Git on Windows may check text out with CRLF line endings: that is not
    # a style change, so line endings are compared as LF. Every other byte
    # must match. (.gitattributes also asks git to leave CSS untouched.)
    raw = (PKG / 'static' / 'ladder.css').read_bytes().replace(b'\r\n', b'\n')
    got = hashlib.sha256(raw).hexdigest()
    assert got == NEXUS_LADDER_CSS


ORDER_PATHS = re.compile(r'/api/v5/(trade|asset/transfer|asset/withdrawal|account/set-)')


def _sources():
    yield from PKG.rglob('*.py')
    yield from PKG.rglob('*.js')
    yield from FUNC.rglob('*.ts')


#: Only these name an order endpoint: the broker (the one module that
#: imports okx_api) and the simulator that answers it in tests.
ORDER_ENDPOINT_FILES = {'carrydesk/broker.py', 'carrydesk/carry_sim.py'}
MONEY_PATHS = re.compile(r'/api/v5/(asset/transfer|asset/withdrawal|account/set-)')


def test_only_the_broker_names_an_order_endpoint_and_nothing_moves_money():
    hits = [f'{p.relative_to(ROOT)}: {m.group(0)}'
            for p in _sources() for m in ORDER_PATHS.finditer(p.read_text(encoding='utf-8'))
            if p.relative_to(ROOT).as_posix() not in ORDER_ENDPOINT_FILES]
    assert hits == []
    money = [p.relative_to(ROOT).as_posix() for p in _sources() if MONEY_PATHS.search(p.read_text(encoding='utf-8'))]
    assert money == [], 'no transfer, withdrawal or account-setting call, ever'


ORDER_VERBS = {'place', 'amend', 'cancel', 'sweep'}
#: carryexec sends; the coordinator may only SWEEP our pendings at start
#: and shutdown (a rule of the desk); the broker defines the verbs.
MAY_CALL = {'carrydesk/carryexec.py': ORDER_VERBS,
            'carrydesk/coordinator.py': {'sweep'},
            'carrydesk/broker.py': ORDER_VERBS}


def _verb_calls(path):
    tree = ast.parse(path.read_text(encoding='utf-8'))
    return {n.func.attr for n in ast.walk(tree)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
            and n.func.attr in ORDER_VERBS}


def test_only_the_executor_places_amends_or_cancels_an_order():
    bad = {}
    for p in PKG.rglob('*.py'):
        rel = p.relative_to(ROOT).as_posix()
        extra = _verb_calls(p) - MAY_CALL.get(rel, set())
        if extra:
            bad[rel] = sorted(extra)
    assert bad == {}


def test_the_deciding_modules_cannot_even_import_the_broker():
    for name in ('judge.py', 'backtest.py', 'perf.py', 'fundingmodel.py'):
        tree = ast.parse((PKG / name).read_text(encoding='utf-8'))
        imported = {a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)
                    for a in n.names} | {n.module for n in ast.walk(tree)
                                         if isinstance(n, ast.ImportFrom) and n.module}
        assert not imported & {'broker', 'okx_api', 'carryexec', 'OKXClient', 'CarryBroker'}, name


def test_the_verb_check_would_catch_a_stray_order(tmp_path):
    f = tmp_path / 'x.py'
    f.write_text('def f(b):\n    b.place("BTC-USDT", "buy", 1, "market")\n')
    assert _verb_calls(f) == {'place'}


def test_the_control_the_order_pattern_would_catch_one():
    assert ORDER_PATHS.search("fetch(OKX + '/api/v5/trade/order')")
    assert ORDER_PATHS.search('/api/v5/asset/transfer')
    assert not ORDER_PATHS.search('/api/v5/market/books')


def test_the_web_app_writes_only_the_desks_own_commands():
    tree = ast.parse((PKG / 'webapp.py').read_text(encoding='utf-8'))
    posts = sorted(d.args[0].value for node in ast.walk(tree)
                   if isinstance(node, ast.FunctionDef)
                   for d in node.decorator_list
                   if isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute)
                   and d.func.attr == 'post')
    assert posts == ['/api/desk-settings', '/api/enter', '/api/exit', '/api/kill', '/api/mode', '/api/risk/reset',
                     '/api/settings/<section>', '/api/settings/<section>/test', '/api/trend']
    assert 'okx_api' not in (PKG / 'webapp.py').read_text(encoding='utf-8')


def _tracked():
    out = subprocess.run(['git', 'ls-files'], cwd=ROOT, capture_output=True,
                         text=True, check=True).stdout.split()
    return out


def test_no_env_file_is_ever_tracked():
    assert '.env' not in _tracked()
    ignored = (ROOT / '.gitignore').read_text(encoding='utf-8').splitlines()
    assert '.env' in ignored


def test_env_example_holds_placeholders_only():
    for line in (ROOT / '.env.example').read_text(encoding='utf-8').splitlines():
        if line.strip() and not line.startswith('#') and '=' in line:
            key, value = line.split('=', 1)
            assert key in ('CARRY_PORT', 'OKX_DEMO_MODE', 'PAPER_START') or value == '', \
                f'{key} has a value'


SECRET_SHAPES = re.compile(
    r'(postgres(ql)?://[^\s:@/]+:[^\s@<]+@)'      # a connection string with a password
    r'|(sb_secret_[A-Za-z0-9]+)'                   # a Supabase secret key
    r'|(eyJ[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{20,})')  # a JWT


def test_no_credential_is_written_into_code_or_config():
    files = [p for p in ROOT.rglob('*')
             if p.is_file() and '.git' not in p.parts and p.suffix in
             {'.py', '.js', '.ts', '.sql', '.md', '.json', '.html', '.example', '.txt'}
             and 'tests' not in p.parts]
    hits = [p.relative_to(ROOT).as_posix() for p in files if SECRET_SHAPES.search(p.read_text(encoding='utf-8'))]
    assert hits == []


def test_the_secret_pattern_catches_a_password_in_a_url():
    assert SECRET_SHAPES.search('postgresql://carry_reader:hunter2@host:5432/db')
    assert not SECRET_SHAPES.search('postgresql://carry_reader.<ref>:<password>@<host>')


def test_telegram_sends_only_to_allowed_ids_and_never_logs_its_token(monkeypatch, caplog):
    from carrydesk import telegram
    sent = []
    monkeypatch.setattr(telegram, '_post', lambda token, chat, text: sent.append((chat, text)))
    monkeypatch.setattr(telegram.threading, 'Thread',
                        lambda target, args, daemon: type('T', (), {'start': lambda self: target(*args)})())
    assert telegram.alert_sink({'TELEGRAM_BOT_TOKEN': 'x'}) is None        # no allowed ids: no bot
    sink = telegram.alert_sink({'TELEGRAM_BOT_TOKEN': 'secret123', 'TELEGRAM_ALLOWED_USERS': '42, abc'})
    sink('entry', 'BTC: buying')
    sink('startup sweep', 'quiet')                                        # not loud: stays on the desk
    assert sent == [('42', 'Nexus Carry · entry\nBTC: buying')]
    src = (PKG / 'telegram.py').read_text(encoding='utf-8')
    assert 'log.warning(\'telegram send failed: %s\', type(e).__name__)' in src
    assert 'secret123' not in caplog.text


def test_the_launcher_runs_the_safety_tests_before_starting_and_stops_on_failure():
    bat = (ROOT / 'START-TRADING.bat').read_text(encoding='utf-8')
    tests_at = bat.index('-m pytest tests')
    start_at = bat.index('start.py', tests_at)
    assert 'exit /b 1' in bat[tests_at:start_at], 'a failing suite must stop the start'
    assert bat.isascii(), 'plain ASCII: the console code page mangles anything else'
    assert '\r\n' in (ROOT / 'START-TRADING.bat').read_bytes().decode()


def test_the_desk_sits_clear_of_nexus_port():
    from carrydesk.webapp import DEFAULT_PORT
    assert DEFAULT_PORT == '8050' and DEFAULT_PORT != '8000'


def test_every_package_the_desk_imports_is_in_requirements():
    """The desk once shipped without `requests` in requirements.txt: the
    tests (which use the simulated OKX) passed, and the first run against
    real OKX failed on every request."""
    import sys
    stdlib = set(sys.stdlib_module_names)
    names = {'dotenv': 'python-dotenv', 'psycopg': 'psycopg', 'flask': 'flask',
             'requests': 'requests', 'werkzeug': 'flask', 'playwright': 'playwright'}
    req = (ROOT / 'requirements.txt').read_text(encoding='utf-8').lower()
    missing = set()
    for p in PKG.rglob('*.py'):
        for n in ast.walk(ast.parse(p.read_text(encoding='utf-8'))):
            mods = ([a.name for a in n.names] if isinstance(n, ast.Import)
                    else [n.module] if isinstance(n, ast.ImportFrom) and n.module and not n.level else [])
            for m in mods:
                top = m.split('.')[0]
                if top in stdlib or top == 'carrydesk':
                    continue
                if names.get(top, top) not in req:
                    missing.add(top)
    assert missing == set(), f'imported but not in requirements.txt: {sorted(missing)}'


def test_a_missing_requests_package_reads_as_unknown_not_a_crash(monkeypatch):
    import builtins
    from carrydesk.broker import CarryBroker
    from carrydesk.okx_api import OKXClient
    real_import = builtins.__import__

    def no_requests(name, *a, **k):
        if name == 'requests':
            raise ImportError('No module named requests')
        return real_import(name, *a, **k)
    monkeypatch.setattr(builtins, '__import__', no_requests)
    b = CarryBroker(OKXClient())
    assert b.book('BTC-USDT') is None                      # unknown, not an exception
    assert b.meta('BTC-USDT-SWAP') is None
