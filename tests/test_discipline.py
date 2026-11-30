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
    got = hashlib.sha256((PKG / 'static' / 'ladder.css').read_bytes()).hexdigest()
    assert got == NEXUS_LADDER_CSS


ORDER_PATHS = re.compile(r'/api/v5/(trade|asset/transfer|asset/withdrawal|account/set-)')


def _sources():
    yield from PKG.rglob('*.py')
    yield from PKG.rglob('*.js')
    yield from FUNC.rglob('*.ts')


def test_nothing_in_phase_1_can_reach_an_order_or_move_money():
    """Phase 1 records and shows. No module names a trade, transfer,
    withdrawal or account-setting endpoint."""
    hits = [f'{p.relative_to(ROOT)}: {m.group(0)}'
            for p in _sources() for m in ORDER_PATHS.finditer(p.read_text())]
    assert hits == []


def test_the_control_the_order_pattern_would_catch_one():
    assert ORDER_PATHS.search("fetch(OKX + '/api/v5/trade/order')")
    assert ORDER_PATHS.search('/api/v5/asset/transfer')
    assert not ORDER_PATHS.search('/api/v5/market/books')


def test_the_web_app_has_no_route_that_writes():
    tree = ast.parse((PKG / 'webapp.py').read_text())
    methods = [d.func.attr for node in ast.walk(tree)
               if isinstance(node, ast.FunctionDef)
               for d in node.decorator_list
               if isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute)]
    assert methods and set(methods) == {'get'}


def _tracked():
    out = subprocess.run(['git', 'ls-files'], cwd=ROOT, capture_output=True,
                         text=True, check=True).stdout.split()
    return out


def test_no_env_file_is_ever_tracked():
    assert '.env' not in _tracked()
    ignored = (ROOT / '.gitignore').read_text().splitlines()
    assert '.env' in ignored


def test_env_example_holds_placeholders_only():
    for line in (ROOT / '.env.example').read_text().splitlines():
        if line.strip() and not line.startswith('#') and '=' in line:
            key, value = line.split('=', 1)
            assert key == 'CARRY_PORT' or value == '', f'{key} has a value'


SECRET_SHAPES = re.compile(
    r'(postgres(ql)?://[^\s:@/]+:[^\s@<]+@)'      # a connection string with a password
    r'|(sb_secret_[A-Za-z0-9]+)'                   # a Supabase secret key
    r'|(eyJ[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{20,})')  # a JWT


def test_no_credential_is_written_into_code_or_config():
    files = [p for p in ROOT.rglob('*')
             if p.is_file() and '.git' not in p.parts and p.suffix in
             {'.py', '.js', '.ts', '.sql', '.md', '.json', '.html', '.example', '.txt'}
             and 'tests' not in p.parts]
    hits = [str(p.relative_to(ROOT)) for p in files if SECRET_SHAPES.search(p.read_text())]
    assert hits == []


def test_the_secret_pattern_catches_a_password_in_a_url():
    assert SECRET_SHAPES.search('postgresql://carry_reader:hunter2@host:5432/db')
    assert not SECRET_SHAPES.search('postgresql://carry_reader.<ref>:<password>@<host>')
