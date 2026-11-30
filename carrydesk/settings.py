"""Settings the trader enters on the Exchanges window, kept in `.env`.

The trader never opens `.env`: the screen writes it, one key at a time,
through a temporary file and an atomic replace (a truncated `.env` is
every password gone). Secrets are never sent back to the screen - only
whether each one is saved, and the last four characters of an API key.

Only the names in FIELDS can be written. Nothing else in `.env` is
touched.
"""

import os
import re
from pathlib import Path

from .config import ROOT

ENV_PATH = ROOT / '.env'

#: section -> {field: (env name, secret?)}
FIELDS = {
    'carry': {'api_key': ('OKX_API_KEY', True), 'secret': ('OKX_SECRET_KEY', True),
              'passphrase': ('OKX_PASSPHRASE', True), 'demo': ('OKX_DEMO_MODE', False)},
    'trend': {'api_key': ('OKX_TREND_API_KEY', True), 'secret': ('OKX_TREND_SECRET_KEY', True),
              'passphrase': ('OKX_TREND_PASSPHRASE', True)},
    'recorder': {'url': ('RECORDER_DATABASE_URL', True)},
    'telegram': {'token': ('TELEGRAM_BOT_TOKEN', True), 'users': ('TELEGRAM_ALLOWED_USERS', False)},
    'paper': {'start': ('PAPER_START', False)},
}

_SAFE_VALUE = re.compile(r'^[^\r\n]*$')


def _quote(value):
    """One .env line value: quoted when it has spaces, # or quotes."""
    v = str(value)
    if v and any(c in v for c in ' #"\'='):
        return '"' + v.replace('\\', '\\\\').replace('"', '\\"') + '"'
    return v


def write_env_value(key, value, path=None):
    """Set one key in .env, leaving every other line alone."""
    path = Path(path or ENV_PATH)
    if not _SAFE_VALUE.match(str(value)):
        raise ValueError(f'{key}: a value cannot contain a line break')
    lines = path.read_text(encoding='utf-8').splitlines() if path.exists() else []
    out, replaced = [], False
    for line in lines:
        if line.split('=', 1)[0].strip() == key:
            if not replaced:
                out.append(f'{key}={_quote(value)}')
                replaced = True
            continue
        out.append(line)
    if not replaced:
        out.append(f'{key}={_quote(value)}')
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text('\n'.join(out) + '\n', encoding='utf-8')
    os.replace(tmp, path)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    os.environ[key] = str(value)


def save(section, values, path=None):
    """Write the fields of one section the trader filled in. A secret
    left blank on the form keeps what is saved (the screen never has it
    to send back). Returns the env names written."""
    if section not in FIELDS:
        raise ValueError(f'unknown settings section {section}')
    written = []
    for field, (env, secret) in FIELDS[section].items():
        if field not in values:
            continue
        v = values[field]
        if isinstance(v, bool):
            v = 'true' if v else 'false'
        v = '' if v is None else str(v).strip()
        if secret and v == '':
            continue                      # blank = keep the saved secret
        if field == 'demo' and v not in ('true', 'false'):
            raise ValueError("Mode must be Demo trading or LIVE")
        if field == 'start' and v and not re.match(r'^\d{4}-\d{2}-\d{2}$', v):
            raise ValueError('paper start must be a date, YYYY-MM-DD')
        write_env_value(env, v, path)
        written.append(env)
    return written


def clear(section, path=None):
    """Remove a section's saved values (e.g. drop the trend key)."""
    for _, (env, _) in FIELDS[section].items():
        write_env_value(env, '', path)


def masked(env=None):
    """What the screen may see: which secrets are saved, never their value."""
    env = env if env is not None else os.environ
    out = {}
    for section, fields in FIELDS.items():
        out[section] = {}
        for field, (name, secret) in fields.items():
            v = (env.get(name) or '').strip()
            if not secret:
                out[section][field] = v
            elif field == 'api_key' and v:
                out[section][field] = {'saved': True, 'ends': v[-4:]}
            elif field == 'url' and v:
                host = re.sub(r'^.*@', '', v).split('/')[0]
                out[section][field] = {'saved': True, 'ends': host}
            else:
                out[section][field] = {'saved': bool(v)}
    return out
