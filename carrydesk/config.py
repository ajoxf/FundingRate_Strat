"""Settings from `.env`. Credentials live there and nowhere else."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_env(path=None):
    """Load `.env` next to the project root, if python-dotenv is present."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return False
    return load_dotenv(path or ROOT / '.env', override=False)


class ConfigError(Exception):
    """A setting the desk will not guess at. The message names the fix."""


def demo_mode(env):
    """OKX_DEMO_MODE must say exactly 'true' or 'false'. A demo key on the
    live host (or the reverse) is refused by OKX with 50101; an ambiguous
    setting is refused here first."""
    raw = (env.get('OKX_DEMO_MODE') or '').strip().lower()
    if raw not in ('true', 'false'):
        raise ConfigError("OKX_DEMO_MODE must be 'true' (demo trading) or 'false' (LIVE) "
                          f'in .env; it is {raw or "missing"}')
    return raw == 'true'


def okx_client(env, prefix='OKX'):
    """An OKXClient for one sub-account, or None when its key is not set.
    prefix 'OKX' = the carry sub-account; 'OKX_TREND' = the trend one."""
    from .okx_api import OKXClient
    key, secret, phrase = (env.get(f'{prefix}_API_KEY'), env.get(f'{prefix}_SECRET_KEY'),
                           env.get(f'{prefix}_PASSPHRASE'))
    if not (key and secret and phrase):
        return None
    return OKXClient(key, secret, phrase, demo=demo_mode(env))
