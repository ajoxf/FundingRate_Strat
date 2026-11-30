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
