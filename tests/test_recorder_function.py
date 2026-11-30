"""The Supabase recorder's own tests (Deno), run by the one suite."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

FUNC = Path(__file__).resolve().parent.parent / 'supabase' / 'functions' / 'carry-recorder'


def _deno():
    return os.environ.get('DENO') or shutil.which('deno')


@pytest.mark.skipif(not _deno(), reason='deno not installed (set DENO=/path/to/deno)')
def test_the_recorder_parsing_suite_passes():
    run = subprocess.run([_deno(), 'test', '--allow-read', 'okx_test.ts'],
                         cwd=FUNC, capture_output=True, text=True, timeout=300)
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
