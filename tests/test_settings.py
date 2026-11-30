"""The Exchanges window: the trader sets everything without opening .env."""

import pytest

from carrydesk import settings
from carrydesk.carry_sim import SimOKX
from carrydesk.config import demo_mode
from carrydesk.okx_api import OKXClient, OKXError
from carrydesk.runtime import Runtime
from carrydesk.webapp import create_app


@pytest.fixture
def env_file(tmp_path, monkeypatch):
    path = tmp_path / '.env'
    path.write_text('# keep me\nCARRY_PORT=8050\n')
    monkeypatch.setattr(settings, 'ENV_PATH', path)
    import os
    names = [n for sec in settings.FIELDS.values() for n, _ in sec.values()]
    saved = {n: os.environ.get(n) for n in names}
    for name in names:
        monkeypatch.delenv(name, raising=False)
    yield path
    for n, v in saved.items():                 # saving writes os.environ too: undo it
        if v is None:
            os.environ.pop(n, None)
        else:
            os.environ[n] = v


def sim_factory(sim):
    def make(env, prefix='OKX'):
        if not env.get(f'{prefix}_API_KEY'):
            return None
        demo_mode(env)                       # same refusal as the real one
        return OKXClient(env[f'{prefix}_API_KEY'], env[f'{prefix}_SECRET_KEY'],
                         env[f'{prefix}_PASSPHRASE'], transport=sim)
    return make


@pytest.fixture
def app(env_file, tmp_path):
    import os
    sim = SimOKX(usdt=50_000)
    rt = Runtime(env=os.environ, client_factory=sim_factory(sim), book_dir=tmp_path / 'data')
    rt.build()
    return sim, rt, create_app(runtime=rt).test_client()


def test_save_writes_env_and_leaves_other_lines_alone(env_file):
    settings.save('carry', {'api_key': 'abcd1234', 'secret': 's3cret', 'passphrase': 'p w#d',
                            'demo': 'true'})
    text = env_file.read_text(encoding='utf-8')
    assert '# keep me' in text and 'CARRY_PORT=8050' in text
    assert 'OKX_API_KEY=abcd1234' in text and 'OKX_PASSPHRASE="p w#d"' in text
    from dotenv import dotenv_values
    assert dotenv_values(env_file)['OKX_PASSPHRASE'] == 'p w#d'


def test_the_screen_never_gets_a_secret_back(env_file):
    settings.save('carry', {'api_key': 'abcd1234', 'secret': 's3cret', 'passphrase': 'pw', 'demo': 'false'})
    m = settings.masked()
    assert m['carry']['api_key'] == {'saved': True, 'ends': '1234'}
    assert m['carry']['secret'] == {'saved': True}
    assert 's3cret' not in str(m) and 'pw' not in str(m['carry']['passphrase'])
    assert m['carry']['demo'] == 'false'


def test_a_blank_secret_keeps_the_saved_one(env_file):
    settings.save('carry', {'api_key': 'abcd1234', 'secret': 's3cret', 'passphrase': 'pw', 'demo': 'true'})
    settings.save('carry', {'api_key': '', 'secret': '', 'passphrase': '', 'demo': 'false'})
    text = env_file.read_text(encoding='utf-8')
    assert 'OKX_SECRET_KEY=s3cret' in text and 'OKX_DEMO_MODE=false' in text


def test_a_value_with_a_line_break_is_refused(env_file):
    with pytest.raises(ValueError):
        settings.save('carry', {'api_key': 'abc\nOKX_DEMO_MODE=false'})


def test_saving_keys_on_the_screen_connects_the_desk(app):
    sim, rt, c = app
    assert c.get('/api/desk').get_json()['connected'] is False
    r = c.post('/api/settings/carry', json={'api_key': 'k123', 'secret': 's', 'passphrase': 'p',
                                            'demo': 'true'})
    assert r.status_code == 200, r.get_json()
    d = c.get('/api/desk').get_json()
    assert d['connected'] is True and d['modes'] == {'BTC': 'OFF', 'ETH': 'OFF'}


def test_settings_cannot_change_while_a_coin_is_live(app):
    sim, rt, c = app
    c.post('/api/settings/carry', json={'api_key': 'k', 'secret': 's', 'passphrase': 'p', 'demo': 'true'})
    rt.desk.tick()
    assert rt.desk.set_mode('BTC', 'LIVE', 'LIVE BTC')[0]
    r = c.post('/api/settings/carry', json={'demo': 'false'})
    assert r.status_code == 409 and 'OFF' in r.get_json()['message']
    rt.desk.set_mode('BTC', 'OFF')                               # control
    assert c.post('/api/settings/carry', json={'demo': 'true'}).status_code == 200


def lines(r):
    return {l['check']: l for l in r.get_json()['lines']}


def test_the_test_button_passes_a_good_key(app):
    sim, rt, c = app
    got = lines(c.post('/api/settings/carry/test', json={'api_key': 'k', 'secret': 's',
                                                         'passphrase': 'p', 'demo': 'true'}))
    assert all(l['level'] != 'fail' for l in got.values()), got
    assert 'Multi-currency' in got['Account mode lets spot back the short']['detail']


def test_the_test_button_names_a_withdraw_key_and_the_wrong_mode(app):
    sim, rt, c = app
    sim.perm = 'read_only,trade,withdraw'
    sim.acct_lv = '2'
    got = lines(c.post('/api/settings/carry/test', json={'api_key': 'k', 'secret': 's',
                                                         'passphrase': 'p', 'demo': 'true'}))
    assert got['The key may NOT withdraw, transfer or borrow']['level'] == 'fail'
    assert got['Account mode lets spot back the short']['level'] == 'fail'


def test_a_demo_key_on_live_is_explained(app, monkeypatch):
    sim, rt, c = app
    real = sim.__call__

    def refuse(method, path, params, body):
        if path == '/api/v5/account/config':
            return {'code': '50101', 'msg': 'APIKey does not match current environment.', 'data': []}
        return real(method, path, params, body)
    rt.client_factory = lambda env, prefix='OKX': (
        OKXClient('k', 's', 'p', transport=refuse) if env.get(f'{prefix}_API_KEY') else None)
    got = lines(c.post('/api/settings/carry/test', json={'api_key': 'k', 'secret': 's',
                                                         'passphrase': 'p', 'demo': 'false'}))
    detail = got['The key is accepted']['detail']
    assert '50101' in detail and 'Demo trading' in detail


def test_an_ambiguous_mode_is_refused_in_words(app):
    sim, rt, c = app
    r = c.post('/api/settings/carry', json={'demo': 'maybe'})
    assert r.status_code == 400 and 'Demo trading or LIVE' in r.get_json()['message']


def test_a_key_with_transfer_or_loan_fails_and_earn_is_flagged(app):
    sim, rt, c = app
    sim.perm = 'read_only,trade,transfer,loan,earn'
    got = lines(c.post('/api/settings/carry/test', json={'api_key': 'k', 'secret': 's',
                                                         'passphrase': 'p', 'demo': 'true'}))
    bad = got['The key may NOT withdraw, transfer or borrow']
    assert bad['level'] == 'fail' and 'transfer' in bad['detail'] and 'loan' in bad['detail']
    assert got['Permissions the desk does not use']['level'] == 'warn'
    sim.perm = 'read_only,trade'                                   # control
    got = lines(c.post('/api/settings/carry/test', json={'api_key': 'k', 'secret': 's',
                                                         'passphrase': 'p', 'demo': 'true'}))
    assert got['The key may NOT withdraw, transfer or borrow']['level'] == 'ok'
    assert 'Permissions the desk does not use' not in got
