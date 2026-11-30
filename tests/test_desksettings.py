"""The Settings window: every setting the desk trades by, with the
approved values as defaults and anything unapproved OFF."""

import pytest

from carrydesk import desksettings as ds
from carrydesk.carryexec import ExecConfig
from carrydesk.judge import CarryConfig, TrendConfig
from carrydesk.risk import RiskConfig


@pytest.fixture(autouse=True)
def tmp_settings(tmp_path, monkeypatch):
    monkeypatch.setattr(ds, 'PATH', tmp_path / 'desk_settings.json')


def test_the_defaults_are_exactly_what_was_approved():
    c = ds.configs()
    assert c['carry'] == CarryConfig()
    assert c['trend'] == TrendConfig(lookback_days=28, size=0.15)
    assert c['risk'] == RiskConfig()
    assert c['exec'] == ExecConfig()
    assert c['rehedge'] is False
    assert c['risk'].margin_alert is None and c['risk'].margin_reduce is None   # unapproved: OFF


def test_saved_values_become_the_desks_configs():
    ds.save({'trend_size': 10, 'margin_alert': 300, 'margin_reduce': 150, 'band': 25, 'rehedge': 1})
    c = ds.configs()
    assert c['trend'].size == pytest.approx(0.10)
    assert c['risk'].margin_alert == pytest.approx(3.0) and c['risk'].margin_reduce == pytest.approx(1.5)
    assert c['carry'].band == pytest.approx(0.25)
    assert c['rehedge'] is True


def test_out_of_range_values_are_refused_in_words():
    with pytest.raises(ValueError, match='Account drawdown limit: between'):
        ds.save({'max_drawdown': 50})
    with pytest.raises(ValueError, match='at most 95%'):
        ds.save({'weight_btc': 60, 'weight_eth': 50})
    with pytest.raises(ValueError, match='a number'):
        ds.save({'slices': 'two'})
    assert ds.load() == ds.defaults()                       # nothing half-saved


def test_settings_cannot_change_while_live(tmp_path, monkeypatch):
    import os
    from carrydesk import settings
    from carrydesk.carry_sim import SimOKX
    from carrydesk.okx_api import OKXClient
    from carrydesk.runtime import Runtime
    from carrydesk.webapp import create_app
    monkeypatch.setattr(settings, 'ENV_PATH', tmp_path / '.env')
    sim = SimOKX(usdt=50_000)
    rt = Runtime(env={'OKX_API_KEY': 'k', 'OKX_SECRET_KEY': 's', 'OKX_PASSPHRASE': 'p',
                      'OKX_DEMO_MODE': 'true'}, book_dir=tmp_path / 'data',
                 client_factory=lambda env, prefix='OKX': OKXClient('k', 's', 'p', transport=sim)
                 if env.get(f'{prefix}_API_KEY') else None)
    rt.build()
    c = create_app(runtime=rt).test_client()
    rt.desk.tick()
    rt.desk.set_mode('BTC', 'LIVE', 'LIVE BTC')
    r = c.post('/api/desk-settings', json={'trend_size': 10})
    assert r.status_code == 409
    rt.desk.set_mode('BTC', 'OFF')                           # control
    r = c.post('/api/desk-settings', json={'trend_size': 10})
    assert r.status_code == 200
    assert rt.desk.trend_cfg.size == pytest.approx(0.10)      # the rebuilt desk uses it
