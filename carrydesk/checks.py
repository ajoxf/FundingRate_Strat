"""What the Test buttons on the Exchanges window check, each line in
OKX's own words. Each returns [{'check', 'ok', 'detail', 'level'}],
level 'fail' (cannot trade safely), 'warn' (can, but look) or 'ok'.
"""

from .okx_api import OKXError


def _line(check, ok, detail='', level=None):
    return {'check': check, 'ok': ok, 'detail': detail,
            'level': level or ('ok' if ok else 'fail')}


def check_okx(client, demo, role='carry'):
    """A key, on the environment the trader chose (demo or LIVE)."""
    out = []
    try:
        off = client.sync_clock()
        out.append(_line('OKX answers and this PC\'s clock is close to OKX\'s',
                         abs(off) < 15, f'{off:+.2f} s'))
    except OKXError as e:
        return [_line('OKX answers', False, str(e))]
    try:
        cfg = client.request('GET', '/api/v5/account/config')[0]
    except OKXError as e:
        why = str(e)
        if e.code == '50101':
            why += (' - this key was made for the ' + ('LIVE site; choose Mode = LIVE'
                    if demo else 'demo site; choose Mode = Demo trading'))
        elif e.code in ('50111', '50113', '50105'):
            why += ' - check the API key, secret and passphrase were pasted whole'
        elif e.code == '50110':
            why += " - this PC's IP address is not on the key's whitelist"
        return out + [_line('The key is accepted', False, why)]
    out.append(_line('The key is accepted', True,
                     f"{'demo trading' if demo else 'LIVE'} · account {cfg.get('uid', '')}"))
    perm = str(cfg.get('perm', ''))
    granted = {p.strip().lower() for p in perm.split(',') if p.strip()}
    out.append(_line('The key may trade', 'trade' in granted, perm or 'permissions not reported'))
    # Read + Trade is all the desk needs. Anything that can move, borrow or
    # withdraw money is a risk if the key ever leaks: make a new key without it.
    risky = sorted(g for g in granted if any(w in g for w in ('withdraw', 'transfer', 'loan', 'borrow')))
    other = sorted(granted - {'read_only', 'read', 'trade'} - set(risky))
    out.append(_line('The key may NOT withdraw, transfer or borrow', not risky,
                     f"{', '.join(risky)} is ON: delete this key and make one with Read + Trade only"
                     if risky else 'only read and trade'))
    if other:
        out.append(_line('Permissions the desk does not use', False,
                         f"{', '.join(other)}: not needed; Read + Trade is enough", level='warn'))
    lv = str(cfg.get('acctLv'))
    if role == 'carry':
        out.append(_line('Account mode lets spot back the short', lv in ('3', '4'),
                         {'1': 'Spot mode: switch to Multi-currency margin',
                          '2': 'Spot and futures mode: switch to Multi-currency margin',
                          '3': 'Multi-currency margin', '4': 'Portfolio margin'}.get(lv, lv)))
    else:
        out.append(_line('Account mode can trade perps', lv in ('2', '3', '4'), f'acctLv {lv}'))
    pos = cfg.get('posMode')
    out.append(_line('Position mode', pos == 'net_mode',
                     'net (recommended)' if pos == 'net_mode'
                     else f'{pos}: works, but net mode is recommended', level='ok' if pos == 'net_mode' else 'warn'))
    auto = cfg.get('autoLoan') in (True, 'true')
    out.append(_line('Auto-borrow is off', not auto,
                     'autoLoan is ON: turn it off so a shortfall can never borrow'
                     if auto else 'nothing is ever borrowed'))
    try:
        fee = client.request('GET', '/api/v5/account/trade-fee', {'instType': 'SPOT'})[0]
        sw = client.request('GET', '/api/v5/account/trade-fee',
                            {'instType': 'SWAP', 'instFamily': 'BTC-USDT'})[0]
        out.append(_line('Fee tier', True,
                         f"{fee.get('level', '')}: spot {-float(fee['maker']) * 1e4:.1f}/"
                         f"{-float(fee['taker']) * 1e4:.1f} bp, perp {-float(sw['maker']) * 1e4:.1f}/"
                         f"{-float(sw['taker']) * 1e4:.1f} bp (maker/taker)"))
    except (OKXError, KeyError, IndexError, ValueError) as e:
        out.append(_line('Fee tier', False, str(e), level='warn'))
    try:
        bal = client.request('GET', '/api/v5/account/balance')[0]
        out.append(_line('Equity', True, f"${float(bal['totalEq']):,.2f}"))
    except (OKXError, KeyError, IndexError, ValueError) as e:
        out.append(_line('Equity', False, str(e), level='warn'))
    return out


def check_recorder(url):
    from datetime import datetime, timezone
    from . import health
    from .store import RecorderStore, RestRecorderStore
    if url:
        snap = RecorderStore(url).snapshot()
        how = 'connected directly, read-only'
    else:
        from .config import RECORDER_API_KEY, RECORDER_API_URL
        snap = RestRecorderStore(RECORDER_API_URL, RECORDER_API_KEY).snapshot()
        how = 'connected through the Supabase API (nothing to set up)'
    if snap is None:
        return [_line('The recorder database answers', False,
                      'could not connect: check the connection string and the password' if url else
                      'the Supabase API did not answer: check this PC can reach supabase.co')]
    h = health.assess(snap, datetime.now(timezone.utc))
    return [_line('The recorder database answers', True, how),
            _line('Recording every minute', h['recorder']['status'] == 'OK',
                  f"{h['recorder']['status']}: last good run {h['recorder']['age_s']} s ago",
                  level='ok' if h['recorder']['status'] == 'OK' else 'warn')]


def check_telegram(token, users):
    import json
    import urllib.request
    chats = [c.strip() for c in (users or '').split(',') if c.strip().lstrip('-').isdigit()]
    if not token or not chats:
        return [_line('Telegram', False, 'enter the bot token and at least one numeric chat id')]
    out = []
    for chat in chats:
        req = urllib.request.Request(
            f'https://api.telegram.org/bot{token}/sendMessage',
            data=json.dumps({'chat_id': chat, 'text': 'Funding-rate desk: test message'}).encode(),
            headers={'Content-Type': 'application/json'})
        try:
            urllib.request.urlopen(req, timeout=10).read()
            out.append(_line(f'Message to {chat}', True, 'sent'))
        except Exception as e:  # noqa: BLE001 - never echo the URL (it carries the token)
            out.append(_line(f'Message to {chat}', False, type(e).__name__))
    return out
