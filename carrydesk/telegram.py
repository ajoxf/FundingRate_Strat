"""Telegram alerts: entries, exits, funding, margin warnings, the kill
switch. Outbound only for now; a Telegram remote desk (commands) would go
through the web app's own routes, as on the stat-arb desk.

The bot token lives in .env and is never logged: no URL carrying it is
ever written anywhere.
"""

import json
import logging
import threading
import urllib.request

log = logging.getLogger(__name__)

#: What reaches the phone. Everything else stays on the desk's own log.
LOUD = {'entry', 'reduce', 'LIVE on', 'LIVE off', 'KILL', 'frozen', 'margin',
        'lost hedge', 'naked leg unwound', 'hedge refused', 'close refused',
        'spot missing', 'order refused', 'funding'}


def alert_sink(env):
    """A callable (kind, text) that sends LOUD alerts to every allowed
    chat, or None when no bot is configured."""
    token = (env.get('TELEGRAM_BOT_TOKEN') or '').strip()
    chats = [c.strip() for c in (env.get('TELEGRAM_ALLOWED_USERS') or '').split(',')
             if c.strip().lstrip('-').isdigit()]
    if not token or not chats:
        return None

    def send(kind, text):
        if kind not in LOUD:
            return
        body = f'Nexus Carry · {kind}\n{text}'
        for chat in chats:
            threading.Thread(target=_post, args=(token, chat, body), daemon=True).start()
    return send


def _post(token, chat, text):
    req = urllib.request.Request(
        f'https://api.telegram.org/bot{token}/sendMessage',
        data=json.dumps({'chat_id': chat, 'text': text}).encode(),
        headers={'Content-Type': 'application/json'})
    try:
        urllib.request.urlopen(req, timeout=10).read()
    except Exception as e:  # noqa: BLE001
        # The exception text can carry the URL; log only its type.
        log.warning('telegram send failed: %s', type(e).__name__)
