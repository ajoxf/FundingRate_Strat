"""End-to-end check against OKX DEMO trading. Refuses to run on LIVE.

    python tools/okx_demo_check.py

Uses the carry sub-account key in .env (OKX_DEMO_MODE=true). Places the
smallest carry OKX accepts (~0.0003 BTC, about $20), through the same
executor the Algo uses, and takes it off again. Prints each step in
OKX's own words and exits non-zero if any step fails.
"""

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from carrydesk.broker import CarryBroker          # noqa: E402
from carrydesk.carrybook import Book              # noqa: E402
from carrydesk.carryexec import ExecConfig, Executor  # noqa: E402
from carrydesk.config import ConfigError, demo_mode, load_env, okx_client  # noqa: E402

SPOT, PERP, COIN, QTY = 'BTC-USDT', 'BTC-USDT-SWAP', 'BTC', 0.0003


def step(name, ok, detail=''):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{(' - ' + detail) if detail else ''}")
    if not ok:
        sys.exit(1)


def main():
    load_env()
    try:
        if not demo_mode(os.environ):
            sys.exit('Refusing: OKX_DEMO_MODE=false is LIVE. This check runs on demo only.')
        client = okx_client(os.environ)
    except ConfigError as e:
        sys.exit(str(e))
    if client is None:
        sys.exit('No OKX key in .env (OKX_API_KEY, OKX_SECRET_KEY, OKX_PASSPHRASE).')
    broker = CarryBroker(client)
    off = broker.clock_offset()
    step('OKX answers and this clock is close to OKX', off is not None and abs(off) < 15,
         f'offset {off:+.2f} s' if off is not None else 'no answer')
    probs = broker.account_problems()
    step('account readable', probs is not None)
    step('account mode fits carry', probs == [], '; '.join(probs or []) or
         f"acctLv {broker.account()['acct_lv']}, posMode {broker.pos_mode}")
    fees = (broker.fees('SPOT'), broker.fees('SWAP'))
    step('fee tier read', None not in fees,
         f'spot {fees[0][0] * 1e4:.1f}/{fees[0][1] * 1e4:.1f} bp, '
         f'perp {fees[1][0] * 1e4:.1f}/{fees[1][1] * 1e4:.1f} bp (maker/taker)')
    swept = broker.sweep()
    step('startup sweep (ours only)', swept is not None, f'cancelled {len(swept[0])}')

    book = Book()
    alerts = []
    ex = Executor(broker, book, ExecConfig(slices=1, slice_timeout_sec=60),
                  alert=lambda k, t: alerts.append(f'{k}: {t}'))
    ex.start_enter(COIN, SPOT, PERP, QTY)
    deadline = time.time() + 90
    while ex.busy(COIN) and time.time() < deadline:
        ex.step()
        time.sleep(1)
    w = ex.works[COIN]
    if w.state == 'working':
        # Nobody hit our bid on demo in time: finish the slice at market to
        # test the hedge path (this check only, never the Algo).
        print('note  the resting spot buy did not fill in 90 s; crossing to finish the check')
        ex.start_exit(COIN, SPOT, PERP, urgent=True)
        ex.step()
        step('resting buy cancelled cleanly', not ex.busy(COIN), '; '.join(alerts))
        ex.works.clear()
        ex.start_enter(COIN, SPOT, PERP, QTY)
        b = broker.book(SPOT)
        w = ex.works[COIN]
        w.order = broker.place(SPOT, 'buy', QTY, 'limit', price=b['ask'],
                               cl_ord_id=broker.new_id('e'))
        w.order.update(size=QTY, px=b['ask'])
        w.slice_no = 1
        for _ in range(10):
            ex.step()
            time.sleep(1)
    step('entry hedged', abs(ex.gap(COIN, PERP) or 0) < 1e-9 and book.contracts(COIN) > 0,
         f'spot {book.spot(COIN):.8f} BTC, perp {book.contracts(COIN):g} contracts')
    pos = broker.positions()
    step('OKX shows the short', pos is not None and -pos.get(PERP, {}).get('pos', 0) >= book.contracts(COIN) - 1e-9)

    ex.start_exit(COIN, SPOT, PERP, urgent=True)
    for _ in range(5):
        ex.step()
        if not ex.busy(COIN):
            break
        time.sleep(1)
    step('both legs closed at market', book.contracts(COIN) == 0,
         f'spot left {book.spot(COIN):.8f} (below the minimum is dust)')
    fills = broker.fills()
    step('fills read from OKX with their own fees', bool(fills),
         ', '.join(f"{f['instId']} {f['side']} fee {f['fee']} {f['feeCcy']}" for f in (fills or [])[:4]))
    print('\nAll steps passed on DEMO.' + (('\nAlerts: ' + ' | '.join(alerts)) if alerts else ''))


if __name__ == '__main__':
    main()
