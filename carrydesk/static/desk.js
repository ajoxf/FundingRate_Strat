/* Nexus Carry desk — Phase 1: the recorder and the market it records.
 * Windows, titlebars and the taskbar are Nexus's, drawn from ladder.css.
 * Nothing here sends an order: there is no order route to send one to. */
(function () {
  'use strict';

  var POLL_MS = 5000;
  var state = { data: null, readAt: null, failed: null };

  function el(id) { return document.getElementById(id); }

  function esc(s) {
    return String(s).replace(/[&<>"']/g, function (c) {
      return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c];
    });
  }

  // Unmeasured is not zero: null renders as a dash, never as 0.
  function dash(v) { return v === null || v === undefined; }
  function pct(v, digits) { return dash(v) ? '—' : (v * 100).toFixed(digits === undefined ? 2 : digits) + '%'; }
  function bp(v, digits) { return dash(v) ? '—' : (v * 1e4).toFixed(digits === undefined ? 2 : digits); }
  function num(v, digits) {
    if (dash(v)) return '—';
    return Number(v).toLocaleString('en-US', { minimumFractionDigits: digits, maximumFractionDigits: digits });
  }
  function px(v) {
    if (dash(v)) return '—';
    var a = Math.abs(v);
    return num(v, a >= 1000 ? 1 : a >= 1 ? 3 : 6);
  }
  function age(seconds) {
    if (dash(seconds)) return '—';
    if (seconds < 90) return seconds + 's';
    if (seconds < 5400) return Math.round(seconds / 60) + 'm';
    return (seconds / 3600).toFixed(1) + 'h';
  }
  function until(iso, now) {
    if (!iso) return '—';
    var s = Math.max(0, (Date.parse(iso) - now) / 1000);
    var h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60);
    return h + 'h ' + m + 'm';
  }
  function hhmm(iso) { return iso ? iso.substr(11, 5) + ' UTC' : '—'; }

  // -- windows, Nexus's markup ------------------------------------------

  var WINDOWS = [
    { id: 'algo-BTC', title: 'Carry Algo · BTC', left: 8, top: 30, w: 460 },
    { id: 'algo-ETH', title: 'Carry Algo · ETH', left: 476, top: 30, w: 460 },
    { id: 'risk', title: 'Risk · account (carry + trend)', left: 944, top: 30, w: 448 },
    { id: 'paper', title: 'Paper book (Phase 3)', left: 944, top: 300, w: 448, below: 'risk' },
    { id: 'trend', title: 'Trend sleeve · 28-day · 0.15x', left: 8, top: 470, w: 460, below: 'algo-BTC' },
    { id: 'settings', title: 'Settings — how the desk trades', left: 60, top: 40, w: 1260, hidden: true },
    { id: 'exchanges', title: 'Exchanges — accounts, recorder, alerts', left: 60, top: 40, w: 1260, hidden: true },
    { id: 'market', title: 'Funding & basis', left: 8, top: 30, hidden: true },
    { id: 'recorder', title: 'Recorder', left: 8, top: 330, hidden: true },
  ];

  function makeWindow(spec) {
    var node = document.createElement('section');
    node.className = 'window market-grid floating algo carry-' + spec.id;
    if (spec.w) node.style.width = spec.w + 'px';
    node.dataset.panel = spec.id;
    node.style.left = spec.left + 'px';
    node.style.top = spec.top + 'px';
    node.innerHTML =
      '<div class="titlebar"><span class="swatch"></span>' +
      '<span class="title">' + esc(spec.title) + '</span>' +
      '<span class="winbtns"><button class="winbtn max" title="Full screen (double-click the title bar)">&#9633;</button>' +
      '<button class="winbtn close" title="Close">&times;</button></span></div>' +
      '<div class="grid"></div>';
    node.querySelector('.close').addEventListener('click', function () { toggle(spec.id, false); });
    node.querySelector('.max').addEventListener('click', function () { maximise(node); });
    node.querySelector('.titlebar').addEventListener('dblclick', function (e) {
      if (!e.target.closest('button')) maximise(node);
    });
    drag(node);
    el('desktop').appendChild(node);
    return node;
  }

  // Full screen: the window fills the desktop above the taskbar, on top of
  // the others; again (or double-click the title bar) puts it back.
  function maximise(node) {
    var on = !node.classList.contains('maximized');
    document.querySelectorAll('.window.maximized').forEach(function (w) { w.classList.remove('maximized'); });
    // Stop above the taskbar (KILL ALL must always be on screen).
    document.documentElement.style.setProperty('--taskbar-h', (el('taskbar').offsetHeight + 4) + 'px');
    node.classList.toggle('maximized', on);
    node.querySelector('.max').innerHTML = on ? '&#10697;' : '&#9633;';
    node.querySelector('.max').title = on ? 'Back to its size' : 'Full screen (double-click the title bar)';
  }

  // Text size for the whole desk, remembered on this PC (A- / A+).
  var ZOOMS = [1, 1.15, 1.3, 1.5, 1.75];
  function setZoom(i) {
    i = Math.max(0, Math.min(ZOOMS.length - 1, i));
    el('desktop').style.zoom = ZOOMS[i];
    el('zoom-level').textContent = Math.round(ZOOMS[i] * 100) + '%';
    try { localStorage.setItem('carry-zoom', String(i)); } catch (e) { /* private window: not kept */ }
    return i;
  }
  var zoomAt = 0;
  try { zoomAt = Number(localStorage.getItem('carry-zoom') || 0) || 0; } catch (e) { zoomAt = 0; }

  function drag(node) {
    var bar = node.querySelector('.titlebar');
    bar.addEventListener('mousedown', function (e) {
      if (e.target.closest('button') || node.classList.contains('maximized')) return;
      var x0 = e.clientX - node.offsetLeft, y0 = e.clientY - node.offsetTop;
      node.classList.add('dragging');
      function move(ev) {
        node.style.left = Math.max(0, ev.clientX - x0) + 'px';
        node.style.top = Math.max(0, ev.clientY - y0) + 'px';
      }
      function up() {
        node.classList.remove('dragging');
        node.dataset.moved = '1';          // placed by hand: no longer stacked automatically
        document.removeEventListener('mousemove', move);
        document.removeEventListener('mouseup', up);
      }
      document.addEventListener('mousemove', move);
      document.addEventListener('mouseup', up);
    });
  }

  function toggle(id, show) {
    var node = document.querySelector('[data-panel="' + id + '"]');
    var tab = document.querySelector('#tabs [data-tab="' + id + '"]');
    if (show === undefined) show = node.hidden;
    node.hidden = !show;
    tab.classList.toggle('on', show);
  }

  // A window with `below` sits 8 px under that window, as the one above
  // grows or shrinks - until the trader drags it somewhere else.
  function stack() {
    WINDOWS.forEach(function (w) {
      if (!w.below) return;
      var node = document.querySelector('[data-panel="' + w.id + '"]');
      var above = document.querySelector('[data-panel="' + w.below + '"]');
      if (!node || !above || node.dataset.moved || above.hidden || node.classList.contains('maximized')) return;
      node.style.top = (above.offsetTop + above.offsetHeight + 8) + 'px';
    });
  }

  function tidy() {
    WINDOWS.forEach(function (w) {
      var node = document.querySelector('[data-panel="' + w.id + '"]');
      node.style.left = w.left + 'px';
      node.style.top = w.top + 'px';
      delete node.dataset.moved;
      toggle(w.id, !w.hidden);
    });
  }

  function build() {
    WINDOWS.forEach(function (w) {
      makeWindow(w);
      var tab = document.createElement('button');
      tab.className = 'tab on';
      tab.dataset.tab = w.id;
      tab.innerHTML = '<span class="tab-label">' + esc(w.title) + '</span>';
      tab.addEventListener('click', function () { toggle(w.id); });
      el('tabs').appendChild(tab);
      if (w.hidden) toggle(w.id, false);
    });
    el('tidy').addEventListener('click', tidy);
    el('open-exchanges').addEventListener('click', openExchanges);
    el('open-settings').addEventListener('click', openSettings);
    zoomAt = setZoom(zoomAt);
    el('zoom-out').addEventListener('click', function () { zoomAt = setZoom(zoomAt - 1); });
    el('zoom-in').addEventListener('click', function () { zoomAt = setZoom(zoomAt + 1); });
  }

  // -- rendering ----------------------------------------------------------

  var STATUS_CLASS = { OK: 'ok', LATE: 'warn', DOWN: 'bad', UNKNOWN: 'unknown' };

  function renderMarket(d) {
    var head = '<tr><th>Coin</th><th>Funding now</th><th>Annual</th>' +
      '<th title="Average of REAL settlements over the last 90 days (OKX keeps ~3 months)">Real 90d avg</th>' +
      '<th>Annual</th><th title="Real settlements behind the average">n</th>' +
      '<th>Every</th><th>Next</th><th title="Perp mid minus spot mid, over spot mid">Basis bp</th>' +
      '<th title="Executable entry: sell the perp at its bid, buy spot at its ask">Entry bp</th>' +
      '<th>Mark</th><th>Index</th></tr>';
    var now = Date.parse(d.now);
    var body = (d.market || []).map(function (r) {
      var cls = r.traded ? 'traded' : 'watched';
      var sign = function (v) { return dash(v) ? '' : v < 0 ? ' neg' : ' pos'; };
      return '<tr class="' + cls + '" data-coin="' + esc(r.coin) + '">' +
        '<td class="contract">' + esc(r.coin) + (r.traded ? '' : ' <span class="hint">rec</span>') + '</td>' +
        '<td class="' + sign(r.funding_rate) + '">' + pct(r.funding_rate, 4) + '</td>' +
        '<td class="' + sign(r.funding_annual) + '">' + pct(r.funding_annual, 1) + '</td>' +
        '<td class="' + sign(r.avg_rate_90d) + '">' + pct(r.avg_rate_90d, 4) + '</td>' +
        '<td class="' + sign(r.avg_annual_90d) + '">' + pct(r.avg_annual_90d, 1) + '</td>' +
        '<td>' + (dash(r.settlements_90d) ? '—' : r.settlements_90d) + '</td>' +
        '<td>' + (dash(r.interval_h) ? '—' : r.interval_h + 'h') + '</td>' +
        '<td title="' + esc(r.funding_time || '') + '">' + until(r.funding_time, now) + '</td>' +
        '<td class="' + sign(r.basis_mid) + '">' + bp(r.basis_mid) + '</td>' +
        '<td class="' + sign(r.basis_entry) + '">' + bp(r.basis_entry) + '</td>' +
        '<td>' + px(r.mark) + '</td><td>' + px(r.index) + '</td></tr>';
    }).join('');
    var note = '<div class="carry-note">Funding figures here are <b>real</b> OKX settlements. ' +
      'Reconstructed (estimated) history is never shown in this window.</div>';
    document.querySelector('.carry-market .grid').innerHTML =
      '<table><thead>' + head + '</thead><tbody>' + body + '</tbody></table>' + note;
  }

  function renderRecorder(d) {
    var h = d.health;
    var rows = '';
    rows += '<tr><th>Recorder</th><td class="st ' + STATUS_CLASS[h.recorder.status] + '">' +
      h.recorder.status + '</td><td>last good run ' + age(h.recorder.age_s) + ' ago</td></tr>';
    var bf = h.backfill;
    rows += '<tr><th>Backfill</th><td class="st ' + (bf && bf.jobs && bf.done === bf.jobs ? 'ok' : 'warn') + '">' +
      (bf && bf.jobs ? bf.done + '/' + bf.jobs : '—') + '</td><td>' +
      (bf ? num(bf.pages, 0) + ' pages · funding history (~3 months) and hourly candles to Apr 2025' : 'not started') +
      '</td></tr>';
    // One row per coin: its spot book, its perp book, and its settlements.
    var coins = [], byCoin = {};
    (h.instruments || []).forEach(function (i) {
      if (!byCoin[i.coin]) { byCoin[i.coin] = {}; coins.push(i.coin); }
      byCoin[i.coin][i.inst_type] = i;
    });
    (h.settlements || []).forEach(function (s) {
      if (!byCoin[s.coin]) { byCoin[s.coin] = {}; coins.push(s.coin); }
      byCoin[s.coin].sett = s;
    });
    function cell(x) {
      return x ? '<td class="st ' + STATUS_CLASS[x.status] + '">' + x.status + '</td>'
               : '<td class="st unknown">—</td>';
    }
    function cover(x) {
      return x ? age(x.age_s) + ' · ' + pct(x.coverage_1h, 0) : '—';
    }
    var books = '<table class="carry-books"><thead><tr><th>Coin</th>' +
      '<th>Spot book</th><th title="Age of the newest book · share of the last hour recorded">Age · 1h</th>' +
      '<th>Perp book</th><th>Age · 1h</th>' +
      '<th>Settlements</th><th>Last recorded</th></tr></thead><tbody>' +
      coins.map(function (c) {
        var r = byCoin[c], s = r.sett;
        return '<tr data-coin="' + esc(c) + '"><td class="contract">' + esc(c) + '</td>' +
          cell(r.SPOT) + '<td>' + cover(r.SPOT) + '</td>' +
          cell(r.SWAP) + '<td>' + cover(r.SWAP) + '</td>' +
          cell(s) + '<td>' + (s && s.last_settlement
            ? s.last_settlement.replace('T', ' ').substr(0, 16) : '—') + '</td></tr>';
      }).join('') + '</tbody></table>';
    var errs = (h.errors || []).length
      ? '<div class="carry-errors"><b>Last run reported:</b><ul>' + h.errors.map(function (e) {
          return '<li>' + esc(e.where + ': ' + e.message) + '</li>';
        }).join('') + '</ul></div>'
      : '';
    document.querySelector('.carry-recorder .grid').innerHTML =
      '<table class="carry-summary"><tbody>' + rows + '</tbody></table>' +
      books + errs;
  }

  function renderChrome(d) {
    var h = d.health;
    var badge = el('link-badge');
    badge.className = 'link ' + STATUS_CLASS[h.status];
    badge.textContent = 'Recorder ' + h.status;
    badge.title = h.why;
    var banner = el('recorder-banner');
    var loud = h.status === 'DOWN' || h.status === 'UNKNOWN';
    banner.classList.toggle('hidden', !loud);
    if (loud) banner.textContent = 'RECORDER ' + h.status + ' — ' + h.why + '.';
    var now = Date.parse(d.now);
    el('mkt-strip').innerHTML = d.next_settlement
      ? '<span class="mkt-chip open" title="Read from OKX, not assumed"><b>OKX funding</b> ' +
        hhmm(d.next_settlement) + ' · in ' + until(d.next_settlement, now) + '</span>'
      : '<span class="mkt-chip off"><b>OKX funding</b> —</span>';
  }


  // -- the desk: Algo, risk, trend, paper --------------------------------------

  var desk = { status: null, paper: null };
  var MODE_CLASS = { OFF: 'off', SIGNALS: 'sig', LIVE: 'live' };
  var VERDICT = { enter: 'enter', resize: 'enter', hold: 'hold', exit: 'freeze', wait: 'wait' };

  function grid(id) { return document.querySelector('.carry-' + id + ' .grid'); }
  function usd(v, d) { return dash(v) ? '—' : (v < 0 ? '−$' : '$') + num(Math.abs(v), d === undefined ? 0 : d); }

  function toast(text, bad) {
    var t = document.createElement('div');
    t.className = 'toast' + (bad ? ' bad' : '');
    t.textContent = text;
    document.body.appendChild(t);
    setTimeout(function () { t.remove(); }, bad ? 9000 : 4000);
  }

  function post(path, body) {
    return fetch(path, { method: 'POST', headers: { 'Content-Type': 'application/json' },
                         body: JSON.stringify(body || {}) })
      .then(function (r) { return r.json().then(function (j) { return j; }); })
      .then(function (j) { toast(j.message, !j.ok); pollDesk(); return j; })
      .catch(function (e) { toast('the desk did not answer: ' + e.message, true); });
  }

  function confirmLive(coin) {
    var shade = document.createElement('div');
    shade.className = 'confirm-shade';
    var box = document.createElement('div');
    box.className = 'confirm-box';
    var word = coin === 'TREND' ? 'LIVE TREND' : 'LIVE ' + coin;
    box.innerHTML = '<h2>Turn ' + esc(coin === 'TREND' ? 'the trend sleeve' : 'the Carry Algo on ' + coin) + ' LIVE?</h2>' +
      '<p>While LIVE, the Algo sends orders on its own, through the same executor a click uses:</p><ul>' +
      '<li>Spot rests at the bid (maker), the perp is taken on each fill, never more than 5 s apart.</li>' +
      '<li>Closes target the position (reduce-only). No broker-side stop on any leg, ever.</li>' +
      '<li>No new manual orders on this coin while LIVE. Closes always work.</li>' +
      '<li>LIVE switches OFF on every restart.</li></ul>' +
      '<p>Type <b>' + esc(word) + '</b> to confirm:</p><input autocomplete="off">' +
      '<div class="btnrow" style="justify-content:flex-end"><span class="b grey" data-a="no">Cancel</span>' +
      '<span class="b green" data-a="yes">Turn LIVE on</span></div>';
    document.body.appendChild(shade);
    document.body.appendChild(box);
    var input = box.querySelector('input');
    input.focus();
    function close() { shade.remove(); box.remove(); }
    box.querySelector('[data-a=no]').onclick = close;
    shade.onclick = close;
    box.querySelector('[data-a=yes]').onclick = function () {
      var body = coin === 'TREND' ? { mode: 'LIVE', confirm: input.value }
                                  : { coin: coin, mode: 'LIVE', confirm: input.value };
      post(coin === 'TREND' ? '/api/trend' : '/api/mode', body);
      close();
    };
  }

  function seg(current, target) {
    return '<span class="seg" data-target="' + target + '">' + ['OFF', 'SIGNALS', 'LIVE'].map(function (m) {
      return '<span data-mode="' + m + '" class="' + (m === current ? 'on ' + MODE_CLASS[m] : '') + '">' + m + '</span>';
    }).join('') + '</span>';
  }

  // Plain English for the Algo's decision: what it is doing, whether it was
  // sent, why, and when it looks again.
  var REASONS = {
    'carry on': 'Carry is always on: hold the coin, short the same amount of perp, and collect the funding paid every 8 hours.',
    'collecting funding': 'The position is in place: nothing to do but collect the funding.',
    'not traded': 'This coin is not traded by the desk.',
    'funding not back above zero': 'The exit rule took it out; it waits until funding turns positive again.'
  };
  function plainReason(r) {
    if (REASONS[r]) return REASONS[r];
    var m = /last (\d+) settlements negative/.exec(r || '');
    if (m) return 'The last ' + m[1] + ' funding payments were negative (the exit rule you switched on).';
    m = /notional ([+-]?\d+)% from target/.exec(r || '');
    if (m) return 'The position has drifted ' + m[1] + '% from its target size (the rebalance band you switched on).';
    return esc(r || '');
  }

  function describe(st, coin, sig, mode) {
    var v = (st.values || {})[coin] || {};
    var f = (st.funding || {})[coin];
    var working = (st.orders || {})[coin];
    var held = (v.spot_usd || 0) > 1;
    var nms = f ? f.next_ms : (st.next_funding_ms || {})[coin];
    var nextAt = nms ? new Date(nms).toISOString().substr(11, 5) + ' UTC' : null;
    var out = { cls: 'wait', badge: '—', what: '', status: '', statusCls: '', why: '', next: '' };
    if (mode === 'OFF') {
      out.what = held ? '<b>Off.</b> The position is held as it is (' + usd(v.spot_usd) + ' of ' + coin +
        ', hedged); nothing new is decided or sent.' : '<b>Off.</b> Switch to SIGNALS to see what it would do, or LIVE to trade.';
      out.badge = 'OFF';
      return out;
    }
    if (!sig) { out.what = 'Reading OKX…'; return out; }
    var amount = dash(sig.equity) ? '' : usd(Math.abs(sig.target - (sig.held_frac || 0)) * sig.equity);
    var at = new Date(sig.ts * 1000).toISOString().substr(11, 5) + ' UTC';
    out.why = plainReason(sig.reason);
    out.next = nextAt ? 'at the next funding settlement, ' + nextAt : 'at the next funding settlement';
    var verb = { enter: 'buy ' + amount + ' of ' + coin + ' and short ' + amount + ' of the perp',
                 resize: (sig.target > (sig.held_frac || 0) ? 'add ' : 'reduce by ') + amount + ' on both legs',
                 exit: 'close both legs (sell the ' + coin + ', buy back the short)' }[sig.action];
    if (sig.withheld) {
      out.cls = 'freeze'; out.badge = 'BLOCKED';
      out.what = '<b>Wanted to ' + verb + ', but held back.</b>';
      out.status = esc(sig.withheld); out.statusCls = 'no';
      return out;
    }
    if (working) {
      out.cls = 'enter'; out.badge = working.kind === 'enter' ? 'ENTERING' : 'EXITING';
      out.what = '<b>' + (working.kind === 'enter' ? 'Buying ' + amount + ' of ' + coin + ' and shorting the perp'
                                                    : 'Closing both legs') + '.</b>';
      out.status = 'Sent to OKX at ' + at + ' · working: see "Order in flight" below'; out.statusCls = 'ok';
      return out;
    }
    if (mode === 'SIGNALS' && verb) {
      out.cls = 'enter'; out.badge = 'PREVIEW';
      out.what = '<b>Would ' + verb + '.</b>';
      out.status = 'Not sent: SIGNALS only shows what it would do. Switch to LIVE to trade.'; out.statusCls = 'off';
      return out;
    }
    if (held) {
      out.cls = 'hold'; out.badge = 'HOLDING';
      out.what = '<b>Holding ' + usd(v.spot_usd) + ' of ' + coin + ', hedged by a ' + usd(v.short_usd) +
        ' short.</b> Collecting funding.';
      if (sig.sent) { out.status = 'Entered: sent to OKX at ' + at + ' and filled.'; out.statusCls = 'ok'; }
      out.why = REASONS['collecting funding'];
      return out;
    }
    if (sig.action === 'wait') {
      out.badge = 'WAITING'; out.what = '<b>Staying out.</b>';
      return out;
    }
    out.cls = 'hold'; out.badge = { enter: 'ENTERING', resize: 'ENTERING', exit: 'EXITING', hold: 'HOLDING' }[sig.action] || 'WAITING';
    out.what = '<b>' + (verb ? verb.charAt(0).toUpperCase() + verb.slice(1) : 'Nothing to do') + '.</b>';
    return out;
  }

  function lastSignal(st, coin) {
    var list = (st.signals || []).filter(function (s) { return s.coin === coin && String(s.mode).indexOf('TREND') < 0; });
    return list.length ? list[list.length - 1] : null;
  }

  function renderAlgo(coin) {
    var g = grid('algo-' + coin);
    var st = desk.status;
    if (!st || !st.connected) {
      g.innerHTML = '<div class="algo-head">' + seg('OFF', coin) + '<span class="hint">' +
        esc(st ? st.why : 'reading the desk…') + '</span></div>' + paperNote(coin) +
        '<div class="btnrow"><span class="b blue" data-open="exchanges">Open Exchanges</span></div>';
      return;
    }
    var mode = st.modes[coin] || 'OFF';
    var sig = lastSignal(st, coin);
    var h = (st.holdings || {})[coin] || { spot: 0, contracts: 0 };
    var d = describe(st, coin, sig, mode);
    var html = '<div class="algo-head">' + seg(mode, coin) +
      '<span class="hint">' + ({ OFF: 'Off — nothing decided, nothing sent',
                                SIGNALS: 'Signals — shows what it would do, sends nothing',
                                LIVE: 'LIVE — the Algo trades; manual entries refused' })[mode] + '</span>' +
      '<span class="verdict ' + d.cls + '">' + esc(d.badge) + '</span></div>';
    html += '<div class="sec decide"><h4>What the Algo is doing</h4>' +
      '<div class="decide-what">' + d.what + '</div>' +
      (d.status ? '<div class="decide-status ' + d.statusCls + '">' + d.status + '</div>' : '') +
      (d.why ? '<table class="decide-tab"><tbody><tr><td class="l">Why</td><td>' + d.why + '</td></tr>' +
        (d.next ? '<tr><td class="l">Looks again</td><td>' + d.next + '</td></tr>' : '') +
        '</tbody></table>' : '') + '</div>';
    html += fundingSection(st, coin);
    var v = (st.values || {})[coin] || {};
    var hedged = !dash(v.net_pct) && Math.abs(v.net_pct) <= 0.01;
    html += '<div class="sec"><h4>Held by this desk</h4><table><tbody>' +
      '<tr><td class="l">Spot</td><td class="mini">' + num(h.spot, 6) + ' ' + coin + '</td><td class="mini"><b>' +
        usd(v.spot_usd) + '</b></td></tr>' +
      '<tr><td class="l">Perp short</td><td class="mini">' + num(h.contracts, 2) + ' contracts = ' +
        num(v.short_coin, 4) + ' ' + coin + '</td><td class="mini"><b>' + usd(v.short_usd) + '</b></td></tr>' +
      ((h.spot || h.contracts) ? '<tr title="Spot minus short: what you gain or lose if the price moves. Near zero = hedged.">' +
        '<td class="l">Net exposure</td><td class="mini">' + (v.net_coin >= 0 ? '+' : '') + num(v.net_coin, 6) + ' ' + coin +
        '</td><td class="mini ' + (hedged ? 'pos' : 'neg') + '"><b>' + money(v.net_usd) + '</b> (' + pct(v.net_pct, 1) +
        (hedged ? ' · hedged' : ' · CHECK') + ')</td></tr>' : '') +
      orderRow(st, coin) +
      '</tbody></table></div>';
    html += '<div class="btnrow">' +
      (mode === 'LIVE' ? '' : '<span class="b blue" data-act="enter">Enter (manual)…</span>') +
      '<span class="b red" data-act="exit">Close both legs</span>' +
      '<span class="b dark" data-act="exit-now">Close at market</span></div>';
    g.innerHTML = html;
  }

  function money(v, d) { return dash(v) ? '—' : (v < 0 ? '−$' : '+$') + num(Math.abs(v), d === undefined ? 2 : d); }

  function fundingSection(st, coin) {
    var f = (st.funding || {})[coin];
    if (!f) return '';
    var now = Date.now();
    var left = Math.max(0, f.next_ms - now) / 1000;
    var h = Math.floor(left / 3600), m = Math.floor((left % 3600) / 60);
    var at = new Date(f.next_ms).toISOString().substr(11, 5) + ' UTC';
    var pctDone = dash(f.elapsed_frac) ? 0 : f.elapsed_frac * 100;
    var back = dash(f.fees_back_frac) ? 0 : f.fees_back_frac * 100;
    return '<div class="sec fund"><h4>Funding — what this position earns</h4>' +
      '<div class="fund-row"><span class="fund-big ' + (f.expected_next >= 0 ? 'pos' : 'neg') + '">' +
        money(f.expected_next) + '</span><span class="hint"> expected at ' + at + ' · in ' + h + 'h ' + m + 'm</span></div>' +
      '<div class="pbar" title="This funding period: time elapsed"><i style="width:' + pctDone.toFixed(1) + '%"></i>' +
        '<span>' + pctDone.toFixed(0) + '% of this ' + (f.interval_sec ? Math.round(f.interval_sec / 3600) + 'h' : '') + ' period</span></div>' +
      '<table class="fund-tab"><tbody>' +
      '<tr><td class="l">Rate now (current period)</td><td>' + pct(f.rate, 4) + ' · ' + pct(f.annual, 1) + ' a year</td></tr>' +
      '<tr><td class="l">On a short worth</td><td>' + usd(f.notional) + '</td></tr>' +
      '<tr><td class="l">Received since entry (OKX)</td><td class="' + (f.received >= 0 ? 'pos' : 'neg') + '">' + money(f.received) +
        (dash(f.settlements) ? '' : ' · ' + f.settlements + ' settlement' + (f.settlements === 1 ? '' : 's')) + '</td></tr>' +
      '<tr><td class="l">Fees paid (OKX fills)</td><td class="neg">' + money(dash(f.fees) ? null : -f.fees) + '</td></tr>' +
      '<tr><td class="l"><b>Net so far</b></td><td class="' + (f.net >= 0 ? 'pos' : 'neg') + '"><b>' + money(f.net) + '</b></td></tr>' +
      '</tbody></table>' +
      '<div class="pbar back" title="Entry fees earned back by funding"><i style="width:' + back.toFixed(1) + '%"></i>' +
        '<span>' + (back >= 100 ? 'fees earned back' : back.toFixed(0) + '% of the fees earned back' +
          (f.days_to_fees_back ? ' · ~' + f.days_to_fees_back.toFixed(1) + ' days to go' : '')) + '</span></div>' +
      '<div class="note">Funding is paid at each settlement, not continuously: the expected payment uses OKX\u2019s ' +
        'current-period rate, which can still change until settlement.</div></div>';
  }

  function orderRow(st, coin) {
    var o = (st.orders || {})[coin];
    if (!o) return '<tr><td class="l">Order in flight</td><td colspan="2">none</td></tr>';
    var what = o.kind === 'enter' ? 'ENTERING' : o.kind === 'exit' ? (o.urgent ? 'CLOSING AT MARKET' : 'CLOSING')
             : o.kind.toUpperCase();
    return '<tr><td class="l">Order in flight</td><td class="mini" colspan="2"><b>' + what + '</b> · slice ' + o.slice + ' of ' +
      o.slices + '</td></tr>' +
      (o.resting_px ? '<tr><td class="l">Resting at OKX</td><td class="mini" colspan="2">' + o.side.toUpperCase() + ' ' +
        num(o.resting_size, 6) + ' ' + coin + ' @ ' + num(o.resting_px, 2) + ' (post-only, follows the ' +
        (o.side === 'buy' ? 'bid' : 'ask') + ')</td></tr>' : '') +
      '<tr><td class="l">Progress</td><td class="mini" colspan="2">' + num(o.done, 6) + ' of ' + num(o.target, 6) + ' ' + coin +
      ' · perp short ' + num(o.hedged_contracts, 2) + ' contracts</td></tr>';
  }

  function paperNote(coin) {
    return '<div class="note">Paper mode runs from the recorder without a key: see the Paper book window.</div>';
  }

  function renderRisk() {
    var g = grid('risk');
    var st = desk.status;
    if (!st || !st.connected) {
      g.innerHTML = '<div class="note">' + esc(st ? st.why : 'reading…') + '</div>';
      return;
    }
    var r = st.risk || {};
    var cls = { OK: 'ok', FREEZE: 'no', FLATTEN: 'no' }[r.action] || 'off';
    var rec = st.reconcile || {};
    var dd = r.drawdown, day = r.day_loss;
    function bar(v, lim) {
      var w = dash(v) ? 0 : Math.min(100, v / lim * 100);
      return '<div class="bar"><i class="' + (w > 80 ? 'r' : w > 40 ? 'w' : '') + '" style="width:' + w + '%"></i></div>';
    }
    var acc = st.account || {};
    var lossDD = dash(acc.peak) || dash(acc.equity) ? null : acc.peak - acc.equity;
    var lossDay = dash(acc.day_start) || dash(acc.equity) ? null : acc.day_start - acc.equity;
    var ddLim = acc.max_drawdown || 0.05, dayLim = acc.daily_loss || 0.01;
    var stateText = { OK: 'OK — trading normally', FREEZE: 'FROZEN — no new entries; positions held; closes work',
                      FLATTEN: 'FLATTENING — closing both legs of everything' }[r.action] || (r.action || '—');
    g.innerHTML = '<div class="sec"><table class="chk"><tbody>' +
      '<tr><td class="l">State</td><td colspan="3" class="' + cls + '">' + esc(stateText) + '</td></tr>' +
      '<tr><td class="l">Account equity (carry + trend)</td><td colspan="3">' + usd(acc.equity, 2) +
        ' · peak ' + usd(acc.peak, 2) + ' · at 00:00 UTC ' + usd(acc.day_start, 2) + '</td></tr>' +
      '<tr><td class="l">Drawdown from peak (limit ' + pct(ddLim, 0) + ')</td><td>' + pct(dd) +
        (dash(lossDD) ? '' : ' · ' + usd(-lossDD, 2)) + '</td><td>' + bar(dd, ddLim) + '</td><td class="hint">limit ' +
        (dash(acc.peak) ? '—' : usd(acc.peak * ddLim)) + '</td></tr>' +
      '<tr><td class="l">Today\u2019s loss (limit ' + pct(dayLim, 0) + ')</td><td>' + pct(day) +
        (dash(lossDay) ? '' : ' · ' + usd(-Math.max(0, lossDay), 2)) + '</td><td>' + bar(day, dayLim) +
        '</td><td class="hint">limit ' + (dash(acc.day_start) ? '—' : usd(acc.day_start * dayLim)) + '</td></tr>' +
      '<tr><td class="l">Basis mark-to-market (open)</td><td colspan="3">' + usd(-(acc.basis_loss || 0), 2) +
        ' <span class="hint">(paper while both legs are held)</span></td></tr>' +
      '<tr><td class="l">OKX margin ratio</td><td colspan="3">' + (dash(acc.margin_ratio) ? '— (no short open)' :
        num(acc.margin_ratio * 100, 0) + '%') + '</td></tr>' +
      '<tr><td class="l">Book vs OKX</td><td colspan="3">' + esc(rec.state || '—') +
        (rec.complete ? ' · matched' : ' · not matched yet') + '</td></tr>' +
      '</tbody></table></div>' +
      ((r.reasons || []).length ? '<div class="note"><b>Why:</b> ' + esc(r.reasons.join('; ')) + '</div>' : '') +
      ((st.problems || []).length ? '<div class="carry-errors">' + esc(st.problems.join('; ')) + '</div>' : '') +
      '<div class="btnrow"><span class="b red" data-act="kill">KILL — everything OFF, close at market</span>' +
        (r.action && r.action !== 'OK' ? '<span class="b grey" data-act="risk-reset" title="Only while everything is OFF and nothing is held">Start the risk count from now…</span>' : '') +
        '</div>' +
      '<div class="sec"><h4>Recent alerts</h4><div class="mini">' + (st.alerts || []).slice(-6).reverse().map(function (a) {
        return esc(new Date(a.ts * 1000).toISOString().substr(11, 8) + ' ' + a.kind + ': ' + a.text);
      }).join('<br>') + '</div></div>';
  }

  function renderTrend() {
    var g = grid('trend');
    var st = desk.status;
    var mode = st && st.connected ? st.trend_mode : 'OFF';
    var list = st && st.signals ? st.signals.filter(function (s) { return String(s.mode).indexOf('TREND') === 0; }) : [];
    g.innerHTML = '<div class="algo-head">' + seg(mode, 'TREND') +
      '<span class="hint">' + (mode === 'OFF' ? 'Off — the desk is carry-only. Off after every restart.'
                                              : mode === 'LIVE' ? 'LIVE on its own sub-account' : 'Signals only') + '</span></div>' +
      '<table><thead><tr><th>Coin</th><th>Would be</th><th>Weight</th><th>Sent</th></tr></thead><tbody>' +
      (list.slice(-2).map(function (s) {
        return '<tr><td class="l">' + esc(s.coin) + '</td><td>' + esc(s.action) + '</td><td>' + pct(s.target, 1) +
          '</td><td>' + (s.sent ? 'yes' : 'no') + '</td></tr>';
      }).join('') || '<tr><td class="l" colspan="4">No trend decision yet (rebalances Mondays 00:00 UTC).</td></tr>') +
      '</tbody></table>';
  }

  function renderPaper() {
    var g = grid('paper');
    var p = desk.paper;
    if (!p) { g.innerHTML = '<div class="note">reading…</div>'; return; }
    if (!p.days || !p.days.length) { g.innerHTML = '<div class="note">' + esc(p.why || 'no paper days yet: the first full day appears after 00:00 UTC') + '</div>'; return; }
    var s = p.summary || {};
    var rows = p.days.slice(-10).reverse().map(function (d) {
      return '<tr><td class="l">' + esc(d.day) + '</td><td class="' + (d.funding >= 0 ? 'pos' : 'neg') + '">' + usd(d.funding, 2) +
        '</td><td class="' + (d.basis >= 0 ? 'pos' : 'neg') + '">' + usd(d.basis, 2) + '</td><td class="neg">' + usd(-d.fees, 2) +
        '</td><td class="' + (d.trend >= 0 ? 'pos' : 'neg') + '">' + usd(d.trend, 2) + '</td><td>' + usd(d.equity) + '</td></tr>';
    }).join('');
    g.innerHTML = '<div class="note">From ' + esc(p.start) + ' on REAL funding, the same engine as the backtest. ' +
      'Return ' + pct(s.return_on_capital) + ' over ' + (s.days || 0) + ' days · max DD ' + pct(s.max_drawdown) + '</div>' +
      '<table><thead><tr><th>Day</th><th>Funding</th><th>Basis</th><th>Fees</th><th>Trend</th><th>Equity</th></tr></thead><tbody>' +
      rows + '</tbody></table>';
  }

  function renderDesk() {
    ['BTC', 'ETH'].forEach(renderAlgo);
    renderRisk();
    renderTrend();
    renderPaper();
    stack();
  }

  document.addEventListener('click', function (e) {
    var m = e.target.closest('.seg [data-mode]');
    if (m) {
      var target = m.parentNode.dataset.target, mode = m.dataset.mode;
      if (mode === 'LIVE') return confirmLive(target);
      return target === 'TREND' ? post('/api/trend', { mode: mode }) : post('/api/mode', { coin: target, mode: mode });
    }
    if (e.target.closest('[data-open=exchanges]')) return openExchanges();
    var a = e.target.closest('[data-act]');
    if (!a) return;
    var win = a.closest('section');
    var coin = win && win.dataset.panel.indexOf('algo-') === 0 ? win.dataset.panel.substr(5) : null;
    if (a.dataset.act === 'kill') return post('/api/kill');
    if (a.dataset.act === 'risk-reset') {
      var rb = document.createElement('div');
      rb.className = 'confirm-box';
      rb.innerHTML = '<h2 style="background:#8a2424">Start the risk count from now</h2>' +
        '<p>The peak and the start-of-day equity both become the account equity now. The 5% and 1% limits do not change. ' +
        'Allowed only while every coin and the trend sleeve are OFF and the desk holds nothing.</p>' +
        '<p>Type <b>RESET</b> to confirm:</p><input value="">' +
        '<div class="btnrow" style="justify-content:flex-end"><span class="b grey" data-x="no">Cancel</span>' +
        '<span class="b red" data-x="yes">Reset</span></div>';
      document.body.appendChild(rb);
      rb.querySelector('input').focus();
      rb.querySelector('[data-x=no]').onclick = function () { rb.remove(); };
      rb.querySelector('[data-x=yes]').onclick = function () {
        post('/api/risk/reset', { confirm: rb.querySelector('input').value });
        rb.remove();
      };
      return;
    }
    if (a.dataset.act === 'exit') return post('/api/exit', { coin: coin });
    if (a.dataset.act === 'exit-now') return post('/api/exit', { coin: coin, urgent: true });
    if (a.dataset.act === 'enter') {
      var box = document.createElement('div');
      box.className = 'confirm-box';
      box.innerHTML = '<h2 style="background:#24558a">Manual entry · ' + esc(coin) + '</h2>' +
        '<p>Size in USD (spot bought; the perp is shorted on each fill):</p><input value="1000">' +
        '<div class="btnrow" style="justify-content:flex-end"><span class="b grey" data-x="no">Cancel</span>' +
        '<span class="b blue" data-x="yes">Enter</span></div>';
      document.body.appendChild(box);
      box.querySelector('[data-x=no]').onclick = function () { box.remove(); };
      box.querySelector('[data-x=yes]').onclick = function () {
        post('/api/enter', { coin: coin, usd: Number(box.querySelector('input').value) });
        box.remove();
      };
    }
  });

  function pollDesk() {
    fetch('/api/desk', { cache: 'no-store' }).then(function (r) { return r.json(); })
      .then(function (d) {
        desk.status = d; renderDesk(); updateMode();
        // First start with no key: open Exchanges once, like Nexus.
        if (!d.connected && !desk.offered) { desk.offered = true; openExchanges(); }
      })
      .catch(function () { desk.status = { connected: false, why: 'the desk server did not answer' }; renderDesk(); });
  }

  function pollPaper() {
    fetch('/api/paper', { cache: 'no-store' }).then(function (r) { return r.json(); })
      .then(function (d) { desk.paper = d; renderPaper(); stack(); }).catch(function () {});
  }

  function updateMode() {
    var st = desk.status, b = el('mode-badge');
    if (!st || !st.connected) { b.className = 'link unknown'; b.textContent = 'NO KEY · paper only'; return; }
    var live = Object.keys(st.modes).filter(function (c) { return st.modes[c] === 'LIVE'; });
    if (st.trend_mode === 'LIVE') live.push('TREND');
    b.className = 'link ' + (live.length ? 'ok' : 'unknown');
    b.textContent = live.length ? 'LIVE · ' + live.join(' ') : 'no coin LIVE';
  }


  // -- Exchanges: everything the trader sets, without opening .env ----------

  var SECTIONS = {
    carry: { title: 'Carry sub-account', fields: [
      ['demo', 'Mode', 'mode'], ['api_key', 'API key', 'secret'], ['secret', 'Secret key', 'secret'],
      ['passphrase', 'Passphrase', 'secret']] },
    trend: { title: 'Trend sub-account (optional)', fields: [
      ['api_key', 'API key', 'secret'], ['secret', 'Secret key', 'secret'], ['passphrase', 'Passphrase', 'secret']] },
    recorder: { title: 'Recorder database — connects by itself; a connection string here is optional', fields: [['url', 'Connection string (optional: leave blank)', 'secret']] },
    telegram: { title: 'Telegram alerts (optional)', fields: [
      ['token', 'Bot token', 'secret'], ['users', 'Allowed chat ids (comma separated)', 'text']] },
    paper: { title: 'Paper mode', fields: [['start', 'Paper book starts (UTC date)', 'date']] },
  };

  function placeholder(v, label) {
    if (v && v.saved) return 'saved' + (v.ends ? ' · ends ' + v.ends : '') + ' — leave blank to keep';
    return 'paste your ' + label.toLowerCase();
  }

  function renderExchanges(data) {
    var g = grid('exchanges');
    var vals = data.values || {};
    var notReady = [];
    if (data.problem) notReady.push(data.problem);
    (data.desk_problems || []).forEach(function (p) { notReady.push(p); });
    var html = '<div class="sec ' + (data.ready ? 'ready-ok' : 'ready-no') + '"><b>' +
      (data.ready ? 'READY' : 'NOT READY') + '</b> ' +
      (data.ready ? 'the carry account is connected and checked' : esc(notReady.join('; ') || 'not connected yet')) +
      (data.live ? ' · <b>a coin is LIVE: turn it OFF to change settings</b>' : '') + '</div>';
    Object.keys(SECTIONS).forEach(function (key) {
      var sec = SECTIONS[key], v = vals[key] || {};
      html += '<div class="sec" data-section="' + key + '"><h4>' + esc(sec.title) + '</h4><div class="xrow">';
      sec.fields.forEach(function (f) {
        var name = f[0], label = f[1], kind = f[2], cur = v[name];
        html += '<div class="xf' + (name === 'url' ? ' wide' : '') + '"><label class="hint">' + esc(label) + '</label>';
        if (kind === 'mode') {
          html += '<select data-f="demo"><option value="true"' + (cur !== 'false' ? ' selected' : '') +
            '>Demo trading</option><option value="false"' + (cur === 'false' ? ' selected' : '') +
            '>LIVE</option></select>';
        } else if (kind === 'secret') {
          html += '<input type="password" autocomplete="off" data-f="' + name + '" placeholder="' +
            esc(placeholder(cur, label)) + '">';
        } else {
          html += '<input type="' + (kind === 'date' ? 'date' : 'text') + '" data-f="' + name + '" value="' +
            esc(cur || '') + '">';
        }
        html += '</div>';
      });
      // Save and Test sit in one fixed column at the right edge, so they
      // line up from section to section however many fields a row has.
      html += '<div class="xbtns"><span class="b green" data-x="save">Save</span>' +
        (key === 'paper' ? '<span class="b spacer"></span>' : '<span class="b blue" data-x="test">Test</span>') +
        '</div></div>' +
        '<div class="xresult"></div></div>';
    });
    html += '<div class="note"><b>To connect OKX:</b> on the OKX website or app, open the <b>carry sub-account</b>, then ' +
      'Profile &gt; API &gt; Create API key. Tick <b>Read</b> and <b>Trade</b> (never Withdraw), add this PC’s IP, choose a ' +
      'passphrase. Paste the three values above, choose the Mode (a key made under Demo trading only works with ' +
      'Mode = Demo trading), press <b>Save</b>, then <b>Test</b>. The account must be in <b>Multi-currency margin</b> ' +
      'mode with auto-borrow off. Keys are kept on this PC only and never shown again. Saving restarts the desk with ' +
      'every coin OFF.</div>';
    g.innerHTML = html;
  }

  // Fill a window from the desk, and never leave it silently empty: show
  // "Loading..." at once, and on any failure say what failed, with Retry.
  function loadInto(id, url, render, retry) {
    var g = grid(id);
    if (!g.innerHTML.trim()) g.innerHTML = '<div class="note">Loading\u2026</div>';
    fetch(url, { cache: 'no-store' })
      .then(function (r) {
        if (!r.ok) throw new Error('the desk answered HTTP ' + r.status + ' for ' + url);
        return r.json();
      })
      .then(function (d) {
        try { render(d); } catch (e) { throw new Error('could not draw this window: ' + e.message); }
      })
      .catch(function (e) {
        g.innerHTML = '<div class="sec ready-no"><b>Could not load.</b> ' + esc(e.message) +
          '. If the black desk window was closed or shows errors, start it again with START-TRADING.bat.' +
          '</div><div class="btnrow"><span class="b blue" data-retry="' + id + '">Retry</span></div>';
        g.querySelector('[data-retry]').onclick = retry;
      });
  }

  function renderSettings(data) {
    var g = grid('settings');
    var groups = {};
    data.fields.forEach(function (f) { (groups[f.group] = groups[f.group] || []).push(f); });
    var html = '<div class="sec ' + (data.live ? 'ready-no' : 'ready-ok') + '">' + (data.live
      ? '<b>A coin is LIVE:</b> turn every coin and the trend sleeve OFF to change settings.'
      : 'Values marked <b>OFF</b> are not switched on. Saving restarts the desk with every coin OFF.') + '</div>';
    Object.keys(groups).forEach(function (grp) {
      html += '<div class="sec"><h4>' + esc(grp) + '</h4><div class="sgrid">';
      groups[grp].forEach(function (f) {
        var off = f.off_at_zero && Number(f.value) === 0;
        html += '<div class="sf"><label>' + esc(f.label) + (off ? ' <span class="offtag">OFF</span>' : '') +
          '</label><div class="sin"><input type="number" step="any" data-k="' + f.key + '" value="' + esc(f.value) +
          '" min="' + f.lo + '" max="' + f.hi + '"><span class="hint">' + esc(f.unit) + '</span></div>' +
          (f.help ? '<div class="hint">' + esc(f.help) + '</div>' : '') +
          '<div class="hint">approved default: ' + esc(f.default) + (f.off_at_zero ? ' (0 = off)' : '') + '</div></div>';
      });
      html += '</div></div>';
    });
    html += '<div class="btnrow"><span class="b green" data-s="save">Save settings</span>' +
      '<span class="b grey" data-s="defaults">Back to approved defaults</span><span class="sresult hint"></span></div>';
    g.innerHTML = html;
  }

  function openSettings() {
    toggle('settings', true);
    var node = document.querySelector('[data-panel="settings"]');
    if (!node.classList.contains('maximized')) maximise(node);
    loadInto('settings', '/api/desk-settings', function (d) { desk.settings = d; renderSettings(d); }, openSettings);
  }

  document.addEventListener('click', function (e) {
    var b = e.target.closest('[data-s]');
    if (!b) return;
    var g = grid('settings');
    if (b.dataset.s === 'defaults') {
      (desk.settings.fields || []).forEach(function (f) {
        var i = g.querySelector('[data-k="' + f.key + '"]');
        if (i) i.value = f.default;
      });
      return;
    }
    var body = {};
    g.querySelectorAll('[data-k]').forEach(function (i) { body[i.dataset.k] = i.value; });
    fetch('/api/desk-settings', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
      .then(function (r) { return r.json(); })
      .then(function (j) { toast(j.message, !j.ok); g.querySelector('.sresult').textContent = j.message; if (j.ok) openSettings(); });
  });

  function openExchanges() {
    toggle('exchanges', true);
    var node = document.querySelector('[data-panel="exchanges"]');
    if (!node.classList.contains('maximized')) maximise(node);   // full screen: easy to read
    loadInto('exchanges', '/api/settings', renderExchanges, openExchanges);
  }

  function formValues(sec) {
    var out = {};
    sec.querySelectorAll('[data-f]').forEach(function (i) { out[i.dataset.f] = i.value; });
    return out;
  }

  document.addEventListener('click', function (e) {
    var x = e.target.closest('[data-x]');
    if (!x || !x.closest('.carry-exchanges')) return;
    var sec = x.closest('[data-section]');
    var key = sec.dataset.section, out = sec.querySelector('.xresult');
    if (x.dataset.x === 'save') {
      out.innerHTML = '<span class="hint">saving…</span>';
      fetch('/api/settings/' + key, { method: 'POST', headers: { 'Content-Type': 'application/json' },
                                      body: JSON.stringify(formValues(sec)) })
        .then(function (r) { return r.json(); })
        .then(function (j) { toast(j.message, !j.ok); if (j.ok) openExchanges(); else out.textContent = j.message; pollDesk(); });
    } else if (x.dataset.x === 'test') {
      out.innerHTML = '<span class="hint">testing…</span>';
      fetch('/api/settings/' + key + '/test', { method: 'POST', headers: { 'Content-Type': 'application/json' },
                                                body: JSON.stringify(formValues(sec)) })
        .then(function (r) { return r.json(); })
        .then(function (j) {
          out.innerHTML = '<table class="chk"><tbody>' + (j.lines || []).map(function (l) {
            return '<tr><td class="' + (l.level === 'ok' ? 'ok' : l.level === 'warn' ? 'off' : 'no') + '">' +
              (l.level === 'ok' ? 'PASS' : l.level === 'warn' ? 'NOTE' : 'FAIL') + '</td><td class="l">' + esc(l.check) +
              '</td><td>' + esc(l.detail) + '</td></tr>';
          }).join('') + '</tbody></table>';
        });
    }
  });

  function render() {
    var d = state.data;
    if (state.failed) {
      var banner = el('recorder-banner');
      banner.classList.remove('hidden');
      banner.textContent = 'DESK CANNOT REACH ITS SERVER — ' + state.failed + '. Readings below are stale.';
      el('link-badge').className = 'link unknown';
      el('link-badge').textContent = 'Recorder UNKNOWN';
    }
    if (!d) return;
    if (!state.failed) renderChrome(d);
    renderMarket(d);
    renderRecorder(d);
    el('loop-stat').textContent = 'read ' + Math.round((Date.now() - state.readAt) / 1000) + 's ago';
  }

  function poll() {
    fetch('/api/recorder', { cache: 'no-store' })
      .then(function (r) {
        if (!r.ok) throw new Error('HTTP ' + r.status);
        return r.json();
      })
      .then(function (d) { state.data = d; state.readAt = Date.now(); state.failed = null; render(); })
      .catch(function (e) { state.failed = e.message; render(); });
  }

  window.CarryDesk = { state: state, render: render, poll: poll, desk: desk, renderDesk: renderDesk,
                       openExchanges: openExchanges, openSettings: openSettings };
  build();
  poll();
  pollDesk();
  pollPaper();
  setInterval(poll, POLL_MS);
  setInterval(pollDesk, 2000);
  setInterval(pollPaper, 60000);
  setInterval(render, 1000);
})();
