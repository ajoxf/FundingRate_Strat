-- Carry desk recorder: public OKX market data, every minute, plus backfill.
-- Nothing here holds a key or any account data.
-- Schema `recorder` is not exposed through the REST API; RLS is on with no
-- policies, so even if it were, the anon and authenticated roles read nothing.

create schema if not exists recorder;

-- Which coins are recorded. `traded` marks the ones the desk may trade (BTC, ETH).
create table recorder.universe (
  coin       text primary key,
  spot_id    text not null,
  swap_id    text not null,
  index_id   text not null,
  traded     boolean not null default false,
  active     boolean not null default true,
  added_at   timestamptz not null default now()
);

insert into recorder.universe (coin, spot_id, swap_id, index_id, traded) values
  ('BTC', 'BTC-USDT', 'BTC-USDT-SWAP', 'BTC-USDT', true),
  ('ETH', 'ETH-USDT', 'ETH-USDT-SWAP', 'ETH-USDT', true),
  ('SOL', 'SOL-USDT', 'SOL-USDT-SWAP', 'SOL-USDT', false),
  ('ZEC', 'ZEC-USDT', 'ZEC-USDT-SWAP', 'ZEC-USDT', false),
  ('HYPE','HYPE-USDT','HYPE-USDT-SWAP','HYPE-USDT', false),
  ('DOGE','DOGE-USDT','DOGE-USDT-SWAP','DOGE-USDT', false),
  ('XRP', 'XRP-USDT', 'XRP-USDT-SWAP', 'XRP-USDT', false),
  ('NEAR','NEAR-USDT','NEAR-USDT-SWAP','NEAR-USDT', false),
  ('BNB', 'BNB-USDT', 'BNB-USDT-SWAP', 'BNB-USDT', false),
  ('UNI', 'UNI-USDT', 'UNI-USDT-SWAP', 'UNI-USDT', false),
  ('LIT', 'LIT-USDT', 'LIT-USDT-SWAP', 'LIT-USDT', false),
  ('PEPE','PEPE-USDT','PEPE-USDT-SWAP','PEPE-USDT', false);

-- Top-5 book per instrument per minute. `ts` is the minute the run started,
-- shared by every row of that run so spot and perp line up exactly.
create table recorder.book (
  inst_id   text not null,
  ts        timestamptz not null,
  inst_type text not null check (inst_type in ('SPOT', 'SWAP')),
  bid       numeric not null,
  ask       numeric not null,
  bid_sz    numeric not null,
  ask_sz    numeric not null,
  bids      jsonb not null,          -- [[px, sz], ...] best first, up to 5
  asks      jsonb not null,
  okx_ts    timestamptz not null,    -- OKX's own timestamp on the book
  primary key (inst_id, ts)
);

-- Perp state per minute: mark, index, and the current period's funding.
-- OKX now reports method 'current_period': `funding_rate` is the rate that
-- will settle at `funding_time`, updating until then. There is no separate
-- next-period forecast (nextFundingRate is empty).
create table recorder.perp (
  inst_id           text not null,
  ts                timestamptz not null,
  mark              numeric,
  idx               numeric,
  funding_rate      numeric,
  funding_time      timestamptz,
  prev_funding_time timestamptz,
  sett_funding_rate numeric,
  sett_state        text,
  premium           numeric,
  interest_rate     numeric,
  max_rate          numeric,
  min_rate          numeric,
  method            text,
  primary key (inst_id, ts)
);

-- Every settled funding payment, as OKX reports it. Real data only:
-- reconstructed (estimated) funding never goes in this table.
create table recorder.funding (
  inst_id       text not null,
  funding_time  timestamptz not null,
  funding_rate  numeric not null,
  realized_rate numeric,
  method        text,
  formula_type  text,
  recorded_at   timestamptz not null default now(),
  primary key (inst_id, funding_time)
);

-- Hourly candles for the backtest and the funding reconstruction.
create table recorder.candle (
  inst_id   text not null,
  series    text not null check (series in ('spot', 'perp', 'index', 'mark')),
  bar       text not null,
  ts        timestamptz not null,
  o numeric not null, h numeric not null, l numeric not null, c numeric not null,
  vol_quote numeric,                 -- null for index and mark
  confirmed boolean not null,
  primary key (inst_id, series, bar, ts)
);

-- One row per recorder invocation: what it wrote and what failed, in OKX's words.
create table recorder.run (
  id          bigserial primary key,
  kind        text not null check (kind in ('minute', 'backfill')),
  started_at  timestamptz not null default now(),
  finished_at timestamptz,
  ok          boolean,
  counts      jsonb not null default '{}'::jsonb,
  errors      jsonb not null default '[]'::jsonb
);
create index run_kind_started on recorder.run (kind, started_at desc);

-- Backfill progress: one job per (instrument, series). Pages walk backward.
create table recorder.backfill (
  job        text primary key,       -- e.g. 'candle:perp:BTC-USDT-SWAP:1H', 'funding:BTC-USDT-SWAP'
  cursor_ms  bigint,                 -- oldest timestamp fetched so far
  stop_ms    bigint not null,        -- go no further back than this
  done       boolean not null default false,
  pages      integer not null default 0,
  updated_at timestamptz not null default now()
);

-- Basis per coin per minute, from the MID of each book, plus the executable
-- entry basis (sell perp at its bid, buy spot at its ask).
create view recorder.basis with (security_invoker = true) as
select u.coin, s.ts,
       (s.bid + s.ask) / 2 as spot_mid,
       (p.bid + p.ask) / 2 as perp_mid,
       ((p.bid + p.ask) / 2 - (s.bid + s.ask) / 2) / ((s.bid + s.ask) / 2) as basis_mid,
       (p.bid - s.ask) / s.ask as basis_entry
from recorder.universe u
join recorder.book s on s.inst_id = u.spot_id
join recorder.book p on p.inst_id = u.swap_id and p.ts = s.ts;

alter table recorder.universe enable row level security;
alter table recorder.book     enable row level security;
alter table recorder.perp     enable row level security;
alter table recorder.funding  enable row level security;
alter table recorder.candle   enable row level security;
alter table recorder.run      enable row level security;
alter table recorder.backfill enable row level security;

revoke all on schema recorder from anon, authenticated;

-- The desk's read-only login. It is created without a password; you set one
-- yourself in the SQL editor (never in chat or code) and put the connection
-- string in the desk's .env as RECORDER_DATABASE_URL:
--   alter role carry_reader with login password '...';
do $$ begin
  if not exists (select 1 from pg_roles where rolname = 'carry_reader') then
    create role carry_reader nologin;
  end if;
end $$;
grant usage on schema recorder to carry_reader;
grant select on all tables in schema recorder to carry_reader;
alter default privileges in schema recorder grant select on tables to carry_reader;
do $$ declare t text; begin
  foreach t in array array['universe','book','perp','funding','candle','run','backfill'] loop
    execute format('create policy reader_select on recorder.%I for select to carry_reader using (true)', t);
  end loop;
end $$;
