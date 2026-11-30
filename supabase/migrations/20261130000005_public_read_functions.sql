-- Read access for the desk through Supabase's web API, with the project's
-- publishable key: two read-only functions over public OKX market data.
-- The anon role can call them but still cannot select any recorder table.

CREATE OR REPLACE FUNCTION public.carry_snapshot()
 RETURNS json
 LANGUAGE sql
 STABLE SECURITY DEFINER
 SET search_path TO ''
AS $function$
  select json_build_object(
    'last_ok_minute', (select max(finished_at) from recorder.run where kind = 'minute' and ok),
    'last_minute', (select row_to_json(x) from (
        select started_at, ok, errors from recorder.run
        where kind = 'minute' and finished_at is not null
        order by started_at desc limit 1) x),
    'last_backfill', (select row_to_json(x) from (
        select started_at, ok, errors from recorder.run
        where kind = 'backfill' and finished_at is not null
        order by started_at desc limit 1) x),
    'instruments', (select coalesce(json_agg(x), '[]'::json) from (
        select i.inst_id, i.inst_type, i.coin, b.first_ts, b.last_ts, b.minutes_1h
        from (select spot_id as inst_id, 'SPOT' as inst_type, traded, coin
                from recorder.universe where active
              union all
              select swap_id, 'SWAP', traded, coin from recorder.universe where active) i
        left join lateral (
          select min(ts) as first_ts, max(ts) as last_ts,
                 count(*) filter (where ts > now() - interval '60 minutes') as minutes_1h
          from recorder.book where inst_id = i.inst_id and ts > now() - interval '1 day') b on true
        order by not i.traded, i.coin, i.inst_type) x),
    'perps', (select coalesce(json_agg(x), '[]'::json) from (
        select u.swap_id as inst_id, u.coin, u.traded,
               p.prev_funding_time, p.funding_rate, p.funding_time, p.mark, p.idx,
               f.last_settlement, f.avg_rate_90d, f.n_90d, bs.basis_mid, bs.basis_entry
        from recorder.universe u
        left join lateral (select * from recorder.perp where inst_id = u.swap_id
                           order by ts desc limit 1) p on true
        left join lateral (
          select max(funding_time) as last_settlement,
                 avg(funding_rate) filter (where funding_time > now() - interval '90 days') as avg_rate_90d,
                 count(*) filter (where funding_time > now() - interval '90 days') as n_90d
          from recorder.funding where inst_id = u.swap_id) f on true
        left join lateral (select basis_mid, basis_entry from recorder.basis
                           where coin = u.coin order by ts desc limit 1) bs on true
        where u.active order by not u.traded, u.coin) x),
    'backfill', (select row_to_json(x) from (
        select count(*) as jobs, count(*) filter (where done) as done,
               coalesce(sum(pages), 0) as pages from recorder.backfill) x)
  );
$function$;

CREATE OR REPLACE FUNCTION public.carry_history(since_ms bigint)
 RETURNS json
 LANGUAGE sql
 STABLE SECURITY DEFINER
 SET search_path TO ''
AS $function$
  select json_build_object(
    'candles', (select coalesce(json_agg(json_build_array(u.coin, c.series,
                    (extract(epoch from c.ts) * 1000)::bigint, c.c)), '[]'::json)
                from recorder.universe u
                join recorder.candle c
                  on c.inst_id = case c.series when 'spot' then u.spot_id when 'index' then u.index_id
                                               else u.swap_id end
                where u.traded and c.bar = '1H' and c.confirmed
                  and c.ts >= to_timestamp(since_ms / 1000.0)),
    'funding', (select coalesce(json_agg(json_build_array(u.coin,
                    (extract(epoch from f.funding_time) * 1000)::bigint, f.funding_rate)), '[]'::json)
                from recorder.universe u join recorder.funding f on f.inst_id = u.swap_id
                where u.traded)
  );
$function$;

revoke all on function public.carry_snapshot() from public;
revoke all on function public.carry_history(bigint) from public;
grant execute on function public.carry_snapshot() to anon, authenticated;
grant execute on function public.carry_history(bigint) to anon, authenticated;
