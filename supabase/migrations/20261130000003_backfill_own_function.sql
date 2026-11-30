-- The backfill runs as its own function (carry-backfill), every minute, in
-- small calls, so it never shares a worker with the minute recorder.
-- (A single 245-page call hit the Edge Function CPU limit, and its crash
-- delayed and doubled a minute run.) Needs Vault secret 'carry_backfill_url'.
create or replace function recorder.invoke(job text) returns bigint
language sql security definer set search_path = '' as $$
  select net.http_post(
    url     := (select decrypted_secret from vault.decrypted_secrets
                where name = case when job = 'backfill' then 'carry_backfill_url'
                                  else 'carry_recorder_url' end),
    headers := jsonb_build_object(
                 'Content-Type', 'application/json',
                 'Authorization', 'Bearer ' || (select decrypted_secret from vault.decrypted_secrets where name = 'carry_recorder_key')),
    body    := jsonb_build_object('job', job),
    timeout_milliseconds := 90000);
$$;
revoke all on function recorder.invoke(text) from public, anon, authenticated;

select cron.unschedule('carry-recorder-backfill');
select cron.schedule('carry-recorder-backfill', '* * * * *', $$select recorder.invoke('backfill')$$);
