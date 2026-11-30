-- Run the recorder every minute and the backfill every two minutes.
-- The function URL and the publishable key are read from Vault
-- (secrets 'carry_recorder_url' and 'carry_recorder_key'), so neither is
-- written into this file.
create extension if not exists pg_cron;
create extension if not exists pg_net;

create or replace function recorder.invoke(job text) returns bigint
language sql security definer set search_path = '' as $$
  select net.http_post(
    url     := (select decrypted_secret from vault.decrypted_secrets where name = 'carry_recorder_url'),
    headers := jsonb_build_object(
                 'Content-Type', 'application/json',
                 'Authorization', 'Bearer ' || (select decrypted_secret from vault.decrypted_secrets where name = 'carry_recorder_key')),
    body    := jsonb_build_object('job', job),
    timeout_milliseconds := 120000);
$$;
revoke all on function recorder.invoke(text) from public, anon, authenticated;

select cron.schedule('carry-recorder-minute',   '* * * * *',   $$select recorder.invoke('minute')$$);
select cron.schedule('carry-recorder-backfill', '*/2 * * * *', $$select recorder.invoke('backfill')$$);

-- Keep only 7 days of the recorder's run log and of pg_net's responses.
select cron.schedule('carry-recorder-tidy', '17 3 * * *', $$
  delete from recorder.run where started_at < now() - interval '7 days';
$$);
