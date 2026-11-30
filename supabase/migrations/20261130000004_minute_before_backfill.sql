-- pg_net sends queued requests in order, one after another. One job queues
-- the minute recording first and the backfill after it, so the book is
-- never taken late because a backfill call was ahead of it in the queue.
select cron.unschedule('carry-recorder-backfill');
select cron.unschedule('carry-recorder-minute');
select cron.schedule('carry-recorder-minute', '* * * * *',
  $$select recorder.invoke('minute'); select recorder.invoke('backfill');$$);
