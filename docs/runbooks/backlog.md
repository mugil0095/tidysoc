# Runbook: queue backlog

**Signal:** the status line at the bottom of every page (or `/api/status`) shows many jobs `queued`, or `running` jobs that do not finish.

**Check**
1. Is the worker running? `https://<space>.hf.space/api/healthz` shows `"worker": "running"`. `failed` means it
   could not start or stopped: the status line shows the error. `database error` means it is still running. Either way it
   tries again after 5 s, then up to every 10 minutes, and goes back to `running` by itself. The full
   error is in the Space's log. If it lasts, check Neon's status and usage pages (used-up compute hours stop it too).
2. Crew or fast path? Fast-path incidents take about 0.1 s each; crew incidents about 40 s (p95 about 90 s) and are
   limited by the Gemini free quota.
3. `deferred` jobs (`llm_unavailable`) are an LLM problem: see `llm-quota.md`.
4. `running` jobs left by a worker that died (restart, redeploy) are handed out again 30 minutes after they started.
5. Were the jobs queued by another process, such as `python -m triagecrew.replay` against the same database? An idle
   worker lets the free database sleep and does not see them: they can wait up to 30 minutes (`WORKER_IDLE_MAX_S`,
   see `deploy/README.md`). Any upload or submitted incident in the app wakes the worker within a second.

**Act**
- Worker failed: fix the cause shown in the status line. The worker starts again within 10 minutes; restarting the Space
  (Space settings, Restart) is only faster.
  `model scores differ from training` means the library versions changed: redeploy, the lock file pins them.
- Replay flood: remove or lower the Space variable `REPLAY_LIMIT`; queued jobs stay and are processed in order.
- More crew throughput: one worker thread per Space. On your own server, run more app containers against the
  same Postgres (`docker compose up -d --scale app=2`, without the fixed host port); each claims different jobs.
  Keep `WORKER_IDLE_MAX_S=2` there (the Compose default): a worker is not woken by jobs queued in another container.

**Alert `WorkerDown`:** the worker thread has not been running for 10 minutes, so queued cases are not processed. First: check `/api/healthz` and the status line for the error (step 1 above) and fix its cause. The worker keeps trying by itself; a restart of the Space is only faster.

**Alert `QueueBacklog`:** more than 50 jobs have been `queued` for 30 minutes, so the queue is not draining. First: check whether the worker runs and whether the jobs are crew cases waiting on the LLM (steps 1-3 above).
