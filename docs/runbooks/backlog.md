# Runbook: queue backlog

**Signal:** the console's status line (or `/api/status`) shows many jobs `queued`, or `running` jobs that do not finish.

**Check**
1. Is the worker running? `https://<space>.hf.space/api/healthz` shows `"worker": "running"`. `failed` means it
   stopped: the console's status line (logged in) shows the error.
2. Crew or fast path? Fast-path incidents take about 0.1 s each; crew incidents about 40 s (p95 about 90 s) and are
   limited by the Gemini free quota.
3. `deferred` jobs (`llm_unavailable`) are an LLM problem: see `llm-quota.md`.
4. `running` jobs left by a worker that died (restart, redeploy) are handed out again 30 minutes after they started.

**Act**
- Worker failed: fix the cause shown in the status line, then restart the Space (Space settings, Restart) or redeploy.
  `model scores differ from training` means the library versions changed: redeploy, the lock file pins them.
- Replay flood: remove or lower the Space variable `REPLAY_LIMIT`; queued jobs stay and are processed in order.
- More crew throughput: one worker thread per Space. On your own server, run more app containers against the
  same Postgres (`docker compose up -d --scale app=2`, without the fixed host port); each claims different jobs.
