# Runbook: queue backlog

**Signal:** many jobs in `queued` and the oldest is older than 15 minutes.

**Check**
1. Is the worker running? `docker compose ps worker`, then its log.
2. Is it the crew or the fast path? Fast-path incidents take about 0.1 s each; crew incidents take about 40 s
   (p95 about 90 s) and are limited by the LLM quota.
3. Deferred jobs (`llm_unavailable`) are an LLM problem: see `llm-quota.md`.

**Act**
- Worker stopped: `docker compose up -d worker`.
- Crew backlog within quota: add workers (`docker compose up -d --scale worker=2`); each claims different jobs.
  Do not go past the provider's per-minute limit (8 requests/minute set for Gemini).
- Replay flood: stop the replayer; queued jobs stay and are processed in order.
