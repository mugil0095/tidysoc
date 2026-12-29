# Runbook: LLM quota or outage

**Signal:** jobs pile up with status `deferred`, reason `llm_unavailable`; worker log shows `deferred`.

**What the system already does:** a crew case whose LLM calls all fail is escalated with reason `llm_unavailable`,
and its job is deferred for 10 minutes. When it runs again the case is re-investigated from the start (safe: no
proposal existed, so nothing was approved). Fast-path incidents keep flowing, because they need no LLM.

**Check**
1. Which limit: Gemini free tier = 500 requests/day per Flash-Lite model, about 20/day for `gemini-3.5-flash`;
   a 429 with `generate_content_free_tier_requests` means the daily quota, a 503 means Google is overloaded.
2. `GET /cases?status=escalated` and look at `reason`.
3. Uploads: every uploaded incident without a grade goes to the agents (about 4 requests each), again when a later file adds alerts to it,
   and again when its grade changes after the uploader's 5th or 20th grade. One person's daily limit (5 files of 50
   incidents) takes about 1,000 requests.

**Act**
- Daily quota: the worker already moves through a chain of free models (`GEMINI_MODEL`, comma-separated; default
  gemini-3.5-flash-lite, gemini-3.1-flash-lite: 1,000 requests a day). If all are spent, wait for the reset
  (midnight Pacific) or add another model to the chain, tested first (see below). `gemini-flash-lite-latest` does not help: on 2026-12-24 it was
  another name for gemini-3.5-flash-lite and shared its quota.
- Overload (503): nothing; deferred jobs retry by themselves.
- Long outage: make sure the local Ollama daemon is running with `qwen3:4b`; the crew falls back to it by
  itself when Gemini fails (slower and weaker; `calls_by_provider` shows which one answered).

**Before other instructions for the agents or another Gemini model go live:** run
`python -m scripts.eval_agents gate` with `GEMINI_MODEL` set to that model (about 130 requests, needs the GUIDE data). It asks
about 20 incidents and tries 10 attacks, and fails if the agents do clearly worse than in the full test. CI refuses a change to
the agents, or to the default chain, that has not passed. It cannot see a `GEMINI_MODEL` changed in the host's settings.

**Alert `LlmQuotaOut`:** jobs have been `deferred` for 30 minutes, so the LLM quota is out or the LLM is down. First: check the reason on a deferred case (`GET /cases?status=escalated`) and whether the daily quota is spent (Check, step 1 above).
