# Runbook: roll back a release

**When:** a new release breaks the API, the worker or the console (deploy check fails, uptime check fails, errors).

1. Find the last good commit on `main` (the last green `deploy` run shows it). It must still have the production
   model's folder under `models/` (status line `Model: vN`), or roll the model back first: `model-promotion.md`.
2. GitHub, Actions, deploy, Run workflow with `ref` = that commit. The Space rebuilds and restarts on it.
3. Open the Space URL and one case in the console.
4. Database: tables are only ever added (`CREATE TABLE IF NOT EXISTS`), so older code runs on the newer database.
   If data was damaged: on Neon, restore the database to a point in time before the release (Neon keeps history);
   on a VM, restore the newest nightly dump from `backups/` (7 are kept).
5. Revert the bad commit on `main`; CI and deploy then ship the fix.

**Alert `TriagecrewDown`:** the metrics scrape has failed, or delivered nothing at all, for 5 minutes, so the app is down or unreachable, or the scrape job is gone. First: open the Space URL and `/api/healthz`; if it fails and the last release is recent, roll back with the steps above; if it answers, check the scrape job and `METRICS_TOKEN` (`deploy/monitoring/README.md`).
