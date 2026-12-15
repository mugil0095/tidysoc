# Runbook: roll back a release

**When:** a new release breaks the API, the worker or the console (deploy check fails, uptime check fails, errors).

1. Find the last good commit on `main` (the last green `deploy` run shows it).
2. GitHub, Actions, deploy, Run workflow with `ref` = that commit. The VM rebuilds and restarts on it.
3. Check `https://<DOMAIN>/api/healthz` and open one case in the console.
4. Database: tables are only ever added (`CREATE TABLE IF NOT EXISTS`), so older code runs on the newer database.
   If data was damaged, restore the newest nightly dump from `/opt/triagecrew/backups` (7 are kept):
   `gunzip -c backups/<file>.sql.gz | docker compose exec -T postgres psql -U triagecrew -d triagecrew`.
5. Revert the bad commit on `main`; CI and deploy then ship the fix.
