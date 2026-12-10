# Runbook: roll back a release

> Applies once Part B/C (Compose, GHCR images, backups) are in place.

**When:** a new image breaks the API, the worker, or the console (health check fails, error rate up).

1. Find the last good image tag in GHCR (each `main` build is tagged with its commit SHA).
2. On the VM: set `TRIAGECREW_TAG=<good sha>` in `.env`, then `docker compose pull && docker compose up -d`.
3. Check `https://<host>/healthz` and open one case in the console.
4. Database: schema changes are additive only (`CREATE TABLE IF NOT EXISTS`), so the old image runs on the new
   database. If data was damaged, restore the latest nightly dump: `deploy/backup.sh` keeps 7.
5. Write what happened in the case audit or the repo issue; revert the bad commit on `main`.
