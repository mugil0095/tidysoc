# Deploy (free, no credit card): Hugging Face Gradio Space on ZeroGPU + Neon Postgres

One process on a Hugging Face Space serves the web app at `/` and the API at `/api`, and runs the worker as a
background thread (`src/triagecrew/serve.py`, started by `deploy/space_app.py`, published as `app.py`).
Hugging Face's free tier runs only Gradio apps on ZeroGPU hardware, so the Space uses that SDK (and its sign-in) though the pages are our own (Docker and CPU-basic Spaces are paid);
the crew itself runs on the CPU. Cases, approvals and paused investigations live in Neon Postgres, so they
survive Space restarts. GitHub Actions publishes `main` to the Space after CI passes.

## 1. Accounts (you, once; no card needed)
- **Hugging Face**: Settings, Access Tokens: a **write** token (GitHub publishing + the data upload) and a **read**
  token (the Space downloads the data). Free ZeroGPU hosting needs a verified email and an account over 30 days old.
- **Neon**: neon.tech, new project, region **AWS US East**. Copy the **direct** connection string (pooling off):
  `postgresql://user:pass@ep-....neon.tech/neondb?sslmode=require`.

## 2. Data for the worker (you, once, from this PC, in PowerShell)
```powershell
$env:PYTHONNOUSERSITE = 1
.venv\Scripts\python scripts\upload_data.py <hf-name>/triagecrew-evidence    # asks for the WRITE token, hidden
```
Creates a **private** dataset with the GUIDE evidence (about 180 MB).

## 3. The Space (you, once)
1. huggingface.co/new-space, Manual setup: name `tidysoc`, SDK **Gradio**, template **Blank**, hardware
   **ZeroGPU (Free)**, visibility **Public**. Create.
2. Space, Settings, Variables and secrets:
   - Secrets: `DATABASE_URL` = the Neon string; `TRIAGECREW_JWT_KEY` = output of
     `.venv\Scripts\python -c "import secrets; print(secrets.token_hex(32))"` (keep a copy for login tokens);
     `GEMINI_API_KEY` = your Gemini key; `HF_TOKEN` = the **read** token.
   - Variables: `HF_DATA_REPO` = `<hf-name>/triagecrew-evidence`; optional `REPLAY_LIMIT` = `200` (feeds 200 test
     incidents, one every 20 s; crew cases use the Gemini free quota); optional `WORKER_IDLE_MAX_S` (default `1800`),
     the longest an idle worker waits before it looks in the database for a job again. Neon's free plan gives 100
     CU-hours a month (400 hours at 0.25 CU), sleeps after 5 idle minutes and stops until the next period when they are
     used up, so an idle worker backs off (2, 8, 32, 128, 512 s, then this). An upload, a submitted incident or a
     promotion in the app wakes it within a second; a job from another process can wait this long. `2` polls all the
     time, for a database that need not sleep (`compose.yaml` sets it).
3. GitHub repo, Settings, Secrets and variables, Actions: secret `HF_TOKEN` = the **write** token
   (`gh secret set HF_TOKEN -R <owner>/tidysoc` prompts for it); variable `HF_SPACE` = `<hf-name>/tidysoc`.
4. GitHub, Actions, deploy, Run workflow (main). The first build takes 10-20 minutes.
   The app is then at `https://<hf-name>-tidysoc.hf.space` (API at `/api/healthz`).

## 4. Use it
- **Visitors** (not signed in) see a read-only demo: cases, verdicts, evidence and audit trails.
- **Sign in with Hugging Face** (button at the top). The Space owner is admin; the Space variable
  `TRIAGECREW_ROLES` gives others a role, e.g. `alice:approver,bob:viewer`; everyone else signed in is an uploader
  (can upload a few files of their own alerts a day, and grade and decide on those incidents, but not on other cases or see
  who else decided). An uploaded case that needs two people needs its uploader and an admin.
- **Upload** page: Microsoft Defender's incidents as JSON or a CSV in GUIDE's columns, up to 5,000 rows / 5 MB, and for uploaders 50 incidents a file and 5 files a day (an example of each is on the page).
  Defender's come from Microsoft Graph (v1.0; permission `SecurityIncident.Read.All`), for example with its PowerShell module:
  ```powershell
  Connect-MgGraph -Scopes SecurityIncident.Read.All
  Invoke-MgGraphRequest -Uri 'https://graph.microsoft.com/v1.0/security/incidents?$expand=alerts&$top=50' -OutputFilePath incidents.json
  ```
  Names, addresses and titles are replaced by pseudonymous numbers before storage (code columns such as `Category` are kept as typed); each uploader gets their own organisation
  number, and their cases are visible only to them and admins. Uploads are kept in Postgres, so they survive restarts.
  The page then asks for the real grade of 5 of their incidents, later up to 20. The model learns their organisation from these.
  A later file may repeat earlier rows; they count once. A finished incident that gets new alerts goes back to the agents,
  unless a person has decided or graded it. The page names those.
- Tokens are still possible for scripts or people without a Hugging Face account
  (`.venv\Scripts\python -m triagecrew.api.token_cli --sub alice --role approver`, asks for the login key).
- Uptime: the `uptime` workflow is set to check the Space every hour. GitHub skips many of these runs, so it is every few
  hours in practice, still enough to keep a free Space awake;
  `python scripts\uptime_report.py --hours 72` writes `results/phase3/uptime.json`.
- Roll back: Actions, deploy, Run workflow with an older commit.

## Alternative: your own Linux VM
`compose.yaml` runs the same app with its own Postgres and nightly backups; `--profile monitoring` adds open source
Prometheus and Grafana (`deploy/monitoring/README.md`); `--profile public` adds Caddy (HTTPS on
80/443). `deploy/setup_vm.sh <hostname>` prepares a fresh Ubuntu VM (Docker, firewall, `.env` with random secrets);
then copy the repo to `/opt/triagecrew` and run `docker compose --profile public up -d --build`.
