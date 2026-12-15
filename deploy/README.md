# Deploy (free, no credit card): Hugging Face Gradio Space on ZeroGPU + Neon Postgres

One process on a Hugging Face Space serves the console at `/` and the API at `/api`, and runs the worker as a
background thread (`src/triagecrew/serve.py`, started by `deploy/space_app.py`, published as `app.py`).
Hugging Face's free tier runs only Gradio apps on ZeroGPU hardware (Docker and CPU-basic Spaces are paid);
the crew itself runs on the CPU. Cases, approvals and paused investigations live in Neon Postgres, so they
survive Space restarts. GitHub Actions publishes `main` to the Space after CI passes.

## 1. Accounts (you, once; no card needed)
- **Hugging Face**: Settings, Access Tokens: a **write** token (GitHub publishing + the data upload) and a **read**
  token (the Space downloads the data). Free ZeroGPU hosting needs a verified email and an account over 30 days old.
- **Neon**: neon.tech, new project, region **AWS US East**. Copy the **direct** connection string (pooling off):
  `postgresql://user:pass@ep-....neon.tech/neondb?sslmode=require`.

## 2. Data for the worker (you, once, from this PC, in PowerShell)
```powershell
$env:HF_TOKEN = Read-Host "Paste the WRITE token"; $env:PYTHONNOUSERSITE = 1
.venv\Scripts\python scripts\upload_data.py <hf-name>/triagecrew-evidence
Remove-Item Env:HF_TOKEN
```
Creates a **private** dataset with the GUIDE evidence (about 180 MB).

## 3. The Space (you, once)
1. huggingface.co/new-space, Manual setup: name `triagecrew`, SDK **Gradio**, template **Blank**, hardware
   **ZeroGPU (Free)**, visibility **Public**. Create.
2. Space, Settings, Variables and secrets:
   - Secrets: `DATABASE_URL` = the Neon string; `TRIAGECREW_JWT_KEY` = output of
     `.venv\Scripts\python -c "import secrets; print(secrets.token_hex(32))"` (keep a copy for login tokens);
     `GEMINI_API_KEY` = your Gemini key; `HF_TOKEN` = the **read** token.
   - Variables: `HF_DATA_REPO` = `<hf-name>/triagecrew-evidence`; optional `REPLAY_LIMIT` = `200` (feeds 200 test
     incidents, one every 20 s; crew cases use the Gemini free quota).
3. GitHub repo, Settings, Secrets and variables, Actions: secret `HF_TOKEN` = the **write** token
   (`gh secret set HF_TOKEN -R <owner>/triagecrew` prompts for it); variable `HF_SPACE` = `<hf-name>/triagecrew`.
4. GitHub, Actions, deploy, Run workflow (main). The first build takes 10-20 minutes.
   The app is then at `https://<hf-name>-triagecrew.hf.space` (API at `/api/healthz`).

## 4. Use it
- Login tokens (on this PC, with the same key as the Space secret):
  ```powershell
  $env:TRIAGECREW_JWT_KEY = "<the key>"
  .venv\Scripts\python -m triagecrew.api.token_cli --sub alice --role approver
  ```
  Paste the token in the console's sidebar. Roles: viewer, analyst, approver, admin.
- Uptime: the `uptime` workflow checks the Space every hour (this also keeps a free Space awake);
  `python scripts\uptime_report.py --hours 72` writes `results/phase3/uptime.json`.
- Roll back: Actions, deploy, Run workflow with an older commit.

## Alternative: your own Linux VM
`compose.yaml` runs the same app with its own Postgres and nightly backups; `--profile public` adds Caddy (HTTPS on
80/443). `deploy/setup_vm.sh <hostname>` prepares a fresh Ubuntu VM (Docker, firewall, `.env` with random secrets);
then copy the repo to `/opt/triagecrew` and run `docker compose --profile public up -d --build`.
