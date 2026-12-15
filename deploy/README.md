# Deploy (free, no credit card): Hugging Face Space + Neon Postgres

One Docker container on a Hugging Face Space runs the console (public HTTPS), the API and the worker.
Cases, approvals and paused investigations live in Neon Postgres, so they survive Space restarts.
GitHub Actions publishes `main` to the Space after CI passes.

## 1. Accounts (you, once; no card needed)
- **Hugging Face**: huggingface.co. Settings, Access Tokens: make a **write** token (for GitHub and the data upload)
  and a **read** token (for the Space to download the data).
- **Neon**: neon.tech, new project, region **AWS US East** (close to Hugging Face). Copy the **direct** connection
  string (not the pooled one), it looks like `postgresql://user:pass@ep-....neon.tech/neondb?sslmode=require`.

## 2. Data for the worker (you, once, from this PC)
```powershell
$env:HF_TOKEN = "<write token>"
.venv\Scripts\python scripts\upload_data.py <hf-name>/triagecrew-evidence
Remove-Item Env:HF_TOKEN
```
Creates a **private** dataset with the GUIDE evidence (about 180 MB).

## 3. The Space (you, once)
1. huggingface.co/new-space: name `triagecrew`, SDK **Docker**, hardware **CPU basic (free)**, **public**.
2. Space settings, Variables and secrets:
   - Secrets: `DATABASE_URL` = the Neon string, `TRIAGECREW_JWT_KEY` = output of
     `.venv\Scripts\python -c "import secrets; print(secrets.token_hex(32))"` (keep a copy: you need it to make
     login tokens), `GEMINI_API_KEY` = your Gemini key, `HF_TOKEN` = the **read** token.
   - Variables: `HF_DATA_REPO` = `<hf-name>/triagecrew-evidence`; optional `REPLAY_LIMIT` = `200` to feed 200 test
     incidents slowly (one every 20 s; crew cases use the Gemini free quota).
3. GitHub repo, Settings, Secrets and variables, Actions: secret `HF_TOKEN` = the **write** token; variable
   `HF_SPACE` = `<hf-name>/triagecrew`.
4. GitHub, Actions, deploy, Run workflow (main). The first build takes 10-20 minutes.
   The app is then at `https://<hf-name>-triagecrew.hf.space`.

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
`compose.yaml` with `--profile public` adds Caddy (HTTPS on 80/443) in front of the same services.
`deploy/setup_vm.sh <hostname>` prepares a fresh Ubuntu VM (Docker, firewall, `.env` with random secrets); then copy
the repo to `/opt/triagecrew` and run `docker compose --profile public --profile worker up -d --build`.
