# Deploy to an Oracle Always Free VM

The VM builds and runs the Compose stack; GitHub Actions copies the code there after CI passes on `main`.
Public: HTTPS only (Caddy, automatic certificate). Postgres, the API and the console are not exposed directly.

## 1. Oracle account and VM (you, once)
1. Sign up at cloud.oracle.com (Always Free; a card is asked for identity checks).
2. Create a compute instance: image **Ubuntu 24.04**, shape **VM.Standard.A1.Flex** (Ampere, ARM) with **2 OCPU / 12 GB**,
   your SSH public key, public IPv4 on.
3. Networking → the instance's VCN → security list → add **ingress** rules for TCP **80** and **443** from `0.0.0.0/0`.
4. Note the public IP, e.g. `140.238.1.2`. Your free hostname is `140-238-1-2.sslip.io` (sslip.io maps it to the IP).

## 2. Set up the VM (you, once)
```powershell
scp deploy/setup_vm.sh ubuntu@<ip>:
ssh ubuntu@<ip> "sh setup_vm.sh <ip-with-dashes>.sslip.io"
ssh ubuntu@<ip> "nano /opt/triagecrew/.env"        # paste your Gemini key after GEMINI_API_KEY=
```
`.env` gets a random database password and login key; it never leaves the VM.

Optional, for the worker (the API and console run without it): copy the GUIDE evidence files (about 180 MB).
```powershell
ssh ubuntu@<ip> "mkdir -p /opt/triagecrew/data/processed /opt/triagecrew/data/attack"
scp data/processed/evidence_live.parquet data/processed/evidence_history.parquet ubuntu@<ip>:/opt/triagecrew/data/processed/
scp data/attack/enterprise-attack.json ubuntu@<ip>:/opt/triagecrew/data/attack/
```

## 3. Let GitHub deploy (you, once)
1. Make a deploy key on your PC (no passphrase) and allow it on the VM:
   ```powershell
   ssh-keygen -t ed25519 -N '""' -f $HOME\.ssh\triagecrew_deploy
   type $HOME\.ssh\triagecrew_deploy.pub | ssh ubuntu@<ip> "cat >> ~/.ssh/authorized_keys"
   ssh-keyscan -t ed25519 <ip>
   ```
2. GitHub repo → Settings → Secrets and variables → Actions:
   - Secrets: `VM_HOST` = the IP, `VM_USER` = `ubuntu`, `VM_SSH_KEY` = contents of `triagecrew_deploy` (the private
     file), `VM_KNOWN_HOSTS` = the `ssh-keyscan` output line.
   - Variables: `DOMAIN` = `<ip-with-dashes>.sslip.io`, `DEPLOY_ENABLED` = `true`.
3. Actions → deploy → Run workflow (main). Then open `https://<DOMAIN>/`.

## 4. Use it
- Tokens for people: `ssh ubuntu@<ip> "cd /opt/triagecrew && docker compose exec api python -m triagecrew.api.token_cli --sub alice --role approver"`
- Feed incidents: `docker compose exec worker python -m triagecrew.replay --limit 200 --speed 1` (on the VM).
- Uptime: the `uptime` workflow checks `https://<DOMAIN>/api/healthz` every hour; `python scripts/uptime_report.py --hours 72`
  writes `results/phase3/uptime.json`.
- Roll back: Actions → deploy → Run workflow with an older commit.
