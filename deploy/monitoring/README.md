# Monitoring the live Space with Grafana Cloud (free tier)

`deploy/terraform/grafana/` creates, in your Grafana Cloud stack: a scrape job for `<Space>/api/metrics` (every 60 s,
bearer token), the dashboard `dashboard.json`, the six alert rules of `alerts.yml` (one source, also tested by
promtool in CI) and an email contact point. CI only runs `fmt`, `init` and `validate`; nothing is applied for you.
All commands run from the repo root.

**Before turning the scrape on, and again a day later, check Neon's usage page** (compute and network transfer; the free
plan gives 100 CU-hours and 5 GB a month). A scrape reads the database only if something else has used it since the last
one, and drift at most once an hour, so the jobs, cases and drift panels can be up to 30 minutes old while nobody uses
the app; the worker, model and request panels are always live. If compute hours still climb by about 6 a day (0.25 CU
around the clock), the database is not sleeping: turn the scrape job off and find out what keeps it awake.

## One-time steps (you)
1. Install Terraform 1.6 or newer (not on this PC yet). PowerShell: `winget install Hashicorp.Terraform`, then open a
   new window and check `terraform version`.
2. Create a free account at grafana.com (Grafana Cloud). Note the stack's **Stack ID**, **Grafana URL**
   (`https://NAME.grafana.net`) and **Connections API URL** (portal -> your stack -> Details).
3. In the stack: Administration -> Users and access -> Service accounts -> create one with role **Admin** -> add a token.
   This is `grafana_auth`.
4. In the portal: Security -> Access policies -> create a policy for the stack with scopes
   `integration-management:read`, `integration-management:write` and `stacks:read`, add a token. This is
   `connections_api_token`.
5. Make a scrape token and set it as the Space secret `METRICS_TOKEN` (Space -> Settings -> Variables and secrets):
   `python -c "import secrets; print(secrets.token_urlsafe(32))"`. Paste it into the Space secret form and into step 6;
   never put it in a file or a chat. Restart the Space.
6. Set the variables in one PowerShell window. `Read-Host` prompts for each value, so no secret lands in the shell
   history (or in a file):
   ```powershell
   $env:TF_VAR_grafana_url = Read-Host "Grafana URL"
   $env:TF_VAR_stack_id = Read-Host "Stack ID"
   $env:TF_VAR_connections_api_url = Read-Host "Connections API URL"
   $env:TF_VAR_alert_email = Read-Host "Alert email"
   $env:TF_VAR_grafana_auth = Read-Host "Service account token"
   $env:TF_VAR_connections_api_token = Read-Host "Access policy token"
   $env:TF_VAR_metrics_token = Read-Host "METRICS_TOKEN"
   ```
   Bash form: `read -rs TF_VAR_grafana_auth; export TF_VAR_grafana_auth`, the same for each variable.
   Close the window when you are done: the values live only in it.
7. Create the scrape job and check the label **before trusting any alert**:
   ```powershell
   terraform -chdir=deploy/terraform/grafana init
   terraform -chdir=deploy/terraform/grafana apply
   ```
   Grafana's documentation says the scrape job's name (`triagecrew`) becomes the `job` label, but another of its guides
   names the label `scrape_job`, so check: wait a few minutes, then in Grafana Explore run `up` and look at the series.
   It must carry `job="triagecrew"`. **If it does not, the alerts are not right yet**: `TriagecrewDown` also fires when
   `up{job="triagecrew"}` has no series, so it would email you for an app that is up, and the uptime panel stays empty.
   - Another `job` value: `$env:TF_VAR_job_label = '<the value you saw>'` and run `apply` again. Re-check
     `up{job="<value>"}` returns data.
   - No `up` series with a `job` label for this scrape: `job_label` cannot fix that. The `up` selectors in `alerts.yml`
     and `dashboard.json` must then name the series Grafana does write.

   Only then rely on the alerts.
8. Open the dashboard `triagecrew` (URL printed as `dashboard_url`); the panels should show data. Then Alerting ->
   Contact points -> `triagecrew-email` -> Test.

## Notes
- Local state (`terraform.tfstate`) contains the tokens in plain text. It is git-ignored (`*.tfstate*`, `*.tfvars`,
  `.terraform/`); keep the folder private. Where Terraform runs for good is your choice; the default is local state.
- Alert rules: each Prometheus expression returns a series only while the problem holds, so Grafana's copy is
  `(expr) * 0 + 1 > 0`; an empty result = healthy (`TriagecrewDown` turns a missing `up` series into a
  result). A failing query puts the rule in Error and emails you.
- Remove everything: `terraform -chdir=deploy/terraform/grafana destroy` (needs the same variables set).
