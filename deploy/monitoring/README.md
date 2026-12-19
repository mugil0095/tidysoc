# Monitoring

Everything here is in open formats: `/api/metrics` (Prometheus text), `alerts.yml` (Prometheus rules) and
`dashboard.json` (Grafana). Use whichever fits; the app runs without any of it.

## Your own copy: open source Prometheus and Grafana
No account, no trial. In `.env` (see `.env.example`) set `METRICS_TOKEN` to any random string, then:
```
docker compose --profile monitoring up -d
```
- Grafana: http://localhost:3000, Dashboards -> triagecrew. First login `admin` / `admin`, then it asks for your own
  password.
- Prometheus: http://localhost:9090, the six alert rules are under Alerts.
- Both answer only on this machine. Alerts show on those pages; to be emailed, add your own contact point in Grafana or an
  Alertmanager.

# The live Space: Grafana Cloud (free plan)

`deploy/terraform/grafana/` creates, in your Grafana Cloud stack: a scrape job for `<Space>/api/metrics` (every 60 s,
bearer token), the dashboard `dashboard.json`, the six alert rules of `alerts.yml` (one source, also tested by
promtool in CI) and an email contact point. CI only runs `fmt`, `init` and `validate`; nothing is applied for you.
All commands run from the repo root.

**Before turning the scrape on, and again a day later, check Neon's usage page** (compute and network transfer; the free
plan gives 100 CU-hours and 5 GB a month). A scrape reads the database only if something else has used it since the last
one, and drift at most once an hour, so the jobs, cases and drift panels can be up to 30 minutes old while nobody uses
the app; the worker, model and request panels are always live. If compute hours still climb by about 6 a day (0.25 CU
around the clock), the database is not sleeping: turn the scrape job off and find out what keeps it awake.

Only the owner of a hosted Space without a server of their own needs this part. A new Grafana Cloud account starts with a 14-day trial; no card is needed, and it can go on
with the free plan afterwards.

## One-time steps (you)
1. Install Terraform 1.6 or newer: `winget install --id Hashicorp.Terraform --exact`.
2. Create an account at grafana.com. From the portal -> your stack -> Grafana -> Details, note the **Url**, the
   **Instance ID** (= stack ID) and the **region** (like `prod-ap-south-1`).
3. Run the script; it asks for each token in a hidden prompt, so leave it waiting while you make them:
   ```powershell
   powershell -ExecutionPolicy Bypass -File deploy\monitoring\apply.ps1 -GrafanaUrl https://NAME.grafana.net -StackId ID -Region REGION -Email you@example.com
   ```
   - **1/3** In your Grafana: Administration -> Users and access -> Service accounts -> add one with role **Admin** -> add
     a token (`glsa_...`).
   - **2/3** In the portal: Security -> Access policies -> create one with the additional scopes
     `integration-management:read`, `integration-management:write` and `stacks:read` -> add a token (`glc_...`).
   - **3/3** Press Enter: the script makes the scrape token and puts it in the clipboard. Save it as the Space **secret**
     (not variable) `METRICS_TOKEN`; the Space restarts by itself.
   - Check `Plan: 5 to add, 0 to change, 0 to destroy.`, then type `yes`.
4. A few minutes later, in Grafana -> Explore -> data source `grafanacloud-NAME-prom` -> Code, run `up`. One row must carry
   `scrape_job="triagecrew"` with the value 1. **If it does not, do not trust the alerts**: `TriagecrewDown` also fires
   when that series is missing, so it would email you for an app that is up. The label is set in `main.tf` (`selector`).
5. Alerting -> Contact points -> `triagecrew-email` -> Test. The dashboard is under Dashboards -> triagecrew.
6. To prove a real alert, disable the scrape job (Connections -> Add new connection -> Metrics Endpoint) for about 15
   minutes, wait for the `TriagecrewDown` email, and **enable it again**.

After changing `alerts.yml` or `dashboard.json`: the same command with `-AlertsOnly` asks for token 1 alone.
After a new app address (`-SpaceUrl`) or a new `METRICS_TOKEN`: `-ScrapeOnly` asks for tokens 2 and 3.
To remove everything: the same command with `-Destroy`, then delete the tokens and the Space secret. Deleting the stack in
the portal does it too. The app is not touched.

## Notes
- Local state (`terraform.tfstate`) contains the tokens in plain text. It is git-ignored (`*.tfstate*`, `*.tfvars`,
  `.terraform/`); keep the folder private. Where Terraform runs for good is your choice; the default is local state.
- Alert rules: each Prometheus expression returns a series only while the problem holds, so Grafana's copy is
  `(expr) * 0 + 1 > 0`; an empty result = healthy (`TriagecrewDown` turns a missing `up` series into a
  result). A failing query puts the rule in Error and emails you.
