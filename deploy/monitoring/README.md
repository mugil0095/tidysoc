# Monitoring the live Space with Grafana Cloud (free tier)

`deploy/terraform/grafana/` creates, in your Grafana Cloud stack: a scrape job for `<Space>/api/metrics` (every 60 s,
bearer token), the dashboard `dashboard.json`, the six alert rules of `alerts.yml` (one source, also tested by
promtool in CI) and an email contact point. CI only runs `fmt`, `init` and `validate`; nothing is applied for you.

## One-time steps (you)
1. Create a free account at grafana.com (Grafana Cloud). Note the stack's **Stack ID**, **Grafana URL**
   (`https://NAME.grafana.net`) and **Connections API URL** (portal -> your stack -> Details).
2. In the stack: Administration -> Users and access -> Service accounts -> create one with role **Admin** -> add a token.
   This is `grafana_auth`.
3. In the portal: Security -> Access policies -> create a policy for the stack with scopes `metrics:write` and
   `stacks:read`, add a token. This is `connections_api_token`.
4. Make a scrape token and set it as the Space secret `METRICS_TOKEN` (Space -> Settings -> Variables and secrets). Make
   it locally without printing it anywhere else, e.g. `python -c "import secrets; print(secrets.token_urlsafe(32))"`,
   paste it into the Space secret form and into the next step; never put it in a file or a chat. Restart the Space.
5. Export the variables in your shell (they stay out of files):
   ```
   export TF_VAR_grafana_url=...  TF_VAR_grafana_auth=...  TF_VAR_stack_id=...
   export TF_VAR_connections_api_url=...  TF_VAR_connections_api_token=...
   export TF_VAR_metrics_token=...  TF_VAR_alert_email=you@example.com
   ```
6. `cd deploy/terraform/grafana && terraform init && terraform plan && terraform apply`.
7. Check: in Grafana open the dashboard `triagecrew` (URL printed as `dashboard_url`); after a few minutes the panels
   show data. In Explore run `up` and confirm the series has `job="triagecrew"`; if it has another value, set
   `TF_VAR_job_label` to it and apply again. Then Alerting -> Contact points -> `triagecrew-email` -> Test.

## Notes
- Local state (`terraform.tfstate`) contains the tokens in plain text. It is git-ignored (`*.tfstate*`, `*.tfvars`,
  `.terraform/`); keep the folder private. Where Terraform runs for good is your choice; the default is local state.
- Alert rules: each Prometheus expression returns a series only while the problem holds, so Grafana's copy is
  `(expr) * 0 + 1 > 0`; no series = healthy. A failing query puts the rule in Error and emails you.
- Remove everything: `terraform destroy` in the same folder.
