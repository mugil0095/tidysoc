locals {
  alerts = yamldecode(file("${path.module}/../../monitoring/alerts.yml"))
  rules  = flatten([for g in local.alerts.groups : g.rules])
  # alerts.yml and the dashboard say job="triagecrew", as in a Prometheus of your own. Grafana Cloud puts the scrape
  # job's name in `scrape_job` instead (its `job` is "integrations/metrics_endpoint/<id>-...", seen live 2026-12-18).
  selector = "scrape_job=\"triagecrew\""
}

resource "grafana_connections_metrics_endpoint_scrape_job" "triagecrew" {
  stack_id                    = var.stack_id
  name                        = "triagecrew"
  enabled                     = true
  url                         = "${var.space_url}/api/metrics"
  authentication_method       = "bearer"
  authentication_bearer_token = var.metrics_token
  scrape_interval_seconds     = 60
}

resource "grafana_folder" "triagecrew" {
  title = "triagecrew"
}

resource "grafana_dashboard" "triagecrew" {
  folder      = grafana_folder.triagecrew.uid
  config_json = replace(file("${path.module}/../../monitoring/dashboard.json"), "job=\\\"triagecrew\\\"", replace(local.selector, "\"", "\\\""))
  overwrite   = true
}

resource "grafana_contact_point" "email" {
  name = "triagecrew-email"

  email {
    addresses = [var.alert_email]
  }
}

# The rules have one source, alerts.yml (promtool tests it in CI). Grafana-managed rules fire when the condition is
# non-zero, but a Prometheus rule expression filters: it returns a series only while the problem holds, and the value
# can be 0 (`up == 0` returns 0). So A turns "a series came back" into 1 with `(expr) * 0 + 1`, B takes the last value,
# C fires on > 0. An empty result is the healthy state: no_data_state = "OK". If the query itself fails (data source
# down, bad token) the rule goes to Error and Grafana sends its error alert to the same contact point, so a broken
# monitor is not silent: exec_err_state = "Error".
resource "grafana_rule_group" "triagecrew" {
  name             = "triagecrew"
  folder_uid       = grafana_folder.triagecrew.uid
  interval_seconds = 60

  dynamic "rule" {
    for_each = local.rules
    content {
      name           = rule.value.alert
      for            = rule.value.for
      condition      = "C"
      no_data_state  = "OK"
      exec_err_state = "Error"
      labels         = rule.value.labels
      annotations    = rule.value.annotations

      data {
        ref_id         = "A"
        datasource_uid = var.prometheus_datasource_uid
        relative_time_range {
          from = 600
          to   = 0
        }
        model = jsonencode({
          refId   = "A"
          expr    = "(${replace(rule.value.expr, "job=\"triagecrew\"", local.selector)}) * 0 + 1"
          instant = true
          range   = false
        })
      }

      data {
        ref_id         = "B"
        datasource_uid = "-100"
        relative_time_range {
          from = 600
          to   = 0
        }
        model = jsonencode({
          refId      = "B"
          type       = "reduce"
          datasource = { type = "__expr__", uid = "-100" }
          expression = "A"
          reducer    = "last"
          settings   = { mode = "dropNN" }
        })
      }

      data {
        ref_id         = "C"
        datasource_uid = "-100"
        relative_time_range {
          from = 600
          to   = 0
        }
        model = jsonencode({
          refId      = "C"
          type       = "threshold"
          datasource = { type = "__expr__", uid = "-100" }
          expression = "B"
          conditions = [{ evaluator = { type = "gt", params = [0] } }]
        })
      }

      # Per-rule routing: the account's notification policy tree is left alone.
      notification_settings {
        contact_point = grafana_contact_point.email.name
      }
    }
  }
}
