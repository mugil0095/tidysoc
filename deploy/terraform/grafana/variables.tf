variable "grafana_url" {
  description = "Root URL of your Grafana Cloud stack, like https://NAME.grafana.net (Grafana Cloud portal -> your stack -> Grafana -> Details)."
  type        = string
  sensitive   = true
}

variable "grafana_auth" {
  description = "Token of a Grafana service account with the Admin role (in your stack: Administration -> Users and access -> Service accounts -> Add token)."
  type        = string
  sensitive   = true
}

variable "stack_id" {
  description = "Numeric ID of the stack (Grafana Cloud portal -> your stack -> Details -> Stack ID)."
  type        = string
}

variable "connections_api_url" {
  description = "Connections API URL of the stack (portal -> your stack -> Details -> Connections API URL, or the grafana_cloud_stack data source attribute connections_api_url)."
  type        = string
  sensitive   = true
}

variable "connections_api_token" {
  description = "Access policy token with the scopes integration-management:read, integration-management:write and stacks:read for this stack (portal -> Security -> Access policies -> Add token)."
  type        = string
  sensitive   = true
}

variable "metrics_token" {
  description = "The same value as the Space secret METRICS_TOKEN; Grafana sends it as the bearer token when it scrapes."
  type        = string
  sensitive   = true
}

variable "alert_email" {
  description = "Address that receives the alert emails."
  type        = string
  sensitive   = true
}

variable "space_url" {
  description = "Base URL of the Space; /api/metrics is appended."
  type        = string
  default     = "https://mugil3007-triagecrew.hf.space"
}

variable "prometheus_datasource_uid" {
  description = "UID of the stack's hosted Prometheus data source. Grafana Cloud stacks create it with the UID grafanacloud-prom; change it only if yours differs (Connections -> Data sources)."
  type        = string
  default     = "grafanacloud-prom"
}

variable "job_label" {
  description = "Value of the `job` label on the scraped series. alerts.yml and the dashboard select job=\"triagecrew\"; if your stack labels the series differently (check in Explore with up), set it here."
  type        = string
  default     = "triagecrew"
}
