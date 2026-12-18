terraform {
  required_version = ">= 1.6.0, < 2.0.0"

  required_providers {
    grafana = {
      source  = "grafana/grafana"
      version = "~> 5.3"
    }
  }
}

provider "grafana" {
  url  = var.grafana_url
  auth = var.grafana_auth

  connections_api_url          = var.connections_api_url
  connections_api_access_token = var.connections_api_token
}
