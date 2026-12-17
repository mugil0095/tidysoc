output "namespace" {
  value = kubernetes_namespace_v1.this.metadata[0].name
}

output "release_name" {
  value = helm_release.triagecrew.name
}

output "metrics_token" {
  value     = random_password.metrics_token.result
  sensitive = true
}
