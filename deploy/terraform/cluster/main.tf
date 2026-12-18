# Passwords are URL-safe (special = false): the chart builds DATABASE_URL by plain substitution.
resource "random_password" "jwt_key" {
  length  = 48
  special = false
}

resource "random_password" "postgres" {
  length  = 32
  special = false
}

resource "random_password" "metrics_token" {
  length  = 32
  special = false
}

resource "kubernetes_namespace_v1" "this" {
  metadata {
    name = var.namespace
  }
}

# Name must match the chart's `existingSecret` default.
resource "kubernetes_secret_v1" "triagecrew" {
  metadata {
    name      = "triagecrew-secrets"
    namespace = kubernetes_namespace_v1.this.metadata[0].name
  }

  data = {
    TRIAGECREW_JWT_KEY = random_password.jwt_key.result
    POSTGRES_PASSWORD  = random_password.postgres.result
    METRICS_TOKEN      = random_password.metrics_token.result
  }
}

resource "helm_release" "triagecrew" {
  name      = "triagecrew"
  chart     = "${path.module}/../../helm/triagecrew"
  namespace = kubernetes_namespace_v1.this.metadata[0].name

  wait    = true
  atomic  = false # CI inspects failures
  timeout = 600

  values = [yamlencode({
    image = {
      repository = var.image_repository
      tag        = var.image_tag
    }
    existingSecret = kubernetes_secret_v1.triagecrew.metadata[0].name
    podAnnotations = {
      revision = var.revision
    }
    service = merge(
      { type = var.service_type },
      var.node_port == null ? {} : { nodePort = var.node_port },
    )
  })]
}
