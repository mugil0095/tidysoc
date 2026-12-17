variable "kubeconfig" {
  description = "Path to the kubeconfig of the target cluster."
  type        = string
  default     = "~/.kube/config"
}

variable "namespace" {
  type    = string
  default = "triagecrew"
}

variable "image_repository" {
  type    = string
  default = "triagecrew"
}

variable "image_tag" {
  type    = string
  default = "local"
}

variable "revision" {
  description = "Pod annotation; change it to force a rolling upgrade."
  type        = string
  default     = "1"
}

variable "service_type" {
  type    = string
  default = "ClusterIP"
}

variable "node_port" {
  description = "Used only when service_type is NodePort."
  type        = number
  default     = null
}
