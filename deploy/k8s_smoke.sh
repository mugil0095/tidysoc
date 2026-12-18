#!/usr/bin/env bash
# The chart on a throwaway k3s cluster (k3d), installed by Terraform: health and login, the queue surviving a Postgres
# pod delete, a rolling upgrade and a helm rollback with zero failed health checks, and Prometheus scraping the app
# with the metrics token. Writes the measured numbers to results/phase5/k8s_ci.json. Run by .github/workflows/k8s.yml.
#
# Needs docker, k3d, kubectl, helm, terraform, jq, curl, the image triagecrew:ci, and K3S_IMAGE + PROMETHEUS_CHART
# (pinned in the workflow).
set -euo pipefail
cd "$(dirname "$0")/.."
: "${K3S_IMAGE:?set K3S_IMAGE, e.g. rancher/k3s:v1.36.8-k3s1}" "${PROMETHEUS_CHART:?set PROMETHEUS_CHART}"

TF=deploy/terraform/cluster
URL=http://localhost:8080   # k3d maps host 8080 to node port 30080, the app Service
OUT=results/phase5/k8s_ci.json
TMP=$(mktemp -d)
POLLER=
cleanup() { [ -z "$POLLER" ] || kill "$POLLER" 2>/dev/null || true; rm -rf "$TMP"; }
trap cleanup EXIT

die() { echo "FAIL: $*" >&2; exit 1; }
now() { date +%s.%N; }
since() { awk -v a="$1" -v b="$(now)" 'BEGIN { printf "%.1f", b - a }'; }
put() { jq --arg k "$1" --argjson v "$2" '.[$k] = $v' "$OUT" > "$OUT.tmp" && mv "$OUT.tmp" "$OUT"; }
puts() { jq --arg k "$1" --arg v "$2" '.[$k] = $v' "$OUT" > "$OUT.tmp" && mv "$OUT.tmp" "$OUT"; }
mask() { if [ -n "${GITHUB_ACTIONS:-}" ]; then echo "::add-mask::$1"; fi; }
until_ok() {  # until_ok <tries> <pause s> <message> <command...>: dies with the last attempt's output
  local n=$1 pause=$2 msg=$3 out=
  shift 3
  for _ in $(seq "$n"); do out=$("$@" 2>&1) && return 0; sleep "$pause"; done
  die "$msg; last attempt: $(tail -n 20 <<< "$out")"
}
tf() { terraform -chdir="$TF" "$@"; }
tf_apply() {
  tf apply -auto-approve -input=false -var "kubeconfig=$HOME/.kube/config" -var image_repository=triagecrew \
    -var image_tag=ci -var service_type=NodePort -var node_port=30080 "$@"
}
healthy() { [[ $(curl -fsS --max-time 2 "$URL/api/healthz") == *'"ok":true'* ]]; }
import_image() {  # k3d 5.9.0 exits 0 even when the import into the node failed (seen 2026-12-18), so look inside the node
  k3d image import triagecrew:ci -c ci || return 1
  for _ in $(seq 10); do
    docker exec k3d-ci-server-0 crictl inspecti docker.io/library/triagecrew:ci && return 0
    sleep 1
  done
  return 1
}
app_pods() { kubectl get pods -n "$NS" -l "$APP" -o jsonpath='{.items[*].metadata.name}'; }
one_app_pod() {
  local pods
  pods=$(kubectl get pods -n "$NS" -l "$APP" --no-headers)
  echo "$pods"
  [ "$(grep -c . <<< "$pods")" -eq 1 ]
}
rolled_out() {  # the Deployment is ready and the replaced pod is gone
  kubectl rollout status "deployment/$REL" -n "$NS" --timeout=300s
  until_ok 60 2 "an old app pod is still there" one_app_pod
  until_ok 120 1 "/api/healthz not ok through the NodePort" healthy
}
post_incident() {  # prints the job id; otherwise the HTTP status and body go to stderr (never the token)
  local res code body
  res=$(curl -sS --max-time 10 -w '\n%{http_code}' -H "Authorization: Bearer $JWT" -H 'Content-Type: application/json' \
    -d '{"org_id":"1","incident_id":"2"}' "$URL/api/incidents") || true
  code=${res##*$'\n'}
  body=${res%$'\n'*}
  if [ "$code" = 200 ] && jq -re .job_id <<< "$body"; then return 0; fi
  echo "POST /api/incidents: HTTP $code, body: $body" >&2
  return 1
}
poll() {  # GET /api/healthz every 0.5 s until $TMP/stop exists; then writes "<checks> <failures>" to $TMP/counts
  local ok=0 failed=0
  while [ ! -e "$TMP/stop" ]; do
    if healthy 2>> "$TMP/poll_errors"; then ok=$((ok + 1)); else failed=$((failed + 1)); fi
    sleep 0.5
  done
  echo "$((ok + failed)) $failed" > "$TMP/counts"
}
start_poll() {
  rm -f "$TMP/stop" "$TMP/poll_errors"
  poll &
  POLLER=$!
}
stop_poll() {  # stop_poll <upgrade|rollback>: writes <name>_health_checks and _failures; dies unless all checks passed
  local checks failed
  sleep 2   # a few checks with only the new pod serving
  touch "$TMP/stop"
  wait "$POLLER"
  POLLER=
  read -r checks failed < "$TMP/counts"
  put "$1_health_checks" "$checks"
  put "$1_health_failures" "$failed"
  [ "$checks" -gt 0 ] || die "the health poller made no checks during the $1"
  [ "$failed" -eq 0 ] || die "$failed of $checks health checks failed during the $1; last errors:
$(tail -n 5 "$TMP/poll_errors" 2> /dev/null)"
}
prom() { kubectl get --raw "/api/v1/namespaces/monitoring/services/prometheus-server:80/proxy/api/v1/query?query=$1"; }
UP='up%7Bjob%3D%22triagecrew%22%7D'   # up{job="triagecrew"}
scraped() {  # prints what it saw, so a failed wait shows the last answers
  local up jobs
  up=$(prom "$UP") && echo "up: $up" && jq -e '.data.result[0].value[1] == "1"' <<< "$up" > /dev/null &&
    jobs=$(prom triagecrew_jobs) && echo "triagecrew_jobs: $jobs" && jq -e '.data.result | length > 0' <<< "$jobs"
}

mkdir -p "$(dirname "$OUT")"
jq -n --arg commit "${GITHUB_SHA:-$(git rev-parse HEAD)}" --arg date "$(date -u +%FT%TZ)" \
  '{commit: $commit, date: $date}' > "$OUT"

echo "== cluster"
t=$(now)
k3d cluster create ci --image "$K3S_IMAGE" -p "8080:30080@server:0" --wait --timeout 180s
put cluster_create_s "$(since "$t")"
puts kubernetes "$(kubectl version -o json | jq -r .serverVersion.gitVersion)"
t=$(now)
until_ok 3 5 "k3d did not import triagecrew:ci into the cluster node" import_image
put image_import_s "$(since "$t")"

echo "== terraform apply (install)"
tf init -input=false
t=$(now)
tf_apply
put terraform_apply_s "$(since "$t")"
NS=$(tf output -raw namespace)
REL=$(tf output -raw release_name)
APP="app.kubernetes.io/instance=$REL,app.kubernetes.io/component=app"
rolled_out
put healthz_ok true
code=$(curl -s -o /dev/null -w '%{http_code}' "$URL/api/status")
[ "$code" = 401 ] || die "/api/status without a token gave $code, want 401"
put status_without_token "$code"

echo "== login token from the pod, queue an incident"
JWT=$(kubectl exec -n "$NS" "deployment/$REL" -- python -m triagecrew.api.token_cli --sub ci --role admin)
mask "$JWT"
JOB=$(post_incident) || die "POST /api/incidents gave no job id"

echo "== delete the Postgres pod, restart the app: the queued job is still there"
t=$(now)
kubectl delete pod "$REL-postgres-0" -n "$NS" --timeout=120s
until_ok 40 2 "the Postgres pod is not Ready again after its delete" \
  kubectl wait --for=condition=Ready "pod/$REL-postgres-0" -n "$NS" --timeout=5s
put postgres_recreate_s "$(since "$t")"
t=$(now)
kubectl rollout restart "deployment/$REL" -n "$NS"
rolled_out
put app_restart_s "$(since "$t")"
again=$(post_incident) || die "POST /api/incidents failed after the restart"
[ "$again" = "$JOB" ] || die "the job id changed after the Postgres pod delete and app restart"
put restart_same_job true

echo "== upgrade (terraform apply -var revision=2) while polling /api/healthz every 0.5 s"
old=$(app_pods)
start_poll
t=$(now)
tf_apply -var revision=2
kubectl rollout status "deployment/$REL" -n "$NS" --timeout=300s
kubectl wait --for=delete "pod/$old" -n "$NS" --timeout=120s
put upgrade_s "$(since "$t")"
new=$(app_pods)
put upgrade_replaced_pod "$([ "$new" != "$old" ] && echo true || echo false)"
stop_poll upgrade
[ "$new" != "$old" ] || die "the upgrade did not replace the app pod"

echo "== helm rollback to revision 1, polled the same way"
start_poll
t=$(now)
helm rollback "$REL" 1 -n "$NS" --wait --timeout 5m
rolled_out
put rollback_s "$(since "$t")"
stop_poll rollback
rev=$(kubectl get "deployment/$REL" -n "$NS" -o jsonpath='{.spec.template.metadata.annotations.revision}')
[ "$rev" = 1 ] || die "the pods carry revision '$rev' after the rollback, want 1"
put rollback_ok true
again=$(post_incident) || die "POST /api/incidents failed after the rollback"
[ "$again" = "$JOB" ] || die "the job id changed after the rollback"
put rollback_same_job true

echo "== Prometheus scrapes the app with the metrics token"
token=$(tf output -raw metrics_token)
mask "$token"
cat > "$TMP/prometheus.yaml" <<EOF
alertmanager: {enabled: false}
kube-state-metrics: {enabled: false}
prometheus-node-exporter: {enabled: false}
prometheus-pushgateway: {enabled: false}
server:
  persistentVolume: {enabled: false}
extraScrapeConfigs: |
  - job_name: triagecrew
    scrape_interval: 10s
    metrics_path: /api/metrics
    authorization:
      credentials: "$token"
    static_configs:
      - targets: ["$REL.$NS.svc.cluster.local:7860"]
EOF
t=$(now)
helm install prometheus prometheus --repo https://prometheus-community.github.io/helm-charts \
  --version "$PROMETHEUS_CHART" -n monitoring --create-namespace -f "$TMP/prometheus.yaml" --wait --timeout 5m
put prometheus_install_s "$(since "$t")"
t=$(now)
until_ok 24 5 'no up{job="triagecrew"} == 1 with triagecrew_jobs samples within 2 min' scraped
put prometheus_first_scrape_s "$(since "$t")"
put prometheus_up "$(prom "$UP" | jq '.data.result[0].value[1] | tonumber')"
put prometheus_jobs_series "$(prom triagecrew_jobs | jq '.data.result | length')"

echo "== delete the cluster"
t=$(now)
k3d cluster delete ci
put cluster_delete_s "$(since "$t")"
cat "$OUT"
