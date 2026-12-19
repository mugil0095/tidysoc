# Creates or updates the Grafana Cloud monitoring of the live Space (see README.md next to this file).
#   .\deploy\monitoring\apply.ps1 -GrafanaUrl https://NAME.grafana.net -StackId 123 -Region prod-xx-1 -Email you@example.com
# Tokens are asked for in hidden prompts and live only in this run: not in the history, not in a file you would share.
# (Terraform's local state does hold them in plain text: deploy/terraform/grafana/terraform.tfstate, git-ignored.)
param(
    [Parameter(Mandatory)][string]$GrafanaUrl,
    [Parameter(Mandatory)][string]$StackId,
    [Parameter(Mandatory)][string]$Region,      # portal -> your stack -> Grafana -> Details -> "cluster / region"
    [Parameter(Mandatory)][string]$Email,
    [string]$SpaceUrl = "https://mugil3007-tidysoc.hf.space",
    [switch]$PlanOnly,
    [switch]$AlertsOnly,  # update only the dashboard and the alert rules: asks for token 1 alone
    [switch]$ScrapeOnly,  # update only the scrape job, e.g. after a new address or METRICS_TOKEN: asks for tokens 2 and 3
    [switch]$Destroy      # removes everything this script made in Grafana; the app itself is not touched
)
$ErrorActionPreference = "Stop"
$dir = Join-Path $PSScriptRoot "..\terraform\grafana" | Resolve-Path

# a terraform installed by winget a moment ago is not in this window's PATH yet
$env:Path = [Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [Environment]::GetEnvironmentVariable("Path", "User") + ";" + $env:Path
if (-not (Get-Command terraform -ErrorAction SilentlyContinue)) { throw "terraform not found: winget install --id Hashicorp.Terraform --exact" }

function Read-Secret([string]$Prompt) {
    $s = Read-Host $Prompt -AsSecureString
    $p = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($s)
    try { [Runtime.InteropServices.Marshal]::PtrToStringBSTR($p).Trim() } finally { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($p) }
}
function Invoke-Terraform { & terraform "-chdir=$dir" @args; if ($LASTEXITCODE) { throw "terraform $($args[0]) failed" } }

$secrets = "TF_VAR_grafana_auth", "TF_VAR_connections_api_token", "TF_VAR_metrics_token"
try {
    $env:TF_VAR_grafana_url = $GrafanaUrl.TrimEnd("/")
    $env:TF_VAR_stack_id = $StackId
    $env:TF_VAR_connections_api_url = "https://connections-api-$Region.grafana.net"
    $env:TF_VAR_alert_email = $Email
    $env:TF_VAR_space_url = $SpaceUrl.TrimEnd("/")
    if ($ScrapeOnly) { $env:TF_VAR_grafana_auth = "unused" }  # the dashboard and the alerts are left alone
    if (-not $env:TF_VAR_grafana_auth) { $env:TF_VAR_grafana_auth = Read-Secret "1/3 Service account token (starts with glsa_)" }
    if ($AlertsOnly) { $env:TF_VAR_connections_api_token = "unused"; $env:TF_VAR_metrics_token = "unused" }  # the scrape job is left alone
    if (-not $env:TF_VAR_connections_api_token) { $env:TF_VAR_connections_api_token = Read-Secret "2/3 Access policy token (starts with glc_)" }
    if ($Destroy) { $env:TF_VAR_metrics_token = "unused" }  # nothing is scraped any more
    if (-not $env:TF_VAR_metrics_token) {
        $env:TF_VAR_metrics_token = Read-Secret "3/3 METRICS_TOKEN of the Space (press Enter to make a new one)"
        if (-not $env:TF_VAR_metrics_token) {
            $bytes = New-Object byte[] 32
            $rng = [Security.Cryptography.RandomNumberGenerator]::Create(); $rng.GetBytes($bytes); $rng.Dispose()
            $env:TF_VAR_metrics_token = [Convert]::ToBase64String($bytes).TrimEnd("=").Replace("+", "-").Replace("/", "_")
            Set-Clipboard $env:TF_VAR_metrics_token
            Write-Host "`nA new token is in your clipboard (not shown). Save it as the Space secret METRICS_TOKEN:"
            Write-Host "  Space -> Settings -> Variables and secrets -> New secret -> name METRICS_TOKEN -> paste -> Save"
            Read-Host "Press Enter once it is saved" | Out-Null
            Set-Clipboard " "
        }
    }
    if (-not ($AlertsOnly -or $Destroy)) {
        # Grafana tries the token while it saves the scrape job, and a Space restarts to pick up a new secret
        Write-Host "Waiting until the app accepts the token (a Space needs 1-3 minutes after a new secret)..."
        $end = (Get-Date).AddMinutes(10)
        while ($true) {
            try {
                Invoke-WebRequest "$env:TF_VAR_space_url/api/metrics" -UseBasicParsing -TimeoutSec 20 -Headers @{ Authorization = "Bearer $env:TF_VAR_metrics_token" } | Out-Null
                break
            } catch { $why = $_.Exception.Message }
            if ((Get-Date) -gt $end) { throw "the app still refuses the token ($why): is it saved as the Space secret METRICS_TOKEN?" }
            Start-Sleep 5
        }
        Write-Host "The app accepts it."
    }
    Invoke-Terraform init -input=false
    Invoke-Terraform validate
    $what = if ($PlanOnly) { "plan" } elseif ($Destroy) { "destroy" } else { "apply" }  # apply and destroy ask yes/no
    $only = @(  # @(): a single target must stay a list, or PowerShell passes it letter by letter
        if ($AlertsOnly) { "-target=grafana_dashboard.triagecrew"; "-target=grafana_rule_group.triagecrew" }
        if ($ScrapeOnly) { "-target=grafana_connections_metrics_endpoint_scrape_job.triagecrew" }
    )
    Invoke-Terraform $what -input=false @only
}
finally {
    $secrets + "TF_VAR_alert_email", "TF_VAR_grafana_url", "TF_VAR_space_url", "TF_VAR_stack_id", "TF_VAR_connections_api_url" |
        ForEach-Object { Remove-Item "Env:$_" -ErrorAction SilentlyContinue }
}
