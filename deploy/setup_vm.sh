#!/bin/sh
# One-time setup of a fresh Ubuntu 24.04 VM (Oracle Always Free, Ampere A1).
#   sh setup_vm.sh <public hostname>      e.g. sh setup_vm.sh 140-238-1-2.sslip.io
set -eu
DOMAIN="${1:?usage: sh setup_vm.sh <public hostname, e.g. 140-238-1-2.sslip.io>}"
APP=/opt/triagecrew

# Docker Engine + Compose plugin from Docker's own apt repository
sudo apt-get update
sudo apt-get install -y ca-certificates curl rsync openssl netfilter-persistent
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo "$VERSION_CODENAME") stable" \
  | sudo tee /etc/apt/sources.list.d/docker.list > /dev/null
sudo apt-get update
sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-compose-plugin
sudo usermod -aG docker "$USER"

# Oracle's Ubuntu image rejects everything except SSH: allow HTTP (certificate check) and HTTPS
sudo iptables -C INPUT -p tcp --dport 80 -j ACCEPT 2>/dev/null || sudo iptables -I INPUT 1 -p tcp --dport 80 -j ACCEPT
sudo iptables -C INPUT -p tcp --dport 443 -j ACCEPT 2>/dev/null || sudo iptables -I INPUT 1 -p tcp --dport 443 -j ACCEPT
sudo netfilter-persistent save

# App folder and secrets (random database password and login key; readable by this user only)
sudo mkdir -p "$APP" && sudo chown "$USER" "$APP"
if [ ! -f "$APP/.env" ]; then
  umask 077
  printf 'POSTGRES_PASSWORD=%s\nTRIAGECREW_JWT_KEY=%s\nDOMAIN=%s\nGEMINI_API_KEY=\nGEMINI_MODEL=gemini-3.5-flash-lite\n' \
    "$(openssl rand -hex 24)" "$(openssl rand -hex 32)" "$DOMAIN" > "$APP/.env"
fi
echo "Done. Next: put your Gemini key in $APP/.env (nano $APP/.env), then log out and back in."
