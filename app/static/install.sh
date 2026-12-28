#!/usr/bin/env bash
set -euo pipefail

# Project Tiara — One-Command Self-Host Installer (Linux / macOS)
# Usage: curl -fsSL https://demo.tiara-ai.xyz/install.sh | bash

BOLD='\033[1m'
ROSE='\033[38;5;204m'
DIM='\033[2m'
GREEN='\033[32m'
RESET='\033[0m'

echo ""
echo -e "${ROSE}${BOLD}  ♛ Project Tiara — Self-Host Installer${RESET}"
echo -e "${DIM}  Your own local AI Chief of Staff in ~2 minutes.${RESET}"
echo ""

if ! command -v docker >/dev/null 2>&1; then
  echo -e "${ROSE}Docker is required.${RESET} Install Docker Desktop or run:"
  echo "  curl -fsSL https://get.docker.com | sh"
  exit 1
fi

if ! docker compose version >/dev/null 2>&1; then
  echo -e "${ROSE}Docker Compose v2 is required.${RESET} Update Docker and re-run."
  exit 1
fi

INSTALL_DIR="${TIARA_DIR:-$HOME/tiara}"
mkdir -p "$INSTALL_DIR"
cd "$INSTALL_DIR"

# Interactive setup (reads from /dev/tty so `curl ... | bash` works cleanly!)
read -rp "Your first name [Alex]: " OWNER_NAME </dev/tty || true
OWNER_NAME="${OWNER_NAME:-Alex}"

read -rp "Login username [owner]: " OWNER_USERNAME </dev/tty || true
OWNER_USERNAME="${OWNER_USERNAME:-owner}"

read -rsp "Login password (min 6 chars) [tiara2026]: " OWNER_PASSWORD </dev/tty || true
echo ""
OWNER_PASSWORD="${OWNER_PASSWORD:-tiara2026}"

read -rp "Optional Gmail for Email Diadem (Enter to skip): " EMAIL_USERNAME </dev/tty || true
EMAIL_PASSWORD=""
SMTP_HOST=""
if [ -n "${EMAIL_USERNAME:-}" ]; then
  SMTP_HOST="smtp.gmail.com"
  read -rsp "Gmail 16-char App Password: " EMAIL_PASSWORD </dev/tty || true
  echo ""
fi

read -rp "Optional trained .gguf URL from your WhatsApp export (Enter for qwen3:8b): " CUSTOM_GGUF_URL </dev/tty || true
MODEL_NAME="qwen3:8b"
if [ -n "${CUSTOM_GGUF_URL:-}" ]; then
  MODEL_NAME="tiara-custom"
fi

rand_hex() {
  if command -v openssl >/dev/null 2>&1; then
    openssl rand -hex 24
  else
    python3 -c 'import secrets; print(secrets.token_hex(24))' 2>/dev/null || date +%s%N | sha256sum | cut -c1-48
  fi
}

JWT_SECRET="$(rand_hex)"
PG_PASS="$(rand_hex | cut -c1-24)"
WAHA_KEY="$(rand_hex | cut -c1-24)"
WAHA_HOOK="$(rand_hex | cut -c1-24)"

cat > "$INSTALL_DIR/.env" <<EOF
OWNER_NAME=${OWNER_NAME}
OWNER_USERNAME=${OWNER_USERNAME}
OWNER_PASSWORD=${OWNER_PASSWORD}
JWT_SECRET_KEY=${JWT_SECRET}
POSTGRES_USER=tiara
POSTGRES_PASSWORD=${PG_PASS}
POSTGRES_DB=tiara
WAHA_TIARA_API_KEY=${WAHA_KEY}
WAHA_WEBHOOK_SECRET=${WAHA_HOOK}
SMTP_HOST=${SMTP_HOST}
SMTP_PORT=587
EMAIL_USERNAME=${EMAIL_USERNAME}
EMAIL_PASSWORD=${EMAIL_PASSWORD}
EOF

cat > "$INSTALL_DIR/docker-compose.yml" <<'EOF'
services:
  postgres:
    image: pgvector/pgvector:pg16
    restart: unless-stopped
    environment:
      POSTGRES_USER: ${POSTGRES_USER:-tiara}
      POSTGRES_PASSWORD: ${POSTGRES_PASSWORD}
      POSTGRES_DB: ${POSTGRES_DB:-tiara}
    volumes:
      - tiara_pg:/var/lib/postgresql/data
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U ${POSTGRES_USER:-tiara} -d ${POSTGRES_DB:-tiara}"]
      interval: 10s
      timeout: 5s
      retries: 5

  redis:
    image: redis:7-alpine
    restart: unless-stopped

  ollama:
    image: ollama/ollama:latest
    restart: unless-stopped
    volumes:
      - tiara_ollama:/root/.ollama

  waha:
    image: devlikeapro/waha:latest
    restart: unless-stopped
    ports:
      - "3000:3000"
    environment:
      WHATSAPP_DEFAULT_ENGINE: NOWEB
      WAHA_API_KEY: ${WAHA_TIARA_API_KEY}
      WAHA_DASHBOARD_USERNAME: ${OWNER_USERNAME}
      WAHA_DASHBOARD_PASSWORD: ${OWNER_PASSWORD}
    volumes:
      - tiara_waha:/app/.sessions

  backend:
    build:
      context: https://github.com/demnzy/tiara-backend.git#main
    restart: unless-stopped
    ports:
      - "8000:8000"
    environment:
      OWNER_NAME: ${OWNER_NAME}
      OWNER_USERNAME: ${OWNER_USERNAME}
      OWNER_PASSWORD: ${OWNER_PASSWORD}
      JWT_SECRET_KEY: ${JWT_SECRET_KEY}
      DATABASE_URL: postgresql+asyncpg://${POSTGRES_USER:-tiara}:${POSTGRES_PASSWORD}@postgres:5432/${POSTGRES_DB:-tiara}
      REDIS_URL: redis://redis:6379/0
      OLLAMA_BASE_URL: http://ollama:11434/v1
      OLLAMA_API_KEY: ollama
      VOICE_MODEL_NAME: qwen3:8b
      AGENT_MODEL_NAME: qwen3:8b
      WAHA_TIARA_URL: http://waha:3000
      WAHA_TIARA_API_KEY: ${WAHA_TIARA_API_KEY}
      WAHA_WEBHOOK_SECRET: ${WAHA_WEBHOOK_SECRET}
      SMTP_HOST: ${SMTP_HOST:-}
      SMTP_PORT: ${SMTP_PORT:-587}
      EMAIL_USERNAME: ${EMAIL_USERNAME:-}
      EMAIL_PASSWORD: ${EMAIL_PASSWORD:-}
    depends_on:
      postgres:
        condition: service_healthy
      redis:
        condition: service_started

volumes:
  tiara_pg:
  tiara_ollama:
  tiara_waha:
EOF

echo ""
echo -e "${DIM}Starting your Tiara stack in ${INSTALL_DIR}…${RESET}"
docker compose up -d

if [ -n "${CUSTOM_GGUF_URL:-}" ]; then
  echo -e "${DIM}Downloading your custom trained .gguf and registering in Ollama…${RESET}"
  curl -fsSL "$CUSTOM_GGUF_URL" -o "$INSTALL_DIR/custom.gguf"
  docker compose cp "$INSTALL_DIR/custom.gguf" ollama:/tmp/custom.gguf
  docker compose exec -T ollama sh -c 'printf "FROM /tmp/custom.gguf\nPARAMETER num_ctx 4096\n" > /tmp/Modelfile && ollama create tiara-custom -f /tmp/Modelfile'
else
  echo -e "${DIM}Pulling local qwen3:8b model into Ollama (first run only)…${RESET}"
  docker compose exec -T ollama ollama pull qwen3:8b || true
fi

echo ""
echo -e "${GREEN}${BOLD}✓ Your personal Tiara is live!${RESET}"
echo ""
echo -e "  ${BOLD}Server URL:${RESET}      http://localhost:8000"
echo -e "  ${BOLD}WhatsApp QR:${RESET}     http://localhost:3000/dashboard  (login: ${OWNER_USERNAME})"
echo -e "  ${BOLD}Config folder:${RESET}   ${INSTALL_DIR}"
echo ""
echo -e "${DIM}Next: point the open-source Flutter App or Chrome Extension to http://localhost:8000 (or your domain).${RESET}"
echo ""
