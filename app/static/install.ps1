# Project Tiara — One-Command Self-Host Installer (Windows PowerShell)
# Usage: irm https://demo.tiara-ai.xyz/install.ps1 | iex

$ErrorActionPreference = "Stop"

Write-Host ""
Write-Host "  Project Tiara — Self-Host Installer" -ForegroundColor Magenta
Write-Host "  Your own local AI Chief of Staff in ~2 minutes." -ForegroundColor DarkGray
Write-Host ""

if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    Write-Host "Docker Desktop is required: https://www.docker.com/products/docker-desktop/" -ForegroundColor Red
    exit 1
}

$InstallDir = if ($env:TIARA_DIR) { $env:TIARA_DIR } else { Join-Path $HOME "tiara" }
New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
Set-Location $InstallDir

$OwnerName = Read-Host "Your first name [Alex]"
if (-not $OwnerName) { $OwnerName = "Alex" }

$OwnerUser = Read-Host "Login username [owner]"
if (-not $OwnerUser) { $OwnerUser = "owner" }

$OwnerPass = Read-Host "Login password [tiara2026]"
if (-not $OwnerPass) { $OwnerPass = "tiara2026" }

$EmailUser = Read-Host "Optional Gmail for Email Diadem (Enter to skip)"
$EmailPass = ""
$SmtpHost = ""
if ($EmailUser) {
    $SmtpHost = "smtp.gmail.com"
    $EmailPass = Read-Host "Gmail 16-char App Password"
}

function New-RandHex($bytes = 24) {
    $b = New-Object byte[] $bytes
    [System.Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($b)
    return ($b | ForEach-Object { $_.ToString("x2") }) -join ""
}

$JwtSecret = New-RandHex 24
$PgPass = New-RandHex 12
$WahaKey = New-RandHex 12
$WahaHook = New-RandHex 12

@"
OWNER_NAME=$OwnerName
OWNER_USERNAME=$OwnerUser
OWNER_PASSWORD=$OwnerPass
JWT_SECRET_KEY=$JwtSecret
POSTGRES_USER=tiara
POSTGRES_PASSWORD=$PgPass
POSTGRES_DB=tiara
WAHA_TIARA_API_KEY=$WahaKey
WAHA_WEBHOOK_SECRET=$WahaHook
SMTP_HOST=$SmtpHost
SMTP_PORT=587
EMAIL_USERNAME=$EmailUser
EMAIL_PASSWORD=$EmailPass
"@ | Set-Content -Encoding UTF8 ".env"

@'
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
'@ | Set-Content -Encoding UTF8 "docker-compose.yml"

Write-Host "Starting your Tiara stack in $InstallDir..." -ForegroundColor DarkGray
docker compose up -d

Write-Host "Pulling local qwen3:8b model into Ollama (first run only)..." -ForegroundColor DarkGray
docker compose exec -T ollama ollama pull qwen3:8b

Write-Host ""
Write-Host "Your personal Tiara is live!" -ForegroundColor Green
Write-Host "  Server URL:   http://localhost:8000"
Write-Host "  WhatsApp QR:  http://localhost:3000/dashboard (login: $OwnerUser)"
Write-Host "  Config dir:   $InstallDir"
Write-Host ""
