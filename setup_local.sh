#!/usr/bin/env bash
set -euo pipefail

PYTHON=/opt/homebrew/bin/python3.12
VENV=.venv

echo "==> Checking Python..."
$PYTHON --version

echo "==> Creating virtual environment..."
$PYTHON -m venv $VENV

echo "==> Activating venv and installing dependencies..."
$VENV/bin/pip install --upgrade pip -q
$VENV/bin/pip install -r requirements-local.txt

echo "==> Starting infrastructure (Weaviate + Redis)..."
docker compose -f infra/docker/docker-compose.local.yml up -d

echo "==> Waiting for services to be healthy..."
for service in weaviate redis; do
  echo -n "  Waiting for $service..."
  for i in $(seq 1 30); do
    if docker compose -f infra/docker/docker-compose.local.yml ps "$service" \
        | grep -q "healthy"; then
      echo " ready"
      break
    fi
    sleep 2
    echo -n "."
  done
done

echo ""
echo "==> Setup complete!"
echo ""
echo "Next steps:"
echo "  1. Copy .env.example to .env and add your OPENAI_API_KEY"
echo "  2. Run: source .venv/bin/activate && uvicorn api.main:app --reload"
echo "  3. Open: http://localhost:8000/docs"
