#!/usr/bin/env bash
# Poster session: the app in demo mode (no shared history) and a public
# address through ngrok, with the laptop kept awake. Stop with Ctrl+C.
#
#   web/demo.sh unsmooth-padded-cadmium.ngrok-free.dev   (our domain)
#
# One-time setup in web/README.md ("Poster session").
set -euo pipefail
cd "$(dirname "$0")/.."
domain=${1:?usage: web/demo.sh <your ngrok static domain>}

pixi run -e web demo &
app=$!
trap 'kill "$app" 2>/dev/null || true' EXIT

# Wait for the app before opening the tunnel.
until curl -sf http://127.0.0.1:8000/api/config >/dev/null; do
  kill -0 "$app" 2>/dev/null || { echo "the app did not start" >&2; exit 1; }
  sleep 1
done
echo "App up: http://127.0.0.1:8000  ·  public: https://$domain"

systemd-inhibit --what=idle:sleep:handle-lid-switch --why="Poster demo" \
  ngrok http --url="$domain" 8000
