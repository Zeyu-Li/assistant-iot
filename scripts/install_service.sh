#!/usr/bin/env bash
# Start the assistant at boot (Linux): installs systemd user units for the decision server
# and `assistant listen`, and turns on lingering so they start without anyone logging in.
#
#   scripts/install_service.sh [profile]      default profile: jetson
#
# Run `poetry install` and scripts/run_openjev.sh once by hand first: the first run of the
# decision server downloads 3.5 GB. Ollama runs as its own system service.
set -euo pipefail

profile="${1:-jetson}"
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
units="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"

cd "$repo"   # profiles and model paths are relative to the repo
[[ -x .venv/bin/assistant ]] || { echo "run 'poetry install' in $repo first" >&2; exit 1; }
.venv/bin/assistant --profile "$profile" doctor || \
  echo "doctor reported failures; the service will keep restarting until they are fixed" >&2

mkdir -p "$units"
for unit in assistant-decision.service assistant.service; do
  sed -e "s|@REPO@|$repo|g" -e "s|@PROFILE@|$profile|g" "deploy/systemd/$unit" > "$units/$unit"
done

sudo loginctl enable-linger "$USER"
systemctl --user daemon-reload
systemctl --user enable --now assistant-decision.service assistant.service
echo "Installed. Logs: journalctl --user -u assistant -f"
