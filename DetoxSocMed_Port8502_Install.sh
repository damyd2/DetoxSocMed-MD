#!/usr/bin/env bash
# Start DetoxSocMed on port 8502 without replacing research files.
set -Eeuo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
APP="$ROOT/research_dashboard.py"
VENV="$ROOT/.dashboard-venv"
UNIT=detoxsocmed-dashboard.service
CONFIG="${XDG_CONFIG_HOME:-$HOME/.config}/detoxsocmed"
UNITDIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
URL=http://127.0.0.1:8502/_stcore/health
[[ -f "$APP" ]] || { echo "Missing $APP; pull the experimental-evaluation branch first." >&2; exit 1; }
for p in "$ROOT" "$CONFIG" "$UNITDIR"; do
  [[ "$p" != *$'\n'* && "$p" != *%* && "$p" != *\"* && "$p" != *\\* ]] || { echo "Unsupported path characters." >&2; exit 1; }
done
command -v python3 >/dev/null
command -v curl >/dev/null
SYSTEMD=0
if command -v systemctl >/dev/null && systemctl --user show-environment >/dev/null 2>&1; then SYSTEMD=1; fi

# Refuse to overwrite or kill a different process already using the port.
if ! python3 - <<'PY'
import socket
with socket.socket() as sock:
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 8502))
PY
then
  if [[ "$SYSTEMD" -ne 1 ]] || ! systemctl --user is-active --quiet "$UNIT"; then
    printf 'Port 8502 is already in use. Inspect the owner before stopping it:\n  ss -ltnp | grep ":8502"\n' >&2
    exit 1
  fi
fi

if [[ ! -x "$VENV/bin/python" ]]; then python3 -m venv "$VENV"; fi
"$VENV/bin/python" -m pip install "streamlit>=1.29,<2" pandas plotly
mkdir -p "$CONFIG"
if [[ -n "${DETOXSOCMED_COLAB_URL:-}" ]]; then
  case "$DETOXSOCMED_COLAB_URL" in
    https://colab.research.google.com/drive/*|https://colab.research.google.com/github/*) ;;
    *) echo "Set DETOXSOCMED_COLAB_URL to a Google Colab notebook URL." >&2; exit 1 ;;
  esac
  [[ "$DETOXSOCMED_COLAB_URL" != *$'\n'* && "$DETOXSOCMED_COLAB_URL" != *\"* && "$DETOXSOCMED_COLAB_URL" != *\\* ]] || exit 1
  (umask 077; printf 'DETOXSOCMED_COLAB_URL="%s"\n' "$DETOXSOCMED_COLAB_URL" > "$CONFIG/dashboard.env")
fi

if [[ "$SYSTEMD" -eq 1 ]]; then
  mkdir -p "$UNITDIR"
  cat > "$UNITDIR/$UNIT" <<SERVICE
[Unit]
Description=DetoxSocMed-MD research dashboard
After=network.target

[Service]
Type=simple
WorkingDirectory="$ROOT"
EnvironmentFile="-$CONFIG/dashboard.env"
ExecStart="$VENV/bin/python" -m streamlit run "$APP" --server.address 127.0.0.1 --server.port 8502 --server.headless true
Restart=always
RestartSec=5
NoNewPrivileges=true

[Install]
WantedBy=default.target
SERVICE
  systemctl --user daemon-reload
  systemctl --user enable "$UNIT"
  systemctl --user restart "$UNIT"
else
  echo "No systemd user manager: starting a non-reboot-persistent background server."
  echo "A stopped container or closed VS Code tunnel will still break connectivity."
  nohup "$VENV/bin/python" -m streamlit run "$APP" --server.address 127.0.0.1 --server.port 8502 --server.headless true > "$ROOT/dashboard.log" 2>&1 </dev/null &
  echo "$!" > "$ROOT/.dashboard-server.pid"
fi
for _ in {1..30}; do
  if [[ "$(curl --noproxy '*' -fsS --max-time 2 "$URL" 2>/dev/null || true)" == ok ]]; then
    echo "HTTP health verified: http://127.0.0.1:8502/"
    if [[ "$SYSTEMD" -eq 1 ]]; then
      echo "Service enabled: systemctl --user status $UNIT"
      echo "For startup after logout/reboot: sudo loginctl enable-linger $(id -un)"
    else
      echo "For always-on operation use a persistent Linux host with systemd."
    fi
    exit 0
  fi
  sleep 1
done
echo "Dashboard did not become healthy; inspect logs." >&2
if [[ "$SYSTEMD" -eq 1 ]]; then journalctl --user -u "$UNIT" -n 40 --no-pager || true; else tail -40 "$ROOT/dashboard.log" || true; fi
exit 1
