#!/usr/bin/env bash
# Independent Linux host: no Docker, systemd or VS Code required.
# Requires a persistent host with a running cron/crond daemon.
set -euo pipefail
umask 077
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
APP="$ROOT/research_dashboard.py"
VENV="$ROOT/.dashboard-venv"
STATE="${DETOXSOCMED_STATE_DIR:-${XDG_STATE_HOME:-$HOME/.local/state}/detoxsocmed-dashboard}"
SELF="$ROOT/scripts/install_independent_dashboard.sh"
URL="http://127.0.0.1:8502"
MARKER="# DetoxSocMed independent dashboard 8502"
mkdir -p "$STATE"
health() { curl -fsS --max-time 3 "$URL/_stcore/health" 2>/dev/null; }
# Identify exactly one listener belonging to this repository's Streamlit app.
dashboard_pid() {
  python3 - "$APP" <<'PY'
import os, pathlib, re, subprocess, sys
try:
    output = subprocess.check_output(
        ["ss", "-H", "-ltnp", "sport = :8502"], text=True
    )
    pids = set(re.findall(r"pid=(\d+),", output))
    if len(pids) != 1:
        raise ValueError("Could not identify exactly one listening process")
    pid = pids.pop()
    proc = pathlib.Path("/proc") / pid
    if proc.stat().st_uid != os.getuid():
        raise ValueError("Listener is not owned by the current user")
    args = [os.fsdecode(x) for x in (proc / "cmdline").read_bytes().split(b"\0") if x]
    run = args.index("run")
    if run < 1 or pathlib.Path(args[run-1]).name not in ("streamlit", "streamlit.exe"):
        raise ValueError("Listener is not a Streamlit run process")
    target = pathlib.Path(args[run+1])
    if not target.is_absolute():
        target = pathlib.Path(os.readlink(proc / "cwd")) / target
    if target.resolve() != pathlib.Path(sys.argv[1]).resolve():
        raise ValueError("Listener serves a different application")
    # Include process start time to detect PID reuse before sending a signal.
    start = (proc / "stat").read_text().rsplit(")", 1)[1].split()[19]
    print(pid + ":" + start)
except (OSError, ValueError, IndexError, subprocess.SubprocessError) as exc:
    print(f"Safe migration refused: {exc}", file=sys.stderr)
    sys.exit(1)
PY
}
case "${1:-install}" in
  run)
    # Cron and manual launches share this lock. Never terminate unrelated processes.
    exec 9>"$STATE/8502.lock"
    flock -n 9 || exit 0
    if [[ -f "$STATE/colab-url" ]]; then
      IFS= read -r DETOXSOCMED_COLAB_URL < "$STATE/colab-url" || true
      export DETOXSOCMED_COLAB_URL
    fi
    cd "$ROOT"
    exec "$VENV/bin/python" -m streamlit run "$APP" \
      --server.address 127.0.0.1 --server.port 8502 --server.headless true
    ;;
  status)
    if result="$(health)" && [[ "$result" == "ok" ]]; then
      printf 'Dashboard health: %s\nURL: %s/\n' "$result" "$URL"
      if ! flock -n "$STATE/8502.lock" true && crontab -l 2>/dev/null | grep -Fq "$MARKER"; then
        echo 'Cron supervision: configured; dashboard lock held.'
      else
        echo 'Cron supervision: not confirmed (dashboard may be running independently).'
      fi
      exit 0
    fi
    echo "Dashboard not responding. Inspect $STATE/dashboard.log" >&2
    exit 1
    ;;
  install|migrate)
    old=""; mode="${1:-install}"
    for cmd in python3 curl flock crontab nohup ps grep; do
      command -v "$cmd" >/dev/null || { echo "Missing prerequisite: $cmd" >&2; exit 1; }
    done
    [[ -f "$APP" ]] || { echo "Missing $APP" >&2; exit 1; }
    if ! ps -eo comm= | grep -Eq '^[[:space:]]*(cron|crond)[[:space:]]*$'; then
      echo "cron/crond is not running. Ask your Linux host administrator to enable it at boot using the host's init mechanism, then rerun." >&2
      exit 1
    fi
    # Cron interprets percent signs specially; reject ambiguous path characters.
    for p in "$SELF" "$STATE"; do
      if [[ "$p" == *"'"* || "$p" == *"%"* || "$p" == *$'\n'* ]]; then
        echo "Unsupported quote, percent or newline in installation path." >&2; exit 1
      fi
    done
    # An existing listener is acceptable only if it uses our supervisor lock.
    if health >/dev/null; then
      if flock -n "$STATE/8502.lock" true; then
        if [[ "$mode" != migrate ]]; then
          echo "Port 8502 is already serving Streamlit. Run: bash $SELF migrate" >&2
          exit 1
        fi
        command -v ss >/dev/null || { echo "Missing ss (iproute2); no process was killed." >&2; exit 1; }
        old="$(dashboard_pid)"
        echo "Confirmed existing DetoxSocMed process PID: ${old%%:*}"
        echo "Migration briefly stops the current dashboard and starts Cron management."
        read -r -p "Type MIGRATE to continue: " answer
        [[ "$answer" == MIGRATE ]] || { echo "Cancelled; no process was killed."; exit 1; }
      fi
    fi
    if [[ ! -x "$VENV/bin/python" ]]; then python3 -m venv "$VENV"; fi
    if ! "$VENV/bin/python" -c 'import streamlit, pandas, plotly' >/dev/null 2>&1; then
      "$VENV/bin/python" -m pip install 'streamlit>=1.37,<2' pandas plotly
    fi
    if [[ -n "${DETOXSOCMED_COLAB_URL:-}" ]]; then
      printf '%s\n' "$DETOXSOCMED_COLAB_URL" > "$STATE/colab-url"
    fi
    # Preserve unrelated cron entries; abort on unexpected crontab errors.
    tmp="$(mktemp -d)"
    trap 'rm -rf -- "$tmp"' EXIT
    if ! LC_ALL=C crontab -l >"$tmp/old" 2>"$tmp/error"; then
      if ! grep -qi 'no crontab for' "$tmp/error"; then cat "$tmp/error" >&2; exit 1; fi
      : >"$tmp/old"
    fi
    grep -vF "$MARKER" "$tmp/old" >"$tmp/new" || [[ "$?" -eq 1 ]]
    printf "* * * * * DETOXSOCMED_STATE_DIR='%s' /bin/bash '%s' run >> '%s/dashboard.log' 2>&1 %s\n" "$STATE" "$SELF" "$STATE" "$MARKER" >>"$tmp/new"
    if [[ -n "$old" ]]; then
      # Revalidate both app and process identity immediately before termination.
      [[ "$(dashboard_pid)" == "$old" ]] || { echo "Listener changed; no process was killed." >&2; exit 1; }
      kill -TERM "${old%%:*}"
      for ((i=0; i<20; i++)); do
        [[ -z "$(ss -H -ltn 'sport = :8502')" ]] && break
        sleep 1
      done
      [[ -z "$(ss -H -ltn 'sport = :8502')" ]] || { echo "Port 8502 is still occupied; inspect the old supervisor. No other process was killed." >&2; exit 1; }
    fi
    crontab "$tmp/new"
    nohup /bin/bash "$SELF" run >>"$STATE/dashboard.log" 2>&1 </dev/null &
    for ((i=0; i<30; i++)); do
      if result="$(health)" && [[ "$result" == "ok" ]] && ! flock -n "$STATE/8502.lock" true; then
        echo "Dashboard healthy on $URL/"
        echo "Cron restart check installed (every minute). Host and cron must remain active."
        exit 0
      fi
      sleep 1
    done
    echo "Dashboard startup not verified. Inspect $STATE/dashboard.log; cron will retry." >&2
    exit 1
    ;;
  *) echo "Usage: bash $SELF {install|migrate|run|status}" >&2; exit 2 ;;
esac
