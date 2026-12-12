#!/usr/bin/env bash
# Manage local server process tree cleanly without pkill -f.
set -euo pipefail

action="${1:?action required (start|stop)}"
pidfile="${2:?pidfile required}"

stop_pid() {
  local pf="$1"
  if [ -f "$pf" ]; then
    local pid
    pid=$(cat "$pf" 2>/dev/null || true)
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
      # Find all descendant PIDs (handles child processes that call setsid)
      local all_pids
      all_pids=$(python3 - "$pid" << 'EOF'
import os, sys
root = int(sys.argv[1])
ch = {}
for n in os.listdir("/proc"):
    if not n.isdigit(): continue
    p = int(n)
    try:
        pp = int(open(f"/proc/{p}/stat").read().rsplit(")", 1)[1].split()[1])
        ch.setdefault(pp, []).append(p)
    except Exception: pass
out, st = [], [root]
while st:
    x = st.pop()
    if x not in out:
        out.append(x); st.extend(ch.get(x, []))
print(" ".join(str(x) for x in reversed(out)))
EOF
      )
      for p in $all_pids; do kill -TERM "$p" 2>/dev/null || true; done
      for _ in $(seq 1 30); do
        local alive=0
        for p in $all_pids; do kill -0 "$p" 2>/dev/null && alive=1; done
        [ "$alive" -eq 0 ] && break
        sleep 1
      done
      for p in $all_pids; do kill -KILL "$p" 2>/dev/null || true; done
    fi
    rm -f "$pf"
  fi
}

case "$action" in
  stop)
    stop_pid "$pidfile"
    ;;
  start)
    logfile="${3:?logfile required}"
    shift 3
    if [ "${1:-}" = "--" ]; then shift; fi
    stop_pid "$pidfile"
    mkdir -p "$(dirname "$pidfile")" "$(dirname "$logfile")"
    setsid "$@" > "$logfile" 2>&1 < /dev/null &
    pid=$!
    echo "$pid" > "$pidfile"
    ;;
  *)
    echo "Unknown action: $action" >&2
    exit 1
    ;;
esac
