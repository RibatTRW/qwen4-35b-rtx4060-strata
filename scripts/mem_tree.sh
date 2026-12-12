#!/usr/bin/env bash
# Print real memory footprint (bytes) of a server and all descendant processes: NVIDIA GPU VRAM + Host VmRSS.
set -euo pipefail

pidfile="${1:?pidfile required}"
[ -f "$pidfile" ] || { echo 0; exit 0; }
root_pid=$(cat "$pidfile" 2>/dev/null || true)
[ -n "$root_pid" ] && kill -0 "$root_pid" 2>/dev/null || { echo 0; exit 0; }

python3 - "$root_pid" << 'EOF'
import os, subprocess, sys

root = int(sys.argv[1])
children = {}
for name in os.listdir("/proc"):
    if not name.isdigit(): continue
    pid = int(name)
    try:
        st = open(f"/proc/{pid}/stat").read()
        ppid = int(st.rsplit(")", 1)[1].split()[1])
        children.setdefault(ppid, []).append(pid)
    except Exception:
        pass

tree = []
stack = [root]
seen = set()
while stack:
    p = stack.pop()
    if p in seen: continue
    seen.add(p); tree.append(p)
    stack.extend(children.get(p, []))

rss_kb = 0
for p in tree:
    try:
        for line in open(f"/proc/{p}/status"):
            if line.startswith("VmRSS:"):
                rss_kb += int(line.split()[1])
                break
    except Exception:
        pass

gpu_mib = 0
try:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
        text=True, stderr=subprocess.DEVNULL
    )
    for line in out.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) in seen:
            gpu_mib += int(parts[1])
except Exception:
    pass

print(rss_kb * 1024 + gpu_mib * 1048576)
EOF
