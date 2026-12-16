#!/usr/bin/env bash
# Print the real memory footprint (bytes) of a model server, for bench.py's watchdog.
#
#   mem.sh CONTAINER [unified]
#   mem.sh --pid PID
#
# Discrete NVIDIA: sum nvidia-smi used memory for the container's processes plus
# container anon RSS.
# Unified memory (Intel/AMD iGPU, Linux DRM drivers): sum drm-resident-* in
# /proc/<pid>/fdinfo, deduplicated by drm-client-id, plus cgroup anon. Reading
# another user's fdinfo needs root; run the watchdog with passwordless sudo for
# this script, or as root. Never embed a password here.
set -euo pipefail

mode=auto
if [ "${1:-}" = "--pid" ]; then
  pids=${2:?pid}
  cg=""
else
  c=${1:?container name or --pid PID}
  mode=${2:-auto}
  pids=$(docker top "$c" -eo pid 2>/dev/null | tail -n +2 | tr '\n' ' ')
  [ -z "$pids" ] && { echo 0; exit 0; }
  cid=$(docker inspect -f '{{.Id}}' "$c")
  cg=$(ls -d /sys/fs/cgroup/system.slice/docker-"$cid".scope /sys/fs/cgroup/docker/"$cid" 2>/dev/null | head -1 || true)
fi

anon=0
if [ -n "${cg:-}" ] && [ -f "$cg/memory.stat" ]; then
  anon=$(awk '/^anon /{print $2}' "$cg/memory.stat" 2>/dev/null || echo 0)
elif [ -n "${cg:-}" ] && [ -f "$cg/memory.current" ]; then
  anon=$(cat "$cg/memory.current")
else
  for p in $pids; do
    v=$(awk '/^VmRSS:/{print $2}' "/proc/$p/status" 2>/dev/null || echo 0)
    anon=$((anon + ${v:-0} * 1024))
  done
fi

gpu=0
if [ "$mode" != unified ] && command -v nvidia-smi >/dev/null 2>&1; then
  for p in $pids; do
    m=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits \
        | awk -F', ' -v p="$p" '$1==p{print $2}')
    gpu=$((gpu + ${m:-0} * 1048576))
  done
else
  declare -A seen
  for p in $pids; do
    for f in /proc/"$p"/fdinfo/*; do
      id=$(awk '/drm-client-id/{print $2}' "$f" 2>/dev/null) || continue
      [ -z "$id" ] && continue
      [ -n "${seen[$id]:-}" ] && continue
      seen[$id]=1
      kb=$(awk '/drm-resident-/{s+=$2} END{print s+0}' "$f")
      gpu=$((gpu + kb * 1024))
    done
  done
fi

echo $((gpu + ${anon:-0}))
