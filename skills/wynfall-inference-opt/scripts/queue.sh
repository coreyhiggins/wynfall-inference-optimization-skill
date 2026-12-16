#!/usr/bin/env bash
# Serialized experiment queue: runs bench.py on each config in order, one GPU job
# at a time across all callers.
#
#   queue.sh ctl-a cand ctl-b
#   BENCH_FLAGS="--long 131072" queue.sh cand
#   DETACHED=1 queue.sh ctl-a cand ctl-b      # survives terminal or agent restart
#
# Run from your experiment directory (the one holding configs/ and ledger.jsonl).
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PY=${PYTHON:-python3}
LOCK=${QUEUE_LOCK:-${TMPDIR:-/tmp}/inference-hillclimb.lock}
LOG=${QUEUE_LOG:-queue.log}

if [ "$#" -eq 0 ]; then
  echo "usage: queue.sh NAME [NAME...]" >&2
  exit 2
fi

if [ "${DETACHED:-0}" = "1" ]; then
  DETACHED=0 setsid nohup bash "$0" "$@" >>"$LOG" 2>&1 </dev/null &
  echo "queued detached: $* (log: $LOG)"
  exit 0
fi

exec 9>"$LOCK"
if command -v flock >/dev/null 2>&1; then
  flock 9
else
  # Portable fallback: spin on mkdir.
  LOCKDIR="$LOCK.d"
  while ! mkdir "$LOCKDIR" 2>/dev/null; do sleep 2; done
  trap 'rmdir "$LOCKDIR" 2>/dev/null || true' EXIT
fi

START=$(date +%s)
FAILED=0
for name in "$@"; do
  echo "[$(date +%H:%M:%S)] start $name"
  set +e
  "$PY" "$HERE/bench.py" run "configs/$name.json" ${BENCH_FLAGS:-} >"runs-$name.log" 2>&1
  code=$?
  set -e
  if [ "$code" -ne 0 ]; then FAILED=$((FAILED + 1)); fi
  echo "[$(date +%H:%M:%S)] done $name (exit $code): $(tail -c 400 "runs-$name.log" | tr '\n' ' ' | cut -c1-240)"
done

echo "QUEUE_DONE $* in $(( $(date +%s) - START ))s, failures: $FAILED"
exit "$FAILED"
