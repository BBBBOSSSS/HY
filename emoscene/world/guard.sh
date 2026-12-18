#!/usr/bin/env bash
set -eu
unit=$1
log=$2
shift 2
cg=/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)
snap(){ {
 date -Is
 echo "$unit $cg"
 cat "$cg"/{memory.high,memory.max,memory.peak,memory.events}
 grep -E 'MemAvailable|SwapFree' /proc/meminfo
 nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu --format=csv
} >> "$log.memory"; }
trap snap EXIT
snap
test "$(cat "$cg/memory.high")" = 68719476736
test "$(cat "$cg/memory.max")" = 103079215104
test "$(systemctl --user show "$unit" -p OOMPolicy --value)" = kill
bash "$(dirname "$0")/../run.sh" "$@" &
pid=$!
while kill -0 "$pid" 2>/dev/null; do snap; sleep 6; done
rc=0
wait "$pid" || rc=$?
snap
echo "$rc" > "$log.exit"
exit "$rc"
