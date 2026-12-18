#!/usr/bin/env bash
# Run one operation under a cgroup v2 user service. Do not overlap heavy stages.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
if [[ $# -eq 0 || $1 == --help ]]; then exec bash "$here/run.sh" --help; fi
unit=emoscene-$(date +%Y%m%d-%H%M%S)-$$
logdir=${EMOSCENE_OUTPUT:-$here/../../outputs/emoscene}/logs
mkdir -p "$logdir"
log="$(cd "$logdir" && pwd)/$unit"
{
    date -Is
    free -h
    grep -E 'MemAvailable|Swap' /proc/meminfo
    cat /proc/pressure/memory
    ps -eo user,pid,comm,rss --sort=-rss | head -16 || :
    nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv
    nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
} | tee "$log.check"
test "$(awk '/MemAvailable:/{print $2}' /proc/meminfo)" -gt 104857600
vars=()
for key in EMOSCENE_ROOT EMOSCENE_OUTPUT EMOSCENE_PORT EMOSCENE_EDITOR_GPUS MODEL_ROOT HY2_BUNDLE_ROOT HY2_CODE_ROOT HY2_VENV RUN8_CKPT COGAFF_ROOT V91982_PORT; do
    if [[ -n "${!key:-}" ]]; then vars+=("--setenv=$key=${!key}"); fi
done
systemd-run --user --unit="$unit" --service-type=exec --working-directory="$PWD" \
    --property=MemoryHigh=64G --property=MemoryMax=96G --property=OOMPolicy=kill \
    --property="StandardOutput=append:$log.log" --property="StandardError=append:$log.log" \
    "${vars[@]}" /bin/bash "$here/world/guard.sh" "$unit" "$log" "$@"
systemctl --user show "$unit" -p ControlGroup -p OOMPolicy -p MemoryMax -p MemoryHigh -p ActiveState | tee "$log.limits"
printf 'Log %s.log\n' "$log"
