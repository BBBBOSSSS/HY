source "$EMO/world/common.sh"
export PYTHONUNBUFFERED=1 HY2_LLM_PORT=${EMOSCENE_PORT:-18571}
export HY2_STAGE03_CUDA_VISIBLE_DEVICES=2 HY2_STAGE04_CUDA_VISIBLE_DEVICES=2
export HY2_WORLDSTEREO_MATCH_INPUT_RES=1
export CUDA_VISIBLE_DEVICES=2
export HY2_AUX_CPU_SHARDS=1
mkdir -p "$W/state"
exec 9>"$W/state/full.lock"
flock -n 9
trap 'echo "failed stage $(cat state/current) at $(date -Is)" >> state/history' ERR
stage(){
 local n=$1
 shift
 if test -f "$W/state/$n.done"; then return;fi
 echo "$(date -Is) $n" | tee -a "$W/state/history"
 echo "$n" > "$W/state/current"
 {
   date -Is
   grep -E 'MemAvailable|Swap' /proc/meminfo
   cat /proc/pressure/memory
   ps -eo user,pid,comm,rss --sort=-rss | head -12 || :
   nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv
 } >> "$W/logs/$n.check"
 test "$(awk '/MemAvailable:/{print $2}' /proc/meminfo)" -gt 100663296
 "$@"
 date -Is > "$W/state/$n.done"
}
test -s "$SC/panorama.png"
sha256sum -c state/inputs.sha256
freecheck(){
 test "$(awk '/MemAvailable:/{print $2}' /proc/meminfo)" -gt 100663296
 test "$(nvidia-smi -i 2 --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 29500
}
vlm(){
 local envdir=$HY2_BUNDLE_ROOT/conda-envs/vllm_qwen
 env CUDA_VISIBLE_DEVICES=0 PYTHONPATH= CONDA_PREFIX=$envdir VLLM_USE_FLASHINFER_SAMPLER=0 PATH="$envdir/bin:$PATH" LD_LIBRARY_PATH="$envdir/lib/python3.11/site-packages/nvidia/cu13/lib:$envdir/lib" "$envdir/bin/python" -m vllm.entrypoints.openai.api_server --model "$MODEL_ROOT/Qwen3-VL-8B-Instruct" --host 127.0.0.1 --port "$HY2_LLM_PORT" --served-model-name "$HY2_LLM_NAME" --tensor-parallel-size 1 --gpu-memory-utilization .82 --max-model-len 8192 --limit-mm-per-prompt '{"image":8}' --trust-remote-code --enforce-eager --no-async-scheduling --no-enable-chunked-prefill --max-num-seqs 1 --generation-config vllm > "$W/logs/vlm.log" 2>&1 &
 vlpid=$!
 trap stopvl EXIT
 for i in {1..150};do
  kill -0 "$vlpid"
  if curl -sf --max-time 3 "http://127.0.0.1:$HY2_LLM_PORT/v1/models" | grep -q 'Qwen3-VL';then return 0;fi
  sleep 4
 done
 return 1
}
stopvl(){
 kill "$vlpid" 2>/dev/null || :
 wait "$vlpid" || :
 trap - EXIT
}
if ! test -f state/render.done;then
 freecheck
 vlm
 stage nav bash "$S/run_02_worldnav.sh" --name room --mode vlm-full --nframe 21
 stage render bash "$S/run_03_traj_render.sh" --name room --mode vlm-full --nproc 1 --expected-nframe 21 --skip-exist
 stopvl
fi
freecheck
source "$EMO/world/common.sh"
source "$REPO/scripts/env.sh"
source "$REPO/scripts/activate_env.sh"
export CUDA_VISIBLE_DEVICES=2,0,1
export HY2_WORLDSTEREO_MATCH_INPUT_RES=1 HY2_AUX_CPU_SHARDS=1 PYTHONUNBUFFERED=1
export ROOM_WST_VIDEO_GEN="$HY2_WORLDGEN_ROOT/video_gen.py"
test -s state/render.done
for i in 0 1 2; do test "$(nvidia-smi -i "$i" --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 28000; done
stereo()(
 cd "$HY2_WORLDGEN_ROOT"
 torchrun --standalone --nproc_per_node 1 "$EMO/world/stereo_export.py" --target_path "$SC" --model_type worldstereo-memory-dmd --align_nframe 8 --max_reference 8 --kb_anomaly_percentile 80 --local_files_only --seed 1024 --skip_exist 2>&1 | tee -a "$HY2_RUN_ROOT/room/logs/04_worldstereo.log"
 test -s "$SC/render_results/generation_bank_worldstereo-memory-dmd/world_mirror_data/cameras.json"
)
stage stereo stereo
export CUDA_VISIBLE_DEVICES=2 NCCL_P2P_DISABLE=1
bank="$SC/render_results/generation_bank_worldstereo-memory-dmd/world_mirror_data"
mirror() (
  python "$EMO/world/check_videos.py"
  cd "$HY2_WORLDGEN_ROOT/.."
  CUDA_VISIBLE_DEVICES=2 python "$EMO/world/mirror_serial.py" \
   --input_path "$bank/images" --prior_cam_path "$bank/cameras.json" --strict_output_path "$bank/results" \
   --pretrained_model_name_or_path "$WORLDMIRROR_MODEL_PATH" --target_size 832 --log_time \
   --no_interactive --no_save_gs --no_save_normal --no_save_points --no_sky_mask --no_edge_mask \
   --enable_bf16 --disable_heads normal points gs
  python - "$bank" <<'PY'
import json
import sys
from pathlib import Path
p = Path(sys.argv[1])
data = json.loads((p/'cameras.json').read_text())
ids = sorted(c['camera_id'] for c in data['extrinsics'])
assert len(ids) == len(set(ids)) == data['num_cameras'] == len(list((p/'images').glob('*.png')))
mapping = {}
for i, key in enumerate(ids):
    assert (p/'images'/f'{key}.png').stat().st_size > 0
    val = f'{i:04d}'
    assert (p/'results'/'depth'/f'depth_{val}.npy').stat().st_size > 0
    parts = key.split('-')
    if parts[0] == 'pano':
        parts = ['render_results', 'pano_bank', parts[1]]
    assert len(parts) == 3
    mapping['/'.join(parts)] = val
tmp = p/'name_map.json.tmp'
tmp.write_text(json.dumps(mapping, indent=2))
tmp.replace(p/'name_map.json')
print(f'WorldMirror depth outputs confirmed: {len(mapping)}')
PY
)
align() (
  test -s "$bank/name_map.json"
  cd "$HY2_WORLDGEN_ROOT"
  CUDA_VISIBLE_DEVICES=2 torchrun --standalone --nproc_per_node 1 "$EMO/world/align_saved.py" \
    --target_path "$SC" --model_type worldstereo-memory-dmd --align_nframe 8 --max_reference 8 \
    --kb_anomaly_percentile 80 --local_files_only --seed 1024 --skip_exist
  python "$HY2_PY_ROOT/check_frame_camera_counts.py" --scene-dir "$SC" --result-name worldstereo-memory-dmd
)
stage mirror mirror
stage align align
stage audit python "$EMO/world/count.py"
stage gsdata env CUDA_VISIBLE_DEVICES=2 bash "$S/run_05_gs_data.sh" --name room --nproc 1
stage train env CUDA_VISIBLE_DEVICES=2 bash "$S/run_06_train_gs.sh" --name room --steps 12000 --nproc 1
final="$HY2_RUN_ROOT/room/gs_result/ply/point_cloud_11999.ply"
test -s "$final"
test "$(head -c 3 "$final")" = ply
printf '%s %s\n' "$(date -Is)" "$final" > "$W/state/final_ply.verified"
echo trained > "$W/state/current"
sha256sum "$final" > state/model.sha256
