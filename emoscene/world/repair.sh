source "$EMO/world/common.sh"
export CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1
export PYTHONPATH=$HY2_WORLDGEN_ROOT:$PYTHONPATH
sha256sum -c state/model.sha256
for part in plan teacher fit eval render;do
 if ! test -s state/repair_$part.done;then
  echo "repair_$part" > state/current
  echo "$(date -Is) repair_$part" >>state/history
  grep -E 'MemAvailable|Swap' /proc/meminfo;cat /proc/pressure/memory
  ps -eo user,pid,comm,rss --sort=-rss|head -12|| :
  nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv
  test "$(awk '/MemAvailable:/{print $2}' /proc/meminfo)" -gt 104857600
  python -u "$EMO/refinement/refine.py" "$part"
  date -Is > state/repair_$part.done
 fi
done
python "$REPO/python/align_gaussian_ply_for_viewer.py" --input refined/scene.ply --meta runs/room/gs_result/ply/position_meta_info.json --target y-up
sha256sum runs/room/gs_result/ply/point_cloud_11999{,_viewer_yup}.ply refined/scene{,_viewer_yup}.ply > state/outputs.sha256
(cd refined/compare && sha256sum *.jpg views.json > sums.txt)
echo complete >state/current
date -Is >state/repair.done
