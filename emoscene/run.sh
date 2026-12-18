#!/usr/bin/env bash
set -euo pipefail
usage(){
    cat <<'HELP'
bash emoscene/run.sh build SCENE EMOTION PHOTO indoor|outdoor
bash emoscene/run.sh refine SCENE EMOTION
bash emoscene/run.sh edit SCENE EMOTION [base|refined]
bash emoscene/run.sh complete SCENE EMOTION JOB_ID[,JOB_ID...] [base|refined]
Use baseline or one of the eight English emotion names. See emoscene/README.md.
HELP
}
case ${1:-} in -h|--help) usage; exit 0;; esac
[[ $# -ge 3 && "$2" =~ ^[a-zA-Z0-9_-]+$ && "$2" != all ]] || { usage; exit 2; }
action=$1; scene=$2; emotion=$3
case "$emotion" in
  baseline|amusement|awe|contentment|excitement|anger|disgust|fear|sadness) ;;
  *) echo "Unknown emotion" >&2; exit 2;;
esac
here=$(cd "$(dirname "$0")" && pwd)
root=${EMOSCENE_OUTPUT:-$here/../../outputs/emoscene}
mkdir -p "$root/$scene/$emotion"
export EMOSCENE_WORK="$(cd "$root/$scene/$emotion" && pwd)"
export EMOSCENE_EMOTION="$emotion"
source "$here/world/common.sh"
case "$action" in
  build)
    [[ $# == 5 && -f "$4" && ( "$5" == indoor || "$5" == outdoor ) ]] || { usage; exit 2; }
    photo=$(realpath "$4"); kind=$5;;
  refine) [[ $# == 3 ]] || exit 2;;
  edit) variant=${4:-base};;
  complete)
    [[ ${4:-} =~ ^[[:alnum:]_]+(,[[:alnum:]_]+)*$ ]] || exit 2
    variant=${5:-base};;
  *) usage; exit 2;;
esac
cd "$W"
mkdir -p logs state
exec 8> "$W/state/operation.lock"
flock -n 8 || { echo "Scene busy" >&2; exit 1; }
if [[ "$action" == build ]]; then
    python "$EMO/prepare.py" "$photo" "$scene" "$emotion" "$kind"
    if [[ -e state/inputs.sha256 ]]; then
        sha256sum -c state/inputs.sha256
    else
        export CUDA_VISIBLE_DEVICES=2
        for stage in edit pano; do
            python -u "$EMO/panorama.py" --scene "$scene" --emos "$emotion" --stage "$stage"
        done
        python "$EMO/prepare.py" "$photo" "$scene" "$emotion" "$kind" --normalize
        bash "$S/run_00_prepare_scene.sh" --name room --panorama "$W/erp.png" --scene-type "$kind" --overwrite
        sha256sum job.json erp.png "$SC/panorama.png" "$SC/meta_info.json" > state/inputs.sha256.tmp
        mv state/inputs.sha256.tmp state/inputs.sha256
    fi
    exec bash "$EMO/world/full.sh"
fi
sha256sum -c state/model.sha256
if [[ "$action" == refine ]]; then
    exec bash "$EMO/world/repair.sh"
fi
case "$variant" in
    base) export EMOSCENE_PLY="$EMOSCENE_WORLD/gs_result/ply/point_cloud_11999.ply";;
    refined) sha256sum -c state/outputs.sha256; export EMOSCENE_PLY="$W/refined/scene.ply";;
    *) usage; exit 2;;
esac
export EMOSCENE_JOBS="$W/editor/$variant"
export CUDA_VISIBLE_DEVICES="${EMOSCENE_EDITOR_GPUS:-0,1}"
if [[ "$action" == edit ]]; then
    exec python -u "$EMO/editor/服务91982.py"
fi
exec python -u "$EMO/editor/墙面补全91982.py" scene "$4" "$W/completion/$variant/$4"
