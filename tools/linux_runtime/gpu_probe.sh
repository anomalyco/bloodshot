#!/usr/bin/env bash
set -euo pipefail

GPU_ID=0
VK_INDEX=
OUT_DIR=/tmp/bloodshot_gpu_probe_out
DIR=$(cd "$(dirname "$0")" && pwd)
DRY_RUN=0
SKIP=${SKIP_FLOCK:-0}
SELF_CLEAN=0
DEADLINE=270

usage() {
  echo "usage: $0 [--gpu ID] [--vk-index N] [--out DIR] [--dry-run] [--skip-flock] [--self-clean]"
}
while (($#)); do
  case "$1" in
    --gpu|--vk-index|--out)
      (($# >= 2)) || { usage; exit 2; }
      case "$1" in
        --gpu) GPU_ID=$2 ;;
        --vk-index) VK_INDEX=$2 ;;
        --out) OUT_DIR=$2 ;;
      esac
      shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --skip-flock) SKIP=1; shift ;;
    --self-clean) SELF_CLEAN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) usage; exit 2 ;;
  esac
done
[[ "$GPU_ID" =~ ^[0-9]+$ ]] || { echo "invalid GPU ID" >&2; exit 2; }
VK_INDEX=${VK_INDEX:-$GPU_ID}
[[ "$VK_INDEX" =~ ^[0-9]+$ ]] || { echo "invalid Vulkan index" >&2; exit 2; }
DIR=$(realpath -m -- "$DIR")
OUT_DIR=$(realpath -m -- "$OUT_DIR")
for path in "$DIR" "$OUT_DIR"; do
  case "$path" in /data|/data/*) echo "REFUSED: /data path: $path" >&2; exit 2 ;; esac
done
[[ "$DIR" != / ]] || { echo "REFUSED: DIR is /" >&2; exit 2; }

bins=(compute_guard_harness fx_gpu_parity fx_gpu_bench oidn_harness)
if ((DRY_RUN)); then
  export CUDA_VISIBLE_DEVICES=""
  export LD_LIBRARY_PATH="$DIR/lib:${LD_LIBRARY_PATH:-}"
  for name in "${bins[@]}"; do
    file="$DIR/bin/$name"
    [[ -x "$file" ]] || { echo "missing executable: $file" >&2; exit 1; }
  done
  shopt -s nullglob
  libs=("$DIR"/lib/*.so*)
  ((${#libs[@]})) || { echo "no shared libraries in $DIR/lib" >&2; exit 1; }
  for file in "${bins[@]/#/$DIR/bin/}" "${libs[@]}"; do
    if ! deps=$(ldd "$file" 2>&1); then
      echo "ldd failed: $file" >&2
      echo "$deps" >&2
      exit 1
    fi
    [[ "$deps" != *"not found"* ]] || {
      echo "unresolved library in $file" >&2
      echo "$deps" >&2
      exit 1
    }
    echo "ldd OK: $file"
  done
  echo "PLAN budget_s=270 gpu=$GPU_ID vk_index=$VK_INDEX out=$OUT_DIR"
  echo "  timeout 20 bin/compute_guard_harness"
  echo "  timeout 45 bin/fx_gpu_parity"
  echo "  timeout 45 bin/fx_gpu_bench --size 1920x1080 --taps 1 --frames 60 --warmup 10 --mode all --compare-cpu --json"
  echo "  timeout 45 bin/fx_gpu_bench --size 1920x1080 --taps 8 --frames 30 --warmup 5 --mode all --json"
  echo "  timeout 30 oidn_harness (CUDA unit matrix)"
  echo "  timeout 60 OIDN benchmark matrix: 6 CUDA cases (incl. staged vs direct) + 2 CPU iterations"
  exit 0
fi

mkdir -p -- "$OUT_DIR"
START_EPOCH=$(date +%s)
END_EPOCH=$((START_EPOCH + DEADLINE))
START_UTC=$(date -u +%Y-%m-%dT%H:%M:%SZ)
declare -A STEP_RC=()
STEP_ORDER=()
FAILED=0

remaining() { echo $((END_EPOCH - $(date +%s))); }
record_step() {
  STEP_RC["$1"]=$2
  STEP_ORDER+=("$1")
  if ((10#$2 != 0)); then FAILED=1; fi
}
run_step() {
  local name=$1 budget=$2 rc left
  shift 2
  left=$(remaining)
  if ((left <= 0)); then
    record_step "$name" 124
    echo "$name: skipped (deadline exhausted)" >&2
    return 0
  fi
  ((budget > left)) && budget=$left
  echo "$name: timeout ${budget}s $*"
  if timeout "${budget}s" "$@" >"$OUT_DIR/$name.log" 2>&1; then rc=0; else rc=$?; fi
  record_step "$name" "$rc"
  echo "$name: rc=$rc remaining_s=$(remaining)"
  return 0
}
json_quote() {
  local s=${1//\\/\\\\}
  s=${s//\"/\\\"}
  s=${s//$'\n'/\\n}
  s=${s//$'\r'/\\r}
  s=${s//$'\t'/\\t}
  printf '"%s"' "$s"
}
write_receipt() {
  local final_rc=$1 end_utc wall hours within name first=1
  end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  wall=$(( $(date +%s) - START_EPOCH ))
  hours=$(awk -v s="$wall" 'BEGIN { printf "%.8f", s / 3600.0 }')
  if ((wall <= DEADLINE)); then within=true; else within=false; fi
  {
    printf '{"schema":"bloodshot.gpu_probe.v1",'
    printf '"host":'; json_quote "$(hostname)"
    printf ',"gpu_id":%s,"vk_index":%s,"start_utc":' "$GPU_ID" "$VK_INDEX"
    json_quote "$START_UTC"
    printf ',"end_utc":'; json_quote "$end_utc"
    printf ',"wall_s":%s,"gpu_hours":%s,"steps":{' "$wall" "$hours"
    for name in "${STEP_ORDER[@]}"; do
      ((first)) || printf ','
      first=0
      printf '"%s":%d' "$name" "${STEP_RC[$name]}"
    done
    printf '},"within_5min_budget":%s,"exit_code":%d}\n' "$within" "$final_rc"
  } >"$OUT_DIR/gpu_probe_receipt.json"
}
finish() {
  local rc=$?
  write_receipt "$rc"
  if ((SELF_CLEAN)) && [[ "$OUT_DIR" != "$DIR" && "$OUT_DIR" != "$DIR/"* ]]; then
    rm -rf -- "$DIR"
  fi
}
trap finish EXIT

if ((SKIP == 0)); then
  LOCK_FILE=${LOCK_FILE:-/tmp/bloodshot-gpu-probe.lock}
  case "$LOCK_FILE" in /data|/data/*) echo "REFUSED: lock on /data" >&2; exit 2 ;; esac
  exec 9>"$LOCK_FILE"
  if ! flock -n 9; then
    record_step flock 75
    echo "GPU lock is busy: $LOCK_FILE" >&2
    exit 75
  fi
fi

cat >"$DIR/nvidia_egl_icd.json" <<'JSON'
{"file_format_version":"1.0.1","ICD":{"library_path":"libEGL_nvidia.so.0","api_version":"1.4.329"}}
JSON
export CUDA_VISIBLE_DEVICES="$GPU_ID"
# CUDA visibility does not restrict Vulkan enumeration on multi-GPU hosts.
export BLOODSHOT_VK_ADAPTER_INDEX="$VK_INDEX"
export LD_LIBRARY_PATH="$DIR/lib:${LD_LIBRARY_PATH:-}"
export VK_ICD_FILENAMES="$DIR/nvidia_egl_icd.json"
export VK_DRIVER_FILES="$DIR/nvidia_egl_icd.json"
export BLOODSHOT_REQUIRE_GPU=1
export BLOODSHOT_GPU_INFO=1
export BLOODSHOT_OIDN_LIB="$DIR/lib/libOpenImageDenoise.so.2"

run_step nvidia_before 10 nvidia-smi -i "$GPU_ID"
run_step compute_guard 20 "$DIR/bin/compute_guard_harness"
run_step fx_parity 45 "$DIR/bin/fx_gpu_parity"
run_step fx_bench_taps1 45 "$DIR/bin/fx_gpu_bench" --size 1920x1080 --taps 1 --frames 60 --warmup 10 --mode all --compare-cpu --json
run_step fx_bench_taps8 45 "$DIR/bin/fx_gpu_bench" --size 1920x1080 --taps 8 --frames 30 --warmup 5 --mode all --json
run_step oidn_unit 30 env BLOODSHOT_DENOISE=oidn BLOODSHOT_OIDN_DEVICE=cuda "$DIR/bin/oidn_harness"
run_step oidn_bench_matrix 60 bash -c '
set -euo pipefail
dir=$1
out=$2
i=0
for spec in "0 clean high default" "0 clean balanced default" "0 clean fast default" "0 prefilter high default" "1 clean high default" "0 clean high 0"; do
  read -r f32 aux quality stg <<<"$spec"
  i=$((i + 1))
  stg_arg=()
  if [[ "$stg" == "default" ]]; then stg_arg=(-u BLOODSHOT_OIDN_STAGING); else stg_arg=(BLOODSHOT_OIDN_STAGING="$stg"); fi
  env "${stg_arg[@]}" BLOODSHOT_DENOISE=oidn BLOODSHOT_DENOISE_F32="$f32" BLOODSHOT_DENOISE_AUX="$aux" \
    BLOODSHOT_DENOISE_QUALITY="$quality" BLOODSHOT_OIDN_DEVICE=cuda \
    "$dir/bin/oidn_harness" --bench --size 1920x1080 --iters 20 --warmup 5 --json \
    >"$out/oidn_cuda_$i.json" 2>"$out/oidn_cuda_$i.stderr.log"
done
env BLOODSHOT_DENOISE=oidn BLOODSHOT_DENOISE_F32=0 BLOODSHOT_DENOISE_AUX=clean \
  BLOODSHOT_DENOISE_QUALITY=high BLOODSHOT_OIDN_DEVICE=cpu \
  BLOODSHOT_OIDN_THREADS=16 "$dir/bin/oidn_harness" --bench \
  --size 1920x1080 --iters 2 --warmup 1 --json \
  >"$out/oidn_cpu.json" 2>"$out/oidn_cpu.stderr.log"
' _ "$DIR" "$OUT_DIR"

run_step nvidia_after 10 nvidia-smi -i "$GPU_ID"
exit "$FAILED"