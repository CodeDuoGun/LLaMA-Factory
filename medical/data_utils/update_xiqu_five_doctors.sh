#!/usr/bin/env bash
# Copyright 2026 the LlamaFactory team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

set -euo pipefail

usage() {
  echo "用法: bash $0 [--dry-run | --yes]"
  echo "默认仅预览；--yes 会在各医生目录生成“红冲处理版本”原文件备份，再覆盖 JSONL 并更新标注表 ps。"
  echo "可设置 MAX_JOBS=1..5（默认 5）及 LOG_DIR。"
}

if [[ $# -gt 1 ]]; then usage >&2; exit 2; fi
mode="${1:---dry-run}"
case "$mode" in
  --dry-run|--yes) ;;
  -h|--help) usage; exit 0 ;;
  *) usage >&2; exit 2 ;;
esac

MAX_JOBS="${MAX_JOBS:-5}"
if [[ ! "$MAX_JOBS" =~ ^[1-5]$ ]]; then
  echo "MAX_JOBS 必须是 1 到 5 之间的整数" >&2
  exit 2
fi

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PYTHONPATH=. PYTHONUNBUFFERED=1
updater="medical/data_utils/update_labeled_prescription_ps.py"
doctors=("164_李佩文" "177_张文彭" "181_史大卓" "403_李方洁" "425_于振宣")
files=()
command -v python >/dev/null || { echo "未找到 python，请先激活 llamafactory 环境" >&2; exit 1; }
for doctor in "${doctors[@]}"; do
  file="medical/labeled_data/doctor_${doctor}/medical_records_labeled.jsonl"
  if [[ ! -f "$file" || ! -r "$file" || ! -s "$file" ]]; then
    echo "输入文件不存在、不可读或为空：${file}，取消全部任务" >&2
    exit 1
  fi
  files+=("$file")
done

LOG_DIR="${LOG_DIR:-medical/labeled_data/logs/xiqu_prescriptions}"
mkdir -p "$LOG_DIR"
run_dir="$(mktemp -d "$LOG_DIR/$(date +%Y%m%d_%H%M%S).XXXXXX")"
echo "模式：${mode}，并发上限：${MAX_JOBS}，日志目录：${run_dir}"

pids=()
failed=0
stop_jobs() {
  trap - INT TERM HUP
  for pid in "${pids[@]}"; do
    kill -TERM "$pid" 2>/dev/null || true
  done
  wait || true
  exit 130
}
trap stop_jobs INT TERM HUP

# macOS 自带 Bash 不支持 wait -n；按批启动并逐个检查退出状态。
for ((start=0; start<${#doctors[@]}; start+=MAX_JOBS)); do
  for ((i=start; i<start+MAX_JOBS && i<${#doctors[@]}; i++)); do
    doctor="${doctors[i]}"
    file="${files[i]}"
    echo "[启动] $doctor"
    python "$updater" \
      --input-file "$file" \
      --output-file "$file" \
      --doctor-id "${doctor%%_*}" \
      --merge-duplicates \
      "$mode" >"$run_dir/doctor_${doctor}.log" 2>&1 &
    pids[i]=$!
  done

  for i in "${!pids[@]}"; do
    doctor="${doctors[i]}"
    log="$run_dir/doctor_${doctor}.log"
    if wait "${pids[i]}"; then
      echo "[完成] $doctor"
      grep -E '^(备份 |文件预览完成|文件处理完成|西区红冲|重复病历|中成药/西药同名明细|mlops_annotation_medical_record：)' "$log" || true
    else
      echo "[失败] ${doctor}，退出码=${?}，请查看 ${log}" >&2
      grep '^备份 ' "$log" >&2 || true
      failed=$((failed + 1))
    fi
    unset 'pids[i]'
  done
done

echo "西区处理结束：成功 $((${#doctors[@]} - failed)) 位，失败 $failed 位。日志目录：$run_dir"
exit "$failed"
