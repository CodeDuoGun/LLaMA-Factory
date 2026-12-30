# Copyright 2026 The LlamaFactory team.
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

"""Rebuild only ps from the newest General Hospital charge exports."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from openpyxl import load_workbook


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from medical.data_utils.raw_data_clear import clear_zongyuan_records as zy  # noqa: E402
from medical.data_utils.raw_data_clear.clear_xiqu_records import _atomic_replace_files  # noqa: E402
from medical.data_utils.raw_data_clear.reprocess_xiqu_order_sn import replace_top_level_field  # noqa: E402


def record_key(record: dict[str, Any]) -> tuple[str, str]:
    """Use the original patient and medical-record identifiers, never encounter ID as order_sn."""
    patient = zy.normalize_id(record.get("patient_id"))
    order = zy.normalize_id(record.get("order_sn"))
    if not patient or not order:
        raise ValueError("缺少 patient_id 或 order_sn")
    return patient, order


def read_target_prescriptions(path: Path, encounter_ids: set[str]) -> pd.DataFrame:
    """Stream the large export and retain only the target encounters in original row order."""
    values = []
    columns = []
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        for sheet in workbook:
            iterator = sheet.iter_rows(values_only=True)
            header = next(iterator, None)
            if header is None:
                continue
            names = [zy.clean_cell(value) for value in header]
            if not any(names):
                continue
            missing = set(zy.PHASE2_PRESCRIPTION_REQUIRED_COLUMNS) - set(names)
            if missing:
                raise ValueError(f"{path}/{sheet.title} 缺少字段: {sorted(missing)}")
            columns = list(dict.fromkeys(columns + names))
            index = names.index("就诊ID")
            for row in iterator:
                if index < len(row) and zy.normalize_id(row[index]) in encounter_ids:
                    values.append(dict(zip(names, row)))
    finally:
        workbook.close()
    return zy.prepare_phase2_prescription_data(pd.DataFrame(values, columns=columns))


def encounter_mapping(record_file: Path, keys: set[tuple[str, str]]) -> dict[tuple[str, str], set[str]]:
    """按病人ID和病历ID查找有正文的就诊记录。"""
    source = zy.read_phase2_excel_all_sheets(record_file)
    zy.require_columns(source, zy.PHASE2_RECORD_REQUIRED_COLUMNS, record_file)
    mapping = defaultdict(set)
    for _, row in source.iterrows():
        key = (zy.normalize_id(row.get("病人ID")), zy.normalize_id(row.get("病历ID")))
        if key not in keys or not zy.clean_body_text(row.get("正文")):
            continue
        encounter = zy.normalize_id(row.get("就诊ID"))
        if encounter:
            mapping[key].add(encounter)
    return mapping


def prepare_file(
    path: Path, record_file: Path, prescription_file: Path, *, issues: list[dict] | None = None
) -> tuple[bytes, bytes, int, int]:
    """Resolve each exact patient/order pair through source medical-record ID to encounter ID."""
    original = path.read_bytes()
    lines = original.decode("utf-8").splitlines(keepends=True)
    records = [(i, json.loads(line)) for i, line in enumerate(lines) if line.strip()]
    keys = set()
    for i, record in records:
        key = record_key(record)
        if key in keys:
            raise ValueError(f"{path}:{i + 1} patient_id/order_sn 重复: {key}")
        keys.add(key)

    mapping = encounter_mapping(record_file, keys)
    invalid = [key for key in keys if len(mapping[key]) != 1]
    if invalid:
        raise ValueError(f"{path}: {len(invalid)} 条患者/病历ID无法唯一匹配源病历，示例 {invalid[:5]}")
    encounters = {next(iter(mapping[key])) for key in keys}
    print(f"  patient_id + order_sn 全部唯一匹配；读取最新收费表 {prescription_file.name}", flush=True)
    frame = read_target_prescriptions(prescription_file, encounters)
    groups = {join: group.reset_index(drop=True) for join, group in frame.groupby("_join_id", sort=False)}
    missing = encounters - groups.keys()
    # Multiple medical records for the same encounter use the same original prescription grouping.
    prescriptions = {}
    rejected = {}
    for join, rows in groups.items():
        try:
            prescriptions[join] = zy.phase2_build_prescriptions(rows)
        except zy.PrescriptionGroupingError as exc:
            # 处方号回填等调用方不能把原 ps 误当成已通过校验的重建结果。
            if issues is None:
                raise
            rejected[join] = str(exc)
    changed = 0
    for i, record in records:
        key = record_key(record)
        encounter = next(iter(mapping[key]))
        if encounter in rejected and issues is not None:
            issues.append(zy.prescription_issue(rejected[encounter], encounter, record, groups[encounter]))
            continue
        if encounter in missing:
            print(
                f"[跳过] {path}:{i + 1} patient_id={key[0]} order_sn={key[1]} "
                f"就诊ID={encounter} 在最新表无有效收费明细，保留原 ps",
                flush=True,
            )
            continue
        ps = prescriptions[encounter]
        if not ps:
            raise ValueError(f"{path}:{i + 1} 源处方为空，取消写入")
        if record.get("ps") == ps:
            continue
        new_line = replace_top_level_field(lines[i], "ps", ps)
        updated = json.loads(new_line)
        if {k: v for k, v in record.items() if k != "ps"} != {k: v for k, v in updated.items() if k != "ps"}:
            raise AssertionError(f"{path}:{i + 1} ps 以外的字段发生变化")
        lines[i] = new_line
        changed += 1
    return original, "".join(lines).encode("utf-8"), len(records), changed


def main() -> None:
    parser = argparse.ArgumentParser(description="只从最新收费表重建总院医生现有 JSONL 的 ps")
    parser.add_argument("--source-dir", type=Path, default=zy.DEFAULT_PHASE2_DATA_DIR)
    parser.add_argument("--processed-dir", type=Path, default=zy.DEFAULT_OUTPUT_DIR)
    parser.add_argument("--doctor-name", "--doctorname", dest="doctor_name")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="匹配和重建处方，验证但不写入")
    mode.add_argument("--yes", action="store_true", help="全部预检通过后，只写回 ps")
    args = parser.parse_args()
    doctors = zy.discover_phase2_doctor_files(args.source_dir)
    if args.doctor_name:
        doctors = [entry for entry in doctors if entry[0] == args.doctor_name]
        if not doctors:
            parser.error("找不到该总院医生的源表")
    plans = []
    issues = []
    totals = 0
    for name, record_file, prescription_file in doctors:
        paths = sorted(args.processed_dir.glob(f"doctor_*_{name}/medical_records_ai.jsonl"))
        if not paths:
            print(f"[{name}] 没有目标 medical_records_ai.jsonl，跳过", flush=True)
        for path in paths:
            print(f"[{name}] 预检 {path}", flush=True)
            original, updated, total, changed = prepare_file(path, record_file, prescription_file, issues=issues)
            totals += total
            print(f"[{name}] 唯一匹配 {total} 条，ps 变更 {changed} 条", flush=True)
            if original != updated:
                plans.append((path, original, updated))
    if args.dry_run:
        print(f"预检完成：{totals} 条病历，组方异常跳过 {len(issues)} 条，{len(plans)} 个文件待更新；未写入")
    else:
        zy.write_prescription_issues(issues, zy.REVIEW_DIR / datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        _atomic_replace_files(plans)
        print(f"更新完成：校验 {totals} 条病历，写回 {len(plans)} 个文件，仅修改 ps")


if __name__ == "__main__":
    main()
