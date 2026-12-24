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

"""Rebuild only ps using original West District visit and prescription matching rules."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from medical.data_utils.prescription_output import is_online_inquiry  # noqa: E402
from medical.data_utils.raw_data_clear import clear_xiqu_records as xiqu  # noqa: E402
from medical.data_utils.raw_data_clear.reprocess_xiqu_order_sn import replace_top_level_field  # noqa: E402


def prepare_file(path: Path, source_dir: Path, *, online_dir: Path | None = None) -> tuple[bytes, bytes, int, int]:
    """Validate patient and visit identities before replacing only the ps JSON span."""
    doctor = path.parent.name.rsplit("_", 1)[-1]
    original = path.read_bytes()
    lines = original.decode("utf-8").splitlines(keepends=True)
    records = [(i, json.loads(line)) for i, line in enumerate(lines) if line.strip()]
    card_to_patient = {}
    patient_to_card = {}
    seen_keys = set()
    online_lines = set()
    for i, record in records:
        card = xiqu.normalize_patient_idcard(record.get("patient_idcard"))
        patient = xiqu.normalize_number(record.get("patient_id"))
        order = xiqu.clean_text(record.get("order_sn"))
        if is_online_inquiry(record.get("inquiry_method"), order):
            online_lines.add(i)
        if not patient or not order or (i not in online_lines and not card):
            raise ValueError(f"{path}:{i + 1} 缺少患者证件号、patient_id 或 order_sn")
        if i not in online_lines and card != "**" and (
            card_to_patient.setdefault(card, patient) != patient or patient_to_card.setdefault(patient, card) != card
        ):
            raise ValueError(f"{path}:{i + 1} patient_id 与证件号映射不一致")
        key = (patient, order)
        if key in seen_keys:
            raise ValueError(f"{path}:{i + 1} patient_id + order_sn 重复，取消更新")
        seen_keys.add(key)

    source_records = xiqu.prepare_record_data(source_dir / f"{doctor} 病历.xlsx")
    prescriptions = xiqu.prepare_prescription_data(source_dir / f"{doctor}.xlsx")
    by_mzh = {mzh: group for mzh, group in prescriptions.groupby("_mzh", sort=False)}
    source_orders = set(source_records["_mzh"])
    source_index = defaultdict(dict)
    for _, row in source_records.iterrows():
        matching = xiqu.select_prescriptions_for_record(row, by_mzh)
        if matching.empty:
            continue
        # A shared mask cannot identify a patient. Match masked visits only to masked source rows.
        card = xiqu.normalize_patient_idcard(xiqu._first_value(matching, "证件号"))
        patient = card_to_patient.get(card)
        if patient is None and card != "**":
            continue
        key = (patient, row["_mzh"], xiqu.datetime_text(row.get("时间")),
               xiqu.normalize_patient_name(row.get("患者姓名")), card)
        if card == "**" and key in source_index:
            raise ValueError(f"{path} 脱敏证件号对应多条相同门诊号、时间和姓名的源病历，取消更新")
        ps = xiqu.aggregate_prescriptions(matching, row.get("治疗计划及建议"))
        encoded = json.dumps(ps, ensure_ascii=False, separators=(",", ":"), default=str)
        source_index[key][encoded] = ps

    online = defaultdict(list)
    if online_lines:
        online_dir = online_dir or source_dir.parent / "二期online"
        for file in online_dir.glob(f"{doctor}_*.json"):
            for row in json.loads(file.read_text(encoding="utf-8")):
                online[xiqu.clean_text(row.get("order_sn"))].append(row)

    changed = 0
    matched_masked_visits = set()
    for i, record in records:
        patient = xiqu.normalize_number(record["patient_id"])
        order = xiqu.clean_text(record["order_sn"])
        if i in online_lines:
            matches = online.get(order, [])
            if len(matches) != 1:
                raise ValueError(f"{path}:{i + 1} 匹配到 {len(matches)} 条线上订单，取消更新")
            source = matches[0]
            time = xiqu.datetime_text(record.get("see_doc_time"))
            doctor_id = xiqu.normalize_number(record.get("doctor_id"))
            if (
                not time or not doctor_id
                or time != xiqu.datetime_text(source.get("see_doc_time"))
                or doctor_id != xiqu.normalize_number(source.get("doctor_id"))
                or patient != xiqu.normalize_number(source.get("patient_id"))
            ):
                raise ValueError(f"{path}:{i + 1} 线上订单的患者、医生或就诊时间不一致，取消更新")
            lines[i] = replace_top_level_field(lines[i], "ps", source["ps"])
            changed += record.get("ps") != source["ps"]
            continue
        visit_time = record.get("created_at") or record.get("start_time")
        base_order = xiqu.get_base_order_no(order, visit_time, source_orders)
        card = xiqu.normalize_patient_idcard(record.get("patient_idcard"))
        visit = xiqu.datetime_text(visit_time)
        key = (None if card == "**" else patient, base_order, visit,
               xiqu.normalize_patient_name(record.get("patient_name")), card)
        if card == "**":
            if not base_order or not visit or key in matched_masked_visits:
                raise ValueError(f"{path}:{i + 1} 脱敏病历的门诊号或就诊时间缺失，或同次就诊重复，取消更新")
            matched_masked_visits.add(key)
        candidates = source_index.get(key, {})
        if len(candidates) != 1:
            raise ValueError(f"{path}:{i + 1} patient_id={patient} order_sn={order} "
                             f"匹配到 {len(candidates)} 组源处方，取消全部写入")
        ps = next(iter(candidates.values()))
        if record.get("ps") == ps:
            continue
        new_line = replace_top_level_field(lines[i], "ps", ps)
        updated = json.loads(new_line)
        if {k: v for k, v in record.items() if k != "ps"} != {k: v for k, v in updated.items() if k != "ps"}:
            raise AssertionError(f"{path}:{i + 1} 出现 ps 以外的字段变更")
        if (xiqu.normalize_number(updated["patient_id"]), xiqu.clean_text(updated["order_sn"])) != (patient, order):
            raise AssertionError("患者或订单标识发生变化")
        lines[i] = new_line
        changed += 1
    return original, "".join(lines).encode("utf-8"), len(records), changed


def main() -> None:
    parser = argparse.ArgumentParser(description="从西区源 Excel 重建现有 medical_records_ai.jsonl，仅修改 ps")
    parser.add_argument("--source-dir", type=Path, default=xiqu.DEFAULT_DATA_DIR)
    parser.add_argument("--processed-dir", type=Path, default=xiqu.DEFAULT_OUTPUT_DIR)
    parser.add_argument("--doctor-name", help="只处理指定西区医生")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="预检匹配与变更数量")
    mode.add_argument("--yes", action="store_true", help="预检全部通过后写回 ps")
    args = parser.parse_args()
    names = xiqu.discover_doctors(args.source_dir)
    if args.doctor_name:
        if args.doctor_name not in names:
            parser.error("未找到指定西区医生的源表")
        names = [args.doctor_name]
    plans = []
    for name in names:
        paths = sorted(args.processed_dir.glob(f"doctor_*_{name}/medical_records_ai.jsonl"))
        if not paths:
            print(f"[{name}] 无 medical_records_ai.jsonl，跳过", flush=True)
        for path in paths:
            original, updated, total, changed = prepare_file(path, args.source_dir)
            print(f"[{name}] {path.parent.name}: 病历 {total}，匹配 {total}，ps 变更 {changed}", flush=True)
            if original != updated:
                plans.append((path, original, updated))
    if not names:
        raise FileNotFoundError("未找到西区医生源表")
    if args.dry_run:
        print(f"预检通过，待更新 {len(plans)} 个文件；未写入")
    else:
        xiqu._atomic_replace_files(plans)
        print(f"已更新 {len(plans)} 个文件，仅修改 ps；patient_id、order_sn 和其他字段保留原值")


if __name__ == "__main__":
    main()
