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

"""从总院二期收费明细回填标注 JSONL 中的中药每剂克数。"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from medical.data_utils.raw_data_clear import clear_zongyuan_records as zy
from medical.data_utils.raw_data_clear.convert_xiqu_drug_num import herbal_items, write_conversion
from medical.data_utils.raw_data_clear.reprocess_xiqu_order_sn import replace_top_level_field
from medical.data_utils.raw_data_clear.reprocess_zongyuan_ps import (
    encounter_mapping,
    read_target_prescriptions,
    record_key,
)


def convert_file(path: Path, record_file: Path, charge_file: Path, dry_run: bool) -> None:
    """仅修改能唯一确定克数的药品，保留原始标注及其他处方内容。"""
    original = path.read_bytes()
    lines = original.decode("utf-8").splitlines(keepends=True)
    stats = convert_lines(lines, record_file, charge_file)
    write_conversion(path, original, lines, stats, dry_run)


def convert_lines(lines: list[str], record_file: Path, charge_file: Path) -> Counter:
    targets = {}
    stats = Counter()
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        record = json.loads(line)
        items = [
            (drug, field)
            for _, drug, field in herbal_items(record)
            if zy.clean_cell(drug.get(field)).lower() not in {"", "克", "g"}
        ]
        if items:
            targets[i] = (record, items)
    if not targets:
        return stats

    mapping = encounter_mapping(record_file, {record_key(record) for record, _ in targets.values()})
    encounters = {next(iter(ids)) for ids in mapping.values() if len(ids) == 1}
    if not encounters:
        stats["就诊未唯一匹配"] = len(targets)
        return stats
    rows = read_target_prescriptions(charge_file, encounters)
    if "规格" not in rows:
        raise ValueError(f"{charge_file} 缺少规格列")
    doses = defaultdict(set)
    for _, row in rows.iterrows():
        if zy.clean_cell(row["费用类别"]) != "中药费":
            continue
        unit = zy.clean_cell(row["计价单位"])
        if unit.lower() in {"", "克", "g"}:
            continue
        name = zy.clean_cell(row["医院项目名称"])
        key = (row["_join_id"], name, unit, zy.normalize_number(zy.phase2_original_drug_num(row)))
        amount, new_unit = zy.phase2_drug_dose(row)
        doses[key].add(amount if new_unit == "g" else None)

    for i, (record, items) in targets.items():
        ids = mapping.get(record_key(record), set())
        if len(ids) != 1:
            stats["就诊未唯一匹配"] += 1
            continue
        encounter = next(iter(ids))
        changed = False
        for drug, field in items:
            old = drug.get("drug_num")
            name = zy.clean_cell(drug.get("drug_name"))
            key = (encounter, name, zy.clean_cell(drug[field]), zy.normalize_number(old))
            values = doses.get(key, set())
            if len(values) != 1 or None in values:
                stats[f"{name}未匹配或克数不明确"] += 1
                continue
            amount = next(iter(values))
            if isinstance(old, str):
                drug["drug_num"] = amount
            else:
                number = float(amount)
                drug["drug_num"] = int(number) if number.is_integer() else number
            stats["普通单位转克明细"] += 1
            stats[f"{key[2]}转g明细"] += 1
            drug[field] = "g"
            stats[f"{name}换算"] += 1
            changed = True
        if changed:
            stats["普通单位转克病历"] += 1
            lines[i] = replace_top_level_field(lines[i], "ps", record["ps"])
            stats["变更病历"] += 1
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="+", type=Path, required=True, help="一个或多个医生目录或 JSONL 文件")
    parser.add_argument("--source-dir", type=Path, default=zy.DEFAULT_PHASE2_DATA_DIR)
    parser.add_argument("--dry-run", action="store_true", help="仅统计，不写回")
    args = parser.parse_args()
    sources = {name: (record, charge) for name, record, charge in zy.discover_phase2_doctor_files(args.source_dir)}
    for item in args.input:
        path = item / "medical_records_labeled.jsonl" if item.is_dir() else item
        doctor = path.parent.name.rsplit("_", 1)[-1]
        if doctor not in sources:
            print(path, "没有对应总院源表，跳过")
            continue
        convert_file(path, *sources[doctor], args.dry_run)


if __name__ == "__main__":
    """
    PYTHONPATH=. python -m medical.data_utils.raw_data_clear.convert_zongyuan_drug_num \
  --input medical/labeled_data/doctor_*
    """
    main()
