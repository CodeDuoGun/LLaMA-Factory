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

"""按备注表第一列到第四列替换张宗岐标注处方药名，默认只预览。"""

import argparse
import json
from collections import Counter
from pathlib import Path

from medical.data_utils.raw_data_clear.convert_xiqu_drug_num import write_conversion
from medical.data_utils.raw_data_clear.reprocess_xiqu_order_sn import replace_top_level_field


MEDICAL_DIR = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = MEDICAL_DIR / "labeled_data/doctor_168_张宗岐/medical_records_labeled.jsonl"
DEFAULT_MAPPING = MEDICAL_DIR / "data/zhang_unmatched_drug_names_remark.txt"


def load_mapping(path: Path) -> dict[str, str]:
    mapping = {}
    with path.open(encoding="utf-8-sig") as file:
        for number, line in enumerate(file, 1):
            columns = line.split()
            if not columns:
                continue
            if len(columns) < 4:
                raise ValueError(f"{path}:{number} 缺少第四列药名")
            old, new = columns[0], columns[3]
            if mapping.setdefault(old, new) != new:
                raise ValueError(f"{path}:{number} 药名 {old} 对应多个目标：{mapping[old]}、{new}")
    if not mapping:
        raise ValueError(f"{path} 没有药名映射")
    return mapping


def replace_names(ps: list[dict], mapping: dict[str, str]) -> Counter:
    """同时更新两种明细结构，每个字段只按原药名查一次。"""
    changes = Counter()
    for prescription in ps:
        items = prescription.get("prescription_items") or {}
        for drugs in (prescription.get("drugs"), items.get("drugs"), items.get("drugList")):
            for drug in drugs or []:
                old = drug.get("drug_name")
                if old in mapping and mapping[old] != old:
                    drug["drug_name"] = mapping[old]
                    changes[old] += 1
    return changes


def process_file(path: Path, mapping_path: Path, *, write: bool = False) -> None:
    mapping = load_mapping(mapping_path)
    original = path.read_bytes()
    lines = original.decode("utf-8").splitlines(keepends=True)
    stats = Counter()
    counts = Counter()
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            if str(record.get("doctor_id")) != "168":
                raise ValueError("不是张宗岐的病历，取消处理")
            changes = replace_names(record.get("ps") or [], mapping)
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError(f"{path}:{i + 1} 病历解析失败：{exc}") from exc
        stats["总病历"] += 1
        if changes:
            lines[i] = replace_top_level_field(line, "ps", record["ps"])
            counts.update(changes)
            stats["变更病历"] += 1

    for old, count in counts.most_common():
        print(f"{old} -> {mapping[old]}：{count} 处")
    stats.update({"映射规则": len(mapping), "命中药名": len(counts), "替换字段": counts.total()})
    write_conversion(path, original, lines, stats, dry_run=not write)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-file", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--mapping-file", type=Path, default=DEFAULT_MAPPING)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="只预览替换数量（默认）")
    mode.add_argument("--write", action="store_true", help="备份后写回输入文件")
    args = parser.parse_args()
    process_file(args.input_file, args.mapping_file, write=args.write)


if __name__ == "__main__":
    """
    预览；
    PYTHONPATH=. python -m medical.data_utils.raw_data_clear.replace_zhangzongqi_drug_names --dry-run
    正式写回原文件
    PYTHONPATH=. python -m medical.data_utils.raw_data_clear.replace_zhangzongqi_drug_names --write
    
    """
    main()
