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

"""按西区处方 Excel 的规格和单量，将标注文件中的中草药用量换算为克。"""

import argparse
import json
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from medical.data_utils.prescription_output import is_online_inquiry
from medical.data_utils.raw_data_clear import clear_xiqu_records as xiqu
from medical.data_utils.raw_data_clear.reprocess_xiqu_order_sn import replace_top_level_field


def herbal_items(record):
    for ps in record.get("ps") or []:
        process = ps.get("drug_process_name")
        if process not in {"饮片", "颗粒"}:
            continue
        items = ps.get("prescription_items") or {}
        for drug in items.get("drugs", ps.get("drugs", items.get("drugList"))) or []:
            yield process, drug, "unit" if drug.get("unit") else "unit_name"


def convert_file(path: Path, source_dir: Path, dry_run: bool) -> None:
    doctor = path.parent.name.rsplit("_", 1)[-1]
    original = path.read_bytes()
    lines = original.decode("utf-8").splitlines(keepends=True)
    stats = convert_lines(lines, source_dir, doctor)
    write_conversion(path, original, lines, stats, dry_run)


def convert_lines(lines: list[str], source_dir: Path, doctor: str) -> Counter:
    source = xiqu.prepare_prescription_data(source_dir / f"{doctor}.xlsx")
    if "规格" not in source:
        raise ValueError(f"{doctor}.xlsx 缺少规格列")
    orders = set(source["_mzh"])
    herbs = source[source["_category"].isin(xiqu.HERBAL_CATEGORIES)]
    by_order = dict(tuple(herbs.groupby("_mzh", sort=False)))
    stats = Counter()
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        record = json.loads(line)
        if is_online_inquiry(record.get("inquiry_method"), record.get("order_sn")):
            continue
        items = [
            (process, drug, field)
            for process, drug, field in herbal_items(record)
            if xiqu.clean_text(drug.get(field)).lower() not in {"", "g", "克"}
        ]
        if not items:
            continue
        visit = xiqu.parse_datetime(record.get("created_at") or record.get("start_time"))
        order = xiqu.get_base_order_no(record.get("order_sn"), visit, orders)
        rows = xiqu.select_prescriptions_for_record(
            {"_mzh": order, "_visit_date": visit.date() if visit is not None else None}, by_order
        )
        doses = defaultdict(set)
        for _, row in rows.iterrows():
            amount = xiqu.normalize_number(row["单量"])
            key = (row["_drug_process_name"], xiqu.clean_text(row["项目名称"]), xiqu.clean_text(row["单位"]), amount)
            doses[key].add(xiqu.herbal_dose_grams(xiqu.clean_text(row["规格"]), amount))

        changed = False
        for process, drug, field in items:
            name = xiqu.clean_text(drug.get("drug_name"))
            old = drug.get("drug_num")
            key = (process, name, xiqu.clean_text(drug[field]), xiqu.normalize_number(old))
            values = doses.get(key)
            if not values:
                stats[f"{name}未匹配"] += 1
                continue
            if len(values) != 1 or None in values:
                stats[f"{name}规格不明确"] += 1
                continue
            value = next(iter(values))
            if isinstance(old, str):
                drug["drug_num"] = format(value.normalize(), "f")
            else:
                drug["drug_num"] = int(value) if value == int(value) else float(value)
            stats["普通单位转克明细"] += 1
            stats[f"{key[2]}转g明细"] += 1
            drug[field] = "g"
            stats[f"{name}换算"] += 1
            changed = True
        if changed:
            stats["普通单位转克病历"] += 1
            lines[i] = replace_top_level_field(line, "ps", record["ps"])
            stats["变更病历"] += 1

    return stats


def write_conversion(path: Path, original: bytes, lines: list[str], stats: Counter, dry_run: bool) -> None:
    """预览或备份并原子替换已换算的标注文件。"""
    print(path, "预览" if dry_run else "处理统计", dict(stats))
    if dry_run or not stats["变更病历"]:
        return
    if path.read_bytes() != original:
        raise RuntimeError(f"{path} 已被其他程序修改，取消写入")
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".bak", delete=False) as backup:
        backup.write(original)
    print("备份", backup.name)
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        output = Path(directory) / path.name
        output.write_bytes("".join(lines).encode("utf-8"))
        output.chmod(path.stat().st_mode & 0o777)
        output.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="+", type=Path, required=True, help="一个或多个医生目录或标注 JSONL 文件")
    parser.add_argument("--source-dir", type=Path, default=xiqu.DEFAULT_DATA_DIR)
    parser.add_argument("--dry-run", action="store_true", help="仅统计，不写回")
    args = parser.parse_args()
    for item in args.input:
        path = item / "medical_records_labeled.jsonl" if item.is_dir() else item
        convert_file(path, args.source_dir, args.dry_run)


if __name__ == "__main__":
    """
    处理单个医生的仅处理中草药饮片和颗粒，drug_num
    PYTHONPATH=. python -m medical.data_utils.raw_data_clear.convert_xiqu_drug_num \
  --input medical/labeled_data/doctor_177_张文彭/medical_records_labeled.jsonl

   处理多个医生的仅处理中草药饮片和颗粒，drug_num 
    PYTHONPATH=. python -m medical.data_utils.raw_data_clear.convert_xiqu_drug_num \
  --input medical/labeled_data/doctor_*
  
   添加 --dry-run 可以只预览统计结果，不写回文件
    """
    main()
