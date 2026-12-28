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

"""按本次门诊的有效收费明细换算快照用量，在药名映射前调用."""

from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import pandas as pd

from medical.data_utils.raw_data_clear import clear_xiqu_records as xiqu
from medical.data_utils.raw_data_clear import clear_zongyuan_records as zy
from medical.data_utils.snapshot_records.west_charges import convert_granules, is_granule, load_granule_factors


@lru_cache(maxsize=2)
def _factors(data_dir: Path):
    return load_granule_factors(data_dir / "西区颗粒换算_20261223.xlsx")


def _ordinary_doses(rows: pd.DataFrame, west: bool) -> dict:
    doses = defaultdict(set)
    for _, row in rows.iterrows():
        if west:
            name = xiqu.clean_text(row["项目名称"])
            unit = xiqu.clean_text(row["单位"])
            original = xiqu.normalize_number(row["单量"])
            grams = xiqu.herbal_dose_grams(xiqu.clean_text(row.get("规格")), original)
            converted = format(grams.normalize(), "f") if grams is not None else None
        else:
            if zy.clean_cell(row["费用类别"]) != "中药费":
                continue
            name = zy.clean_cell(row["医院项目名称"])
            unit = zy.clean_cell(row["计价单位"])
            original = zy.normalize_number(zy.phase2_original_drug_num(row))
            amount, new_unit = zy.phase2_drug_dose(row)
            converted = amount if new_unit == "g" else None
        # 同一处方中有规格不明或克数冲突的同名药时，不自动换算。
        doses[row["_rx_no"], name, unit, original].add(converted)
    return doses


def _set_grams(drug: dict) -> None:
    if "unit" in drug or "unit_name" not in drug:
        drug["unit"] = "g"
    if "unit_name" in drug:
        drug["unit_name"] = "g"


def convert_doses(ps: list[dict], rows: pd.DataFrame, *, west: bool, data_dir: Path, stats: Counter) -> None:
    """仅修改已核销且能按原始处方确定克数的明细，一次病历只计一次各类换算."""
    if not ps or rows.empty:
        return
    if west:
        rows = xiqu.active_prescription_rows(rows)
        rows = rows[rows["_category"].isin(xiqu.HERBAL_CATEGORIES)]
    doses = None
    counts = Counter()
    clean = xiqu.clean_text if west else zy.clean_cell
    for prescription in ps:
        kind = clean(prescription.get("drug_process_name"))
        if kind not in {"饮片", "颗粒", "代煎", "自煎"} and not kind.startswith("机械煎药"):
            continue
        number = prescription["prescription_order_id"]
        targets = []
        for drug in prescription["drugs"]:
            if west and is_granule(drug):
                targets.append(drug)
                continue
            unit = clean(drug.get("unit") or drug.get("unit_name"))
            if unit.lower() in {"", "克", "g"}:
                continue
            if doses is None:
                doses = _ordinary_doses(rows, west)
            old = drug.get("drug_num")
            key = (number, clean(drug.get("drug_name")), unit, xiqu.normalize_number(old))
            values = doses.get(key)
            if not values or len(values) != 1 or None in values:
                continue
            value = next(iter(values))
            if isinstance(old, str):
                drug["drug_num"] = value
            else:
                amount = float(value)
                drug["drug_num"] = int(amount) if amount.is_integer() else amount
            _set_grams(drug)
            counts["普通单位转克"] += 1
        if targets:
            # 不能用快照已取整的 drug_num 乘当量，也不能用本次就诊中其他处方的单量。
            source = rows[rows["_rx_no"].eq(number)]
            convert_granules(targets, source, _factors(data_dir), number, f"处方号={number}")
            for drug in targets:
                _set_grams(drug)
            prescription["drug_process_name"] = "饮片"
            counts["配方颗粒"] += len(targets)
    for name, count in counts.items():
        stats[name + "病历"] += 1
        stats[name + "明细"] += count
