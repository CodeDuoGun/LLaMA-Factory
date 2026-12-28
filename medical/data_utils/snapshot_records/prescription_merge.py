# Copyright 2025 the LlamaFactory team.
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

"""整方比较和总剂数校验，供标注及历史快照清洗共用."""

import re
from decimal import Decimal, InvalidOperation
from typing import Any

from medical.data_utils.raw_data_clear import clear_xiqu_records as xiqu


def _text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _drug_signature(prescription: dict, *, include_details: bool = False) -> tuple:
    """按药名、用量比较整张处方，忽略排列顺序但保留重复药味."""
    # 这里只筛选候选整方：10 和 "10.0" 等价；任一药名或用量无法比较，整张不参与分组。
    # 不把总剂数和处方号放入分组键，才能识别分开开具的同方（如 16 剂和 14 剂）。
    pairs = []
    for drug in prescription["drugs"]:
        name = _text(drug.get("drug_name"))
        try:
            number = Decimal(_text(drug.get("drug_num")))
        except InvalidOperation:
            return ()
        if not name or not number.is_finite():
            return ()
        if include_details:
            unit = _text(drug.get("unit") or drug.get("unit_name"))
            pairs.append((name, number, unit, _text(drug.get("decoction_name"))))
        else:
            pairs.append((name, number))
    return tuple(sorted(pairs))


def _dose_fields(ps: dict) -> tuple[int, str, str]:
    """核对三个剂数字段，生成保留原频次的描述模板."""
    dosage = _text(ps.get("dosage"))
    limit = _text(ps.get("use_limit"))
    desc = _text(ps.get("usage_desc"))
    # 同一张处方的三个字段是对同一总剂数的不同描述，不相加。允许缺项，但已填值不能冲突。
    counts = set()
    frequencies = set()
    if dosage:
        match = re.fullmatch(r"(?:共)?(\d+)\s*剂?", dosage)
        if not match:
            raise ValueError("dosage 格式不明确")
        counts.add(int(match[1]))
    if limit:
        # 例如 16_2 表示共 16 剂、每日 2 次，后缀不是剂数的倍数。
        match = re.fullmatch(r"(\d+)(?:_(\d+))?", limit)
        if not match:
            raise ValueError("use_limit 格式不明确")
        counts.add(int(match[1]))
        if match[2]:
            frequencies.add(match[2])
    if desc:
        match = re.match(r"^(?:共\s*)?(\d+)\s*剂", desc)
        if not match:
            raise ValueError("usage_desc 总剂数不明确")
        counts.add(int(match[1]))
        # 只替换开头的剂数，保留后面的频次、服法及标点，供跨处方比较和回填。
        desc = desc[: match.start(1)] + "{total}" + desc[match.end(1) :]
        frequency = xiqu.build_use_limit(_text(ps["usage_desc"])).partition("_")[2]
        if "每天一剂" in desc:
            frequency = "1"
        if frequency:
            frequencies.add(frequency)
    if len(counts) != 1 or 0 in counts or len(frequencies) > 1:
        raise ValueError("剂数缺失、为零或剂数与频次不一致")
    return counts.pop(), next(iter(frequencies), ""), desc or "共{total}剂"


def _total_dose_fields(group: list[dict], *, require_same_template: bool = True) -> dict:
    doses = [_dose_fields(p) for p in group]
    # 总院允许同一频次的不同书写方式，保留首张说明；其他流程仍要求模板一致。
    if len({frequency for _, frequency, _ in doses}) > 1 or (
        require_same_template and len({template for _, _, template in doses}) > 1
    ):
        raise ValueError("用药频次或用量说明不同")
    # 例如 16_2 + 14_2 得到 30_2；用第一张的书写格式回填总剂数，不累计每日次数。
    total = str(sum(count for count, _, _ in doses))
    _, frequency, template = doses[0]
    dosage = _text(group[0].get("dosage"))
    return {
        "dosage": re.sub(r"\d+", total, dosage) if dosage else total,
        "usage_desc": template.replace("{total}", total, 1),
        "use_limit": f"{total}_{frequency}" if frequency else total,
    }
