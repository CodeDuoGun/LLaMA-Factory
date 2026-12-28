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

"""西区收费明细的红冲核销与配方颗粒换算，供快照和标注清洗共用."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from decimal import ROUND_FLOOR, Decimal
from pathlib import Path
from typing import Any

import pandas as pd

from medical.data_utils.raw_data_clear import clear_xiqu_records as xiqu


def _text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def load_granule_factors(path: Path) -> dict[str, Decimal]:
    """按原药名读取当量值，同名药的当量必须唯一且为正数."""
    table = pd.read_excel(path, dtype=str, keep_default_na=False)
    factors = {}
    for name, value in table[["名称", "当量值"]].itertuples(index=False, name=None):
        name = _text(name)
        factor = Decimal(_text(value))
        if not name or not factor.is_finite() or factor <= 0 or factors.setdefault(name, factor) != factor:
            raise ValueError(f"{path} 药品名称或当量值异常: {name}={value}")
    return factors


def is_granule(drug: dict[str, Any]) -> bool:
    return _text(drug.get("unit_name") or drug.get("unit")) == "颗粒" or "配方颗粒" in _text(drug.get("drug_name"))


def convert_granules(
    targets: list[dict], rows: pd.DataFrame, factors: dict[str, Decimal], rx_no: str, context: str
) -> None:
    """从当前就诊的有效草药行定位未取整单量，换算后保留原名以供后续映射."""
    if not targets:
        return
    if rows.empty:
        raise ValueError(f"{context} 未找到对应西区处方")
    names = {_text(d.get("drug_name")) for d in targets}
    if missing := names - factors.keys():
        raise ValueError(f"{context} 缺少颗粒当量值: {sorted(missing)}")
    candidates = []
    for number, group in rows.groupby("_rx_no"):
        if rx_no and _text(rx_no) != "0" and _text(rx_no) != number:
            continue
        doses = {}
        for name, amount in group[["项目名称", "单量"]].itertuples(index=False, name=None):
            name = xiqu.clean_text(name)
            if name in names:
                doses.setdefault(name, set()).add(Decimal(xiqu.clean_text(amount)))
        if names == doses.keys() and doses not in candidates:
            candidates.append(doses)
    if len(candidates) > 1:
        # 同次就诊可能开出多张药名相同的处方，仅用未取整的原量消歧。
        for drug in targets:
            original = _text(drug.get("origin_drug_num"))
            if original:
                name = _text(drug["drug_name"])
                candidates = [doses for doses in candidates if Decimal(original) in doses[name]]
    if len(candidates) != 1:
        raise ValueError(f"{context} 匹配到 {len(candidates)} 张颗粒处方")
    amounts = {}
    for name, values in candidates[0].items():
        if len(values) != 1:
            raise ValueError(f"{context} {name} 存在多个单量")
        amount = next(iter(values))
        if not amount.is_finite() or amount <= 0:
            raise ValueError(f"{context} {name} 单量异常: {amount}")
        amounts[name] = int((amount * factors[name]).to_integral_value(rounding=ROUND_FLOOR))
    for drug in targets:
        drug["drug_num"] = amounts[_text(drug["drug_name"])]
        for field in ("unit", "unit_name"):
            if _text(drug.get(field)) == "颗粒":
                drug[field] = "g"


def _west_item_key(name: Any, amount: Any) -> tuple[str, str]:
    name = _text(name)
    if name.endswith("配方颗粒"):
        name = re.split(r"[（(]", name.removesuffix("配方颗粒"), maxsplit=1)[0].strip()
    return name, xiqu.normalize_number(amount)


def _annotated_item_key(drug: dict) -> tuple[str, str]:
    amount = drug.get("origin_drug_num")
    return _west_item_key(drug.get("drug_name"), drug.get("drug_num") if amount in (None, "") else amount)


def _source_item_key(row: dict) -> tuple[str, str]:
    column = "数量" if row["_category"] in xiqu.COUNT_BASED_CATEGORIES else "单量"
    return _west_item_key(row["项目名称"], row[column])


def _reversal_indices(drugs: list[dict], rows: list[dict]) -> set[int]:
    """按有效份数扣减，避免重复运行时再次扣减已核销或重新开具的明细."""
    if all(row["_reversed"] for row in rows):
        return set(range(len(drugs)))
    counted = rows[0]["_category"] in xiqu.COUNT_BASED_CATEGORIES
    source = defaultdict(list)
    for row in rows:
        unit = xiqu.clean_text(row["单位"]) if counted else ""
        source[(*_source_item_key(row), unit)].append(row["_reversed"])
    labels = defaultdict(list)
    for i, drug in enumerate(drugs):
        unit = _text(drug.get("unit") or drug.get("unit_name")) if counted else ""
        labels[(*_annotated_item_key(drug), unit)].append(i)

    removed = set()
    for key, flags in source.items():
        if not any(flags):
            continue
        indices = labels.get(key, [])
        # 饮片可能已经换算成克；只有同名药在原表和标注均只有一种用量时才能按药名回退。
        if not counted and not indices and sum(k[0] == key[0] for k in source) == 1:
            matches = [values for k, values in labels.items() if k[0] == key[0]]
            if len(matches) == 1:
                indices = matches[0]
        active = len(flags) - sum(flags)
        if active < len(indices) <= len(flags):
            removed.update(indices[: len(indices) - active])
    return removed


def prescription_drugs(prescription: dict) -> list[dict]:
    items = prescription.get("prescription_items") or {}
    return items.get("drugs", prescription.get("drugs", items.get("drugList", [])))


def filter_reversals(ps: list[dict], frame: pd.DataFrame, stats: Counter | None) -> list[dict]:
    """以本次就诊的正常收费行及其核销标记过滤处方，保留重开和未冲销的药品."""
    if frame.empty or not frame["_reversed"].any():
        return ps

    groups = {
        key: rows.to_dict("records") for key, rows in frame.groupby(["_rx_no", "_drug_process_name"], sort=False)
    }
    reserved = {_text(p.get("prescription_order_id")) for p in ps}
    result = []
    changed = False
    for p in ps:
        items = p.get("prescription_items") or {}
        drugs = prescription_drugs(p)
        rx = _text(p.get("prescription_order_id"))
        kind = _text(p.get("drug_process_name"))
        compatible = {kind}
        if kind in {"饮片", "颗粒", "膏方", "粉剂"}:
            compatible.update(("饮片", "颗粒"))
        if kind == "保健品":
            compatible.update(("中成药", "西药"))
        key = (rx, kind)
        if key not in groups:
            matches = [k for k in groups if k[0] == rx and k[1] in compatible]
            if len(matches) == 1:
                key = matches[0]
        if key not in groups and (not rx or (rx.isdecimal() and int(rx) < len(ps))):
            # 旧标注可能只有本地编号。相同重开处方先对应有效的一张，再对应被冲销的一张。
            signature = Counter(map(_annotated_item_key, drugs))
            matches = []
            for candidate, lines in groups.items():
                if candidate[0] in reserved or candidate[1] not in compatible:
                    continue
                amounts = Counter(map(_source_item_key, lines))
                if signature == amounts:
                    matches.append(candidate)
            if matches:
                key = min(matches, key=lambda k: sum(row["_reversed"] for row in groups[k]))
        rows = groups.pop(key, None)
        if not rows or not any(row["_reversed"] for row in rows):
            result.append(p)
            continue
        removed = _reversal_indices(drugs, rows)
        if not removed:
            result.append(p)
            continue
        changed = True
        kept = [drug for i, drug in enumerate(drugs) if i not in removed]
        if kept:
            if "drugs" in items or "drugs" not in p:
                field = "drugs" if "drugs" in items else "drugList"
                p = {**p, "prescription_items": {**items, field: kept}}
            else:
                p = {**p, "drugs": kept}
            result.append(p)
        if stats is not None:
            stats["红冲明细"] += len(removed)
            stats["整张红冲"] += int(not kept)
    if changed and stats is not None:
        stats["红冲病历"] += 1
    return result
