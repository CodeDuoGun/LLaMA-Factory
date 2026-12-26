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

"""用原始病历处方重新格式化并更新 MySQL 标注表的 ``ps`` 字段.

标注记录和原始记录通过 ``doctor_id + order_sn`` 对齐。标注目录只读取文件名为
``medical_records_labeled.jsonl`` 的文件作为更新白名单；原始目录递归读取所有
JSON/JSONL 文件。手写病历优先读取标注的 ``prescription_items.drugs``，统一输出为 ``ps[].drugs``；
其他二期医生直接使用标注文件中的 ``ps``，无需匹配原始文件；其他医生仍使用原始病历的 ``ps``。
原始处方复用 ``format_ps`` 格式化，已格式化的标注处方保留，不重复转换。
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import tempfile
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from datetime import datetime
from decimal import ROUND_FLOOR, Decimal, InvalidOperation
from functools import lru_cache
from io import BytesIO

from pathlib import Path
from typing import Any

from sqlalchemy import Table, update

from medical.constants import DOCTORS_MAPPING
from medical.data_utils.ai_medical_records import DEFAULT_TABLE_NAME, format_ps
from medical.data_utils.db_manager import DBManager
from medical.data_utils.clear_tool import (clean_doctor_advice, 
    normalize_special_drugs,
    expand_handwritten_drugs,
    map_offline_drug_names
    ) 
from medical.utils.log import logger
from medical.data_utils.prescription_output import assign_prescription_order_ids, flatten_prescription, is_online_inquiry
from medical.data_utils.raw_data_clear import clear_xiqu_records as xiqu


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LABELED_DIR = Path("/Users/tangxueduo/Projects/tcm-disease-gateway/data/labeled_records")
DEFAULT_RAW_DIR = PROJECT_ROOT / "medical/data/202301_online"

LABELED_RECORD_FILE_NAME = "medical_records_labeled.jsonl"
# 一期六位医生以外的二期名单，ID 复用统一医生映射，兼容同名医生的多个 ID。
PHASE2_DOCTOR_NAMES = {
    "于振宣",
    "刘兴志",
    "史大卓",
    "张文彭",
    "张雪亮",
    "李佩文",
    "李方洁",
    "杨宇飞",
    "高秀梅",
    "冯春祥",
    "崔霞",
    "杨宗艳",
    "王素梅",
    "钱彦方",
    "刘根尚",
    "朴炳奎",
    "张宗岐",
}
PHASE2_DOCTOR_IDS = {str(doctor_id) for doctor_id, name in DOCTORS_MAPPING.items() if name in PHASE2_DOCTOR_NAMES}
# 手写病历使用独立的标注处方清理逻辑；新增医生时在此补充姓名即可兼容其所有 ID。
HANDWRITTEN_DOCTOR_NAMES = {"朴炳奎", "张宗岐"}
HANDWRITTEN_DOCTOR_IDS = {
    str(doctor_id) for doctor_id, name in DOCTORS_MAPPING.items() if name in HANDWRITTEN_DOCTOR_NAMES
}
# True：匹配主药品表；False：跳过映射，按医生导出饮片和颗粒的去重药名。
HANDWRITTEN_DRUG_MAPPING = {
    677: False,  # 朴炳奎
    168: False,  # 张宗岐
}
HANDWRITTEN_DRUG_EXPORT_DIR = PROJECT_ROOT / "medical/data"
WEST_DOCTORS = {"于振宣", "刘兴志", "史大卓", "张文彭", "张雪亮", "李佩文", "李方洁", "杨宇飞", "高秀梅"}
WEST_DOCTOR_IDS = {str(k) for k, name in DOCTORS_MAPPING.items() if name in WEST_DOCTORS}
ZONGYUAN_MERGE_DOCTORS = {"钱彦方", "钱彦芳", "刘根尚", "冯春祥"}
ZONGYUAN_MERGE_IDS = {str(k) for k, name in DOCTORS_MAPPING.items() if name in ZONGYUAN_MERGE_DOCTORS}
PROCESS_BY_METHOD = {"制膏": "膏方", "打粉": "粉剂"}
EQUIVALENT_HERBAL_METHODS = {"代煎", "自煎", "水冲服", "机械煎药"}
COUNTED_TYPES = {"中成药", "西药", "保健品"}


RecordKey = tuple[str, str]


@dataclass(frozen=True)
class LabeledRecord:
    """A labeled record and its source location."""

    key: RecordKey
    doctor_id: Any
    order_sn: str
    path: Path
    line_number: int
    ps: list[dict[str, Any]] | None = None
    doctor_name: str = ""
    visit_time: str = ""
    inquiry_method: str = ""


@dataclass(frozen=True)
class RawPrescription:
    """The raw prescription and its source location."""

    ps: list[dict[str, Any]]
    path: Path
    record_number: int


@dataclass(frozen=True)
class PrescriptionUpdate:
    """One database ``ps`` update derived from a raw record."""

    key: RecordKey
    doctor_id: Any
    order_sn: str
    ps: list[dict[str, Any]]
    labeled_path: Path
    raw_path: Path


def _text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _record_key(record: Mapping[str, Any], *, path: Path, position: int) -> RecordKey:
    doctor_id = _text(record.get("doctor_id"))
    order_sn = _text(record.get("order_sn"))
    if not doctor_id or not order_sn:
        raise ValueError(f"{path} 第 {position} 条记录缺少 doctor_id/order_sn，无法与标注表记录匹配")
    return doctor_id, order_sn


def _iter_json_records(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    """Yield ``(position, record)`` pairs from JSONL or JSON files."""
    if path.suffix.lower() == ".jsonl":
        with path.open(encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path} 第 {line_number} 行不是合法 JSON: {exc}") from exc
                if not isinstance(value, dict):
                    raise ValueError(f"{path} 第 {line_number} 行必须是 JSON 对象")
                yield line_number, value
        return

    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path} 不是合法 JSON: {exc}") from exc

    if isinstance(value, list):
        records = value
    elif isinstance(value, dict):
        records = [value]
    else:
        raise ValueError(f"{path} 顶层必须是 JSON 数组或对象")

    for position, record in enumerate(records, start=1):
        if not isinstance(record, dict):
            raise ValueError(f"{path} 第 {position} 条记录必须是 JSON 对象")
        yield position, record


def _data_files(root: Path, *, file_name: str | None = None) -> list[Path]:
    """Recursively find JSON data files, optionally matching an exact filename."""
    if not root.is_dir():
        raise FileNotFoundError(f"数据目录不存在: {root}")
    if file_name is not None:
        return sorted(path for path in root.rglob("*") if path.is_file() and path.name == file_name)
    return sorted(path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in {".json", ".jsonl"})


def load_labeled_records(root: Path, doctor_ids: set[str] | None = None) -> dict[RecordKey, LabeledRecord]:
    """Load recursive ``medical_records_labeled.jsonl`` files as the update whitelist."""
    records: dict[RecordKey, LabeledRecord] = {}
    files = _data_files(root, file_name=LABELED_RECORD_FILE_NAME)
    if not files:
        raise FileNotFoundError(f"标注目录中没有 {LABELED_RECORD_FILE_NAME}: {root}")

    for path in files:
        for line_number, record in _iter_json_records(path):
            key = _record_key(record, path=path, position=line_number)
            if doctor_ids is not None and key[0] not in doctor_ids:
                continue
            if key in records:
                previous = records[key]
                raise ValueError(
                    f"标注数据存在重复 doctor_id/order_sn={key[0]}/{key[1]}: "
                    f"{previous.path}:{previous.line_number} 和 {path}:{line_number}"
                )
            records[key] = LabeledRecord(
                key=key,
                doctor_id=record["doctor_id"],
                order_sn=key[1],
                path=path,
                line_number=line_number,
                ps=record.get("ps"),
                doctor_name=_text(record.get("doctor_name")),
                visit_time=_text(record.get("created_at") or record.get("start_time")),
                inquiry_method=_text(record.get("inquiry_method")),
            )

    if not records:
        raise ValueError(f"标注目录中没有符合 doctor_id 筛选条件的记录: {root}")
    return records


def load_raw_prescriptions(root: Path, target_keys: set[RecordKey]) -> dict[RecordKey, RawPrescription]:
    """Find raw prescriptions for the requested labeled-record keys."""
    prescriptions: dict[RecordKey, RawPrescription] = {}
    for path in _data_files(root):
        for record_number, record in _iter_json_records(path):
            try:
                key = _record_key(record, path=path, position=record_number)
            except ValueError:
                # Ignore unrelated malformed rows; only requested keys need to be matched.
                continue
            if key not in target_keys:
                continue
            if key in prescriptions:
                previous = prescriptions[key]
                raise ValueError(
                    f"原始数据存在重复 doctor_id/order_sn={key[0]}/{key[1]}: "
                    f"{previous.path}:{previous.record_number} 和 {path}:{record_number}"
                )
            raw_ps = record.get("ps")
            if not isinstance(raw_ps, list):
                raise ValueError(
                    f"原始数据 {path} 第 {record_number} 条记录的 ps 不是数组: doctor_id={key[0]}, order_sn={key[1]}"
                )
            prescriptions[key] = RawPrescription(
                ps=raw_ps,
                path=path,
                record_number=record_number,
            )

    missing = sorted(target_keys - prescriptions.keys())
    if missing:
        preview = ", ".join(f"{doctor_id}/{order_sn}" for doctor_id, order_sn in missing[:20])
        suffix = "" if len(missing) <= 20 else f" 等 {len(missing)} 条"
        raise ValueError(f"原始数据中找不到对应记录: {preview}{suffix}")
    return prescriptions


@lru_cache(maxsize=1)
def _granule_factors() -> dict[str, Decimal]:
    import pandas as pd

    path = PROJECT_ROOT / "medical/data/西区颗粒换算_20261223.xlsx"
    table = pd.read_excel(path, dtype=str, keep_default_na=False)
    factors = {}
    for name, value in table[["名称", "当量值"]].itertuples(index=False, name=None):
        name = _text(name)
        factor = Decimal(_text(value))
        if not name or not factor.is_finite() or factor <= 0 or factors.setdefault(name, factor) != factor:
            raise ValueError(f"{path} 药品名称或当量值异常: {name}={value}")
    return factors


@lru_cache(maxsize=1)
def _west_source(path: Path):
    return xiqu.prepare_prescription_data(path)


@lru_cache(maxsize=1)
def _reversal_source(path: Path):
    frame = _west_source(path)
    orders = frame.loc[frame["_reversed"], "_mzh"]
    # 同门诊的有效处方也用于区分红冲后重开，以及已经清理过的标注。
    affected = frame[frame["_mzh"].isin(orders)]
    return {key: rows for key, rows in affected.groupby("_mzh", sort=False)}


@lru_cache(maxsize=2)
def _granule_source(path: Path):
    frame = xiqu.active_prescription_rows(_west_source(path))
    herbs = frame[frame["_category"].isin(xiqu.HERBAL_CATEGORIES)]
    columns = ["_mzh", "_fee_date", "_rx_no", "项目名称", "单量"]
    return {key: rows for key, rows in herbs[columns].groupby("_mzh", sort=False)}


def _is_granule(drug: dict[str, Any]) -> bool:
    return _text(drug.get("unit_name") or drug.get("unit")) == "颗粒" or "配方颗粒" in _text(drug.get("drug_name"))


def convert_granule_doses(
    prescription: dict[str, Any], *, doctor_id: int, order_sn: str, visit_time: str = "", rx_no: Any = None
) -> None:
    """用西区原处方单量换算，避免使用已取整或已换算的 drug_num。"""
    if prescription.get("drug_process_name") not in ("饮片", "颗粒"):
        return
    targets = [drug for drug in prescription["drugs"] if _is_granule(drug)]
    if not targets:
        return
    doctor = DOCTORS_MAPPING.get(int(doctor_id))
    source = _granule_source(xiqu.DEFAULT_DATA_DIR / f"{doctor}.xlsx")
    order = xiqu.get_base_order_no(order_sn, visit_time, source.keys())
    visit = xiqu.parse_datetime(visit_time)
    rows = xiqu.select_prescriptions_for_record(
        {"_mzh": order, "_visit_date": visit.date() if visit is not None else None}, source
    )
    context = f"order_sn={order_sn}, 处方号={rx_no}"
    if rows.empty:
        raise ValueError(f"{context} 未找到对应西区处方")
    factors = _granule_factors()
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
    prescription["drug_process_name"] = "饮片"
    # 原始名称用于查当量，完成换算后才对这些药品做主药名映射。
    map_offline_drug_names(
        {"drug_process_name": "饮片", "drugs": targets}, doctor_id=doctor_id, order_sn=order_sn
    )


def _drug_signature(prescription: dict, *, include_details: bool = False) -> tuple:
    """按药名、用量比较整张处方，忽略排列顺序但保留重复药味。"""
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
    """核对三个剂数字段，生成保留原频次的描述模板。"""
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
        desc = desc[:match.start(1)] + "{total}" + desc[match.end(1):]
        frequency = xiqu.build_use_limit(_text(ps["usage_desc"])).partition("_")[2]
        if "每天一剂" in desc:
            frequency = "1"
        if frequency:
            frequencies.add(frequency)
    if len(counts) != 1 or 0 in counts or len(frequencies) > 1:
        raise ValueError("剂数缺失、为零或剂数与频次不一致")
    return counts.pop(), next(iter(frequencies), ""), desc or "共{total}剂"


def _check_instructions(group: list[dict]) -> None:
    # 饮片仅在比较时忽略用法、医嘱并允许四种煎法互通，合并后保留第一张的原值。
    herbal_slices = all(p.get("drug_process_name") == "饮片" for p in group)
    fields = ("drug_process_name", "decocting_method", "produce_merchant")
    if not herbal_slices:
        fields += ("usage_type", "doctor_advice")
    for field in fields:
        values = {_text(p.get(field)) for p in group}
        if herbal_slices and field == "decocting_method" and values <= EQUIVALENT_HERBAL_METHODS:
            continue
        if len(values) > 1:
            raise ValueError(f"{field} 不同")


def _combined_doses(group: list[dict]) -> dict:
    """药名和每剂用量相同只是候选条件；整组通过校验才返回要更新的三个字段。"""
    if any(p.get("drug_process_name") not in {"饮片", "膏方", "粉剂"} for p in group):
        raise ValueError("非可合并草药处方")
    # 处方级煎法可以等价，但每味药的单位、特殊煎法仍须逐一相同。
    _check_instructions(group)
    details = {
        tuple(sorted(
            (_text(d["drug_name"]), Decimal(_text(d["drug_num"])), _text(d.get("unit")), _text(d.get("decoction_name")))
            for d in p["drugs"]
        ))
        for p in group
    }
    if len(details) > 1:
        raise ValueError("药品单位或特殊煎法不同")
    return _total_dose_fields(group)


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


@lru_cache(maxsize=2)
def _counted_source(path: Path) -> dict:
    frame = xiqu.active_prescription_rows(_west_source(path))
    counted = frame[frame["_category"].isin(xiqu.COUNT_BASED_CATEGORIES)]
    return {key: rows for key, rows in counted.groupby("_mzh", sort=False)}


def _counted_rows(doctor: str, order_sn: str, visit_time: str) -> list[dict]:
    path = xiqu.DEFAULT_DATA_DIR / f"{doctor}.xlsx"
    if not path.is_file():
        logger.warning(f"order_sn={order_sn} 缺少西区收费表 {path}，保留原明细")
        return []
    source = _counted_source(path)
    order = xiqu.get_base_order_no(order_sn, visit_time, source.keys())
    rows = xiqu.select_prescriptions_for_record(
        {"_mzh": order, "_visit_date": xiqu.visit_date(visit_time)}, source
    )
    return rows.to_dict("records")


def _quantity(value: Any) -> Decimal:
    try:
        amount = Decimal(_text(value))
    except InvalidOperation as exc:
        raise ValueError("开具数量不是数字") from exc
    if not amount.is_finite() or not amount:
        raise ValueError("开具数量无效")
    return amount


def _active_entries(rows: list[dict], kind: str, name: str, keys: list[tuple]) -> list[int]:
    """西区标注只含正常收费行。每笔红冲仅抵消同处方、同药、同单位和数量的一行。"""
    charges = Counter()
    reversals = Counter()
    details = defaultdict(set)
    rx_numbers = {key[0] for key in keys}
    for row in rows:
        if row["_rx_no"] not in rx_numbers or row["_drug_process_name"] != kind:
            continue
        if xiqu.clean_text(row["项目名称"]) != name:
            continue
        amount = _quantity(row["数量"])
        key = (row["_rx_no"], xiqu.clean_text(row["单位"]), abs(amount))
        status = xiqu.clean_text(row["收费标志"])
        if status == "被红冲" and amount < 0:
            reversals[key] += 1
        elif status == "正常" and amount > 0:
            charges[key] += 1
        else:
            raise ValueError("收费标志与数量正负不符")
        details[key].add(tuple(xiqu.clean_text(row.get(k)) for k in ("规格", "剂量", "用法", "频次")))
    if charges != Counter(keys) or not reversals <= charges or charges == reversals:
        raise ValueError("西区收费明细与标注不一致、红冲无法配对或无有效数量")
    active = []
    for i, key in enumerate(keys):
        if reversals[key]:
            reversals[key] -= 1
        else:
            active.append(i)
    active_details = set().union(*(details[keys[i]] for i in active))
    if any(len(values) > 1 for values in details.values()) or len(active_details) > 1:
        raise ValueError("西区原表规格、剂量、用法或频次不同")
    return active


def _counted_dose_fields(group: list[dict]) -> dict:
    """只累计独立单药处方的明确总剂数，保留每次几片等服药说明。"""
    if any(len(p["drugs"]) != 1 for p in group):
        if len({tuple(_text(p.get(k)) for k in ("use_limit", "usage_desc", "dosage")) for p in group}) > 1:
            raise ValueError("多药处方的用量说明不同")
        return {}
    counts = [{} for _ in group]
    for field, pattern in (
        ("use_limit", r"\d+(?:_\d+)?$"),
        ("usage_desc", r"(?:共\s*)?\d+\s*剂"),
        ("dosage", r"(?:共)?\d+\s*剂?$"),
    ):
        values = [_text(p.get(field)) for p in group]
        if all(re.match(pattern, value) for value in values):
            for count, value in zip(counts, values, strict=True):
                count[field] = value
        elif len(set(values)) > 1:
            raise ValueError(f"{field} 用量说明不同")
    if not counts[0]:
        return {}
    totals = _total_dose_fields(counts)
    return {key: totals[key] for key in counts[0]}


def _combine_counted(
    group: list[dict], drugs: list[dict], rows: list[dict] | None
) -> tuple[int, int, dict, dict]:
    """汇总开具数量，不用单次剂量、频次或包装数推算药品数量。"""
    keys = [
        (_text(p.get("prescription_order_id")), _text(d.get("unit") or d.get("unit_name")), _quantity(d.get("drug_num")))
        for p, d in zip(group, drugs, strict=True)
    ]
    if any(not unit or amount <= 0 for _, unit, amount in keys):
        raise ValueError("单位缺失或开具数量非正")
    active = list(range(len(keys)))
    if rows is not None:
        active = _active_entries(rows, group[0]["drug_process_name"], _text(drugs[0]["drug_name"]), keys)
    first = active[0]
    if len(active) == 1:
        return first, len(keys) - 1, drugs[first], {}
    if len({keys[i][1] for i in active}) > 1:
        raise ValueError("药品单位不同")
    for field in ("spec", "spec_name", "drug_spec", "spec_number", "dosage", "use_limit_text", "produce_merchant"):
        if len({_text(drugs[i].get(field)) for i in active}) > 1:
            raise ValueError(f"药品 {field} 不同")
    effective = [group[i] for i in active]
    _check_instructions(effective)
    fields = _counted_dose_fields(effective)
    total = sum(keys[i][2] for i in active)
    if isinstance(drugs[first]["drug_num"], str):
        number = format(total.normalize(), "f")
    else:
        number = int(total) if total == int(total) else float(total)
    return first, len(keys) - len(active), {**drugs[first], "drug_num": number}, fields


def process_zongyuan_duplicate_prescriptions(
    prescriptions: list[dict], *, order_sn: str, merge: bool = False, stats: Counter | None = None
) -> list[dict]:
    """总院按单病历的整方和等效煎法分组，只累加剂数，保留首张处方及其药品明细。"""
    if len(prescriptions) < 2:
        return prescriptions
    groups = defaultdict(list)
    for index, ps in enumerate(prescriptions):
        kind = _text(ps.get("drug_process_name"))
        if kind not in {"饮片", "颗粒", "膏方", "粉剂"}:
            continue
        details = _drug_signature(ps, include_details=True)
        if not details:
            continue
        method = _text(ps.get("decocting_method"))
        # 总院会在机械煎药后附包装规格，如“机械煎药（200ml*2）”。
        if re.fullmatch(r"机械煎药\s*[（(]\s*\d+\s*ml\s*[*×x]\s*\d+\s*[）)]", method, re.I):
            method = "机械煎药"
        if method in EQUIVALENT_HERBAL_METHODS:
            method = "机械煎药"
        groups[kind, method, details].append(index)

    if stats is None:
        stats = Counter()
    removed = set()
    duplicates = [indices for indices in groups.values() if len(indices) > 1]
    if duplicates:
        stats["重复病历"] += 1
    for indices in duplicates:
        stats["重复组"] += 1
        group = [prescriptions[i] for i in indices]
        numbers = [p.get("prescription_order_id") for p in group]
        try:
            fields = _total_dose_fields(group, require_same_template=False)
        except ValueError as exc:
            logger.warning(f"order_sn={order_sn} 总院处方号={numbers} 保留原处方：{exc}")
            continue
        stats["可合并组"] += 1
        if merge:
            group[0].update(fields)
            removed.update(indices[1:])
            stats["合并组"] += 1
        action = "已合并" if merge else "可合并（仅检查）"
        logger.info(f"order_sn={order_sn} 总院处方号={numbers} {action}：{fields}")
    return [ps for i, ps in enumerate(prescriptions) if i not in removed]


def process_duplicate_prescriptions(
    prescriptions: list[dict], *, order_sn: str, merge: bool = False, stats: Counter | None = None,
    west_doctor: str = "", visit_time: str = "",
) -> list[dict]:
    """同一病历内草药按整方合并剂数，中成药、西药按同类同名明细合并开具量。"""
    # 分组范围仅限本条病历。中成药和西药另按药品明细统计，不计入“重复整方”。
    groups = defaultdict(list)
    counted = defaultdict(list)
    for i, ps in enumerate(prescriptions):
        kind = _text(ps.get("drug_process_name"))
        if kind in COUNTED_TYPES:
            for j, drug in enumerate(ps["drugs"]):
                if name := _text(drug.get("drug_name")):
                    counted[kind, name].append((i, j))
        elif len(prescriptions) > 1 and (signature := _drug_signature(ps)):
            groups[signature].append(i)
    duplicates = [indices for indices in groups.values() if len(indices) > 1]
    repeated = {key: locs for key, locs in counted.items() if len(locs) > 1}
    if not duplicates and not repeated:
        return prescriptions
    if stats is None:
        stats = Counter()
    stats["重复病历"] += 1
    stats["重复组"] += len(duplicates)
    stats["同名药组"] += len(repeated)
    logger.info(f"order_sn={order_sn} 重复整方 {len(duplicates)} 组，中成药/西药同名明细 {len(repeated)} 组")
    removed = set()
    for indices in duplicates:
        group = [prescriptions[i] for i in indices]
        numbers = [_text(p.get("prescription_order_id")) for p in group]
        try:
            fields = _combined_doses(group)
        except ValueError as exc:
            # 一张不符合就保留整组，不从中挑选部分处方合并。
            logger.warning(f"order_sn={order_sn} 处方号={numbers} 保留原处方：{exc}")
            continue
        # “可合并”只表示校验通过。--merge-duplicates 控制内存合并，--dry-run 控制是否落盘或写库。
        stats["可合并组"] += 1
        if merge:
            # 保留 ps 中第一张的处方号及每味药的 drug_num，仅更新 dosage、usage_desc、use_limit。
            group[0].update(fields)
            removed.update(indices[1:])
            stats["合并组"] += 1
        else:
            logger.info(f"order_sn={order_sn} 处方号={numbers} 可合并（仅检查，未合并）：{fields}")
    rows = _counted_rows(west_doctor, order_sn, visit_time) if repeated and west_doctor else None
    drop = defaultdict(set)
    for (kind, name), locations in repeated.items():
        group = [prescriptions[i] for i, _ in locations]
        drugs = [prescriptions[i]["drugs"][j] for i, j in locations]
        context = f"order_sn={order_sn} drug_process_name={kind} drug_name={name}"
        try:
            first, reversed_count, combined, fields = _combine_counted(group, drugs, rows)
        except ValueError as exc:
            logger.warning(f"{context} 保留原明细：{exc}")
            continue
        stats["可合并同名药组"] += 1
        stats["匹配红冲明细"] += reversed_count
        if merge:
            i, j = locations[first]
            prescriptions[i]["drugs"][j] = combined
            prescriptions[i].update(fields)
            for index, (i, j) in enumerate(locations):
                if index != first:
                    drop[i].add(j)
            stats["合并同名药组"] += 1
        action = "合并" if merge else "可合并（仅检查）"
        logger.info(
            f"{context} {action}：红冲 {reversed_count} 行，保留处方号={group[first].get('prescription_order_id')} "
            f"drug_num={combined['drug_num']} unit={combined.get('unit') or combined.get('unit_name')}"
        )
    for i, indices in drop.items():
        ps = prescriptions[i]
        ps["drugs"] = [d for j, d in enumerate(ps["drugs"]) if j not in indices]
        if not ps["drugs"]:
            removed.add(i)
    return [ps for i, ps in enumerate(prescriptions) if i not in removed]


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
    """按有效份数扣减，避免重复运行时再次扣减已核销或重新开具的明细。"""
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
            removed.update(indices[:len(indices) - active])
    return removed


def _prescription_drugs(prescription: dict) -> list[dict]:
    items = prescription.get("prescription_items") or {}
    return items.get("drugs", prescription.get("drugs", items.get("drugList", [])))


def _format_ps_preview(ps: list[dict]) -> str:
    """逐张显示剂数、用法和煎法，药名和数量按原顺序拼接，保留重复药品。"""
    lines = []
    for p in ps:
        number = _text(p.get("prescription_order_id")) or "未编号"
        kind = _text(p.get("drug_process_name")) or "未分类"
        details = "，".join(
            f"{_text(d.get('drug_name')) or '未命名'} {_text(d.get('drug_num')) or '-'}"
            for d in _prescription_drugs(p)
        )
        metadata = {key: p.get(key, "") for key in ("dosage", "usage_desc", "use_limit", "decocting_method")}
        lines.append(f"  处方号={number} [{kind}] {metadata}\n    {details or '无药品'}")
    return "\n".join(lines) or "  无处方"


def _print_ps_comparison(
    before: list[dict], after: list[dict], *, location: str, doctor: str, order_sn: str,
    reversal: tuple[list[dict], list[dict]] | None = None,
) -> None:
    """按病历一起打印原始、红冲和最终处方，避免将中间状态误认为合并结果。"""
    if not location or (before == after and reversal is None):
        return
    sections = [
        f"\n[处方处理明细] {location} 医生={doctor} order_sn={order_sn} 处方数={len(before)} -> {len(after)}",
        f"处理前 ps：\n{_format_ps_preview(before)}",
    ]
    if reversal is not None:
        charged, active = reversal
        sections.extend([
            f"红冲前 ps：\n{_format_ps_preview(charged)}",
            f"红冲后 ps：\n{_format_ps_preview(active)}",
        ])
    sections.append(f"最终处理后 ps：\n{_format_ps_preview(after)}")
    print("\n".join(sections), flush=True)


def _filter_west_reversals(
    ps: list[dict], *, doctor: str, order_sn: str, visit_time: str, stats: Counter | None,
) -> list[dict]:
    """核销发生在颗粒换算和重复合并前，不依赖是否启用同方合并。"""
    if not ps or not order_sn:
        return ps
    if not visit_time and not xiqu.normalize_outpatient_no(order_sn).isdecimal():
        return ps
    path = xiqu.DEFAULT_DATA_DIR / f"{doctor}.xlsx"
    if not path.is_file():
        logger.warning(f"order_sn={order_sn} 缺少西区收费表 {path}，无法核对红冲")
        return ps
    source = _reversal_source(path)
    order = xiqu.get_base_order_no(order_sn, visit_time, source.keys())
    if not order:
        return ps
    frame = xiqu.select_prescriptions_for_record(
        {"_mzh": order, "_visit_date": xiqu.visit_date(visit_time)}, source
    )
    if frame.empty or not frame["_reversed"].any():
        return ps

    groups = {
        key: rows.to_dict("records")
        for key, rows in frame.groupby(["_rx_no", "_drug_process_name"], sort=False)
    }
    reserved = {_text(p.get("prescription_order_id")) for p in ps}
    result = []
    changed = False
    for p in ps:
        items = p.get("prescription_items") or {}
        drugs = _prescription_drugs(p)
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


def format_labeled_prescriptions(
    ps: Any, *, order_sn: str, doctor_id: int, visit_time: str = "", doctor_name: str = "",
    merge_duplicates: bool = False, stats: Counter | None = None, preview_location: str = "",
    original_ps: list[dict] | None = None, inquiry_method: str = "",
) -> list[dict[str, Any]]:
    """兼容二期标注文件中的原始、已格式化及混合处方，禁止缺失值清空数据库."""
    if not isinstance(ps, list):
        raise ValueError(f"order_sn={order_sn} 标注 ps 必须是数组，不能缺失或为 null")
    west_doctor = DOCTORS_MAPPING[int(doctor_id)] if _text(doctor_id) in WEST_DOCTOR_IDS else _text(doctor_name)
    if is_online_inquiry(inquiry_method, order_sn):
        # 线上一个处方订单可含不同子处方，只统一结构，不套用线下收费表核销和同方合并。
        online_ps = format_ps(ps, order_sn=order_sn)
        _print_ps_comparison(
            original_ps if original_ps is not None else ps, online_ps,
            location=preview_location, doctor=west_doctor or str(doctor_id), order_sn=order_sn,
        )
        return online_ps
    west = west_doctor in WEST_DOCTORS
    before_reversal = ps
    if west:
        ps = _filter_west_reversals(
            ps, doctor=west_doctor, order_sn=order_sn, visit_time=visit_time, stats=stats,
        )
    result = format_ps(ps, order_sn=order_sn)
    for prescription in result:
        # 缺号时 format_ps 在单条病历内从 0 编号，不能拿本地序号查西区处方号。
        number = prescription["prescription_order_id"]
        convert_granule_doses(
            prescription, doctor_id=doctor_id, order_sn=order_sn, visit_time=visit_time,
            rx_no=number if number >= len(result) else None,
        )
        if west and (process := PROCESS_BY_METHOD.get(_text(prescription.get("decocting_method")))):
            if stats is not None and prescription.get("drug_process_name") != process:
                stats[process] += 1
            prescription["drug_process_name"] = process
    if stats is not None:
        _count_conversions(ps, result, stats)
    if _text(doctor_id) in ZONGYUAN_MERGE_IDS or _text(doctor_name) in ZONGYUAN_MERGE_DOCTORS:
        final_ps = process_zongyuan_duplicate_prescriptions(
            result, order_sn=order_sn, merge=merge_duplicates, stats=stats
        )
    else:
        final_ps = process_duplicate_prescriptions(
            result, order_sn=order_sn, merge=merge_duplicates, stats=stats,
            west_doctor=west_doctor if west else "", visit_time=visit_time,
        )
    _print_ps_comparison(
        original_ps if original_ps is not None else before_reversal, final_ps,
        location=preview_location, doctor=west_doctor or str(doctor_id), order_sn=order_sn,
        reversal=(before_reversal, ps) if before_reversal != ps else None,
    )
    return final_ps



def restore_summary_prescription(prescription: dict[str, Any]) -> None:
    """将仅有药名摘要的旧处方转换为单药明细，缺失的用法和医嘱留空."""
    items = prescription.get("prescription_items")
    if "drugs" in prescription or (items is not None and "drugs" in items):
        return
    summary = _text(prescription.get("prescription_summary"))
    if not summary:
        return
    if items is None:
        items = prescription["prescription_items"] = {}
    items["drugs"] = [{"drug_num": "", "drug_name": summary, "unit_name": "", "decoction_name": ""}]
    prescription.pop("prescription_summary")


def _export_handwritten_drugs(exports: dict[int, set[str]]) -> None:
    """每位医生的饮片、颗粒共用一份清单，整批处理成功后再替换旧文件。"""
    if not exports:
        return
    from openpyxl import Workbook

    for doctor_id, names in exports.items():
        path = HANDWRITTEN_DRUG_EXPORT_DIR / f"{doctor_id}_drugs.xlsx"
        workbook = Workbook()
        sheet = workbook.active
        sheet.title = "药品名称"
        sheet.append(["drug_name"])
        for row, name in enumerate(sorted(names), 2):
            sheet.cell(row, 1, name).data_type = "s"
        sheet.freeze_panes = "A2"
        sheet.auto_filter.ref = sheet.dimensions
        sheet.column_dimensions["A"].width = 36
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as directory:
            temporary = Path(directory) / path.name
            workbook.save(temporary)
            temporary.replace(path)
        print(f"饮片、颗粒去重药名 {len(names)} 个，已导出：{path}")


def format_handwritten_prescriptions(
    ps: Any, *, order_sn: str, doctor_id: int, merge_duplicates: bool = False, stats: Counter | None = None,
    preview_location: str = "", drug_exports: dict[int, set[str]] | None = None,
) -> list[dict[str, Any]]:
    """将手写标注药品统一输出到 ps[].drugs，优先读取嵌套药品.

    特殊药名清理和复方拆分后，按医生配置匹配主药品表或收集未映射的药名。
    """
    if not isinstance(ps, list):
        raise ValueError(f"order_sn={order_sn} 标注 ps 必须是数组，不能缺失或为 null")
    doctor_id = int(doctor_id)
    match_master_drugs = HANDWRITTEN_DRUG_MAPPING.get(doctor_id, True)
    drug_names = drug_exports.setdefault(doctor_id, set()) if not match_master_drugs and drug_exports is not None else None
    result = []
    for index, prescription in enumerate(ps, start=1):
        if not isinstance(prescription, dict):
            raise ValueError(f"order_sn={order_sn} 第 {index} 张处方必须是对象")
        cleaned = copy.deepcopy(prescription)
        items = cleaned.get("prescription_items")
        if items is not None and not isinstance(items, dict):
            raise ValueError(f"order_sn={order_sn} 第 {index} 张处方 prescription_items 必须是对象")
        items = cleaned["prescription_items"] = items or {}
        if "drugs" in cleaned:
            items.setdefault("drugs", cleaned.pop("drugs"))
        restore_summary_prescription(cleaned)
        drugs = items.setdefault("drugs", [])
        if not isinstance(drugs, list) or any(not isinstance(drug, dict) for drug in drugs):
            raise ValueError(f"order_sn={order_sn} 第 {index} 张处方 drugs 必须是对象数组")
        flatten_prescription(cleaned)
        clean_doctor_advice(cleaned)
        normalize_special_drugs(cleaned)
        expand_handwritten_drugs(cleaned, order_sn=order_sn)
        if _text(cleaned.get("drug_process_name")) in {"饮片", "颗粒"}:
            if match_master_drugs:
                # 已按处方类型筛选，避免映射函数的手写医生默认过滤器跳过颗粒。
                map_offline_drug_names(cleaned, doctor_id=doctor_id, order_sn=order_sn, apply_doctor_filter=False)
            elif drug_names is not None:
                drug_names.update(name for drug in cleaned["drugs"] if (name := _text(drug.get("drug_name"))))

        result.append(cleaned)
    assign_prescription_order_ids(result)
    final_ps = process_duplicate_prescriptions(result, order_sn=order_sn, merge=merge_duplicates, stats=stats)
    _print_ps_comparison(ps, final_ps, location=preview_location, doctor=str(doctor_id), order_sn=order_sn)
    return final_ps


def get_labeled_prescription_processor(
    doctor_id: Any = None, doctor_name: str = ""
) -> Callable[..., list[dict[str, Any]]] | None:
    """按医生 ID 或姓名选择标注 ps 处理函数；返回 None 表示使用原始病历."""
    doctor_id = _text(doctor_id)
    doctor_name = _text(doctor_name)
    if doctor_id in HANDWRITTEN_DOCTOR_IDS or doctor_name in HANDWRITTEN_DOCTOR_NAMES:
        return format_handwritten_prescriptions
    if doctor_id in PHASE2_DOCTOR_IDS or doctor_name in PHASE2_DOCTOR_NAMES | ZONGYUAN_MERGE_DOCTORS:
        return format_labeled_prescriptions
    return None


def build_update_plan(
    labeled_records: Mapping[RecordKey, LabeledRecord],
    raw_prescriptions: Mapping[RecordKey, RawPrescription],
    *,
    merge_duplicates: bool = False,
    stats: Counter | None = None,
    dry_run: bool = False,
) -> list[PrescriptionUpdate]:
    """按医生路由标注 ps 处理函数，其他医生使用原始 ps，建立更新计划."""
    updates: list[PrescriptionUpdate] = []
    exports: dict[int, set[str]] = {}
    for key, labeled in labeled_records.items():
        processor = get_labeled_prescription_processor(labeled.doctor_id, labeled.doctor_name)
        if processor is not None:
            source_path = labeled.path
            position = labeled.line_number
            try:
                options = {"preview_location": f"{source_path}:{position}" + (" (预览)" if dry_run else "")}
                if processor is format_labeled_prescriptions:
                    options.update(
                        visit_time=labeled.visit_time, doctor_name=labeled.doctor_name, inquiry_method=labeled.inquiry_method
                    )
                elif processor is format_handwritten_prescriptions:
                    options["drug_exports"] = exports
                formatted_ps = processor(
                    labeled.ps, doctor_id=labeled.doctor_id, order_sn=labeled.order_sn,
                    merge_duplicates=merge_duplicates, stats=stats, **options
                )
            except Exception as exc:
                raise ValueError(
                    f"标注处方格式化失败: doctor_id={key[0]}, order_sn={key[1]}, 文件={source_path} 第 {position} 行"
                ) from exc
        else:
            raw = raw_prescriptions[key]
            source_path = raw.path
            position = raw.record_number
            try:
                formatted_ps = format_ps(raw.ps, order_sn=labeled.order_sn)
            except Exception as exc:
                raise ValueError(
                    f"格式化处方失败: doctor_id={key[0]}, order_sn={key[1]}, 文件={source_path} 第 {position} 条"
                ) from exc
        updates.append(
            PrescriptionUpdate(
                key=key,
                doctor_id=labeled.doctor_id,
                order_sn=labeled.order_sn,
                ps=formatted_ps,
                labeled_path=labeled.path,
                raw_path=source_path,
            )
        )
    _export_handwritten_drugs(exports)
    return updates


def _chunks(values: list[Any], size: int) -> Iterator[list[Any]]:
    if size <= 0:
        raise ValueError("batch_size 必须大于 0")
    for start in range(0, len(values), size):
        yield values[start : start + size]


def _preflight_database_rows(
    manager: DBManager,
    table_name: str,
    updates: Iterable[PrescriptionUpdate],
    batch_size: int,
) -> Table:
    """Validate that every planned key exists before any write is attempted."""
    table = manager.refresh_table(table_name)
    required_columns = {"ps", "doctor_id", "order_sn"}
    missing_columns = required_columns.difference(table.c.keys())
    if missing_columns:
        raise ValueError(f"数据表 {table_name} 缺少字段: {', '.join(sorted(missing_columns))}")

    update_list = list(updates)
    expected = {item.key for item in update_list}
    found: dict[RecordKey, dict[str, Any]] = {}
    for batch in _chunks(update_list, batch_size):
        order_sns = [item.order_sn for item in batch]
        rows = manager.select(
            table_name,
            filters={"order_sn": order_sns},
            columns=["order_sn", "doctor_id"],
        )
        for row in rows:
            key = (_text(row.get("doctor_id")), _text(row.get("order_sn")))
            if key in expected:
                if key in found:
                    raise ValueError(f"数据表中存在重复 doctor_id/order_sn={key[0]}/{key[1]}")
                found[key] = row

    missing = sorted(expected - found.keys())
    if missing:
        preview = ", ".join(f"{doctor_id}/{order_sn}" for doctor_id, order_sn in missing[:20])
        suffix = "" if len(missing) <= 20 else f" 等 {len(missing)} 条"
        raise ValueError(f"数据表中找不到对应记录: {preview}{suffix}")
    return table


def update_database(
    manager: DBManager,
    table_name: str,
    updates: list[PrescriptionUpdate],
    *,
    batch_size: int,
) -> tuple[int, int]:
    """Update only ``ps`` in batches and return (attempted, changed)."""
    table = _preflight_database_rows(manager, table_name, updates, batch_size)
    attempted = 0
    changed = 0
    with manager.connection(transactional=True) as connection:
        for batch in _chunks(updates, batch_size):
            for item in batch:
                statement = (
                    update(table)
                    .where(table.c.doctor_id == item.doctor_id)
                    .where(table.c.order_sn == item.order_sn)
                    .values(ps=item.ps)
                )
                result = connection.execute(statement)
                if result.rowcount != 1:
                    raise ValueError(f"更新时未唯一匹配 doctor_id/order_sn={item.doctor_id}/{item.order_sn}")
                attempted += 1
                changed += max(result.rowcount or 0, 0)
    return attempted, changed


def update_labeled_files(updates: list[PrescriptionUpdate]) -> tuple[int, int]:
    """数据库写入成功后，将格式化后的 ``ps`` 原子写回标注 JSONL 文件."""
    updates_by_path: dict[Path, dict[RecordKey, list[dict[str, Any]]]] = {}
    for item in updates:
        updates_by_path.setdefault(item.labeled_path, {})[item.key] = item.ps

    updated_files = 0
    updated_records = 0
    for path, path_updates in updates_by_path.items():
        temporary_path: Path | None = None
        seen_keys: set[RecordKey] = set()
        try:
            with path.open("r", encoding="utf-8", newline="") as source:
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    encoding="utf-8",
                    newline="",
                    dir=path.parent,
                    prefix=f".{path.name}.",
                    suffix=".tmp",
                    delete=False,
                ) as target:
                    temporary_path = Path(target.name)
                    for line_number, line in enumerate(source, start=1):
                        if not line.strip():
                            target.write(line)
                            continue
                        try:
                            record = json.loads(line)
                        except json.JSONDecodeError as exc:
                            raise ValueError(f"{path} 第 {line_number} 行不是合法 JSON: {exc}") from exc
                        if not isinstance(record, dict):
                            raise ValueError(f"{path} 第 {line_number} 行必须是 JSON 对象")

                        key = _record_key(record, path=path, position=line_number)
                        ps = path_updates.get(key)
                        if ps is None:
                            target.write(line)
                            continue

                        record["ps"] = ps
                        json.dump(record, target, ensure_ascii=False, separators=(",", ":"))
                        target.write("\r\n" if line.endswith("\r\n") else "\n")
                        seen_keys.add(key)
                        updated_records += 1

            missing = set(path_updates) - seen_keys
            if missing:
                preview = ", ".join(f"{doctor_id}/{order_sn}" for doctor_id, order_sn in sorted(missing)[:20])
                raise ValueError(f"本地文件 {path} 找不到待更新记录: {preview}")

            temporary_path.replace(path)
            temporary_path = None
            updated_files += 1
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()

    return updated_files, updated_records


def _count_conversions(before: list[dict], after: list[dict], stats: Counter) -> None:
    """按病历汇总，颗粒转克不重复计入普通单位换算。"""
    counts = Counter()
    for old, new in zip(before, after, strict=True):
        if old.get("drug_process_name") not in ("饮片", "颗粒"):
            continue
        drugs = _prescription_drugs(old)
        for drug, result in zip(drugs, new["drugs"], strict=True):
            unit = _text(drug.get("unit") or drug.get("unit_name")).lower()
            if _is_granule(drug):
                counts["配方颗粒"] += 1
            elif unit not in ("", "克", "g") and _text(result.get("unit")).lower() in ("克", "g"):
                counts["普通单位转克"] += 1
    for name, count in counts.items():
        stats[name + "病历"] += 1
        stats[name + "明细"] += count


def process_prescription_file(
    input_path: Path,
    output_path: Path,
    *,
    doctor_ids: set[str] | None = None,
    dry_run: bool = False,
    stats: Counter | None = None,
    merge_duplicates: bool = False,
) -> tuple[int, int]:
    """按医生路由清理指定文件，仅替换 ps，原子写入输出文件；返回总数和处理数."""
    for path in (input_path, output_path):
        if path.suffix.lower() not in {".json", ".jsonl"}:
            raise ValueError(f"输入和输出文件须为 JSON/JSONL: {path}")
    total = processed = 0
    exports: dict[int, set[str]] = {}
    source = _iter_json_records(input_path)
    folder = input_path.parent.name.split("_", 2)
    snapshot = None
    original_ps_by_line = {}
    if (
        input_path.suffix.lower() == ".jsonl" and len(folder) == 3 and folder[0] == "doctor"
        and folder[2] in PHASE2_DOCTOR_NAMES - HANDWRITTEN_DOCTOR_NAMES
        and (doctor_ids is None or folder[1] in doctor_ids)
    ):
        from medical.data_utils.raw_data_clear import backfill_prescription_order_id as backfill

        for position, row in source:
            if _text(row.get("doctor_id")) != folder[1]:
                raise ValueError(f"{input_path} 第 {position} 行医生 ID 与目录不符，取消处理")
        prepared = backfill.prepare_backfill(
            input_path, xiqu.DEFAULT_DATA_DIR, backfill.zy.DEFAULT_PHASE2_DATA_DIR, convert_units=True
        )
        if prepared is None:
            raise ValueError(f"{input_path} 缺少对应院区源表，取消处理")
        snapshot, lines, summary = prepared
        # 回填可能先改动处方号和单位。只为改动过的行取出文件原值，保留空行对应的行号。
        for position, (raw, line) in enumerate(zip(BytesIO(snapshot), lines, strict=True), 1):
            if line.strip() and raw != line.encode("utf-8"):
                original_ps_by_line[position] = json.loads(raw).get("ps")
        if stats is not None:
            stats.update(summary)
        source = ((i, json.loads(line)) for i, line in enumerate(lines, 1) if line.strip())

    def records() -> Iterator[dict[str, Any]]:
        nonlocal total, processed
        for position, record in source:
            total += 1
            if doctor_ids is None or _text(record.get("doctor_id")) in doctor_ids:
                processor = get_labeled_prescription_processor(
                    record.get("doctor_id"), record.get("doctor_name", "")
                ) or format_labeled_prescriptions
                try:
                    options = {"preview_location": f"{input_path}:{position}" + (" (预览)" if dry_run else "")}
                    if processor is format_labeled_prescriptions:
                        options["visit_time"] = record.get("created_at") or record.get("start_time")
                        options["doctor_name"] = record.get("doctor_name", "")
                        options["inquiry_method"] = record.get("inquiry_method", "")
                        options["original_ps"] = original_ps_by_line.pop(position, None)
                    elif processor is format_handwritten_prescriptions:
                        options["drug_exports"] = exports
                    record["ps"] = processor(
                        record.get("ps"), doctor_id=record.get("doctor_id"), order_sn=_text(record.get("order_sn")),
                        merge_duplicates=merge_duplicates, stats=stats, **options
                    )
                except Exception as exc:
                    logger.error(exc)
                    raise ValueError(f"{input_path} 第 {position} 条记录处方处理失败") from exc
                processed += 1
            yield record

    if dry_run:
        for _ in records():
            pass
        _export_handwritten_drugs(exports)
        return total, processed

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=output_path.parent, prefix=f".{output_path.name}.", delete=False
        ) as target:
            temporary_path = Path(target.name)
            as_json = output_path.suffix.lower() == ".json"
            if as_json:
                target.write("[")
            for index, record in enumerate(records()):
                if as_json and index:
                    target.write(",")
                json.dump(record, target, ensure_ascii=False, separators=(",", ":"))
                target.write("\n")
            if as_json:
                target.write("]\n")
        if snapshot is not None and input_path.resolve() == output_path.resolve():
            if input_path.read_bytes() != snapshot:
                raise RuntimeError(f"{input_path} 已被其他程序修改，取消写入")
            backup_prefix = f"{input_path.name}."
            if folder[2] in WEST_DOCTORS:
                backup_prefix += f"红冲处理版本_{datetime.now():%Y%m%d_%H%M%S}_"
            with tempfile.NamedTemporaryFile(
                dir=input_path.parent, prefix=backup_prefix, suffix=".bak", delete=False
            ) as backup:
                backup.write(snapshot)
            print("备份", backup.name)
        _export_handwritten_drugs(exports)
        temporary_path.replace(output_path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return total, processed


def load_file_updates(path: Path, doctor_ids: set[str] | None) -> list[PrescriptionUpdate]:
    """直接使用已清洗文件中的 ps，不重复执行药名映射."""
    updates = []
    seen: set[RecordKey] = set()
    for position, record in _iter_json_records(path):
        if doctor_ids is not None and _text(record.get("doctor_id")) not in doctor_ids:
            continue
        key = _record_key(record, path=path, position=position)
        if key in seen:
            raise ValueError(f"{path} 第 {position} 条记录重复 doctor_id/order_sn={key[0]}/{key[1]}")
        seen.add(key)
        if not isinstance(record.get("ps"), list):
            raise ValueError(f"{path} 第 {position} 条记录的 ps 必须是数组")
        for prescription in record["ps"]:
            if not isinstance(prescription, dict):
                raise ValueError(f"{path} 第 {position} 条记录的处方必须是对象")
        assign_prescription_order_ids(record["ps"])
        updates.append(PrescriptionUpdate(key, record["doctor_id"], key[1], record["ps"], path, path))
    if not updates:
        raise ValueError(f"{path} 没有符合条件的待更新记录")
    return updates


def _print_prescription_stats(stats: Counter) -> None:
    if stats["线上共享处方号组"]:
        print(f"线上共享处方号：已核验并保留 {stats['线上共享处方号组']} 组不同子处方")
    print(
        f"西区红冲：涉及 {stats['红冲病历']} 条病历，剔除 {stats['红冲明细']} 条明细，"
        f"其中整张移除 {stats['整张红冲']} 张处方"
    )
    print(f"西区剂型修正：制膏转膏方 {stats['膏方']} 张，打粉转粉剂 {stats['粉剂']} 张")
    print(
        f"重复病历 {stats['重复病历']} 条；重复整方 {stats['重复组']} 组，"
        f"可合并 {stats['可合并组']} 组，本次合并 {stats['合并组']} 组"
    )
    print(
        f"中成药/西药同名明细 {stats['同名药组']} 组，"
        f"可合并 {stats['可合并同名药组']} 组，本次合并 {stats['合并同名药组']} 组"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="用原始病历处方格式更新标注表的 ps 字段")
    parser.add_argument("--labeled-dir", type=Path, default=DEFAULT_LABELED_DIR)
    parser.add_argument("--input-file", type=Path, help="指定输入 JSON/JSONL 文件，默认只写文件")
    parser.add_argument("--output-file", type=Path, help="指定输出 JSON/JSONL 文件；须与 --input-file 一起使用")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--table-name", default=DEFAULT_TABLE_NAME)
    parser.add_argument(
        "--doctor-id",
        action="append",
        dest="doctor_ids",
        help="只处理指定医生；可重复传入。默认处理标注目录中的所有医生",
    )
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--merge-duplicates", action="store_true", help="合并草药同方剂数和中成药、西药同名开具数量")
    parser.add_argument("--dry-run", action="store_true", help="预览处方处理前后、红冲前后的明细，不写病历或数据库")
    parser.add_argument("--yes", action="store_true", help="确认将格式化后的 ps 写入数据库")
    return parser


def main() -> None:
    r"""解析数据、完成数据库预检，并按需更新标注表的 ps 字段.

    示例::

        PYTHONPATH=. python medical/data_utils/update_labeled_prescription_ps.py --dry-run
        PYTHONPATH=. python medical/data_utils/update_labeled_prescription_ps.py --yes --batch-size 200
        PYTHONPATH=. python medical/data_utils/update_labeled_prescription_ps.py \n
        --yes --doctor-id 432

        PYTHONPATH=. python medical/data_utils/update_labeled_prescription_ps.py \
  --labeled-dir medical/labeled_data \
  --raw-dir medical/data/二期online \
  --doctor-id 953 \
  --dry-run

#  重新update 标注表中的ps字段
PYTHONPATH=. python medical/data_utils/update_labeled_prescription_ps.py \
  --input-file medical/labeled_data/doctor_181_史大卓/medical_records_labeled.jsonl \
  --output-file medical/labeled_data/doctor_181_史大卓/medical_records_labeled.jsonl \
  --doctor-id 181 \
  --yes

PYTHONPATH=. python medical/data_utils/update_labeled_prescription_ps.py \
  --input-file medical/labeled_data/doctor_181_史大卓/medical_records_labeled.jsonl \
  --output-file medical/labeled_data/doctor_181_史大卓/medical_records_labeled.jsonl\
  --doctor-id 181 \
  --dry-run
  
# 预览合并处方
PYTHONPATH=. python medical/data_utils/update_labeled_prescription_ps.py \
  --input-file medical/labeled_data/doctor_168_张宗岐/medical_records_labeled.jsonl \
  --output-file medical/labeled_data/doctor_168_张宗岐/medical_records_labeled.jsonl \
  --doctor-id 168 \
  --merge-duplicates \
  --dry-run

    """
    parser = build_parser()
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("--batch-size 必须大于 0")
    doctor_ids = {_text(value) for value in (args.doctor_ids or []) if _text(value)} or None
    if args.input_file is not None or args.output_file is not None:
        if args.input_file is None or args.output_file is None:
            parser.error("--input-file 和 --output-file 必须同时指定")
        stats = Counter()
        total, processed = process_prescription_file(
            args.input_file, args.output_file, doctor_ids=doctor_ids, dry_run=args.dry_run, stats=stats,
            merge_duplicates=args.merge_duplicates,
        )
        if args.dry_run:
            print(f"文件预览完成：共 {total} 条，处理 {processed} 条，未写入病历文件")
        else:
            print(f"文件处理完成：共 {total} 条，处理 {processed} 条，输出至 {args.output_file}")
        for name in ("配方颗粒", "普通单位转克"):
            print(f"本次{name}换算：{stats[name + '病历']} 条病历，{stats[name + '明细']} 条药品明细")
        _print_prescription_stats(stats)
        if "新增处方号" in stats:
            print(f"新增处方号：{stats['新增处方号']}，参与本地编号：{stats['本地编号处方']}")
        if args.yes and not args.dry_run:
            updates = load_file_updates(args.output_file, doctor_ids)
            manager = DBManager()
            try:
                matched, _ = update_database(manager, args.table_name, updates, batch_size=args.batch_size)
                print(f"{args.table_name}：匹配并更新 ps {matched} 条")
            finally:
                manager.close()
        return
    if not args.dry_run and not args.yes:
        raise SystemExit("默认不直接写库；预览请加 --dry-run，确认写入请加 --yes")

    labeled_records = load_labeled_records(args.labeled_dir, doctor_ids)
    raw_keys = {
        key
        for key, labeled in labeled_records.items()
        if get_labeled_prescription_processor(labeled.doctor_id, labeled.doctor_name) is None
    }
    raw_prescriptions = load_raw_prescriptions(args.raw_dir, raw_keys) if raw_keys else {}
    stats = Counter()
    updates = build_update_plan(
        labeled_records, raw_prescriptions, merge_duplicates=args.merge_duplicates,
        stats=stats, dry_run=args.dry_run,
    )
    _print_prescription_stats(stats)
    print(
        f"匹配完成：标注记录 {len(labeled_records)} 条，"
        f"二期标注来源 {len(labeled_records) - len(raw_keys)} 条，"
        f"原始处方 {len(raw_prescriptions)} 条，待更新 ps {len(updates)} 条"
    )

    manager = DBManager()
    try:
        if args.dry_run:
            table = _preflight_database_rows(manager, args.table_name, updates, args.batch_size)
            print(f"数据库预检通过：{table.name}")
            return
        attempted, changed = update_database(
            manager,
            args.table_name,
            updates,
            batch_size=args.batch_size,
        )
        print(f"数据库预检通过：{args.table_name}")
    finally:
        manager.close()

    updated_files, updated_records = update_labeled_files(updates)
    print(f"写入完成：尝试 {attempted} 条，数据库实际变更 {changed} 条；仅更新 ps 字段")
    print(f"本地文件更新完成：{updated_files} 个文件，{updated_records} 条记录")


if __name__ == "__main__":
    main()
