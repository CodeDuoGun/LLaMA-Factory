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
import tempfile
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from decimal import Decimal, ROUND_FLOOR
from functools import lru_cache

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
from medical.data_utils.prescription_output import assign_prescription_order_ids, flatten_prescription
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
# 与 piao_clean.py 已有的复方展开规则一致；每味药继承原药品的剂量、单位和煎法。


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


@lru_cache(maxsize=2)
def _granule_source(path: Path):
    frame = xiqu.prepare_prescription_data(path)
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


def format_labeled_prescriptions(
    ps: Any, *, order_sn: str, doctor_id: int, visit_time: str = ""
) -> list[dict[str, Any]]:
    """兼容二期标注文件中的原始、已格式化及混合处方，禁止缺失值清空数据库."""
    if not isinstance(ps, list):
        raise ValueError(f"order_sn={order_sn} 标注 ps 必须是数组，不能缺失或为 null")
    result = format_ps(ps, order_sn=order_sn)
    for prescription in result:
        # 缺号时 format_ps 在单条病历内从 0 编号，不能拿本地序号查西区处方号。
        number = prescription["prescription_order_id"]
        convert_granule_doses(
            prescription, doctor_id=doctor_id, order_sn=order_sn, visit_time=visit_time,
            rx_no=number if number >= len(result) else None,
        )
    return result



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


def format_handwritten_prescriptions(ps: Any, *, order_sn: str, doctor_id: int) -> list[dict[str, Any]]:
    """将手写标注药品统一输出到 ps[].drugs，优先读取嵌套药品.

    先将旧版处方转换为顶层药品数组，再执行药名清洗。
    """
    if not isinstance(ps, list):
        raise ValueError(f"order_sn={order_sn} 标注 ps 必须是数组，不能缺失或为 null")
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
        map_offline_drug_names(cleaned, doctor_id=doctor_id, order_sn=order_sn)

        result.append(cleaned)
    assign_prescription_order_ids(result)
    return result


def get_labeled_prescription_processor(
    doctor_id: Any = None, doctor_name: str = ""
) -> Callable[..., list[dict[str, Any]]] | None:
    """按医生 ID 或姓名选择标注 ps 处理函数；返回 None 表示使用原始病历."""
    doctor_id = _text(doctor_id)
    doctor_name = _text(doctor_name)
    if doctor_id in HANDWRITTEN_DOCTOR_IDS or doctor_name in HANDWRITTEN_DOCTOR_NAMES:
        return format_handwritten_prescriptions
    if doctor_id in PHASE2_DOCTOR_IDS or doctor_name in PHASE2_DOCTOR_NAMES:
        return format_labeled_prescriptions
    return None


def build_update_plan(
    labeled_records: Mapping[RecordKey, LabeledRecord],
    raw_prescriptions: Mapping[RecordKey, RawPrescription],
) -> list[PrescriptionUpdate]:
    """按医生路由标注 ps 处理函数，其他医生使用原始 ps，建立更新计划."""
    updates: list[PrescriptionUpdate] = []
    for key, labeled in labeled_records.items():
        processor = get_labeled_prescription_processor(labeled.doctor_id, labeled.doctor_name)
        if processor is not None:
            source_path = labeled.path
            position = labeled.line_number
            try:
                options = {"visit_time": labeled.visit_time} if processor is format_labeled_prescriptions else {}
                formatted_ps = processor(labeled.ps, doctor_id=labeled.doctor_id, order_sn=labeled.order_sn, **options)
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
        items = old.get("prescription_items") or {}
        drugs = items.get("drugs", old.get("drugs", items.get("drugList", [])))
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
) -> tuple[int, int]:
    """按医生路由清理指定文件，仅替换 ps，原子写入输出文件；返回总数和处理数."""
    for path in (input_path, output_path):
        if path.suffix.lower() not in {".json", ".jsonl"}:
            raise ValueError(f"输入和输出文件须为 JSON/JSONL: {path}")
    total = processed = 0
    source = _iter_json_records(input_path)
    folder = input_path.parent.name.split("_", 2)
    snapshot = None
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
                    options = {}
                    if processor is format_labeled_prescriptions:
                        options["visit_time"] = record.get("created_at") or record.get("start_time")
                    original = record.get("ps")
                    record["ps"] = processor(
                        original, doctor_id=record.get("doctor_id"), order_sn=_text(record.get("order_sn")), **options
                    )
                    if stats is not None and processor is format_labeled_prescriptions:
                        _count_conversions(original, record["ps"], stats)
                except Exception as exc:
                    logger.error(exc)
                    raise ValueError(f"{input_path} 第 {position} 条记录处方处理失败") from exc
                processed += 1
            yield record

    if dry_run:
        for _ in records():
            pass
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
            with tempfile.NamedTemporaryFile(
                dir=input_path.parent, prefix=input_path.name + ".", suffix=".bak", delete=False
            ) as backup:
                backup.write(snapshot)
            print("备份", backup.name)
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
    parser.add_argument("--dry-run", action="store_true", help="只匹配和格式化，不更新数据库")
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
  --input-file medical/labeled_data/doctor_164_李佩文/medical_records_labeled.jsonl \
  --output-file medical/labeled_data/doctor_164_李佩文/medical_records_labeled.jsonl \
  --doctor-id 164 \
  --yes

PYTHONPATH=. python medical/data_utils/update_labeled_prescription_ps.py \
  --input-file medical/labeled_data/doctor_403_李方洁/medical_records_labeled.jsonl \
  --output-file medical/labeled_data/doctor_403_李方洁/medical_records_labeled.jsonl \
  --doctor-id 403 \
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
            args.input_file, args.output_file, doctor_ids=doctor_ids, dry_run=args.dry_run, stats=stats
        )
        if args.dry_run:
            print(f"文件预览完成：共 {total} 条，处理 {processed} 条，未写入输出文件")
        else:
            print(f"文件处理完成：共 {total} 条，处理 {processed} 条，输出至 {args.output_file}")
        for name in ("配方颗粒", "普通单位转克"):
            print(f"本次{name}换算：{stats[name + '病历']} 条病历，{stats[name + '明细']} 条药品明细")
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
    updates = build_update_plan(labeled_records, raw_prescriptions)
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
