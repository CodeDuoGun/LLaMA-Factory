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

"""张宗岐和朴炳奎手写病历的就诊关联及校验错误摘要。"""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from medical.data_utils.raw_data_clear.clear_xiqu_withai import _visit_datetime


def order_sn(record: dict[str, Any]) -> str:
    value = record.get("order_sn")
    return str(value).strip() if value is not None else ""


def _patient_prefix(record: dict[str, Any]) -> str:
    sn = order_sn(record)
    prefix, sep, rest = sn.partition("_")
    if prefix in {"zhangzongqi", "piao"}:
        # 旧订单以医生名开头，第二段才是患者哈希。
        match = re.fullmatch(r"([0-9a-f]{12})_.+", rest)
        if match:
            return f"{prefix}:{match[1]}"
    elif sep and prefix.strip() not in {"", "0"}:
        return prefix.strip()
    return Path(str(record.get("source_pdf") or "").strip()).stem


def patient_context_records(records: dict[int, dict[str, Any]]) -> dict[int, dict[str, Any]]:
    """只为关联历史病历构造临时记录，优先使用同一医生下的有效患者 ID。"""
    ids_by_prefix = defaultdict(set)
    keys = {}
    for number, record in records.items():
        patient = str(record.get("patient_id") or "").strip()
        if patient == "0":
            patient = ""
        key = (str(record.get("doctor_id") or "").strip(), _patient_prefix(record))
        keys[number] = patient, key
        if patient and key[1]:
            ids_by_prefix[key].add(patient)

    grouped = {}
    for number, record in records.items():
        patient, key = keys[number]
        if not patient:
            candidates = ids_by_prefix[key]
            if not key[1] or len(candidates) > 1:
                continue
            patient = next(iter(candidates), key[1])

        # 手写病历上游用 1999-01-01 占位。缺少有效时间时不按文件行号推测先后。
        for field in ("see_doc_time", "start_time", "created_at"):
            value = record.get(field)
            visit = _visit_datetime({"see_doc_time": value})
            if visit is not None and visit.date().isoformat() != "1999-01-01":
                grouped[number] = {**record, "patient_id": patient, "see_doc_time": value}
                break
    return grouped


def error_reason(exc: Exception) -> str:
    """输出校验字段路径和失败原因，避免记录模型输入和病历正文。"""
    from pydantic import ValidationError

    if not isinstance(exc, ValidationError):
        return type(exc).__name__
    details = []
    for error in exc.errors():
        path = ".".join(map(str, error["loc"])) or "<root>"
        details.append(f"{path}: {error['msg']} [{error['type']}]")
    return "ValidationError: " + "; ".join(details)
