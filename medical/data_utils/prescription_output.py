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

"""Shared output schema for offline prescriptions."""

from typing import Any


ONLINE_INQUIRY_METHODS = {"视频问诊", "图文问诊", "线上问诊", "极速问诊"}


def is_online_inquiry(inquiry_method: Any, order_sn: Any = "") -> bool:
    """以就诊方式为准，仅在旧病历缺少该字段时兼容原有的订单号规则。"""
    method = str(inquiry_method or "").strip()
    if method == "门诊":
        return False
    if method in ONLINE_INQUIRY_METHODS:
        return True
    if not method:
        return str(order_sn or "").strip().startswith("ZX")
    raise ValueError(f"order_sn={order_sn} 未识别的 inquiry_method={method!r}")


def ensure_prescription_order_id(prescription: dict[str, Any]) -> None:
    """直接解析十进制处方号，避免长整数经过浮点数丢失精度。"""
    value = str(prescription.get("prescription_order_id") or "").strip()
    if value.endswith(".0"):
        value = value[:-2]
    prescription["prescription_order_id"] = int(value) if value.isdecimal() else 0


def assign_prescription_order_ids(prescriptions: list[dict[str, Any]]) -> None:
    """按病历为缺号处方从 0 递增编号，跳过已存在的正整数处方号。"""
    for ps in prescriptions:
        ensure_prescription_order_id(ps)
    used = {ps["prescription_order_id"] for ps in prescriptions if ps["prescription_order_id"]}
    number = 0
    for ps in prescriptions:
        if not ps["prescription_order_id"]:
            while number in used:
                number += 1
            ps["prescription_order_id"] = number
            number += 1


def ensure_prescription_fields(prescription: dict[str, Any]) -> None:
    """Fill missing prescription metadata without inventing instructions."""
    ensure_prescription_order_id(prescription)
    method = prescription.get("decocting_method")
    prescription["decocting_method"] = "" if method is None else str(method)
    for field in ("usage_type", "drug_process_name", "usage_desc", "use_limit", "doctor_advice", "produce_merchant"):
        prescription.setdefault(field, "")


def flatten_prescription(prescription: dict[str, Any]) -> None:
    """Normalize a prescription in place without recalculating source quantities."""
    items = prescription.get("prescription_items")
    if items is None:
        items = {}
    if not isinstance(items, dict):
        raise ValueError("prescription_items 必须是对象")
    drugs = items.get("drugs", items.get("drugList", prescription.get("drugs")))
    if drugs is None:
        summary = str(prescription.get("prescription_summary") or items.get("prescription_summary") or "").strip()
        drugs = [{"drug_name": summary}] if summary else []
    if not isinstance(drugs, list):
        raise ValueError("drugs 必须是对象数组")
    for index, drug in enumerate(drugs, start=1):
        if not isinstance(drug, dict):
            raise ValueError(f"第 {index} 味药品必须是对象，实际类型={type(drug).__name__}")
        unit_name = drug.pop("unit_name", "")
        drug["unit"] = drug.get("unit") or unit_name
        for field in ("max_use", "min_use", "drug_num", "drug_name", "decoction_name"):
            drug.setdefault(field, "")
    prescription["drugs"] = drugs
    prescription.pop("prescription_items", None)
    prescription.pop("prescription_summary", None)
    prescription.setdefault("dosage", "")
    ensure_prescription_fields(prescription)
