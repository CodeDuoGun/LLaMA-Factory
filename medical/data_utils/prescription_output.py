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


def ensure_prescription_fields(prescription: dict[str, Any]) -> None:
    """Fill missing prescription metadata without inventing instructions."""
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
