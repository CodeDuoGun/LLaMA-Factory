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

"""总院病历的体格检查、辅助检查归入现病史，供清洗和历史数据迁移共用."""

import re

from medical.constants import DOCTOR_ORGANIZATIONS
from medical.data_utils.prescription_output import is_online_inquiry


DOCTOR_IDS = frozenset(str(key) for key, (_, name) in DOCTOR_ORGANIZATIONS.items() if name == "总院")
HISTORY = "new_medical_history"


def is_zongyuan_outpatient(record: dict, *, doctor_id=None, method=None, order_sn=None) -> bool:
    """按记录而非历史文件夹编号判断，快照列与正文冲突时不改动."""
    doctor = str(record.get("doctor_id") or "").strip()
    column = str(doctor_id or "").strip()
    if (doctor or column) not in DOCTOR_IDS or (doctor and column and doctor != column):
        return False
    methods = {str(v).strip() for v in (method, record.get("inquiry_method")) if v and str(v).strip()}
    if methods:
        return methods == {"门诊"}
    return not is_online_inquiry("", record.get("order_sn") or order_sn)


def history_with_exams(history: str, physical_exam: str, auxiliary_exam: str) -> str:
    """按体格检查、辅助检查的顺序补充现病史，不修改来源字段."""
    for label, value in (("体格检查", physical_exam), ("辅助检查", auxiliary_exam)):
        content = re.sub(rf"^(?:{label}\s*[:：]\s*)+", "", value.strip())
        if not content:
            continue
        section = f"{label}：{content}"
        # 不能只按内容子串判重，例如“无”可能出现在其他病史中。
        normalized = re.sub(rf"{label}\s*[:：]\s*", f"{label}：", history)
        if section in normalized or content in history.splitlines():
            continue
        history = "\n".join(filter(None, (history.rstrip(), section)))
    return history


def merge_exams(record: dict) -> dict:
    """历史数据迁移时清空已转入现病史的检查字段，保留原键."""
    changes = {}
    history = record.get(HISTORY)
    if history is None:
        history = ""
    if not isinstance(history, str):
        raise ValueError("现病史不是字符串")
    for field in ("admin_face_describe", "admin_report_describe"):
        value = record.get(field)
        if value is None or value == "" or value == "无":
            continue
        if not isinstance(value, str):
            raise ValueError(f"{field} 不是字符串")
        changes[field] = ""
    merged = history_with_exams(
        history, record.get("admin_face_describe") or "", record.get("admin_report_describe") or ""
    )
    if merged != history:
        changes[HISTORY] = merged
    return changes
