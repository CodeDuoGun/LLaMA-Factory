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

"""清洗 medical/data/二期西区 下的医生病历和处方明细，生成逐条 JSONL 数据集。"""

# 入口 main 按处理目的分流，两条路径都使用“医生名 病历.xlsx”和“医生名.xlsx”这对源表。
#   默认重建：process_doctor 按门诊号、就诊日期关联病历行与收费明细，build_record 组装
#   病历和 ps，最后生成病历级 order_sn，覆盖该医生的 medical_records_ai.jsonl。
#   检查回填：--update-examination-descriptions 从现有 JSONL 反查原始就诊，
#   只同步体格检查、辅助检查两个描述字段。--dry-run 仅用于这条路径。
# 表中以下划线开头的派生列只用于清洗和匹配，不随整行导出。

from __future__ import annotations

import argparse
import json
import os
import re
import stat
import sys
import tempfile
from collections import Counter, OrderedDict, defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from medical.constants import DOCTORS_MAPPING  # noqa: E402
from medical.data_utils.prescription_output import assign_prescription_order_ids, flatten_prescription  # noqa: E402


DEFAULT_DATA_DIR = PROJECT_ROOT / "medical/data/二期西区"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "medical/processed_data"
COUNT_BASED_CATEGORIES = {"中成药费", "西药费", "保健品费", "保健品"}
HERBAL_CATEGORIES = {"中草药费", "中草药颗粒费"}
ALLOWED_CATEGORIES = COUNT_BASED_CATEGORIES | HERBAL_CATEGORIES
DRUG_PROCESS_NAMES = {
    "中成药费": "中成药",
    "中草药费": "饮片",
    "中草药颗粒费": "颗粒",
    "西药费": "西药",
    "保健品费": "保健品",
    "保健品": "保健品",
}
DRUG_PROCESS_NAMES_BY_COOKING_METHOD = {
    "颗粒": "颗粒",
    "代煎": "饮片",
    "自煎": "饮片",
    "打粉": "饮片",
}
DOCTOR_ID_BY_NAME = {doctor_name: doctor_id for doctor_id, doctor_name in DOCTORS_MAPPING.items()}
MAX_PATIENT_ID = 2_147_483_647

RECORD_REQUIRED_COLUMNS = ("门诊号", "时间", "患者姓名", "主诉", "初步诊断")
PRESCRIPTION_REQUIRED_COLUMNS = (
    "门诊号",
    "处方号",
    "证件号",
    "项目名称",
    "单位",
    "剂数",
    "频次",
    "用法",
    "煎法",
    "分类名称",
    "收费标志",
)


def clean_text(value: Any) -> str:
    """将单元格值转为字符串，清理 Excel 空值标记并保留正文换行。"""
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass

    text = str(value).strip()
    return "" if text.lower() in {"nan", "nat", "none", "<na>"} else text


def normalize_outpatient_no(value: Any) -> str:
    """规范门诊号，避免浮点格式及空白导致无法匹配。"""
    return re.sub(r"\.0$", "", clean_text(value)).strip()


def normalize_patient_idcard(value: Any) -> str:
    """规范证件号，用于同一患者的 ID 映射。"""
    return re.sub(r"\s+", "", clean_text(value)).upper()


class PatientIdAllocator:
    """根据证件号分配稳定且不重复的正整数患者 ID。"""

    def __init__(
        self,
        output_dir: Path,
        doctor_outputs: list[tuple[str, int | None]] | None = None,
    ) -> None:
        # 同一患者可以看多位医生。先从指定范围内的旧结果恢复映射，再为新证件分配 ID。
        # 双向登记可同时发现“一证多号”和“一号多证”，遇到冲突不能由后读入的文件覆盖。
        self.card_to_id: dict[str, int] = {}
        self.id_to_card: dict[int, str] = {}
        if doctor_outputs is None:
            output_paths = set(output_dir.glob("doctor_二期西区_*/medical_records_ai.jsonl"))
            for doctor_id, doctor_name in DOCTORS_MAPPING.items():
                if doctor_name not in {
                    "于振宣",
                    "刘兴志",
                    "史大卓",
                    "张文彭",
                    "张雪亮",
                    "李佩文",
                    "李方洁",
                    "杨宇飞",
                    "高秀梅",
                }:
                    continue
                output_path = output_dir / f"doctor_{doctor_id}_{doctor_name}" / "medical_records_ai.jsonl"
                if output_path.is_file():
                    output_paths.add(output_path)
        else:
            output_paths = set()
            for doctor_name, doctor_id in doctor_outputs:
                folder_name = (
                    f"doctor_二期西区_{doctor_name}"
                    if doctor_id is None
                    else f"doctor_{doctor_id}_{doctor_name}"
                )
                output_path = output_dir / folder_name / "medical_records_ai.jsonl"
                if output_path.is_file():
                    output_paths.add(output_path)
        print(f"****output_paths: {output_paths}")

        for path in sorted(output_paths):
            with path.open(encoding="utf-8") as file:
                for line_number, line in enumerate(file, start=1):
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    card = normalize_patient_idcard(record.get("patient_idcard"))
                    patient_id = record.get("patient_id")
                    if not card or isinstance(patient_id, bool) or patient_id is None:
                        continue
                    try:
                        patient_id = int(patient_id)
                    except (TypeError, ValueError):
                        raise ValueError(f"{path}:{line_number} 的 patient_id 不是整数") from None
                    self._register(card, patient_id, f"{path}:{line_number}")

        # 只在已有最大值之后递增，不回收中间空号，以免旧引用指向另一位患者。
        self.next_id = max(self.id_to_card, default=0) + 1

    def _register(self, card: str, patient_id: int, source: str) -> None:
        if not 1 <= patient_id <= MAX_PATIENT_ID:
            raise ValueError(f"{source} 的 patient_id 超出正整数范围: {patient_id}")
        existing_id = self.card_to_id.get(card)
        if existing_id is not None and existing_id != patient_id:
            raise ValueError(f"同一证件号 {card} 对应多个 patient_id {patient_id}, 位置: {source}")
        existing_card = self.id_to_card.get(patient_id)
        if existing_card is not None and existing_card != card:
            raise ValueError(f"不同证件号对应相同 patient_id，位置: {source}")
        self.card_to_id[card] = patient_id
        self.id_to_card[patient_id] = card

    def get_or_create(self, idcard: Any) -> int | None:
        card = normalize_patient_idcard(idcard)
        # 证件号缺失时保留空 ID，不能把所有空证件号当作同一人，也不按姓名猜测。
        if not card:
            return None
        if card in self.card_to_id:
            return self.card_to_id[card]
        if self.next_id > MAX_PATIENT_ID:
            raise OverflowError("patient_id 已超出数据库有符号 INT 的最大值")
        patient_id = self.next_id
        self._register(card, patient_id, "本次清洗")
        self.next_id += 1
        return patient_id


def normalize_number(value: Any) -> str:
    """把 Excel 数值格式如 14.0 规范为 14。"""
    text = clean_text(value)
    if not text:
        return ""
    try:
        number = float(text)
    except (TypeError, ValueError):
        return text
    return str(int(number)) if number.is_integer() else text


def parse_datetime(value: Any) -> pd.Timestamp | None:
    """解析 Excel 日期时间。"""
    if value is None or clean_text(value) == "":
        return None
    parsed = pd.to_datetime(value, errors="coerce")
    return None if pd.isna(parsed) else parsed


def datetime_text(value: Any) -> str:
    parsed = parse_datetime(value)
    return parsed.strftime("%Y-%m-%d %H:%M:%S") if parsed is not None else ""


def visit_date(value: Any) -> Any:
    parsed = parse_datetime(value)
    return parsed.date() if parsed is not None else None


def read_excel_table(path: Path) -> pd.DataFrame:
    """读取二期西区导出的表格：前三行是报表标题/筛选条件，第四行是表头。"""
    if not path.exists():
        raise FileNotFoundError(f"文件不存在: {path}")
    frame = pd.read_excel(path, skiprows=3, dtype=str)
    frame = frame.dropna(how="all").copy()
    frame.columns = [clean_text(column) for column in frame.columns]
    return frame


def require_columns(frame: pd.DataFrame, columns: tuple[str, ...], path: Path) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{path} 缺少必需列: {', '.join(missing)}")


def _is_blank_cell(value: Any) -> bool:
    return clean_text(value) == ""


def has_history_content(value: Any) -> bool:
    """判断病史字段是否包含肯定信息，而不是空值或否定/未记录占位语。"""
    text = clean_text(value)
    if not text:
        return False

    negative_prefixes = (
        "没有",
        "暂无",
        "暂时无",
        "未有",
        "未见",
        "未发现",
        "未记录",
        "未提供",
        "未询问",
        "未说明",
        "未诉",
        "未述",
        "否认",
        "不详",
        "未知",
        "无",
    )
    labels = ("既往史", "过敏史", "个人史", "家族史")
    relatives = ("父母", "父亲", "母亲", "兄弟姐妹", "兄弟", "姐妹", "直系亲属", "家族成员")
    # 逐分句判断，避免“否认甲病，曾患乙病”因开头是否定词被整体判为无病史。
    # 去掉字段名、亲属称谓只为识别否定前缀，不改写或迁移病历中的原文。
    clauses = re.split(r"[\r\n,，;；。]+", text)

    for clause in clauses:
        normalized = re.sub(r"\s+", "", clause).strip("：:")
        for label in labels:
            if normalized.startswith(label):
                normalized = normalized[len(label) :].lstrip("：:")
                break
        for relative in relatives:
            if normalized.startswith(relative):
                normalized = normalized[len(relative) :].lstrip("：:")
                break
        if not normalized:
            continue

        is_negative = normalized.startswith(negative_prefixes) and not normalized.startswith("无花果")
        if is_negative and not re.search(r"但|不过|曾患|曾有|现有|另有|同时有|并有", normalized):
            continue
        return True

    return False


def classify_diagnosis_by_rule(diagnosis: Any) -> dict[str, str]:
    """从“初步诊断”拆分西医诊断、中医诊断和中医证候，不调用外部模型。"""
    text = clean_text(diagnosis)
    result = {"diagnosis_illness": "", "diagnosis_sickness": "", "diagnosis_disease": ""}
    if not text:
        return result

    western = _extract_labeled_diagnosis(text, "西医诊断")
    chinese = _extract_labeled_diagnosis(text, "中医诊断")
    # 无明确标签时用 diagnosis_illness 保留原文，不凭关键词推断中医病名或证候。
    if not western and not chinese:
        result["diagnosis_illness"] = text
        return result

    sicknesses = []
    syndromes = []
    for text in chinese:
        for item in _split_chinese_diagnoses(text):
            # 仅拆出末尾括号中以“证”结尾的内容。其他括注仍属于原病名。
            match = re.match(r"^(.*?)[（(]([^（）()]*证)[）)]\s*$", item)
            if match:
                sickness, syndrome = match.groups()
                sickness = re.sub(r"^(?:\d+|[一二三四五六七八九十]+)[.、．]\s*", "", sickness).strip()
                syndrome = syndrome.strip()
                if sickness:
                    sicknesses.append(sickness)
                if syndrome:
                    syndromes.extend(piece.strip() for piece in re.split(r"[、，,；;]+", syndrome) if piece.strip())
            elif item.strip():
                sicknesses.append(re.sub(r"^(?:\d+|[一二三四五六七八九十]+)[.、．]\s*", "", item).strip())

    result["diagnosis_illness"] = "、".join(_dedupe(western))
    result["diagnosis_sickness"] = "、".join(_dedupe(sicknesses))
    result["diagnosis_disease"] = "、".join(_dedupe(syndromes))
    return result


def _extract_labeled_diagnosis(text: str, label: str) -> list[str]:
    pattern = rf"{label}\s*[:：]\s*([\s\S]*?)(?=(?:\n\s*)?(?:西医诊断|中医诊断)\s*[:：]|$)"
    matches = re.findall(pattern, text)
    # 部分导出记录在大段复制的病历正文后重复给出简短诊断，同一标签取最短的非空段。
    nonempty = [match.strip() for match in matches if match.strip()]
    if len(nonempty) > 1:
        matches = [min(nonempty, key=len)]
    parts = []
    for match in matches:
        parts.extend(_split_chinese_diagnoses(match))
    return parts


def _split_chinese_diagnoses(text: str) -> list[str]:
    """拆分中文诊断列表，兼容空格分隔的编号项。"""
    text = re.sub(r"\s+(?=(?:\d+|[一二三四五六七八九十]+)[.、．])", "\n", text.strip())
    pieces = []
    current = []
    # 只在括号外按分隔符拆病名，括号内并列的证候留到上层单独拆分。
    bracket_depth = 0
    for character in text:
        if character in "（(":
            bracket_depth += 1
        elif character in "）)":
            bracket_depth = max(0, bracket_depth - 1)
        if bracket_depth == 0 and character in "；;，,、\n":
            piece = "".join(current).strip()
            if piece:
                pieces.append(piece)
            current = []
        else:
            current.append(character)
    piece = "".join(current).strip()
    if piece:
        pieces.append(piece)
    return pieces


def _dedupe(items: list[str]) -> list[str]:
    return list(dict.fromkeys(item.strip() for item in items if item and item.strip()))


def _first_value(frame: pd.DataFrame, column: str) -> str:
    if column not in frame:
        return ""
    for value in frame[column]:
        text = clean_text(value)
        if text:
            return text
    return ""


def _first_datetime(frame: pd.DataFrame, column: str) -> str:
    """返回指定列中的第一个有效日期时间。"""
    if column not in frame:
        return ""
    for value in frame[column]:
        text = datetime_text(value)
        if text:
            return text
    return ""


def _chinese_number(value: str) -> int | None:
    numerals = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
    if value.isdigit():
        return int(value)
    if value in numerals:
        return numerals[value]
    if len(value) == 2 and value[0] == "十" and value[1] in numerals:
        return 10 + numerals[value[1]]
    if len(value) == 2 and value[1] == "十" and value[0] in numerals:
        return numerals[value[0]] * 10
    return None


def _frequency_count(frequency: str) -> str:
    """从常见频次文字中提取每日次数，用于 use_limit。"""
    text = frequency.strip()
    match = re.search(r"(?:每日|每天|一日|1日)?\s*([0-9]+|[一二两三四五六七八九十]+)\s*次", text)
    if match:
        value = _chinese_number(match.group(1))
        return str(value) if value is not None else match.group(1)
    interval = re.search(r"每\s*([0-9]+)\s*小时", text)
    if interval and int(interval.group(1)) > 0:
        hours = int(interval.group(1))
        return str(max(1, 24 // hours))
    if "一次性" in text or text == "立即":
        return "1"
    return ""


def build_usage_desc(dose_count: Any, frequency: Any) -> str:
    """按剂数和频次生成处方用量说明。"""
    count = normalize_number(dose_count)
    freq = clean_text(frequency)
    parts = []
    if count:
        parts.append(f"共{count}剂")
    if freq:
        parts.append(freq)
    return "，".join(parts)


def build_use_limit(usage_desc: str) -> str:
    """按 usage_desc 生成兼容数据集的用量限制：剂数_每日次数。"""
    # 例如“共7剂，每日两次”编码为 7_2。只有剂数时保留 7，不为缺失的频次补默认值；
    # 只有频次且无法识别次数时保留原文，因此单段值不能一概解释为剂数。
    if not usage_desc:
        return ""
    count_match = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*剂", usage_desc)
    frequency = usage_desc.split("，", 1)[1] if "，" in usage_desc else usage_desc
    parts = [normalize_number(count_match.group(1))] if count_match else []
    frequency_count = _frequency_count(frequency)
    if frequency_count:
        parts.append(frequency_count)
    elif frequency and not count_match:
        parts.append(frequency)
    return "_".join(part for part in parts if part)


def prepare_record_data(path: Path) -> pd.DataFrame:
    records = read_excel_table(path)
    require_columns(records, RECORD_REQUIRED_COLUMNS, path)
    records["_mzh"] = records["门诊号"].map(normalize_outpatient_no)
    records["_visit_time"] = records["时间"].map(parse_datetime)
    records["_visit_date"] = records["_visit_time"].map(lambda value: value.date() if value is not None else None)
    # 门诊号只用来找候选明细，不能在这里按号去重。同号跨日甚至同日多条病历
    # 都要分别参与匹配；此处只淘汰缺少门诊号或主诉的行。
    records = records[
        records["_mzh"].ne("")
        & records["主诉"].map(lambda value: not _is_blank_cell(value))
    ].copy()
    return records.reset_index(drop=True)


def mark_reversed_charges(rows: pd.DataFrame) -> pd.DataFrame:
    """一笔负数红冲只抵消一笔相同的正常收费；重开和未冲销的同方不能一起删除。"""
    rows = rows.copy()
    rows["_reversed"] = False
    reversed_rows = rows["收费标志"].eq("被红冲")
    if not reversed_rows.any():
        return rows

    # 红冲可能跨收费日，按原开嘱而非收费时间核对。草药的单量和剂数在红冲行仍为正。
    fields = (
        "_mzh", "_rx_no", "_category", "开嘱时间", "项目代码", "项目名称", "规格", "单位", "单量", "剂数",
    )
    candidates = rows[rows["_rx_no"].isin(rows.loc[reversed_rows, "_rx_no"])]
    charges = defaultdict(list)
    refunds = Counter()
    for index, row in candidates.iterrows():
        try:
            amount = Decimal(clean_text(row.get("数量")))
        except InvalidOperation:
            continue
        if not amount.is_finite() or not amount:
            continue
        key = tuple(clean_text(row.get(field)) for field in fields) + (abs(amount),)
        if row["收费标志"] == "被红冲" and amount < 0:
            refunds[key] += 1
        elif row["收费标志"] == "正常" and amount > 0:
            charges[key].append(index)

    # 同一组原始开嘱若有两笔正常收费、一笔等额红冲，只标记第一笔正常行。
    # 保留正常行索引，便于后续区分“从未匹配到处方”和“匹配到但被全部冲销”。
    cancelled = [index for key, count in refunds.items() for index in charges[key][:count]]
    rows.loc[cancelled, "_reversed"] = True
    unmatched = int(reversed_rows.sum()) - len(cancelled)
    if unmatched:
        print(f"[西区] {unmatched} 条红冲无法配对，未扣除对应正常明细")
    return rows


def active_prescription_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """保留就诊匹配所需的原始正数行，组装处方及换算时只取有效明细。"""
    if rows.empty or "收费标志" not in rows:
        return rows
    if "_reversed" not in rows:
        rows = mark_reversed_charges(rows)
    return rows[rows["收费标志"].eq("正常") & ~rows["_reversed"]]


def prepare_prescription_data(path: Path, *, include_reversals: bool = False) -> pd.DataFrame:
    """先在整张收费表上核销，再按就诊日期匹配；全额冲销也保留就诊索引。"""
    prescriptions = read_excel_table(path)
    require_columns(prescriptions, PRESCRIPTION_REQUIRED_COLUMNS, path)
    prescriptions["_mzh"] = prescriptions["门诊号"].map(normalize_outpatient_no)
    prescriptions["_rx_no"] = prescriptions["处方号"].map(clean_text)
    prescriptions["_category"] = prescriptions["分类名称"].map(clean_text)
    prescriptions["_cooking_method"] = prescriptions["煎法"].map(clean_text)
    # 煎法优先决定组方使用的加工类型，无法识别时才按收费分类推断。
    # 此处“打粉”按饮片分组，原始煎法仍会写入 decocting_method，供后续剂型修正。
    prescriptions["_drug_process_name"] = prescriptions["_cooking_method"].map(
        DRUG_PROCESS_NAMES_BY_COOKING_METHOD
    )
    prescriptions["_cooking_method_fallback"] = prescriptions["_drug_process_name"].isna()
    prescriptions["_drug_process_name"] = prescriptions["_drug_process_name"].fillna(
        prescriptions["_category"].map(DRUG_PROCESS_NAMES)
    )
    order_values = prescriptions.get("开嘱时间", pd.Series(index=prescriptions.index, dtype="object"))
    charge_values = prescriptions.get("收费时间", pd.Series(index=prescriptions.index, dtype="object"))
    order_dates = pd.to_datetime(order_values, errors="coerce")
    charge_dates = pd.to_datetime(charge_values, errors="coerce")
    # _fee_date 用来对齐病历的就诊日。收费可能延后，所以优先用开嘱时间。
    fee_dates = order_dates.combine_first(charge_dates)
    prescriptions["_fee_date"] = fee_dates.dt.date
    prescriptions["收费标志"] = prescriptions["收费标志"].map(clean_text)
    prescriptions = prescriptions[
        prescriptions["_mzh"].ne("")
        & prescriptions["_category"].isin(ALLOWED_CATEGORIES)
        & prescriptions["收费标志"].isin(["正常", "被红冲"])
    ].copy()
    has_count_based_drugs = prescriptions["_category"].isin(COUNT_BASED_CATEGORIES).any()
    if "数量" not in prescriptions.columns and has_count_based_drugs:
        raise ValueError(f"{path} 中有中成药或西药处方，但缺少用于 drug_num 的“数量”列")
    has_herbal_drugs = prescriptions["_category"].isin(HERBAL_CATEGORIES).any()
    if "单量" not in prescriptions.columns and has_herbal_drugs:
        raise ValueError(f"{path} 中有中草药处方，但缺少用于 drug_num 的“单量”列")
    # 必须先让正常行和负数行配对，再按调用方需要去掉负数行。
    # 默认返回的正常行仍可能带 _reversed=True；要取实收药品须调用 active_prescription_rows。
    prescriptions = mark_reversed_charges(prescriptions)
    if not include_reversals:
        prescriptions = prescriptions[prescriptions["收费标志"].eq("正常")]
    return prescriptions.reset_index(drop=True)


def select_prescriptions_for_record(
    record: pd.Series,
    prescriptions_by_mzh: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """按门诊号关联；同一门诊号跨多个日期时，用就诊日期避免串入其他日期处方。"""
    candidates = prescriptions_by_mzh.get(record["_mzh"])
    if candidates is None or candidates.empty:
        return pd.DataFrame()

    record_date = record.get("_visit_date")
    dated = candidates[candidates["_fee_date"].notna()]
    if record_date is not None and not dated.empty:
        same_day = dated[dated["_fee_date"].eq(record_date)]
        if not same_day.empty:
            return same_day.copy()
        if dated["_fee_date"].nunique() > 1:
            return pd.DataFrame()
        # 只有一个处方日期但与病历日期不一致时，不把它误配给本次病历。
        return pd.DataFrame()

    # 病历缺日期时，只有一个已知收费日期才可选取该日明细；多日则放弃匹配。
    # 候选行全部缺日期时才退回只按门诊号匹配，不把无日期行掺入已确定的就诊日。
    if record_date is None and dated["_fee_date"].nunique() > 1:
        return pd.DataFrame()
    if not dated.empty:
        return dated.copy()
    return candidates.copy()


def herbal_dose_grams(spec: str, amount: str) -> Decimal | None:
    """仅在规格包含明确的单个克数时换算单量。"""
    if re.search(r"\d\s*[-~～至/]\s*\d", spec):
        return None
    matches = re.findall(r"(?<![\d.,+\-/])(\d+(?:\.\d+)?)\s*g(?![a-z])", spec, re.I)
    if len(matches) != 1 or not re.fullmatch(r"\d+(?:\.\d+)?", amount):
        return None
    result = Decimal(matches[0]) * Decimal(amount)
    return result if result > 0 else None


def build_drug_entry(row: pd.Series) -> dict[str, Any]:
    """中成药和西药取本次开具的数量、单位；饮片和颗粒按规格换算单量。"""
    category = clean_text(row.get("_category"))
    drug_num_column = "数量" if category in COUNT_BASED_CATEGORIES else "单量"
    drug_num = normalize_number(row.get(drug_num_column))
    unit = clean_text(row.get("单位"))
    process = clean_text(row.get("_drug_process_name")) or DRUG_PROCESS_NAMES.get(category)
    # 例如单量 2 片、规格 2.5g/片，输出的是每剂 5g，不再乘整方剂数。
    # 区间、多种克数或缺少规格时保留原量和单位。配方颗粒按当量值换算另由处方更新脚本处理。
    if category in HERBAL_CATEGORIES and process in {"饮片", "颗粒"} and unit.lower() not in {"", "g", "克"}:
        grams = herbal_dose_grams(clean_text(row.get("规格")), drug_num)
        if grams is not None:
            drug_num = format(grams.normalize(), "f")
            unit = "g"
    return OrderedDict(
        drug_name=clean_text(row.get("项目名称")),
        drug_num=drug_num,
        unit=unit,
        decoction_name="",
    )


def aggregate_prescriptions(rows: pd.DataFrame, treatment_plan: Any) -> list[dict[str, Any]]:
    """按处方和药品加工类型组装 ps，保留中药、中成药和西药明细。"""
    rows = active_prescription_rows(rows)
    if rows.empty:
        return []

    frame = rows.copy()

    # 同一处方号可能包含不同加工类型，需拆成多个 ps 元素；缺号行各用独立临时键，
    # 避免将同次就诊中所有缺号明细拼成一张处方。临时键不会当作来源处方号输出。
    frame["_group_rx_no"] = frame.apply(
        lambda row: row["_rx_no"] or f"__row_{row.name}", axis=1
    )
    result = []
    for (rx_no, drug_process_name), group in frame.groupby(
        ["_group_rx_no", "_drug_process_name"], sort=False, dropna=False
    ):
        # 一行对应一个药品，整方剂数、频次和用法会在多行重复，分别取首个非空值而非累加。
        dose_count = _first_value(group, "剂数")
        frequency = _first_value(group, "频次")
        usage = _first_value(group, "用法")
        usage_desc = build_usage_desc(dose_count, frequency)
        drugs = [build_drug_entry(row) for _, row in group.iterrows() if clean_text(row.get("项目名称"))]
        if not drugs:
            continue

        result.append(
            OrderedDict(
                id=None,
                prescription_order_id="" if str(rx_no).startswith("__row_") else str(rx_no),
                order_sn="" if str(rx_no).startswith("__row_") else str(rx_no),
                usage_type=usage,
                decocting_method=_first_value(group, "煎法"),
                drug_process_name=drug_process_name,
                use_limit=build_use_limit(usage_desc),
                doctor_advice=clean_text(treatment_plan),
                usage_desc=usage_desc,
                drugs=drugs,
            )
        )
        flatten_prescription(result[-1])
    # 缺号时补的是当前病历内从 0 开始的可用编号，不能据此认定原收费表存在同号处方。
    assign_prescription_order_ids(result)
    return result


def build_record(
    row: pd.Series,
    prescription_rows: pd.DataFrame,
    doctor_name: str,
    doctor_id: int | None,
    patient_id_allocator: PatientIdAllocator,
) -> dict[str, Any]:
    visit_time = datetime_text(row.get("时间"))
    complaint = clean_text(row.get("主诉"))
    # 重建时把两项检查按标签并入现病史，同时保留独立的 admin_*_describe 字段。
    # 单独回填检查描述时不会重新拼接 new_medical_history。
    history_parts = []
    for label, column in (("现病史", "现病史"), ("体格检查", "体格检查"), ("辅助检查", "辅助检查")):
        value = clean_text(row.get(column))
        if value:
            history_parts.append(f"{label}：{value}")

    treatment_plan = clean_text(row.get("治疗计划及建议"))
    diagnoses = classify_diagnosis_by_rule(row.get("初步诊断"))
    # 证件号、初复诊和结账时间取自已匹配的收费行。就诊信息即使在全部红冲时仍可用，
    # 只有组装 ps 时才剔除已冲销的药品。
    is_first = _first_value(prescription_rows, "初复诊")
    old_medical_history = clean_text(row.get("既往史"))
    allergic_history = clean_text(row.get("过敏史"))
    personal_history = clean_text(row.get("个人史"))
    family_history = clean_text(row.get("家族史"))
    patient_idcard = _first_value(prescription_rows, "证件号")
    admin_face_describe = clean_text(row.get("体格检查"))
    admin_report_describe = clean_text(row.get("辅助检查"))

    return OrderedDict(
        order_sn=normalize_outpatient_no(row.get("门诊号")),
        inquiry_method="门诊",
        is_first=is_first,
        created_at=visit_time,
        start_time=visit_time,
        stop_time=_first_datetime(prescription_rows, "结账时间"),
        user_info_id=None,
        patient_id=patient_id_allocator.get_or_create(patient_idcard),
        patient_name=clean_text(row.get("患者姓名")),
        patient_sex=clean_text(row.get("患者性别")),
        patient_age=normalize_number(re.sub(r"[^0-9.]", "", clean_text(row.get("年龄")))),
        patient_idcard=patient_idcard,
        patient_mobile="",
        patient_height=None,
        patient_weight=None,
        patient_appeal=complaint,
        doc_ass_stu_appeal=complaint,
        new_medical_history="\n".join(history_parts),
        is_old_medical_history="是" if has_history_content(old_medical_history) else "否",
        old_medical_history=old_medical_history,
        is_allergic_history="是" if has_history_content(allergic_history) else "否",
        allergic_history=allergic_history,
        is_personal_history="是" if has_history_content(personal_history) else "否",
        personal_history=personal_history,
        is_special="",
        special_history="",
        is_child_history="",
        birth_detail="",
        is_marriage_history="",
        is_family_history="是" if has_history_content(family_history) else "否",
        family_history=family_history,
        inspection_report_img=[],
        tongue_face_img=[],
        admin_report_img=[],
        admin_face_img=[],
        admin_report_describe=admin_report_describe,
        admin_face_describe=admin_face_describe,
        diagnosis_illness=diagnoses["diagnosis_illness"],
        diagnosis_sickness=diagnoses["diagnosis_sickness"],
        diagnosis_disease=diagnoses["diagnosis_disease"],
        disposition=treatment_plan,
        see_doc_time=visit_time,
        doctor_id=doctor_id,
        doctor_name=doctor_name,
        ps=aggregate_prescriptions(prescription_rows, treatment_plan),
        im_msg=[],
    )


def assign_date_prefixed_order_sns(records: list[dict[str, Any]]) -> int:
    """Use the visit date and complete outpatient number for every record."""
    candidates = []
    for record in records:
        outpatient_no = str(record["order_sn"]).strip().replace("_", "")
        visit_time = parse_datetime(record.get("created_at"))
        if not outpatient_no or visit_time is None:
            raise ValueError(f"无法根据完整门诊号和就诊时间生成 order_sn: {record.get('order_sn')}")
        candidates.append(f"{visit_time:%Y%m%d}{outpatient_no}")

    # 病历级 order_sn 与 ps 内的处方号无关。同日同号首次使用原组合，后续从 02 起追加序号。
    # 先预留本批只出现一次的组合，避免生成的序号占用另一条病历本来就有的完整门诊号。
    candidate_counts = Counter(candidates)
    reserved_unique = {candidate for candidate, count in candidate_counts.items() if count == 1}
    changed = 0
    used_order_sns: set[str] = set()
    for record, base in zip(records, candidates):
        candidate = base
        if candidate in used_order_sns:
            sequence = 2
            candidate = f"{base}{sequence:02d}"
            while candidate in used_order_sns or candidate in reserved_unique:
                sequence += 1
                candidate = f"{base}{sequence:02d}"
        changed += candidate != record["order_sn"]
        record["order_sn"] = candidate
        used_order_sns.add(candidate)
    return changed


def discover_doctors(data_dir: Path) -> list[str]:
    names = []
    for record_path in sorted(data_dir.glob("* 病历.xlsx")):
        if record_path.name.startswith("~$"):
            continue
        doctor_name = record_path.stem.removesuffix(" 病历")
        if (data_dir / f"{doctor_name}.xlsx").exists():
            names.append(doctor_name)
    return names


def process_doctor(
    doctor_name: str,
    record_path: Path,
    prescription_path: Path,
    output_dir: Path,
    doctor_id: int | None = None,
    patient_id_allocator: PatientIdAllocator | None = None,
) -> Path:
    if patient_id_allocator is None:
        patient_id_allocator = PatientIdAllocator(output_dir, [(doctor_name, doctor_id)])

    print(f"\n[{doctor_name}] 读取病历: {record_path}")
    records = prepare_record_data(record_path)
    print(f"  有效病历行: {len(records)}，门诊号数: {records['_mzh'].nunique()}")

    print(f"[{doctor_name}] 读取收费处方明细: {prescription_path}")
    prescriptions = prepare_prescription_data(prescription_path)
    reversed_count = int(prescriptions["_reversed"].sum())
    print(
        f"  保留药品明细: {len(prescriptions) - reversed_count}，已冲销: {reversed_count}，"
        f"门诊号数: {prescriptions['_mzh'].nunique()}"
    )
    fallback_count = int(
        (
            prescriptions["_cooking_method_fallback"]
            & prescriptions["_category"].isin(HERBAL_CATEGORIES)
        ).sum()
    )
    if fallback_count:
        print(f"  草药类煎法为空或未识别、按分类名称回退: {fallback_count} 条")

    # 每位医生只分组一次，逐条病历再按日期筛选。没有候选就诊的病历不输出；
    # 能匹配但整次就诊已红冲时保留病历，输出 ps=[]。
    prescriptions_by_mzh = {mzh: group for mzh, group in prescriptions.groupby("_mzh", sort=False)}
    output_records = []
    unmatched = 0
    for _, record in records.iterrows():
        matching_rows = select_prescriptions_for_record(record, prescriptions_by_mzh)
        if matching_rows.empty:
            unmatched += 1
            continue
        output_records.append(
            build_record(record, matching_rows, doctor_name, doctor_id, patient_id_allocator)
        )

    formatted_order_sns = assign_date_prefixed_order_sns(output_records)

    if doctor_id is not None:
        folder_name = f"doctor_{doctor_id}_{doctor_name}"
    else:
        folder_name = f"doctor_二期西区_{doctor_name}"
    target_dir = output_dir / folder_name
    target_dir.mkdir(parents=True, exist_ok=True)
    out_path = target_dir / "medical_records_ai.jsonl"
    with out_path.open("w", encoding="utf-8") as file:
        for record in output_records:
            file.write(json.dumps(record, ensure_ascii=False, separators=(",", ":"), default=str) + "\n")

    duplicate_order_sn = len(output_records) - len({row["order_sn"] for row in output_records})
    print(f"[{doctor_name}] 已写出 {len(output_records)} 条 -> {out_path}")
    print(
        f"  无匹配处方的病历行: {unmatched}；"
        f"已转换为日期加完整门诊号的病历: {formatted_order_sns}；"
        f"处理后重复 order_sn: {duplicate_order_sn}"
    )
    return out_path


def normalize_patient_name(value: Any) -> str:
    """规范患者姓名用于和同次病历匹配."""
    return re.sub(r"\s+", "", clean_text(value)).casefold()


def get_base_order_no(order_sn: Any, visit_time: Any, source_order_nos: set[str]) -> str:
    """还原清洗时采用日期前缀和同日序号编码的门诊号."""
    normalized_order_no = normalize_outpatient_no(order_sn)
    if normalized_order_no in source_order_nos:
        return normalized_order_no

    parsed_visit_time = parse_datetime(visit_time)
    if parsed_visit_time is None:
        return ""

    # 新格式为日期前缀 + 完整门诊号 + 可选的同日序号。门诊号本身也以数字结尾，
    # 先查完整值，必要时再从源表选择最长匹配的前缀，不能固定截掉末两位。
    date_prefix = f"{parsed_visit_time:%Y%m%d}"
    if normalized_order_no.startswith(date_prefix):
        outpatient_no = normalized_order_no[len(date_prefix) :]
        if outpatient_no in source_order_nos:
            return outpatient_no
        candidates = [
            source_no
            for source_no in source_order_nos
            if outpatient_no.startswith(source_no)
            and len(outpatient_no[len(source_no) :]) >= 2
            and outpatient_no[len(source_no) :].isdigit()
        ]
        if candidates:
            return max(candidates, key=len)

    # 兼容旧文件的“门诊号_日期[_序号]”；还原值仍须存在于源表。
    date_suffix = f"_{parsed_visit_time:%Y%m%d}"
    candidate = re.sub(rf"{re.escape(date_suffix)}(?:_\d{{2,}})?$", "", normalized_order_no)
    return candidate if candidate in source_order_nos else ""


def build_examination_descriptions_index(
    record_path: Path,
    prescription_path: Path,
) -> tuple[dict[tuple[str, str, str, str], set[tuple[str, str]]], set[str]]:
    """按门诊号、就诊时间、患者姓名和证件号索引两类检查描述。"""
    records = prepare_record_data(record_path)
    require_columns(records, ("体格检查", "辅助检查"), record_path)
    prescriptions = prepare_prescription_data(prescription_path)
    card_by_mzh_and_date: dict[tuple[str, Any], str] = {}
    card_by_mzh: dict[str, str] = {}
    dates_by_mzh: dict[str, set[Any]] = defaultdict(set)
    for mzh, group in prescriptions.groupby("_mzh", sort=False):
        card_by_mzh[mzh] = normalize_patient_idcard(_first_value(group, "证件号"))
        dated_rows = group[group["_fee_date"].notna()]
        for fee_date, date_rows in dated_rows.groupby("_fee_date", sort=False):
            dates_by_mzh[mzh].add(fee_date)
            card_by_mzh_and_date[(mzh, fee_date)] = normalize_patient_idcard(_first_value(date_rows, "证件号"))

    # 证件号来自收费表，检查内容来自病历表。相同就诊键下用集合去重：
    # 重复导出的同一对检查结果可以回填，内容不同则保留全部候选供写回前检查。
    examinations_by_visit: dict[tuple[str, str, str, str], set[tuple[str, str]]] = defaultdict(set)

    for _, record in records.iterrows():
        mzh = record["_mzh"]
        record_date = record.get("_visit_date")
        fee_dates = dates_by_mzh.get(mzh, set())
        if record_date is not None:
            if (mzh, record_date) in card_by_mzh_and_date:
                patient_idcard = card_by_mzh_and_date[(mzh, record_date)]
            elif not fee_dates:
                patient_idcard = card_by_mzh.get(mzh, "")
            else:
                patient_idcard = ""
        elif len(fee_dates) == 1:
            only_date = next(iter(fee_dates))
            patient_idcard = card_by_mzh_and_date[(mzh, only_date)]
        elif not fee_dates:
            patient_idcard = card_by_mzh.get(mzh, "")
        else:
            patient_idcard = ""

        visit_time = datetime_text(record.get("时间"))
        patient_name = normalize_patient_name(record.get("患者姓名"))
        if not patient_idcard or not visit_time or not patient_name:
            continue

        key = (mzh, visit_time, patient_name, patient_idcard)
        examinations_by_visit[key].add(
            (clean_text(record.get("体格检查")), clean_text(record.get("辅助检查")))
        )

    return dict(examinations_by_visit), set(records["_mzh"])


def _output_file_for_doctor(output_dir: Path, doctor_name: str) -> Path:
    """查找指定医生现有的西区处理文件."""
    folder_names = {f"doctor_二期西区_{doctor_name}"}
    doctor_id = DOCTOR_ID_BY_NAME.get(doctor_name)
    if doctor_id is not None:
        folder_names.add(f"doctor_{doctor_id}_{doctor_name}")
    matches = sorted(
        path
        for folder_name in folder_names
        if (path := output_dir / folder_name / "medical_records_ai.jsonl").is_file()
    )
    if len(matches) != 1:
        raise FileNotFoundError(
            f"{doctor_name} 对应的处理文件应有且仅有一个，实际找到 {len(matches)} 个"
        )
    return matches[0]


def _atomic_replace_files(file_plans: list[tuple[Path, bytes, bytes]]) -> None:
    """先完整写好临时文件，再原子替换；发生失败时恢复已替换文件."""
    temporary_paths: dict[Path, Path] = {}
    replaced_paths: list[tuple[Path, bytes, int]] = []
    modes = {path: stat.S_IMODE(path.stat().st_mode) for path, _, _ in file_plans}
    try:
        for path, original_bytes, new_bytes in file_plans:
            if path.read_bytes() != original_bytes:
                raise RuntimeError(f"{path} 在准备写回期间发生变化，已取消更新")
            with tempfile.NamedTemporaryFile(
                "wb",
                dir=path.parent,
                prefix=f".{path.name}.",
                suffix=".tmp",
                delete=False,
            ) as file:
                temporary_path = Path(file.name)
                file.write(new_bytes)
            os.chmod(temporary_path, modes[path])
            temporary_paths[path] = temporary_path

        # 生成临时文件期间其他任务可能已更新病历，提交第一份文件前再校验整批原文。
        for path, original_bytes, _ in file_plans:
            if path.read_bytes() != original_bytes:
                raise RuntimeError(f"{path} 在提交前发生变化，已取消更新")

        for path, original_bytes, _ in file_plans:
            os.replace(temporary_paths.pop(path), path)
            replaced_paths.append((path, original_bytes, modes[path]))
    except Exception:
        # os.replace 只保证单个文件的原子替换；跨文件失败时按本次提交的逆序恢复。
        for path, original_bytes, mode in reversed(replaced_paths):
            with tempfile.NamedTemporaryFile(
                "wb",
                dir=path.parent,
                prefix=f".{path.name}.rollback.",
                suffix=".tmp",
                delete=False,
            ) as file:
                rollback_path = Path(file.name)
                file.write(original_bytes)
            os.chmod(rollback_path, mode)
            os.replace(rollback_path, path)
        raise
    finally:
        for temporary_path in temporary_paths.values():
            if temporary_path.exists():
                temporary_path.unlink()


def update_processed_examination_descriptions(
    data_dir: Path,
    output_dir: Path,
    doctor_name: str | None = None,
    dry_run: bool = False,
) -> dict[str, int]:
    """只更新现有西区 JSONL 中的体格检查和辅助检查描述字段。"""
    doctor_names = [doctor_name] if doctor_name else discover_doctors(data_dir)
    if not doctor_names:
        raise FileNotFoundError(f"在 {data_dir} 下没有找到西区医生病历")

    file_plans: list[tuple[Path, bytes, bytes]] = []
    total_records = 0
    matched_records = 0
    unmatched_records = 0
    changed_records = 0
    ambiguous_records = 0

    for name in doctor_names:
        record_path = data_dir / f"{name} 病历.xlsx"
        prescription_path = data_dir / f"{name}.xlsx"
        output_path = _output_file_for_doctor(output_dir, name)
        examinations_by_visit, source_order_nos = build_examination_descriptions_index(
            record_path, prescription_path
        )
        original_bytes = output_path.read_bytes()
        original_text = original_bytes.decode("utf-8")
        output_lines: list[str] = []
        doctor_total = 0
        doctor_matched = 0
        doctor_unmatched = 0
        doctor_changed = 0

        for line_number, raw_line in enumerate(original_text.splitlines(keepends=True), start=1):
            line_ending = "\r\n" if raw_line.endswith("\r\n") else "\n" if raw_line.endswith("\n") else ""
            content = raw_line[: -len(line_ending)] if line_ending else raw_line
            if not content.strip():
                output_lines.append(raw_line)
                continue

            try:
                record = json.loads(content)
            except json.JSONDecodeError as error:
                raise ValueError(f"{output_path}:{line_number} 不是有效 JSON: {error.msg}") from error
            if not isinstance(record, dict):
                raise ValueError(f"{output_path}:{line_number} 的 JSON 根节点不是对象")

            doctor_total += 1
            base_order_no = get_base_order_no(record.get("order_sn"), record.get("created_at"), source_order_nos)
            key = (
                base_order_no,
                datetime_text(record.get("created_at")),
                normalize_patient_name(record.get("patient_name")),
                normalize_patient_idcard(record.get("patient_idcard")),
            )
            # 回填要求四项齐全且完全匹配，不按相似姓名或同日门诊号放宽条件。
            # 未命中保留原行；多种候选则记录冲突，等所有医生检查完再统一取消写回。
            examination_values = examinations_by_visit.get(key) if all(key) else None
            if not examination_values:
                doctor_unmatched += 1
                output_lines.append(raw_line)
                continue
            if len(examination_values) != 1:
                ambiguous_records += 1
                output_lines.append(raw_line)
                continue

            doctor_matched += 1
            desired_face_value, desired_report_value = next(iter(examination_values))
            # 同步的是源表当前值，包括空字符串。只允许两个检查字段发生值变化；
            # 命中行会重新序列化 JSON，因此这里比较字段内容，而不是文本排版。
            original_other_fields = {
                field: value
                for field, value in record.items()
                if field not in {"admin_face_describe", "admin_report_describe"}
            }
            face_changed = record.get("admin_face_describe") != desired_face_value
            report_changed = record.get("admin_report_describe") != desired_report_value
            if face_changed:
                record["admin_face_describe"] = desired_face_value
            if report_changed:
                record["admin_report_describe"] = desired_report_value
            if face_changed or report_changed:
                doctor_changed += 1
            if original_other_fields != {
                field: value
                for field, value in record.items()
                if field not in {"admin_face_describe", "admin_report_describe"}
            }:
                raise AssertionError(
                    f"{output_path}:{line_number} 除 admin_face_describe、admin_report_describe 外的字段发生变化"
                )
            output_lines.append(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + line_ending)

        file_plans.append((output_path, original_bytes, "".join(output_lines).encode("utf-8")))
        total_records += doctor_total
        matched_records += doctor_matched
        unmatched_records += doctor_unmatched
        changed_records += doctor_changed
        print(
            f"[{name}] 病历 {doctor_total} 条，匹配 {doctor_matched} 条，"
            f"未匹配 {doctor_unmatched} 条，待修改 {doctor_changed} 条"
        )

    if ambiguous_records:
        raise ValueError(f"发现 {ambiguous_records} 条病历对应多种体格检查，已取消全部写回")
    if not dry_run:
        _atomic_replace_files(file_plans)

    return {
        "doctor_files": len(file_plans),
        "total_records": total_records,
        "matched_records": matched_records,
        "unmatched_records": unmatched_records,
        "changed_records": changed_records,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="清洗二期西区医生病历与收费处方明细，生成 medical_records_ai.jsonl")
    parser.add_argument(
        "--doctorname", "--doctor-name", dest="doctor_name", help="只处理指定医生；默认处理目录中的全部医生"
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="二期西区源数据目录")
    parser.add_argument(
        "--record-path", "--record_path", type=Path, help="指定病历文件，需要同时指定处方文件和医生姓名"
    )
    parser.add_argument("--prescription-path", "--prescription_path", type=Path, help="指定收费处方明细文件")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="处理结果根目录")
    parser.add_argument(
        "--update-admin-face-describe",
        "--update-examination-descriptions",
        dest="update_examination_descriptions",
        action="store_true",
        help="只将现有处理结果中的体格检查和辅助检查更新到对应描述字段",
    )
    parser.add_argument("--dry-run", action="store_true", help="仅统计更新匹配结果，不写回文件")
    return parser


def main() -> list[Path]:
    args = build_parser().parse_args()
    if args.dry_run and not args.update_examination_descriptions:
        raise SystemExit("--dry-run 需要与 --update-examination-descriptions 一起使用")

    if args.update_examination_descriptions:
        if args.record_path or args.prescription_path:
            raise SystemExit("--update-admin-face-describe 使用 --data-dir 中的医生配对文件，不接受指定单个源文件")
        summary = update_processed_examination_descriptions(
            args.data_dir,
            args.output_dir,
            doctor_name=args.doctor_name,
            dry_run=args.dry_run,
        )
        action = "匹配预览完成，未写回" if args.dry_run else "更新完成"
        print(
            f"{action}：医生文件 {summary['doctor_files']} 份，病历 {summary['total_records']} 条，"
            f"匹配 {summary['matched_records']} 条，未匹配 {summary['unmatched_records']} 条，"
            f"更新检查描述字段的病历 {summary['changed_records']} 条。"
        )
        return []

    if args.record_path or args.prescription_path:
        if not args.doctor_name or not args.record_path or not args.prescription_path:
            raise SystemExit("指定文件时必须同时提供 --doctorname、--record-path 和 --prescription-path")
        doctors = [(args.doctor_name, args.record_path, args.prescription_path)]
    elif args.doctor_name:
        doctors = [
            (
                args.doctor_name,
                args.data_dir / f"{args.doctor_name} 病历.xlsx",
                args.data_dir / f"{args.doctor_name}.xlsx",
            )
        ]
    else:
        doctors = [
            (name, args.data_dir / f"{name} 病历.xlsx", args.data_dir / f"{name}.xlsx")
            for name in discover_doctors(args.data_dir)
        ]

    if not doctors:
        raise SystemExit(f"在 {args.data_dir} 下没有找到“医生名 病历.xlsx”与“医生名.xlsx”配对文件")

    print(f"***doctors {doctors}, output_dir {args.output_dir}")
    # 所选医生共享同一分配器；预加载范围是本次选中的医生输出文件，并非全库患者。
    patient_id_allocator = PatientIdAllocator(
        args.output_dir,
        [(name, DOCTOR_ID_BY_NAME.get(name)) for name, _, _ in doctors],
    )

    output_paths = [
        process_doctor(
            name,
            record_path,
            prescription_path,
            args.output_dir,
            DOCTOR_ID_BY_NAME.get(name),
            patient_id_allocator,
        )
        for name, record_path, prescription_path in doctors
    ]
    if len(output_paths) > 1:
        # 单个文件内部已经处理同日重号；批量重建还要检查本次输出文件之间的编号冲突。
        from medical.data_utils.raw_data_clear import reprocess_xiqu_order_sn as reprocess

        plans = reprocess.build_file_plans(output_paths, args.data_dir)
        changed_plans = [plan for plan in plans if plan.original_bytes != plan.new_bytes]
        if changed_plans:
            reprocess.atomic_replace_many(changed_plans)
        print(f"西区医生文件间重复 order_sn 已去重: {sum(plan.changed_count for plan in plans)} 条记录")
    return output_paths


if __name__ == "__main__":
    main()
