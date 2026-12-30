# ruff: noqa: D205, D212, D301, D415, W605
"""按二期总院病历和收费明细重新关联已有 JSONL 的 ps。

按就诊 ID、患者和结算日确认归属，先规范处方再合并同方剂数。
默认预演并生成异常清单；--apply 备份原文件后仅修改处方，不写标注库或快照库。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from collections import Counter, OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from medical.constants import DOCTORS_MAPPING  # noqa: E402
from medical.data_utils.prescription_output import assign_prescription_order_ids, flatten_prescription  # noqa: E402
from medical.data_utils.raw_data_clear.clear_xiqu_records import (  # noqa: E402
    datetime_text,
    herbal_dose_grams,
    normalize_number,
)
from medical.data_utils.zongyuan_history import history_with_exams  # noqa: E402


DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "medical/processed_data"
REVIEW_DIR = PROJECT_ROOT / "outputs/zongyuan_review"
DEFAULT_PHASE2_DATA_DIR = PROJECT_ROOT / "medical/data/二期总院"
USAGE_TYPE_PATTERN = re.compile(r"(?:^|[,，;；])\s*(代茶饮|代水饮|灌肠|口服|水煎服|外敷|外洗)\s*(?=$|[,，;；])")
DECOCTING_METHOD_PATTERN = re.compile(
    r"(?:^|[,，;；])\s*(自煎|制膏|机械煎药\s*[（(]\s*(?:200\s*ml\s*[*×x]\s*2|"
    r"150\s*ml\s*[*×x]\s*[234]|100\s*ml\s*[*×x]\s*[1-5])\s*[)）])\s*(?=$|[,，;；])",
    re.IGNORECASE,
)
DOCTOR_ID_BY_NAME = {doctor_name: doctor_id for doctor_id, doctor_name in DOCTORS_MAPPING.items()}
PHASE2_RECORD_REQUIRED_COLUMNS = (
    "就诊ID",
    "病历ID",
    "病人ID",
    "患者姓名",
    "患者性别",
    "挂号年龄",
    "身份证号",
    "移动电话",
    "正文",
    "病历书写时间",
)
PHASE2_PRESCRIPTION_REQUIRED_COLUMNS = (
    "就诊ID",
    "处方号",
    "结算时间",
    "费用类别",
    "医院项目名称",
    "数量",
    "剂数",
    "计价单位",
    "退费标识",
)
PHASE2_OUTPUT_FIELDS = (
    "patient_appeal",
    "new_medical_history",
    "old_medical_history",
    "allergic_history",
    "personal_history",
    "family_history",
    "special_history",
    "marriage_history",
    "birth_detail",
    "diagnosis_illness",
    "diagnosis_sickness",
    "diagnosis_disease",
    "diagnosis_illness_reason",
    "diagnosis_disease_reason",
    "diagnosis_sickness_reason",
)
# 同时决定混合处方拆分后的编号顺序。
PHASE2_MEDICAL_CATEGORIES = ("中药费", "中成药费", "西药费")
# 二期字段别名同时用于正文匹配和结构化列回退。新增别名也会成为其他段落的结束标记。
PHASE2_SOURCE_FIELDS = {
    "patient_appeal": ("患者主诉", "主诉"),
    "new_medical_history": ("现病史",),
    "old_medical_history": ("既往史",),
    "allergic_history": ("过敏史", "药物过敏史"),
    "family_history": ("家族史",),
    "personal_history": ("个人史",),
    "special_history": ("特殊时期", "特殊史"),
    "marriage_history": ("婚姻史", "婚姻状态", "婚姻状况"),
    "birth_detail": ("生育史", "孕产史", "婚育史"),
    "diagnosis_illness": ("西医主诊断", "西医诊断", "diagnosis_illness"),
    "diagnosis_sickness": ("中医病名", "中医主诊断", "diagnosis_sickness"),
    "diagnosis_disease": ("中医症候名称", "中医证候", "证候", "diagnosis_disease"),
}
PHASE2_SECTION_STOP_LABELS = tuple(alias for aliases in PHASE2_SOURCE_FIELDS.values() for alias in aliases) + (
    "就诊类型",
    "体格检查",
    "辅助检查",
    "初步诊断",
    "处理措施",
    "治疗方案",
    "医师签名",
)


def clean_cell(value: Any) -> str:
    """把 Excel 单元格值转成干净字符串。"""
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d %H:%M:%S")
    text = str(value).strip()
    if text.lower() in {"nan", "nat", "none", "<na>"}:
        return ""
    return re.sub(r"\s+", " ", text)


def normalize_id(value: Any) -> str:
    """规范问诊单 ID，避免 559733.0 这类 Excel 数字格式影响关联。"""
    # 在文本上去掉 Excel 产生的整数后缀，避免转成浮点数时丢失长编号的末位。
    text = clean_cell(value)
    if not text:
        return ""
    return re.sub(r"\.0$", "", text).strip()


def read_phase2_excel_all_sheets(path: Path) -> pd.DataFrame:
    """以文本方式读取二期总院 Excel，避免病历ID和证件号被转成浮点数。"""
    if not path.exists():
        raise FileNotFoundError(f"Excel 文件不存在: {path}")
    sheets = pd.read_excel(path, sheet_name=None, dtype=str)
    # 所有非空工作表按原顺序拼接；保留来源 Sheet，方便回到原表排查异常。
    frames = []
    for sheet_name, frame in sheets.items():
        if frame.empty:
            continue
        frame = frame.dropna(how="all").copy()
        if frame.empty:
            continue
        frame["来源Sheet"] = sheet_name
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def require_columns(frame: pd.DataFrame, columns: tuple[str, ...], path: Path) -> None:
    """校验 Excel 是否包含清洗流程所需的字段。"""
    missing_columns = [column for column in columns if column not in frame.columns]
    if missing_columns:
        raise ValueError(f"{path} 缺少必需列: {', '.join(missing_columns)}")


def normalize_date_series(series: pd.Series) -> pd.Series:
    """把日期时间字段标准化为 date，用于按天匹配。"""
    return pd.to_datetime(series, errors="coerce", format="mixed").dt.date


def to_number(value: Any) -> float | None:
    """把单元格转成数字，失败返回 None。"""
    text = clean_cell(value)
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def format_number(value: float) -> str:
    """格式化数字，整数不保留 .0。"""
    if value.is_integer():
        return str(int(value))
    return f"{value:.6g}"


def extract_usage_methods(value: Any) -> tuple[str, str]:
    """Extract route and cooking method from the header before the drug-list colon."""
    # 冒号后可能是单味药的加工说明，不能用来判断整方用法或煎法。
    header = re.split(r"[:：]", clean_cell(value), maxsplit=1)[0]
    usage_match = USAGE_TYPE_PATTERN.search(header)
    cooking_match = DECOCTING_METHOD_PATTERN.search(header)
    cooking = cooking_match.group(1) if cooking_match else ""
    if cooking.startswith("机械煎药"):
        # 保留每包容量和包数，只统一括号、乘号、空白及 ml 的大小写。
        cooking = re.sub(r"\s+", "", cooking).replace("(", "（").replace(")", "）")
        cooking = re.sub(r"ml", "ml", cooking, flags=re.IGNORECASE)
        cooking = re.sub(r"[×xX]", "*", cooking)
    return usage_match.group(1) if usage_match else "", cooking


def prescription_usage_methods(rows: list[pd.Series]) -> tuple[str, str]:
    """Require one consistent nonblank instruction per prescription group."""
    extracted = [extract_usage_methods(row.get("用法")) for row in rows]
    fields = []
    # 用法和煎法可分别来自不同明细行；同一字段出现两个非空值时不能任选一行。
    for index in range(2):
        values = {pair[index] for pair in extracted if pair[index]}
        if len(values) > 1:
            raise ValueError(f"同一处方存在不同的用法或煎法: {sorted(values)}")
        fields.append(next(iter(values), ""))
    return fields[0], fields[1]


def extract_visit_type(record: pd.Series) -> str:
    """只识别初诊和复诊，兼容正文标签后省略冒号的写法。"""
    match = re.search(r"就诊类型\s*[：:]?\s*(初诊|复诊)", clean_body_text(record.get("正文")))
    return match.group(1) if match else ""


def latest_phase2_prescription_file(paths: list[Path]) -> Path:
    """按文件名中的导出截止日选最新收费表，不使用文件修改时间。"""
    if not paths:
        raise FileNotFoundError("未找到总院收费明细表")
    if len(paths) == 1:
        return paths[0]
    dated = []
    for path in paths:
        match = re.search(r"-(\d{8})-(\d{4}|\d{6}|\d{8})$", path.stem)
        if not match:
            raise ValueError(f"收费表日期无法识别，请显式指定文件: {path}")
        # MMDD 沿用起始年份，YYMMDD 补世纪，YYYYMMDD 则直接解析。
        end = match.group(2)
        end = match.group(1)[:4] + end if len(end) == 4 else "20" + end if len(end) == 6 else end
        dated.append((datetime.strptime(end, "%Y%m%d"), path))
    latest = max(date for date, _ in dated)
    matches = [path for date, path in dated if date == latest]
    if len(matches) != 1:
        raise ValueError(f"相同截止日期有多份收费明细表，请显式指定: {matches}")
    return matches[0]


def resolve_phase2_paths(args: argparse.Namespace) -> tuple[str, Path, Path, Path]:
    """定位二期总院医生的门诊病历、收费明细和 JSONL 输出路径。"""
    doctorname = clean_cell(args.doctorname)
    source_dir = Path(getattr(args, "source_dir", DEFAULT_PHASE2_DATA_DIR))

    def resolve_input(explicit_path: Path | None, pattern: str, label: str) -> Path:
        if explicit_path is not None:
            return Path(explicit_path)
        matches = sorted(
            path for path in source_dir.glob(pattern) if path.is_file() and not path.name.startswith("~$")
        )
        if label == "门诊收费明细" and matches:
            return latest_phase2_prescription_file(matches)
        if len(matches) != 1:
            if not matches:
                raise FileNotFoundError(f"{source_dir} 下未找到{doctorname}的{label}文件（{pattern}）")
            raise ValueError(
                f"{source_dir} 下找到多个{doctorname}的{label}文件，请通过命令行显式指定："
                + ", ".join(path.name for path in matches)
            )
        return matches[0]

    record_file = resolve_input(args.record_file, f"{doctorname}-门诊病历-*.xlsx", "门诊病历")
    prescription_file = resolve_input(
        args.prescription_file,
        f"{doctorname}-门诊收费明细-*.xlsx",
        "门诊收费明细",
    )
    output_path = args.output
    if not output_path:
        matches = sorted(args.output_dir.glob(f"doctor_*_{doctorname}/medical_records_ai.jsonl"))
        if len(matches) != 1:
            raise ValueError(f"{doctorname} 找到 {len(matches)} 个本地病历文件，需唯一匹配或通过 --output 指定")
        output_path = matches[0]
    if output_path.suffix.lower() != ".jsonl":
        output_path = output_path.with_suffix(".jsonl")
    return doctorname, record_file, prescription_file, Path(output_path)


def discover_phase2_doctor_files(source_dir: Path) -> list[tuple[str, Path, Path]]:
    """扫描二期总院目录，校验并返回每位医生的病历表和收费明细表。"""
    if not source_dir.is_dir():
        raise FileNotFoundError(f"二期总院数据目录不存在: {source_dir}")

    files_by_doctor: dict[str, dict[str, list[Path]]] = {}
    for path in sorted(source_dir.iterdir()):
        if not path.is_file() or path.name.startswith("~$") or path.suffix.lower() != ".xlsx":
            continue
        for marker, file_type in (("-门诊病历-", "record"), ("-门诊收费明细-", "prescription")):
            if marker not in path.name:
                continue
            doctor_name = path.name.split(marker, maxsplit=1)[0].strip()
            if doctor_name:
                files_by_doctor.setdefault(doctor_name, {"record": [], "prescription": []})[file_type].append(path)
            break

    if not files_by_doctor:
        raise FileNotFoundError(f"{source_dir} 下没有找到医生门诊病历或收费明细 Excel 文件")

    # 先检查所有医生的文件配对，再开始逐位写出，避免中途才发现某位医生缺表。
    incomplete = []
    doctor_files = []
    for doctor_name, files in sorted(files_by_doctor.items()):
        record_files = files["record"]
        prescription_files = files["prescription"]
        if len(record_files) != 1 or not prescription_files:
            details = []
            if not record_files:
                details.append("缺少门诊病历表")
            elif len(record_files) > 1:
                details.append("门诊病历表有多个: " + ", ".join(path.name for path in record_files))
            if not prescription_files:
                details.append("缺少门诊收费明细表")
            elif len(prescription_files) > 1:
                details.append("门诊收费明细表有多个: " + ", ".join(path.name for path in prescription_files))
            incomplete.append(f"{doctor_name}（{'；'.join(details)}）")
            continue
        doctor_files.append((doctor_name, record_files[0], latest_phase2_prescription_file(prescription_files)))

    if incomplete:
        raise ValueError("二期总院医生文件未能一一配对：" + "；".join(incomplete))
    return doctor_files


def clean_body_text(value: Any) -> str:
    """清理正文空值，但保留换行，方便模型识别病历分段。"""
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    text = str(value).replace("\r\n", "\n").replace("\r", "\n").strip()
    return "" if text.lower() in {"nan", "nat", "none", "<na>"} else text


def phase2_extract_section(text: str, aliases: tuple[str, ...]) -> str:
    """按病历正文中的结构化标签，用正则抽取对应段落。"""
    if not text:
        return ""
    # 二期正文可能把多段写在同一行。以行首、空白或标点为边界，标签后必须有冒号。
    labels = "|".join(re.escape(label) for label in sorted(aliases, key=len, reverse=True))
    # 保留冒号后的换行，让紧邻的下一个标签仍能被识别为空段落的终点。
    match = re.search(rf"(?:^|[\s\n，,。；;])(?:{labels})\s*[：:]", text)
    if not match:
        return ""
    start = match.end()
    stops = "|".join(re.escape(label) for label in sorted(PHASE2_SECTION_STOP_LABELS, key=len, reverse=True))
    stop_match = re.search(rf"(?:^|[\s\n，,。；;])(?:{stops})\s*[：:]", text[start:])
    end = start + stop_match.start() if stop_match else len(text)
    return text[start:end].strip(" ，,。；;\n\t")


def phase2_extract_raw_fields(record: pd.Series) -> dict[str, str]:
    """优先按正文标签提取原始字段，正文缺少标签时回退到表格结构化列。"""
    body = clean_body_text(record.get("正文"))
    result = dict.fromkeys(PHASE2_OUTPUT_FIELDS, "")
    for field, aliases in PHASE2_SOURCE_FIELDS.items():
        result[field] = phase2_extract_section(body, aliases)
        # 正文未匹配或段落为空时，按别名顺序取第一个非空列；若都缺失则保留空串。
        if not result[field]:
            result[field] = next(
                (clean_cell(record.get(alias)) for alias in aliases if clean_cell(record.get(alias))),
                "",
            )
    result["admin_face_describe"] = clean_cell(record.get("体格检查"))
    result["admin_report_describe"] = clean_cell(record.get("辅助检查"))
    # 现病史优先使用正文中的检查段落，独立字段仍只取原表对应列。
    physical_exam = phase2_extract_section(body, ("体格检查",)) or result["admin_face_describe"]
    auxiliary_exam = phase2_extract_section(body, ("辅助检查",)) or result["admin_report_describe"]
    result["new_medical_history"] = history_with_exams(result["new_medical_history"], physical_exam, auxiliary_exam)

    return result


def phase2_history_is_positive(value: Any) -> bool:
    """判断病史内容是否为肯定信息，处理常见的未记录/否定占位值。"""
    text = re.sub(r"\s+", "", clean_cell(value)).strip("：:")
    if not text:
        return False
    negative_prefixes = (
        "无",
        "没有",
        "暂无",
        "未见",
        "未发现",
        "未记录",
        "未询问",
        "未说明",
        "否认",
        "不详",
        "未知",
    )
    # 按分句判断，避免“否认高血压，但曾有手术史”因开头是否定词而被整体判否。
    clauses = re.split(r"[\r\n,，;；。]+", text)
    return any(
        clause and (not clause.startswith(negative_prefixes) or re.search(r"但|不过|曾有|现有|另有", clause))
        for clause in clauses
    )


def phase2_child_history_flag(value: Any) -> str:
    """仅在清洗后的孕产/生育信息明确时生成已育状态。"""
    text = re.sub(r"\s+", "", clean_cell(value))
    if not text:
        return ""
    # 先排除“无子女”等否定说法，再匹配“子女”等肯定关键词；未提及不等于未育。
    if re.search(r"未育|未生育|无子女|无生育史", text):
        return "否"
    if re.search(r"已育|育有|生育\d|孕\d+产|产\d+|一男|一女|儿女|子女", text):
        return "是"
    return ""


def phase2_format_datetime(value: Any) -> str:
    """将 Excel 日期时间格式化为 JSONL 使用的时间字符串。"""
    return datetime_text(value)


def phase2_format_patient_id(value: Any) -> int | None:
    """将病人ID转成数据库使用的整数，空值或非整数返回 None。"""
    text = normalize_id(value)
    if not text:
        return None
    try:
        number = float(text)
    except ValueError:
        return None
    return int(number) if number.is_integer() else None


def phase2_original_drug_num(row: pd.Series) -> str:
    """按数量/剂数计算每剂药量；缺字段时保留现有数量或剂数。"""
    quantity = to_number(row.get("数量"))
    dose_count = to_number(row.get("剂数"))
    if quantity is not None and dose_count is not None and dose_count > 0:
        return format_number(quantity / dose_count)
    if quantity is not None:
        return format_number(quantity)
    if dose_count is not None:
        return format_number(dose_count)
    return ""


def phase2_drug_dose(row: pd.Series) -> tuple[str, str]:
    """总院中药按规格克数 × 数量 ÷ 剂数换算；依据不足时保留原计价单位，按常规规则计算单量。"""
    unit = clean_cell(row.get("计价单位"))
    if clean_cell(row.get("费用类别")) == "中药费" and unit.lower() not in {"", "g", "克"}:
        count = to_number(row.get("剂数"))
        # 例如规格 2g/袋、数量 14 袋、共 7 剂，输出每剂 4g。已经用克计价时不再乘规格。
        total = herbal_dose_grams(clean_cell(row.get("规格")), normalize_number(row.get("数量")))
        if total is not None and count and count > 0 and count != float("inf"):
            return format_number(float(total) / count), "g"
    return phase2_original_drug_num(row), unit


def phase2_format_drug_num(row: pd.Series) -> str:
    return phase2_drug_dose(row)[0]


def phase2_frequency_count(value: Any) -> str:
    """从处方频次中抽取每日次数，供 use_limit 使用。"""
    text = clean_cell(value)
    match = re.search(r"(?:每日|每天|一日|1日)?\s*([0-9]+|[一二两三四五六七八九十]+)\s*次", text)
    if match:
        count = match.group(1)
        if count.isdigit():
            return count
        chinese_numbers = {
            "一": 1,
            "二": 2,
            "两": 2,
            "三": 3,
            "四": 4,
            "五": 5,
            "六": 6,
            "七": 7,
            "八": 8,
            "九": 9,
            "十": 10,
        }
        return str(chinese_numbers.get(count, ""))
    if "每天一剂" in text or "每天一付" in text or "每日一剂" in text:
        return "1"
    if "一次性" in text or text == "立即":
        return "1"
    return ""


def phase2_build_usage_fields(rows: list[pd.Series]) -> tuple[str, str]:
    """按处方明细中的剂数和频次生成用量说明及 use_limit。"""
    # 每味药的收费行可能重复填写整张处方的剂数和频次。两项各取首个非空值，不逐行求和。
    dose_count = next((clean_cell(row.get("剂数")) for row in rows if clean_cell(row.get("剂数"))), "")
    frequency = next((clean_cell(row.get("频次")) for row in rows if clean_cell(row.get("频次"))), "")
    parts = []
    if dose_count:
        parts.append(f"共{normalize_number(dose_count)}剂")
    if frequency:
        parts.append(frequency)
    usage_desc = "，".join(parts)
    # 例如“共7剂，每日2次”对应 7_2；只在能识别频次时追加次数，不推断默认频次。
    use_limit_parts = [normalize_number(dose_count)] if dose_count else []
    frequency_count = phase2_frequency_count(frequency)
    if frequency_count:
        use_limit_parts.append(frequency_count)
    return usage_desc, "_".join(use_limit_parts)


def phase2_prescription_type(rows: list[pd.Series]) -> str:
    """把收费类别映射为既有数据集使用的药品加工类型。"""
    categories = [clean_cell(row.get("费用类别")) for row in rows]
    categories = [category for category in categories if category]
    if not categories:
        return ""
    # 组方时已按费用类别分开；中药组中出现颗粒剂型就标为颗粒。
    category = Counter(categories).most_common(1)[0][0]
    if category == "中药费":
        dosage_forms = {clean_cell(row.get("剂型")) for row in rows if clean_cell(row.get("剂型"))}
        return "颗粒" if any("颗粒" in dosage for dosage in dosage_forms) else "饮片"
    return {"中成药费": "中成药", "西药费": "西药"}.get(category, category)


class PrescriptionGroupingError(ValueError):
    """有效收费明细无法可靠组方，整份病历需要人工复核。"""


def _phase2_fee_groups(rows: pd.DataFrame):
    """同号同日按费用类别拆方，固定类别顺序，避免 Excel 行序变化导致重新编号。"""
    # 同一就诊 ID 可能供多份病历共用，只在副本上补分组日期，不改原始结算时间。
    frame = rows.copy()
    frame["_rx_group_id"] = frame["处方号"].map(clean_cell)
    frame["费用类别"] = frame["费用类别"].map(clean_cell)
    # 先检查整组，避免部分明细缺号时输出残缺处方或把每味药当成一张方。
    if frame["_rx_group_id"].isin(["", "null", "NULL"]).any():
        raise PrescriptionGroupingError("处方号为空")

    # 同号只有一个已知结算日时可补齐分组键；全部缺日期时按处方号合并。
    # 同号跨多日且部分明细缺日期，不能猜测应归入哪一天。
    if frame["_settlement_date"].isna().any():
        for _, group in frame.groupby("_rx_group_id", sort=False):
            if not group["_settlement_date"].isna().any():
                continue
            dates = group["_settlement_date"].dropna().unique()
            if len(dates) > 1:
                raise PrescriptionGroupingError("结算日期归属不明")
            if len(dates) == 1:
                frame.loc[group.index, "_settlement_date"] = dates[0]
    # dropna=False 保留整组无日期的处方；sort=False 使不同处方按首次出现顺序输出。
    # 不同处方号即使药味完全相同，也在此阶段分别保留。
    sequence = Counter()
    for (rx_group_id, _settlement_date), group in frame.groupby(
        ["_rx_group_id", "_settlement_date"], sort=False, dropna=False
    ):
        if group["费用类别"].nunique() == 1:
            yield group, None
            continue
        for category in PHASE2_MEDICAL_CATEGORIES:
            subset = group[group["费用类别"].eq(category)]
            if not subset.empty:
                sequence[rx_group_id] += 1
                yield subset, f"{rx_group_id}_{sequence[rx_group_id]}"


def _phase2_prescriptions_with_rows(rows: pd.DataFrame):
    """保留每张方对应的原始明细，供后续独立核对用法和煎法。"""
    if rows.empty:
        return []
    prescriptions = []
    unsplit = []
    for group, split_id in _phase2_fee_groups(rows):
        prescription_rows = [row for _, row in group.iterrows()]
        drugs = []
        # 每行对应一条药品明细，保留同名药的重复行及原始次序，不按药名覆盖或求和。
        for row in prescription_rows:
            name = clean_cell(row.get("医院项目名称"))
            if name:
                amount, unit = phase2_drug_dose(row)
                drugs.append(OrderedDict(drug_name=name, drug_num=amount, unit=unit, decoction_name=""))
        if not drugs:
            continue
        prescription_order_id = clean_cell(prescription_rows[0].get("处方号"))
        usage_desc, use_limit = phase2_build_usage_fields(prescription_rows)
        usage_type, decocting_method = prescription_usage_methods(prescription_rows)
        # 同一医嘱可能重复出现在各药品行，去重时保留首次出现顺序。
        advice_values = list(
            OrderedDict.fromkeys(
                clean_cell(row.get("医嘱备注")) for row in prescription_rows if clean_cell(row.get("医嘱备注"))
            )
        )
        prescription = OrderedDict(
            id=None,
            prescription_order_id=prescription_order_id,
            order_sn=prescription_order_id,
            usage_type=usage_type,
            decocting_method=decocting_method,
            drug_process_name=phase2_prescription_type(prescription_rows),
            use_limit=use_limit,
            doctor_advice="；".join(advice_values),
            usage_desc=usage_desc,
            drugs=drugs,
        )
        # 公共编号函数会把非纯数字转为本地序号，子处方号不再参与整数编号。
        flatten_prescription(prescription)
        if split_id is None:
            unsplit.append(prescription)
        else:
            prescription["prescription_order_id"] = split_id
        prescriptions.append((prescription, prescription_rows))
    assign_prescription_order_ids(unsplit)
    return prescriptions


def phase2_build_prescriptions(rows: pd.DataFrame) -> list[OrderedDict[str, Any]]:
    """按处方号、结算日、费用类别组方，order_sn 始终保留原处方号。"""
    return [p for p, _ in _phase2_prescriptions_with_rows(rows)]


def build_phase2_output_record(
    record: pd.Series,
    prescription_rows: pd.DataFrame,
    doctor_name: str,
) -> OrderedDict[str, Any]:
    """构造一条符合 medical_records_ai.jsonl 格式的二期总院病历。"""
    order_sn = normalize_id(record.get("病历ID"))
    print(f"处理中 order_sn={order_sn}")
    prescriptions = phase2_build_prescriptions(prescription_rows)
    raw_clinical = phase2_extract_raw_fields(record)
    # see_doc_time 存病历书写时间；创建和开始时间先取就诊时间，缺失时才回退到书写时间。
    # 结束时间取本次就诊最晚的有效结算时间，全部无法解析时留空。
    visit_time = phase2_format_datetime(record.get("病历书写时间"))
    encounter_time = phase2_format_datetime(record.get("就诊时间")) or visit_time
    stop_time = ""
    if not prescription_rows.empty:
        settlement_times = pd.to_datetime(prescription_rows["结算时间"], errors="coerce").dropna()
        if not settlement_times.empty:
            stop_time = settlement_times.max().strftime("%Y-%m-%d %H:%M:%S")

    old_history = raw_clinical.get("old_medical_history", "")
    allergy_history = raw_clinical.get("allergic_history", "")
    family_history = raw_clinical.get("family_history", "")
    personal_history = raw_clinical.get("personal_history", "")
    special_history = raw_clinical.get("special_history", "")
    marriage_history = raw_clinical.get("marriage_history", "")
    birth_detail = raw_clinical.get("birth_detail", "")
    # 表内就诊医师优先于文件名对应的医生；姓名不在映射表时 doctor_id 为 None。
    doctor_name = clean_cell(record.get("就诊医师")) or doctor_name
    doctor_id = DOCTOR_ID_BY_NAME.get(doctor_name)

    output = OrderedDict(
        order_sn=order_sn,
        inquiry_method="门诊",
        is_first=extract_visit_type(record),
        created_at=encounter_time,
        start_time=encounter_time,
        stop_time=stop_time,
        user_info_id=None,
        patient_id=phase2_format_patient_id(record.get("病人ID")),
        patient_name=clean_cell(record.get("患者姓名")),
        patient_sex=clean_cell(record.get("患者性别")),
        patient_age=clean_cell(record.get("挂号年龄")),
        patient_idcard=clean_cell(record.get("身份证号")),
        patient_mobile=clean_cell(record.get("移动电话")),
        patient_height=to_number(record.get("身高")),
        patient_weight=to_number(record.get("体重")),
        patient_appeal=raw_clinical.get("patient_appeal", ""),
        doc_ass_stu_appeal=raw_clinical.get("patient_appeal", ""),
        new_medical_history=raw_clinical.get("new_medical_history", ""),
        is_old_medical_history="是" if phase2_history_is_positive(old_history) else "否",
        old_medical_history=old_history,
        is_allergic_history="是" if phase2_history_is_positive(allergy_history) else "否",
        allergic_history=allergy_history,
        is_personal_history="是" if phase2_history_is_positive(personal_history) else "否",
        personal_history=personal_history,
        is_special="是" if special_history else "否",
        special_history=special_history,
        is_child_history=phase2_child_history_flag(birth_detail),
        birth_detail=birth_detail,
        is_marriage_history=marriage_history,
        is_family_history="是" if phase2_history_is_positive(family_history) else "否",
        family_history=family_history,
        inspection_report_img=[],
        tongue_face_img=[],
        admin_report_img=[],
        admin_face_img=[],
        admin_report_describe=raw_clinical.get("admin_report_describe", ""),
        admin_face_describe=raw_clinical.get("admin_face_describe", ""),
        diagnosis_illness=raw_clinical.get("diagnosis_illness", ""),
        diagnosis_sickness=raw_clinical.get("diagnosis_sickness", ""),
        diagnosis_disease=raw_clinical.get("diagnosis_disease", ""),
        disposition=clean_cell(record.get("治疗方案")),
        see_doc_time=visit_time,
        doctor_id=doctor_id,
        doctor_name=doctor_name,
        ps=prescriptions,
        im_msg=[],
    )
    return output


def prescription_issue(reason: str, encounter: str, record: dict, rows: pd.DataFrame) -> dict:
    """保留病历和本次就诊的有效收费明细，便于复核缺号与正常明细混在一起的情况。"""
    return {
        "异常原因": reason,
        "就诊ID": encounter,
        "doctor_name": record.get("doctor_name", ""),
        "patient_id": record.get("patient_id", ""),
        "order_sn": record.get("order_sn", ""),
        "record": record,
        "收费明细": [
            {k: clean_cell(v) for k, v in row.items() if not k.startswith("_")} for row in rows.to_dict("records")
        ],
    }


def write_prescription_issues(issues: list[dict], directory: Path) -> None:
    """按异常原因分别写出，每条病历只记录一次。"""
    for reason in sorted({issue["异常原因"] for issue in issues}):
        records = [issue for issue in issues if issue["异常原因"] == reason]
        path = directory / f"{reason}.jsonl"
        write_jsonl_output(records, path)
        print(f"[跳过] {reason}：{len(records)} 条病历 -> {path}")


# 正文可包含多次就诊的分段，不能把“上次就诊时间”当作新段落。
VISIT_HEADER = re.compile(r"(?:上\s*次\s*)?就诊时间\s*[:：]?\s*")
VISIT_DATE = re.compile(r"\d{4}[-/年.]\d{1,2}[-/月.]\d{1,2}日?(?:[ T]+\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?)?")


def visit_time(value):
    text = clean_cell(value).replace("年", "-").replace("月", "-").replace("日", "")
    return pd.to_datetime(text, errors="coerce") if text else pd.NaT


def body_visit(record):
    """返回正文候选时间。多段时只接受唯一同时写有主诉和现病史的段落。"""
    body = clean_body_text(record.get("正文"))
    headers = [m for m in VISIT_HEADER.finditer(body) if not m[0].startswith("上")]
    if not headers:
        return pd.NaT
    candidates = []
    for i, header in enumerate(headers):
        end = headers[i + 1].start() if i + 1 < len(headers) else len(body)
        section = body[header.end() : end]
        date = VISIT_DATE.match(section)
        if len(headers) > 1:
            # 逐段取值，不从表格列或其他段落补值，避免把两次就诊拼成一个。
            if not all(
                phase2_extract_section(section, PHASE2_SOURCE_FIELDS[k])
                for k in ("patient_appeal", "new_medical_history")
            ):
                continue
        candidates.append(visit_time(date[0]) if date else pd.NaT)
    if len(headers) > 1 and (len(candidates) != 1 or pd.isna(candidates[0])):
        raise PrescriptionGroupingError("正文多就诊时间")
    return candidates[0]


def visit_keys(records):
    """整表先排除双空，再按就诊时间消歧。limit 不得将同日多病历截成唯一病历。"""
    keys, errors, times = {}, {}, {}
    identities = defaultdict(set)
    for i, row in records.iterrows():
        encounter, patient = row["_join_id"], row["_patient"]
        identities[encounter, normalize_id(row.get("门诊号")), clean_cell(row.get("患者姓名"))].add(patient)
        if not all((encounter, patient, normalize_id(row.get("病历ID")))):
            errors[i] = "病历标识缺失"
            continue
        try:
            body_time = body_visit(row)
        except PrescriptionGroupingError as exc:
            errors[i] = str(exc)
            continue
        fields = phase2_extract_raw_fields(row)
        if not fields["patient_appeal"] and not fields["new_medical_history"]:
            errors[i] = "主诉现病史双空"
            continue
        stamp = visit_time(row.get("就诊时间"))
        if pd.isna(stamp):
            stamp = body_time
        if pd.isna(stamp):
            errors[i] = "就诊日期缺失"
            continue
        times[i] = ((encounter, patient, stamp), body_time)

    repeated = Counter(key for key, _ in times.values())
    incomplete = {key for key, body_time in times.values() if pd.isna(body_time)}
    for i, (key, body_time) in times.items():
        encounter, patient, stamp = key
        # 仅在表列时间重复时使用正文时间。结算只能按日匹配，同日不按最近时刻猜归属。
        if repeated[key] > 1:
            if key in incomplete:
                errors[i] = "处方归属不明确"
                continue
            stamp = body_time
        keys[i] = encounter, patient, stamp.date()
    owners = Counter(keys.values())
    for i, key in keys.items():
        if owners[key] > 1:
            errors[i] = "处方归属不明确"
    return keys, errors, identities


def matching_charges(row, key, rows, identities):
    """从同就诊 ID 的有效明细中，确定唯一患者及同日结算的整组处方。"""
    encounter, patient, day = key
    if rows.empty:
        raise PrescriptionGroupingError("无有效收费明细")
    id_column = next((c for c in ("病人ID", "患者ID", "patient_id") if c in rows), None)
    if id_column:
        ids = rows[id_column].map(normalize_id)
        if ids.eq("").any():
            raise PrescriptionGroupingError("收费患者ID缺失")
        rows = rows[ids.eq(patient)]
    else:
        # 实际总院收费表不含病人ID；只能由两表共有的门诊号和姓名唯一反查，不能仅凭就诊ID。
        outpatient = normalize_id(row.get("门诊号"))
        name = clean_cell(row.get("患者姓名"))
        if (
            not outpatient
            or not name
            or not {"门诊号", "患者姓名"} <= set(rows)
            or identities[encounter, outpatient, name] != {patient}
        ):
            raise PrescriptionGroupingError("患者身份无法确认")
        if not (rows["门诊号"].map(normalize_id).eq(outpatient) & rows["患者姓名"].map(clean_cell).eq(name)).all():
            raise PrescriptionGroupingError("患者身份不一致")
    if rows.empty:
        raise PrescriptionGroupingError("患者ID不一致")
    for field in ("身份证号", "患者姓名"):
        value = clean_cell(row.get(field))
        if value and field in rows and set(rows[field].map(clean_cell)) - {"", value}:
            raise PrescriptionGroupingError("患者身份不一致")
    if rows["_settlement_date"].isna().any():
        raise PrescriptionGroupingError("结算日期归属不明")
    matched = rows[rows["_settlement_date"].eq(day)]
    if matched.empty:
        raise PrescriptionGroupingError("就诊日与结算日不一致")
    return matched


def clean_visit_ps(rows, doctor_id, order):
    """先用原药名和规格计算每剂用量，再映射药名、剂型，最后合并同方剂数。"""
    from medical.data_utils.clear_tool import map_offline_drug_names
    from medical.data_utils.snapshot_records.snapshot_prescriptions import normalize_ps
    from medical.data_utils.snapshot_records.snapshot_usage import charge_instructions, merge_instructions
    from medical.data_utils.update_labeled_prescription_ps import process_zongyuan_duplicate_prescriptions

    numbers = rows["处方号"].map(clean_cell)
    if numbers.str.lower().isin(["", "null"]).any():
        raise PrescriptionGroupingError("处方号为空")
    if pd.to_numeric(rows["数量"], errors="coerce").fillna(0).le(0).any():
        raise PrescriptionGroupingError("收费数量异常")
    misses = set()

    def mapper(ps):
        # 使用总院原始规格换算，不读取西区的颗粒单量。未匹配项只写本次复核报告。
        map_offline_drug_names(ps, doctor_id, order_sn=order, enable_online_mapping=True, unmatched_names=misses)

    try:
        prescriptions = _phase2_prescriptions_with_rows(rows)
    except PrescriptionGroupingError:
        raise
    except ValueError as exc:
        raise PrescriptionGroupingError("组方异常") from exc
    if not prescriptions:
        raise PrescriptionGroupingError("无有效处方")
    # 逐张规范化，避免先触发快照流程自己的整方合并。
    cleaned = []
    for p, source in prescriptions:
        instructions = ("", "")
        for row in source:
            pair = charge_instructions(clean_cell(row.get("用法")), clean_cell(row.get("煎法")), False)
            instructions = merge_instructions(instructions, pair)
        if instructions is None:
            raise PrescriptionGroupingError("用法或煎法冲突")
        usage = {p["order_sn"]: instructions}
        try:
            clean = normalize_ps([p], usage, map_drugs=mapper)[0]
        except ValueError as exc:
            if str(exc) != "usage_conflict":
                raise
            raise PrescriptionGroupingError("用法或煎法冲突") from exc
        cleaned.append(clean)
    return process_zongyuan_duplicate_prescriptions(cleaned, order_sn=order, merge=True), sorted(misses)


def plan_prescriptions(records, charges, doctor, targets, batchsize, issues):
    """按患者和病历 ID 定位本地记录；先在完整源表上消歧，再并行处理可归属的处方。"""
    records = records.copy().reset_index(drop=True)
    records["_join_id"] = records["就诊ID"].map(normalize_id)
    records["_patient"] = records["病人ID"].map(normalize_id)
    keys, errors, identities = visit_keys(records)
    source = defaultdict(list)
    for i, row in records.iterrows():
        source[row["_patient"], normalize_id(row["病历ID"])].append(i)
    groups = charges.groupby("_join_id", sort=False)
    pending = []
    for key, record in targets.items():
        indices = source[key]
        if len(indices) != 1:
            issues.append(prescription_issue("源病历缺失或重复", "", record, pd.DataFrame()))
            continue
        i = indices[0]
        row = records.iloc[i]
        encounter = row["_join_id"]
        rows = groups.get_group(encounter) if encounter in groups.indices else charges.iloc[:0]
        raw = {k: clean_cell(v) for k, v in row.items() if not k.startswith("_")}
        raw.update(doctor_name=doctor, patient_id=key[0], order_sn=key[1])
        try:
            if i in errors:
                raise PrescriptionGroupingError(errors[i])
            if clean_cell(row.get("就诊医师")) not in ("", doctor):
                raise PrescriptionGroupingError("医生不一致")
            rows = matching_charges(row, keys[i], rows, identities)
        except PrescriptionGroupingError as exc:
            issues.append(prescription_issue(str(exc), encounter, raw, rows))
            continue
        pending.append((key, raw, encounter, rows, record.get("doctor_id") or DOCTOR_ID_BY_NAME.get(doctor)))

    result = {}
    with ThreadPoolExecutor(max_workers=batchsize) as pool:
        for start in range(0, len(pending), batchsize):
            batch = pending[start : start + batchsize]
            jobs = [pool.submit(clean_visit_ps, rows, doctor_id, key[1]) for key, _, _, rows, doctor_id in batch]
            for job, (key, raw, encounter, rows, _) in zip(jobs, batch, strict=True):
                try:
                    result[key] = job.result()
                except PrescriptionGroupingError as exc:
                    issues.append(prescription_issue(str(exc), encounter, raw, rows))
    return result


def write_jsonl_output(records: list[dict[str, Any]], output_path: Path) -> None:
    """原子写出 JSONL 文件。"""
    if output_path.suffix.lower() != ".jsonl":
        output_path = output_path.with_suffix(".jsonl")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=output_path.parent,
            prefix=f".{output_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
            for record in records:
                temp_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            temp_file.flush()
            os.fsync(temp_file.fileno())
        os.replace(temp_path, output_path)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def prepare_phase2_prescription_data(prescription_df: pd.DataFrame) -> pd.DataFrame:
    """准备二期收费明细：统一就诊 ID、提取结算日，并排除标为退费或不属于目标药品的行。"""
    prescription_df = prescription_df.copy()
    prescription_df["_join_id"] = prescription_df["就诊ID"].map(normalize_id)
    prescription_df["_settlement_date"] = normalize_date_series(prescription_df["结算时间"])
    # 这里不按处方号或结算日过滤。缺号、缺日期须结合整组判断，不能提前丢掉单味药。
    return prescription_df[
        prescription_df["_join_id"].ne("")
        & ~prescription_df["退费标识"].map(clean_cell).isin({"是", "1", "退费"})
        & prescription_df["费用类别"].map(clean_cell).isin(PHASE2_MEDICAL_CATEGORIES)
        & prescription_df["医院项目名称"].map(clean_cell).ne("")
    ].copy()


def process_phase2_records(args: argparse.Namespace) -> Path:
    """按本地病历白名单预检收费表；正式执行只替换顶层 ps。"""
    from medical.data_utils.raw_data_clear.reprocess_xiqu_order_sn import (
        FilePlan,
        atomic_replace_many,
        replace_top_level_field,
    )

    if args.batchsize < 1 or args.limit < 0:
        raise ValueError("batchsize 必须为正数，limit 不能为负数")
    doctor, record_file, charge_file, path = resolve_phase2_paths(args)
    apply = getattr(args, "apply", False)
    if not path.is_file():
        raise FileNotFoundError(f"找不到已有病历文件，请用 --output 指定：{path}")
    original = path.read_bytes()
    lines = original.splitlines(keepends=True)
    selected = {}
    positions = {}
    duplicates = set()
    issues = []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        record = json.loads(line)
        if clean_cell(record.get("inquiry_method")) not in ("", "门诊"):
            continue
        key = normalize_id(record.get("patient_id")), normalize_id(record.get("order_sn"))
        expected_id = DOCTOR_ID_BY_NAME.get(doctor)
        if clean_cell(record.get("doctor_name")) not in ("", doctor) or (
            expected_id and normalize_id(record.get("doctor_id")) not in ("", str(expected_id))
        ):
            raise ValueError(f"{path}:{i + 1} 医生与目标不一致")
        if not all(key) or "ps" not in record:
            issues.append(prescription_issue("本地病历缺少标识或处方字段", "", record, pd.DataFrame()))
            continue
        if key in positions:
            duplicates.add(key)
        else:
            positions[key] = i
            if not args.limit or len(selected) < args.limit:
                selected[key] = record
    for key in duplicates & selected.keys():
        issues.append(prescription_issue("本地病历重复", "", selected.pop(key), pd.DataFrame()))

    print(f"[{doctor}] 本地目标 {len(selected)} 条，读取 {record_file.name} 和 {charge_file.name}", flush=True)
    records = read_phase2_excel_all_sheets(record_file)
    require_columns(records, PHASE2_RECORD_REQUIRED_COLUMNS, record_file)
    charges = read_phase2_excel_all_sheets(charge_file)
    require_columns(charges, PHASE2_PRESCRIPTION_REQUIRED_COLUMNS, charge_file)
    charges = prepare_phase2_prescription_data(charges)
    results = plan_prescriptions(records, charges, doctor, selected, args.batchsize, issues)
    changes, unmatched = [], []
    for key, (ps, misses) in results.items():
        record = selected[key]
        if misses:
            unmatched.append({"patient_id": key[0], "order_sn": key[1], "药名": misses})
        if record["ps"] == ps:
            continue
        i = positions[key]
        lines[i] = replace_top_level_field(lines[i].decode("utf-8"), "ps", ps).encode("utf-8")
        if json.loads(lines[i]) != {**record, "ps": ps}:
            raise RuntimeError(f"第 {i + 1} 行非 ps 字段发生变化")
        changes.append({"行号": i + 1, "patient_id": key[0], "order_sn": key[1], "原处方": record["ps"], "新处方": ps})

    review = REVIEW_DIR / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    review.mkdir(mode=0o700, parents=True)
    write_prescription_issues(issues, review)
    if changes:
        write_jsonl_output(changes, review / "处方变更.jsonl")
    if unmatched:
        write_jsonl_output(unmatched, review / "未匹配药品.jsonl")
    print(f"[{doctor}] 复核目录 {review}，处方变更 {len(changes)} 条，跳过 {len(issues)} 条")
    if apply and changes:
        plan = FilePlan(path, original, b"".join(lines), len(lines), len(changes))
        backup = review / f"{doctor}_总院处方重新关联前.jsonl.bak"
        with backup.open("xb") as file:
            file.write(original)
            file.flush()
            os.fsync(file.fileno())
        atomic_replace_many([plan])
        print(f"已更新 {path}，原文件备份：{backup}")
    elif not apply:
        print("预演完成，未修改病历文件")
    return path


def process_all_phase2_records(args: argparse.Namespace) -> list[Path]:
    """逐位处理二期总院目录中的所有医生，并分别写入医生目录。"""
    if args.record_file or args.prescription_file or args.output:
        raise ValueError(
            "--all-doctors 模式下不使用 --record-file、--prescription-file 或 --output，"
            "请用 --source-dir 和 --output-dir"
        )

    source_dir = Path(args.source_dir)
    doctor_files = discover_phase2_doctor_files(source_dir)
    print(f"发现 {len(doctor_files)} 位医生，将逐位清洗并写入 {args.output_dir}")

    outputs = []
    for index, (doctor_name, record_file, prescription_file) in enumerate(doctor_files, start=1):
        print(f"\n===== [{index}/{len(doctor_files)}] {doctor_name} =====")
        # 每位医生独立解析输出路径并写出；后续医生处理失败不会回滚已完成的文件。
        doctor_args = argparse.Namespace(**vars(args))
        doctor_args.doctorname = doctor_name
        doctor_args.record_file = record_file
        doctor_args.prescription_file = prescription_file
        doctor_args.output = None
        outputs.append(process_phase2_records(doctor_args))

    print(f"\n✅ 二期总院全部医生处理完成，共 {len(outputs)} 位")
    return outputs


def process_records(args: argparse.Namespace) -> Path | list[Path]:
    """按指定医生或全部医生处理二期总院数据。"""
    if args.all_doctors:
        return process_all_phase2_records(args)
    return process_phase2_records(args)


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="处理总院线下医生病历和收费明细为结构化合并表。")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--doctorname", "--doctoname", help="二期总院医生姓名，如刘根尚。")
    target.add_argument("--all-doctors", action="store_true", help="清洗 --source-dir 中所有医生的二期总院数据。")
    parser.add_argument("--record-file", type=Path, help="门诊病历表路径。")
    parser.add_argument("--prescription-file", type=Path, help="门诊收费/处方明细表路径。")
    parser.add_argument("--output", type=Path, help="单医生现有 medical_records_ai.jsonl 路径。")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="默认输出目录。")
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_PHASE2_DATA_DIR, help="二期总院 Excel 所在目录。")
    parser.add_argument(
        "--batchsize",
        "--batch-size",
        "--batch_size",
        dest="batchsize",
        type=int,
        default=1,
        help="每批并发处理的病历数，默认 1（顺序处理）。",
    )
    parser.add_argument("--limit", type=int, default=0, help="每位医生仅处理前 N 条病历，0 表示处理全部。")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="仅输出变更与异常清单（默认）")
    mode.add_argument("--apply", action="store_true", help="备份后仅更新已有病历的 ps")
    return parser.parse_args()


if __name__ == "__main__":
    process_records(parse_args())
