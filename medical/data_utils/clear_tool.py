import re
import unicodedata
from decimal import Decimal, InvalidOperation
from typing import Any
import cn2an
import json
import filecmp
from medical.schema.clear_record_basemodel import VisitItem, MergedVisits
from medical.utils.log import logger  # noqa: E402
import asyncio
import base64
from pathlib import Path
from medical.data_utils.structured_agent import StructuredAgent, TextExtractionAgent
import tempfile
import shutil
from PIL import Image
import subprocess
from medical.constants import COMPOUND_DRUGS, DOCTOR_ORGANIZATIONS
from medical.data_utils.prescription_output import flatten_prescription
import cv2
import numpy as np
from functools import lru_cache
from threading import Lock
import copy


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DRUG_MAPPING_PATH = PROJECT_ROOT / "medical/data/主药品_20261214.xlsx"
UNMATCHED_DRUG_NAMES_PATH = PROJECT_ROOT / "medical/data/unmatched_drug_names.txt"
_UNMATCHED_NAMES_LOCK = Lock()
HEALTH_PRODUCT_DRUGS = frozenset({"参一胶囊", "益肺清化膏", "芪珍胶囊", "灵芝孢子粉"})

PDF_SUFFIX = ".pdf"
STRING_FIELDS = (
    "order_sn",
    "inquiry_method",
    "is_first",
    "created_at",
    "start_time",
    "stop_time",
    "patient_name",
    "patient_sex",
    "patient_age",
    "patient_idcard",
    "patient_mobile",
    "patient_appeal",
    "doc_ass_stu_appeal",
    "new_medical_history",
    "is_old_medical_history",
    "old_medical_history",
    "is_allergic_history",
    "allergic_history",
    "is_personal_history",
    "personal_history",
    "is_special",
    "special_history",
    "is_child_history",
    "birth_detail",
    "is_marriage_history",
    "is_family_history",
    "family_history",
    "admin_report_describe",
    "admin_face_describe",
    "diagnosis_illness",
    "diagnosis_sickness",
    "diagnosis_disease",
    "disposition",
    "see_doc_time",
    "doctor_name",
)


LIST_FIELDS = (
    "inspection_report_img",
    "tongue_face_img",
    "admin_report_img",
    "admin_face_img",
    "ps",
    "im_msg",
)
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}
IMAGE_NAME = re.compile(r"^(\d+)(?:_mask)?$", re.IGNORECASE)

def normalize_drug_num(drug_num: str | int | float | None) -> str:
    """标准化药物剂量，返回字符串。

    支持阿拉伯数字、中文数字及“各”字前缀。
    无法识别的剂量保留原始内容，不进行推测。
    """
    if drug_num is None:
        return ""

    original_value = str(drug_num)

    # 字符标准化，处理全角字符及空白字符
    value = unicodedata.normalize("NFKC", original_value)
    value = re.sub(r"\s+", "", value)

    if not value:
        return ""

    # 处理各+数字的情况
    value = re.sub(r"^各", "", value)

    # 处理中文半数
    if value in ("半", "一半"):
        return "0.5"

    try:
        # 处理阿拉伯数字
        if re.fullmatch(r"(?:\d+(?:\.\d+)?|\.\d+)", value):
            num = Decimal(value)

        # 处理中文数字及中阿混合数字
        elif re.fullmatch(
            r"[零〇一二两三四五六七八九十百千万亿"
            r"壹贰叁肆伍陆柒捌玖拾佰仟点\d.]+",
            value,
        ):
            num = Decimal(str(cn2an.cn2an(value, "smart")))

        else:
            return original_value

        # 非法剂量保留原始内容
        if not num.is_finite() or num < 0:
            return original_value

        # 转换为字符串，去除小数末尾多余的 0
        result = format(num, "f")

        if "." in result:
            result = result.rstrip("0").rstrip(".")

        return result

    except (ValueError, TypeError, InvalidOperation, OverflowError):
        return original_value


_DOSE_PART = re.compile(
    r"(各?[零〇一二两三四五六七八九十百千万亿壹贰叁肆伍陆柒捌玖拾佰仟点\d.半]+)"
    r"(毫克|千克|克|公斤|毫升|升|枚|个|粒|片|丸|包|袋|支|瓶|滴|根|条|只|朵|对|付|剂|钱|两|kg|mg|ml|g|l|s)?",
    re.IGNORECASE,
)


def normalize_drug_dose(drug_num: Any, unit_name: Any) -> tuple[str, str]:
    """拆分剂量和单位；区间及同单位的双剂量取右侧，保留分数和混合单位原文。"""
    value = unicodedata.normalize("NFKC", "" if drug_num is None else str(drug_num))
    value = re.sub(r"\s+", "", value)
    default_unit = str(unit_name or "").strip()
    parts = re.split(r"[-–—~至/]", value, maxsplit=1)
    doses = []
    for part in parts:
        match = _DOSE_PART.fullmatch(part)
        if not match or not re.fullmatch(r"\d+(?:\.\d+)?", amount := normalize_drug_num(match[1])):
            return normalize_drug_num(drug_num), default_unit
        doses.append((amount, match[2] or ""))
    amount, unit = doses[-1]
    if len(doses) == 2:
        first_unit = doses[0][1]
        if ("/" in value and not (first_unit and unit)) or (
            first_unit and unit and first_unit.casefold() != unit.casefold()
        ):
            return str(drug_num), default_unit
        unit = unit or first_unit
    return amount, unit or default_unit


def clinical_text(value: Any) -> str:
    """Keep clinical details readable in fields that expect strings."""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        return "；".join(part for item in value if (part := clinical_text(item)))
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)
    return ""


def normalize_is_first(value: Any) -> str:
    """Return the supported Chinese visit labels, or an empty string if unknown."""
    text = clinical_text(value)
    return {"初诊": "初诊", "复诊": "复诊", "1": "初诊", "0": "复诊"}.get(text, "")


def build_record(
    item: dict[str, Any], patient_name: str, visit_order: int, doctor_id: int, doctor_name: str,
    *, order_prefix: str | None = None, seen_order_sns: dict[str, int] | None = None,
) -> dict[str, Any]:
    """
    Map one merged visit onto the raw medical_records_ai.jsonl schema."""
    record = dict.fromkeys(STRING_FIELDS, "")
    record.update({field: [] for field in LIST_FIELDS})
    patient_id = int(patient_name) if patient_name.isascii() and patient_name.isdigit() else 0
    record.update(
        {"user_info_id": None, "patient_id": patient_id, "patient_height": None, "patient_weight": None, "doctor_id": doctor_id}
    )
    visit_date = clinical_text(item.get("see_doc_time"))
    date_match = re.search(r"(\d{4})\D+(\d{1,2})\D+(\d{1,2})", visit_date)
    if date_match:
        date_key = f"{date_match.group(1)}-{int(date_match.group(2)):02d}-{int(date_match.group(3)):02d}"
    else:
        date_key = f"1999-01-01"
    order_sn = f"{order_prefix if order_prefix is not None else patient_name}_{date_key}"
    if seen_order_sns is not None:
        count = seen_order_sns.get(order_sn, 0) + 1
        seen_order_sns[order_sn] = count
        if count > 1:
            order_sn = f"{order_sn}_{count:03d}"
    record.update(
        {
            "order_sn": order_sn,
            "inquiry_method": "门诊",
            "created_at": visit_date,
            "start_time": visit_date,
            "stop_time": visit_date,
            "patient_name": patient_name,
            "doctor_name": doctor_name,
            "doctor_id": doctor_id
        }
    )
    for field in VisitItem.model_fields:
        if field == "ps":
            continue
        if field == "marriage_history":
            record["is_marriage_history"] = clinical_text(item.get(field))
        elif field == "is_first":
            record[field] = normalize_is_first(item.get(field))
        elif field == "patient_name":
            record[field] = clinical_text(item.get(field)) or patient_name
        elif field == "patient_age":
            age = item.get(field)
            text = str(age) if type(age) in (int, float) else clinical_text(age)
            match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(?:岁|y)?", unicodedata.normalize("NFKC", text), re.I)
            record[field] = match[1] if match else text
        else:
            record[field] = clinical_text(item.get(field))
    record["doc_ass_stu_appeal"] = record["patient_appeal"]
    record["ps"] = []
    for index, prescription in enumerate(item.get("ps") or [], start=1):
        if not isinstance(prescription, dict):
            raise ValueError(f"order_sn={order_sn} 第 {index} 张处方必须是对象")
        record["ps"].append(
            {
                "id": None,
                "prescription_order_id": f"{order_sn}_p{index:02d}",
                "order_sn": order_sn,
                **copy.deepcopy(prescription),
            }
        )
    record["is_old_medical_history"] = "是" if record["old_medical_history"] else ""
    for field in ("allergic", "personal", "family"):
        record[f"is_{field}_history"] = "是" if record[f"{field}_history"] else ""
    record["is_special"] = "是" if record["special_history"] else ""
    return postprocess_prescriptions(record)


async def call_model(agent: StructuredAgent[Any], content: Any, retries: int) -> dict[str, Any]:
    from langchain_core.messages import HumanMessage, SystemMessage

    def chunk_text(chunk: Any) -> str:
        value = chunk.content
        if isinstance(value, str):
            return value
        if isinstance(value, list):
            return "".join(
                block if isinstance(block, str) else str(block.get("text", ""))
                for block in value
                if isinstance(block, str) or (isinstance(block, dict) and block.get("type") in {"text", "output_text"})
            )
        return ""

    for attempt in range(retries + 1):
        try:
            messages = [SystemMessage(content=agent._json_system_prompt()), HumanMessage(content=content)]
            parts = []
            async for chunk in agent.runnable.astream(messages):
                parts.append(chunk_text(chunk))
            raw_text = "".join(parts).strip()
            if not raw_text:
                raise ValueError("合并 agent 的流式响应为空")
            fence = chr(96) * 3
            if raw_text.startswith(fence) and raw_text.endswith(fence):
                raw_text = re.sub(r"^" + fence + r"(?:json)?\s*|\s*" + fence + r"$", "", raw_text, flags=re.I).strip()
            parsed = json.loads(raw_text)
            if agent.schema is MergedVisits and isinstance(parsed, list):
                parsed = {"items": parsed}
            return agent.schema.model_validate(parsed).model_dump()
        except Exception as exc:
            if attempt == retries:
                logger.error(f"模型调用失败 agent={agent.name} attempts={attempt + 1}: {type(exc).__name__}: {exc}")
                raise
            logger.warning(
                f"模型调用重试 agent={agent.name} attempt={attempt + 1}/{retries + 1}: {type(exc).__name__}: {exc}"
            )
            await asyncio.sleep(min(2**attempt, 8))
    raise AssertionError("unreachable")


async def extract_image(agent: TextExtractionAgent, path: Path, retries: int) -> dict[str, Any]:
    sequence = int(IMAGE_NAME.fullmatch(path.stem).group(1))
    patient_dir = path.parent.parent if path.parent.name == "img" else path.parent
    source_pdf = next(
        (
            candidate
            for candidate in sorted(patient_dir.iterdir(), key=lambda item: item.name.casefold())
            if candidate.is_file() and candidate.suffix.lower() == ".pdf"
        ),
        None,
    )
    source_label = f"pdf={source_pdf.name}" if source_pdf else f"patient={path.parent.name}"
    # print(source_label)
    # if source_label != "pdf=18112026104115.pdf":
    #     return
    logger.info(f"开始解析图片 {source_label} sequence={sequence} image={path.name}")
    mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    content = [
        {"type": "text", "text": "逐字提取本图有效医学病史和处方，返回纯文本。"},
        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}},
    ]
    for attempt in range(retries + 1):
        try:
            result = await agent.ainvoke(content)
            break
        except Exception as exc:
            if attempt == retries:
                logger.error(f"单图解析失败 sequence={sequence} image={path.name}: {type(exc).__name__}: {exc}")
                raise
            logger.warning(f"单图解析重试 sequence={sequence} image={path.name} attempt={attempt + 1}: {exc}")
            await asyncio.sleep(min(2**attempt, 8))
    logger.info(f"单图解析结果 {source_label} sequence={sequence} image={path.name}\n{result}")
    return {"image": path.name, "sequence": sequence, "extraction": result}



def discover_pdf_paths(input_dir: Path, patient_root: Path) -> list[Path]:
    """Find top-level PDFs and PDFs already archived in same-name patient folders."""
    pdf_by_patient = {
        path.stem: path
        for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() == PDF_SUFFIX
    }
    if patient_root.is_dir():
        for patient_dir in patient_root.iterdir():
            if not patient_dir.is_dir():
                continue
            for path in patient_dir.iterdir():
                if path.is_file() and path.suffix.lower() == PDF_SUFFIX and path.stem == patient_dir.name:
                    pdf_by_patient.setdefault(patient_dir.name, path)
    return sorted(pdf_by_patient.values(), key=lambda path: path.name.casefold())

def is_blank_image(
    image: Image.Image,
    gray_threshold: int = 200,
    min_area: int = 8,
    blank_ratio: float = 0.01,
) -> bool:
    """Identify scanned pages with too few meaningful dark pixels."""
    gray = np.array(image.convert("L"))
    _, binary = cv2.threshold(gray, gray_threshold, 255, cv2.THRESH_BINARY_INV)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    valid_pixels = sum(
        int(stats[index, cv2.CC_STAT_AREA])
        for index in range(1, num_labels)
        if stats[index, cv2.CC_STAT_AREA] >= min_area
    )
    print(valid_pixels / gray.size,(valid_pixels / gray.size) < blank_ratio)
    return (valid_pixels / gray.size) < blank_ratio


def empty_rendered_page_reason(path: Path) -> str | None:
    """Return why a rendered PNG has no usable page content."""
    if path.stat().st_size == 0:
        return "图片文件为 0 字节"
    try:
        with Image.open(path) as image:
            if image.width == 0 or image.height == 0:
                return "图片尺寸为空"
            if is_blank_image(image):
                return "有效笔画像素占比低于空白阈值"
    except OSError as error:
        return f"图片无法解码：{type(error).__name__}"
    return None



def convert_pdfs_to_images(
    input_dir: Path,
    *,
    dpi: int,
    limit: int | None = None,
    pdf_paths: list[Path] | None = None,
    patient_root: Path | None = None,
    pdftoppm: str = "pdftoppm",
) -> dict[Path, list[Path]]:
    """Move each PDF into its patient folder and render pages under that folder's img/."""
    if pdf_paths is None:
        root = patient_root or input_dir
        pdf_paths = discover_pdf_paths(input_dir, root)
    if limit is not None:
        pdf_paths = pdf_paths[:limit]
    if not pdf_paths:
        raise ValueError(f"目录中没有 PDF 文件: {input_dir}")
    patient_root = patient_root or input_dir
    patient_root.mkdir(parents=True, exist_ok=True)
    images_by_pdf: dict[Path, list[Path]] = {}

    for pdf_path in pdf_paths:
        patient_dir = patient_root / pdf_path.stem
        patient_dir.mkdir(parents=True, exist_ok=True)
        patient_pdf = patient_dir / pdf_path.name
        if pdf_path.resolve() != patient_pdf.resolve():
            if patient_pdf.exists():
                if not filecmp.cmp(pdf_path, patient_pdf, shallow=False):
                    raise FileExistsError(f"同名患者文件夹中已有不同内容的 PDF，未覆盖: {patient_pdf}")
                pdf_path.unlink()
                logger.info(f"删除外层重复 PDF patient={patient_dir.name} pdf={pdf_path.name}")
            else:
                shutil.move(str(pdf_path), str(patient_pdf))
                logger.info(f"PDF 已移入患者文件夹 patient={patient_dir.name} pdf={patient_pdf.name}")
        pdf_path = patient_pdf

        image_dir = patient_dir / "img"
        image_dir.mkdir(parents=True, exist_ok=True)
        if any(image_dir.iterdir()):
            existing_images = sorted(
                (
                    path
                    for path in image_dir.iterdir()
                    if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES and path.stem.isdigit()
                ),
                key=lambda path: int(path.stem),
            )
            if not existing_images:
                raise ValueError(f"图片目录非空但没有序号图片，无法清洗: {image_dir}")
            images_by_pdf[pdf_path] = existing_images
            logger.info(
                f"复用已有图片 patient={patient_dir.name} images={len(existing_images)} image_dir={image_dir}"
            )
            continue

        if shutil.which(pdftoppm) is None:
            raise RuntimeError(f"找不到 PDF 转图工具 {pdftoppm!r}，请安装 Poppler 或通过 --pdftoppm 指定可执行文件")
        manifest: list[dict[str, Any]] = []
        with tempfile.TemporaryDirectory(prefix="piao_pdf_", dir=image_dir) as temporary_dir:
            prefix = Path(temporary_dir) / "page"
            result = subprocess.run(
                [pdftoppm, "-q", "-png", "-r", str(dpi), str(patient_pdf), str(prefix)],
                check=False,
                capture_output=True,
                text=True,
            )
            if result.returncode:
                detail = result.stderr.strip() or result.stdout.strip()
                raise RuntimeError(f"PDF 转图失败: {pdf_path.name}: {detail}")

            rendered_pages = sorted(
                Path(temporary_dir).glob("page-*.png"),
                key=lambda path: int(path.stem.rsplit("-", 1)[1]),
            )
            if not rendered_pages:
                raise RuntimeError(f"PDF 未生成页面图片: {pdf_path}")

            pdf_images: list[Path] = []
            skipped_pages = 0
            for page_number, page_path in enumerate(rendered_pages, start=1):
                skip_reason = empty_rendered_page_reason(page_path)
                if skip_reason:
                    skipped_pages += 1
                    logger.warning(
                        f"跳过 PDF 页面 patient={patient_dir.name} pdf={patient_pdf.name} "
                        f"page={page_number} reason={skip_reason}"
                    )
                    page_path.unlink()
                    continue
                image_path = image_dir / f"{page_number:06d}.png"
                page_path.replace(image_path)
                pdf_images.append(image_path)
                manifest.append(
                    {
                        "sequence": page_number,
                        "image": image_path.name,
                        "source_pdf": pdf_path.name,
                        "page": page_number,
                    }
                )
            if not pdf_images:
                raise RuntimeError(
                    f"PDF 没有可用页面图片: patient={patient_dir.name} pdf={patient_pdf.name} "
                    f"skipped_pages={skipped_pages}"
                )
            images_by_pdf[pdf_path] = pdf_images
        current_images = {path.name for path in images_by_pdf[pdf_path]}
        for old_image in image_dir.glob("*.png"):
            if old_image.stem.isdigit() and old_image.name not in current_images:
                old_image.unlink()
        manifest_path = image_dir / "manifest.json"
        temporary_manifest = image_dir / ".manifest.json.tmp"
        temporary_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary_manifest.replace(manifest_path)
        logger.info(
            f"PDF 转图完成 patient={patient_dir.name} pdf={patient_pdf} "
            f"pages={len(images_by_pdf[pdf_path])} skipped_pages={skipped_pages} image_dir={image_dir}"
        )

    image_count = sum(len(images) for images in images_by_pdf.values())
    logger.info(f"PDF 转图全部完成 pdfs={len(pdf_paths)} images={image_count} patient_root={patient_root}")
    return images_by_pdf


def read_existing_records(path: Path) -> list[dict[str, Any]]:
    """Read existing JSONL records so completed PDFs can be skipped or replaced."""
    if not path.is_file():
        return []
    records = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        record = json.loads(line)
        if not isinstance(record, dict):
            raise ValueError(f"JSONL 第 {line_number} 行不是对象: {path}")
        for prescription in record.get("ps") or []:
            flatten_prescription(prescription)
        records.append(record)
    return records


def without_ai_fields(record: dict[str, Any]) -> dict[str, Any]:
    """Remove generated AI fields from a medical record."""
    return {key: value for key, value in record.items() if not key.startswith("ai_")}


def write_records_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    """Atomically replace the output JSONL with records that contain no ai_* fields."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=".medical_records_", suffix=".jsonl", delete=False
    ) as stream:
        temporary = Path(stream.name)
        for record in records:
            stream.write(json.dumps(without_ai_fields(record), ensure_ascii=False) + "\n")
    temporary.replace(path)


def _text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def clean_doctor_advice(prescription: dict[str, Any]) -> None:
    """原地删除doctor_advice  None 内容，保留其他医嘱."""
    advice = prescription.get("doctor_advice")
    if isinstance(advice, str) and "None" in advice:
        prescription["doctor_advice"] = advice.replace("None", "").strip()


def normalize_special_drugs(prescription: dict[str, Any]) -> None:
    """统一保健品所属处方类型，并修正炒三仙各的药名."""
    for drug in prescription.get("drugs", []):
        name = _text(drug.get("drug_name"))
        if name in HEALTH_PRODUCT_DRUGS:
            prescription["drug_process_name"] = "保健品"
        elif name == "炒三仙各":
            drug["drug_name"] = "炒三仙"
        # TODO 不能解决其他各的名字问题



def expand_handwritten_drugs(prescription: dict[str, Any], *, order_sn: str = "") -> None:
    """原地展开已明确组成的手写药名，每味保留原剂量及其他药品字段."""
    drugs = []
    for drug in prescription.get("drugs", []):
        drug_name = _text(drug.get("drug_name"))
        names = COMPOUND_DRUGS.get(drug_name)
        if names:
            for name in names:
                expanded = copy.deepcopy(drug)
                expanded["drug_name"] = name
                drugs.append(expanded)
        else:
            if drug_name in {"三仙", "四仙"}:
                logger.warning(
                    "手写处方药名缺少炒/焦，保留原值，请核对: order_sn=%s, drug_name=%s", order_sn, drug_name
                )
            drugs.append(drug)
    prescription["drugs"] = drugs


@lru_cache(maxsize=8)
def _load_drug_name_mapping(path: Path) -> dict[str, str]:
    """读取并缓存主药品映射，主名优先，重名别名取表中首次出现的主名."""
    from openpyxl import load_workbook

    workbook = load_workbook(path, read_only=True, data_only=True)
    standard_names: set[str] = set()
    aliases: dict[str, str] = {}
    found_headers = False
    try:
        for sheet in workbook:
            rows = sheet.iter_rows(values_only=True)
            headers = [_text(value) for value in next(rows, ())]
            if "药品名称" not in headers or "药品别名" not in headers:
                continue
            found_headers = True
            name_index = headers.index("药品名称")
            alias_index = headers.index("药品别名")
            for row in rows:
                name = _text(row[name_index])
                if not name:
                    continue
                standard_names.add(name)
                for alias in re.split(r"[、,，;；\r\n|/]+", _text(row[alias_index])):
                    if alias := alias.strip():
                        aliases.setdefault(alias, name)
    finally:
        workbook.close()
    if not found_headers:
        raise ValueError(f"药品映射表 {path} 缺少药品名称/药品别名列")
    aliases.update({name: name for name in standard_names})
    return aliases


@lru_cache(maxsize=4)
def _drug_replacement_table(engine):
    """只缓存表结构，不缓存医生随时可能修改的药名映射."""
    from sqlalchemy import MetaData, Table

    return Table("mlops_drug_replace_name", MetaData(), autoload_with=engine)


def _doctor_drug_replacements(doctor_id: int, names: set[str]) -> dict[str, str]:
    """按医生和原药名查人工替换值，不在匹配阶段登记药名。"""
    from sqlalchemy import select

    from medical.data_utils.db_manager import db_manager

    table = _drug_replacement_table(db_manager.engine)
    columns = table.c
    lookup = select(columns.drug_name, columns.replace_name).where(columns.doctor_id == doctor_id)
    replacements = {}
    with db_manager.connection() as conn:
        for name, target in conn.execute(lookup.where(columns.drug_name.in_(names))):
            name, target = _text(name), _text(target)
            if target and replacements.setdefault(name, target) != target:
                raise ValueError(f"药名 {name} 的替换目标冲突 (doctor_id={doctor_id})")
    return replacements


def _register_unmatched_drugs(doctor_id: int, names: set[str]) -> None:
    """仅登记最终未命中且人工表中尚不存在的药名。"""
    from sqlalchemy import select

    from medical.data_utils.db_manager import db_manager

    organization_id, organization_name = DOCTOR_ORGANIZATIONS[doctor_id]
    table = _drug_replacement_table(db_manager.engine)
    columns = table.c
    with db_manager.connection(transactional=True) as conn:
        if conn.dialect.name == "sqlite":
            conn.exec_driver_sql("BEGIN IMMEDIATE")
        lookup = select(columns.drug_name).where(columns.doctor_id == doctor_id, columns.drug_name.in_(names))
        pending = names.difference(conn.execute(lookup).scalars())
        if pending:
            defaults = {
                "doctor_id": doctor_id,
                "organization_id": organization_id,
                "organization_name": organization_name,
                "replace_name": "",
                "created_by": "AI",
                "updated_by": "AI",
            }
            statement = table.insert()
            if conn.dialect.name in {"mysql", "mariadb"}:
                from sqlalchemy.dialects.mysql import insert

                # 机构、医生、药名的唯一索引兜底并发插入，保留已存在的人工替换值。
                statement = insert(table).on_duplicate_key_update(drug_name=columns.drug_name)
            conn.execute(statement, [dict(defaults, drug_name=name) for name in sorted(pending)])


def map_offline_drug_names(
    prescription: dict[str, Any],
    doctor_id: int | str | None,
    *,
    order_sn: str = "",
    mapping_path: Path = DEFAULT_DRUG_MAPPING_PATH,
    enable_online_mapping: bool = False,
    save_to_db: bool = False,
) -> None:
    """先按医生查人工替换，再按需用替换后或原药名匹配主药品 Excel。

    未匹配药名默认只登记到本地清单，save_to_db=True 时只登记到人工映射表。
    """
    if _text(prescription.get("drug_process_name")) not in {"饮片", "颗粒", "粉剂", "膏方"}:
        return
    items = prescription.get("prescription_items") or {}
    if isinstance(items, dict):
        drugs = items.get("drugs", items.get("drugList", prescription.get("drugs", [])))
    else:
        drugs = items
    if not drugs:
        return
    grouped = {}
    for drug in drugs:
        name = _text(drug.get("drug_name"))
        if name.endswith("配方颗粒"):
            base = re.split(r"[（(]", name.removesuffix("配方颗粒"), maxsplit=1)[0].strip()
            if base:
                name = drug["drug_name"] = base
        if name:
            grouped.setdefault(name, []).append(drug)

    doctor_key = _text(doctor_id)
    doctor = int(doctor_key) if doctor_key.isdecimal() else None
    manual = doctor in DOCTOR_ORGANIZATIONS
    replacements = _doctor_drug_replacements(doctor, set(grouped)) if manual and grouped else {}
    master = _load_drug_name_mapping(Path(mapping_path)) if enable_online_mapping else None

    unmatched = []
    for name, entries in grouped.items():
        standard = replacements.get(name, name)
        if master is not None:
            if standard in master:
                standard = master[standard]
            else:
                unmatched.append(standard)
        elif manual and name not in replacements:
            unmatched.append(name)
        if standard != name:
            for drug in entries:
                drug["drug_name"] = standard
    if save_to_db and manual and unmatched:
        _register_unmatched_drugs(doctor, set(unmatched))
    elif not save_to_db and unmatched:
        unmatched = [" ".join(name.splitlines()) for name in unmatched]
        path = UNMATCHED_DRUG_NAMES_PATH
        path.parent.mkdir(parents=True, exist_ok=True)
        with _UNMATCHED_NAMES_LOCK, path.open("a+", encoding="utf-8") as file:
            file.seek(0)
            content = file.read()
            # 同名药在不同医生处可能有不同替换规则，按医生分别去重。
            known = set()
            for line in content.splitlines():
                entry, _, recorded_doctor = line.rpartition(" doctor_id=")
                if recorded_doctor == (doctor_key or "-"):
                    known.add(entry.rsplit(" ", 1)[0])
            new_names = [name for name in dict.fromkeys(unmatched) if name not in known]
            if new_names:
                logger.info(f"未匹配药品{new_names}, doctor_id={doctor_id}")
                if content and not content.endswith("\n"):
                    file.write("\n")
                sn = _text(order_sn) or _text(prescription.get("order_sn")) or "-"
                file.writelines(f"{name} {sn} doctor_id={_text(doctor_id) or '-'}\n" for name in new_names)


def postprocess_prescriptions(record: dict[str, Any]) -> dict[str, Any]:
    """Clean advice and normalize prescription names, doses, units and classifications."""
    order_sn = str(record.get("order_sn") or "")
    for prescription_index, prescription in enumerate(record.get("ps") or [], start=1):
        if not isinstance(prescription, dict):
            raise ValueError(f"order_sn={order_sn} 第 {prescription_index} 张处方必须是对象")
        try:
            flatten_prescription(prescription)
        except ValueError as exc:
            raise ValueError(f"order_sn={order_sn} 第 {prescription_index} 张处方: {exc}") from exc
        clean_doctor_advice(prescription)
        normalize_special_drugs(prescription)
        for drug in prescription["drugs"]:
            drug["drug_num"], drug["unit"] = normalize_drug_dose(drug["drug_num"], drug["unit"])
        expand_handwritten_drugs(prescription, order_sn=order_sn)
        map_offline_drug_names(prescription, record.get("doctor_id"), order_sn=order_sn)
    return record
