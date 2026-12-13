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

import cv2
import numpy as np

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


def normalize_drug_dose(drug_num: Any, unit_name: Any) -> tuple[str, str]:
    """拆分剂量内的明确单位，并复用数字标准化逻辑。"""
    value = unicodedata.normalize("NFKC", "" if drug_num is None else str(drug_num))
    value = re.sub(r"\s+", "", value)
    match = re.fullmatch(
        r"(各?[零〇一二两三四五六七八九十百千万亿壹贰叁肆伍陆柒捌玖拾佰仟点\d.半]+)"
        r"(毫克|千克|克|公斤|毫升|升|枚|个|粒|片|丸|包|袋|支|瓶|滴|根|条|只|朵|对|付|剂|钱|两|kg|mg|ml|g|l)",
        value,
        flags=re.IGNORECASE,
    )
    if match:
        amount = normalize_drug_num(match.group(1))
        if re.fullmatch(r"\d+(?:\.\d+)?", amount):
            return amount, match.group(2)
    return normalize_drug_num(drug_num), str(unit_name or "").strip() or "g"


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


def build_record(item: dict[str, Any], patient_name: str, visit_order: int) -> dict[str, Any]:
    """Map one merged visit onto the raw medical_records_ai.jsonl schema."""
    record = dict.fromkeys(STRING_FIELDS, "")
    record.update({field: [] for field in LIST_FIELDS})
    patient_id = int(patient_name) if patient_name.isascii() and patient_name.isdigit() else 0
    record.update(
        {"user_info_id": None, "patient_id": patient_id, "patient_height": None, "patient_weight": None, "doctor_id": 0}
    )
    visit_date = clinical_text(item.get("see_doc_time"))
    date_match = re.search(r"(\d{4})\D+(\d{1,2})\D+(\d{1,2})", visit_date)
    if date_match:
        date_key = f"{date_match.group(1)}-{int(date_match.group(2)):02d}-{int(date_match.group(3)):02d}"
    else:
        date_key = f"1999-01-01"
    order_sn = f"{patient_name}_{date_key}"
    record.update(
        {
            "order_sn": order_sn,
            "inquiry_method": "门诊",
            "created_at": visit_date,
            "start_time": visit_date,
            "stop_time": visit_date,
            "patient_name": patient_name,
            "doctor_name": "张宗岐",
            "doctor_id": 168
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
        else:
            record[field] = clinical_text(item.get(field))
    record["doc_ass_stu_appeal"] = record["patient_appeal"]
    record["ps"] = [
        {"id": None, "prescription_order_id": f"{order_sn}_p{index:02d}", "order_sn": order_sn, **prescription}
        for index, prescription in enumerate(item.get("ps", []), 1)
    ]
    for prescription in record["ps"]:
        prescription_items = prescription.get("prescription_items") or {}
        for drug in prescription_items.get("drugs", []):
            amount, unit = normalize_drug_dose(drug.get("drug_num"), drug.get("unit_name"))
            drug["drug_num"] = amount
            drug["unit_name"] = unit
    record["is_old_medical_history"] = "是" if record["old_medical_history"] else ""
    for field in ("allergic", "personal", "family"):
        record[f"is_{field}_history"] = "是" if record[f"{field}_history"] else ""
    record["is_special"] = "是" if record["special_history"] else ""
    return record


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