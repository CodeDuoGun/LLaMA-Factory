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

"""Extract Zhang Zongqi records image by image, then merge visits by date."""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field
import unicodedata
from decimal import Decimal, InvalidOperation
from medical.data_utils.clear_tool import normalize_drug_num
import cn2an


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))

from medical.utils.log import logger  # noqa: E402


if TYPE_CHECKING:
    from medical.data_utils.structured_agent import StructuredAgent


DEFAULT_INPUT = PROJECT_ROOT / "medical/data/二期南区/doctor_168_张宗岐"
DEFAULT_OUTPUT = PROJECT_ROOT / "medical/processed_data/doctor_168_张宗岐"
PROMPT_PATH = PROJECT_ROOT / "medical/data_utils/prompts/zhangzongqi_recordimg_clean.txt"
MERGE_PROMPT_PATH = PROJECT_ROOT / "medical/data_utils/prompts/zhangzongqi_record_merge_clean.txt"
RECORD_RULES_PATH = PROJECT_ROOT / "medical/data_utils/prompts/record_clear.txt"
IMAGE_NAME = re.compile(r"^(\d+)(?:_mask)?$", re.IGNORECASE)
BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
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


class DrugItem(BaseModel):
    """One legible prescribed drug."""

    drug_name: str = ""
    drug_num: str = ""
    unit_name: str = ""


class PrescriptionItem(BaseModel):
    """One prescription for a visit."""

    usage_type: str = ""
    drug_process_name: str = ""
    use_limit: str = ""
    doctor_advice: str = ""
    usage_desc: str = ""
    prescription_items: dict[str, list[DrugItem]] = Field(default_factory=lambda: {"drugs": []})


class VisitItem(BaseModel):
    """Cleaned fields for exactly one encounter."""

    patient_name: str = ""
    patient_sex: str = ""
    is_first: str = Field(default="", description="仅填写初诊或复诊；无法判断时留空")
    see_doc_time: str = ""
    patient_age: str = ""
    patient_appeal: str = ""
    new_medical_history: str = ""
    old_medical_history: str = ""
    allergic_history: str = ""
    personal_history: str = ""
    special_history: str = ""
    birth_detail: str = ""
    marriage_history: str = ""
    family_history: str = ""
    admin_face_describe: str = ""
    admin_report_describe: str = ""
    diagnosis_illness: str = ""
    diagnosis_disease: str = ""
    diagnosis_sickness: str = ""
    ps: list[PrescriptionItem] = Field(default_factory=list)


class MergedVisits(BaseModel):
    """Visits merged from all images of one patient."""

    items: list[VisitItem]


def load_prompts(image_path: Path = PROMPT_PATH, merge_path: Path = MERGE_PROMPT_PATH) -> tuple[str, str]:
    image_prompt = image_path.read_text(encoding="utf-8").strip()
    merge_base = merge_path.read_text(encoding="utf-8").strip()
    if not image_prompt or not merge_base:
        raise ValueError(f"单图或合并提示词为空: {image_path}, {merge_path}")
    rules = RECORD_RULES_PATH.read_text(encoding="utf-8")
    clinical_rules = rules.split("【主诉清洗规则】", 1)[1].split("【三个诊断清洗规则】", 1)[0]
    history_rules = rules.split("【过敏史清洗过则】", 1)[1].split("【结构化输出】", 1)[0]
    merge_prompt = (
        merge_base + "\n\n以下是 record_clear.txt 中主诉、现病史及病史字段的详细规则；"
        "其诊断字段映射和原输出格式不适用于本任务：\n【主诉清洗规则】"
        + clinical_rules
        + "\n【过敏史清洗过则】"
        + history_rules
    )
    return image_prompt, merge_prompt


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
        date_key = f"undated-{visit_order:03d}"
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
    # 处理药态为饮片的unit_name为空的处方
    for idx, prescription in enumerate(record["ps"]):
        if prescription.get("drug_process_name") in ("饮片", "颗粒"):
            drugs = prescription.get("prescription_items", "").get("drugs",[])
            drugs = [{**item, "unit_name": item.get("unit_name") or "g"} for item in drugs]

        drugs = [{"drug_name": item.get("drug_name"), "drug_num": normalize_drug_num(item.get("drug_num")), "unit_name": item.get("unit_name") or "g"} for item in drugs]
    record["is_old_medical_history"] = "是" if record["old_medical_history"] else ""
    for field in ("allergic", "personal", "family"):
        record[f"is_{field}_history"] = "是" if record[f"{field}_history"] else ""
    record["is_special"] = "是" if record["special_history"] else ""
    return record


def record_belongs_to_pdf(record: dict[str, Any], pdf_path: Path) -> bool:
    """Identify records created from the folder named after a PDF."""
    patient_key = hashlib.sha256(pdf_path.stem.encode("utf-8")).hexdigest()[:12]
    order_sn = str(record.get("order_sn") or "")
    return order_sn.startswith((f"{pdf_path.stem}_", f"zhangzongqi_{patient_key}_"))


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


class TextExtractionAgent:
    """Read one image as plain clinical text."""

    def __init__(self, model: Any, prompt: str) -> None:
        self.model = model
        self.prompt = prompt
        self.name = "zhangzongqi_image_extractor"

    async def ainvoke(self, content: Any) -> str:
        from langchain_core.messages import HumanMessage, SystemMessage

        response = await self.model.ainvoke([SystemMessage(content=self.prompt), HumanMessage(content=content)])
        if not isinstance(response.content, str) or not response.content.strip():
            raise ValueError("单图模型未返回纯文本")
        return response.content.strip()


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


async def process_patient(
    image_agent: TextExtractionAgent,
    merge_agent: StructuredAgent[MergedVisits],
    patient_dir: Path,
    images: list[Path],
    output_dir: Path,
    semaphore: asyncio.Semaphore,
    retries: int,
) -> list[dict[str, Any]]:
    if not images:
        logger.warning(f"患者目录无可处理图片 patient={patient_dir.name}")
        return []
    logger.info(f"开始清洗患者 patient={patient_dir.name} images={len(images)}")

    async def limited_extract(path: Path) -> dict[str, Any]:
        async with semaphore:
            return await extract_image(image_agent, path, retries)

    extracted = await asyncio.gather(*(limited_extract(path) for path in images))
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{patient_dir.name}_images.json").write_text(
        json.dumps(extracted, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    logger.info(f"单图解析全部完成 patient={patient_dir.name} images={len(extracted)}，开始合并就诊窗口")
    async with semaphore:
        merged = await call_model(
            merge_agent,
            json.dumps({"patient_folder": patient_dir.name, "images": extracted}, ensure_ascii=False),
            retries,
        )
    if not isinstance(merged, dict) or not isinstance(merged.get("items"), list):
        raise ValueError(f"合并结果必须为包含 items 数组的 JSON 对象: {patient_dir.name}")
    if any(not isinstance(item, dict) for item in merged["items"]):
        raise ValueError(f"items 中存在非对象: {patient_dir.name}")
    records = [build_record(item, patient_dir.name, index) for index, item in enumerate(merged["items"], 1)]
    seen_order_sns: dict[str, int] = {}
    for record in records:
        base_order_sn = record["order_sn"]
        seen_order_sns[base_order_sn] = seen_order_sns.get(base_order_sn, 0) + 1
        if seen_order_sns[base_order_sn] > 1:
            order_sn = f"{base_order_sn}_{seen_order_sns[base_order_sn]:03d}"
            record["order_sn"] = order_sn
            for index, prescription in enumerate(record["ps"], 1):
                prescription["order_sn"] = order_sn
                prescription["prescription_order_id"] = f"{order_sn}_p{index:02d}"
    logger.info(f"患者清洗完成 patient={patient_dir.name} images={len(images)} visits={len(records)}")
    return records


def parse_args() -> argparse.Namespace:
    from dotenv import dotenv_values

    model_from_file = dotenv_values(PROJECT_ROOT / ".env").get("MEDICAL_AGENT_MODEL")
    default_model = model_from_file or os.getenv("MEDICAL_AGENT_MODEL", "")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--limit", type=int, help="最多选择排序后的前 N 个 PDF")
    parser.add_argument("--reclean", action="store_true", help="重新清洗已处理 PDF，并替换其旧病历")
    parser.add_argument("--pdftoppm", default="pdftoppm", help="Poppler 的 pdftoppm 可执行文件")
    parser.add_argument("--dpi", type=int, default=200, help="PDF 转图分辨率")
    parser.add_argument("--vision-model", default=default_model)
    parser.add_argument("--text-model", default=default_model)
    parser.add_argument("--base-url", default=os.getenv("DASHSCOPE_BASE_URL", BASE_URL))
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--retries", type=int, default=2)
    return parser.parse_args()


async def run(args: argparse.Namespace) -> int:
    from medical.data_utils.structured_agent import AgentModelConfig, StructuredAgent, model_json_schema
    from medical.data_utils.raw_data_clear.piao_clean import (
        convert_pdfs_to_images,
        discover_pdf_paths,
        read_existing_records,
        write_records_jsonl,
    )

    if args.concurrency < 1 or args.retries < 0 or args.timeout <= 0 or args.dpi < 1:
        raise ValueError("concurrency、timeout 和 dpi 必须为正数，retries 不能为负数")
    if args.limit is not None and args.limit < 1:
        raise ValueError("limit 必须为正整数")

    target = args.output_dir / "medical_records_ai.jsonl"
    existing_records = read_existing_records(target)
    pdf_paths = discover_pdf_paths(args.input_dir, args.input_dir)
    if args.limit is not None:
        pdf_paths = pdf_paths[: args.limit]
    if not pdf_paths:
        raise ValueError(f"目录中没有可处理的 PDF 文件: {args.input_dir}")
    if not args.reclean:
        selected = [
            pdf_path
            for pdf_path in pdf_paths
            if not any(record_belongs_to_pdf(record, pdf_path) for record in existing_records)
        ]
        skipped_count = len(pdf_paths) - len(selected)
        if skipped_count:
            logger.info(f"跳过已清洗 PDF count={skipped_count}，如需重跑请指定 --reclean")
        pdf_paths = selected
        if not pdf_paths:
            write_records_jsonl(target, existing_records)
            logger.info("所选 PDF 均已清洗，无需处理")
            return 0
    # print(pdf_paths)
    # import pdb
    # pdb.set_trace()
    # pdf_paths = [Path("/Users/tangxueduo/Projects/LLaMA-Factory/medical/data/二期南区/doctor_168_张宗岐/23112026164340/23112026164340.pdf")]
    if not args.vision_model or not args.text_model:
        raise ValueError("请在 .env 中设置 MEDICAL_AGENT_MODEL，或通过 --vision-model 和 --text-model 指定模型")
    key = os.getenv("DASHSCOPE_API_KEY")
    if not key:
        raise ValueError("请设置 DASHSCOPE_API_KEY")
    image_prompt, merge_prompt = load_prompts()
    images_by_pdf = convert_pdfs_to_images(
        args.input_dir, dpi=args.dpi, pdf_paths=pdf_paths, pdftoppm=args.pdftoppm
    )
    
    logger.info(
        f"开始张宗岐病历清洗 pdfs={len(images_by_pdf)} concurrency={args.concurrency} "
        f"vision_model={args.vision_model} text_model={args.text_model}"
    )

    def make_config(model: str, name: str, *, streaming: bool) -> AgentModelConfig:
        config = AgentModelConfig(
            model=model,
            api_key=key,
            base_url=args.base_url,
            temperature=0,
            thinking=False,
            timeout=args.timeout,
            max_retries=0,
            client_kwargs={"streaming": streaming},
        )
        logger.info(
            f"模型参数 agent={name} model={config.model} base_url={config.base_url} "
            f"temperature={config.temperature} thinking={config.thinking} streaming={streaming} "
            f"timeout={config.timeout} max_retries={config.max_retries} validation_retries=1"
        )
        return config

    image_config = make_config(args.vision_model, "zhangzongqi_image_extractor", streaming=False)
    merge_config = make_config(args.text_model, "zhangzongqi_visit_merger", streaming=True)
    image_agent = TextExtractionAgent(image_config.build(), image_prompt)
    logger.debug(f"合并结果 schema={model_json_schema(MergedVisits).get('title')}")
    merge_agent = StructuredAgent.from_config(
        merge_config,
        MergedVisits,
        system_prompt=merge_prompt,
        name="zhangzongqi_visit_merger",
        output_mode="json_object",
        validation_retries=1,
    )
    semaphore = asyncio.Semaphore(args.concurrency)
    pdf_paths = list(images_by_pdf)
    results = await asyncio.gather(
        *(
            process_patient(
                image_agent,
                merge_agent,
                pdf_path.parent,
                images_by_pdf[pdf_path],
                args.output_dir,
                semaphore,
                args.retries,
            )
            for pdf_path in pdf_paths
        ),
        return_exceptions=True,
    )
    failures = [(path.name, result) for path, result in zip(pdf_paths, results) if isinstance(result, Exception)]
    for name, error in failures:
        logger.error(f"PDF 清洗失败 pdf={name}: {type(error).__name__}: {error}")
    if failures:
        logger.error(f"本次清洗失败 pdfs={len(failures)}/{len(pdf_paths)}，未覆盖最终 JSONL")
        return 1

    preserved_records = [
        record
        for record in existing_records
        if not any(record_belongs_to_pdf(record, pdf_path) for pdf_path in pdf_paths)
    ]
    replaced_count = len(existing_records) - len(preserved_records)
    updated_records = preserved_records + [record for patient_records in results for record in patient_records]
    write_records_jsonl(target, updated_records)
    logger.info(
        f"病历写入完成 path={target} records={sum(map(len, results))} "
        f"replaced_records={replaced_count} preserved_records={len(preserved_records)}"
    )
    return 0


def main() -> None:
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
    raise SystemExit(asyncio.run(run(parse_args())))


if __name__ == "__main__":
    """
    nohup caffeinate -i /Users/tangxueduo/anaconda3/envs/llama_factory/bin/python -u \
  medical/data_utils/raw_data_clear/zhangzongqi_clean.py --limit 200 --reclean \
  > medical/processed_data/doctor_168_张宗岐/zhang_clean_200.log 2>&1 < /dev/null &
    """
    main()
