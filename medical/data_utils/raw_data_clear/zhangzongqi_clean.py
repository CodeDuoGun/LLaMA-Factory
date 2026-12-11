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
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any
from medical.schema.clear_record_basemodel import MergedVisits
from medical.data_utils.structured_agent import StructuredAgent, TextExtractionAgent
from medical.data_utils.clear_tool import extract_image, call_model


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))

from medical.utils.log import logger  # noqa: E402


DEFAULT_INPUT = PROJECT_ROOT / "medical/data/二期南区/doctor_168_张宗岐"
DEFAULT_OUTPUT = PROJECT_ROOT / "medical/processed_data/doctor_168_张宗岐"
PROMPT_PATH = PROJECT_ROOT / "medical/data_utils/prompts/zhangzongqi_recordimg_clean.txt"
MERGE_PROMPT_PATH = PROJECT_ROOT / "medical/data_utils/prompts/zhangzongqi_record_merge_clean.txt"
RECORD_RULES_PATH = PROJECT_ROOT / "medical/data_utils/prompts/record_clear.txt"
BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"

from medical.data_utils.clear_tool import build_record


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



def record_belongs_to_pdf(record: dict[str, Any], pdf_path: Path) -> bool:
    """Identify records created from the folder named after a PDF."""
    patient_key = hashlib.sha256(pdf_path.stem.encode("utf-8")).hexdigest()[:12]
    order_sn = str(record.get("order_sn") or "")
    return order_sn.startswith((f"{pdf_path.stem}_", f"zhangzongqi_{patient_key}_"))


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
