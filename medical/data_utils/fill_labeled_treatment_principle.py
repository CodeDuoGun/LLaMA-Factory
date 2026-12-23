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

"""Re-extract all seven clinical fields from non-ai evidence and journal successful results."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

FIELD = "ai_treatment_principle"
EXTRACTION_FIELDS = (
    "etiology", "pathogenesis", "disease_location", "disease_stage", "disease_course",
    "key_symptoms", "treatment_principle",
)
AI_FIELDS = tuple(f"ai_{field}" for field in EXTRACTION_FIELDS)
LIST_FIELDS = {"ai_etiology", "ai_pathogenesis", "ai_disease_location", "ai_key_symptoms"}
DEFAULT_ROOT = PROJECT_ROOT / "medical/labeled_data"
DEFAULT_PROMPT = PROJECT_ROOT / "medical/data_utils/prompts/extract_prompt.txt"
Key = tuple[str, str, str]


def key_for(record: dict[str, Any]) -> Key:
    values = tuple(str(record.get(name) or "").strip() for name in ("doctor_id", "patient_id", "order_sn"))
    if not all(values):
        raise ValueError("缺少 doctor_id、patient_id 或 order_sn")
    return values


def is_empty(value: Any) -> bool:
    if value is not None and not isinstance(value, str):
        raise ValueError(f"{FIELD} 必须为字符串或 null")
    return value is None or not value.strip()


def should_extract(record: dict[str, Any], *, include_labeled: bool = False) -> bool:
    """Skip completed annotations unless explicitly requested."""
    return (include_labeled or record.get("status") != "labeled") and is_empty(record.get(FIELD))


def read_records(path: Path) -> list[tuple[int, dict[str, Any]]]:
    rows = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{i} 不是 JSON 对象")
            rows.append((i, record))
    return rows


def atomic_write(path: Path, content: str) -> None:
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        if path.exists():
            temporary.chmod(path.stat().st_mode & 0o777)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def extraction_values(record: dict[str, Any]) -> dict[str, Any]:
    """Require a complete result, including empty arrays/strings where evidence is absent."""
    if any(field not in record for field in AI_FIELDS):
        raise ValueError("清单缺少七字段完整提取结果，旧版单字段清单不可用于本脚本")
    values = {field: record[field] for field in AI_FIELDS}
    for field, value in values.items():
        if field in LIST_FIELDS:
            if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
                raise ValueError(f"{field} 必须为字符串列表")
        elif not isinstance(value, str):
            raise ValueError(f"{field} 必须为字符串")
    if not values[FIELD].strip():
        raise ValueError("治则治法不得为空")
    return values


def load_journal(path: Path) -> dict[Key, dict[str, Any]]:
    result = {}
    if path.is_file():
        for _, record in read_records(path):
            key = key_for(record)
            extraction_values(record)
            if record.get("format_version") != 2 or not isinstance(record.get("previous_values"), dict):
                raise ValueError("请使用新版 clinical_extraction_generated.jsonl 清单")
            if key in result:
                raise ValueError(f"成功清单有重复标识: {key}")
            if not record.get("labeled_file"):
                raise ValueError(f"成功清单缺少 labeled_file: {key}")
            result[key] = record
    return result


def build_prompt(path: Path) -> str:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"提示词为空: {path}")
    return text


def raw_value(value: Any) -> Any:
    """Drop generated fields and image references from raw evidence recursively."""
    if isinstance(value, dict):
        return {k: raw_value(v) for k, v in value.items()
                if not k.startswith("ai_") and not any(t in k.lower() for t in ("url", "base64", "path"))}
    if isinstance(value, list):
        return [item for v in value if (item := raw_value(v)) not in (None, "", [], {})]
    if isinstance(value, str) and value.strip().lower().startswith(("http://", "https://", "data:", "file://")):
        return ""
    return value


def prompt_json(value: Any) -> str:
    return json.dumps(raw_value(value), ensure_ascii=False, separators=(",", ":"))


def build_context(record: dict[str, Any]) -> str:
    """Follow the online extract-agent context layout using non-ai source fields only."""
    raw = {k: raw_value(v) for k, v in record.items() if not k.startswith("ai_")}
    histories = {k: raw.get(k) or "" for k in (
        "old_medical_history", "allergic_history", "personal_history", "family_history", "special_history",
        "marriage_history", "birth_detail",
    )}
    histories["marriage_history"] = raw.get("marriage_history") or raw.get("is_marriage_history") or ""
    diagnoses = {k: raw.get(k) or "" for k in ("diagnosis_illness", "diagnosis_disease", "diagnosis_sickness")}
    inspection = {k: raw[k] for k in ("admin_report_describe", "inspection_report_describe",
                                     "inspection_report_img", "inspection_description") if raw.get(k)}
    tongue = {k: raw[k] for k in ("admin_face_describe", "tongue_face_describe", "tongue_face_img",
                                 "tongue_face_description") if raw.get(k)}
    knowledge = raw.get("illness_knowledge") or "无"
    return (
        f"最新主诉：{raw.get('patient_appeal') or raw.get('doc_ass_stu_appeal') or ''}\n"
        f"本次现病史：{raw.get('new_medical_history') or raw.get('present_history') or ''}\n"
        f"清洗后五史：{prompt_json(histories)}\n"
        f"诊断上下文：{prompt_json(diagnoses)}\n"
        f"检查报告图片分析：\n{prompt_json(inspection) if inspection else '无'}\n"
        f"舌面患处图片分析：\n{prompt_json(tongue) if tongue else '无'}\n"
        f"处方详情：\n{prompt_json(raw.get('ps') or [])}\n"
        f"疾病的知识库信息 {prompt_json(knowledge)}\n"
        "严格根据知识库和本次病历证据，一次性提取患者在中医层面的病因、病机、病期、"
        "病位、病程、临床症状及治则治法。若知识库无知识，根据患者病史保守完成提取。"
        "必须返回合法的 JSON 对象，不要输出 Markdown，不要输出额外解释"
    )


def patch_file(path: Path, entries: dict[Key, dict[str, Any]], *, include_labeled: bool = False) -> int:
    from medical.data_utils.raw_data_clear.reprocess_xiqu_order_sn import replace_top_level_field

    original = path.read_text(encoding="utf-8")
    lines = original.splitlines(keepends=True)
    found = set()
    changed = 0
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        record = json.loads(line)
        key = key_for(record)
        if key not in entries:
            continue
        if key in found:
            raise ValueError(f"{path} 存在重复病历: {key}")
        found.add(key)
        if not should_extract(record, include_labeled=include_labeled):
            print(f"[跳过] {path}:{i + 1} 已有治则治法或 status=labeled，不回写")
            continue
        entry = entries[key]
        values = extraction_values(entry)
        before = entry["previous_values"]
        new_line = line
        for field, value in values.items():
            if field in record and record[field] == value:
                continue
            # Accept only the recorded pre-generation value or an already committed result on resume.
            if (field in record) != (field in before) or record.get(field) != before.get(field):
                raise ValueError(f"{path} {key} 的 {field} 在生成后被修改，取消覆盖")
            new_line = replace_top_level_field(new_line, field, value)
        updated = json.loads(new_line)
        assert {k: v for k, v in record.items() if k not in AI_FIELDS} == {
            k: v for k, v in updated.items() if k not in AI_FIELDS
        }
        if new_line != line:
            lines[i] = new_line
            changed += 1
    if found != entries.keys():
        raise ValueError(f"{path} 缺少清单中的病历: {entries.keys() - found}")
    if changed:
        if path.read_text(encoding="utf-8") != original:
            raise RuntimeError(f"{path} 在写入前被其他进程修改")
        atomic_write(path, "".join(lines))
    return changed


def save_results(path: Path, journal: dict[Key, dict[str, Any]], results: list[dict[str, Any]]) -> None:
    merged = dict(journal)
    for result in results:
        key = key_for(result)
        if key in merged and merged[key] != result:
            raise ValueError(f"成功清单结果冲突: {key}")
        merged[key] = result
    atomic_write(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in merged.values()))
    journal.clear()
    journal.update(merged)


def discover_files(root: Path, doctor_name: str, pattern: str) -> list[Path]:
    directories = [p for p in root.glob(f"doctor_*_{doctor_name}") if p.is_dir()]
    paths = sorted({p.resolve() for d in directories for p in d.rglob(pattern) if p.is_file()})
    if not paths:
        raise FileNotFoundError(f"{root} 下没有 {doctor_name} 的 {pattern}")
    return paths


async def run(args: argparse.Namespace) -> int:
    files = discover_files(args.labeled_dir, args.doctor_name, args.file_pattern)
    journal_path = (args.manifest or files[0].parent / "clinical_extraction_generated.jsonl").resolve()
    journal = load_journal(journal_path)
    selected = set(files)
    for entry in journal.values():
        if Path(entry["labeled_file"]).resolve() not in selected:
            raise ValueError("成功清单包含当前医生文件范围以外的数据")
    rows = []
    seen = set()
    for path in files:
        for line, record in read_records(path):
            key = key_for(record)
            if key in seen:
                raise ValueError(f"重复的医生/患者/订单标识: {key}")
            seen.add(key)
            if not should_extract(record, include_labeled=args.include_labeled):
                continue
            if key in journal:
                entry = journal[key]
                if Path(entry["labeled_file"]).resolve() != path:
                    raise ValueError(f"清单源文件不一致: {key}")
                for field, value in extraction_values(entry).items():
                    before = entry["previous_values"]
                    is_before = (field in record) == (field in before) and record.get(field) == before.get(field)
                    if not is_before and (field not in record or record[field] != value):
                        raise ValueError(f"成功清单与标注文件的 {field} 冲突: {key}")
            rows.append((path, line, record))
    if set(journal) - seen:
        raise ValueError("成功清单包含已从源文件移除的病历")
    print(f"文件 {len(files)} 个，待重新提取 {len(rows)} 条，成功清单: {journal_path}")
    prompt = build_prompt(args.prompt)
    if args.dry_run:
        print("预检完成，未调用模型或写入文件")
        return 0
    # Recover journaled results before new requests if a previous run stopped between the two writes.
    eligible_keys = {key_for(record) for _, _, record in rows}
    for path in files:
        recover = {
            k: e for k, e in journal.items()
            if k in eligible_keys and Path(e["labeled_file"]).resolve() == path
        }
        if recover:
            patch_file(path, recover, include_labeled=args.include_labeled)
    pending = [(p, n, r) for p, n, r in rows if key_for(r) not in journal]
    if args.limit is not None:
        pending = pending[:args.limit]
    if not pending:
        print("没有需要调用模型的病历")
        return 0
    from langchain_core.messages import HumanMessage
    from pydantic import Field as SchemaField, field_validator
    from medical.schema.clear_record_basemodel import ClinicalExtractionResult
    from medical.data_utils.structured_agent import AgentModelConfig, StructuredAgent

    class FullExtractionResult(ClinicalExtractionResult):
        # Require every field rather than silently applying schema defaults to an incomplete response.
        etiology: list[str] = SchemaField(...)
        pathogenesis: list[str] = SchemaField(...)
        disease_location: list[str] = SchemaField(...)
        disease_stage: str = SchemaField(...)
        disease_course: str = SchemaField(...)
        key_symptoms: list[str] = SchemaField(...)
        treatment_principle: str = SchemaField(min_length=1)

        @field_validator("treatment_principle")
        @classmethod
        def nonblank(cls, value: str) -> str:
            if not value.strip():
                raise ValueError("治则治法不得为空白")
            return value.strip()

    if not args.model or not args.api_key:
        raise ValueError("请配置 MEDICAL_AGENT_MODEL 和 DASHSCOPE_API_KEY，或传入 --model、--api-key")
    agent = StructuredAgent.from_config(
        AgentModelConfig(model=args.model, api_key=args.api_key, base_url=args.base_url,
                         temperature=0, thinking=False, timeout=args.timeout, max_retries=args.retries),
        FullExtractionResult, system_prompt=prompt, name="fill_labeled_treatment_principle",
        output_mode="json_object", validation_retries=1,
    )

    async def generate(path: Path, line: int, record: dict[str, Any]) -> dict[str, Any]:
        response = await agent.ainvoke([HumanMessage(content=build_context(record))])
        fields = {f"ai_{field}": value for field, value in response.output.model_dump().items()
                  if field in EXTRACTION_FIELDS}
        extraction_values(fields)
        return {"format_version": 2, "doctor_id": record["doctor_id"], "patient_id": record["patient_id"],
                "order_sn": record["order_sn"], **fields,
                "previous_values": {field: record[field] for field in AI_FIELDS if field in record},
                "labeled_file": str(path), "line_number": line}

    failures = 0
    for start in range(0, len(pending), args.concurrency):
        batch = pending[start:start + args.concurrency]
        outcomes = await asyncio.gather(*(generate(*item) for item in batch), return_exceptions=True)
        successful = []
        for (path, line, record), outcome in zip(batch, outcomes):
            if isinstance(outcome, Exception):
                failures += 1
                print(f"[失败] {path}:{line} order_sn={record['order_sn']} {type(outcome).__name__}: {outcome}")
            else:
                successful.append(outcome)
        if successful:
            save_results(journal_path, journal, successful)
            for path in {Path(entry["labeled_file"]) for entry in successful}:
                entries = {key_for(e): e for e in successful if Path(e["labeled_file"]) == path}
                patch_file(path, entries, include_labeled=args.include_labeled)
        print(f"进度 {min(start + len(batch), len(pending))}/{len(pending)}；累计失败 {failures}", flush=True)
    return int(failures > 0)


def main() -> None:
    from dotenv import load_dotenv
    load_dotenv(PROJECT_ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--doctor-name", required=True)
    parser.add_argument("--include-labeled", action="store_true", help="也处理已标注且治则治法为空的病历")
    parser.add_argument("--labeled-dir", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--file-pattern", default="medical_records_labeled*.jsonl")
    parser.add_argument("--manifest", type=Path, help="七字段提取成功清单；默认 clinical_extraction_generated.jsonl")
    parser.add_argument("--prompt", type=Path, default=DEFAULT_PROMPT)
    parser.add_argument("--model", default=os.getenv("MEDICAL_AGENT_MODEL", ""))
    parser.add_argument("--api-key", default=os.getenv("DASHSCOPE_API_KEY", ""))
    parser.add_argument(
        "--base-url", default=os.getenv("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
    )
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.concurrency < 1 or args.timeout <= 0 or args.retries < 0 or (args.limit is not None and args.limit < 1):
        parser.error("concurrency、timeout、limit 必须为正数，retries 不能为负数")
    raise SystemExit(asyncio.run(run(args)))


if __name__ == "__main__":
    main()
