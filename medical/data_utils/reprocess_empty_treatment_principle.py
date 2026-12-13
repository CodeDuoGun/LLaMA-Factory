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

"""重新清洗标注表中为空的治则治法，导出完整病历，可选更新原病历。

默认仅查询数据库、调用模型并导出新的 JSONL；--upsert 才更新数据库。
仅更新已存在且治则治法仍为空的同一病历，不插入新病历，不覆盖其他字段。
成功结果先落盘，再更新 ai_treatment_principle 和 status=unprocessed。
失败不改变原记录，非零退出；可用 --dry-run 仅统计候选数据。

示例（在 LLaMA-Factory 根目录运行）：
    python medical/data_utils/reprocess_empty_treatment_principle.py --doctor-id 43 --dry-run
    python medical/data_utils/reprocess_empty_treatment_principle.py --doctor-id 43 --output /tmp/treatment.jsonl
    python medical/data_utils/reprocess_empty_treatment_principle.py --doctor-id 43 --upsert --limit 100
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
FIELD = "ai_treatment_principle"
DEFAULT_TABLE = "mlops_annotation_medical_record"


def empty_condition(column: Any) -> Any:
    """Match NULL, empty strings, and whitespace-only values in MySQL and SQLite."""
    from sqlalchemy import func, or_

    text = column
    for whitespace in ("\t", "\n", "\r", "\u3000"):
        text = func.replace(text, whitespace, " ")
    return or_(column.is_(None), func.trim(text) == "")


def json_default(value: Any) -> Any:
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, bytes):
        return value.decode("utf-8")
    raise TypeError(f"不支持的 JSON 类型: {type(value).__name__}")


def write_result(handle: Any, record: dict[str, Any]) -> None:
    """Persist a full result before attempting a database update."""
    handle.write(json.dumps(record, ensure_ascii=False, default=json_default) + "\n")
    handle.flush()
    os.fsync(handle.fileno())


def update_record(manager: Any, table: Any, original: dict[str, Any], treatment: str) -> bool:
    """Update only this existing row, provided its treatment is still empty."""
    from sqlalchemy import update

    statement = (
        update(table)
        .where(table.c.id == original["id"])
        .where(table.c.doctor_id == original["doctor_id"])
        .where(table.c.patient_id == original["patient_id"])
        .where(table.c.order_sn == original["order_sn"])
        .where(empty_condition(table.c[FIELD]))
        .values(**{FIELD: treatment, "status": "unprocessed"})
    )
    with manager.connection(transactional=True) as connection:
        result = connection.execute(statement)
        if result.rowcount not in (0, 1):
            raise RuntimeError(f"更新行数异常: {result.rowcount}")
        return result.rowcount == 1


def create_agent(args: argparse.Namespace) -> Any:
    from pydantic import BaseModel, Field, field_validator

    from medical.data_utils.structured_agent import AgentModelConfig, StructuredAgent

    class TreatmentResult(BaseModel):
        treatment_principle: str = Field(min_length=1, max_length=255)

        @field_validator("treatment_principle")
        @classmethod
        def nonblank(cls, value: str) -> str:
            value = value.strip()
            if not value:
                raise ValueError("治则治法不得为空白")
            return value

    prompt = args.prompt.read_text(encoding="utf-8").strip()
    if not prompt:
        raise ValueError(f"提示词为空: {args.prompt}")
    prompt += (
        "\n本次仅重新清洗治则治法。沿用上述证据及实际处方归纳规则，"
        "只输出一个 JSON 字段 treatment_principle，值为非空字符串（不超过255字）。"
        "不要输出其余提取字段，不修改其他病历事实，不输出解释或 Markdown。"
    )
    return StructuredAgent.from_config(
        AgentModelConfig(
            model=args.model,
            api_key=args.api_key,
            base_url=args.base_url,
            temperature=0,
            thinking=False,
            timeout=args.timeout,
            max_retries=args.retries,
        ),
        TreatmentResult,
        system_prompt=prompt,
        name="reprocess_empty_treatment_principle",
        output_mode="json_object",
        validation_retries=1,
    )


async def run(args: argparse.Namespace) -> int:
    from sqlalchemy import func, select

    from medical.data_utils.db_manager import DBManager

    manager = DBManager()
    try:
        table = manager.refresh_table(args.table_name)
        required = {"id", "doctor_id", "patient_id", "order_sn", FIELD, "status"}
        if missing := required.difference(table.c.keys()):
            raise ValueError(f"标注表缺少字段: {sorted(missing)}")
        if [column.name for column in table.primary_key.columns] != ["id"]:
            raise ValueError("标注表必须以 id 为单列主键，以保证分页和更新唯一性")
        conditions = [empty_condition(table.c[FIELD])]
        if args.doctor_id:
            conditions.append(table.c.doctor_id.in_(args.doctor_id))
        with manager.connection() as connection:
            count = connection.execute(select(func.count()).select_from(table).where(*conditions)).scalar_one()
            # Freeze the upper id bound so newly inserted rows do not extend a running job.
            upper_id = connection.execute(select(func.max(table.c.id)).where(*conditions)).scalar_one()
        planned = min(count, args.limit) if args.limit else count
        print(f"空治则治法病历 {count} 条，本次最多处理 {planned} 条；写库={args.upsert}", flush=True)
        if args.dry_run or not planned:
            return 0
        if not args.model or not args.api_key:
            raise ValueError("请设置 MEDICAL_AGENT_MODEL、DASHSCOPE_API_KEY 或传入 --model、--api-key")
        output = args.output or PROJECT_ROOT / "medical/labeled_data" / (
            f"treatment_principle_reprocessed_{datetime.now():%Y%m%d_%H%M%S_%f}.jsonl"
        )
        output = output.expanduser().resolve()
        if output.exists():
            raise FileExistsError(f"输出已存在，请指定新文件: {output}")
        agent = create_agent(args)
        from langchain_core.messages import HumanMessage

        from medical.data_utils.fill_labeled_treatment_principle import build_context

        async def generate(record: dict[str, Any]) -> str:
            if any(record.get(key) in (None, "") for key in ("id", "doctor_id", "patient_id", "order_sn")):
                raise ValueError("病历缺少 id/doctor_id/patient_id/order_sn")
            context = build_context(record) + "\n本次仅返回 treatment_principle 字段，其余字段无需输出。"
            response = await agent.ainvoke([HumanMessage(content=context)])
            return response.output.treatment_principle

        output.parent.mkdir(parents=True, exist_ok=True)
        scanned = succeeded = failed = updated = conflicts = 0
        last_id = None
        with output.open("x", encoding="utf-8") as handle:
            while scanned < planned:
                query = select(table).where(*conditions, table.c.id <= upper_id)
                if last_id is not None:
                    query = query.where(table.c.id > last_id)
                query = query.order_by(table.c.id).limit(min(args.batch_size, planned - scanned))
                with manager.connection() as connection:
                    rows = [dict(row) for row in connection.execute(query).mappings()]
                if not rows:
                    break
                last_id = rows[-1]["id"]
                for start in range(0, len(rows), args.concurrency):
                    batch = rows[start : start + args.concurrency]
                    outcomes = await asyncio.gather(*(generate(row) for row in batch), return_exceptions=True)
                    for original, outcome in zip(batch, outcomes):
                        scanned += 1
                        if isinstance(outcome, Exception):
                            failed += 1
                            # Do not print model/transport exception bodies containing patient evidence.
                            print(f"[生成失败] id={original['id']} error={type(outcome).__name__}", flush=True)
                            continue
                        record = {**original, FIELD: outcome, "status": "unprocessed"}
                        write_result(handle, record)
                        succeeded += 1
                        if args.upsert:
                            try:
                                if update_record(manager, table, original, outcome):
                                    updated += 1
                                else:
                                    conflicts += 1
                                    print(f"[跳过写库] id={original['id']} 已被删除或治则治法已填充", flush=True)
                            except Exception as exc:
                                failed += 1
                                print(
                                    f"[写库失败] id={original['id']} error={type(exc).__name__}，结果已保存",
                                    flush=True,
                                )
                    print(f"已处理 {scanned}/{planned}，导出 {succeeded}，更新 {updated}，失败 {failed}", flush=True)
        print(f"输出: {output}；导出={succeeded} 更新={updated} 冲突={conflicts} 失败={failed}")
        return int(failed > 0 or conflicts > 0)
    finally:
        manager.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--table-name", default=DEFAULT_TABLE)
    parser.add_argument("--doctor-id", type=int, nargs="+", help="指定一个或多个医生；默认所有医生")
    parser.add_argument("--output", type=Path, help="新 JSONL 文件，默认自动生成时间戳文件名")
    parser.add_argument("--prompt", type=Path, default=PROJECT_ROOT / "medical/data_utils/prompts/extract_prompt.txt")
    parser.add_argument("--model", help="默认 MEDICAL_AGENT_MODEL")
    parser.add_argument("--api-key", help="默认 DASHSCOPE_API_KEY")
    parser.add_argument("--base-url", help="默认 DASHSCOPE_BASE_URL")
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument(
        "--upsert",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="更新原病历治则治法及 status=unprocessed；默认不写库",
    )
    parser.add_argument("--dry-run", action="store_true", help="仅查询候选数量，不调用模型或写入文件/数据库")
    args = parser.parse_args()
    if (
        args.batch_size < 1
        or args.concurrency < 1
        or args.timeout <= 0
        or args.retries < 0
        or (args.limit is not None and args.limit < 1)
        or any(i <= 0 for i in args.doctor_id or [])
    ):
        parser.error("batch-size、concurrency、timeout、limit、doctor-id 必须为正数，retries 不能为负数")
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
    args.model = args.model or os.getenv("MEDICAL_AGENT_MODEL", "")
    args.api_key = args.api_key or os.getenv("DASHSCOPE_API_KEY", "")
    args.base_url = args.base_url or os.getenv(
        "DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"
    )
    raise SystemExit(asyncio.run(run(args)))


if __name__ == "__main__":
    main()
