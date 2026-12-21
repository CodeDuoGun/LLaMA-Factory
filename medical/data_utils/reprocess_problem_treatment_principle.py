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

"""为疑惑病历补全缺失的 AI 治则治法。

默认只扫描 medical/problem_data 下的医生目录，筛选 status 为 problem 且
ai_treatment_principle 为空的病历，按标注表 id 去重后统计，不调用模型或查询数据库。

指定 --apply 后，根据本地病历生成治则治法。仅当标注表中的病历标识仍匹配、
状态仍为 problem 且治则治法仍为空时，才写入 ai_treatment_principle 并将
status 改为 unprocessed。两种模式都不会改写本地 JSONL 文件。
"""

import argparse
import asyncio
import json
import os
import sys
from contextlib import closing
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from medical.data_utils.fill_labeled_treatment_principle import build_context  # noqa: E402


DEFAULT_TABLE = "mlops_annotation_medical_record"
FIELD = "ai_treatment_principle"
KEYS = ("id", "doctor_id", "patient_id", "order_sn")


def empty_condition(column: Any) -> Any:
    """匹配 MySQL 和 SQLite 中的 NULL、空字符串及纯空白内容。"""
    from sqlalchemy import func, or_

    text = column
    for whitespace in ("\t", "\n", "\r", "\u3000"):
        text = func.replace(text, whitespace, " ")
    return or_(column.is_(None), func.trim(text) == "")


def create_agent(args: argparse.Namespace) -> Any:
    """创建只返回治则治法的结构化抽取模型。"""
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
        name="reprocess_problem_treatment_principle",
        output_mode="json_object",
        validation_retries=1,
    )


def candidates(directory: Path, doctors: list[int] | None) -> list[dict[str, Any]]:
    """只读取导出脚本生成的疑惑病历，校验身份后按标注表主键去重。"""
    selected = {}
    for path in sorted(directory.glob("doctor_*_*/medical_records_*.jsonl")):
        doctor = int(path.parent.name.split("_", 2)[1])
        if doctors and doctor not in doctors:
            continue
        before = len(selected)
        with path.open(encoding="utf-8") as source:
            for number, line in enumerate(source, 1):
                if not line.strip():
                    continue
                record = json.loads(line)
                if record.get("status") != "problem" or str(record.get(FIELD) or "").strip():
                    continue
                if any(not str(record.get(key) or "").strip() for key in KEYS):
                    raise ValueError(f"{path}:{number} 缺少病历标识")
                if str(record["doctor_id"]) != str(doctor):
                    raise ValueError(f"{path}:{number} 医生 ID 与目录不符")
                selected.setdefault(int(record["id"]), record)
        print(f"{path.parent.name}/{path.name} 新增候选 {len(selected) - before} 条")
    return list(selected.values())


async def process(manager: Any, agent: Any, records: list[dict[str, Any]], concurrency: int) -> int:
    """分批并发生成治则治法，逐条提交更新。生成或写入失败时返回 1，仅跳过记录不算失败。"""
    from langchain_core.messages import HumanMessage
    from sqlalchemy import and_, select, update

    table = manager.refresh_table(DEFAULT_TABLE)
    if list(table.primary_key.columns.keys()) != ["id"]:
        raise ValueError("标注表必须以 id 为唯一主键")

    def eligible(record: dict[str, Any]) -> Any:
        """查询和更新共用同一组条件，防止过期的本地导出数据覆盖库中已有标注。"""
        return and_(
            *(table.c[key] == record[key] for key in KEYS),
            table.c.status == "problem",
            empty_condition(table.c[FIELD]),
        )

    async def generate(record: dict[str, Any]) -> str:
        """用本地病历构建模型输入，提取非空的 treatment_principle 供写入 AI 字段。"""
        context = build_context(record) + "\n本次仅返回 treatment_principle 字段，其余字段无需输出。"
        response = await agent.ainvoke([HumanMessage(content=context)])
        value = response.output.treatment_principle.strip()
        if not value:
            raise ValueError("治则治法为空")
        return value

    updated = skipped = failed = 0
    for start in range(0, len(records), concurrency):
        batch = []
        with manager.connection() as connection:
            for record in records[start : start + concurrency]:
                if connection.scalar(select(table.c.id).where(eligible(record))) is None:
                    skipped += 1
                    continue
                batch.append(record)

        # 先释放查询连接再等待模型。单条生成失败时，仍处理同批其他病历的结果。
        results = await asyncio.gather(*(generate(row) for row in batch), return_exceptions=True)
        for record, result in zip(batch, results, strict=True):
            if isinstance(result, Exception):
                failed += 1
                print(f"[生成失败] id={record['id']} {type(result).__name__}")
                continue
            if isinstance(result, BaseException):
                raise result
            # 模型调用期间可能已完成人工标注，写入时重新核实全部条件。
            statement = update(table).where(eligible(record)).values(**{FIELD: result, "status": "unprocessed"})
            try:
                with manager.connection(transactional=True) as connection:
                    count = connection.execute(statement).rowcount
                    if count not in (0, 1):
                        raise RuntimeError("更新行数异常")
                updated += count
                # 预查通过后若病历已被修改而不再符合条件，更新行数为 0，计为跳过。
                skipped += 1 - count
            except Exception as exc:
                failed += 1
                print(f"[更新失败] id={record['id']} {type(exc).__name__}")
        print(f"共 {len(records)} 条，已更新 {updated}，库中不匹配跳过 {skipped}，失败 {failed}", flush=True)
    return int(failed > 0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--doctor-id", type=int, nargs="+", help="只处理指定医生，默认全部")
    parser.add_argument("--concurrency", "--batchsize", type=int, default=4)
    parser.add_argument("--limit", type=int, help="最多处理的本地候选数")
    parser.add_argument("--apply", action="store_true", help="调用模型并更新原标注病历")
    parser.add_argument("--prompt", type=Path, default=ROOT / "medical/data_utils/prompts/extract_prompt.txt")
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--retries", type=int, default=2)
    args = parser.parse_args()
    if args.concurrency < 1 or (args.limit is not None and args.limit < 1) or args.timeout <= 0 or args.retries < 0:
        parser.error("并发数、数量上限和超时必须为正，重试次数不能为负")

    # --limit 限制去重后的本地候选总数，数据库复核时跳过的记录不会补选。
    records = candidates(ROOT / "medical/problem_data", args.doctor_id)[: args.limit]
    print(f"本次本地候选 {len(records)} 条")
    if not args.apply or not records:
        return

    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    args.model = os.getenv("MEDICAL_AGENT_MODEL")
    args.api_key = os.getenv("DASHSCOPE_API_KEY")
    args.base_url = os.getenv("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
    if not args.model or not args.api_key:
        parser.error("请配置 MEDICAL_AGENT_MODEL 和 DASHSCOPE_API_KEY")

    from medical.data_utils.db_manager import DBManager

    url = os.getenv("MEDICAL_AGENT_MYSQL_DATABASE_URL") or os.getenv("DATABASE_URL")
    with closing(DBManager(url)) as manager:
        raise SystemExit(asyncio.run(process(manager, create_agent(args), records, args.concurrency)))


if __name__ == "__main__":
    """
    PYTHONPATH=. python medical/data_utils/reprocess_problem_treatment_principle.py \
  --batchsize 10 
    
    写入数据表
    PYTHONPATH=. python medical/data_utils/reprocess_problem_treatment_principle.py \
  --batchsize 10 \
  --apply
    """
    main()
