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


"""导出于振宣待补治法病历，复核并回写七项 AI 提取结果。"""

import argparse
import json
from pathlib import Path

from medical.data_utils.fill_labeled_treatment_principle import (
    AI_FIELDS,
    FIELD,
    atomic_write,
    extraction_values,
    is_empty,
    key_for,
    read_records,
)
from medical.data_utils.reprocess_problem_treatment_principle import DEFAULT_TABLE, empty_condition
from medical.data_utils.sync_generated_treatment_principle_mysql import load_updates


STATUSES = ("labeled", "problem")
DIRECTORY = "doctor_425_于振宣"
SOURCE = "medical_records_labeled.jsonl"
JOURNAL = "clinical_extraction_generated.jsonl"


def eligible(table):
    c = table.c
    return (c.doctor_id == 425) & c.status.in_(STATUSES) & empty_condition(c[FIELD])


def export_records(conn, table, directory):
    from sqlalchemy import select

    query = select(table).where(eligible(table)).order_by(table.c.id)
    rows = [dict(row) for row in conn.execute(query).mappings()]
    if len({key_for(row) for row in rows}) != len(rows):
        raise ValueError("存在重复医生/患者/单号，请先核对标注版本")
    print({status: sum(row["status"] == status for row in rows) for status in STATUSES})
    if not rows:
        return
    directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    content = "".join(json.dumps(row, ensure_ascii=False, default=str) + "\n" for row in rows)
    atomic_write(directory / "original.jsonl", content)
    atomic_write(directory / SOURCE, content)
    print(f"已导出 {len(rows)} 条: {directory}")


def sync(conn, table, directory, apply):
    from sqlalchemy import select

    updates = load_updates(directory / JOURNAL)
    originals = read_records(directory / "original.jsonl")
    if not updates or len(originals) != len(updates) or {key_for(r) for _, r in originals} != updates.keys():
        raise ValueError("清洗结果与导出记录不完整匹配，请先完成清洗")
    count = 0
    for _, row in originals:
        entry = updates[key_for(row)]
        if Path(entry["labeled_file"]).resolve() != (directory / SOURCE).resolve():
            raise ValueError("清单不属于本次导出")
        before = {field: row[field] for field in AI_FIELDS}
        if row["doctor_id"] != 425 or row["status"] not in STATUSES or not is_empty(row[FIELD]):
            raise ValueError("导出记录不符合筛选条件")
        if before != entry["previous_values"]:
            raise ValueError(f"清洗前原值不一致: id={row['id']}")
        where = eligible(table) & (table.c.id == row["id"])
        query = select(table).where(where)
        current = conn.execute(query.with_for_update() if apply else query).mappings().one_or_none()
        # 对比导出快照，避免在清洗期间人工修改后覆盖标注或引用过期病史。
        if current is None or json.loads(json.dumps(dict(current), default=str)) != row:
            print(f"跳过已变化或不再符合条件的记录: id={row['id']}")
            continue
        if apply:
            stmt = table.update().where(where).values(status="unprocessed", **extraction_values(entry))
            if conn.execute(stmt).rowcount != 1:
                raise RuntimeError(f"更新失败: id={row['id']}")
        count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "preview", "apply"))
    parser.add_argument("--root", type=Path, default=Path("medical/reprocess_425"))
    args = parser.parse_args()
    directory = args.root.resolve() / DIRECTORY
    if args.action == "export" and directory.exists():
        parser.error("目录已存在，请继续清洗或指定新的 --root，避免覆盖原始快照")

    from dotenv import load_dotenv

    load_dotenv()
    from medical.data_utils.db_manager import db_manager

    table = db_manager.refresh_table(DEFAULT_TABLE)
    if list(table.primary_key.columns.keys()) != ["id"]:
        raise ValueError("标注表必须以 id 为唯一主键")
    apply = args.action == "apply"
    with db_manager.connection(transactional=apply) as conn:
        if args.action == "export":
            return export_records(conn, table, directory)
        count = sync(conn, table, directory, apply)
    print(f"{'已更新' if apply else '待更新'} {count} 条")


if __name__ == "__main__":
    """导出于振宣待补治法病历，复核并回写七项 AI 提取结果。
    第一步： 从标注数据库导出
    python -m medical.data_utils.reprocess_doctor_ai_history export

    第二步： 调用大模型清洗
    python -m medical.data_utils.fill_labeled_treatment_principle \
  --doctor-name 于振宣 \
  --labeled-dir medical/reprocess_425 \
  --include-labeled \
  --concurrency 10

    第三步：预览数据库更新
    python -m medical.data_utils.reprocess_doctor_ai_history preview
    第四步：正式覆盖标注表
    python -m medical.data_utils.reprocess_doctor_ai_history apply

    """
    main()
