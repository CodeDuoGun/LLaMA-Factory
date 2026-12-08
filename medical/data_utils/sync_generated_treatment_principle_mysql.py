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

"""Sync seven regenerated clinical fields to MySQL, skipping status=labeld."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from medical.data_utils.fill_labeled_treatment_principle import (  # noqa: E402
    AI_FIELDS, Key, extraction_values, key_for, load_journal, read_records,
)


def load_updates(manifest: Path) -> dict[Key, dict[str, Any]]:
    if not manifest.is_file():
        raise FileNotFoundError(f"成功补全清单不存在: {manifest}")
    updates = load_journal(manifest)
    paths = {Path(e["labeled_file"]).resolve() for e in updates.values()}
    found = set()
    for path in paths:
        for line, record in read_records(path):
            key = key_for(record)
            if key not in updates:
                continue
            entry = updates[key]
            if key in found or Path(entry["labeled_file"]).resolve() != path:
                raise ValueError(f"{path}:{line} 清单对应的病历重复或文件不一致")
            if any(field not in record or record[field] != value for field, value in extraction_values(entry).items()):
                raise ValueError(f"{path}:{line} 已补全值与成功清单不一致，取消同步")
            found.add(key)
    if found != updates.keys():
        raise ValueError(f"标注文件缺少成功清单中的病历: {updates.keys() - found}")
    return updates


def sync(manager: Any, table_name: str, updates: dict[Key, dict[str, Any]], batch_size: int,
         *, write: bool = False) -> int:
    from sqlalchemy import or_, select, update

    if batch_size < 1:
        raise ValueError("batch_size 必须为正数")
    table = manager.refresh_table(table_name)
    required = {"id", "doctor_id", "patient_id", "order_sn", "status", *AI_FIELDS}
    if required - set(table.c.keys()):
        raise ValueError(f"数据表缺少字段: {sorted(required - set(table.c.keys()))}")
    matched = {}
    orders = list(dict.fromkeys(key[2] for key in updates))
    for start in range(0, len(orders), batch_size):
        rows = manager.select(table_name, filters={"order_sn": orders[start:start + batch_size]},
                              columns=["id", "doctor_id", "patient_id", "order_sn", "status", *AI_FIELDS])
        for row in rows:
            try:
                key = key_for(row)
            except ValueError:
                continue
            if key not in updates:
                continue
            if key in matched:
                raise ValueError(f"数据库有重复的医生/患者/订单: {key}")
            matched[key] = row
    missing = updates.keys() - matched.keys()
    if missing:
        raise ValueError(f"数据库有 {len(missing)} 条病历未精确匹配，取消全部写入: {list(missing)[:5]}")
    skipped = [key for key, row in matched.items() if row["status"] == "labeld"]
    for key in skipped:
        print(f"[跳过] status=labeld doctor_id={key[0]} patient_id={key[1]} order_sn={key[2]}")
    changed = [key for key, row in matched.items() if row["status"] != "labeld"
               and any(row[field] != updates[key][field] for field in AI_FIELDS)]
    print(f"预检: 重提 {len(updates)} 条，匹配 {len(matched)} 条，labeld 跳过 {len(skipped)} 条，"
          f"待更新 {len(changed)} 条")
    if not write:
        print("只预检，未更新 MySQL；使用 --yes 写入")
        return 0
    written = 0
    for start in range(0, len(changed), batch_size):
        batch_written = 0
        with manager.connection(transactional=True) as connection:
            for key in changed[start:start + batch_size]:
                row = matched[key]
                identity = ((table.c.id == row["id"]) & (table.c.doctor_id == row["doctor_id"])
                            & (table.c.patient_id == row["patient_id"]) & (table.c.order_sn == row["order_sn"]))
                current = (
                    connection.execute(select(table).where(identity).with_for_update()).mappings().one_or_none()
                )
                if current is None:
                    raise RuntimeError(f"预检后病历不存在，当前批次回滚: {key}")
                if current["status"] == "labeld":
                    print(f"[跳过] 写入时 status 已变为 labeld: {key}")
                    continue
                if any(current[field] != row[field] for field in AI_FIELDS):
                    raise RuntimeError(f"提取字段在预检后发生变化，当前批次回滚: {key}")
                statement = (update(table).where(identity)
                             .where(or_(table.c.status.is_(None), table.c.status != "labeld"))
                             .values(**extraction_values(updates[key])))
                result = connection.execute(statement)
                if result.rowcount != 1:
                    raise RuntimeError(f"病历匹配或状态异常，当前批次回滚: {key}")
                batch_written += 1
        written += batch_written
        print(f"已提交 {written} 条", flush=True)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="第一个脚本生成的 clinical_extraction_generated.jsonl 七字段清单")
    parser.add_argument("--table-name", default="mlops_annotation_medical_record")
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--yes", action="store_true", help="执行数据库更新，默认仅预检")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch-size 必须为正数")
    updates = load_updates(args.manifest)
    if not updates:
        print("成功补全清单为空，无需同步")
        return
    from medical.data_utils.db_manager import DBManager
    manager = DBManager()
    try:
        written = sync(manager, args.table_name, updates, args.batch_size, write=args.yes)
    finally:
        manager.close()
    if args.yes:
        print(f"同步完成: {written} 条，仅更新 {', '.join(AI_FIELDS)}")


if __name__ == "__main__":
    main()
