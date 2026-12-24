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

"""按 doctor_id + order_sn 回写已标注 JSONL，默认仅预览。"""

import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

from sqlalchemy import DateTime, select, tuple_

from medical.data_utils.ai_medical_records import DEFAULT_TABLE_NAME
from medical.data_utils.db_manager import DBManager


PROTECTED = {
    "id", "doctor_id", "order_sn", "source_record_id", "dataset_version", "updated_at",
    "status", "operator", "label_person", "inspection_report_img", "tongue_face_img",
}


def read_records(path: Path, doctor_id: int | None = None) -> dict:
    records = {}
    with path.open(encoding="utf-8-sig") as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                doctor = str(row["doctor_id"]).strip()
                order = row["order_sn"]
                if not doctor.isdecimal() or not isinstance(order, str) or not order.strip():
                    raise ValueError
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{path}:{number} JSON 或医生、订单标识无效") from exc
            key = (int(doctor), order.strip())
            if doctor_id is not None and key[0] != doctor_id:
                raise ValueError(f"{path}:{number} doctor_id 与指定医生不符")
            if key in records:
                raise ValueError(f"{path}:{number} 重复的 doctor_id + order_sn: {key}")
            if "ps" in row and (not isinstance(row["ps"], list) or not all(isinstance(p, dict) for p in row["ps"])):
                raise ValueError(f"{path}:{number} ps 必须是对象数组")
            values = {k: v for k, v in row.items() if k not in PROTECTED}
            if not values:
                raise ValueError(f"{path}:{number} 没有可更新字段")
            records[key] = values
    if not records:
        raise ValueError("输入文件没有病历")
    return records


def sync_records(manager: DBManager, records: dict, *, write: bool = False, batch_size: int = 100):
    """先核对全部订单，再在同一事务内仅更新有差异的字段。"""
    table = manager.refresh_table(DEFAULT_TABLE_NAME)
    fields = set().union(*(row.keys() for row in records.values()))
    unknown = fields - set(table.c.keys())
    if unknown:
        raise ValueError(f"标注表缺少字段: {sorted(unknown)}")
    keys = sorted(records)
    counts = Counter()
    changes = []
    with manager.connection(transactional=write) as conn:
        for start in range(0, len(keys), batch_size):
            batch = keys[start : start + batch_size]
            columns = [table.c[name] for name in sorted(fields)]
            query = select(table.c.id, table.c.doctor_id, table.c.order_sn, *columns).where(
                tuple_(table.c.doctor_id, table.c.order_sn).in_(batch)
            )
            if write:
                query = query.with_for_update()
            found = {}
            for row in conn.execute(query).mappings():
                key = (row["doctor_id"], row["order_sn"])
                if key in found:
                    raise ValueError(f"数据库存在重复病历: {key}")
                found[key] = row
            for key in batch:
                if key not in found:
                    raise ValueError(f"数据库未找到 doctor_id + order_sn={key}，取消全部更新")
                current = found[key]
                diff = {}
                for name, value in records[key].items():
                    column = table.c[name]
                    if value is None and not column.nullable:
                        raise ValueError(f"{key} 字段 {name} 不允许为 null")
                    if isinstance(column.type, DateTime) and isinstance(value, str):
                        value = datetime.fromisoformat(value)
                    if current[name] != value:
                        diff[name] = value
                if diff:
                    counts.update(diff.keys())
                    changes.append((current["id"], key, diff))

        if write:
            for row_id, (doctor, order), values in changes:
                statement = table.update().where(
                    table.c.id == row_id, table.c.doctor_id == doctor, table.c.order_sn == order
                ).values(values)
                if conn.execute(statement).rowcount != 1:
                    raise RuntimeError(f"订单 {order} 更新行数异常，回滚全部更新")
    return len(changes), counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-file", "--input", type=Path, required=True)
    parser.add_argument("--doctor-id", type=int, help="校验文件内全部记录属于指定医生")
    parser.add_argument("--batch-size", type=int, default=100)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="只读预览（默认）")
    mode.add_argument("--yes", action="store_true", help="确认更新标注表，不新增记录")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size 必须为正整数")
    records = read_records(args.input_file, args.doctor_id)
    manager = DBManager()
    try:
        changed, counts = sync_records(manager, records, write=args.yes, batch_size=args.batch_size)
    finally:
        manager.close()
    action = "已更新" if args.yes else "预计更新（未写库）"
    print(f"{DEFAULT_TABLE_NAME}：匹配 {len(records)} 条，{action} {changed} 条，未变化 {len(records) - changed} 条")
    print("各字段变更条数：", dict(sorted(counts.items())))


if __name__ == "__main__":
    """
    # 预览更新
    PYTHONPATH=. python medical/data_utils/update_labeled_medical_records.py \
  --input-file medical/labeled_data/doctor_168_张宗岐/medical_records_labeled.jsonl \
  --doctor-id 168 \
  --dry-run
    # 正式写入更新数据库
    PYTHONPATH=. python medical/data_utils/update_labeled_medical_records.py \
    --input-file medical/labeled_data/doctor_168_张宗岐/medical_records_labeled.jsonl \
    --doctor-id 168 \
    --yes
    """
    main()
