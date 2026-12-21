# Copyright 2025 the LlamaFactory team.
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

"""按医生和标注状态从 mlops_annotation_medical_record 只读导出完整病历。

每位医生的所有指定状态合并到一个 JSONL 文件，按病历 id 降序排列，每行包含一条病历的全部字段。
文件保存在 medical/problem_data/doctor_<医生ID>_<姓名>/ 下，文件名中的状态去重、排序后用加号连接，
例如 medical_records_problem+unprocessed.jsonl。没有匹配病历时不创建文件，也不清空已有文件。
"""

import argparse
import json
import os
import re
import sys
from collections.abc import Iterator, Mapping
from contextlib import closing
from itertools import chain
from pathlib import Path
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parents[3]
OUTPUT_DIR = ROOT / "medical" / "problem_data"
TABLE_NAME = "mlops_annotation_medical_record"


def parse_args() -> argparse.Namespace:
    """保留医生 ID 的首次出现顺序，统一状态顺序以便同一组状态始终生成相同文件名。"""
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="示例：%(prog)s --doctor-id 43 97 --status problem unprocessed",
    )
    parser.add_argument("--doctor-id", nargs="+", action="extend", type=int, required=True, help="一个或多个医生 ID")
    parser.add_argument(
        "--status", "--export-status", nargs="+", action="extend", required=True, help="一个或多个标注状态"
    )
    args = parser.parse_args()
    if any(not re.fullmatch(r"[\w-]+", status) for status in args.status):
        parser.error("状态仅允许字母、数字、下划线和连字符，多个状态请用空格分隔")
    args.doctor_id = list(dict.fromkeys(args.doctor_id))
    args.status = sorted(set(args.status))
    return args


def export_doctor(doctor_id: int, statuses: list[str], rows: Iterator[Mapping]) -> int:
    """按行写入，完整读取该医生的数据后才替换同名文件。"""
    first = next(rows, None)
    if first is None:
        print(f"医生 {doctor_id} 无匹配病历，未写入文件")
        return 0

    name = re.sub(r'[<>:"/\\|?*\s]+', "_", first.get("doctor_name") or "").strip("._") or "unknown"
    directory = OUTPUT_DIR / f"doctor_{doctor_id}_{name}"
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / f"medical_records_{'+'.join(statuses)}.jsonl"
    # 临时文件与目标文件位于同一目录，全部写完后再原子替换，避免中途失败留下不完整的导出结果。
    file = NamedTemporaryFile("w", encoding="utf-8", dir=directory, delete=False)
    temporary = Path(file.name)
    try:
        with file:
            # 首条记录已用于获取医生姓名，写文件时要将它放回迭代序列。
            for count, row in enumerate(chain((first,), rows), start=1):
                file.write(json.dumps(dict(row), ensure_ascii=False, default=str) + "\n")
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"医生 {doctor_id} 导出 {count} 条，保存至 {output}")
    return count


def main() -> None:
    """逐位医生查询匹配任一指定状态的病历，汇总实际写入的记录数。"""
    args = parse_args()
    sys.path.insert(0, str(ROOT))
    from sqlalchemy import select

    from medical.data_utils.db_manager import DBManager

    url = os.getenv("MEDICAL_AGENT_MYSQL_DATABASE_URL") or os.getenv("DATABASE_URL")
    with closing(DBManager(url)) as manager:
        table = manager.refresh_table(TABLE_NAME)
        total = 0
        with manager.connection() as connection:
            for doctor_id in args.doctor_id:
                # yield_per 控制分批读取的大小，每批 500 条，不限制导出总数。
                query = (
                    select(table)
                    .where(table.c.doctor_id == doctor_id, table.c.status.in_(args.status))
                    .order_by(table.c.id.desc())
                    .execution_options(yield_per=500)
                )
                with connection.execute(query) as result:
                    total += export_doctor(doctor_id, args.status, result.mappings())
    print(f"导出完成，共 {total} 条病历")


if __name__ == "__main__":
    """
    python medical/data_utils/export_from_db/export_annotation_records.py \
  --doctor-id 43 97 \
  --status problem unprocessed
    """
    main()
