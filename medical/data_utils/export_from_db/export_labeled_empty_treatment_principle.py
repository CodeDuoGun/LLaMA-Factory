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

"""按医生导出已标注但治则治法为空的完整病历到 medical/problem_data。

每位医生生成一个 medical_records_labeled_empty_<字段名>.jsonl 文件。
同名文件在该医生的记录完整写入后替换，无匹配记录时保留原文件。
"""

import argparse
import os
import sys
from contextlib import closing
from itertools import groupby
from pathlib import Path

from sqlalchemy import Connection, Table, select


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from medical.data_utils.export_from_db.export_annotation_records import TABLE_NAME, export_doctor  # noqa: E402
from medical.data_utils.reprocess_problem_treatment_principle import FIELD, empty_condition  # noqa: E402


def export_records(connection: Connection, table: Table, doctors: list[int] | None, field: str) -> int:
    """只读查询，每位医生的病历按主键降序导出，空值包括 NULL、空串和纯空白。"""
    query = select(table).where(
        table.c.status == "labeled",
        table.c.doctor_id.is_not(None),
        empty_condition(table.c[field]),
    )
    if doctors:
        query = query.where(table.c.doctor_id.in_(doctors))

    # 相同医生的记录必须连续，避免分批读取时重复创建并覆盖同一文件。
    query = query.order_by(table.c.doctor_id, table.c.id.desc()).execution_options(yield_per=500)
    total = 0
    with connection.execute(query) as result:
        for doctor_id, rows in groupby(result.mappings(), key=lambda row: row["doctor_id"]):
            total += export_doctor(doctor_id, [f"labeled_empty_{field}"], rows)
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--doctor-id", type=int, nargs="+", action="extend", help="一个或多个医生 ID，默认全部")
    parser.add_argument("--field", choices=[FIELD, "treatment_principle"], default=FIELD, help=f"判空字段，默认 {FIELD}")
    args = parser.parse_args()

    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    from medical.data_utils.db_manager import DBManager

    url = os.getenv("MEDICAL_AGENT_MYSQL_DATABASE_URL") or os.getenv("DATABASE_URL")
    with closing(DBManager(url)) as manager:
        table = manager.refresh_table(TABLE_NAME)
        with manager.connection() as connection:
            total = export_records(connection, table, args.doctor_id, args.field)
    print(f"导出完成，共 {total} 条已标注且 {args.field} 为空的病历")


if __name__ == "__main__":
    main()
