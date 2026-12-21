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

"""批量写入及检索 AI 病例标注记录的命令行脚本."""

import argparse
import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any
from medical.utils.log import logger
from medical.data_utils.ai_medical_records import (
    DEFAULT_TABLE_NAME,
    AIMedicalRecordRepository,
    add_column_with_type_default,
    drop_column,
    iter_jsonl,
)
from medical.data_utils.db_manager import db_manager


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = PROJECT_ROOT / "medical/processed_data/doctor_43_朱子奇/medical_records_ai.jsonl"


def build_parser() -> argparse.ArgumentParser:
    """构建命令行参数."""
    parser = argparse.ArgumentParser(description="AI 病例标注记录批量写入和检索")
    parser.add_argument("--table-name", default=DEFAULT_TABLE_NAME, help="AI 病例标注记录表名")
    subparsers = parser.add_subparsers(dest="command", required=True)

    import_parser = subparsers.add_parser(
        "import",
        help="创建表并批量写入 JSONL，跳过已标注或已删除的记录，其余按 order_sn 更新或插入",
    )
    import_parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    import_parser.add_argument("--batch-size", type=int, default=100)
    import_parser.add_argument(
        "--allow-no-ai",
        "--allow-no-ai-fields",
        dest="allow_no_ai_fields",
        action="store_true",
        help="允许写入不含 ai_ 字段的病历；默认跳过",
    )

    migrate_parser = subparsers.add_parser(
        "add-treatment-principle-column",
        help="新增 ai_treatment_principle 字段",
    )
    migrate_parser.add_argument("--yes", action="store_true", help="确认修改数据表结构")

    delete_doctor_parser = subparsers.add_parser("delete-doctor", help="删除指定 doctor_id 的所有行数据")
    delete_doctor_parser.add_argument("doctor_id", type=int, help="医生 ID")
    delete_doctor_parser.add_argument("--yes", action="store_true", help="确认删除该医生的全部记录")

    clear_parser = subparsers.add_parser("clear", help="清空数据表")
    clear_parser.add_argument("--yes", action="store_true", help="确认清空整张表")

    add_column_parser = subparsers.add_parser("add-column", help="向已有表增加带类型默认值的列")
    add_column_parser.add_argument("column_name")
    add_column_parser.add_argument(
        "--type",
        dest="column_type",
        choices=("string", "integer", "bigint", "float", "boolean"),
        default="string",
    )
    add_column_parser.add_argument("--string-length", type=int, default=255)

    drop_column_parser = subparsers.add_parser("drop-column", help="从已有表删除列")
    drop_column_parser.add_argument("column_name")
    drop_column_parser.add_argument("--yes", action="store_true", help="确认删除数据表列")

    patient_parser = subparsers.add_parser("patient", help="按患者 ID 查询")
    patient_parser.add_argument("patient_id", type=int)
    patient_parser.add_argument("--limit", type=int, default=100)
    patient_parser.add_argument("--offset", type=int, default=0)

    inquiry_parser = subparsers.add_parser("inquiry", help="按问诊单 ID 查询")
    inquiry_parser.add_argument("inquiry_id")

    record_parser = subparsers.add_parser("record", help="按来源病历 ID 查询")
    record_parser.add_argument("source_record_id", type=int)
    return parser


def _print_json(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, default=str))


def _records_for_import(
    records: Iterable[dict[str, Any]], skipped_count: list[int], *, allow_no_ai_fields: bool = False
) -> Iterator[dict[str, Any]]:
    """默认只传递含 ai_ 字段的记录，显式允许时传递全部记录。"""
    for record in records:
        if allow_no_ai_fields or any(field.startswith("ai_") for field in record):
            yield record
            continue

        skipped_count[0] += 1
        print(f"[SKIP] order_sn={record.get('order_sn', '')}：病历不包含 ai_ 字段")


def main() -> None:
    """运行导入或查询命令."""
    args = build_parser().parse_args()
    """
PYTHONPATH=. python -m medical.data_utils.import_ai_medical_records import \
  --input medical/processed_data/doctor_677_朴炳奎/medical_records_labeled.jsonl \
  --batch-size 100 \
  --allow-no-ai
# 原始病历写入
    批量写入某医生数据到
PYTHONPATH=. python -m medical.data_utils.import_ai_medical_records import \
  --input medical/labeled_data/doctor_181_史大卓/medical_records_labeled.jsonl\
  --batch-size 100 \
  --allow-no-ai
    """
    repository = AIMedicalRecordRepository(
        db_manager,
        table_name=args.table_name,
    )

    if args.command == "import":
        skipped_count = [0]
        skipped_status_count = [0]
        repository.create_table()
        count = repository.batch_upsert_by_order_sn(
            _records_for_import(
                iter_jsonl(args.input), skipped_count, allow_no_ai_fields=args.allow_no_ai_fields
            ),
            batch_size=args.batch_size,
            skipped_status_count=skipped_status_count,
        )
        print(
            f"已写入或更新 {count} 条 AI 病例标注记录；"
            f"跳过 {skipped_count[0]} 条不含 ai_ 字段的记录；"
            f"因 status 跳过 {skipped_status_count[0]} 条病历；"
            f"其余 order_sn 已存在的记录已更新；数据表: {repository.table.name}"
        )
    elif args.command == "add-treatment-principle-column":
        if not args.yes:
            raise SystemExit("修改数据表结构需要显式添加 --yes")
        added = repository.add_ai_treatment_principle_column()
        if added:
            print(f"已为数据表 {repository.table.name} 新增字段 ai_treatment_principle")
        else:
            print(f"数据表 {repository.table.name} 已存在字段 ai_treatment_principle，无需修改")
    elif args.command == "delete-doctor":
        if not args.yes:
            raise SystemExit("删除指定 doctor_id 的全部记录需要显式添加 --yes")
        count = repository.delete_by_doctor_id(args.doctor_id)
        print(f"已删除数据表 {repository.table.name} 中 doctor_id={args.doctor_id} 的 {count} 行")
    elif args.command == "clear":
        if not args.yes:
            raise SystemExit("清空整张表需要显式添加 --yes")
        count = repository.clear()
        print(f"已清空数据表 {repository.table.name}，删除 {count} 行")
    elif args.command == "add-column":
        added = add_column_with_type_default(
            db_manager,
            repository.table.name,
            args.column_name,
            args.column_type,
            string_length=args.string_length,
        )
        action = "已新增" if added else "已存在，未修改"
        print(f"字段 {args.column_name} {action}；数据表: {repository.table.name}")
    elif args.command == "drop-column":
        if not args.yes:
            raise SystemExit("删除数据表列需要显式添加 --yes")
        dropped = drop_column(db_manager, repository.table.name, args.column_name)
        action = "已删除" if dropped else "不存在，未修改"
        print(f"字段 {args.column_name} {action}；数据表: {repository.table.name}")
    elif args.command == "patient":
        _print_json(repository.get_by_patient_id(args.patient_id, limit=args.limit, offset=args.offset))
    elif args.command == "inquiry":
        _print_json(repository.get_by_inquiry_id(args.inquiry_id))
    else:
        _print_json(repository.get_by_medical_record_id(args.source_record_id))


if __name__ == "__main__":
    main()
