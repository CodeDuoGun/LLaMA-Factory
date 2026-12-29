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

"""将总院门诊快照中的体格检查与辅助检查合入现病史，默认只预览."""

import argparse
import json
import os
import sys
from collections import Counter
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

from sqlalchemy import func, update
from sqlalchemy.orm import Session


ROOT = Path(__file__).resolve().parents[3]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from medical.data_utils.snapshot_records import snapshot_orm as snapshot  # noqa: E402
from medical.data_utils.zongyuan_history import DOCTOR_IDS, is_zongyuan_outpatient, merge_exams  # noqa: E402


def run(engine, *, apply=False, batch_size=200, backup_dir=ROOT / "medical/data"):
    """分批将总院门诊快照中的体格检查和辅助检查合入现病史.

    预览和写入使用相同的筛选、合并规则。仅在正式写入且有变更时创建备份。
    每批独立提交；若某批失败，之前已提交的批次不会回滚。

    Args:
        engine: 连接历史快照库的 SQLAlchemy 引擎，由调用方负责释放。
        apply: False 只统计，True 先备份原值再更新快照表的 payload。
        batch_size: 每批最多读取的快照数，包含跳过和无需修改的记录。
        backup_dir: 存放本次运行的 JSONL 原值备份的目录。

    Returns:
        按快照行计数的 Counter。“扫描”包含“跳过”和无需修改的记录；
        “需修改”包含已提交的记录，“已更新”只统计成功提交的记录。

    Raises:
        ValueError: 批大小无效、快照 JSON 无法解析或待合并字段类型异常。
        RuntimeError: 表中没有主键或所有列均非空的唯一索引。
        snapshot.ConcurrentChangeError: 更新未恰好命中一行，本批回滚并停止执行。
    """
    if batch_size < 1:
        raise ValueError("批大小必须为正整数")

    # keys 同时决定分页顺序和写回时的行定位。优先用主键，否则使用非空唯一索引，
    # 避免同一订单对应多条快照，或复合键中的 NULL 使分页比较失效。
    keys = snapshot.unique_key(engine)
    model = snapshot.snapshot_model(engine)
    # 医生、订单和问诊方式也可能在读取后改变。将这些独立列的原值加入更新条件，
    # 即使 payload 没变，也不会把旧的合并结果写给归属已改变的记录。
    guards = ["doctor_id", "order_sn"]
    if hasattr(model, "inquiry_method"):
        guards.append("inquiry_method")
    fields = list(dict.fromkeys([*keys, *guards]))
    counts = Counter()
    backup = None
    with ExitStack() as stack:
        for rows in snapshot.pages(engine, model, keys, [*fields, "payload"], batch_size, doctors=DOCTOR_IDS):
            pending = []
            for row in rows:
                counts["扫描"] += 1
                raw = row["payload"]
                record = json.loads(raw) if raw else None
                # SQL 只按总院医生 ID 初筛。再核对表列与正文中的医生、问诊方式，
                # 排除线上问诊；两处都缺少问诊方式时才按订单号兼容旧数据。
                if not isinstance(record, dict) or not is_zongyuan_outpatient(
                    record, doctor_id=row["doctor_id"], method=row.get("inquiry_method"), order_sn=row["order_sn"]
                ):
                    counts["跳过"] += 1
                    continue
                # 保留 record 供备份，changes 只含需写回的现病史和需清空的检查字段。
                # 已合并或没有检查内容而无需修改的记录不计入“跳过”。
                changes = merge_exams(record)
                if changes:
                    pending.append((row, record, changes))
            counts["需修改"] += len(pending)
            if not apply or not pending:
                continue

            # 第一个有变更的批次才创建文件，后续批次共用。排他创建避免覆盖旧备份，
            # 0o600 限制病历原文的访问权限，ExitStack 在正常结束或异常退出时关闭文件。
            if backup is None:
                backup_dir.mkdir(parents=True, exist_ok=True)
                path = backup_dir / f"总院快照_检查合入现病史前_{datetime.now():%Y%m%d_%H%M%S_%f}.jsonl.bak"
                backup = stack.enter_context(
                    open(path, "x", encoding="utf-8", opener=lambda name, flags: os.open(name, flags, 0o600))
                )
                print(f"快照原值备份：{path}", flush=True)
            for row, record, changes in pending:
                # 恢复时按 key 定位快照。before 保存原值（包括显式 null），
                # absent 记录原本不存在的键，恢复时应删除这些键而不是写入 null。
                entry = {
                    "key": {k: row[k] for k in keys},
                    "before": {k: record[k] for k in changes if k in record},
                    "absent": [k for k in changes if k not in record],
                }
                print(json.dumps(entry, ensure_ascii=False, default=str), file=backup)
            # 先将本批原值刷入磁盘再开启写事务。备份可能包含随后回滚的批次，
            # 因而备份行数不能当作“已更新”行数。
            backup.flush()
            os.fsync(backup.fileno())

            with Session(engine) as session, session.begin():
                for row, _, changes in pending:
                    # JSON_SET 只更新指定字段，路径和文本都用绑定参数。filter_by 会把空值转为 IS NULL。
                    pairs = [part for key, value in changes.items() for part in (f"$.{key}", value)]
                    statement = (
                        update(model)
                        .filter_by(**{key: row[key] for key in fields})
                        .where(snapshot.original_payload(engine, model.payload, row["payload"]))
                        .values(payload=func.json_set(model.payload, *pairs))
                        .execution_options(synchronize_session=False)
                    )
                    # 同时校验原始快照和独立列。任一行未恰好更新一次就回滚本批。
                    if session.execute(statement).rowcount != 1:
                        raise snapshot.ConcurrentChangeError("快照发生变化，本批已回滚，请重新预览")
            # 退出事务上下文且提交成功后，才把本批计入“已更新”。
            counts["已更新"] += len(pending)
            print(dict(counts), flush=True)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=200)
    parser.add_argument("--backup-dir", type=Path, default=ROOT / "medical/data")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="仅统计，不写库（默认）")
    mode.add_argument("--apply", action="store_true", help="备份后分批更新快照")
    args = parser.parse_args()
    engine = snapshot.snapshot_engine(1)
    try:
        counts = run(engine, apply=args.apply, batch_size=args.batch_size, backup_dir=args.backup_dir)
        print("执行完成" if args.apply else "预览，未写库", dict(counts))
    finally:
        engine.dispose()


if __name__ == "__main__":
    """
    # 预览
python medical/data_utils/snapshot_records/merge_zongyuan_exams.py --dry-run

# 正式写库
python medical/data_utils/snapshot_records/merge_zongyuan_exams.py \
    --apply \
    --batch-size 200
    """
    main()
