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


"""批量规范历史快照处方药名。默认预演；--apply 写库；--retry-file 仅重试失败行。"""

import argparse
import json
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from functools import partial
from getpass import getpass
from itertools import islice
from pathlib import Path

from sqlalchemy import URL, create_engine, inspect

TABLE = "mlops_external_history_record_snapshot"
DB = "mlops_history_snapshot"
SNAPSHOT_COLUMNS = "order_sn, doctor_id, payload"
SKIPPED_DOCTOR_IDS = {"677", "168"}  # 朴炳奎、张宗岐


def drug_changes(payload, order_sn, mapper, *, row_doctor_id=None):
    """返回 MySQL JSON_REPLACE 的路径和值，不重建处方或序列化整份病历。"""
    changes = []
    record_doctor_id = payload.get("doctor_id")
    if any(str(value).strip() in SKIPPED_DOCTOR_IDS for value in (record_doctor_id, row_doctor_id)):
        return changes
    ps = payload.get("ps")
    if ps is None:
        return changes
    if not isinstance(ps, list):
        raise ValueError("invalid_ps")
    for i, prescription in enumerate(ps):
        # 旧快照可能只在表列中存放医生 ID，优先保留处方和病历已有的值。
        doctor_id = next(
            (value for value in (prescription.get("doctor_id"), record_doctor_id, row_doctor_id)
             if value is not None and str(value).strip().lower() not in {"", "none", "null"}),
            None,
        )
        if str(doctor_id).strip() in SKIPPED_DOCTOR_IDS:
            continue
        process = str(prescription.get("drug_process_name") or "").strip()
        if process not in {"饮片", "颗粒"}:
            continue
        items = prescription.get("prescription_items")
        groups = [("drugs", prescription.get("drugs"))]
        if isinstance(items, dict):
            groups.extend((f"prescription_items.{k}", items.get(k)) for k in ("drugs", "drugList", "items"))
        elif items:
            groups.append(("prescription_items", items))
        for field, drugs in groups:
            if not drugs:
                continue
            if not isinstance(drugs, list):
                raise ValueError("invalid_drugs")
            before = [drug.get("drug_name") for drug in drugs]
            mapper(
                {"drug_process_name": process, "drugs": drugs},
                doctor_id=doctor_id,
                order_sn=str(order_sn),
            )
            for j, (old, drug) in enumerate(zip(before, drugs, strict=True)):
                if old != drug.get("drug_name"):
                    changes.extend((f"$.ps[{i}].{field}[{j}].drug_name", drug["drug_name"]))
    return changes


def unique_key(engine):
    schema = inspect(engine)
    primary = schema.get_pk_constraint(TABLE)["constrained_columns"]
    if primary:
        return primary
    required = {c["name"] for c in schema.get_columns(TABLE) if not c["nullable"]}
    for index in schema.get_indexes(TABLE):
        cols = index["column_names"]
        if index["unique"] and cols and required.issuperset(cols):
            return cols
    raise RuntimeError("没有主键或非空唯一索引，拒绝按非唯一字段更新")


def batches(engine, keys, columns, args):
    if args.retry_file:
        with args.retry_file.open(encoding="utf-8") as source:
            for_batch = (json.loads(line)["key"] for line in source if line.strip())
            while batch := list(islice(for_batch, args.batch_size)):
                if any(set(key) != set(keys) or any(v is None for v in key.values()) for key in batch):
                    raise ValueError("失败文件的唯一键与当前表不一致")
                yield [(key, None) for key in batch]
        return

    last = ()
    remaining = args.limit
    while remaining is None or remaining > 0:
        size = min(remaining, args.batch_size) if remaining is not None else args.batch_size
        marks = ", ".join(["%s"] * len(keys))
        where = f"WHERE ({columns}) > ({marks})" if last else ""
        sql = f"SELECT {columns}, {SNAPSHOT_COLUMNS} FROM {TABLE} {where} ORDER BY {columns} LIMIT %s"
        with engine.connect() as conn:
            rows = conn.exec_driver_sql(sql, (*last, size)).all()
        if not rows:
            return
        last = tuple(rows[-1][: len(keys)])
        yield [(dict(zip(keys, row[: len(keys)], strict=True)), row[len(keys) :]) for row in rows]
        if remaining is not None:
            remaining -= len(rows)


class ConcurrentChangeError(RuntimeError):
    pass


def process(engine, where, params, row, apply, mapper):
    if row is None:
        with engine.connect() as conn:
            row = conn.exec_driver_sql(f"SELECT {SNAPSHOT_COLUMNS} FROM {TABLE} WHERE {where}", params).one()
    order_sn, row_doctor_id, raw = row
    if str(row_doctor_id).strip() in SKIPPED_DOCTOR_IDS:
        return "skipped"
    if raw is None:
        return "unchanged"
    changes = drug_changes(json.loads(raw), order_sn, mapper, row_doctor_id=row_doctor_id)
    if not changes:
        return "unchanged"
    if not apply:
        return "would_update"
    # 逐行事务，快照已被其他进程修改时拒绝覆盖，交给重试重新读取。
    marks = ", ".join(["%s"] * len(changes))
    sql = f"UPDATE {TABLE} SET payload = JSON_REPLACE(payload, {marks}) WHERE {where} AND BINARY payload = BINARY %s"
    with engine.begin() as conn:
        if conn.exec_driver_sql(sql, (*changes, *params, raw)).rowcount != 1:
            raise ConcurrentChangeError
    return "updated"


def run(engine, args, mapper):
    keys = unique_key(engine)
    quote = engine.dialect.identifier_preparer.quote_identifier
    columns = ", ".join(map(quote, keys))
    where = " AND ".join(f"{quote(k)} = %s" for k in keys)
    counts = Counter()
    args.failure_file.parent.mkdir(parents=True, exist_ok=True)
    print(f"唯一键={keys} 写库={args.apply} 失败文件={args.failure_file}", flush=True)
    with (
        open(args.failure_file, "x", encoding="utf-8", opener=lambda p, f: os.open(p, f, 0o600)) as failed,
        ThreadPoolExecutor(max_workers=args.workers) as pool,
    ):
        for batch in batches(engine, keys, columns, args):
            jobs = {}
            for key, row in batch:
                params = tuple(key[k] for k in keys)
                jobs[pool.submit(process, engine, where, params, row, args.apply, mapper)] = key
            for job in as_completed(jobs):
                try:
                    counts[job.result()] += 1
                except Exception as exc:
                    counts["failed"] += 1
                    # 不记录原始异常文本，SQLAlchemy 异常可能含整份病历。
                    error = {"key": jobs[job], "error": type(exc).__name__}
                    code = getattr(getattr(exc, "orig", None), "args", ())
                    if code and isinstance(code[0], int):
                        error["mysql_code"] = code[0]
                    print(json.dumps(error, ensure_ascii=False, default=str), file=failed, flush=True)
            print(f"累计 {counts.total()} 条：{dict(counts)}", flush=True)
    return 1 if counts["failed"] else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", "--batchsize", type=int, default=200, help="每批读取行数")
    parser.add_argument("--workers", type=int, default=4, help="并行线程数")
    parser.add_argument("--apply", action="store_true", help="实际写入 MySQL")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--limit", type=int, help="仅扫描前 N 行")
    group.add_argument("--retry-file", type=Path, help="从失败 JSONL 重新读取数据库中的最新记录")
    parser.add_argument(
        "--failure-file", type=Path, default=Path(f"snapshot_failed_{datetime.now():%Y%m%d_%H%M%S_%f}.jsonl")
    )
    args = parser.parse_args()
    if min(args.batch_size, args.workers) < 1 or (args.limit is not None and args.limit < 1):
        parser.error("批大小、线程数和扫描上限必须为正整数")

    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from medical.data_utils.clear_tool import (
        DEFAULT_DRUG_MAPPING_PATH,
        _load_drug_name_mapping,
        map_offline_drug_names,
    )

    if not _load_drug_name_mapping(DEFAULT_DRUG_MAPPING_PATH):
        raise RuntimeError("药名映射表为空")
    engine = snapshot_engine(args.workers)
    try:
        return run(engine, args, partial(map_offline_drug_names, save_to_db=args.apply))
    finally:
        engine.dispose()


def snapshot_engine(workers):
    """为历史快照维护脚本创建连接池，不在日志中显示病历参数."""
    url = URL.create(
        "mysql+pymysql",
        username=DB,
        password=os.getenv("SNAPSHOT_DB_PASSWORD") or getpass("快照库密码: "),
        host="rm-2zekg03m6u683105x.mysql.cn-beijing.rds.aliyuncs.com",
        port=3306,
        database=DB,
        query={"charset": "utf8mb4"},
    )
    return create_engine(
        url,
        pool_size=workers,
        max_overflow=0,
        pool_pre_ping=True,
        hide_parameters=True,
        connect_args={"connect_timeout": 10, "read_timeout": 60, "write_timeout": 60},
    )


if __name__ == "__main__":
    """
    1. 先预演 100 条，不写数据库
    python medical/data_utils/update_snapshot_drug_names.py \
    --batch-size 100 \
    --workers 4 \
    --limit 70000
    2. 全表正式执行
    python medical/data_utils/update_snapshot_drug_names.py \
    --batch-size 500 \
    --workers 8 \
    --failure-file snapshot_failed.jsonl \
    --apply
    3. 单独重试失败记录
    python medical/data_utils/update_snapshot_drug_names.py \
    --retry-file snapshot_failed.jsonl \
    --failure-file snapshot_retry_failed.jsonl \
    --workers 4 \
    --apply
    """
    
    raise SystemExit(main())
