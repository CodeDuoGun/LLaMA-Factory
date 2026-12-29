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

"""历史快照 ORM 映射及分页、并发更新条件."""

import os
from functools import lru_cache
from getpass import getpass

from sqlalchemy import URL, Column, MetaData, Table, Text, cast, create_engine, inspect, literal, select, tuple_
from sqlalchemy.dialects.mysql import BINARY
from sqlalchemy.orm import Session, registry


TABLE = "mlops_external_history_record_snapshot"
DB = "mlops_history_snapshot"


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


class ConcurrentChangeError(RuntimeError):
    """快照已变更，不能基于旧内容继续写入."""


def unique_key(engine):
    schema = inspect(engine)
    primary = schema.get_pk_constraint(TABLE)["constrained_columns"]
    if primary:
        return primary
    required = {c["name"] for c in schema.get_columns(TABLE) if not c["nullable"]}
    for index in schema.get_indexes(TABLE):
        cols = index["column_names"]
        # 部分唯一索引不保证整张表的唯一性。
        if index.get("dialect_options", {}).get("sqlite_where") is not None:
            continue
        if index["unique"] and cols and required.issuperset(cols):
            return cols
    # SQLite 的表级唯一约束不一定出现在 get_indexes() 中。
    for constraint in schema.get_unique_constraints(TABLE):
        cols = constraint["column_names"]
        if cols and required.issuperset(cols):
            return cols
    raise RuntimeError("没有主键或非空唯一索引，拒绝按非唯一字段更新")


@lru_cache(maxsize=8)
def snapshot_model(engine):
    """按实际表结构映射，保留 payload 的原始文本用于并发校验."""
    table = Table(TABLE, MetaData(), Column("payload", Text), autoload_with=engine)
    keys = list(table.primary_key) or [table.c[name] for name in unique_key(engine)]

    class Snapshot:
        pass

    registry().map_imperatively(Snapshot, table, primary_key=keys)
    return Snapshot


def original_payload(engine, column, raw):
    """MySQL 按字节比较原文，不受大小写、空格和排序规则影响."""
    if engine.dialect.name in {"mysql", "mariadb"}:
        return cast(column, BINARY) == cast(literal(raw), BINARY)
    return column == raw


def pages(engine, model, keys, fields, batch_size, *, doctors=None, limit=None):
    """按唯一键游标读取；每批关闭读取会话后再交给调用方处理."""
    order = [getattr(model, name) for name in keys]
    query = select(*(getattr(model, name) for name in fields)).order_by(*order)
    if doctors is not None:
        query = query.where(model.doctor_id.in_(doctors))
    last = None
    while limit is None or limit > 0:
        size = min(batch_size, limit) if limit is not None else batch_size
        page = query.limit(size)
        if last is not None:
            # 与排序一致，复合键按元组整体比较，而不是要求每一列分别更大。
            cursor = order[0] > last[0] if len(keys) == 1 else tuple_(*order) > tuple_(*last)
            page = page.where(cursor)
        with Session(engine) as session:
            rows = session.execute(page).mappings().all()
        if not rows:
            break
        # 即使后续过滤掉整批记录，也必须推进到最后一条已扫描的键。
        last = tuple(rows[-1][key] for key in keys)
        yield rows
        if limit is not None:
            limit -= len(rows)
