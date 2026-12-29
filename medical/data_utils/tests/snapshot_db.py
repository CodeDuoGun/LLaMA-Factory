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


"""使用独立的 SQLite 内存库验证快照脚本的实际读写."""

import json

from sqlalchemy import Column, Integer, MetaData, String, Table, Text, create_engine, event, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from medical.data_utils.snapshot_records import snapshot_orm


def snapshot_engine(*payloads, **columns):
    """默认仅包含必需列，可按需补充问诊方式、患者等独立列."""
    engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    table = Table(
        snapshot_orm.TABLE,
        MetaData(),
        Column("id", Integer, primary_key=True),
        Column("order_sn", String),
        Column("doctor_id", Integer),
        Column("payload", Text),
        *(Column(name, String) for name in columns),
    )
    table.create(engine)
    model = snapshot_orm.snapshot_model(engine)
    with Session(engine) as session, session.begin():
        for payload in payloads:
            session.add(
                model(
                    order_sn=payload["order_sn"],
                    doctor_id=payload["doctor_id"],
                    payload=json.dumps(payload),
                    **columns,
                )
            )

    engine.updates = []

    @event.listens_for(engine, "before_execute")
    def track_updates(conn, clauseelement, multiparams, params, execution_options):
        if clauseelement.is_update:
            engine.updates.append(clauseelement)

    return engine


def read_snapshots(engine):
    model = snapshot_orm.snapshot_model(engine)
    with Session(engine) as session:
        return [json.loads(raw) for raw in session.scalars(select(model.payload).order_by(model.id))]
