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


import json
from types import SimpleNamespace

import pytest
from sqlalchemy import Column, Integer, MetaData, String, Table, Text, UniqueConstraint, create_engine, select
from sqlalchemy.orm import Session

from medical.data_utils import ai_medical_records as records
from medical.data_utils.db_manager import DBManager
from medical.data_utils.snapshot_records import snapshot_orm as snapshot
from medical.data_utils.snapshot_records import update_snapshot_drug_names as drugs
from medical.data_utils.tests.snapshot_db import read_snapshots, snapshot_engine


def test_schema_changes_preserve_rows_and_defaults():
    db = DBManager("sqlite://")
    try:
        assert db.ping()
        table = Table("demo", MetaData(), Column("id", Integer, primary_key=True))
        db.create_table(table)
        db.insert("demo", {"id": 1})
        for kind, default in records.COLUMN_TYPE_DEFAULTS.items():
            assert records.add_column_with_type_default(db, "demo", "value", kind)
            assert not records.add_column_with_type_default(db, "demo", "value", kind)
            assert db.select("demo") == [{"id": 1, "value": default}]
            assert records.drop_column(db, "demo", "value")
            assert not records.drop_column(db, "demo", "value")
            assert db.select("demo") == [{"id": 1}]
    finally:
        db.close()


@pytest.mark.parametrize("nullable", [False, True])
def test_snapshot_composite_unique_key(nullable):
    engine = create_engine("sqlite://")
    table = Table(
        snapshot.TABLE,
        MetaData(),
        Column("doctor_id", Integer, nullable=False),
        Column("order_sn", String, nullable=nullable),
        Column("payload", Text),
        UniqueConstraint("doctor_id", "order_sn"),
    )
    table.create(engine)
    if nullable:
        with pytest.raises(RuntimeError, match="非空唯一索引"):
            snapshot.snapshot_model(engine)
        return
    model = snapshot.snapshot_model(engine)
    keys = snapshot.unique_key(engine)
    pairs = [(127, "b"), (127, "c"), (820, "a"), (820, "b")]
    with Session(engine) as session, session.begin():
        for doctor, order in reversed(pairs):
            session.add(model(doctor_id=doctor, order_sn=order, payload="{}"))
    batches = snapshot.pages(engine, model, keys, keys, 2, limit=3)
    assert [(row.doctor_id, row.order_sn) for batch in batches for row in batch] == pairs[:3]


def test_snapshot_drug_retry_uses_latest_payload(tmp_path):
    raw = {
        "order_sn": "test",
        "doctor_id": 820,
        "ps": [{"drug_process_name": "饮片", "drugs": [{"drug_name": "川断"}]}],
    }
    engine = snapshot_engine(raw)
    model = snapshot.snapshot_model(engine)
    with Session(engine) as session:
        row = session.execute(select(model.order_sn, model.doctor_id, model.payload)).one()

    def mapper(ps, **kwargs):
        ps["drugs"][0]["drug_name"] = "续断"

    assert drugs.process(engine, model, {"id": 1}, row, False, mapper) == "would_update"
    assert not engine.updates
    with Session(engine) as session, session.begin():
        session.get(model, 1).payload = json.dumps({**raw, "note": "concurrent"})
    with pytest.raises(snapshot.ConcurrentChangeError):
        drugs.process(engine, model, {"id": 1}, row, True, mapper)
    retry = tmp_path / "retry.jsonl"
    retry.write_text(json.dumps({"key": {"id": 1}}), encoding="utf-8")
    args = SimpleNamespace(
        retry_file=retry, batch_size=1, workers=1, apply=True, failure_file=tmp_path / "failed.jsonl"
    )
    assert drugs.run(engine, args, mapper) == 0
    raw["ps"][0]["drugs"][0]["drug_name"] = "续断"
    assert read_snapshots(engine) == [{**raw, "note": "concurrent"}]
