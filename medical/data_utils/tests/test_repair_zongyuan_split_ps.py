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

import pandas as pd
import pytest
from sqlalchemy.orm import Session

from medical.data_utils.snapshot_records import repair_zongyuan_split_ps as repair
from medical.data_utils.tests.snapshot_db import read_snapshots, snapshot_engine


def record(sn):
    return dict(
        doctor_id=820,
        patient_id=1,
        order_sn=sn,
        patient_appeal="test",
        inquiry_method="门诊",
        ps=[{"drug_process_name": "饮片", "drugs": [{"drug_name": name}]} for name in ("生姜", "干姜")],
    )


def write(path, *rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_label_and_rebuild(tmp_path, monkeypatch):
    rows = [record("label"), record("charge"), dict(record("blank"), patient_appeal=""), record("ambiguous")]
    label = dict(rows[0], ps=[{"drugs": [{"drug_name": "标注"}]}])
    processed = tmp_path / "medical/processed_data"
    path = processed / "doctor_820_刘根尚/medical_records_ai.jsonl"
    write(processed / "单药拆方问题数据.jsonl", *rows)
    write(path, *rows, record("other"))
    write(tmp_path / "medical/labeled_data/doctor_820_刘根尚/medical_records_labeled.jsonl", label)
    engine = snapshot_engine(label, *rows[1:])
    frame = pd.DataFrame(
        [
            {
                "处方号": "11",
                "_rx_no": "11",
                "费用类别": "中药费",
                "医院项目名称": name,
                "计价单位": "袋",
                "规格": "2g/袋",
                "数量": "14",
                "剂数": "7",
                "用法": "水煎服，自煎",
                "_settlement_date": None,
            }
            for name in ("生姜配方颗粒", "干姜")
        ]
    )
    monkeypatch.setattr(repair, "load_visits", lambda *args: {("820", "1", "charge"): frame})
    monkeypatch.setattr("medical.data_utils.clear_tool._doctor_drug_replacements", lambda d, n: {"生姜": "姜"})
    monkeypatch.setattr("medical.data_utils.clear_tool._load_drug_name_mapping", lambda path: {"姜": "生姜片"})
    before = path.read_bytes()
    repair.run(engine, root=tmp_path)
    assert not engine.updates and path.read_bytes() == before
    counts = repair.run(engine, root=tmp_path, apply=True)
    assert (counts["本地"], counts["快照"]) == (2, 1)
    local = [json.loads(line) for line in path.read_bytes().splitlines()]
    assert local[:4] == read_snapshots(engine)
    assert local[0] == label and local[2:] == [*rows[2:], record("other")]
    drug = local[1]["ps"][0]["drugs"][0]
    assert (drug["drug_name"], drug["unit"], drug["drug_num"]) == ("生姜片", "g", "4")
    assert local[1]["ps"][0]["decocting_method"] == "自煎"
    assert not repair.run(engine, root=tmp_path, apply=True)["本地"]
    assert len(engine.updates) == 1


def test_concurrent_snapshot_rolls_back_batch(tmp_path):
    rows = [record("first"), record("second")]
    engine = snapshot_engine(*rows)
    cols = repair.sync.snapshot_columns(engine)
    keys = [repair.sync.record_key(r) for r in rows]
    snapshots = repair.read_snapshots(engine, keys, cols)
    changes = {k: (r["ps"], r["ps"], snapshots[k][0][1], [{"new": True}]) for k, r in zip(keys, rows, strict=True)}
    model = repair.sync.snapshot.snapshot_model(engine)
    with Session(engine) as session, session.begin():
        session.get(model, 2).payload = json.dumps(dict(rows[1], notes="changed"))
    path = tmp_path / "records.jsonl"
    write(path, *rows)
    old = path.read_bytes()
    with pytest.raises(repair.sync.snapshot.ConcurrentChangeError):
        repair.apply_changes(engine, cols, [repair.FilePlan(path, old, b"new", 2, 2)], changes, tmp_path)
    assert path.read_bytes() == old and read_snapshots(engine) == [rows[0], dict(rows[1], notes="changed")]
