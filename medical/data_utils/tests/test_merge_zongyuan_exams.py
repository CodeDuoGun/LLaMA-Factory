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

from medical.data_utils.raw_data_clear import clear_zongyuan_records as cleaner
from medical.data_utils.raw_data_clear import merge_zongyuan_exams as local
from medical.data_utils.snapshot_records import merge_zongyuan_exams as remote
from medical.data_utils.tests.snapshot_db import read_snapshots, snapshot_engine
from medical.data_utils.zongyuan_history import merge_exams


def test_cleaners_merge_once():
    record = pd.Series({"正文": "现病史：原文\n体格检查：检查甲\n辅助检查：检查乙\n初步诊断：其他"})
    for result in (
        cleaner.build_output_record(record, {}),
        cleaner.build_phase2_output_record(record, pd.DataFrame(), "刘根尚"),
    ):
        assert result["new_medical_history"] == "原文\n体格检查：检查甲\n辅助检查：检查乙"
        assert result["admin_face_describe"] == result["admin_report_describe"] == ""
        assert not merge_exams(result)


@pytest.mark.parametrize(
    ("body", "face", "report", "history"),
    [
        ("现病史：原文\n体格检查：正文甲\n辅助检查：正文乙", "列甲", "列乙", "原文\n体格检查：正文甲\n辅助检查：正文乙"),
        ("", "列甲", "列乙", "体格检查：列甲\n辅助检查：列乙"),
        ("体格检查：正文甲", None, "列乙", "体格检查：正文甲\n辅助检查：列乙"),
        ("", None, None, ""),
    ],
)
def test_exam_columns_are_independent_of_history(body, face, report, history):
    record = pd.Series({"正文": body, "体格检查": face, "辅助检查": report})
    for result in (
        cleaner.build_output_record(record, {}),
        cleaner.build_phase2_output_record(record, pd.DataFrame(), "刘根尚"),
    ):
        assert result["new_medical_history"] == history
        assert result["admin_face_describe"] == (face or "")
        assert result["admin_report_describe"] == (report or "")


def test_empty_history_and_duplicate_labels():
    assert merge_exams({"admin_report_describe": "辅助检查: 检查乙"}) == {
        "new_medical_history": "辅助检查：检查乙",
        "admin_report_describe": "",
    }
    record = {"new_medical_history": "原文\n体格检查: 检查甲", "admin_face_describe": "体格检查：检查甲"}
    assert merge_exams(record) == {"admin_face_describe": ""}
    assert not merge_exams({"admin_face_describe": None, "admin_report_describe": ""})


def test_local_files(tmp_path):
    processed = tmp_path / "processed_data"
    labeled = tmp_path / "labeled_data"
    source = {"doctor_id": "820", "admin_face_describe": "检查甲", "ai_new_medical_history": "AI"}
    records = [source, dict(source, doctor_id=168), dict(source, inquiry_method="图文问诊")]
    data = "\r\n".join(map(json.dumps, records)).encode()
    paths = [
        processed / "doctor_678_刘根尚/medical_records_ai.jsonl",
        labeled / "doctor_820_刘根尚/medical_records_labeled.jsonl",
    ]
    for path in paths:
        path.parent.mkdir(parents=True)
        path.write_bytes(data)
    assert local.run(processed, labeled) == 2
    assert all(p.read_bytes() == data for p in paths)
    assert not list(tmp_path.rglob("*.bak"))
    assert local.run(processed, labeled, apply=True) == 2
    assert local.run(processed, labeled, apply=True) == 0
    for path in paths:
        first, rest = path.read_bytes().split(b"\r\n", 1)
        assert json.loads(first) == dict(source, admin_face_describe="", new_medical_history="体格检查：检查甲")
        assert rest == data.split(b"\r\n", 1)[1]
        (backup,) = path.parent.glob("*总院检查合入现病史前*.bak")
        assert backup.read_bytes() == data


@pytest.fixture
def engine():
    engine = snapshot_engine(inquiry_method=None)
    model = remote.snapshot.snapshot_model(engine)
    with Session(engine) as session, session.begin():
        for i, (doctor, method, payload_doctor) in enumerate(
            [(820, "门诊", 820), (127, "门诊", None), (820, "视频问诊", 820), (820, "门诊", 168), (168, "门诊", 168)]
        ):
            raw = json.dumps({"doctor_id": payload_doctor, "admin_report_describe": "检查乙", "ps": [1]})
            session.add(model(id=i, doctor_id=doctor, order_sn=str(i), inquiry_method=method, payload=raw))
    yield engine
    engine.dispose()


def test_snapshot_batches_and_backup(engine, tmp_path):
    assert remote.run(engine, batch_size=1, backup_dir=tmp_path)["需修改"] == 2
    assert not list(tmp_path.iterdir())
    assert remote.run(engine, batch_size=1, backup_dir=tmp_path, apply=True)["已更新"] == 2
    assert remote.run(engine, backup_dir=tmp_path, apply=True)["已更新"] == 0
    payloads = read_snapshots(engine)
    assert all(p["ps"] == [1] for p in payloads)
    for payload in payloads[:2]:
        assert payload["new_medical_history"] == "辅助检查：检查乙"
        assert payload["admin_report_describe"] == ""
    assert all("new_medical_history" not in p for p in payloads[2:])
    (backup,) = tmp_path.glob("*.bak")
    assert len(backup.read_text(encoding="utf-8").splitlines()) == 2


def test_snapshot_batch_rollback(engine, tmp_path, monkeypatch):
    # 读取后将第二条门诊改为视频问诊。第二次更新应失败，并回滚第一条更新。
    pages = remote.snapshot.pages
    model = remote.snapshot.snapshot_model(engine)

    def change_during_read(*args, **kwargs):
        for batch in pages(*args, **kwargs):
            with Session(engine) as session, session.begin():
                session.get(model, 1).inquiry_method = "视频问诊"
            engine.updates.clear()  # 只统计本批合并，不计入模拟的并发修改。
            yield batch

    monkeypatch.setattr(remote.snapshot, "pages", change_during_read)
    original = read_snapshots(engine)
    with pytest.raises(remote.snapshot.ConcurrentChangeError):
        remote.run(engine, apply=True, backup_dir=tmp_path)
    assert len(engine.updates) == 2
    assert read_snapshots(engine) == original
