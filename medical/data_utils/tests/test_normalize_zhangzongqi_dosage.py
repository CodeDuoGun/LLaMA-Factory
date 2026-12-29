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
import re

import pytest

from medical.data_utils.raw_data_clear.normalize_zhangzongqi_dosage import normalize_dosage, process_file


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("14剂", "14"),
        ("20 剂", "20"),
        ("30付", "30"),
        (60, "60"),
        ("120", "120"),
        ("", "30"),
        (None, "30"),
        ("150剂", "150"),
        ("15剂", "30"),
        ("72片", "30"),
        ("2盒", "30"),
    ],
)
def test_normalize_dosage(value, expected):
    assert normalize_dosage(value) == expected


@pytest.mark.parametrize("dose", ["14", "20", "30", "60", "120", "150"])
def test_dosage_overrides_conflicting_usage(tmp_path, dose):
    path = tmp_path / "test.jsonl"
    ps = {"dosage": f"{dose}剂", "use_limit": "3_1_2", "usage_desc": "共3剂"}
    path.write_text(json.dumps({"doctor_id": 168, "ps": [ps]}), encoding="utf-8")
    process_file(path, apply=True)
    assert json.loads(path.read_text(encoding="utf-8"))["ps"] == [
        {"dosage": dose, "use_limit": f"{dose}_1_2", "usage_desc": f"共{dose}剂， 每日一剂，每日两次"}
    ]


def test_preview_apply_and_repeat(tmp_path):
    path = tmp_path / "test.jsonl"
    original = {
        "doctor_id": "168",
        "dosage": "outside",
        "ps": [{"dosage": "14剂", "drugs": [{"dosage": "keep"}]}, {"use_limit": "20_1_2"}],
    }
    empty = b'{"doctor_id":168,"ps":[]}'
    raw = json.dumps(original).encode() + b"\r\n\r\n" + empty
    path.write_bytes(raw)
    process_file(path)
    assert path.read_bytes() == raw
    assert list(tmp_path.iterdir()) == [path]

    process_file(path, apply=True)
    updated = path.read_bytes()
    assert updated.endswith(b"\r\n\r\n" + empty)
    for ps, n in zip(original["ps"], ("14", "30"), strict=True):
        ps.update(dosage=n, use_limit=f"{n}_1_2", usage_desc=f"共{n}剂， 每日一剂，每日两次")
    assert json.loads(updated.splitlines()[0]) == original

    process_file(path, apply=True)
    assert path.read_bytes() == updated
    (backup,) = tmp_path.glob("*.bak")
    assert re.fullmatch(r"张宗岐_处方剂数用法归一前_\d{8}_\d{6}_\d{6}_test\.jsonl\.bak", backup.name)
    assert backup.read_bytes() == raw
    assert backup.stat().st_mode & 0o077 == 0


def test_skip_types_in_mixed_record(tmp_path, capsys):
    path = tmp_path / "test.jsonl"
    skipped = [
        {"drug_process_name": "中成药", "dosage": "2盒", "use_limit": "72#", "usage_desc": "饭后服用"},
        {"drug_process_name": "保健品", "use_limit": "4盒 bid"},
        {"drug_process_name": " 西药 ", "dosage": "72片"},
    ]
    record = {"doctor_id": 168, "ps": [*skipped, {"drug_process_name": "饮片", "dosage": "14剂"}]}
    path.write_text(json.dumps(record), encoding="utf-8")
    process_file(path, apply=True)
    result = json.loads(path.read_text(encoding="utf-8"))["ps"]
    assert result[:3] == skipped
    assert result[3]["use_limit"] == "14_1_2"
    output = capsys.readouterr().out
    assert "跳过 3 张" in output
    assert "纳入归一 1 张" in output
    assert "待修改 1 条病历、1 张处方" in output


def test_only_skipped_prescriptions_do_not_trigger_write(tmp_path):
    path = tmp_path / "test.jsonl"
    raw = json.dumps({"doctor_id": 168, "ps": [{"drug_process_name": "西药"}]})
    path.write_text(raw, encoding="utf-8")
    process_file(path, apply=True)
    assert path.read_text(encoding="utf-8") == raw
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("invalid", ['{"doctor_id":677}', '{"doctor_id":168,"ps":[null]}', "{"])
def test_invalid_record_cancels_write(tmp_path, invalid):
    path = tmp_path / "test.jsonl"
    raw = '{"doctor_id":168,"ps":[{}]}\n' + invalid
    path.write_text(raw, encoding="utf-8")
    with pytest.raises(ValueError, match=r"test.jsonl:2"):
        process_file(path, apply=True)
    assert path.read_text(encoding="utf-8") == raw
    assert list(tmp_path.iterdir()) == [path]
