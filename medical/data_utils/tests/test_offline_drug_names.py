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

import pytest
from openpyxl import Workbook

from medical.data_utils import clear_tool


def _write_workbook(path, *rows):
    workbook = Workbook()
    for row in rows:
        workbook.active.append(row)
    workbook.save(path)


@pytest.fixture
def mapping_files(tmp_path, monkeypatch):
    excel = tmp_path / "drugs.xlsx"
    _write_workbook(excel, ["药品名称", "药品别名"], ["浙贝", "川断"])
    unmatched = tmp_path / "unmatched.txt"
    monkeypatch.setattr(clear_tool, "UNMATCHED_DRUG_NAMES_PATH", unmatched)
    return excel, unmatched


def test_main_mapping_precedes_h_and_only_unknown_names_are_logged(mapping_files):
    excel, unmatched = mapping_files
    drugs = [{"drug_name": name} for name in ("浙贝", "川断", "云苓", "全瓜蒌", "山芍", "山芍")]
    ps = {"drug_process_name": "饮片", "prescription_items": {"drugs": drugs}}
    clear_tool.map_offline_drug_names(ps, 168, mapping_path=excel, order_sn="first")
    assert [d["drug_name"] for d in drugs] == ["浙贝", "浙贝", "茯苓", "瓜蒌", "山芍", "山芍"]
    clear_tool.map_offline_drug_names({"drugs": drugs[-1:]}, 820, mapping_path=excel, order_sn="second")
    assert unmatched.read_text(encoding="utf-8") == "山芍 first doctor_id=168\n"


@pytest.mark.parametrize(
    ("doctor", "expected"),
    [
        (168, ["地黄", "清半夏", "白人参", "黄芩", "生石膏"]),
        (677, ["地黄", "法半夏", "人参", "黄芩片", "生石膏"]),
        (820, ["生地", "半夏", "白人参", "黄芩", "石膏"]),
        (403, ["生地", "半夏", "白人参", "黄芩片", "石膏"]),
        (718, ["生地", "半夏", "白人参", "黄芩片", "生石膏"]),
    ],
)
def test_h_names_are_scoped_to_doctor(mapping_files, doctor, expected):
    excel, unmatched = mapping_files
    names = ["生地", "半夏", "白人参", "黄芩", "生石膏"]
    drugs = [{"drug_name": name} for name in names]
    ps = {"drug_process_name": "饮片", "drugs": drugs}
    clear_tool.map_offline_drug_names(ps, doctor, mapping_path=excel)
    assert [d["drug_name"] for d in drugs] == expected
    missing = [name for name, result in zip(names, expected, strict=True) if name == result]
    assert unmatched.read_text(encoding="utf-8").splitlines() == [f"{name} - doctor_id={doctor}" for name in missing]


def test_h_mapping_uses_headers_and_prefers_doctor_over_default(mapping_files, tmp_path, monkeypatch):
    excel, unmatched = mapping_files
    path = tmp_path / "h.xlsx"
    _write_workbook(path, ["doctor_id", "替换药名", "原药名"], [None, "清半夏", "半夏"], [677, "法半夏", "半夏"])
    monkeypatch.setattr(clear_tool, "H_DRUG_MAPPING_PATH", path)
    for doctor, expected in [(677, "法半夏"), (718, "清半夏")]:
        ps = {"drug_process_name": "饮片", "drugs": [{"drug_name": "半夏"}]}
        clear_tool.map_offline_drug_names(ps, doctor, mapping_path=excel)
        assert ps["drugs"][0]["drug_name"] == expected
    assert not unmatched.exists()


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([["原药名", "替换药名"]], "缺少"),
        ([["原药名", "替换药名", "doctor_id"], ["半夏", "法半夏", "abc"]], "格式错误"),
        ([["原药名", "替换药名", "doctor_id"], ["半夏", "法半夏", 677], ["半夏", "清半夏", "677"]], "冲突"),
    ],
)
def test_invalid_h_mapping_is_rejected(tmp_path, rows, message):
    path = tmp_path / "h.xlsx"
    _write_workbook(path, *rows)
    with pytest.raises(ValueError, match=message):
        clear_tool._load_h_drug_mapping(path)
