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


def test_doctor_override_and_only_unknown_names_are_logged(mapping_files):
    excel, unmatched = mapping_files
    drugs = [{"drug_name": name} for name in ("浙贝", "川断", "云苓", "全瓜蒌", "山芍", "山芍")]
    ps = {"drug_process_name": "饮片", "prescription_items": {"drugs": drugs}}
    clear_tool.map_offline_drug_names(ps, 168, mapping_path=excel, order_sn="first")
    assert [d["drug_name"] for d in drugs] == ["浙贝母", "浙贝", "茯苓", "瓜蒌", "山芍", "山芍"]
    clear_tool.map_offline_drug_names(
        {"drug_process_name": "颗粒", "drugs": drugs[-1:]}, 820, mapping_path=excel, order_sn="second"
    )
    assert unmatched.read_text(encoding="utf-8") == "山芍 first doctor_id=168\n"


@pytest.mark.parametrize("process", ["饮片", "颗粒"])
def test_doctor_mapping_overrides_master(mapping_files, tmp_path, monkeypatch, process):
    excel, unmatched = mapping_files
    path = tmp_path / "h.xlsx"
    _write_workbook(path, ["原药名", "替换药名", "doctor_id"], ["川断", "续断", 168], ["川断", "通用", None])
    monkeypatch.setattr(clear_tool, "H_DRUG_MAPPING_PATH", path)
    for doctor, expected in [(168, "续断"), ("168", "续断"), (677, "浙贝"), (None, "浙贝")]:
        ps = {"drug_process_name": process, "drugs": [{"drug_name": "川断"}]}
        clear_tool.map_offline_drug_names(ps, doctor, mapping_path=excel)
        assert ps["drugs"][0]["drug_name"] == expected
    assert not unmatched.exists()


@pytest.mark.parametrize("process", ["西药", "中成药", "保健品", "", None])
def test_other_processes_are_untouched(mapping_files, process):
    excel, unmatched = mapping_files
    ps = {"drug_process_name": process, "drugs": [{"drug_name": "川断"}, {"drug_name": "未知药"}]}
    clear_tool.map_offline_drug_names(ps, 820, mapping_path=excel)
    assert [d["drug_name"] for d in ps["drugs"]] == ["川断", "未知药"]
    assert not unmatched.exists()


@pytest.mark.parametrize("doctor", [168, "677"])
def test_snapshot_maps_both_handwritten_doctors(mapping_files, doctor, tmp_path, monkeypatch):
    from medical.data_utils.update_snapshot_drug_names import drug_changes

    excel, _ = mapping_files
    path = tmp_path / "snapshot_h.xlsx"
    _write_workbook(path, ["原药名", "替换药名", "doctor_id"], ["川断", "续断片", doctor])
    monkeypatch.setattr(clear_tool, "H_DRUG_MAPPING_PATH", path)
    ps = [{"drug_process_name": p, "drugs": [{"drug_name": "川断"}]} for p in ("饮片", "颗粒", "西药")]

    def mapper(prescription, **kwargs):
        clear_tool.map_offline_drug_names(prescription, mapping_path=excel, **kwargs)

    changes = drug_changes({"doctor_id": doctor, "ps": ps}, "test", mapper)
    assert changes == ["$.ps[0].drugs[0].drug_name", "续断片", "$.ps[1].drugs[0].drug_name", "续断片"]


@pytest.mark.parametrize(
    ("doctor", "expected"),
    [
        (168, ["地黄", "清半夏", "白人参", "黄芩片", "生石膏"]),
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


def test_h_mapping_ignores_rows_without_doctor_id(mapping_files, tmp_path, monkeypatch):
    excel, unmatched = mapping_files
    path = tmp_path / "h.xlsx"
    _write_workbook(path, ["doctor_id", "替换药名", "原药名"], [None, "清半夏", "半夏"], [677, "法半夏", "半夏"])
    monkeypatch.setattr(clear_tool, "H_DRUG_MAPPING_PATH", path)
    assert clear_tool._load_h_drug_mapping(path) == {("半夏", "677"): "法半夏"}
    for doctor, expected in [(677, "法半夏"), (718, "半夏"), (None, "半夏")]:
        ps = {"drug_process_name": "饮片", "drugs": [{"drug_name": "半夏"}]}
        clear_tool.map_offline_drug_names(ps, doctor, mapping_path=excel)
        assert ps["drugs"][0]["drug_name"] == expected
    assert unmatched.read_text(encoding="utf-8") == "半夏 - doctor_id=718\n"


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
