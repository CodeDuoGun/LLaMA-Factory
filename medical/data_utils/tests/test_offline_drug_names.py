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

from concurrent.futures import ThreadPoolExecutor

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


@pytest.fixture
def manual_db(tmp_path, monkeypatch):
    from medical.data_utils import db_manager

    manager = db_manager.DBManager(f"sqlite:///{tmp_path / 'manual.sqlite'}")
    monkeypatch.setattr(db_manager, "db_manager", manager)
    with manager.engine.begin() as conn:
        conn.exec_driver_sql(
            "CREATE TABLE mlops_drug_replace_name (doctor_id INTEGER NOT NULL, drug_name TEXT NOT NULL, "
            "replace_name TEXT NOT NULL, organization_id INTEGER NOT NULL, organization_name TEXT NOT NULL, "
            "created_by TEXT, updated_by TEXT)"
        )
        conn.exec_driver_sql(
            "INSERT INTO mlops_drug_replace_name (doctor_id, drug_name, replace_name, organization_id, organization_name)"
            " VALUES (?, ?, ?, 3, '南区')",
            [
                (168, "川断", "续断"),
                (168, "半夏", "清半夏"),
                (677, "半夏", "法半夏"),
                (168, "山芍", ""),
            ],
        )
    yield manager
    manager.close()


def test_manual_mapping_only_by_default(mapping_files, manual_db):
    excel, unmatched = mapping_files
    drugs = [{"drug_name": "川断"}, {"drug_name": "山芍"}, {"drug_name": "云苓"}]
    ps = {"drug_process_name": "饮片", "prescription_items": {"drugs": drugs}}
    clear_tool.map_offline_drug_names(ps, 168, mapping_path=excel.with_name("missing.xlsx"))
    assert [drug["drug_name"] for drug in drugs] == ["续断", "山芍", "云苓"]
    assert unmatched.read_text(encoding="utf-8").splitlines() == ["山芍 - doctor_id=168", "云苓 - doctor_id=168"]
    with manual_db.connection() as conn:
        rows = conn.exec_driver_sql(
            "SELECT drug_name FROM mlops_drug_replace_name WHERE replace_name = '' ORDER BY drug_name"
        ).all()
        assert rows == [("山芍",)]


@pytest.mark.parametrize("save_to_db", [False, True])
def test_registers_misses_in_only_one_destination(mapping_files, manual_db, save_to_db):
    excel, unmatched = mapping_files
    ps = {"drug_process_name": "饮片", "drugs": [{"drug_name": "川断"}, {"drug_name": "云苓"}]}
    clear_tool.map_offline_drug_names(ps, 168, mapping_path=excel, save_to_db=save_to_db)
    assert ps["drugs"][0]["drug_name"] == "续断"
    if save_to_db:
        assert not unmatched.exists()
    else:
        assert unmatched.read_text(encoding="utf-8") == "云苓 - doctor_id=168\n"
    with manual_db.connection() as conn:
        records = conn.exec_driver_sql(
            "SELECT replace_name FROM mlops_drug_replace_name WHERE doctor_id = 168 AND drug_name = '云苓'"
        ).all()
        assert records == ([("",)] if save_to_db else [])


def test_local_list_only_records_final_misses_with_online_mapping(mapping_files, manual_db):
    excel, unmatched = mapping_files
    _write_workbook(excel, ["药品名称", "药品别名"], ["丁香", ""], ["南沙参", "沙参"], ["山芍", ""])
    drugs = [{"drug_name": name} for name in ("丁香", "沙参", "山芍", "半夏", "云苓")]
    ps = {"drug_process_name": "饮片", "drugs": drugs}
    clear_tool.map_offline_drug_names(ps, 168, mapping_path=excel, order_sn="a", enable_online_mapping=True)
    assert [drug["drug_name"] for drug in drugs] == ["丁香", "南沙参", "山芍", "清半夏", "云苓"]
    assert unmatched.read_text(encoding="utf-8").splitlines() == ["清半夏 a doctor_id=168", "云苓 a doctor_id=168"]


@pytest.mark.parametrize("save_to_db", [False, True])
def test_master_name_without_manual_mapping_is_not_registered(mapping_files, manual_db, save_to_db):
    excel, unmatched = mapping_files
    _write_workbook(excel, ["药品名称", "药品别名"], ["烫水蛭", ""])
    ps = {"drug_process_name": "饮片", "drugs": [{"drug_name": "烫水蛭"}]}
    clear_tool.map_offline_drug_names(
        ps, 127, mapping_path=excel, enable_online_mapping=True, save_to_db=save_to_db
    )
    assert ps["drugs"] == [{"drug_name": "烫水蛭"}]
    assert not unmatched.exists()
    with manual_db.connection() as conn:
        assert not conn.exec_driver_sql("SELECT drug_name FROM mlops_drug_replace_name WHERE doctor_id = 127").all()


def test_local_misses_are_scoped_to_doctor(mapping_files, manual_db):
    excel, unmatched = mapping_files
    for doctor in (168, 168, 677):
        ps = {"drug_process_name": "饮片", "drugs": [{"drug_name": "云苓"}, {"drug_name": "云苓"}]}
        clear_tool.map_offline_drug_names(ps, doctor, mapping_path=excel, order_sn="a", enable_online_mapping=True)
    assert unmatched.read_text(encoding="utf-8").splitlines() == ["云苓 a doctor_id=168", "云苓 a doctor_id=677"]


@pytest.mark.parametrize("process", ["饮片", "颗粒", "粉剂", "膏方"])
def test_manual_then_online_only_registers_final_misses(mapping_files, manual_db, process):
    excel, unmatched = mapping_files
    _write_workbook(excel, ["药品名称", "药品别名"], ["浙贝", "川断"], ["续断片", "续断"], ["法半夏", ""])
    for doctor, expected in [(168, ["续断片", "清半夏"]), ("677", ["浙贝", "法半夏"])]:
        drugs = [{"drug_name": "川断"}, {"drug_name": "半夏（制）配方颗粒"}]
        ps = {"drug_process_name": process, "prescription_items": {"drugList": drugs}}
        clear_tool.map_offline_drug_names(
            ps, doctor, mapping_path=excel, order_sn="first", enable_online_mapping=True, save_to_db=True
        )
        assert [drug["drug_name"] for drug in drugs] == expected
    with manual_db.connection() as conn:
        rows = conn.exec_driver_sql(
            "SELECT doctor_id, drug_name FROM mlops_drug_replace_name WHERE replace_name = '' "
            "ORDER BY doctor_id, drug_name"
        ).all()
        assert rows == [(168, "山芍"), (168, "清半夏")]
    assert not unmatched.exists()


@pytest.mark.parametrize(("doctor", "org_id", "org_name"), [(820, 1, "总院"), ("403", 2, "西区"), (677, 3, "南区")])
def test_new_names_include_doctor_and_organization(mapping_files, manual_db, doctor, org_id, org_name):
    excel, _ = mapping_files
    for online in (False, True, True):
        ps = {"drug_process_name": "饮片", "drugs": [{"drug_name": "云苓"}, {"drug_name": "云苓"}]}
        clear_tool.map_offline_drug_names(
            ps, doctor, mapping_path=excel, enable_online_mapping=online, save_to_db=True
        )
    with manual_db.connection() as conn:
        rows = conn.exec_driver_sql(
            "SELECT doctor_id, organization_id, organization_name, replace_name "
            "FROM mlops_drug_replace_name WHERE drug_name = '云苓'"
        ).all()
        assert rows == [(int(doctor), org_id, org_name, "")]


def test_pending_rows_are_unique_and_manual_edits_take_effect(mapping_files, manual_db):
    excel, unmatched = mapping_files
    names = ["山芍", "云苓", "云苓", ""]
    ps = {"drug_process_name": "饮片", "drugs": [{"drug_name": name} for name in names]}
    for doctor in (168, "168", 677, 677):
        clear_tool.map_offline_drug_names(ps, doctor, mapping_path=excel, save_to_db=True)
        assert [drug["drug_name"] for drug in ps["drugs"]] == names

    with manual_db.engine.begin() as conn:
        rows = conn.exec_driver_sql(
            "SELECT doctor_id, drug_name FROM mlops_drug_replace_name WHERE replace_name = '' "
            "ORDER BY doctor_id, drug_name"
        ).all()
        assert rows == [(168, "云苓"), (168, "山芍"), (677, "云苓"), (677, "山芍")]
        conn.exec_driver_sql(
            "UPDATE mlops_drug_replace_name SET replace_name = '茯苓' WHERE doctor_id = 168 AND drug_name = '云苓'"
        )

    clear_tool.map_offline_drug_names(ps, 168, mapping_path=excel, save_to_db=True)
    assert [drug["drug_name"] for drug in ps["drugs"]] == ["山芍", "茯苓", "茯苓", ""]
    assert not unmatched.exists()


def test_concurrent_missing_drug_is_registered_once(mapping_files, manual_db):
    excel, _ = mapping_files

    def register(_):
        ps = {"drug_process_name": "饮片", "drugs": [{"drug_name": "云苓"}]}
        clear_tool.map_offline_drug_names(ps, 677, mapping_path=excel, enable_online_mapping=True, save_to_db=True)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(register, range(12)))
    with manual_db.connection() as conn:
        rows = conn.exec_driver_sql(
            "SELECT replace_name FROM mlops_drug_replace_name WHERE doctor_id = 677 AND drug_name = '云苓'"
        ).all()
        assert rows == [("",)]


@pytest.mark.parametrize("doctor", [None, "", "abc", 43])
def test_no_db_for_doctors_without_organization(mapping_files, manual_db, monkeypatch, doctor):
    excel, unmatched = mapping_files

    def unexpected(*args, **kwargs):
        pytest.fail("未配置机构的医生不应访问数据库")

    monkeypatch.setattr(manual_db, "connection", unexpected)
    ps = {"drug_process_name": "颗粒", "drugs": [{"drug_name": "川断"}, {"drug_name": "未知药"}]}
    clear_tool.map_offline_drug_names(ps, doctor, mapping_path=excel)
    assert ps["drugs"][0]["drug_name"] == "川断"
    assert not unmatched.exists()
    clear_tool.map_offline_drug_names(ps, doctor, mapping_path=excel, enable_online_mapping=True)
    assert ps["drugs"][0]["drug_name"] == "浙贝"
    assert "未知药" in unmatched.read_text(encoding="utf-8")


def test_conflicting_replacements_are_rejected(mapping_files, manual_db):
    excel, _ = mapping_files
    with manual_db.engine.begin() as conn:
        conn.exec_driver_sql(
            "INSERT INTO mlops_drug_replace_name VALUES (677, '半夏', '清半夏', 3, '南区', NULL, NULL)"
        )
    ps = {"drug_process_name": "饮片", "drugs": [{"drug_name": "半夏"}, {"drug_name": "未知药"}]}
    with pytest.raises(ValueError, match="冲突"):
        clear_tool.map_offline_drug_names(ps, 677, mapping_path=excel)
    with manual_db.connection() as conn:
        assert conn.exec_driver_sql("SELECT COUNT(*) FROM mlops_drug_replace_name").scalar_one() == 5


@pytest.mark.parametrize("process", ["西药", "中成药", "保健品", "", None])
def test_other_processes_are_untouched(mapping_files, manual_db, process):
    excel, unmatched = mapping_files
    ps = {"drug_process_name": process, "drugs": [{"drug_name": "川断"}, {"drug_name": "未知药"}]}
    clear_tool.map_offline_drug_names(ps, 820, mapping_path=excel, enable_online_mapping=True)
    assert [d["drug_name"] for d in ps["drugs"]] == ["川断", "未知药"]
    assert not unmatched.exists()


@pytest.mark.parametrize("doctor", [168, "677"])
def test_snapshot_skips_handwritten_doctors(doctor):
    from medical.data_utils.snapshot_records.update_snapshot_drug_names import drug_changes, process

    def unexpected(*args, **kwargs):
        pytest.fail("跳过的医生不应调用药名映射")

    ps = [{"drug_process_name": p, "drugs": [{"drug_name": "川断"}]} for p in ("饮片", "颗粒")]
    assert drug_changes({"doctor_id": doctor, "ps": ps}, "test", unexpected) == []
    assert drug_changes({"ps": ps}, "test", unexpected, row_doctor_id=doctor) == []
    assert drug_changes({"ps": [dict(p, doctor_id=doctor) for p in ps]}, "test", unexpected) == []
    assert process(None, "", (), ("test", doctor, "invalid"), True, unexpected) == "skipped"


def test_snapshot_maps_other_doctors(mapping_files, manual_db):
    from medical.data_utils.snapshot_records.update_snapshot_drug_names import drug_changes

    excel, _ = mapping_files
    ps = [{"drug_process_name": p, "drugs": [{"drug_name": "川断"}]} for p in ("饮片", "颗粒", "西药")]

    def mapper(prescription, **kwargs):
        clear_tool.map_offline_drug_names(prescription, mapping_path=excel, enable_online_mapping=True, **kwargs)

    changes = drug_changes({"doctor_id": 820, "ps": ps}, "test", mapper)
    assert changes == ["$.ps[0].drugs[0].drug_name", "浙贝", "$.ps[1].drugs[0].drug_name", "浙贝"]
