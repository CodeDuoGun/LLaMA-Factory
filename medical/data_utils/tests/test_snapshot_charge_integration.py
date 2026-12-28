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

from unittest.mock import MagicMock

import pytest
from openpyxl import Workbook

from medical.data_utils.snapshot_records import update_snapshot_prescription_ps as script
from medical.data_utils.tests.test_update_snapshot_prescription_ps import (
    read_records,
    record,
    snapshot_engine,
    write_records,
)


def write_sheet(path, *rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    book = Workbook()
    for row in rows:
        book.active.append(row)
    book.save(path)


def setup_run(tmp_path, monkeypatch, raw):
    doctor = str(raw["doctor_id"])
    folder = f"doctor_{doctor}_{script.DOCTORS[doctor]}"
    inputs = tmp_path / "processed" / folder / "medical_records_ai.jsonl"
    write_records(tmp_path / "labeled" / folder / "medical_records_labeled.jsonl")
    write_records(inputs, raw)
    mapper = MagicMock()
    monkeypatch.setattr(script, "snapshot_columns", lambda engine: set())
    monkeypatch.setattr(script, "map_offline_drug_names", mapper)
    args = script.parse_args(["--doctor", doctor, "--apply"])
    args.processed_dir = tmp_path / "processed"
    args.labeled_dir = tmp_path / "labeled"
    args.data_dir = tmp_path
    args.failure_file = tmp_path / "failed.jsonl"
    return args, inputs, snapshot_engine(raw), mapper


@pytest.mark.parametrize("other_date_rx", [False, True])
def test_west_matches_visit_date_and_keeps_reissued_charge(tmp_path, monkeypatch, other_date_rx, capsys):
    header = "门诊号 处方号 证件号 剂数 频次 用法 开嘱时间 项目名称 单量 单位 规格 煎法 分类名称 收费标志 数量"
    row = ["501", "11", "TEST", 1, "每日一次", "水煎服", "2026-10-01", "生姜", 2, "g", "", "自煎", "中草药费"]
    write_sheet(
        tmp_path / "二期西区/史大卓.xlsx",
        ["报表"],
        ["报表"],
        ["报表"],
        header.split(),
        [*row, "正常", 2],
        [*row, "被红冲", -2],
        [*row, "正常", 2],
        ["501", "22", *row[2:6], "2026-10-02", *row[7:], "正常", 2],
    )
    drug = {"drug_name": "生姜", "drug_num": 2, "unit": "g"}
    rx = {"prescription_order_id": 11, "drug_process_name": "饮片", "drugs": [drug, drug]}
    raw = {**record("501", doctor=181), "created_at": "2026-10-01", "inquiry_method": "门诊", "ps": [rx]}
    if other_date_rx:
        raw["ps"].append({**rx, "prescription_order_id": 22, "drugs": [drug]})
    args, inputs, engine, mapper = setup_run(tmp_path, monkeypatch, raw)
    counts = script.run(args, engine)
    if other_date_rx:
        # One missing prescription must prevent even the first prescription from being mapped.
        assert counts == {"missing_prescription": 1}
        output = capsys.readouterr().out
        assert "order_sn=501" in output and "处方号=22" in output
        assert "处方表未匹配=1" in output and "跳过 1 条，失败 0 条" in output
        assert read_records(inputs) == [raw]
        mapper.assert_not_called()
        engine.begin.assert_not_called()
        assert not args.failure_file.exists()
    else:
        assert counts["updated"] == 1 and not counts["merged_prescriptions"]
        assert read_records(inputs)[0]["ps"][0]["drugs"] == [drug]
        assert script.run(args, engine)["unchanged"] == 1
        engine.begin.assert_called_once()


def test_general_hospital_uses_encounter_for_dose_and_excludes_refunds(tmp_path, monkeypatch):
    root = tmp_path / "二期总院"
    write_sheet(
        root / "刘根尚-门诊病历-202610.xlsx",
        "就诊ID 病历ID 病人ID 患者姓名 患者性别 挂号年龄 身份证号 移动电话 正文 病历书写时间".split(),
        ["891", "601", "1", "TEST", "", "", "", "", "测试", "2026-10-01"],
        ["892", "601", "2", "TEST", "", "", "", "", "测试", "2026-10-01"],
    )
    write_sheet(
        root / "刘根尚-门诊收费明细-202610.xlsx",
        "就诊ID 处方号 结算时间 费用类别 医院项目名称 数量 剂数 计价单位 退费标识 规格 用法".split(),
        ["891", "11", "2026-10-01", "中药费", "生姜", 14, 7, "片", "否", "2.5g/片", "水煎服，自煎"],
        ["891", "11", "2026-10-01", "中药费", "生姜", 14, 7, "片", "是", "7g/片", "外用"],
        ["892", "11", "2026-10-01", "中药费", "生姜", 14, 7, "片", "否", "3g/片", "外用"],
    )
    drug = {"drug_name": "生姜", "drug_num": "2", "unit_name": "片"}
    rx = {"prescription_order_id": 11, "drug_process_name": "饮片", "prescription_items": {"drugs": [drug]}}
    raw = {**record("601"), "inquiry_method": "门诊", "ps": [rx]}
    args, inputs, engine, _ = setup_run(tmp_path, monkeypatch, raw)
    assert script.run(args, engine)["updated"] == 1
    updated = read_records(inputs)[0]["ps"][0]
    assert updated["usage_type"] == "水煎服"
    assert updated["prescription_items"]["drugs"] == [{"drug_name": "生姜", "drug_num": "5", "unit_name": "g"}]
    assert script.run(args, engine)["unchanged"] == 1
    engine.begin.assert_called_once()


@pytest.mark.parametrize("mode", ["--dry-run", "--apply"])
def test_general_skips_missing_and_refunded_prescriptions(tmp_path, monkeypatch, mode):
    root = tmp_path / "二期总院"
    write_sheet(
        root / "刘根尚-门诊病历-202610.xlsx",
        "就诊ID 病历ID 病人ID 患者姓名 患者性别 挂号年龄 身份证号 移动电话 正文 病历书写时间".split(),
        ["891", "601", "1", "TEST", "", "", "", "", "测试", "2026-10-01"],
    )
    write_sheet(
        root / "刘根尚-门诊收费明细-202610.xlsx",
        "就诊ID 处方号 结算时间 费用类别 医院项目名称 数量 剂数 计价单位 退费标识 规格 用法".split(),
        ["891", "11", "2026-10-01", "中药费", "生姜", 14, 7, "片", "是", "2.5g/片", "水煎服"],
        ["892", "11", "2026-10-01", "中药费", "生姜", 14, 7, "片", "否", "3g/片", "外用"],
    )
    rx = {"prescription_order_id": 11, "drug_process_name": "饮片", "drugs": [{"drug_name": "生姜"}]}
    raw = {**record("601"), "ps": [rx]}
    args, inputs, engine, mapper = setup_run(tmp_path, monkeypatch, raw)
    args.apply = mode == "--apply"
    args.dry_run = mode == "--dry-run"
    assert script.run(args, engine) == {"missing_prescription": 1}
    mapper.assert_not_called()
    engine.begin.assert_not_called()
    assert read_records(inputs) == [raw] and not args.failure_file.exists()
