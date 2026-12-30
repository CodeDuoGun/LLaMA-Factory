# Copyright 2026 The LlamaFactory team.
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
import sys
from argparse import Namespace

import pandas as pd
import pytest

from medical.data_utils.raw_data_clear import clear_zongyuan_records as zy
from medical.data_utils.raw_data_clear import reprocess_zongyuan_ps as rebuild


@pytest.fixture(autouse=True)
def offline(tmp_path, monkeypatch):
    monkeypatch.setattr(zy, "REVIEW_DIR", tmp_path / "review")
    monkeypatch.setattr(
        "medical.data_utils.clear_tool._doctor_drug_replacements", lambda doctor, names: {"生姜": "姜"}
    )
    monkeypatch.setattr(
        "medical.data_utils.clear_tool._load_drug_name_mapping", lambda path: {"姜": "生姜片", "生姜": "生姜"}
    )


def charge(visit, number, date="2026-01-01", refund="否"):
    return [visit, number, date, "中药费", "生姜", 10, 1, "克", refund]


@pytest.mark.parametrize("target", [["--doctorname", "测试医生"], ["--all-doctors"]])
def test_latest_charge_file_for_single_and_all_doctors(tmp_path, monkeypatch, target):
    visits = [["1", "101", "201", "测试", "", "", "", "", "就诊类型复诊\n主诉：测试", "2026-01-01"]]
    pd.DataFrame(visits, columns=zy.PHASE2_RECORD_REQUIRED_COLUMNS).assign(就诊时间="2026-01-01", 门诊号="X").to_excel(
        tmp_path / "测试医生-门诊病历-20260101-1108.xlsx", index=False
    )
    for end, number in [("20261203", "22"), ("1108", "11")]:
        pd.DataFrame([charge(1, number)], columns=zy.PHASE2_PRESCRIPTION_REQUIRED_COLUMNS).assign(
            门诊号="X", 患者姓名="测试"
        ).to_excel(tmp_path / f"测试医生-门诊收费明细-20260101-{end}.xlsx", index=False)
    monkeypatch.setattr(sys, "argv", ["clean", *target, "--source-dir", str(tmp_path), "--output-dir", str(tmp_path)])
    path = tmp_path / "doctor_二期总院_测试医生/medical_records_ai.jsonl"
    path.parent.mkdir()
    path.write_bytes(b'{"patient_id":201, "order_sn":"101", "ps":[], "notes":  42}\r\n')
    before = path.read_bytes()
    zy.process_records(zy.parse_args())
    assert path.read_bytes() == before and not list(tmp_path.rglob("*.bak"))
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--apply"])
    zy.process_records(zy.parse_args())
    (backup,) = tmp_path.rglob("*.bak")
    assert backup.read_bytes() == before
    assert path.read_bytes().endswith(b', "notes":  42}\r\n')
    zy.process_records(zy.parse_args())
    assert len(list(tmp_path.rglob("*.bak"))) == 1
    result = json.loads(path.read_text(encoding="utf-8"))
    assert result["notes"] == 42
    assert result["order_sn"] == "101"
    assert [p["order_sn"] for p in result["ps"]] == ["22"]


@pytest.mark.parametrize(
    ("dates", "sizes"),
    [
        ([None, "无效"], [2]),
        (["2026-01-01", None], [2]),
        (["2026-01-01", "2026-01-02"], [1, 1]),
    ],
)
def test_grouping_without_row_number_fallback(dates, sizes):
    frame = pd.DataFrame([charge("1", "11", day) for day in dates], columns=zy.PHASE2_PRESCRIPTION_REQUIRED_COLUMNS)
    ps = zy.phase2_build_prescriptions(zy.prepare_phase2_prescription_data(frame))
    assert [len(p["drugs"]) for p in ps] == sizes
    assert all(p["order_sn"] == "11" for p in ps)


def test_skip_full_record_and_report_once(tmp_path, monkeypatch):
    review = tmp_path / "review"
    monkeypatch.setattr(zy, "REVIEW_DIR", review)
    args = Namespace(
        doctorname="测试",
        record_file=tmp_path / "records.xlsx",
        prescription_file=tmp_path / "charges.xlsx",
        output=tmp_path / "result.jsonl",
        batchsize=3,
        apply=True,
        limit=0,
    )
    visits = [[i, i + 100, i + 200, "测试", "", "", "", "", "主诉：测试", "2026-01-01"] for i in (1, 2, 3)]
    rows = [
        charge(1, "11"),
        charge(1, None),
        charge(1, "  "),
        charge(2, None, refund="是"),
        charge(2, "22"),
        charge(3, "33"),
        charge(3, "33", "2026-01-02"),
        charge(3, "33", None),
    ]
    pd.DataFrame(visits, columns=zy.PHASE2_RECORD_REQUIRED_COLUMNS).assign(就诊时间="2026-01-01", 门诊号="X").to_excel(
        args.record_file, index=False
    )
    pd.DataFrame(rows, columns=zy.PHASE2_PRESCRIPTION_REQUIRED_COLUMNS).assign(门诊号="X", 患者姓名="测试").to_excel(
        args.prescription_file, index=False
    )
    originals = [{"order_sn": str(i + 100), "patient_id": str(i + 200), "ps": []} for i in (1, 2, 3)]
    args.output.write_text("".join(json.dumps(r) + "\n" for r in originals), encoding="utf-8")
    zy.process_phase2_records(args)
    first, result, last = map(json.loads, args.output.read_text(encoding="utf-8").splitlines())
    assert first == originals[0] and last == originals[2]
    assert result["order_sn"] == "102" and result["ps"][0]["order_sn"] == "22"
    (missing,) = review.glob("*/处方号为空.jsonl")
    issue = json.loads(missing.read_text(encoding="utf-8"))
    assert (issue["就诊ID"], issue["patient_id"], issue["order_sn"]) == ("1", "201", "101")
    assert len(issue["收费明细"]) == 3 and issue["record"]["正文"] == "主诉：测试"
    conflict = missing.with_name("结算日期归属不明.jsonl")
    assert json.loads(conflict.read_text(encoding="utf-8"))["order_sn"] == "103"

    original = {"order_sn": "101", "patient_id": "201", "ps": [{"order_sn": "old"}]}
    args.output.write_text(json.dumps(original), encoding="utf-8")
    issues = []
    before, after, total, changed = rebuild.prepare_file(
        args.output, args.record_file, args.prescription_file, issues=issues
    )
    assert before == after and total == 1 and changed == 0
    assert len(issues) == 1 and issues[0]["record"] == original


def test_body_visit_only_uses_complete_current_sections():
    body = "上次就诊时间：2025-01-01\n就诊时间：2026-01-01\n主诉：甲\n就诊时间：2026-01-02\n主诉：乙\n现病史：丙"
    assert zy.body_visit({"正文": body}) == pd.Timestamp("2026-01-02")
    assert pd.isna(zy.body_visit({"正文": "上次就诊时间：2025-01-01"}))
    with pytest.raises(zy.PrescriptionGroupingError, match="正文多就诊时间"):
        zy.body_visit({"正文": body.replace("主诉：甲", "主诉：甲\n现病史：丁")})
    with pytest.raises(zy.PrescriptionGroupingError, match="正文多就诊时间"):
        zy.body_visit({"正文": body.replace("现病史：丙", "")})
    with pytest.raises(zy.PrescriptionGroupingError, match="正文多就诊时间"):
        zy.body_visit({"正文": body.replace("主诉：乙", "主诉：")})


def test_visit_day_and_patient_must_both_match():
    records = pd.DataFrame(
        [
            {
                "病人ID": "7",
                "病历ID": i,
                "就诊ID": "9",
                "就诊时间": "2026-01-01 08:00",
                "正文": f"就诊时间：2026-01-0{i}\n主诉：甲\n现病史：乙",
            }
            for i in (1, 2)
        ]
    )
    charges = pd.DataFrame(
        [charge("9", "11"), charge("9", "12", "2026-01-02"), charge("9", "13")],
        columns=zy.PHASE2_PRESCRIPTION_REQUIRED_COLUMNS,
    )
    charges["患者ID"] = ["7", "7", "8"]
    charges["项目开单时间"] = "2026-01-03"
    frame = zy.prepare_phase2_prescription_data(charges)
    targets = {("7", str(i)): {"doctor_id": 820} for i in (1, 2)}
    issues = []
    result = zy.plan_prescriptions(records, frame, "刘根尚", targets, 1, issues)
    assert not issues
    assert [ps[0]["order_sn"] for ps, _ in result.values()] == ["11", "12"]
    records.loc[1, "正文"] = "就诊时间：2026-01-01 16:30\n主诉：乙"
    assert not zy.plan_prescriptions(records, frame, "刘根尚", {("7", "1"): {}}, 1, issues)
    assert issues[0]["异常原因"] == "处方归属不明确"
    records.loc[1, "正文"] = "主诉：乙"
    assert not zy.plan_prescriptions(records, frame, "刘根尚", targets, 1, [])
    records.loc[1, "正文"] = "上次就诊时间：2026-01-02"
    issues = []
    assert set(zy.plan_prescriptions(records, frame, "刘根尚", targets, 1, issues)) == {("7", "1")}
    assert issues[0]["异常原因"] == "主诉现病史双空"


def test_patient_identity_and_day_are_not_guessed():
    row = {"门诊号": "A", "患者姓名": "测试", "身份证号": "123"}
    frame = pd.DataFrame([{**row, "_settlement_date": pd.Timestamp("2026-01-02").date()}])
    key = ("1", "7", pd.Timestamp("2026-01-01").date())
    with pytest.raises(zy.PrescriptionGroupingError, match="患者身份无法确认"):
        zy.matching_charges(row, key, frame, {("1", "A", "测试"): {"7", "8"}})
    with pytest.raises(zy.PrescriptionGroupingError, match="就诊日与结算日不一致"):
        zy.matching_charges(row, key, frame, {("1", "A", "测试"): {"7"}})
    with pytest.raises(zy.PrescriptionGroupingError, match="患者ID不一致"):
        zy.matching_charges(row, key, frame.assign(病人ID="8"), {})


@pytest.mark.parametrize("reverse", [False, True])
def test_split_mixed_fees_before_cleaning(reverse):
    rows = [charge(1, n) for n in ("11", "11", "11", "11", "12", "12", "13")]
    frame = pd.DataFrame(rows, columns=zy.PHASE2_PRESCRIPTION_REQUIRED_COLUMNS)
    frame["费用类别"] = ["西药费", "中药费", "中成药费", "中药费", "西药费", "中成药费", "西药费"]
    frame["医院项目名称"] = ["西药甲", "生姜", "中成药甲", "干姜", "西药乙", "中成药乙", "西药丙"]
    frame["用法"] = ["外用", "水煎服，自煎", "口服", "水煎服，自煎", "外用", "口服", "口服"]
    frame["医嘱备注"] = ["甲", "乙", "丙", "乙", "", "", ""]
    frame["剂数"] = [3, 7, 5, 7, 2, 3, 1]
    prepared = zy.prepare_phase2_prescription_data(frame.iloc[::-1] if reverse else frame)
    ps, _ = zy.clean_visit_ps(prepared, 820, "101")
    by_id = {p["prescription_order_id"]: p for p in ps}
    assert len(ps) == len(by_id) == 6
    assert set(by_id) == {"11_1", "11_2", "11_3", "12_1", "12_2", 13}
    assert [by_id[k]["drug_process_name"] for k in ("11_1", "11_2", "11_3", "12_1", "12_2")] == [
        "饮片",
        "中成药",
        "西药",
        "中成药",
        "西药",
    ]
    assert {d["drug_name"] for d in by_id["11_1"]["drugs"]} == {"生姜片", "干姜"}
    assert by_id["11_1"]["decocting_method"] == "自煎"
    for k, route, note, limit in [
        ("11_1", "水煎服", "乙", "7"),
        ("11_2", "口服", "丙", "5"),
        ("11_3", "外用", "甲", "3"),
    ]:
        p = by_id[k]
        assert (p["order_sn"], p["usage_type"], p["doctor_advice"], p["use_limit"]) == ("11", route, note, limit)
    assert [p["prescription_order_id"] for p in zy.phase2_build_prescriptions(prepared)] == list(by_id)


def test_clean_ps_uses_manual_then_master_and_merges_equivalent_formulas():
    rows = [charge(1, "11"), charge(1, "12")]
    frame = pd.DataFrame(rows, columns=zy.PHASE2_PRESCRIPTION_REQUIRED_COLUMNS)
    frame["医院项目名称"] = "生姜（测试）配方颗粒"
    frame["规格"] = "2g/袋"
    frame["计价单位"] = "袋"
    frame["数量"] = [14, 6]
    frame["剂数"] = [7, 3]
    frame["用法"] = ["水煎服，自煎", "水煎服，机械煎药（150ml*3）"]
    ps, misses = zy.clean_visit_ps(zy.prepare_phase2_prescription_data(frame), 820, "101")
    assert not misses and len(ps) == 1
    assert ps[0]["dosage"] == "10" and ps[0]["decocting_method"] == "自煎"
    drug = ps[0]["drugs"][0]
    assert (drug["drug_name"], drug["drug_num"], drug["unit"]) == ("生姜片", "4", "g")
    frame["用法"] = ["制膏", "打粉"]
    ps, _ = zy.clean_visit_ps(zy.prepare_phase2_prescription_data(frame), 820, "101")
    assert [p["drug_process_name"] for p in ps] == ["膏方", "粉剂"]
