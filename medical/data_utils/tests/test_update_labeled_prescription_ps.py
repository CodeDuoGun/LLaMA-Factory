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

"""Regression tests for prescription classification and duplicate dose totals."""

import json
from collections import Counter
from copy import deepcopy

import pytest
from openpyxl import load_workbook

from medical.data_utils import update_labeled_prescription_ps as updater
from medical.data_utils.raw_data_clear import backfill_prescription_order_id as backfill


def prescription(n, **changes):
    return {
        "drug_process_name": "饮片",
        "usage_type": "内服",
        "use_limit": f"{n}_2",
        "usage_desc": f"共{n}剂，每日两次",
        "dosage": "",
        "drugs": [{"drug_name": "白术", "drug_num": 10}, {"drug_name": "陈皮", "drug_num": 6}],
        **changes,
    }


@pytest.mark.parametrize("dry_run", [True, False])
def test_handwritten_export_without_mapping(tmp_path, monkeypatch, dry_run):
    def unexpected(*args, **kwargs):
        pytest.fail("关闭映射后不应匹配主药品表")

    monkeypatch.setattr(updater, "map_offline_drug_names", unexpected)
    monkeypatch.setattr(updater, "HANDWRITTEN_DRUG_MAPPING", {677: False, 168: False})
    export_dir = tmp_path / "medical" / "data"
    monkeypatch.setattr(updater, "HANDWRITTEN_DRUG_EXPORT_DIR", export_dir)
    path = tmp_path / "input.jsonl"
    output = tmp_path / "out.jsonl"
    records = [
        {"doctor_id": 677, "ps": [prescription(7), prescription(7, drug_process_name="中成药", drugs=[{"drug_name": "排除"}])]},
        {"doctor_id": "677", "ps": [prescription(7, drug_process_name="颗粒", drugs=[
            {"drug_name": " 白术 "}, {"drug_name": "甘草"}, {"drug_name": " "},
        ])]},
        {"doctor_id": 168, "ps": [prescription(7, prescription_items={"drugs": [{"drug_name": "黄芪"}]})]},
    ]
    path.write_text("\n".join(map(json.dumps, records)), encoding="utf-8")
    assert updater.process_prescription_file(path, output, dry_run=dry_run) == (3, 3)
    assert output.exists() == (not dry_run)
    for doctor, expected in [(677, ["白术", "陈皮", "甘草"]), (168, ["黄芪"])]:
        book = load_workbook(export_dir / f"{doctor}_drugs.xlsx", read_only=True)
        try:
            assert list(book.active.values) == [("drug_name",), *((name,) for name in sorted(expected))]
        finally:
            book.close()


def test_handwritten_master_mapping_per_doctor(tmp_path, monkeypatch):
    calls = []

    def mapper(ps, *, doctor_id, apply_doctor_filter, order_sn):
        assert not apply_doctor_filter
        calls.append((doctor_id, ps["drug_process_name"]))
        ps["drugs"][0]["drug_name"] = "映射后"

    monkeypatch.setattr(updater, "map_offline_drug_names", mapper)
    monkeypatch.setattr(updater, "HANDWRITTEN_DRUG_EXPORT_DIR", tmp_path)
    assert updater.HANDWRITTEN_DRUG_MAPPING[677] and updater.HANDWRITTEN_DRUG_MAPPING[168]
    key = ("168", "sample")
    labeled = updater.LabeledRecord(
        key=key, doctor_id=168, order_sn="sample", path=tmp_path / "input.jsonl", line_number=1,
        ps=[prescription(7, drug_process_name=kind) for kind in ("饮片", "颗粒", "保健品")],
    )
    monkeypatch.setitem(updater.HANDWRITTEN_DRUG_MAPPING, 677, False)
    other = updater.LabeledRecord(
        key=("677", "other"), doctor_id=677, order_sn="other", path=tmp_path / "other.jsonl", line_number=1,
        ps=[prescription(7)],
    )
    updates = updater.build_update_plan({key: labeled, other.key: other}, {})
    assert calls == [(168, "饮片"), (168, "颗粒")]
    assert [p["drugs"][0]["drug_name"] for p in updates[0].ps] == ["映射后", "映射后", "白术"]
    assert (tmp_path / "677_drugs.xlsx").is_file()
    assert not (tmp_path / "168_drugs.xlsx").exists()


@pytest.mark.parametrize("method", ["视频问诊", "图文问诊", "线上问诊", "极速问诊"])
def test_online_method_keeps_separate_prescriptions_without_zx(method, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("线上问诊不应读取线下收费表")

    monkeypatch.setattr(updater, "_filter_west_reversals", unexpected)
    monkeypatch.setattr(updater, "convert_granule_doses", unexpected)
    ps = [prescription(7, prescription_order_id=123, decocting_method="制膏") for _ in range(2)]
    result = updater.format_labeled_prescriptions(
        ps, doctor_id=177, order_sn="1234", inquiry_method=method, merge_duplicates=True
    )
    assert [(p["prescription_order_id"], p["drug_process_name"]) for p in result] == [(123, "饮片")] * 2


def test_inquiry_method_overrides_prefix_and_preserves_legacy_routing():
    assert not updater.is_online_inquiry(" 门诊 ", "ZX001")
    assert updater.is_online_inquiry(None, "ZX001")
    assert not updater.is_online_inquiry("", "123")
    with pytest.raises(ValueError, match="inquiry_method"):
        updater.is_online_inquiry("未知方式", "ZX001")


@pytest.mark.parametrize("identity", ["id", "order_sn"])
def test_shared_order_number_requires_distinct_online_sources(tmp_path, monkeypatch, identity):
    path = tmp_path / "doctor_177_张文彭" / "medical_records_labeled.jsonl"
    path.parent.mkdir()
    (tmp_path / "张文彭.xlsx").touch()
    first = prescription(7, prescription_order_id=123)
    second = prescription(7, prescription_order_id=123, drugs=[{"drug_name": "三七粉", "drug_num": 3}])
    record = {"order_sn": "12345", "inquiry_method": "视频问诊", "ps": [first, second]}
    source = [{**second, identity: "2"}, {**first, identity: "1"}]

    def prepare(*args, **kwargs):
        return json.dumps(record).encode(), json.dumps({**record, "ps": source}).encode(), 1, 0

    monkeypatch.setattr(backfill.reprocess_xiqu_ps, "prepare_file", prepare)
    _, lines, stats = backfill.prepare_backfill(path, tmp_path, tmp_path)
    assert json.loads(lines[0])["ps"] == record["ps"]
    assert stats["线上共享处方号组"] == 1

    record["ps"] = [first, first]
    with pytest.raises(ValueError, match="一一对应"):
        backfill.prepare_backfill(path, tmp_path, tmp_path)
    record.update(order_sn="ZX123", inquiry_method="门诊", ps=[first, second])
    with pytest.raises(ValueError, match="重复组合"):
        backfill.prepare_backfill(path, tmp_path, tmp_path)


@pytest.mark.parametrize(
    "doctor,method,expected", [(181, "制膏", "膏方"), ("177", "打粉", "粉剂"), (820, "制膏", "饮片")]
)
def test_western_district_process(doctor, method, expected):
    result = updater.format_labeled_prescriptions(
        [prescription(7, decocting_method=method)], doctor_id=doctor, order_sn="sample"
    )
    assert result[0]["drug_process_name"] == expected


def test_merge_keeps_first_id_and_frequency(monkeypatch, capsys):
    logs = []
    monkeypatch.setattr(updater.logger, "info", logs.append)
    first = prescription(14, prescription_order_id=123)
    second = prescription(16, use_limit="")
    second["drugs"].reverse()
    second["drugs"][0]["drug_num"] = "6.0"
    original = [first, second, prescription(7, dosage="7剂")]
    stats = Counter()
    kwargs = dict(doctor_id=181, order_sn="sample", stats=stats, merge_duplicates=True, preview_location="input:1")
    result = updater.format_labeled_prescriptions(original, **kwargs)
    assert len(result) == 1
    assert result[0]["prescription_order_id"] == 123
    assert [d["drug_num"] for d in result[0]["drugs"]] == [10, 6]
    assert result[0]["dosage"] == "37"
    assert result[0]["usage_desc"] == "共37剂，每日两次"
    assert result[0]["use_limit"] == "37_2"
    assert stats["合并组"] == 1
    assert updater.format_labeled_prescriptions(result, **kwargs) == result
    assert not any("第1组" in line or "第1张" in line for line in logs)
    text = capsys.readouterr().out
    assert text.count("[处方处理明细]") == 1
    assert "红冲前" not in text and "红冲后" not in text
    assert "处方数=3 -> 1" in text and "'use_limit': '37_2'" in text


@pytest.mark.parametrize("merge", [False, True])
def test_preview_separates_original_reversal_and_final(monkeypatch, capsys, merge):
    original = [prescription(14, prescription_order_id=number, decocting_method="自煎") for number in (0, 102)]
    prepared = deepcopy(original)
    prepared[0]["prescription_order_id"] = 101
    prepared[0]["drugs"] *= 2
    active = deepcopy(prepared)
    active[0]["drugs"] = active[0]["drugs"][:2]
    monkeypatch.setattr(updater, "_filter_west_reversals", lambda *args, **kwargs: active)
    updater.format_labeled_prescriptions(
        prepared, doctor_id=181, order_sn="sample", original_ps=original, preview_location="input:2",
        merge_duplicates=merge,
    )
    text = capsys.readouterr().out
    before, rest = text.split("红冲前 ps：")
    charged, rest = rest.split("红冲后 ps：")
    net, final = rest.split("最终处理后 ps：")
    assert "处方号=0 " in before and "处方号=101 " in charged
    assert charged.count("白术 10") == 3 and net.count("白术 10") == 2
    assert "'use_limit': '28_2'" not in net
    assert final.count("白术 10") == (1 if merge else 2)
    if merge:
        assert "{'dosage': '28', 'usage_desc': '共28剂，每日两次', 'use_limit': '28_2', 'decocting_method': '自煎'}" in final
    else:
        assert final.count("'use_limit': '14_2'") == 2


def test_preview_fully_reversed(monkeypatch, capsys):
    monkeypatch.setattr(updater, "_filter_west_reversals", lambda *args, **kwargs: [])
    updater.format_labeled_prescriptions([prescription(7)], doctor_id=181, order_sn="sample", preview_location="input:3")
    text = capsys.readouterr().out
    assert "处方数=1 -> 0" in text
    assert text.count("无处方") == 2


@pytest.mark.parametrize("kind", ["保健品", "经验方"])
def test_excluded_types(kind):
    ps = [prescription(7, drug_process_name=kind) for _ in range(2)]
    original = deepcopy(ps)
    assert updater.process_duplicate_prescriptions(ps, order_sn="test", merge=True) == original
    assert len(ps) == 2


@pytest.mark.parametrize(
    "changes",
    [
        {"decocting_method": "代煎"},
        {"produce_merchant": "另一厂家"},
        {"use_limit": "7_1"},
        {"dosage": "10"},
        {"use_limit": "", "usage_desc": ""},
        {"drugs": []},
        {"drugs": [{"drug_name": "陈皮", "drug_num": 6}]},
    ],
)
def test_incompatible_prescriptions_are_preserved(changes):
    items = [prescription(7), prescription(7, **changes)]
    original = deepcopy(items)
    assert updater.process_duplicate_prescriptions(items, order_sn="test", merge=True) == original


def test_herbal_slices_merge_equivalent_methods_and_keep_first_instructions():
    first = prescription(16, prescription_order_id=123, decocting_method="自煎", doctor_advice="饭前")
    ps = [first] + [
        prescription(7, decocting_method=method, usage_type="水煎服", doctor_advice="饭后")
        for method in ("代煎", "水冲服", "机械煎药")
    ]
    original = deepcopy(ps)
    stats = Counter()
    assert updater.process_duplicate_prescriptions(ps, order_sn="test", stats=stats) == original
    assert stats["可合并组"] == 1
    result = updater.process_duplicate_prescriptions(ps, order_sn="test", merge=True)
    assert result == [{**original[0], "dosage": "37", "use_limit": "37_2", "usage_desc": "共37剂，每日两次"}]


@pytest.mark.parametrize("difference", ["特殊煎法", "煎法不等价", "剂型不同", "频次不同"])
def test_herbal_slices_still_require_matching_details(difference):
    ps = [prescription(16, decocting_method="代煎"), prescription(14, decocting_method="自煎")]
    if difference == "特殊煎法":
        ps[1]["drugs"][0]["decoction_name"] = "先煎"
    elif difference == "煎法不等价":
        ps[1]["decocting_method"] = "另煎"
    elif difference == "剂型不同":
        ps[1]["drug_process_name"] = "膏方"
    else:
        ps[1].update(use_limit="14_1", usage_desc="共14剂，每日一次")
    original = deepcopy(ps)
    assert updater.process_duplicate_prescriptions(ps, order_sn="test", merge=True) == original


@pytest.mark.parametrize("doctor_id, name", [(953, ""), (820, ""), (127, ""), (0, "钱彦芳")])
def test_zongyuan_merges_equivalent_prescriptions_separately(doctor_id, name):
    first = prescription(14, prescription_order_id=101, decocting_method="机械煎药（200ml*2）")
    second = prescription(16, decocting_method="自煎", usage_desc="共16剂，每日2次", doctor_advice="饭后")
    second["drugs"].reverse()
    second["drugs"][0]["drug_num"] = "6.0"
    paste = prescription(7, decocting_method="制膏", prescription_order_id=102)
    kwargs = dict(doctor_id=doctor_id, doctor_name=name, order_sn="test", merge_duplicates=True)
    stats = Counter()
    result = updater.format_labeled_prescriptions([first, paste, second], stats=stats, **kwargs)
    assert len(result) == 2
    assert [p["prescription_order_id"] for p in result] == [101, 102]
    assert result[0]["decocting_method"] == first["decocting_method"]
    assert [d["drug_num"] for d in result[0]["drugs"]] == [10, 6]
    assert (result[0]["dosage"], result[0]["usage_desc"], result[0]["use_limit"]) == ("30", "共30剂，每日两次", "30_2")
    assert result[1]["use_limit"] == "7_2"
    assert stats["合并组"] == 1
    assert updater.format_labeled_prescriptions(result, **kwargs) == result


def test_zongyuan_preview_and_separate_groups():
    ps = [prescription(7, decocting_method=m) for m in ("代煎", "水冲服", "机械煎药(150ml×3)", "自煎")]
    ps += [prescription(10, decocting_method="制膏"), prescription(5, decocting_method="制膏")]
    original = deepcopy(ps)
    stats = Counter()
    assert updater.process_zongyuan_duplicate_prescriptions(ps, order_sn="test", stats=stats) == original
    assert stats["可合并组"] == 2 and stats["合并组"] == 0
    result = updater.process_zongyuan_duplicate_prescriptions(ps, order_sn="test", merge=True)
    assert [p["use_limit"] for p in result] == ["28_2", "15_2"]


@pytest.mark.parametrize("difference", ["drug_name", "drug_num", "unit", "decoction_name", "frequency", "invalid"])
def test_zongyuan_keeps_incompatible_prescriptions(difference):
    ps = [prescription(14, decocting_method="自煎"), prescription(7, decocting_method="代煎")]
    if difference == "frequency":
        ps[1].update(use_limit="7_1", usage_desc="共7剂，每日一次")
    elif difference == "invalid":
        ps[1]["dosage"] = "10"
    else:
        ps[1]["drugs"][0][difference] = {"drug_num": 20, "drug_name": "白芍", "unit": "袋", "decoction_name": "先煎"}[difference]
    original = deepcopy(ps)
    assert updater.process_zongyuan_duplicate_prescriptions(ps, order_sn="test", merge=True) == original


def test_audit_only_and_missing_limit():
    ps = [prescription(n, use_limit="", usage_desc=f"共{n}剂，每天一剂") for n in (14, 16)]
    original = deepcopy(ps)
    assert updater.process_duplicate_prescriptions(ps, order_sn="test") == original
    result = updater.process_duplicate_prescriptions(ps, order_sn="test", merge=True)
    assert result[0]["use_limit"] == "30_1"
    assert result[0]["usage_desc"] == "共30剂，每天一剂"


def counted(rx, amount, kind="中成药", **changes):
    return {
        "prescription_order_id": rx,
        "drug_process_name": kind,
        "drugs": [{"drug_name": "三金片", "unit": "片", "drug_num": amount}],
        **changes,
    }


@pytest.mark.parametrize("kind", ["膏方", "粉剂", "中成药", "西药"])
@pytest.mark.parametrize("changes", [{"usage_type": "外用"}, {"doctor_advice": "饭后"}, {"decocting_method": "自煎"}])
def test_other_types_keep_strict_instruction_checks(kind, changes):
    if kind in {"中成药", "西药"}:
        ps = [counted(101, 10, kind), counted(102, 12, kind)]
    else:
        ps = [prescription(7, drug_process_name=kind) for _ in range(2)]
    for p in ps:
        p["decocting_method"] = "代煎"
    ps[1].update(changes)
    original = deepcopy(ps)
    assert updater.process_duplicate_prescriptions(ps, order_sn="test", merge=True) == original


@pytest.mark.parametrize("kind", ["中成药", "西药"])
def test_counted_quantities_and_dose_counts_are_independent(kind):
    ps = [counted(101, "144", kind, use_limit="2_3"), counted(102, 72, kind, use_limit="1_3")]
    original = deepcopy(ps)
    stats = Counter()
    assert updater.process_duplicate_prescriptions(ps, order_sn="sample", stats=stats) == original
    assert stats["可合并同名药组"] == 1 and stats["合并同名药组"] == 0
    result = updater.process_duplicate_prescriptions(ps, order_sn="sample", merge=True)
    expected = [counted(101, "216", kind, use_limit="3_3")]
    assert result == expected
    assert updater.process_duplicate_prescriptions(result, order_sn="sample", merge=True) == expected


def test_counted_merge_only_removes_matching_drug_lines():
    first = counted(101, "0.1")
    first["drugs"].append({"drug_name": "三金片", "drug_num": "0.2", "unit_name": "片"})
    second = counted(102, "1")
    other = {"drug_name": "另一药", "unit": "袋", "drug_num": "3"}
    second["drugs"].append(other)
    result = updater.process_duplicate_prescriptions([first, second], order_sn="sample", merge=True)
    assert result[0] == counted(101, "1.3")
    assert result[1]["drugs"] == [other]
    assert result[1]["prescription_order_id"] == 102


def test_counted_instructions_preserve_per_dose_amount():
    instructions = {"usage_desc": "每日3次，每次4片", "dosage": "4片"}
    ps = [counted(101, 144, use_limit="2_3", **instructions), counted(102, 72, use_limit="1_3", **instructions)]
    result = updater.process_duplicate_prescriptions(ps, order_sn="sample", merge=True)
    assert result == [counted(101, 216, use_limit="3_3", **instructions)]


def test_counted_visit_does_not_include_another_day(monkeypatch):
    import pandas as pd

    rows = pd.DataFrame([
        {**charge(101, 144), "_fee_date": pd.Timestamp("2026-05-04").date()},
        {**charge(102, 72), "_fee_date": pd.Timestamp("2026-08-25").date()},
    ])
    monkeypatch.setattr(updater, "_counted_source", lambda path: {"2506260009": rows})
    monkeypatch.setattr(updater.Path, "is_file", lambda path: True)
    selected = updater._counted_rows("李方洁", "202608252506260009", "2026-08-25")
    assert [row["数量"] for row in selected] == [72]


@pytest.mark.parametrize(
    "change",
    [{"unit": "盒"}, {"unit": ""}, {"spec": "5mg"}, {"drug_num": "-2"}, {"drug_num": ""}, {"drug_num": "NaN"}],
)
def test_counted_conflicts_are_not_summed(change):
    ps = [counted(100, 12), counted(101, 10)]
    ps[1]["drugs"][0].update(change)
    expected = deepcopy(ps)
    assert updater.process_duplicate_prescriptions(ps, order_sn="sample", merge=True) == expected


def test_counted_different_kinds_or_frequency_are_not_combined():
    ps = [counted(101, 7, use_limit="1_2"), counted(102, 9, use_limit="1_3"), counted(103, 9, "西药")]
    expected = deepcopy(ps)
    assert updater.process_duplicate_prescriptions(ps, order_sn="sample", merge=True) == expected


def charge(rx, quantity, **changes):
    return {
        "_rx_no": str(rx),
        "_drug_process_name": "中成药",
        "收费标志": "正常" if quantity > 0 else "被红冲",
        "项目名称": "三金片",
        "规格": "0.29g*72片/盒",
        "数量": quantity,
        "单位": "片",
        "剂量": "4片",
        "频次": "每日3次",
        **changes,
    }


@pytest.mark.parametrize("same_rx", [False, True])
def test_west_reversal_cancels_only_one_charge(monkeypatch, same_rx):
    rx = 101 if same_rx else 102
    rows = [charge(101, 72), charge(101, -72), charge(rx, 72)]
    monkeypatch.setattr(updater, "_counted_rows", lambda *args: rows)
    ps = [counted(101, "72", use_limit="1_1"), counted(rx, "72", use_limit="1_3")]
    if same_rx:
        ps[1]["drugs"].extend(ps[0]["drugs"])
        ps = ps[1:]
    stats = Counter()
    result = updater.format_labeled_prescriptions(
        ps, order_sn="sample", doctor_id=403, merge_duplicates=True, stats=stats
    )
    assert len(result) == len(result[0]["drugs"]) == 1
    assert result[0]["prescription_order_id"] == rx
    assert result[0]["use_limit"] == "1_3"
    assert result[0]["drugs"][0]["drug_num"] == "72"
    assert stats["匹配红冲明细"] == stats["合并同名药组"] == 1


@pytest.mark.parametrize(
    "rows,expected",
    [
        ([charge(101, 72), charge(102, 144)], [216]),
        ([charge(101, 72), charge(102, 144), charge(101, -72)], [144]),
        ([charge(101, 72), charge(102, 144), charge(102, -72)], [72, 144]),
        ([charge(101, 72), charge(102, 144, 规格="0.5g*72片/盒")], [72, 144]),
        ([], [72, 144]),
    ],
)
def test_west_source_must_reconcile_before_summing(monkeypatch, rows, expected):
    monkeypatch.setattr(updater, "_counted_rows", lambda *args: rows)
    ps = [counted(101, 72), counted(102, 144)]
    result = updater.process_duplicate_prescriptions(ps, order_sn="sample", west_doctor="李方洁", merge=True)
    assert [p["drugs"][0]["drug_num"] for p in result] == expected
