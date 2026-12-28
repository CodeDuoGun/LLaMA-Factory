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

"""快照处方清洗的整方、煎法及原始结构回归测试."""

from copy import deepcopy

import pytest

from medical.data_utils.snapshot_records.snapshot_prescriptions import normalize_ps


def _rx(number, count):
    return {
        "prescription_order_id": number,
        "drug_process_name": "饮片",
        "usage_desc": f"共{count}剂，每天一剂",
        "use_limit": f"{count}_1",
        "prescription_items": {
            "drugList": [
                {"drug_name": "白术", "drug_num": "6.0", "unit_name": "g"},
                {"drug_name": "薄荷", "drug_num": 3, "unit_name": "g", "decoction_name": "后下"},
            ],
            "other": 15,
        },
    }


def test_preserves_nested_structure_and_merges_equivalent_flat_prescription_once():
    first, second = _rx("100.0", 14), _rx(0, 16)
    second["order_sn"] = "101"
    second["drugs"] = second.pop("prescription_items")["drugList"][::-1]
    second["drugs"][1]["drug_num"] = 6
    usage = {"100": ("水煎服", "机械煎药（150ml*3）"), "101": ("水煎服", "自煎")}
    original = deepcopy([first, second])
    result = normalize_ps([first, second], usage)
    assert [first, second] == original
    assert result == [
        {
            **first,
            "usage_type": "水煎服",
            "decocting_method": "机械煎药（150ml*3）",
            "dosage": "30",
            "usage_desc": "共30剂，每天一剂",
            "use_limit": "30_1",
        }
    ]
    assert normalize_ps(result, usage) == result


@pytest.mark.parametrize(
    ("raw", "kind"),
    [("打粉", "粉剂"), ("制膏", "膏方"), ("机械煎药", "饮片"), ("自煎", "饮片"), ("代煎", "饮片")],
)
def test_normalize_method_in_process_field(raw, kind):
    result = normalize_ps([{"drug_process_name": raw}], {})
    assert result == [{"drug_process_name": kind, "decocting_method": raw}]
    assert normalize_ps(result, {}) == result


@pytest.mark.parametrize("key", ["用法", "usage_desc"])
def test_use_header_before_colon_only(key):
    raw = "中药20付,每天一剂,机械煎药 (150ml*3),水煎服:药品名,打粉"
    result = normalize_ps([{key: raw}], {})
    assert result[0]["usage_type"] == "水煎服"
    assert result[0]["drug_process_name"] == "饮片"
    assert result[0]["decocting_method"] == "机械煎药（150ml*3）"


def test_preserve_machine_pack_size_when_workbook_has_only_method():
    rx = {**_rx(120, 7), "decocting_method": "机械煎药（200ml*2）"}
    assert normalize_ps([rx], {"120": ("", "机械煎药")}) == [rx]


def test_consistent_drug_methods_only():
    rx = _rx(12, 7)
    drugs = rx["prescription_items"]["drugList"]
    drugs[0]["decoction_name"] = "制膏"
    assert normalize_ps([rx], {}) == [rx]
    drugs[1]["decoction_name"] = "制膏"
    assert normalize_ps([rx], {}) == [{**rx, "drug_process_name": "膏方", "decocting_method": "制膏"}]


@pytest.mark.parametrize(
    "difference",
    ["route", "frequency", "dose", "special", "unit", "inconsistent", "fragment", "doctor_advice", "produce_merchant"],
)
def test_never_merge_incompatible_or_fragmented_prescriptions(difference):
    first, second = _rx(100, 7), _rx(101, 7)
    drugs = second["prescription_items"]["drugList"]
    if difference == "route":
        first["usage_type"], second["usage_type"] = "外用", "口服"
    elif difference in {"doctor_advice", "produce_merchant"}:
        second[difference] = "不同"
    elif difference == "frequency":
        second.update(use_limit="7_2", usage_desc="共7剂，每日2次")
    elif difference == "inconsistent":
        second["dosage"] = "8"
    elif difference == "fragment":
        for rx in (first, second):
            rx["prescription_order_id"] = ""
            rx["prescription_items"]["drugList"].pop()
    elif difference == "special":
        drugs[1]["decoction_name"] = "先煎"
    elif difference == "unit":
        drugs[0]["unit_name"] = "袋"
    else:
        drugs[0]["drug_num"] = 9
    assert normalize_ps([first, second], {}) == [first, second]


def test_ambiguous_usage_fails_without_partial_edits():
    ps = [_rx(100, 14), _rx(101, 16)]
    before = deepcopy(ps)
    with pytest.raises(ValueError, match="^usage_conflict$"):
        normalize_ps(ps, {"100": ("水煎服", "自煎"), "101": None})
    assert ps == before
