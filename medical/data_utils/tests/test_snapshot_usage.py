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

import pytest
from openpyxl import Workbook

from medical.data_utils.snapshot_records.snapshot_usage import load_usage, parse_usage


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("中药20付,每天一剂,机械煎药（150ml*3）,水煎服:白术10g", ("水煎服", "机械煎药（150ml*3）")),
        ("中药7付，机械煎药 (200 ML × 2)，水煎服：药物，打粉", ("水煎服", "机械煎药（200ml*2）")),
        ("自煎,水煎服", ("水煎服", "自煎")),
        ("打粉，外敷", ("外敷", "打粉")),
        ("制膏；口服", ("口服", "制膏")),
        ("代煎", ("", "代煎")),
        ("机械煎药", ("", "机械煎药")),
        (None, ("", "")),
    ],
)
def test_parse_usage(value, expected):
    assert parse_usage(value) == expected


def _workbook(path, *rows):
    path.parent.mkdir(exist_ok=True)
    wb = Workbook()
    for row in rows:
        wb.active.append(row)
    wb.save(path)


def test_latest_general_source_and_conflicts(tmp_path):
    folder = tmp_path / "二期总院"
    _workbook(folder / "甲-门诊收费明细-20260101-1108.xlsx", ("处方号", "用法"), ("1", "制膏"))
    _workbook(
        folder / "甲-门诊收费明细-20240101-20261203.xlsx",
        ("处方号", "用法", "退费标识"),
        (1, "自煎", "否"),
        ("1.0", "水煎服", "否"),
        (1, "外用", "是"),
        ("002", "制膏", "否"),
        ("002", "打粉", "否"),
        ("003", "打粉，代煎", "否"),
    )
    assert load_usage(tmp_path, "甲") == {"1": ("水煎服", "自煎"), "002": None, "003": None}


def test_west_separate_method_and_reversal(tmp_path):
    _workbook(
        tmp_path / "二期西区" / "乙.xlsx",
        ("报表标题",),
        (),
        (),
        ("处方号", "用法", "煎法", "收费标志"),
        ("1", "水煎服", "自煎", "正常"),
        ("1", "水煎服", "自煎", "被红冲"),
        ("1", "口服", "打粉", "正常"),
        ("2", "外敷", "制膏", "被红冲"),
    )
    assert load_usage(tmp_path, "乙") == {"1": ("口服", "打粉")}


def test_missing_vs_invalid_source(tmp_path):
    assert load_usage(tmp_path, "丙") == {}
    _workbook(tmp_path / "二期西区" / "丙.xlsx", ("处方号", "数量"))
    with pytest.raises(ValueError, match="缺少用法列"):
        load_usage(tmp_path, "丙")
