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
from datetime import date
from unittest.mock import Mock

import pandas as pd
import pytest

from medical.data_utils import clear_tool
from medical.data_utils.snapshot_records import repair_zongyuan_blank_ps as repair
from medical.data_utils.tests.snapshot_db import read_snapshots, snapshot_engine


ORDERS = ("6205", "157637", "514644", "543117", "576049")


def _record(order, patient):
    return {
        "doctor_id": 820,
        "patient_id": patient,
        "order_sn": order,
        "inquiry_method": "门诊",
        "patient_appeal": "",
        "new_medical_history": "",
        "created_at": "2026-10-01",
        "ps": [
            {
                "drug_process_name": "饮片",
                "order_sn": "",
                "prescription_items": {"drugs": [{"drug_name": name, "drug_num": amount, "unit": "g"}]},
            }
            for name, amount in (("生姜", "4"), ("干姜", "3")) * 2
        ],
    }


def _charges():
    # 原收费表的数量是整方总量，两张处方的单量相同但剂数不同。
    return pd.DataFrame(
        [
            {
                "处方号": number,
                "_rx_no": number,
                "费用类别": "中药费",
                "医院项目名称": name,
                "计价单位": "g",
                "数量": str(amount * count),
                "剂数": str(count),
                "频次": "每日2次",
                "用法": "水煎服，自煎",
                "_settlement_date": date(2026, 10, 1),
            }
            for number, count in (("101", 7), ("102", 14))
            for name, amount in (("生姜", 4), ("干姜", 3))
        ]
    )


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


@pytest.fixture
def case(tmp_path, monkeypatch):
    processed = tmp_path / "medical/processed_data"
    path = processed / "doctor_820_刘根尚/medical_records_ai.jsonl"
    labeled = tmp_path / "medical/labeled_data/doctor_820_刘根尚/medical_records_labeled.jsonl"
    rows = [_record(sn, i) for i, sn in enumerate(ORDERS, 1)]
    other = _record("other", 1)
    _write(processed / "单药拆方问题数据.jsonl", [*rows, other])
    # 同医生同订单但患者不同，不得因这条标注而跳过目标，也不得改写旁人的记录。
    rows.extend([other, _record(ORDERS[0], 999)])
    _write(path, rows)
    _write(labeled, [rows[-1]])
    charges = {("820", str(i), sn): _charges() for i, sn in enumerate(ORDERS, 1)}

    def load_charges(folder, targets):
        assert targets.keys() == charges.keys()
        return charges

    monkeypatch.setattr(repair, "load_charges", load_charges)
    monkeypatch.setattr(clear_tool, "map_offline_drug_names", Mock())
    return rows, path, labeled, charges


def test_preview_apply_and_repeat_only_five_blank_orders(tmp_path, case):
    rows, path, labeled, _ = case
    remote = [dict(row, extra="snapshot") for row in rows]
    engine = snapshot_engine(*remote)
    before, labels_before = path.read_bytes(), labeled.read_bytes()
    preview = repair.run(engine, root=tmp_path)
    assert preview["本地"] == preview["快照"] == 5
    assert not engine.updates and read_snapshots(engine) == remote and path.read_bytes() == before

    counts = repair.run(engine, apply=True, root=tmp_path)
    assert counts["本地"] == counts["快照"] == 5
    local = [json.loads(line) for line in path.read_bytes().splitlines()]
    snapshots = read_snapshots(engine)
    assert local[5:] == rows[5:] and snapshots[5:] == remote[5:]
    for i in range(5):
        (rx,) = local[i]["ps"]
        assert local[i] == dict(rows[i], ps=[rx])
        assert snapshots[i] == dict(remote[i], ps=[rx])
        assert rx["prescription_order_id"] == 101
        assert rx["dosage"] == "21" and rx["use_limit"] == "21_2"
        assert rx["usage_type"] == "水煎服" and rx["decocting_method"] == "自煎"
        assert [(d["drug_name"], d["drug_num"]) for d in rx["drugs"]] == [("生姜", "4"), ("干姜", "3")]

    after = path.read_bytes()
    repeated = repair.run(engine, apply=True, root=tmp_path)
    assert repeated["本地"] == repeated["快照"] == 0
    assert len(engine.updates) == 5 and path.read_bytes() == after
    assert labeled.read_bytes() == labels_before


@pytest.mark.parametrize("invalid", ["name", "dose", "appeal", "history", "label", "duplicate", "online"])
def test_one_invalid_target_prevents_all_updates(tmp_path, case, invalid):
    rows, path, labeled, charges = case
    target = rows[4]
    frame = charges["820", "5", ORDERS[4]]
    if invalid == "name":
        frame.loc[3, "医院项目名称"] = "生姜"
    elif invalid == "dose":
        frame.loc[3, "数量"] = "56"
    elif invalid == "appeal":
        target["patient_appeal"] = "非空"
    elif invalid == "history":
        target["new_medical_history"] = "非空"
    elif invalid == "label":
        _write(labeled, [target])
    elif invalid == "duplicate":
        rows.append(target)
    else:
        target["inquiry_method"] = "视频问诊"
    _write(path, rows)
    engine = snapshot_engine(*rows)
    before = path.read_bytes()
    with pytest.raises(ValueError):
        repair.run(engine, root=tmp_path, apply=True)
    assert path.read_bytes() == before and not engine.updates
    assert read_snapshots(engine) == rows
