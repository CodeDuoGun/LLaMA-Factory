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

"""按本次就诊核对快照中的每张处方，复用原始收费表进行核销和剂量换算."""

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from medical.data_utils.raw_data_clear import clear_xiqu_records as xiqu
from medical.data_utils.raw_data_clear import clear_zongyuan_records as zy
from medical.data_utils.raw_data_clear.reprocess_zongyuan_ps import encounter_mapping, read_target_prescriptions
from medical.data_utils.snapshot_records.snapshot_doses import convert_doses
from medical.data_utils.snapshot_records.snapshot_prescriptions import _PROCESS, _drug_lists, _method_name
from medical.data_utils.snapshot_records.snapshot_usage import Instructions, charge_instructions, merge_instructions
from medical.data_utils.snapshot_records.west_charges import filter_reversals


class MissingCharge(Exception):
    """本次就诊缺少可核实的原始处方，跳过整条病历."""


def _usage(rows: pd.DataFrame, west: bool) -> dict[str, Instructions | None]:
    result = {}
    if west:
        rows = xiqu.active_prescription_rows(rows)
    for row in rows.to_dict("records"):
        number = row["_rx_no"]
        pair = charge_instructions(xiqu.clean_text(row.get("用法")), xiqu.clean_text(row.get("煎法")), west)
        result[number] = merge_instructions(result.get(number, ("", "")), pair)
    return result


def _prescription_number(item: dict) -> str:
    for field in ("prescription_order_id", "order_sn"):
        number = zy.normalize_id(item.get(field))
        if number and number != "0":
            return number
    return ""


@dataclass
class ChargeIndex:
    data_dir: Path
    west: bool
    visits: dict[str, pd.DataFrame]
    encounters: dict[tuple[str, str], str]

    def _visit(self, key, source: dict) -> pd.DataFrame:
        _, patient, order = key
        if self.west:
            visit = source.get("created_at") or source.get("start_time")
            base = xiqu.get_base_order_no(order, visit, self.visits.keys())
            rows = xiqu.select_prescriptions_for_record(
                {"_mzh": base, "_visit_date": xiqu.visit_date(visit)}, self.visits
            )
        else:
            encounter = self.encounters.get((zy.normalize_id(patient), zy.normalize_id(order)))
            rows = self.visits.get(encounter)
        if rows is None or rows.empty:
            raise MissingCharge("处方表未找到本次就诊的唯一匹配记录")
        return rows

    def prepare(self, key, source: dict, stats: Counter, *, local_only: bool = False) -> tuple[list[dict], dict]:
        ps = source.get("ps")
        if ps is None:
            raise MissingCharge("快照缺少 ps，无法匹配处方表")
        if not isinstance(ps, list) or not all(isinstance(item, dict) for item in ps):
            raise ValueError("invalid_ps")
        rows = self._visit(key, source)
        if not ps:
            # 整次就诊已核销的快照再次执行时保留空数组，允许上次本地写入失败后补写。
            if self.west and rows["_reversed"].all():
                return [], {}
            raise MissingCharge("快照 ps 为空，无法匹配处方表")

        numbers = [_prescription_number(item) for item in ps]
        available = set(rows["_rx_no"])
        for number in numbers:
            if not number or number not in available:
                raise MissingCharge(f"处方表无本次就诊的处方号={number or '未提供'}")
        if local_only:
            return ps, {}

        # 核销和换算只操作一份扁平明细，再同步到原有的所有存储位置，不改变快照结构。
        flat = []
        for item, number in zip(deepcopy(ps), numbers, strict=True):
            groups = _drug_lists(item)
            kind = xiqu.clean_text(item.get("drug_process_name"))
            if not kind:
                source_rows = rows[rows["_rx_no"].eq(number)]
                if self.west:
                    kinds = source_rows["_drug_process_name"].unique()
                    kind = kinds[0] if len(kinds) == 1 else ""
                else:
                    kind = zy.phase2_prescription_type([row for _, row in source_rows.iterrows()])
            flat.append(
                {
                    "prescription_order_id": number,
                    "drug_process_name": _PROCESS.get(_method_name(kind), kind),
                    "drugs": groups[0] if groups else [],
                    "_item": item,
                    "_groups": groups,
                }
            )
        if self.west:
            flat = filter_reversals(flat, rows, stats)
        convert_doses(flat, rows, west=self.west, data_dir=self.data_dir, stats=stats)
        prepared = []
        for converted in flat:
            item = converted["_item"]
            for group in converted["_groups"]:
                if group is not converted["drugs"]:
                    group[:] = deepcopy(converted["drugs"])
            if converted["drug_process_name"] == "饮片" and item.get("drug_process_name") in (None, "", "颗粒"):
                item["drug_process_name"] = "饮片"
                stats["饮片"] += 1
            prepared.append(item)
        return prepared, _usage(rows, self.west)


def load_charges(data_dir: Path, doctor_name: str, keys) -> ChargeIndex:
    """每位医生只读取一次原始表；总院仅保留目标患者和病历对应的就诊."""
    west = data_dir / "二期西区" / f"{doctor_name}.xlsx"
    general = data_dir / "二期总院"
    charges = list(general.glob(f"{doctor_name}-门诊收费明细*.xlsx"))
    if west.is_file():
        if charges:
            raise ValueError("ambiguous_charge_source")
        frame = xiqu.prepare_prescription_data(west)
        frame["_rx_no"] = frame["_rx_no"].map(zy.normalize_id)
        visits = dict(iter(frame.groupby("_mzh", sort=False)))
        return ChargeIndex(data_dir, True, visits, {})

    records = list(general.glob(f"{doctor_name}-门诊病历*.xlsx"))
    if not records or not charges:
        return ChargeIndex(data_dir, False, {}, {})
    if len(records) != 1:
        raise ValueError("ambiguous_record_source")
    pairs = {(zy.normalize_id(patient), zy.normalize_id(order)) for _, patient, order in keys}
    mapping = encounter_mapping(records[0], pairs)
    encounters = {key: next(iter(ids)) for key, ids in mapping.items() if len(ids) == 1}
    if not encounters:
        return ChargeIndex(data_dir, False, {}, {})
    frame = read_target_prescriptions(zy.latest_phase2_prescription_file(charges), set(encounters.values()))
    frame = frame[~frame["退费标识"].map(zy.clean_cell).isin({"1", "退费"})].copy()
    frame["_rx_no"] = frame["处方号"].map(zy.normalize_id)
    visits = dict(iter(frame.groupby("_join_id", sort=False)))
    return ChargeIndex(data_dir, False, visits, encounters)
