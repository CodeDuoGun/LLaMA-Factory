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

"""仅恢复刘根尚五条主诉、现病史双空病历的整方，默认预览.

python medical/data_utils/snapshot_records/repair_zongyuan_blank_ps.py --dry-run
python medical/data_utils/snapshot_records/repair_zongyuan_blank_ps.py --apply
"""

import argparse
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from medical.data_utils.raw_data_clear import clear_zongyuan_records as zy  # noqa: E402
from medical.data_utils.raw_data_clear.reprocess_xiqu_order_sn import FilePlan, replace_top_level_field  # noqa: E402
from medical.data_utils.raw_data_clear.reprocess_zongyuan_ps import read_target_prescriptions  # noqa: E402
from medical.data_utils.snapshot_records import repair_zongyuan_split_ps as split  # noqa: E402
from medical.data_utils.snapshot_records import update_snapshot_prescription_ps as sync  # noqa: E402
from medical.data_utils.snapshot_records.snapshot_prescriptions import _drug_lists  # noqa: E402


DOCTOR = "820"
ORDERS = {"6205", "157637", "514644", "543117", "576049"}


def load_targets(processed):
    # 订单号仅用于圈定清单范围；此后的本地、快照、原表匹配都要包含患者 ID。
    with (processed / "单药拆方问题数据.jsonl").open("rb") as source:
        targets = {
            key: record
            for key, (_, record) in split.read_index(source).items()
            if key[0] == DOCTOR and key[2] in ORDERS
        }
    if Counter(key[2] for key in targets) != Counter(ORDERS):
        raise ValueError("五个目标订单必须在拆方清单中各有且仅有一条病历")
    for key, record in targets.items():
        if not split.blank(record) or not split.is_split(record["ps"]):
            raise ValueError(f"order_sn={key[2]} 清单记录不是双空拆方病历")
    return targets


def load_charges(folder, targets):
    """保留总院的患者身份、结算日核对；双空共用就诊的情形另按整套药品明细核验."""
    name = sync.DOCTORS[DOCTOR]
    (book,) = folder.glob(f"{name}-门诊病历*.xlsx")
    charge_file = zy.latest_phase2_prescription_file(list(folder.glob(f"{name}-门诊收费明细*.xlsx")))
    records = zy.read_phase2_excel_all_sheets(book)
    identities = defaultdict(set)
    visits = {}
    for row in records.to_dict("records"):
        patient = zy.normalize_id(row["病人ID"])
        encounter = zy.normalize_id(row["就诊ID"])
        identities[encounter, zy.normalize_id(row.get("门诊号")), zy.clean_cell(row.get("患者姓名"))].add(patient)
        key = DOCTOR, patient, zy.normalize_id(row["病历ID"])
        if key not in targets:
            continue
        stamp = zy.visit_time(row.get("就诊时间"))
        if key in visits or not encounter or pd.isna(stamp) or zy.clean_cell(row.get("就诊医师")) not in ("", name):
            raise ValueError(f"order_sn={key[2]} 源病历重复、医生不符或就诊信息不全")
        visits[key] = (row, (encounter, patient, stamp.date()))
    if visits.keys() != targets.keys():
        raise ValueError("门诊病历表缺少目标病历")

    charges = read_target_prescriptions(charge_file, {visit[0] for _, visit in visits.values()})
    result = {}
    for key, (row, visit) in visits.items():
        rows = charges[charges["_join_id"].eq(visit[0])]
        result[key] = zy.matching_charges(row, visit, rows, identities)
    return result


def restore_ps(key, reference, rows):
    # 同一就诊 ID 下还有其他病历。只有未映射、未转克的药名、单位、每剂量及重复次数
    # 全部对应，才能用收费表的处方号还原本条病历。不能把所有单味药直接拼成一张方。
    original = Counter()
    for item in reference["ps"]:
        groups = _drug_lists(item)
        if not groups or len(groups[0]) != 1:
            raise ValueError(f"order_sn={key[2]} 清单中存在非单药处方")
        drug = groups[0][0]
        name = zy.clean_cell(drug.get("drug_name"))
        unit = zy.clean_cell(drug.get("unit") or drug.get("unit_name"))
        original[name, unit, zy.normalize_number(drug.get("drug_num"))] += 1
    charged = Counter(
        (
            zy.clean_cell(row["医院项目名称"]),
            zy.clean_cell(row["计价单位"]),
            zy.normalize_number(zy.phase2_original_drug_num(row)),
        )
        for _, row in rows.iterrows()
    )
    if original != charged:
        raise ValueError(f"order_sn={key[2]} 拆方明细与收费表不一致")

    # 总院统一入口按处方号组方、换算每剂克数、规范药名和煎法，最后调用标注脚本的
    # process_zongyuan_duplicate_prescriptions 合并兼容整方，不再走快照的二次合并。
    ps, misses = zy.clean_visit_ps(rows, key[0], key[2])
    if not ps or split.is_split(ps) or not all(_drug_lists(p) for p in ps):
        raise ValueError(f"order_sn={key[2]} 恢复后处方仍拆分或缺明细")
    return ps, misses


def run(engine, *, apply=False, root=ROOT):
    processed = root / "medical/processed_data"
    targets = load_targets(processed)
    (path,) = sync.doctor_files(processed, DOCTOR, "medical_records_ai.jsonl")
    original = path.read_bytes()
    lines = original.splitlines(keepends=True)
    local = split.read_index(lines, targets)
    if local.keys() != targets.keys():
        raise ValueError("本地文件缺少目标病历")
    if sync.load_labels(root / "medical/labeled_data", [DOCTOR]).intersection(targets):
        raise ValueError("目标病历已标注，取消整批处理")

    columns = sync.snapshot_columns(engine)
    snapshots = split.read_snapshots(engine, targets, columns)
    for key, (_, record) in local.items():
        matches = snapshots.get(key, [])
        if len(matches) != 1:
            raise ValueError(f"order_sn={key[2]} 快照缺失或重复")
        payload, _, outpatient = matches[0]
        if not outpatient or record.get("inquiry_method") != "门诊":
            raise ValueError(f"order_sn={key[2]} 非门诊")
        if not split.blank(record) or not split.blank(payload):
            raise ValueError(f"order_sn={key[2]} 本地或快照已非双空")

    charges = load_charges(root / "medical/data/二期总院", targets)
    changes, report, counts = {}, [], Counter()
    for key, reference in targets.items():
        index, record = local[key]
        payload, raw, _ = snapshots[key][0]
        ps, misses = restore_ps(key, reference, charges[key])
        # 一端已经写入而另一端失败时可安全重跑；其他版本一律视为人工修改，不覆盖。
        before, remote = record.get("ps"), payload.get("ps")
        if any(old not in (reference["ps"], ps) for old in (before, remote)):
            raise ValueError(f"order_sn={key[2]} 本地或快照处方已另行修改")
        if before != ps:
            lines[index] = replace_top_level_field(lines[index].decode("utf-8"), "ps", ps).encode("utf-8")
            counts["本地"] += 1
        if remote != ps:
            counts["快照"] += 1
        if before != ps or remote != ps:
            changes[key] = (before, remote, raw, ps)
        report.append(
            dict(
                zip(sync.KEY_FIELDS, key, strict=True),
                本地变更=before != ps,
                快照变更=remote != ps,
                原处方数=len(before),
                未匹配药名=misses,
                ps=ps,
            )
        )
        print(f"order_sn={key[2]} 本地 {len(before)} 张，快照 {len(remote)} 张，恢复后 {len(ps)} 张")

    out = root / "outputs/zongyuan_review" / datetime.now().strftime("双空整方_%Y%m%d_%H%M%S_%f")
    out.mkdir(mode=0o700, parents=True)
    split.write_report(out, "处方核对", report)
    print(f"待更新：本地 {counts['本地']} 条，快照 {counts['快照']} 条；核对目录：{out}")
    if apply and changes:
        plans = [FilePlan(path, original, b"".join(lines), len(lines), counts["本地"])] if counts["本地"] else []
        split.apply_changes(engine, columns, plans, changes, out)
        print("已备份原处方，快照和本地写后校验通过")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="只生成核对清单（默认）")
    mode.add_argument("--apply", action="store_true", help="备份并更新本地和快照 ps")
    args = parser.parse_args()
    engine = sync.snapshot.snapshot_engine(1)
    try:
        run(engine, apply=args.apply)
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
