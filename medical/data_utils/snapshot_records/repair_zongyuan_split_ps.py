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


"""按单药拆方清单修复总院本地及快照 ps；预演仅生成复核文件。."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from functools import partial
from pathlib import Path

import pandas as pd
from sqlalchemy.orm import Session


ROOT = Path(__file__).resolve().parents[3]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from medical.data_utils.clear_tool import map_offline_drug_names  # noqa: E402
from medical.data_utils.raw_data_clear import clear_zongyuan_records as zy  # noqa: E402
from medical.data_utils.raw_data_clear.reprocess_xiqu_order_sn import (  # noqa: E402
    FilePlan,
    atomic_replace_many,
    replace_top_level_field,
)
from medical.data_utils.raw_data_clear.reprocess_zongyuan_ps import read_target_prescriptions  # noqa: E402
from medical.data_utils.snapshot_records import update_snapshot_prescription_ps as sync  # noqa: E402
from medical.data_utils.snapshot_records.snapshot_charges import _usage  # noqa: E402
from medical.data_utils.snapshot_records.snapshot_prescriptions import _drug_lists, normalize_ps  # noqa: E402


def blank(record):
    return not any(sync.text(record.get(k)) for k in ("patient_appeal", "new_medical_history"))


def is_split(ps):
    return (
        sum(
            p.get("drug_process_name") == "饮片"
            and not sync.text(p.get("order_sn"))
            and len((_drug_lists(p) or [[]])[0]) == 1
            for p in ps
        )
        >= 2
    )


def read_index(lines, targets=None):
    index = {}
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        r = json.loads(line)
        key = sync.record_key(r)
        if targets is not None and key not in targets:
            continue
        if not all(key) or key in index:
            raise ValueError(f"第 {i + 1} 行病历三键缺失或重复")
        index[key] = (i, r)
    return index


def load_visits(folder, doctor, targets, valid):
    """只读取目标就诊的收费行，但归属判断覆盖同次就诊的全部有效病历。."""
    name = sync.DOCTORS[doctor]
    (book,) = folder.glob(f"{name}-门诊病历*.xlsx")
    charges = zy.latest_phase2_prescription_file(list(folder.glob(f"{name}-门诊收费明细*.xlsx")))
    source = zy.read_phase2_excel_all_sheets(book)
    visits = defaultdict(list)
    owners = Counter()
    for r in source.to_dict("records"):
        key = (doctor, zy.normalize_id(r["病人ID"]), zy.normalize_id(r["病历ID"]))
        encounter = zy.normalize_id(r["就诊ID"])
        day = zy.phase2_format_datetime(r.get("就诊时间"))[:10]
        if key in targets and encounter and day:
            visits[key].append((encounter, day, r))
        if key in valid:
            owners[encounter, key[1], day] += 1
    ids = {j for group in visits.values() for j, _, _ in group}
    if not ids:
        return {}
    frame = read_target_prescriptions(charges, ids)
    frame = frame[~frame["退费标识"].map(zy.clean_cell).isin({"1", "退费"})].copy()
    frame["_rx_no"] = frame["处方号"].map(zy.normalize_id)
    grouped = dict(iter(frame.groupby("_join_id", sort=False)))
    results = {}
    for key, matches in visits.items():
        if len(matches) != 1:
            continue
        encounter, day, patient = matches[0]
        if owners[encounter, key[1], day] != 1 or encounter not in grouped:
            continue
        rows = grouped[encounter]
        if any(zy.phase2_format_datetime(v)[:10] != day for v in rows["项目开单时间"]):
            continue

        # 姓名与门诊号必须一致，双方都有证件号时再核对证件号。
        def agrees(field):
            value = zy.clean_cell(patient.get(field))
            values = set(rows[field].map(zy.clean_cell))
            if field == "身份证号":
                return not value or values <= {"", value}
            return bool(value) and values == {value}

        if all(agrees(f) for f in ("门诊号", "患者姓名", "身份证号")):
            results[key] = rows
    return results


def rebuild(key, rows, misses):
    """先从原表按规格换算每剂克数，再处理剂型、煎法和药名，不重复换算。."""
    if rows is None or rows.empty:
        raise ValueError("就诊归属不唯一或患者日期不符")
    if pd.to_numeric(rows["数量"], errors="coerce").fillna(0).le(0).any():
        raise ValueError("收费数量异常")
    if rows.groupby("_rx_no")["费用类别"].nunique().gt(1).any():
        raise ValueError("同号混合费用类别")
    ps = zy.phase2_build_prescriptions(rows)
    mapper = partial(
        map_offline_drug_names, doctor_id=key[0], order_sn=key[2], enable_online_mapping=True, unmatched_names=misses
    )
    # 各处方号独立保留，避免内容相同但处方号不同的两张方被合并。
    usage = _usage(rows, False)
    return [normalize_ps([p], usage, map_drugs=mapper)[0] for p in ps]


def read_snapshots(engine, keys, columns):
    matches = {}
    for doctor in sorted({key[0] for key in keys}):
        batch = {k for k in keys if k[0] == doctor}
        matches.update(sync.fetch_snapshots(engine, doctor, batch, columns))
    return matches


def write_report(out, name, rows):
    if rows:
        zy.write_jsonl_output(rows, out / (name + ".jsonl"))


def apply_changes(engine, columns, plans, changes, out):
    """落盘两端原值，再提交快照事务。若本地写入失败，可重跑补齐本地。."""
    backup = []
    for key, (local, remote, raw, ps) in changes.items():
        backup.append(dict(zip(sync.KEY_FIELDS, key), local_ps=local, snapshot_ps=remote))
    write_report(out, "单药拆方修复前_本地与快照处方备份", backup)
    if any(plan.path.read_bytes() != plan.original_bytes for plan in plans):
        raise RuntimeError("本地病历已变化，取消提交")
    with Session(engine) as session, session.begin():
        for key, (_, remote, raw, ps) in changes.items():
            if remote != ps:
                statement = sync.snapshot_ps_statement(engine, key, raw, ps, columns)
                if session.execute(statement).rowcount != 1:
                    raise sync.snapshot.ConcurrentChangeError("快照并发修改，整批回滚")
    verified = read_snapshots(engine, changes, columns)
    for key, (_, _, _, ps) in changes.items():
        rows = verified.get(key, [])
        if len(rows) != 1 or not rows[0][2] or rows[0][0].get("ps") != ps:
            raise RuntimeError("快照写后核对失败，未写入本地")
    atomic_replace_many(plans)
    if any(plan.path.read_bytes() != plan.new_bytes for plan in plans):
        raise RuntimeError("本地写后校验失败")


def run(engine, *, apply=False, root=ROOT):
    processed = root / "medical/processed_data"
    with (processed / "单药拆方问题数据.jsonl").open("rb") as source:
        targets = read_index(source)
    if not targets or any(k[0] not in {"820", "953", "127"} or not is_split(r["ps"]) for k, (_, r) in targets.items()):
        raise ValueError("清单包含非目标医生或非拆方病历")
    out = root / "outputs/zongyuan_review" / datetime.now().strftime("单药拆方_%Y%m%d_%H%M%S_%f")
    out.mkdir(mode=0o700, parents=True)
    print("执行" if apply else "预演", out, flush=True)
    columns = sync.snapshot_columns(engine)
    changes, plans, issues, report = {}, [], [], []
    counts = Counter()
    for doctor in sorted({k[0] for k in targets}):
        keys = {k for k in targets if k[0] == doctor}
        (path,) = sync.doctor_files(processed, doctor, "medical_records_ai.jsonl")
        (labeled,) = sync.doctor_files(root / "medical/labeled_data", doctor, "medical_records_labeled.jsonl")
        with labeled.open("rb") as source:
            labels = read_index(source, keys)
        original = path.read_bytes()
        lines = original.splitlines(keepends=True)
        local = read_index(lines, keys)
        if local.keys() != keys:
            raise ValueError(f"{doctor} 本地病历缺失")
        needed = {k for k, (_, r) in local.items() if k not in labels and not blank(r)}
        visits = {}
        if needed:
            print(f"{doctor} 从最新收费表复核 {len(needed)} 条", flush=True)
            valid = {sync.record_key(r) for line in lines if line.strip() and not blank(r := json.loads(line))}
            visits = load_visits(root / "medical/data/二期总院", doctor, needed, valid)
        snapshots = read_snapshots(engine, keys, columns)
        changed = 0
        for key, (i, record) in local.items():
            entry = dict(zip(sync.KEY_FIELDS, key))
            reference = targets[key][1]
            misses = set()
            try:
                if blank(record) or blank(reference):
                    raise ValueError("主诉现病史双空")
                if len(snapshots.get(key, [])) != 1:
                    raise ValueError("快照缺失或重复")
                payload, raw, outpatient = snapshots[key][0]
                if not outpatient or record.get("inquiry_method") != "门诊":
                    raise ValueError("非门诊")
                if key in labels:
                    ps = labels[key][1]["ps"]
                    source = "标注"
                else:
                    ps = rebuild(key, visits.get(key), misses)
                    source = "收费"
                if not ps or is_split(ps) or not all(_drug_lists(p) for p in ps):
                    raise ValueError("目标处方仍拆方或明细为空")
                if any(r.get("ps") not in (reference["ps"], ps) for r in (record, payload)):
                    raise ValueError("原处方已被另行修改")
            except ValueError as exc:
                issues.append({**entry, "原因": str(exc), "record": record})
                counts[str(exc)] += 1
                continue
            counts[source] += 1
            local_ps, remote_ps = record["ps"], payload["ps"]
            if local_ps != ps:
                lines[i] = replace_top_level_field(lines[i].decode("utf-8"), "ps", ps).encode("utf-8")
                changed += 1
                counts["本地"] += 1
            if remote_ps != ps:
                counts["快照"] += 1
            if local_ps != ps or remote_ps != ps:
                changes[key] = (local_ps, remote_ps, raw, ps)
            report.append(
                {
                    **entry,
                    "来源": source,
                    "原处方数": len(local_ps),
                    "本地变更": local_ps != ps,
                    "快照变更": remote_ps != ps,
                    "未匹配药名": sorted(misses),
                    "ps": ps,
                }
            )
        if changed:
            plans.append(FilePlan(path, original, b"".join(lines), len(lines), changed))
    write_report(out, "处方核对", report)
    write_report(out, "跳过病历", issues)
    print(dict(counts), flush=True)
    if apply and changes:
        apply_changes(engine, columns, plans, changes, out)
        print("已写入并回读校验", len(changes), "条")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="默认仅核对，输出报告")
    mode.add_argument("--apply", action="store_true", help="备份并更新本地和快照的 ps")
    args = parser.parse_args()
    engine = sync.snapshot.snapshot_engine(1)
    try:
        run(engine, apply=args.apply)
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
