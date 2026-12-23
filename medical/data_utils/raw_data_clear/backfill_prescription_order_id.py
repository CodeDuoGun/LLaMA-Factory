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

"""从二期西区、总院处方表补齐标注 JSONL 的 ps[].prescription_order_id。"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from medical.data_utils.prescription_output import assign_prescription_order_ids, ensure_prescription_order_id
from medical.data_utils.raw_data_clear import clear_xiqu_records as xiqu
from medical.data_utils.raw_data_clear import clear_zongyuan_records as zy
from medical.data_utils.raw_data_clear import reprocess_xiqu_ps, reprocess_zongyuan_ps
from medical.data_utils.raw_data_clear.backfill_xiqu_decocting_method import drug_signature
from medical.data_utils.raw_data_clear.convert_xiqu_drug_num import write_conversion
from medical.data_utils.raw_data_clear.reprocess_xiqu_order_sn import replace_top_level_field


FIELD = "prescription_order_id"


def match_ids(items: list[dict], source: list[dict]) -> int:
    """先匹配明细和药名，再按病历分配缺失编号，返回参与自增的处方数。"""
    for ps in items:
        ensure_prescription_order_id(ps)
    def prescription_key(ps):
        return ps[FIELD], (ps.get("drug_process_name") or "").strip()

    used = {prescription_key(ps) for ps in items if ps[FIELD]}
    remaining = [p for p in source if p.get(FIELD) and prescription_key(p) not in used]
    pending = [p for p in items if not p[FIELD]]
    for names_only in (False, True):
        def key(ps):
            drugs = drug_signature(ps)
            return (
                (ps.get("drug_process_name") or "").strip(),
                tuple(d[0] for d in drugs) if names_only else tuple(drugs),
            )

        groups = defaultdict(list)
        for ps in pending:
            if not ps[FIELD]:
                groups[key(ps)].append(ps)
        for signature, targets in groups.items():
            if not signature[1]:
                continue
            candidates = [p for p in remaining if key(p) == signature]
            for ps in targets:
                matches = candidates.copy()
                for field in ("decocting_method", "use_limit", "usage_type"):
                    if ps.get(field) and any(p.get(field) for p in matches):
                        matches = [p for p in matches if p.get(field) == ps[field]]
                if len(matches) > 1:
                    # 完全重复的处方仅在两边张数一致时按原表顺序对应。
                    fields = ("decocting_method", "use_limit", "usage_type")
                    same = [t for t in targets if not t[FIELD] and all(t.get(k) == ps.get(k) for k in fields)]
                    if len(same) != len(matches) or names_only:
                        continue
                if matches:
                    chosen = matches[0]
                    ps[FIELD] = chosen[FIELD]
                    candidates.remove(chosen)
                    remaining.remove(chosen)

    # 0 在匹配阶段表示缺号，分配后则是有效的首个本地编号。
    unmatched = sum(not ps[FIELD] for ps in items)
    assign_prescription_order_ids(items)
    return unmatched


def prepare_backfill(
    path: Path, xiqu_dir: Path, zy_dir: Path, *, convert_units: bool = False
) -> tuple[bytes, list[str], Counter] | None:
    doctor = path.parent.name.rsplit("_", 1)[-1]
    west = (xiqu_dir / f"{doctor}.xlsx").is_file()
    general = list(zy_dir.glob(f"{doctor}-门诊收费明细*.xlsx"))
    if west and general:
        raise ValueError(f"{doctor} 同时存在于两个院区，请指定源目录")
    if west:
        original, rebuilt, _, _ = reprocess_xiqu_ps.prepare_file(path, xiqu_dir, online_dir=xiqu_dir.parent / "二期online")
    elif general:
        files = {name: (a, b) for name, a, b in zy.discover_phase2_doctor_files(zy_dir)}
        original, rebuilt, _, _ = reprocess_zongyuan_ps.prepare_file(path, *files[doctor])
    else:
        print(path, "未找到西区或总院源表，跳过")
        return

    lines = original.decode("utf-8").splitlines(keepends=True)
    stats = Counter()
    if convert_units:
        from medical.data_utils.raw_data_clear import convert_xiqu_drug_num, convert_zongyuan_drug_num

        if west:
            doses = convert_xiqu_drug_num.convert_lines(lines, xiqu_dir, doctor)
        else:
            doses = convert_zongyuan_drug_num.convert_lines(lines, *files[doctor])
        doses.pop("变更病历", None)
        stats.update(doses)
    seen = {}
    for i, (line, ref) in enumerate(zip(lines, rebuilt.decode("utf-8").splitlines(), strict=True)):
        if not line.strip():
            continue
        record = json.loads(line)
        order = str(record["order_sn"]).strip()
        items = record.get("ps") or []
        before = [p.get(FIELD) for p in items]
        stats["本地编号处方"] += match_ids(items, json.loads(ref).get("ps") or [])
        after = [p[FIELD] for p in items]
        for index, ps in enumerate(items, 1):
            number = ps[FIELD]
            process = (ps.get("drug_process_name") or "").strip()
            key = (order, number, process)
            location = f"第 {i + 1} 行第 {index} 张处方"
            if key in seen:
                raise ValueError(
                    f"{path} {seen[key]}与{location}存在重复组合："
                    f"order_sn={order}, {FIELD}={number}, drug_process_name={process}，取消写入"
                )
            seen[key] = location
        stats["新增处方号"] += sum(a != b and not a for a, b in zip(before, after, strict=True))
        if before != after:
            lines[i] = replace_top_level_field(line, "ps", items)
            stats["变更病历"] += 1
    return original, lines, stats


def backfill(path: Path, xiqu_dir: Path, zy_dir: Path, write: bool) -> None:
    prepared = prepare_backfill(path, xiqu_dir, zy_dir)
    if prepared is not None:
        write_conversion(path, *prepared, dry_run=not write)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", required=True, help="医生目录或标注 JSONL 文件")
    parser.add_argument("--xiqu-dir", type=Path, default=xiqu.DEFAULT_DATA_DIR)
    parser.add_argument("--zongyuan-dir", type=Path, default=zy.DEFAULT_PHASE2_DATA_DIR)
    parser.add_argument("--write", action="store_true", help="备份并写回，默认预览")
    args = parser.parse_args()
    for item in args.input:
        path = item / "medical_records_labeled.jsonl" if item.is_dir() else item
        backfill(path, args.xiqu_dir, args.zongyuan_dir, args.write)


if __name__ == "__main__":
    """
    去掉   --write， 为仅预览
    PYTHONPATH=. python -m medical.data_utils.raw_data_clear.backfill_prescription_order_id \
  --input medical/labeled_data/doctor_* \
  --write

处理单个医生
    PYTHONPATH=. python -m medical.data_utils.raw_data_clear.backfill_prescription_order_id \
  --input medical/labeled_data/doctor_820_刘根尚/medical_records_labeled.jsonl \
  --write

    """
    main()
