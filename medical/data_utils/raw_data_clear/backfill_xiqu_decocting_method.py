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

"""按西区原始病历和处方表补齐标注病历中缺失的煎法。"""

import argparse
import json
from collections import Counter
from pathlib import Path

from medical.data_utils.raw_data_clear import clear_xiqu_records as xiqu
from medical.data_utils.raw_data_clear.convert_xiqu_drug_num import write_conversion
from medical.data_utils.raw_data_clear.reprocess_xiqu_order_sn import replace_top_level_field
from medical.data_utils.raw_data_clear.reprocess_xiqu_ps import prepare_file


def drug_signature(ps: dict) -> list[tuple[str, str, str]]:
    drugs = ps.get("drugs") or (ps.get("prescription_items") or {}).get("drugList", [])
    return sorted(
        (
            xiqu.clean_text(drug.get("drug_name")),
            xiqu.normalize_number(drug.get("drug_num")),
            xiqu.clean_text(drug.get("unit") or drug.get("unit_name")),
        )
        for drug in drugs
    )


def match_method(ps: dict, source: list[dict]) -> str:
    """只在同次就诊中匹配。处方缺失编号时，不依赖列表顺序。"""
    candidates = [p for p in source if p.get("drug_process_name") == ps.get("drug_process_name")]
    if ps.get("prescription_order_id"):
        candidates = [p for p in candidates if p.get("prescription_order_id") == ps["prescription_order_id"]]
    signature = drug_signature(ps)
    exact = [p for p in candidates if signature and drug_signature(p) == signature]
    if exact:
        candidates = exact
    else:
        # 部分标注修改过用量，只有同类型处方的煎法一致时才可回填。
        if len({p.get("decocting_method") for p in candidates}) != 1:
            return ""
        candidates = [p for p in candidates if signature and len(drug_signature(p)) == len(signature)]
    for field in ("use_limit", "usage_type"):
        if ps.get(field) and (not exact or len(candidates) > 1):
            candidates = [p for p in candidates if p.get(field) == ps[field]]
    methods = {xiqu.clean_text(p.get("decocting_method")) for p in candidates}
    return methods.pop() if len(methods) == 1 else ""


def duplicate_methods(items: list[dict], source: list[dict]) -> dict[int, str]:
    """无处方号的相同处方按原表出现顺序逐张对应。"""
    def key(ps):
        return (ps.get("drug_process_name"), ps.get("use_limit"), ps.get("usage_type"), tuple(drug_signature(ps)))

    groups = {}
    for index, ps in enumerate(items):
        groups.setdefault(key(ps), []).append(index)
    result = {}
    for signature, indices in groups.items():
        if len(indices) < 2 or not signature[-1] or any(items[i].get("prescription_order_id") for i in indices):
            continue
        methods = [xiqu.clean_text(p.get("decocting_method")) for p in source if key(p) == signature]
        if len(methods) == len(indices) and all(methods):
            pairs = dict(zip(indices, methods, strict=True))
            if all(xiqu.clean_text(items[i].get("decocting_method")) in {"", m} for i, m in pairs.items()):
                result.update(pairs)
    return result


def backfill(path: Path, source_dir: Path, dry_run: bool) -> None:
    # 完整重建的处方仅用于内存比对，写回时以原标注为准。
    original, rebuilt, _, _ = prepare_file(path, source_dir)
    lines = original.decode("utf-8").splitlines(keepends=True)
    stats = Counter()
    for i, (line, reference) in enumerate(zip(lines, rebuilt.decode("utf-8").splitlines(), strict=True)):
        if not line.strip():
            continue
        record = json.loads(line)
        source = json.loads(reference)["ps"]
        changed = False
        duplicates = None
        for j, ps in enumerate(record.get("ps") or [], 1):
            if ps.get("drug_process_name") not in {"饮片", "颗粒"} or xiqu.clean_text(ps.get("decocting_method")):
                continue
            method = match_method(ps, source)
            if not method and not ps.get("prescription_order_id"):
                if duplicates is None:
                    duplicates = duplicate_methods(record["ps"], source)
                method = duplicates.get(j - 1)
            if not method:
                print(f"待复核 第 {i + 1} 行，第 {j} 张处方")
                stats["待复核"] += 1
                continue
            ps["decocting_method"] = method
            stats[method] += 1
            changed = True
        if changed:
            lines[i] = replace_top_level_field(line, "ps", record["ps"])
            stats["变更病历"] += 1
    write_conversion(path, original, lines, stats, dry_run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="医生目录内的标注 JSONL")
    parser.add_argument("--source-dir", type=Path, default=xiqu.DEFAULT_DATA_DIR)
    parser.add_argument("--write", action="store_true", help="备份后写回，默认仅预览")
    args = parser.parse_args()
    backfill(args.input, args.source_dir, not args.write)
