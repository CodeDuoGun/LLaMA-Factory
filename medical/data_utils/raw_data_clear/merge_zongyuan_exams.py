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

"""将总院本地处理、标注病历中的体格检查与辅助检查归入现病史，默认预览."""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from medical.data_utils.raw_data_clear.reprocess_xiqu_order_sn import (  # noqa: E402
    FilePlan,
    atomic_replace_many,
    replace_top_level_field,
)
from medical.data_utils.zongyuan_history import is_zongyuan_outpatient, merge_exams  # noqa: E402


def plan_file(path: Path) -> FilePlan | None:
    original = path.read_bytes()
    lines = original.splitlines(keepends=True)
    matched = changed = 0
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError("病历必须为对象")
            if not is_zongyuan_outpatient(record):
                continue
            matched += 1
            changes = merge_exams(record)
            if not changes:
                continue
            text = line.decode("utf-8")
            for field, value in changes.items():
                text = replace_top_level_field(text, field, value)
            if json.loads(text) != record | changes:
                raise ValueError("回写校验失败")
            lines[index] = text.encode("utf-8")
            changed += 1
        except ValueError as exc:
            raise ValueError(f"{path}:{index + 1} {exc}") from exc

    if matched:
        print(f"{path}：总院门诊 {matched} 条，待修改 {changed} 条", flush=True)
    return FilePlan(path, original, b"".join(lines), matched, changed) if changed else None


def run(processed_dir: Path, labeled_dir: Path, *, apply: bool = False) -> int:
    plans = []
    for root, filename in (
        (processed_dir, "medical_records_ai.jsonl"),
        (labeled_dir, "medical_records_labeled.jsonl"),
    ):
        for path in sorted(root.glob(f"doctor_*/{filename}")):
            if plan := plan_file(path):
                plans.append(plan)
    total = sum(plan.changed_count for plan in plans)
    print(f"待修改 {len(plans)} 个文件、{total} 条病历。")
    if not apply or not plans:
        print("未写入文件。")
        return total

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    for plan in plans:
        path = plan.path
        backup = path.with_name(f"{path.parent.name}_总院检查合入现病史前_{stamp}_{path.name}.bak")
        with open(backup, "xb", opener=lambda name, flags: os.open(name, flags, 0o600)) as stream:
            stream.write(plan.original_bytes)
        print(f"备份：{backup}")
    atomic_replace_many(plans)
    print(f"已写回 {total} 条病历。")
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=ROOT / "medical/processed_data")
    parser.add_argument("--labeled-dir", type=Path, default=ROOT / "medical/labeled_data")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="只预览（默认）")
    mode.add_argument("--apply", action="store_true", help="备份后原子写回本地文件")
    args = parser.parse_args()
    run(args.processed_dir, args.labeled_dir, apply=args.apply)


if __name__ == "__main__":
    """
    python medical/data_utils/raw_data_clear/merge_zongyuan_exams.py --dry-run

    python medical/data_utils/raw_data_clear/merge_zongyuan_exams.py --apply
    """
    main()
