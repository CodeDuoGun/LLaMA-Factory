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

"""归一张宗岐本地标注处方的 dosage、use_limit 和 usage_desc，默认仅预览."""

import argparse
import json
import os
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if __name__ == "__main__" and str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from medical.data_utils.raw_data_clear.reprocess_xiqu_order_sn import (  # noqa: E402
    FilePlan,
    atomic_replace_many,
    replace_top_level_field,
)


DEFAULT_INPUT = PROJECT_ROOT / "medical/labeled_data/doctor_168_张宗岐/medical_records_labeled.jsonl"
DOSAGES = ("14", "20", "30", "60", "120", "150")
SKIP_TYPES = ("中成药", "保健品", "西药")


def normalize_dosage(value: object) -> str:
    """仅依据 dosage 确定剂数，不从其他字段推断."""
    match = re.fullmatch(r"(\d+)\s*[剂付]?", str(value).strip())
    return match[1] if match and match[1] in DOSAGES else "30"


def process_file(path: Path, *, apply: bool = False) -> None:
    original = path.read_bytes()
    lines = original.decode("utf-8").splitlines(keepends=True)
    stats = Counter()
    counts = Counter()
    skipped = Counter()
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            if not isinstance(record, dict) or str(record.get("doctor_id")) != "168":
                raise ValueError("不是张宗岐的病历")
            prescriptions = record.get("ps", [])
            if not isinstance(prescriptions, list):
                raise ValueError("ps 必须是数组")
            stats["总病历"] += 1
            changed = False
            for i, ps in enumerate(prescriptions):
                if not isinstance(ps, dict):
                    raise ValueError(f"ps[{i}] 必须是对象")
                kind = str(ps.get("drug_process_name") or "").strip()
                if kind in SKIP_TYPES:
                    skipped[kind] += 1
                    continue
                dose = normalize_dosage(ps.get("dosage"))
                counts[dose] += 1
                fields = {
                    "dosage": dose,
                    "use_limit": f"{dose}_1_2",
                    "usage_desc": f"共{dose}剂， 每日一剂，每日两次",
                }
                if any(ps.get(key) != value for key, value in fields.items()):
                    ps.update(fields)
                    stats["变更处方"] += 1
                    changed = True
            if changed:
                lines[index] = replace_top_level_field(line, "ps", prescriptions)
                stats["变更病历"] += 1
        except ValueError as exc:
            raise ValueError(f"{path}:{index + 1} {exc}") from exc

    print(f"{path}：共 {stats['总病历']} 条病历、{counts.total() + skipped.total()} 张处方。")
    print(f"跳过 {skipped.total()} 张：", {kind: skipped[kind] for kind in SKIP_TYPES})
    print(f"纳入归一 {counts.total()} 张，归一后剂数分布：", {dose: counts[dose] for dose in DOSAGES})
    print(
        f"已符合规则 {counts.total() - stats['变更处方']} 张处方，"
        f"待修改 {stats['变更病历']} 条病历、{stats['变更处方']} 张处方。"
    )
    if not apply:
        print("dry-run：未写入文件。")
        return
    if not stats["变更病历"]:
        print("没有需要修改的处方，未写入文件。")
        return

    plan = FilePlan(path, original, "".join(lines).encode("utf-8"), stats["总病历"], stats["变更病历"])
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    backup_path = path.with_name(f"张宗岐_处方剂数用法归一前_{timestamp}_{path.name}.bak")
    with open(backup_path, "xb", opener=lambda name, flags: os.open(name, flags, 0o600)) as backup:
        backup.write(original)
    print(f"原文件备份：{backup_path}")
    atomic_replace_many([plan])
    print(f"已写回：{path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=f"{__doc__} 跳过{'、'.join(SKIP_TYPES)}。")
    parser.add_argument("--input-file", type=Path, default=DEFAULT_INPUT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="预览归一结果，不写文件（默认）")
    mode.add_argument("--apply", action="store_true", help="有变更时备份并写回本地输入文件")
    args = parser.parse_args()
    process_file(args.input_file, apply=args.apply)


if __name__ == "__main__":
    main()
