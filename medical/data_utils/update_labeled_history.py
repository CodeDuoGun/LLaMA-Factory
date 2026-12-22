# Copyright 2025 the LlamaFactory team.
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


"""按李佩文病史修正清单更新标注表。默认预览，传入 --apply 才写入。"""

import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from sqlalchemy import select


ROOT = Path(__file__).resolve().parents[1] / "labeled_data" / "doctor_164_李佩文"
TABLE = "mlops_annotation_medical_record"
FIELDS = {
    "现病史": ("new_medical_history",),
    "既往史": ("old_medical_history", "is_old_medical_history"),
    "个人史": ("personal_history", "is_personal_history"),
    "家族史": ("family_history", "is_family_history"),
    "过敏史": ("allergic_history", "is_allergic_history"),
    "婚育详情": ("birth_detail", "is_child_history", "is_marriage_history"),
}


def load_updates(root: Path = ROOT) -> dict:
    """只读取清单开头的单号汇总，不重复读取后面的分组列表。"""
    manifest = {}
    with (root / "history_correction_order_sn.txt").open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip() == "order_sn\t修正字段":
                break
        for line in stream:
            if not line.strip():
                break
            sn, labels = line.strip().split("\t")
            if not sn.isdigit() or sn in manifest:
                raise ValueError(f"清单单号重复或无效: {sn}")
            manifest[sn] = labels.split("、")
    if len(manifest) != 178 or sum(map(len, manifest.values())) != 403:
        raise ValueError("修正清单应包含 178 个咨询单、403 处病史修改")

    updates = {}
    with (root / "medical_records_labeled.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            sn = row["order_sn"]
            if sn not in manifest:
                continue
            if sn in updates or row["doctor_id"] != 164 or not row["id"] or not row["ai_processing_version"]:
                raise ValueError(f"标注记录重复或身份信息错误: {sn}")
            values = {key: row[key] for label in manifest[sn] for key in FIELDS[label]}
            if not all(isinstance(value, str) for value in values.values()):
                raise ValueError(f"病史字段不是字符串: {sn}")
            updates[sn] = (row["id"], row["ai_processing_version"], values)
    if missing := manifest.keys() - updates.keys():
        raise ValueError(f"标注文件缺少单号: {sorted(missing)}")
    return updates


def sync(conn, table, updates, *, apply=False, backup_dir=ROOT):
    """在调用方事务内校验、备份并更新，任一单号异常则抛错。"""
    c = table.c
    columns = sorted({key for _, _, values in updates.values() for key in values})
    query = select(c.id, c.order_sn, c.ai_processing_version, *(c[k] for k in columns)).where(
        c.doctor_id == 164, c.order_sn.in_(list(updates))
    )
    changes = []
    matched = set()
    for row in conn.execute(query.with_for_update() if apply else query).mappings():
        sn = row["order_sn"]
        record_id, version, values = updates[sn]
        if row["ai_processing_version"] != version:
            continue
        if sn in matched or row["id"] != record_id:
            raise ValueError(f"标注表记录重复或 ID 不符: {sn}")
        matched.add(sn)
        diff = {k: v for k, v in values.items() if row[k] != v}
        if diff:
            changes.append((sn, {k: row[k] for k in diff}, diff))
    if missing := updates.keys() - matched:
        raise ValueError(f"标注表缺少相应版本的咨询单: {sorted(missing)}")
    for sn, _, diff in changes:
        print(f"{sn}: {', '.join(diff)}")
    if not apply or not changes:
        return len(changes)

    with NamedTemporaryFile("w", encoding="utf-8", dir=backup_dir, prefix="history_backup_", suffix=".jsonl",
                            delete=False) as backup:
        for sn, before, _ in changes:
            record_id, version, _ = updates[sn]
            item = dict(id=record_id, doctor_id=164, order_sn=sn, ai_processing_version=version, **before)
            backup.write(json.dumps(item, ensure_ascii=False) + "\n")
        backup.flush()
        os.fsync(backup.fileno())
    print(f"原值备份: {backup.name}")
    for sn, _, diff in changes:
        record_id, version, _ = updates[sn]
        stmt = table.update().where(
            c.id == record_id, c.doctor_id == 164, c.order_sn == sn, c.ai_processing_version == version
        )
        if conn.execute(stmt.values(diff)).rowcount != 1:
            raise RuntimeError(f"未唯一更新: {sn}")
    return len(changes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="备份数据库原值并提交更新")
    args = parser.parse_args()
    updates = load_updates()
    from medical.data_utils.db_manager import db_manager

    table = db_manager.refresh_table(TABLE)
    with db_manager.connection(transactional=args.apply) as conn:
        count = sync(conn, table, updates, apply=args.apply)
    print(f"匹配 {len(updates)} 单，{'已更新' if args.apply else '待更新'} {count} 单")


if __name__ == "__main__":
    main()
