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

"""核对门诊收费明细、核销西区红冲、换算剂量、映射药名并合并同方；--apply 回写快照和本地 ps.

python medical/data_utils/snapshot_records/update_snapshot_prescription_ps.py --enable-online-mapping --doctor 刘根尚 --limit 12000 --dry-run
python medical/data_utils/snapshot_records/update_snapshot_prescription_ps.py --enable-online-mapping --doctor 820 --limit 12000 --workers 8 --apply
python medical/data_utils/snapshot_records/update_snapshot_prescription_ps.py --enable-online-mapping --doctor 820 953 --workers 8 --apply
python medical/data_utils/snapshot_records/update_snapshot_prescription_ps.py --enable-online-mapping --apply --failure-file ps_failed.jsonl
python medical/data_utils/snapshot_records/update_snapshot_prescription_ps.py --enable-online-mapping --apply --retry-file ps_failed.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import datetime
from functools import partial
from pathlib import Path

from sqlalchemy import func, literal, select, update
from sqlalchemy.orm import Session


ROOT = Path(__file__).resolve().parents[3]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from medical.constants import DOCTORS_MAPPING  # noqa: E402
from medical.data_utils.clear_tool import map_offline_drug_names  # noqa: E402
from medical.data_utils.raw_data_clear.reprocess_xiqu_order_sn import (  # noqa: E402
    FilePlan,
    atomic_replace_many,
    replace_top_level_field,
)
from medical.data_utils.snapshot_records import snapshot_orm as snapshot  # noqa: E402
from medical.data_utils.snapshot_records.snapshot_charges import MissingCharge, load_charges  # noqa: E402
from medical.data_utils.snapshot_records.snapshot_prescriptions import format_ps_text, normalize_ps  # noqa: E402


# 数据流（入口 run，按医生调用 process_file）：
# 1. processed_data 决定本次能处理哪些病历；labeled_data 只用于排除已标注病历。
# 2. 用病历三键找到唯一门诊快照。清洗以快照 payload.ps 为准，本地 ps 仅用于比较和回写。
# 3. 用本次就诊的收费明细核对处方号、核销和换算，再在同一条病历内统一药名、合并整方。
# 4. 预览只展示病历差异；--apply 按差异分别更新快照和本地。两种模式都可能登记未匹配药名。
DOCTORS = {str(i): DOCTORS_MAPPING[i] for i in (181, 403, 177, 127, 820, 425, 164, 953)}
KEY_FIELDS = ("doctor_id", "patient_id", "order_sn")
RecordKey = tuple[str, str, str]


def text(value) -> str:
    return "" if value is None else str(value).strip()


def record_key(record: dict) -> RecordKey:
    # Excel、JSON 和数据库可能分别用数字或字符串表示同一个 ID。这里只对齐类型和首尾空白，
    # 不把字符串转成整数，以免丢掉前导零；病历的 order_sn 也不能用 ps 中的处方号代替。
    return text(record.get("doctor_id")), text(record.get("patient_id")), text(record.get("order_sn"))


def doctor_files(root, doctor, filename):
    # 历史目录可能是 doctor_678_刘根尚 或 doctor_二期总院_钱彦方，目录编号不作为病历键。
    return sorted(root.glob(f"doctor_*_{DOCTORS[doctor]}/{filename}"))


def load_labels(root, doctors):
    # 同一医生的多个历史标注目录取并集。没有标注文件或行内三键不全时，无法可靠判断
    # 哪些病历已被人工处理，必须在启动任何写入前终止，不能按“全部未标注”继续。
    labels = set()
    for doctor in doctors:
        paths = doctor_files(root, doctor, "medical_records_labeled.jsonl")
        if not paths:
            raise ValueError(f"缺少医生 {doctor} 的标注文件，取消处理")
        for path in paths:
            with path.open(encoding="utf-8") as source:
                for number, line in enumerate(source, 1):
                    if line.strip():
                        key = record_key(json.loads(line))
                        if not all(key):
                            raise ValueError(f"{path}:{number} 标注病历缺少匹配键")
                        labels.add(key)
    return labels


def snapshot_columns(engine):
    return set(snapshot.snapshot_model(engine).__table__.columns.keys())


def fetch_snapshots(engine, doctor, batch, columns):
    """按医生和订单批查；只接受三键完全匹配且表列与 payload 不冲突的快照."""
    # 第一次筛选只用医生和订单号，便于一次查询一批病历。旧表可能只在 payload 内保存
    # patient_id，因此还要在下方按患者精确匹配，不能把 SQL 返回的第一行直接当成目标。
    orders = sorted({key[2] for key in batch})
    model = snapshot.snapshot_model(engine)
    patient = model.patient_id if "patient_id" in columns else literal(None)
    method = "inquiry_method" in columns
    fields = [model.order_sn, model.doctor_id, patient, model.payload]
    if method:
        fields.append(model.inquiry_method)
    statement = select(*fields).where(model.doctor_id == doctor, model.order_sn.in_(orders))
    with Session(engine) as session:
        rows = session.execute(statement).all()

    matches = defaultdict(list)
    for sn, doctor_id, patient_id, raw, *extra in rows:
        if text(doctor_id) != doctor:
            continue
        try:
            record = json.loads(raw) if isinstance(raw, (str, bytes)) else raw
        except (ValueError, UnicodeError):
            continue
        if not isinstance(record, dict):
            continue
        row_key = (doctor, text(patient_id), text(sn))
        payload_key = record_key(record)
        # 允许某一侧缺字段，但两侧都提供值时必须一致。保留所有合格候选，让调用方区分
        # “没有可用快照”和“同一病历匹配多行”，防止后读到的行覆盖先前的候选。
        if any(a and b and a != b for a, b in zip(row_key, payload_key, strict=True)):
            continue
        key = (doctor, row_key[1] or payload_key[1], row_key[2])
        if key in batch:
            # 仅在表里没有 inquiry_method 列时才回退到 payload。列存在但为空，或两处
            # 明确冲突，均不按门诊处理。仍返回该行，便于记录为跳过而非快照缺失。
            payload_method = text(record.get("inquiry_method"))
            inquiry = text(extra[0]) if method else payload_method
            outpatient = inquiry == "门诊" and payload_method in ("", "门诊")
            matches[key].append((record, raw, outpatient))
    return matches


def snapshot_ps_statement(engine, key, raw, updated, columns):
    """构造仅替换 ps 的更新语句，供单条和批量事务共用并发校验."""
    model = snapshot.snapshot_model(engine)
    # 与 fetch_snapshots 保持相同的患者 ID 取值顺序：优先非空的表列，其次才是 JSON 字段。
    patient = func.json_extract(model.payload, "$.patient_id")
    if engine.dialect.name != "sqlite":
        patient = func.json_unquote(patient)
    patient = func.trim(patient)
    if "patient_id" in columns:
        patient = func.coalesce(func.nullif(func.trim(model.patient_id), ""), patient)

    # 三键定位病历，读取时的完整 payload 则用于检测并发修改，包括 ps 之外的字段。
    # json_extract(data, "$") 把序列化文本还原成 JSON 数组，避免把 ps 写成带引号的字符串。
    data = json.dumps(updated, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    statement = (
        update(model)
        .where(
            model.doctor_id == key[0],
            patient == key[1],
            model.order_sn == key[2],
            snapshot.original_payload(engine, model.payload, raw),
        )
        .values(payload=func.json_replace(model.payload, "$.ps", func.json_extract(data, "$")))
        .execution_options(synchronize_session=False)
    )
    # 独立列不在 payload 并发校验中，写入时还需再次确认问诊方式。
    if "inquiry_method" in columns:
        statement = statement.where(func.trim(model.inquiry_method) == "门诊")
    return statement


def update_snapshot_ps(engine, key, raw, updated, columns):
    """按三键和读取时的原始快照更新一行，拒绝覆盖并发改动."""
    statement = snapshot_ps_statement(engine, key, raw, updated, columns)
    with Session(engine) as session, session.begin():
        if session.execute(statement).rowcount != 1:
            raise snapshot.ConcurrentChangeError


def read_retry(path):
    # 失败文件中的 record 和行号只用于排查。重试按三键重新读取当前本地行、标注和快照，
    # 即使文件已经重新排序，也不会把失败时保留的旧病历覆盖回去。
    keys = {}
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            if line.strip():
                failure = json.loads(line)
                key = record_key(failure["key"])
                if not all(key):
                    raise ValueError(f"失败文件第 {number} 行缺少三键，需先修正原记录再重新扫描")
                keys[key] = failure.get("snapshot_written") is True
    return keys


def error_code(exc):
    # 驱动异常可能包含病历或 SQL 参数，只打印固定代码或异常类型。
    if type(exc) is ValueError and str(exc).isascii() and str(exc).isidentifier():
        return str(exc)
    return type(exc).__name__


def process_file(args, engine, path, doctor, labels, retry, pool, write_failure, columns, limit, stats):
    # 用行下标关联原始字节和待替换行，保留空行、换行符和无需更新的行。original 还用于
    # 最后替换文件时核验版本，防止长时间查询快照期间覆盖其他人刚保存的修改。
    original = path.read_bytes()
    lines = original.splitlines(keepends=True)
    counts = Counter()
    indices = defaultdict(list)
    local_only = {key for key, written in (retry or {}).items() if written}

    def skip(index, key, category, reason):
        counts[category] += 1
        if not args.hide_skipped:
            print(f"[跳过] doctor_id={key[0]} order_sn={key[2] or '未提供'} 行={index + 1} 原因={reason}")

    def fail(index, key, reason, record=None):
        # 拿到快照后清洗失败时，调用方会传入快照原文解析出的病历；查询前或文件写入
        # 阶段失败则保留本地行。只有已确认快照提交成功的病历才标记 snapshot_written。
        if record is None:
            try:
                record = json.loads(lines[index])
            except ValueError:
                record = lines[index].decode("utf-8", errors="replace")
        details = {
            "key": dict(zip(KEY_FIELDS, key, strict=True)),
            "file": str(path),
            "line": index + 1,
            "error": reason,
            "record": record,
        }
        if key in local_only:
            details["snapshot_written"] = True
        write_failure(details)
        print(
            f"ERROR 处理失败 doctor_id={doctor} order_sn={key[2] or '未提供'} 行={index + 1} 原因={reason}",
            file=sys.stderr,
            flush=True,
        )
        counts["failed"] += 1

    # 先扫完整个文件再截取目标，才能识别第一行和上限以外的另一行使用同一三键的情况。
    # 重试也要重新排除已标注病历，避免处理失败后又被人工标注的记录。
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError("invalid_record")
        except ValueError:
            if retry is None:
                fail(index, (doctor, "", ""), "invalid_record")
            else:
                skip(index, (doctor, "", ""), "not_retry", "无法解析病历，不能匹配重试名单")
            continue
        key = record_key(record)
        if key[0] and key[0] != doctor:
            skip(index, key, "other_doctor", f"医生编号与当前医生 {doctor} 不符")
            continue
        if retry is not None and key not in retry:
            skip(index, key, "not_retry", "不在本次重试名单")
            continue
        if not all(key):
            fail(index, key, "missing_identity", record)
        elif key in labels:
            skip(index, key, "labeled", "已标注（三键匹配）")
        else:
            indices[key].append(index)

    # --limit 限制跨医生待查询的病历数，不是成功更新数。已标注和重复键不占名额；
    # 查询后才发现的非门诊、缺处方或查询失败仍占名额，不再从后面的行补足。
    targets = {}
    for key, positions in indices.items():
        if len(positions) > 1:
            for index in positions:
                fail(index, key, "duplicate_processed")
        elif limit is None or len(targets) < limit:
            targets[key] = positions[0]
        else:
            skip(positions[0], key, "over_limit", f"已达到 --limit {args.limit} 条未标注病历上限")
    print(
        f"{path.parent.name} 已标注跳过={counts['labeled']} 超出上限跳过={counts['over_limit']} "
        f"待查快照={len(targets)} 剩余可用名额={'不限' if limit is None else limit - len(targets)}",
        flush=True,
    )
    if not targets:
        return counts, 0

    charges = None
    charge_error = None

    def process_one(key, index, source, raw):
        # 一个任务只处理一条病历。changes 随任务返回给主线程累加，避免并发修改共享计数。
        changes = Counter()
        sync_only = key in local_only
        # ChargeIndex.prepare 先定位就诊：西区用原门诊号和就诊日期，总院用患者和病历 ID
        # 找到唯一就诊 ID。逐张核对处方号后才继续，任一张缺失会在药名登记前跳过整条病历。
        # 常规清洗先核销西区红冲，再用原药名和收费单量换算，避免已冲销药品参与换算。
        prepared, usage = charges.prepare(key, source, changes, local_only=sync_only)
        if sync_only:
            # 上次已提交快照但文件写入失败，直接同步最新快照，避免重复映射药名。
            updated = prepared
            if not isinstance(updated, list):
                raise ValueError("invalid_ps")
        else:
            # 人工映射按医生查找；线上主药品表是可选的第二步。预览也会将未匹配药名
            # 登记在本地清单，只有 --apply 才向数据库的人工映射表登记。
            mapper = partial(
                map_offline_drug_names,
                doctor_id=int(doctor),
                order_sn=key[2],
                enable_online_mapping=args.enable_online_mapping,  # TODO 记录主药品表中别名映射的药品
                save_to_db=args.apply,
            )
            # 先根据用法、煎法归一剂型，再映射药名，最后比较整方。药品内容相同只说明
            # 是候选；用法、频次等也兼容时才累加剂数。例如每日一次和每日两次不能合并。
            updated = normalize_ps(prepared, usage, map_drugs=mapper, stats=changes)

        local = json.loads(lines[index]).get("ps")
        # 整方核销后可能合法地剩下空数组，补写时也可能读到这个结果。其他情况下
        # 不允许用空结果清掉本地已有的处方。
        if not updated and local and not changes["整张红冲"] and not sync_only:
            raise ValueError("empty_snapshot_ps")
        # 先在内存中生成本地替换行，再提交这一条快照。若快照写入失败，任务抛出异常，
        # 替换行不会进入 changed；两端原值不同时，也可能只需要修正其中一端。
        replacement = None
        if args.apply and updated != local:
            replacement = replace_top_level_field(lines[index].decode("utf-8"), "ps", updated).encode("utf-8")
        if args.apply and updated != source["ps"]:
            try:
                update_snapshot_ps(engine, key, raw, updated, columns)
            except Exception as exc:
                raise ValueError(f"snapshot_write_{error_code(exc)}") from exc
        return updated, local, replacement, changes

    changed = {}
    keys = list(targets)
    for start in range(0, len(keys), args.batch_size):
        batch = {key: targets[key] for key in keys[start : start + args.batch_size]}
        try:
            matches = fetch_snapshots(engine, doctor, batch, columns)
        except Exception as exc:
            for key, index in batch.items():
                fail(index, key, f"snapshot_query_{error_code(exc)}")
            continue
        jobs = {}
        for key, index in batch.items():
            rows = matches[key]
            if len(rows) != 1:
                fail(index, key, "duplicate_snapshot" if rows else "missing_snapshot")
                continue
            source, raw, outpatient = rows[0]
            if not outpatient:
                skip(index, key, "not_outpatient", "快照 inquiry_method 非门诊、缺失或与 payload 不符")
                continue
            # 只有遇到首条需要处理的门诊快照才读 Excel，索引随后按医生跨批次复用。
            # 表读取异常影响该医生的所有待处理门诊；单次就诊缺收费记录则由 MissingCharge 单独跳过。
            if charges is None and charge_error is None:
                try:
                    charges = load_charges(args.data_dir, DOCTORS[doctor], targets)
                except Exception as exc:
                    charge_error = f"charge_file_{error_code(exc)}"
            if charge_error:
                fail(index, key, charge_error, source)
                continue
            jobs[pool.submit(process_one, key, index, source, raw)] = (key, index, source)
        # 所有任务已提交并发执行，按病历原顺序输出每一组对比。
        for future, (key, index, source) in jobs.items():
            try:
                updated, local, replacement, changes = future.result()
            except MissingCharge as exc:
                skip(index, key, "missing_prescription", str(exc))
                continue
            except Exception as exc:
                fail(index, key, error_code(exc), source)
                continue
            stats.update(changes)
            snapshot_changed = updated != source["ps"]
            local_changed = updated != local
            if not snapshot_changed and not local_changed:
                counts["unchanged"] += 1
                status = "无需更新（快照和本地均一致）"
            elif not args.apply:
                counts["would_update"] += 1
                target = "快照和本地" if snapshot_changed and local_changed else "快照" if snapshot_changed else "本地"
                status = f"预计更新{target}（预演）"
            else:
                if snapshot_changed:
                    counts["snapshot_updated"] += 1
                    # 数据库事务已提交。若稍后整份 JSONL 替换失败，fail 会据此记录
                    # snapshot_written，重试时只同步本地，避免对已经清洗的快照再次处理。
                    local_only.add(key)
                if replacement is not None:
                    changed[index] = replacement
                else:
                    counts["updated"] += 1
                status = "快照已更新" if snapshot_changed else "快照已一致"
                status += "，待写入本地" if local_changed else "，本地已一致"
            # 整张红冲和同方合并都会减少处方张数。合并三张同方只算一组，但减少两张。
            merged = len(source["ps"]) - changes["整张红冲"] - len(updated)
            if merged:
                counts["merged_prescriptions"] += merged
            if not args.hide_ps:
                before = source["ps"]
                details = [
                    f"[{status}] doctor_id={doctor} order_sn={key[2]} 行={index + 1} "
                    f"处方 {len(before)} 张 → {len(updated)} 张",
                    "处理前 ps（快照）",
                    format_ps_text(before),
                ]
                if local != before:
                    details.extend(["本地原 ps（与快照不同）", format_ps_text(local)])
                details.extend(["处理后 ps", format_ps_text(updated)])
                print("\n".join(details), flush=True)
        print(f"doctor_id={doctor} 已处理 {start + len(batch)}/{len(targets)}", flush=True)

    if changed:
        # 各批次的成功行在这里一次性替换。文件替换和快照事务并非同一事务，只有文件
        # 落盘成功后，待写入本地的病历才能计入 updated；失败则逐行留下重试记录。
        data = b"".join(changed.get(i, line) for i, line in enumerate(lines))
        try:
            atomic_replace_many([FilePlan(path, original, data, len(lines), len(changed))])
        except Exception as exc:
            for index in changed:
                fail(index, record_key(json.loads(lines[index])), f"write_{error_code(exc)}")
        else:
            counts["local_updated"] += len(changed)
            counts["updated"] += len(changed)
    return counts, len(targets)


def print_summary(args, counts: Counter, stats: Counter) -> None:
    # counts 以病历最终状态计数；同一条病历可能写入两端，不能把两端写入数相加。
    # stats 记录清洗阶段的变更量（处方张数、药品明细数等），并非本地文件的写入行数。
    processed = counts["would_update"] + counts["updated"] + counts["unchanged"]
    skipped = sum(
        counts[key]
        for key in ("labeled", "over_limit", "not_retry", "other_doctor", "not_outpatient", "missing_prescription")
    )
    total = processed + skipped + counts["failed"]
    mode = "处理" if args.apply else "预览"
    print(
        f"文件{mode}完成：共 {total} 条，处理 {processed} 条，跳过 {skipped} 条，失败 {counts['failed']} 条"
        + ("" if args.apply else "，未写入病历文件及快照库")
    )
    print(
        f"跳过原因：已标注跳过(labeled)={counts['labeled']} 超出上限跳过={counts['over_limit']} "
        f"非本次重试={counts['not_retry']} 医生不符={counts['other_doctor']} "
        f"非门诊或问诊方式异常={counts['not_outpatient']} 处方表未匹配={counts['missing_prescription']}"
    )
    if args.apply:
        print(
            f"回写结果：已更新={counts['updated']} 无需更新={counts['unchanged']} "
            f"快照写入={counts['snapshot_updated']} 本地写入={counts['local_updated']}"
        )
    else:
        print(f"预览结果：预计更新(would_update)={counts['would_update']} 无需更新={counts['unchanged']}")
    print(
        f"西区红冲：涉及 {stats['红冲病历']} 条病历，剔除 {stats['红冲明细']} 条明细，"
        f"其中整张移除 {stats['整张红冲']} 张处方"
    )
    for name in ("配方颗粒", "普通单位转克"):
        print(f"本次{name}换算：{stats[name + '病历']} 条病历，{stats[name + '明细']} 条药品明细")
    print(f"药名变更：{stats['mapped_records']} 条病历，{stats['mapped_drugs']} 条药品明细")
    print(f"用法和煎法修正：用法 {stats['usage_type']} 张，煎法 {stats['decocting_method']} 张")
    print(f"剂型归一：转饮片 {stats['饮片']} 张，制膏转膏方 {stats['膏方']} 张，打粉转粉剂 {stats['粉剂']} 张")
    print(
        f"含重复整方的病历 {stats['duplicate_records']} 条；重复整方 {stats['duplicate_groups']} 组，"
        f"按用法、频次等分组后可合并 {stats['mergeable_groups']} 组，"
        f"{'本次' if args.apply else '预计'}合并 {stats['mergeable_groups']} 组，减少 {counts['merged_prescriptions']} 张处方"
    )
    print(f"中成药/西药同名明细 {stats['same_name_groups']} 组（仅统计，不合并）", flush=True)


def run(args, engine):
    retry = read_retry(args.retry_file) if args.retry_file else None
    doctors = [d for d in args.doctor if retry is None or any(key[0] == d for key in retry)]
    files = {}
    for doctor in doctors:
        paths = doctor_files(args.processed_dir, doctor, "medical_records_ai.jsonl")
        if len(paths) > 1:
            raise ValueError(f"医生 {doctor} 有多个处理文件，无法确定唯一写入目标")
        if paths:
            files[doctor] = paths[0]
    if not files:
        raise ValueError("未找到指定医生的 medical_records_ai.jsonl")
    labels = load_labels(args.labeled_dir, files)
    columns = snapshot_columns(engine)
    counts = Counter()
    stats = Counter()
    remaining = args.limit
    print(
        f"回写快照和本地={args.apply} 未匹配药名登记到{'映射表' if args.apply else '本地清单'} "
        f"线上映射={args.enable_online_mapping} "
        f"未标注病历上限={args.limit or '不限'}",
        flush=True,
    )
    with ExitStack() as stack, ThreadPoolExecutor(max_workers=args.workers) as pool:
        failed = None

        def write_failure(details):
            nonlocal failed
            if failed is None:
                # 失败记录可能含完整病历。首条失败时才独占创建文件，限制为当前用户读写，
                # 避免覆盖上一次的重试清单，也避免无失败时留下空文件。
                args.failure_file.parent.mkdir(parents=True, exist_ok=True)
                failed = stack.enter_context(
                    open(args.failure_file, "x", encoding="utf-8", opener=lambda p, f: os.open(p, f, 0o600))
                )
                print(f"失败文件={args.failure_file}", file=sys.stderr, flush=True)
            print(json.dumps(details, ensure_ascii=False), file=failed, flush=True)

        for doctor, path in files.items():
            result, scanned = process_file(
                args, engine, path, doctor, labels, retry, pool, write_failure, columns, remaining, stats
            )
            counts.update(result)
            if remaining is not None:
                remaining -= scanned
                if not remaining:
                    break
    print_summary(args, counts, stats)
    return counts


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--doctor",
        "--doctors",
        "--doctor-id",
        "--doctor-ids",
        action="extend",
        nargs="+",
        default=[],
        help=f"医生姓名或 ID，可传多个，默认且仅限 {', '.join(DOCTORS)}",
    )
    parser.add_argument("--labeled-dir", type=Path, default=ROOT / "medical/labeled_data")
    parser.add_argument("--processed-dir", type=Path, default=ROOT / "medical/processed_data")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "medical/data", help="含二期总院和二期西区的目录")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch-size", "--batchsize", type=int, default=200)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="预览处方差异，未匹配药名只登记到本地清单（默认）")
    mode.add_argument("--apply", action="store_true", help="回写快照 payload.ps 和本地 ps，未匹配药名登记到映射表")
    parser.add_argument("--enable-online-mapping", action="store_true", help="人工药名映射后再匹配线上主药品表")
    parser.add_argument("--hide-skipped", action="store_true", help="隐藏逐条跳过日志，保留汇总")
    parser.add_argument("--hide-ps", action="store_true", help="隐藏逐条处方对比，保留汇总")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--limit", type=int, help="最多查询的未标注病历数")
    selection.add_argument("--retry-file", type=Path, help="仅重试上次失败的记录，重新读取最新数据及标注")
    parser.add_argument(
        "--failure-file", type=Path, default=Path(f"snapshot_ps_failed_{datetime.now():%Y%m%d_%H%M%S_%f}.jsonl")
    )
    args = parser.parse_args(argv)
    by_name = {name: doctor for doctor, name in DOCTORS.items()}
    requested = [part.strip() for value in args.doctor for part in value.split(",")]
    args.doctor = list(dict.fromkeys(by_name.get(value, value) for value in requested)) or list(DOCTORS)
    if any(doctor not in DOCTORS for doctor in args.doctor):
        parser.error(f"仅允许处理以下医生：{', '.join(DOCTORS)}")
    if min(args.workers, args.batch_size, args.limit if args.limit is not None else 1) < 1:
        parser.error("并发数、批大小和扫描上限必须为正整数")
    return args


def main():
    args = parse_args()
    engine = snapshot.snapshot_engine(args.workers)
    try:
        return int(run(args, engine)["failed"] > 0)
    finally:
        engine.dispose()


if __name__ == "__main__":
    raise SystemExit(main())
