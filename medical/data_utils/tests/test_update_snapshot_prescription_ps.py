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
from unittest.mock import MagicMock

import pytest
from openpyxl import Workbook

from medical.data_utils.snapshot_records import update_snapshot_prescription_ps as script


def write_records(path, *records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")


def read_records(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def record(sn, patient=1, doctor=820):
    return {
        "doctor_id": doctor,
        "patient_id": patient,
        "order_sn": sn,
        "inquiry_method": "门诊",
        "ps": [{"prescription_order_id": 12}],
    }


def snapshot_engine(*payloads):
    engine = MagicMock()
    query = engine.connect.return_value.__enter__.return_value.exec_driver_sql
    query.return_value.all.return_value = [(r["order_sn"], r["doctor_id"], None, json.dumps(r)) for r in payloads]

    def update(sql, params):
        data, doctor, patient, order, original, *guard = params
        rows = query.return_value.all.return_value
        for i, (sn, doctor_id, patient_id, raw, *method) in enumerate(rows):
            payload = json.loads(raw)
            key = (str(doctor_id), str(patient_id or payload.get("patient_id")), str(sn))
            if key == (doctor, patient, order) and original == raw and (not guard or guard == method):
                payload["ps"] = json.loads(data)
                rows[i] = (sn, doctor_id, patient_id, json.dumps(payload), *method)
                return MagicMock(rowcount=1)
        return MagicMock(rowcount=0)

    engine.begin.return_value.__enter__.return_value.exec_driver_sql.side_effect = update
    return engine


@pytest.fixture
def mapping_db(tmp_path, monkeypatch):
    from medical.data_utils import clear_tool, db_manager

    monkeypatch.setattr(clear_tool, "UNMATCHED_DRUG_NAMES_PATH", tmp_path / "unmatched.txt")
    manager = db_manager.DBManager(f"sqlite:///{tmp_path / 'mapping.sqlite'}")
    monkeypatch.setattr(db_manager, "db_manager", manager)
    with manager.engine.begin() as conn:
        conn.exec_driver_sql(
            "CREATE TABLE mlops_drug_replace_name (doctor_id INTEGER, drug_name TEXT, replace_name TEXT NOT NULL, "
            "organization_id INTEGER, organization_name TEXT, created_by TEXT, updated_by TEXT)"
        )
        conn.exec_driver_sql("INSERT INTO mlops_drug_replace_name VALUES (820, '云苓', '茯苓', 1, '总院', '', '')")
    yield manager
    manager.close()


@pytest.fixture
def sources(tmp_path, monkeypatch, mapping_db):
    labels = tmp_path / "labeled/doctor_820_刘根尚/medical_records_labeled.jsonl"
    inputs = tmp_path / "processed/doctor_678_刘根尚/medical_records_ai.jsonl"
    write_records(labels, record("labeled"))
    monkeypatch.setattr(script, "snapshot_columns", lambda engine: set())
    load_charges = script.load_charges

    def prepare(key, source, changes, *, local_only=False):
        return source.get("ps"), {"12": ("水煎服", "自煎")}

    def charges(data_dir, doctor_name, keys):
        if doctor_name != script.DOCTORS["820"]:
            return load_charges(data_dir, doctor_name, keys)
        return MagicMock(prepare=prepare)

    monkeypatch.setattr(script, "load_charges", charges)

    def args(*options):
        result = script.parse_args(["--doctor", "820", *options])
        result.labeled_dir = labels.parents[1]
        result.processed_dir = inputs.parents[1]
        result.data_dir = tmp_path
        result.failure_file = tmp_path / result.failure_file.name
        return result

    return args, labels, inputs


def test_doctor_allowlist():
    assert set(script.parse_args([]).doctor) == {"181", "403", "177", "127", "820", "425", "164", "953"}
    assert set(script.parse_args(["--doctor", "820", "953"]).doctor) == {"820", "953"}
    assert not script.parse_args(["--dry-run"]).apply
    for options in (["--doctor", "678"], ["--doctor", "820", "677"], ["--local"], ["--apply", "--dry-run"]):
        with pytest.raises(SystemExit):
            script.parse_args(options)


def test_map_names_before_merging_and_save_to_db_only_on_apply(sources, mapping_db, capsys):
    args, _, inputs = sources
    local = record("merge")
    write_records(inputs, local)
    first = {
        "prescription_order_id": 12,
        "usage_desc": "共14剂，每日2次",
        "use_limit": "14_2",
        "prescription_items": {
            "items": [{"drug_name": "云苓", "drug_num": "10.0", "unit_name": "g"}],
        },
    }
    second = {
        "prescription_order_id": 13,
        "drug_process_name": "代煎",
        "usage_type": "水煎服",
        "dosage": "16",
        "use_limit": "16_2",
        "drugs": [{"drug_name": "茯苓", "drug_num": 10, "unit": "g"}],
    }
    other = {**second, "prescription_order_id": 14, "use_limit": "16_1"}
    engine = snapshot_engine({**local, "ps": [first, other, second]})
    preview = script.run(args("--dry-run"), engine)
    assert preview["merged_prescriptions"] == preview["would_update"] == 1
    output = capsys.readouterr().out
    assert "共30剂，每日2次" in output
    assert "药名变更：1 条病历，1 条药品明细" in output
    assert "用法和煎法修正：用法 1 张，煎法 3 张" in output
    assert "剂型归一：转饮片 3 张" in output
    assert "含重复整方的病历 1 条；重复整方 1 组" in output
    assert "可合并 1 组，预计合并 1 组，减少 1 张处方" in output
    assert "本次合并" not in output
    assert read_records(inputs) == [local]
    unmatched = args().data_dir / "unmatched.txt"
    assert unmatched.read_text(encoding="utf-8") == "茯苓 merge doctor_id=820\n"
    with mapping_db.connection() as conn:
        assert conn.exec_driver_sql("SELECT count(*) FROM mlops_drug_replace_name").scalar_one() == 1

    assert script.run(args("--apply"), engine)["updated"] == 1
    output = capsys.readouterr().out
    assert "文件处理完成：共 1 条，处理 1 条，跳过 0 条，失败 0 条" in output
    assert "快照写入=1 本地写入=1" in output
    assert "本次合并 1 组，减少 1 张处方" in output
    merged, separate = read_records(inputs)[0]["ps"]
    assert merged["prescription_order_id"] == 12
    assert merged["dosage"] == "30" and merged["use_limit"] == "30_2"
    assert merged["usage_desc"] == "共30剂，每日2次"
    assert merged["prescription_items"]["items"] == [{"drug_name": "茯苓", "drug_num": "10.0", "unit_name": "g"}]
    assert separate["use_limit"] == "16_1"
    assert script.run(args("--apply"), engine)["unchanged"] == 1
    assert "可合并 0 组，本次合并 0 组，减少 0 张处方" in capsys.readouterr().out
    with mapping_db.connection() as conn:
        assert conn.exec_driver_sql(
            "SELECT doctor_id, drug_name FROM mlops_drug_replace_name WHERE replace_name = ''"
        ).all() == [(820, "茯苓")]


def test_single_prescription_online_mapping_is_optional(sources, monkeypatch, capsys):
    from medical.data_utils import clear_tool

    args, _, inputs = sources
    write_records(inputs, record("single"))
    drug = {"drug_name": "云苓", "drug_num": 10}
    ps = [{"drug_process_name": "粉剂", "drugs": [drug], "prescription_items": {"drugList": [drug]}}]
    engine = snapshot_engine({**record("single"), "ps": ps})
    online = MagicMock(return_value={"茯苓": "茯苓片"})
    monkeypatch.setattr(clear_tool, "_load_drug_name_mapping", online)
    assert script.run(args("--apply"), engine)["updated"] == 1
    assert "药名变更：1 条病历，1 条药品明细" in capsys.readouterr().out
    online.assert_not_called()
    assert read_records(inputs)[0]["ps"][0]["drugs"][0]["drug_name"] == "茯苓"
    assert script.run(args("--apply", "--enable-online-mapping"), engine)["updated"] == 1
    rx = read_records(inputs)[0]["ps"][0]
    assert rx["drugs"] == rx["prescription_items"]["drugList"]
    assert rx["drugs"][0]["drug_name"] == "茯苓片"


def test_preview_prints_prescriptions_and_reasons_without_creating_failure_file(sources, capsys):
    args, _, inputs = sources
    current = record("first")
    write_records(inputs, record("labeled"), current, record("later"), record("other", doctor=953))
    drug = {"drug_name": "薄荷", "drug_num": 3, "unit_name": "g", "decoction_name": "后下"}
    source = {
        **current,
        "patient_name": "private-marker",
        "ps": [{"prescription_order_id": 12, "prescription_items": {"drugList": [drug]}}],
    }
    options = args("--limit", "1")
    options.failure_file = options.failure_file.parent / "failures" / "failed.jsonl"
    counts = script.run(options, snapshot_engine(source))
    assert counts == {"labeled": 1, "over_limit": 1, "other_doctor": 1, "would_update": 1}
    assert not options.failure_file.parent.exists()
    output = capsys.readouterr().out
    assert "order_sn=labeled 行=1 原因=已标注" in output
    assert "order_sn=later 行=3 原因=已达到 --limit 1" in output
    assert "order_sn=other 行=4 原因=医生编号" in output
    assert "order_sn=first 行=2" in output
    before, after = output.split("处理后 ps")
    assert "处理前 ps（快照）" in before and "本地原 ps" in before
    assert "薄荷 3g（后下）" in before and "薄荷 3g（后下）" in after
    assert "用法=水煎服 煎法=自煎" in after
    assert "private-marker" not in output
    assert "失败文件=" not in output


def test_limit_is_a_cap_not_a_required_number_of_records(sources, capsys):
    args, _, inputs = sources
    write_records(inputs, record("labeled"), record("only-one"))
    options = args("--limit", "100", "--hide-skipped", "--hide-ps")
    counts = script.run(options, snapshot_engine(record("only-one")))
    assert counts == {"labeled": 1, "would_update": 1}
    output = capsys.readouterr().out
    assert "待查快照=1 剩余可用名额=99" in output
    assert "已标注跳过(labeled)=1" in output
    assert "文件预览完成：共 2 条，处理 1 条，跳过 1 条，失败 0 条，未写入病历文件及快照库" in output
    assert "预计更新(would_update)=1 无需更新=0" in output
    assert "order_sn=" not in output and "处理后 ps" not in output
    assert not options.failure_file.exists()


def test_summary_when_every_record_is_labeled(sources, capsys):
    args, _, inputs = sources
    write_records(inputs, record("labeled"))
    script.run(args("--hide-ps", "--hide-skipped"), snapshot_engine())
    output = capsys.readouterr().out
    assert "共 1 条，处理 0 条，跳过 1 条，失败 0 条" in output
    assert "药名变更：0 条病历，0 条药品明细" in output
    assert "重复整方 0 组" in output
    assert "本次配方颗粒换算：0 条病历，0 条药品明细" in output
    assert "本次普通单位转克换算：0 条病历，0 条药品明细" in output
    assert "西区红冲：涉及 0 条病历，剔除 0 条明细，其中整张移除 0 张处方" in output


def test_summary_aggregates_successful_records_only(sources, capsys):
    args, _, inputs = sources
    first, second, failed = record("a"), record("b"), record("c")
    write_records(inputs, first, second, failed, record("labeled"))
    drug = {"drug_name": "同名药"}
    same_name = {"drug_process_name": "中成药", "drugs": [drug, drug]}
    engine = snapshot_engine(
        {**first, "ps": [{"drug_process_name": "打粉"}, same_name, {"drug_process_name": "西药", "drugs": [drug]}]},
        {**second, "ps": [{"drug_process_name": "制膏"}, same_name]},
        {**failed, "ps": [{"drug_process_name": "打粉"}, "invalid"]},
    )
    script.run(args("--workers", "2", "--hide-ps"), engine)
    output = capsys.readouterr().out
    assert "共 4 条，处理 2 条，跳过 1 条，失败 1 条" in output
    assert "剂型归一：转饮片 0 张，制膏转膏方 1 张，打粉转粉剂 1 张" in output
    assert "中成药/西药同名明细 2 组（仅统计，不合并）" in output


def test_apply_is_atomic_and_updates_only_ps_of_matching_patient(sources):
    args, labels, inputs = sources
    labeled = record("same", patient=1)
    local = {**record("same", patient=2), "notes": "local", "ps": [{"old": True}]}
    source = {**record("same", patient=2), "notes": "snapshot"}
    write_records(labels, labeled)
    write_records(inputs, labeled, local)
    before = inputs.read_bytes()
    engine = snapshot_engine(labeled, source)

    preview = script.run(args("--workers", "2"), engine)
    assert preview["labeled"] == preview["would_update"] == 1
    assert inputs.read_bytes() == before
    engine.begin.assert_not_called()

    # A reader with the original file open must still see the entire previous version.
    with inputs.open("rb") as previous:
        counts = script.run(args("--apply"), engine)
        assert counts["labeled"] == counts["updated"] == 1
        assert counts["snapshot_updated"] == counts["local_updated"] == 1
        assert previous.read() == before
    updated_ps = [
        {"prescription_order_id": 12, "usage_type": "水煎服", "decocting_method": "自煎", "drug_process_name": "饮片"}
    ]
    assert read_records(inputs) == [labeled, {**local, "ps": updated_ps}]
    assert read_records(labels) == [labeled]
    assert script.run(args("--apply"), engine)["unchanged"] == 1
    engine.begin.assert_called_once()
    sql, params = engine.begin.return_value.__enter__.return_value.exec_driver_sql.call_args.args
    assert "JSON_REPLACE(payload, '$.ps', JSON_EXTRACT(%s, '$'))" in sql
    assert "JSON_EXTRACT(payload, '$.patient_id')" in sql
    assert "BINARY payload = BINARY %s" in sql
    assert json.loads(params[0]) == updated_ps
    assert params[1:] == ("820", "2", "same", json.dumps(source))
    query = engine.connect.return_value.__enter__.return_value.exec_driver_sql
    assert [json.loads(row[3]) for row in query.return_value.all.return_value] == [
        labeled,
        {**source, "ps": updated_ps},
    ]
    assert all(call.args[0].lstrip().upper().startswith("SELECT") for call in query.call_args_list)


@pytest.mark.parametrize("already_clean", ["local", "snapshot"])
def test_only_stale_destination_is_updated(sources, already_clean):
    args, _, inputs = sources
    raw = record("one-side")
    clean = {**raw, "ps": script.normalize_ps(raw["ps"], {"12": ("水煎服", "自煎")})}
    write_records(inputs, clean if already_clean == "local" else raw)
    engine = snapshot_engine(clean if already_clean == "snapshot" else raw)
    assert script.run(args(), engine)["would_update"] == 1
    engine.begin.assert_not_called()
    before = inputs.stat().st_ino
    counts = script.run(args("--apply"), engine)
    assert counts["updated"] == 1
    assert counts["snapshot_updated"] == int(already_clean == "local")
    assert counts["local_updated"] == int(already_clean == "snapshot")
    assert (before == inputs.stat().st_ino) == (already_clean == "local")
    assert read_records(inputs) == [clean]
    assert script.run(args("--apply"), engine)["unchanged"] == 1


@pytest.mark.parametrize("affected", [0, 2])
def test_snapshot_conflict_rolls_back_and_does_not_write_local(sources, affected):
    args, _, inputs = sources
    raw = record("conflict")
    write_records(inputs, raw)
    engine = snapshot_engine(raw)
    transaction = engine.begin.return_value
    write = transaction.__enter__.return_value.exec_driver_sql
    write.side_effect = None
    write.return_value.rowcount = affected
    options = args("--apply")
    assert script.run(options, engine)["failed"] == 1
    assert transaction.__exit__.call_args.args[0] is script.snapshot.ConcurrentChangeError
    assert read_records(inputs) == [raw]
    assert read_records(options.failure_file)[0]["error"] == "snapshot_write_ConcurrentChangeError"


def test_failed_record_keeps_full_snapshot_and_retries_by_key(sources, capsys):
    args, labels, inputs = sources
    local = record("retry-this")
    bad = {**local, "ps": ["malformed"], "notes": "private-marker"}
    write_records(inputs, local)
    options = args("--apply")
    assert script.run(options, snapshot_engine(bad))["failed"] == 1
    output = capsys.readouterr()
    assert "retry-this" in output.err
    assert "private-marker" not in output.out + output.err
    assert options.failure_file.stat().st_mode & 0o777 == 0o600
    (failure,) = read_records(options.failure_file)
    assert {k: str(v) for k, v in failure["key"].items()} == {
        "doctor_id": "820",
        "patient_id": "1",
        "order_sn": "retry-this",
    }
    assert failure["record"] == bad
    assert failure["error"]
    assert read_records(inputs) == [local]

    # Move the original row and edit an unrelated field before retrying.
    other = record("retry-this", patient=2)
    current = {**local, "notes": "newer local value"}
    write_records(inputs, other, current)
    retry = ("--apply", "--retry-file", str(options.failure_file))
    engine = snapshot_engine({**local, "ps": [{"drug_process_name": "制膏"}]})
    assert script.run(args(*retry), engine)["updated"] == 1
    assert read_records(inputs) == [
        other,
        {**current, "ps": [{"drug_process_name": "膏方", "decocting_method": "制膏"}]},
    ]

    write_records(labels, current)
    write_records(inputs, other, current)
    assert script.run(args(*retry), snapshot_engine())["labeled"] == 1
    assert read_records(inputs) == [other, current]


def test_missing_or_ambiguous_local_key_fails_each_row(sources, capsys):
    args, _, inputs = sources
    missing = record("missing-patient")
    del missing["patient_id"]
    duplicate = record("duplicate")
    write_records(inputs, missing, duplicate, duplicate)
    original = inputs.read_bytes()
    options = args("--apply", "--batch-size", "1")
    assert script.run(options, snapshot_engine(duplicate))["failed"] == 3
    assert inputs.read_bytes() == original
    errors = capsys.readouterr().err
    assert "missing-patient" in errors and "duplicate" in errors
    failures = read_records(options.failure_file)
    assert len(failures) == 3
    assert all(e["error"] for e in failures)
    assert sorted(e["record"]["order_sn"] for e in failures) == ["duplicate", "duplicate", "missing-patient"]


@pytest.mark.parametrize("rows", [(), (record("missing", patient=2),), (record("missing"), record("missing"))])
def test_no_unique_snapshot_match_keeps_local_record(sources, rows):
    args, _, inputs = sources
    local = {**record("missing"), "notes": "preserved"}
    write_records(inputs, local)
    options = args("--apply")
    assert script.run(options, snapshot_engine(*rows))["failed"] == 1
    assert read_records(inputs) == [local]
    (failure,) = read_records(options.failure_file)
    assert failure["record"] == local
    assert failure["error"]


@pytest.mark.parametrize(
    ("columns", "payload_method", "column_method"),
    [
        (set(), "视频问诊", None),
        (set(), None, None),
        ({"inquiry_method"}, "门诊", "图文问诊"),
    ],
)
def test_non_outpatient_skips_before_charge_lookup(
    sources, monkeypatch, capsys, columns, payload_method, column_method
):
    args, _, inputs = sources
    local = record("skip")
    write_records(inputs, local)
    raw = dict(local)
    if payload_method is None:
        del raw["inquiry_method"]
    else:
        raw["inquiry_method"] = payload_method
    monkeypatch.setattr(script, "snapshot_columns", lambda engine: columns)
    charges = MagicMock()
    mapper = MagicMock()
    monkeypatch.setattr(script, "load_charges", charges)
    monkeypatch.setattr(script, "map_offline_drug_names", mapper)
    engine = snapshot_engine(raw)
    if columns:
        rows = engine.connect.return_value.__enter__.return_value.exec_driver_sql.return_value.all.return_value
        rows[0] = (*rows[0], column_method)
    options = args("--apply")
    counts = script.run(options, engine)
    assert counts["not_outpatient"] == 1 and not counts["failed"] and not counts["updated"]
    output = capsys.readouterr().out
    assert "[跳过] doctor_id=820 order_sn=skip" in output
    assert "共 1 条，处理 0 条，跳过 1 条，失败 0 条" in output
    charges.assert_not_called()
    mapper.assert_not_called()
    engine.begin.assert_not_called()
    assert read_records(inputs) == [local]
    assert not options.failure_file.exists()


def test_outpatient_column_is_checked_on_read_and_write(sources, monkeypatch):
    args, _, inputs = sources
    local = record("outpatient")
    write_records(inputs, local)
    raw = dict(local)
    del raw["inquiry_method"]
    monkeypatch.setattr(script, "snapshot_columns", lambda engine: {"inquiry_method"})
    engine = snapshot_engine(raw)
    query = engine.connect.return_value.__enter__.return_value.exec_driver_sql
    rows = query.return_value.all.return_value
    rows[0] = (*rows[0], "门诊")
    counts = script.run(args("--apply"), engine)
    assert counts["snapshot_updated"] == counts["local_updated"] == 1
    assert "inquiry_method" in query.call_args.args[0]
    sql, params = engine.begin.return_value.__enter__.return_value.exec_driver_sql.call_args.args
    assert "inquiry_method" in sql.partition("WHERE")[2]
    assert "门诊" in sql or "门诊" in params
    assert read_records(inputs)[0]["ps"][0]["decocting_method"] == "自煎"


def test_snapshot_patient_column_and_payload_must_agree(sources, monkeypatch):
    args, _, inputs = sources
    monkeypatch.setattr(script, "snapshot_columns", lambda engine: {"patient_id"})
    local = record("column")
    write_records(inputs, local)
    engine = snapshot_engine()
    query = engine.connect.return_value.__enter__.return_value.exec_driver_sql
    query.return_value.all.return_value = [("column", 820, 1, json.dumps(record("column", patient=2)))]
    assert script.run(args("--apply"), engine)["failed"] == 1
    assert read_records(inputs) == [local]
    payload = {"ps": local["ps"], "inquiry_method": "门诊"}
    query.return_value.all.return_value = [("column", 820, 1, json.dumps(payload))]
    assert script.run(args("--apply"), engine)["updated"] == 1
    assert "TRIM(patient_id)" in engine.begin.return_value.__enter__.return_value.exec_driver_sql.call_args.args[0]
    assert read_records(inputs)[0]["ps"][0]["decocting_method"] == "自煎"


def test_concurrent_edit_is_preserved_and_reported(sources, monkeypatch):
    args, _, inputs = sources
    local = record("changed")
    current = {**local, "notes": "concurrent edit"}
    write_records(inputs, local)
    replace = script.atomic_replace_many

    def concurrent_edit(plans):
        write_records(inputs, current)
        replace(plans)

    monkeypatch.setattr(script, "atomic_replace_many", concurrent_edit)
    options = args("--apply")
    engine = snapshot_engine(local)
    assert script.run(options, engine)["failed"] == 1
    assert read_records(inputs) == [current]
    failure = read_records(options.failure_file)[0]
    assert failure["error"] == "write_RuntimeError"
    assert failure["snapshot_written"] is True
    monkeypatch.setattr(script, "atomic_replace_many", replace)
    monkeypatch.setattr(script, "normalize_ps", lambda *a, **kw: pytest.fail("已提交的快照不应再次清洗"))
    retry = args("--apply", "--retry-file", str(options.failure_file))
    assert script.run(retry, engine)["local_updated"] == 1
    engine.begin.assert_called_once()
    assert read_records(inputs)[0]["notes"] == current["notes"]
    assert read_records(inputs)[0]["ps"][0]["decocting_method"] == "自煎"


@pytest.fixture
def west_sources(sources):
    args, _, _ = sources
    root = args().data_dir
    inputs = root / "processed/doctor_181_史大卓/medical_records_ai.jsonl"
    write_records(root / "labeled/doctor_181_史大卓/medical_records_labeled.jsonl")
    charges = root / "二期西区/史大卓.xlsx"
    charges.parent.mkdir()
    workbook = Workbook()
    sheet = workbook.active
    for _ in range(3):
        sheet.append(["报表"])
    sheet.append(
        "门诊号 处方号 证件号 剂数 频次 用法 开嘱时间 项目名称 单量 单位 规格 煎法 分类名称 收费标志 数量".split()
    )

    def charge(order, rx, name, amount, unit, spec, *, refund=False):
        method, category = ("颗粒", "中草药颗粒费") if unit == "颗粒" else ("自煎", "中草药费")
        row = [order, rx, "TEST", 1, "每日一次", "水煎服", "2026-10-01", name, amount, unit, spec, method, category]
        sheet.append([*row, "正常", amount])
        if refund:
            sheet.append([*row, "被红冲", -amount])

    # 已红冲的颗粒没有当量，先核销才能换算其余药品。
    charge("501", "11", "甘草配方颗粒", 2, "颗粒", "", refund=True)
    charge("501", "11", "天麻配方颗粒", 1.25, "颗粒", "")
    charge("501", "22", "生姜", 2, "片", "2.5g/片")
    charge("502", "33", "生姜", 2, "片", "2.5g/片", refund=True)
    charge("503", "44", "甘草配方颗粒", 2, "颗粒", "")
    workbook.save(charges)
    factors = Workbook()
    factors.active.append(["名称", "当量值"])
    factors.active.append(["天麻配方颗粒", 7])
    factors.save(root / "西区颗粒换算_20261223.xlsx")

    def options(*flags):
        result = args(*flags)
        result.doctor = ["181"]
        return result

    return options, inputs


def test_west_reversal_precedes_conversions_and_syncs_mirrors(west_sources, capsys):
    args, inputs = west_sources
    granules = [
        {"drug_name": "甘草配方颗粒", "drug_num": 2, "unit_name": "颗粒"},
        {"drug_name": "天麻配方颗粒", "drug_num": 2, "unit_name": "颗粒"},
    ]
    ps = [
        {
            "prescription_order_id": 11,
            "drug_process_name": "颗粒",
            "drugs": granules,
            "prescription_items": {"drugList": granules, "extra": "keep"},
        },
        {
            "prescription_order_id": 22,
            "drug_process_name": "饮片",
            "prescription_items": {"items": [{"drug_name": "生姜", "drug_num": "2", "unit": "片"}]},
        },
    ]
    raw = {**record("501", doctor=181), "created_at": "2026-10-01", "ps": ps}
    write_records(inputs, raw)
    engine = snapshot_engine(raw)
    assert script.run(args("--dry-run"), engine)["would_update"] == 1
    engine.begin.assert_not_called()
    assert read_records(inputs) == [raw]
    output = capsys.readouterr().out
    assert "本次配方颗粒换算：1 条病历，1 条药品明细" in output
    assert "本次普通单位转克换算：1 条病历，1 条药品明细" in output
    assert "西区红冲：涉及 1 条病历，剔除 1 条明细，其中整张移除 0 张处方" in output

    assert script.run(args("--apply"), engine)["updated"] == 1
    first, second = read_records(inputs)[0]["ps"]
    assert first["drug_process_name"] == "饮片"
    assert first["prescription_items"]["extra"] == "keep"
    assert first["drugs"] == first["prescription_items"]["drugList"]
    # 用原收费单量 1.25 乘以 7 再向下取整，而非用快照中已取整的 2。
    assert first["drugs"] == [{"drug_name": "天麻", "drug_num": 8, "unit_name": "g"}]
    assert second["prescription_items"]["items"] == [{"drug_name": "生姜", "drug_num": "5", "unit": "g"}]
    assert script.run(args("--apply"), engine)["unchanged"] == 1
    engine.begin.assert_called_once()


def test_west_fully_reversed_prescription_is_not_counted_as_merged(west_sources, capsys):
    args, inputs = west_sources
    drug = {"drug_name": "生姜", "drug_num": 2, "unit": "片"}
    ps = [{"prescription_order_id": 33, "drug_process_name": "自煎", "drugs": [drug]}]
    raw = {**record("502", doctor=181), "created_at": "2026-10-01", "ps": ps}
    write_records(inputs, raw)
    engine = snapshot_engine(raw)
    counts = script.run(args("--apply"), engine)
    assert counts["updated"] == 1 and counts["merged_prescriptions"] == 0
    assert read_records(inputs) == [{**raw, "ps": []}]
    assert "西区红冲：涉及 1 条病历，剔除 1 条明细，其中整张移除 1 张处方" in capsys.readouterr().out
    assert script.run(args("--apply"), engine)["unchanged"] == 1
    engine.begin.assert_called_once()


def test_west_missing_granule_factor_fails_without_writing(west_sources):
    args, inputs = west_sources
    drug = {"drug_name": "甘草配方颗粒", "drug_num": 2, "unit": "颗粒"}
    ps = [{"prescription_order_id": 44, "drug_process_name": "颗粒", "drugs": [drug]}]
    raw = {**record("503", doctor=181), "created_at": "2026-10-01", "ps": ps}
    write_records(inputs, raw)
    engine = snapshot_engine(raw)
    options = args("--apply")
    assert script.run(options, engine)["failed"] == 1
    engine.begin.assert_not_called()
    assert read_records(inputs) == [raw]
    assert read_records(options.failure_file)[0]["record"] == raw
