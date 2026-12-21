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

"""AI 病例标注记录的数据表、批量写入和检索服务."""

import json
import re
from collections.abc import Iterable, Iterator, Mapping
from datetime import datetime
from decimal import ROUND_CEILING, Decimal, InvalidOperation
from pathlib import Path
import traceback
from medical.utils.log import logger
from medical.data_utils.prescription_output import assign_prescription_order_ids, flatten_prescription
from typing import TYPE_CHECKING, Any


from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    Column,
    DateTime,
    Float,
    Index,
    Integer,
    MetaData,
    Numeric,
    String,
    Table,
    Text,
    UniqueConstraint,
    insert,
    inspect,
    literal,
    text,
    update,
)
from sqlalchemy.dialects.mssql import DATETIME2
from sqlalchemy.dialects.mysql import DATETIME as MYSQL_DATETIME
from sqlalchemy.dialects.postgresql import TIMESTAMP as POSTGRES_TIMESTAMP


if TYPE_CHECKING:
    from medical.data_utils.db_manager import DBManager


DEFAULT_TABLE_NAME = "mlops_annotation_medical_record"
DEFAULT_BATCH_SIZE = 100
DEFAULT_AI_OPERATOR = "AI"
DEFAULT_HUMAN_OPERATOR = "HUMAN"
DEFAULT_AI_PROCESSING_VERSION = "2026-07-28"
DEFAULT_STATUS = "unprocessed"
PROTECTED_IMPORT_STATUSES = frozenset({"labeld", "labeled","initial_labeled", "deleted", "problem", "labeling"})

NAME_USE_LIMIT_ID_MAPPING = {
    "饮片": 1,
    "颗粒": 1,
    "中成药": 1,
    "西药": 1,
    "水丸": 5,
    "膏方": 4,
    "粉剂": 4,
    "蜜丸": 5,
    "小蜜丸": 5,
    "保健品": 0,
    "经验方": 0,
    "浓缩丸": 5,
    "水蜜丸": 5,
    "糊丸": 0,
}

ORIGINAL_TEXT_FIELDS = (
    "patient_appeal",
    "doc_ass_stu_appeal",
    "new_medical_history",
    "old_medical_history",
    "allergic_history",
    "personal_history",
    "special_history",
    "birth_detail",
    "family_history",
    "admin_face_describe",
    "admin_report_describe",
    "diagnosis_illness",
    "diagnosis_disease",
    "diagnosis_sickness",
    "disposition",
)
ORIGINAL_STRING_FIELDS = (
    "order_sn",
    "inquiry_method",
    "is_first",
    "patient_name",
    "patient_sex",
    "patient_age",
    "patient_idcard",
    "patient_mobile",
    "is_old_medical_history",
    "is_allergic_history",
    "is_personal_history",
    "is_special",
    "is_child_history",
    "is_marriage_history",
    "is_family_history",
    "see_doc_time",
    "doctor_name",
    "sampling_type",
    "treatment_principle",
)
ORIGINAL_BIGINT_FIELDS = (
    "source_record_id",
    "user_info_id",
    "patient_id",
    "doctor_id",
)
ORIGINAL_NUMERIC_FIELDS = (
    "patient_height",
    "patient_weight",
)
ORIGINAL_DATETIME_FIELDS = (
    "created_at",
    "start_time",
    "stop_time",
)
ORIGINAL_JSON_FIELDS = (
    "inspection_report_img",
    "tongue_face_img",
    "admin_report_img",
    "admin_face_img",
    "ps",
    "im_msg",
)
ORIGINAL_FIELDS = (
    ORIGINAL_STRING_FIELDS
    + ORIGINAL_BIGINT_FIELDS
    + ORIGINAL_NUMERIC_FIELDS
    + ORIGINAL_DATETIME_FIELDS
    + ORIGINAL_TEXT_FIELDS
    + ORIGINAL_JSON_FIELDS
)

AI_TEXT_FIELDS = (
    "ai_new_medical_history",
    "ai_patient_appeal",
    "ai_old_medical_history",
    "ai_allergic_history",
    "ai_personal_history",
    "ai_special_history",
    "ai_family_history",
    "ai_diagnosis_illness",
    "ai_diagnosis_illness_reason",
    "ai_diagnosis_disease",
    "ai_diagnosis_disease_reason",
    "ai_diagnosis_sickness",
    "ai_diagnosis_sickness_reason",
    "ai_disease_stage",
    "ai_disease_course",
    "ai_treatment_principle",
    "ai_record_identity",
)
AI_JSON_FIELDS = (
    "ai_inspection_report_img",
    "ai_tongue_face_img",
    "ai_complaint_history_issues",
    "ai_etiology",
    "ai_pathogenesis",
    "ai_disease_location",
    "ai_key_symptoms",
)
AI_BOOLEAN_FIELDS = (
    "ai_complaint_history_consistent",
    "ai_processing_complete",
)
AI_STRING_FIELDS = ("ai_processing_version",)
AI_FIELDS = AI_TEXT_FIELDS + AI_JSON_FIELDS + AI_BOOLEAN_FIELDS + AI_STRING_FIELDS


def _bigint_type() -> BigInteger:
    return BigInteger().with_variant(Integer, "sqlite")


def _datetime_second_precision_type() -> DateTime:
    return (
        DateTime()
        .with_variant(MYSQL_DATETIME(fsp=0), "mysql")
        .with_variant(DATETIME2(precision=0), "mssql")
        .with_variant(POSTGRES_TIMESTAMP(precision=0), "postgresql")
    )


def _datetime_at_second_precision(value: Any) -> datetime | None:
    """Normalize partial ISO dates; leave invalid dates unset with a warning."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.replace(microsecond=0)
    text_value = str(value).strip()
    if not text_value:
        return None
    normalized = text_value
    if re.fullmatch(r"[0-9]{4}-[0-9]{2}", normalized):
        normalized += "-01"
    elif re.fullmatch(r"[0-9]{4}", normalized):
        normalized += "-01-01"
    try:
        parsed = datetime.fromisoformat(normalized.replace("Z", "+00:00"))
    except ValueError:
        logger.warning(f"无法解析 created_at 日期时间: {text_value!r}，按 NULL 导入")
        return None
    return parsed.replace(microsecond=0)


def set_created_at_second_precision(manager: "DBManager", table_name: str) -> None:
    """Alter an existing ``created_at`` column to store seconds without fractions."""
    table = manager.refresh_table(table_name)
    column = table.c.get("created_at")
    if column is None:
        raise ValueError(f"数据表 {table_name} 不存在 created_at 字段")

    dialect = manager.engine.dialect
    preparer = dialect.identifier_preparer
    quoted_table = preparer.format_table(table)
    quoted_column = preparer.quote(column.name)
    nullable = "NULL" if column.nullable else "NOT NULL"
    if dialect.name == "mysql":
        definition = f"DATETIME(0) {nullable}"
        if column.server_default is not None:
            definition += f" DEFAULT {column.server_default.arg}"
        if column.server_onupdate is not None:
            onupdate = getattr(column.server_onupdate, "arg", None)
            if onupdate is None:
                raise ValueError("无法安全保留 created_at 的 ON UPDATE 子句，请先手动检查字段定义")
            definition += f" ON UPDATE {onupdate}"
        if column.comment is not None:
            escaped_comment = column.comment.replace("'", "''")
            definition += f" COMMENT '{escaped_comment}'"
        statement = f"ALTER TABLE {quoted_table} MODIFY COLUMN {quoted_column} {definition}"
    elif dialect.name == "mssql":
        statement = f"ALTER TABLE {quoted_table} ALTER COLUMN {quoted_column} DATETIME2(0) {nullable}"
    elif dialect.name == "postgresql":
        statement = (
            f"ALTER TABLE {quoted_table} ALTER COLUMN {quoted_column} "
            f"TYPE TIMESTAMP(0) WITHOUT TIME ZONE USING date_trunc('second', {quoted_column})"
        )
    else:
        raise ValueError(f"暂不支持 {dialect.name} 数据库自动调整 created_at 精度")

    with manager.connection(transactional=True) as connection:
        connection.execute(text(statement))
    manager.refresh_table(table_name)


def build_ai_medical_records_table(metadata: MetaData | None = None, *, table_name: str = DEFAULT_TABLE_NAME) -> Table:
    """构建 AI 病例标注表定义，一条 JSONL 记录对应一行数据."""
    metadata = metadata or MetaData()
    table = Table(
        table_name,
        metadata,
        Column("id", _bigint_type(), primary_key=True, autoincrement=True, comment="主键 ID"),
        Column("source_record_id", _bigint_type(), comment="来源电子病历记录 ID"),
        Column("order_sn", String(50), nullable=False, comment="订单编号；与 AI 处理版本组成唯一标识"),
        Column("inquiry_method", String(20), comment="问诊方式（文件中为中文名称）"),
        Column("is_first", String(10), comment="初复诊类型（文件中为初诊或复诊）"),
        Column("created_at", _datetime_second_precision_type(), comment="挂号订单创建时间（精确到秒）"),
        Column("start_time", DateTime, comment="问诊开始时间"),
        Column("stop_time", DateTime, comment="问诊结束时间"),
        Column("user_info_id", _bigint_type(), comment="就诊用户信息 ID【xlys_passport_user_info.id】"),
        Column("patient_id", _bigint_type(), comment="就诊人 ID【xlys_passport_patient.id】"),
        Column("patient_name", String(255), comment="就诊人姓名"),
        Column("patient_sex", String(10), comment="就诊人性别（文件中为中文名称）"),
        Column("patient_age", String(50), comment="就诊人年龄"),
        Column("patient_idcard", String(50), comment="就诊人身份证号"),
        Column("patient_mobile", String(50), comment="就诊人手机号"),
        Column("patient_height", Numeric(10, 2), nullable=True, comment="就诊人身高"),
        Column("patient_weight", Numeric(10, 2), nullable=True, comment="就诊人体重"),
        Column("patient_appeal", Text, comment="就诊人主诉"),
        Column("doc_ass_stu_appeal", Text, comment="医生、医助或学生撰写的主诉"),
        Column("new_medical_history", Text, comment="现病史"),
        Column("is_old_medical_history", String(10), comment="是否存在既往病史"),
        Column("old_medical_history", Text, comment="既往史"),
        Column("is_allergic_history", String(10), comment="是否存在过敏史"),
        Column("allergic_history", Text, comment="过敏史"),
        Column("is_personal_history", String(10), comment="是否存在个人史"),
        Column("personal_history", Text, comment="个人史"),
        Column("is_special", String(10), comment="是否处于特殊时期"),
        Column("special_history", Text, comment="特殊时期内容"),
        Column("is_child_history", String(10), comment="生育史（已育或未育）"),
        Column("birth_detail", Text, comment="生育详情（子女人数和状况）"),
        Column("is_marriage_history", String(10), comment="婚姻史（已婚或未婚）"),
        Column("is_family_history", String(10), comment="是否存在家族史"),
        Column("family_history", Text, comment="家族史"),
        Column("inspection_report_img", JSON, comment="患者上传检查资料 JSON（不可修改）"),
        Column("tongue_face_img", JSON, comment="患者上传舌照或面照 JSON（不可修改）"),
        Column("admin_report_img", JSON, comment="大后台或医助上传检查资料 JSON（可修改）"),
        Column("admin_face_img", JSON, comment="大后台或医助上传舌照或面照 JSON（可修改）"),
        Column("admin_face_describe", Text, comment="舌象面部表现"),
        Column("admin_report_describe", Text, comment="辅助检查内容"),
        Column("diagnosis_illness", Text, comment="中医辨病或西医诊断"),
        Column("diagnosis_disease", Text, comment="中医辨证"),
        Column("diagnosis_sickness", Text, comment="中医病名"),
        Column("disposition", Text, comment="处置或处理意见"),
        Column(
            "treatment_principle",
            String(255),
            nullable=False,
            default="",
            server_default="",
            comment="治则治法",
        ),
        Column("see_doc_time", String(19), comment="就诊时间原始文本（保留 MySQL 零日期）"),
        Column("doctor_id", _bigint_type(), comment="医生 ID【xlys_doctor.id】"),
        Column("doctor_name", String(255), comment="医生姓名"),
        Column("ps", JSON, comment="有效处方列表 JSON"),
        Column("im_msg", JSON, comment="问诊消息列表 JSON"),
        Column("sampling_type", String(16), comment="数据抽样类型"),
        *(Column(name, Text) for name in AI_TEXT_FIELDS),
        *(Column(name, JSON) for name in AI_JSON_FIELDS),
        *(Column(name, Boolean) for name in AI_BOOLEAN_FIELDS),
        Column(
            "ai_processing_version",
            String(64),
            nullable=False,
            comment="AI处理版本；与订单编号组成唯一标识",
        ),
        Column(
            "status",
            String(16),
            default=DEFAULT_STATUS,
            comment="数据状态：unprocessed=未处理，valid=有效，difficult=疑难",
        ),
        Column("operator", String(100), comment="操作人"),
        Column("label_person", String(100), comment="标注员"),
        UniqueConstraint("order_sn", name="anno_med_order_uk"),
        comment="AI病例标注记录",
    )
    Index("anno_med_doctor_patient_idx", table.c.doctor_id, table.c.patient_id)
    Index("anno_med_doctor_time_idx", table.c.doctor_id, table.c.created_at)
    Index("anno_med_status_idx", table.c.status)
    return table


def _extract_record_key(record: Mapping[str, Any]) -> tuple[int | None, str, str]:
    source_record_id = (
        record.get("source_record_id")
        or record.get("medical_record_id")
        or record.get("record_id")
        or record.get("id")
    )
    order_sn = record.get("order_sn") or record.get("inquiry_id")
    ai_processing_version = record.get("ai_processing_version") or DEFAULT_AI_PROCESSING_VERSION
    missing = [
        name
        for name, value in (
            ("ai_processing_version", ai_processing_version),
            ("order_sn/inquiry_id", order_sn),
        )
        if value in (None, "")
    ]
    if missing:
        raise ValueError(f"病历缺少必填字段: {', '.join(missing)}")
    return (
        int(source_record_id) if source_record_id not in (None, "") else None,
        str(order_sn),
        str(ai_processing_version),
    )


def record_to_row(record: Mapping[str, Any]) -> dict[str, Any]:
    """把一条 JSONL 病历转换为最新标注表行，字段直接落列."""
    source_record_id, order_sn, ai_processing_version = _extract_record_key(record)
    row = {
        field_name: record.get(field_name)
        for field_name in ORIGINAL_FIELDS + AI_FIELDS
        if field_name not in {"source_record_id", "order_sn", "ai_processing_version"}
    }
    row["created_at"] = _datetime_at_second_precision(record.get("created_at"))
    row.update(
        {
            "source_record_id": source_record_id,
            "order_sn": order_sn,
            "ai_processing_version": ai_processing_version,
            "status": record.get("status") or DEFAULT_STATUS,
            "operator": record.get("operator") or DEFAULT_AI_OPERATOR,
            "label_person": record.get("label_person"),
            "treatment_principle": record.get("ai_treatment_principle", ""),
        }
    )
    return {
        key: value
        for key, value in row.items()
        if key not in {"id", "medical_record_id", "record_id", "inquiry_id"}
    }


def iter_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    """逐行读取 JSONL，并在错误中标记行号."""
    path = Path(path)
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path} 第 {line_number} 行不是合法 JSON: {error}") from error
            if not isinstance(value, dict):
                raise ValueError(f"{path} 第 {line_number} 行必须是 JSON 对象")
            yield value


def _batched(rows: Iterable[dict[str, Any]], batch_size: int) -> Iterator[list[dict[str, Any]]]:
    if batch_size <= 0:
        raise ValueError("batch_size 必须大于 0")
    batch: list[dict[str, Any]] = []
    for row in rows:
        batch.append(row)
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


COLUMN_TYPE_DEFAULTS: dict[str, Any] = {
    "string": "",
    "integer": 0,
    "bigint": 0,
    "float": 0.0,
    "boolean": False,
}


def default_value_for_column_type(column_type: str) -> Any:
    """返回新增列类型对应的非空默认值."""
    normalized = str(column_type or "").strip().lower()
    if normalized not in COLUMN_TYPE_DEFAULTS:
        raise ValueError(f"不支持的列类型: {column_type}；可选值: {', '.join(COLUMN_TYPE_DEFAULTS)}")
    return COLUMN_TYPE_DEFAULTS[normalized]


def _sqlalchemy_column_type(column_type: str, *, string_length: int = 255) -> Any:
    normalized = str(column_type or "").strip().lower()
    if normalized == "string":
        if string_length <= 0:
            raise ValueError("string_length 必须大于 0")
        return String(string_length)
    if normalized == "integer":
        return Integer()
    if normalized == "bigint":
        return BigInteger()
    if normalized == "float":
        return Float()
    if normalized == "boolean":
        return Boolean()
    default_value_for_column_type(normalized)
    raise AssertionError("unreachable")


def add_column_with_type_default(
    manager: "DBManager",
    table_name: str,
    column_name: str,
    column_type: str,
    *,
    string_length: int = 255,
) -> bool:
    """为已有表新增非空列并设置类型默认值；列已存在时返回 ``False``."""
    inspector = inspect(manager.engine)
    if not inspector.has_table(table_name):
        raise ValueError(f"数据表不存在: {table_name}")
    if column_name in {column["name"] for column in inspector.get_columns(table_name)}:
        return False

    sql_type = _sqlalchemy_column_type(column_type, string_length=string_length)
    default_value = default_value_for_column_type(column_type)
    dialect = manager.engine.dialect
    preparer = dialect.identifier_preparer
    quoted_table = preparer.quote(table_name)
    quoted_column = preparer.quote(column_name)
    type_sql = sql_type.compile(dialect=dialect)
    default_sql = str(
        literal(default_value, type_=sql_type).compile(
            dialect=dialect,
            compile_kwargs={"literal_binds": True},
        )
    )
    statement = text(
        f"ALTER TABLE {quoted_table} ADD COLUMN {quoted_column} {type_sql} NOT NULL DEFAULT {default_sql}"
    )
    with manager.connection(transactional=True) as connection:
        connection.execute(statement)
    manager.refresh_table(table_name)
    return True


def drop_column(manager: "DBManager", table_name: str, column_name: str) -> bool:
    """删除已有表中的列；列不存在时返回 ``False``."""
    inspector = inspect(manager.engine)
    if not inspector.has_table(table_name):
        raise ValueError(f"数据表不存在: {table_name}")
    column_names = {column["name"] for column in inspector.get_columns(table_name)}
    if column_name not in column_names:
        return False

    preparer = manager.engine.dialect.identifier_preparer
    quoted_table = preparer.quote(table_name)
    quoted_column = preparer.quote(column_name)
    statement = text(f"ALTER TABLE {quoted_table} DROP COLUMN {quoted_column}")
    with manager.connection(transactional=True) as connection:
        connection.execute(statement)
    manager.refresh_table(table_name)
    return True



def format_drugs(
    drugs: list[dict[str, Any]],
    usage_type: str,
    drug_process_name: str = "",
) -> list[dict[str, Any]]:
    """格式化药品明细,用于es存储.
    """
    if not drugs:
        return []
    result = []
    try:
        for drug in drugs:
            drug_name = drug.get("drug_name", "") or drug.get("sub_drug_name", "") or drug.get("show_name", "")
            if drug_process_name in ("饮片", "颗粒"):
                spec_number = drug.get("spec_number", 1)
                drug_number = drug.get("drug_num", 0)
                if spec_number in (None, ""):
                    spec_number = 1
                if drug_number in (None, ""):
                    drug_number = 0
                try:
                    origin_drug_num = Decimal(str(spec_number)) * Decimal(str(drug_number))
                    rounded_drug_num = int(origin_drug_num.to_integral_value(rounding=ROUND_CEILING))
                    origin_drug_num_float = float(origin_drug_num)
                except (InvalidOperation, OverflowError, TypeError, ValueError) as exc:
                    raise ValueError(f"药品数量无法转换为有效数字: {drug_name}") from exc

                result.append(
                    {
                        "drug_name": drug_name,
                        "drug_num": rounded_drug_num,
                        "origin_drug_num": origin_drug_num_float,
                        "unit_name": drug.get("unit_name", "g"), #  二期数据多了片，枚这种单位
                        "max_use": drug.get("max_use", ""),
                        "min_use": drug.get("min_use", ""),
                        "decoction_name": drug.get("decoction_name", ""),
                    },
                )
            elif drug_process_name in ("西药", "保健品", "中成药", "经验方"):
                result.append(
                    {
                        "drug_name": drug_name,
                        "drug_num": drug.get("drug_num", 0),
                        "unit_name": drug.get("unit_name", "") or drug.get("unit", ""),
                        "max_use": drug.get("max_use", ""),
                        "min_use": drug.get("min_use", ""),
                        "decoction_name": drug.get("decoction_name", ""),
                    },
                )
            else:
                # 不在这些类别中的药，需要进行单位转化
                result.append({
                    "drug_name": drug_name,
                    "drug_num": float(drug.get("spec_number",1)) * int(drug.get("drug_num", 0)) if drug.get("drug_num") else 0, # 规格转化系数
                    "unit_name": "g", 
                    "max_use": drug.get("max_use", ""),
                    "min_use": drug.get("min_use", ""),
                    "decoction_name": drug.get("decoction_name", ""),
                })
    except Exception:
        logger.error(f"处方药品格式化失败: drug_process_name={drug_process_name}, err={traceback.format_exc()}")
        raise
    return result


def format_ps(ps: list[dict[str, Any]], *, order_sn: str = "") -> list[dict[str, Any]]:
    """统一输出顶层 drugs；双份明细优先使用嵌套标注，原始处方按类型换算."""
    if ps is None or ps == []:
        return []
    result = []
    for index, p in enumerate(ps, start=1):
        def invalid(reason: str) -> None:
            logger.error(f"处方格式不匹配: order_sn={order_sn}, prescription_index={index}, {reason}")
            raise ValueError(f"order_sn={order_sn} 第 {index} 张处方: {reason}")

        if not isinstance(p, dict):
            invalid(f"处方必须是对象, actual_type={type(p).__name__}")
        items = p.get("prescription_items")
        if "drugs" in p:
            # 已格式化处方不重复换算；旧标注的嵌套明细即使为空也优先。
            if items is not None and not isinstance(items, dict):
                invalid("prescription_items 必须是对象")
            drugs = (items or {}).get("drugs", p["drugs"])
            if not isinstance(drugs, list) or any(not isinstance(drug, dict) for drug in drugs):
                invalid("drugs 必须是对象数组")
            formatted = {**p, "drugs": [drug.copy() for drug in drugs]}
            formatted.pop("prescription_items", None)
            flatten_prescription(formatted)
            result.append(formatted)
            continue
        if not isinstance(items, dict):
            invalid(f"prescription_items 必须是对象, actual_type={type(items).__name__}")
        drug_key = "drugs" if "drugs" in items else "drugList" if "drugList" in items else None
        if drug_key is None:
            invalid("prescription_items 缺少 drugs 或 drugList")
        drugs = items[drug_key]
        if not isinstance(drugs, list):
            invalid(f"prescription_items.{drug_key} 必须是数组")
        if any(not isinstance(drug, dict) for drug in drugs):
            invalid(f"prescription_items.{drug_key} 中的药品必须是对象")
        usage_type = p.get("usage_type", "")
        format_p = {
            "prescription_order_id": p.get("prescription_order_id", ""),
            "usage_type": usage_type,
            "drug_process_name": p.get("drug_process_name", ""),
            "dosage": p.get("dosage", ""),
            "doctor_advice": p.get("doctor_advice") or "",
            "use_limit": p.get("use_limit", ""),
            "decocting_method": p.get("decocting_method", ""),
            "produce_merchant": p.get("produce_merchant", p.get("drugstore_name", "")),
        }
        # 解析西药结构
        if p.get("drug_process_name") in ("西药","保健品", "中成药"):
            format_p["usage_desc"] = drugs[-1].get("use_limit_text", "") if drugs else p.get("usage_desc", "")
            format_p["drugs"] = format_drugs(
                drugs, usage_type, p.get("drug_process_name", "")
            )
        # 解析经验方结构
        elif p.get("drug_process_name") == "经验方":
            format_p["usage_desc"] = drugs[-1].get("use_limit_text", "") if drugs else p.get("usage_desc", "")
            # 经验方只给出经验方的名字，不给出具体药物明细
            drug = drugs[-1] if drugs else None
            format_p["drugs"] = [{
                "drug_name": drug.get("sub_drug_name", ""),
                "drug_num": drug.get("drug_num", 0),
                "unit_name": drug.get("unit_name", ""),
                "max_use": drug.get("max_use", ""),
                "min_use": drug.get("min_use", ""),
                "decoction_name": drug.get("decoction_name", ""),
            }] if drug else []
        # 解析饮片颗粒结构
        elif p.get("drug_process_name") in ("颗粒", "饮片","膏方", "蜜丸","水蜜丸","粉剂","浓缩丸","水丸","糊丸", "小蜜丸"):
            format_p["usage_desc"] = p.get("usage_desc", "")
            format_p["drugs"] = format_drugs(
                drugs, usage_type, p.get("drug_process_name", "")
            )
        else:
            invalid(f"不支持的药品类型={p.get('drug_process_name')}")
        flatten_prescription(format_p)
        result.append(format_p)
    assign_prescription_order_ids(result)

    return result


class AIMedicalRecordRepository:
    """AI 病例标注记录的批量写入及索引检索服务."""

    def __init__(self, manager: "DBManager", *, table_name: str = DEFAULT_TABLE_NAME) -> None:
        self.manager = manager
        self.table = build_ai_medical_records_table(table_name=table_name)

    def create_table(self) -> None:
        """不存在时创建数据表."""
        self.manager.create_table(self.table, checkfirst=True)

    def add_ai_treatment_principle_column(self) -> bool:
        """为当前标注表补充 ``ai_treatment_principle`` 字符串字段."""
        self.create_table()
        return add_column_with_type_default(
            self.manager,
            self.table.name,
            "ai_treatment_principle",
            "string",
        )

    def _available_column_names(self) -> set[str]:
        inspector = inspect(self.manager.engine)
        return {column["name"] for column in inspector.get_columns(self.table.name, schema=self.table.schema)}

    def _database_table(self) -> Table:
        """读取数据库当前表结构，避免使用已过时的代码表定义写入已删除列。"""
        return Table(
            self.table.name,
            MetaData(),
            schema=self.table.schema,
            autoload_with=self.manager.engine,
        )

    def batch_upsert_by_order_sn(
        self,
        records: Iterable[Mapping[str, Any]],
        *,
        batch_size: int = DEFAULT_BATCH_SIZE,
        skipped_status_count: list[int] | None = None,
    ) -> int:
        """分批写入病历；order_sn 已存在时更新该记录，否则插入新记录。

        已有或待导入记录处于受保护状态时，不更新或插入该记录。
        """
        total = 0
        available_columns = self._available_column_names()
        database_table = self._database_table()
        for batch in _batched((record_to_row(record) for record in records), batch_size):
            batch = [{key: value for key, value in row.items() if key in available_columns} for row in batch]
            rows = self._dedupe_rows_by_order_sn(batch)
            if not rows:
                continue
            existing_order_sns = self._existing_order_sns(rows)
            rows_to_update = []
            rows_to_insert = []
            if existing_order_sns:
                existing_records = self.manager.select(
                    self.table.name,
                    filters={"order_sn": list(existing_order_sns)},
                    columns=["order_sn", "operator", "status"],
                )
                protected_status_by_order_sn = {
                    rec["order_sn"]: rec["status"]
                    for rec in existing_records
                    if rec.get("status") in PROTECTED_IMPORT_STATUSES
                }
            else:
                protected_status_by_order_sn = {}
            for row in rows:
                protected_status = protected_status_by_order_sn.get(row["order_sn"])
                if protected_status is None and row.get("status") in PROTECTED_IMPORT_STATUSES:
                    protected_status = row["status"]
                if protected_status is not None:
                    if skipped_status_count is not None:
                        skipped_status_count[0] += 1
                    print(f"[SKIP] order_sn={row['order_sn']}：status={protected_status}，不更新或插入")
                    continue

                # 针对类型与数据库不一致字段修正
                if not row["patient_height"]:
                    row["patient_height"] = 0
                if not row["patient_weight"]:
                    row["patient_weight"] = 0
                # 特殊处理处方列表
                print(f"dealing ordersn: {row['order_sn']}")
                try:
                    row["ps"] = format_ps(row["ps"], order_sn=row["order_sn"])
                except Exception:
                    logger.error(f"处方导入失败: order_sn={row['order_sn']}, err={traceback.format_exc()}")
                    raise
                if row["order_sn"] in existing_order_sns:
                    rows_to_update.append(row)
                else:
                    rows_to_insert.append(row)

            with self.manager.connection(transactional=True) as connection:
                for row in rows_to_update:
                    connection.execute(
                        update(self.table)
                        .where(self.table.c.order_sn == row["order_sn"])
                        .values(**row)
                    )
                if rows_to_insert:
                    statement = insert(database_table).values(**rows_to_insert[0])
                    connection.execute(statement, rows_to_insert)
            total += len(rows_to_update) + len(rows_to_insert)
        return total

    def batch_insert_missing(
        self,
        records: Iterable[Mapping[str, Any]],
        *,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> int:
        """兼容旧方法名：按 order_sn 执行更新或插入."""
        return self.batch_upsert_by_order_sn(records, batch_size=batch_size)

    def import_jsonl(self, path: str | Path, *, batch_size: int = DEFAULT_BATCH_SIZE) -> int:
        """创建表并批量导入 JSONL，order_sn 已存在时更新，否则插入."""
        self.create_table()
        return self.batch_upsert_by_order_sn(iter_jsonl(path), batch_size=batch_size)

    def clear(self) -> int:
        """清空数据表，返回删除行数."""
        self.create_table()
        return self.manager.delete(self.table.name, filters=None, allow_all=True)

    def delete_by_doctor_id(self, doctor_id: int | str) -> int:
        """删除指定 doctor_id 的全部记录，返回删除行数."""
        self.create_table()
        return self.manager.delete(self.table.name, filters={"doctor_id": doctor_id})

    def get_by_patient_id(self, patient_id: int, *, limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
        """按患者 ID 查询病历列表."""
        return self.manager.select(
            self.table.name,
            filters={"patient_id": patient_id},
            limit=limit,
            offset=offset,
            order_by=["source_record_id"],
        )

    def get_by_order_sn(self, order_sn: str, *, ai_processing_version: str | None = None) -> dict[str, Any] | None:
        """按咨询单 ID 查询单条病历."""
        filters = {"order_sn": order_sn}
        if ai_processing_version:
            filters["ai_processing_version"] = ai_processing_version
        return self.manager.select_one(self.table.name, filters=filters, order_by=["-id"])

    def get_by_inquiry_id(self, inquiry_id: str) -> dict[str, Any] | None:
        """按咨询单 ID 查询单条病历，兼容旧方法名."""
        return self.get_by_order_sn(inquiry_id)

    def get_by_medical_record_id(self, medical_record_id: int) -> dict[str, Any] | None:
        """按来源病历 ID 查询单条病历，兼容旧方法名."""
        return self.manager.select_one(self.table.name, filters={"source_record_id": medical_record_id})

    def update_field_by_order_sn(self, order_sn: str, field_name: str, field_value: Any) -> bool:
        """更新单个字段，并把整条记录来源标记为 HUMAN.

        AI_FIELDS 和最新标注表中的原始字段都直接更新独立列。
        """
        row = self.get_by_order_sn(order_sn)
        if row is None:
            return False
        if field_name in {"id", "source_record_id", "order_sn", "operator"}:
            raise ValueError(f"不支持通过 update_field_by_order_sn 修改字段: {field_name}")

        data: dict[str, Any] = {"operator": DEFAULT_HUMAN_OPERATOR}
        if field_name not in self.table.c:
            raise ValueError(f"表 {self.table.name} 不存在字段: {field_name}")
        data[field_name] = field_value

        return self.manager.update(
            self.table.name,
            data,
            filters={"order_sn": order_sn, "ai_processing_version": row["ai_processing_version"]},
        ) > 0

    def _exclude_existing_rows(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        unique_rows: list[dict[str, Any]] = []
        seen_keys: set[tuple[str, str]] = set()
        for row in rows:
            key = (row["order_sn"], row["ai_processing_version"])
            if key in seen_keys:
                continue
            seen_keys.add(key)
            unique_rows.append(row)

        existing_rows = self.manager.select(
            self.table.name,
            filters={
                "order_sn": [key[0] for key in seen_keys],
                "ai_processing_version": [key[1] for key in seen_keys],
            },
            columns=["order_sn", "ai_processing_version"],
        )
        existing_keys = {(row["order_sn"], row["ai_processing_version"]) for row in existing_rows}
        return [row for row in unique_rows if (row["order_sn"], row["ai_processing_version"]) not in existing_keys]

    @staticmethod
    def _dedupe_rows_by_order_sn(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        unique_rows: dict[str, dict[str, Any]] = {}
        for row in rows:
            unique_rows[row["order_sn"]] = row
        return list(unique_rows.values())

    def _existing_order_sns(self, rows: list[dict[str, Any]]) -> set[str]:
        order_sns = [row["order_sn"] for row in rows]
        existing_rows = self.manager.select(
            self.table.name,
            filters={"order_sn": order_sns},
            columns=["order_sn"],
        )
        return {row["order_sn"] for row in existing_rows}
