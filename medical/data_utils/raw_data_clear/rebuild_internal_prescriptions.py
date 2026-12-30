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
# ruff: noqa: D415

"""使用原收费明细重建已处理 JSON 中的 internal_prescriptions。

脚本只替换 internal_prescriptions，其他病历字段原样保留。收费明细中仅“退费标识”
为“否”的药品会进入新处方。
"""

from __future__ import annotations

import argparse
import copy
import json
from collections import OrderedDict
from pathlib import Path
from typing import Any

import pandas as pd

from medical.data_utils.prescription_output import assign_prescription_order_ids
from medical.data_utils.raw_data_clear.clear_zongyuan_records import (
    clean_cell,
    normalize_id,
    prescription_usage_methods,
)


ID_CANDIDATES = ("就诊ID", "门诊号", "病历ID")
FEE_CATEGORIES = ("中药费", "中成药费", "西药费")


def read_excel_all_sheets(path: Path) -> pd.DataFrame:
    """读取 Excel 中所有非空 sheet，并合并为一个 DataFrame。"""
    if not path.exists():
        raise FileNotFoundError(f"Excel 文件不存在: {path}")

    sheets = pd.read_excel(path, sheet_name=None)
    frames = []
    for sheet_name, frame in sheets.items():
        if frame.empty:
            continue
        frame = frame.dropna(how="all").copy()
        if frame.empty:
            continue
        frame["来源Sheet"] = sheet_name
        frames.append(frame)

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def build_drug_item(row: pd.Series) -> OrderedDict[str, Any]:
    """把收费明细中的一行转换为一个 drug 条目。"""
    return OrderedDict(
        drug_name=clean_cell(row.get("医院项目名称")) or clean_cell(row.get("医保项目名称")),
        dose=clean_cell(row.get("单量")),
        unit=clean_cell(row.get("计价单位")),
        decoction_name="",
    )


def build_prescription_item(
    fee_category: str,
    rows: list[pd.Series],
) -> OrderedDict[str, Any]:
    """把同一费用类别下的一组行转换为一个完整处方。"""
    # 只把明确标为“否”的明细写入 drugs；处方号和用法仍从原分组读取。
    drugs = [build_drug_item(row) for row in rows if clean_cell(row.get("退费标识")) == "否"]
    prescription_order_id = clean_cell(rows[0].get("处方号")) if rows else ""
    usage_type, decocting_method = prescription_usage_methods(rows)
    return OrderedDict(
        prescription_order_id=prescription_order_id,
        usage_type=usage_type,
        decocting_method=decocting_method,
        drug_process_name="饮片" if fee_category == "中药费" else fee_category,
        doctor_advice="",
        drugs=drugs,
        prescription_detail_count=len(drugs),
        prescription_summary=build_prescription_summary(drugs),
    )


def build_prescription_summary(drugs: list[dict[str, Any]]) -> str:
    """生成便于人工查看的处方摘要。"""
    pieces = []
    for drug in drugs:
        name = drug.get("drug_name")
        if not name:
            continue
        dose = drug.get("dose") or ""
        unit = drug.get("unit") or ""
        if dose:
            pieces.append(f"{name} {dose}{unit}")
        else:
            pieces.append(f"{name}")
    return "；".join(pieces)


def get_medical_code_prefix(item: dict[str, Any]) -> str:
    """获取医保编码首字母，用于中药费再次聚合。"""
    code = clean_cell(item.get("医保项目编码"))
    if not code:
        return "未知编码"
    return code[0].upper()


def aggregate_prescriptions(
    prescription_df: pd.DataFrame,
    fee_categories: set[str],
) -> dict[str, dict[str, Any]]:
    """按问诊单ID聚合处方明细。

    规则：
    1. 先经过问诊单ID筛选；
    2. 再只保留 中药费/中成药费/西药费；
    3. 同一个问诊单ID下，不同费用类别表示不同处方；
    4. 中药费按医保项目编码首字母再次拆分处方。
    """
    if prescription_df.empty:
        return {}

    filtered_df = prescription_df.copy()

    if fee_categories:
        filtered_df = filtered_df[
            filtered_df["费用类别"].map(clean_cell).isin(fee_categories)
        ].copy()

    prescription_map: dict[str, dict[str, Any]] = {}
# 同日条件已用于筛选，这里只按问诊单 ID 汇总；日期和处方号都不是旧版分组键。

    for inquiry_id, group in filtered_df.groupby("问诊单ID", sort=False, dropna=False):
        inquiry_id = clean_cell(inquiry_id)
        if not inquiry_id:
            continue

        prescriptions = []

        for fee_category, category_group in group.groupby("费用类别", sort=False):
            fee_category = clean_cell(fee_category)
            rows = [row for _, row in category_group.iterrows()]

            if fee_category == "中药费":
                herb_groups: dict[str, list[pd.Series]] = OrderedDict()

                # 缺医保编码的中药统一进入“未知编码”组，不按药名逐味拆方。
                for row in rows:
                    prefix = get_medical_code_prefix(
                        {"医保项目编码": row.get("医保项目编码")}
                    )
                    herb_groups.setdefault(prefix, []).append(row)

                for prefix, prefix_rows in herb_groups.items():
                    prescriptions.append(build_prescription_item(fee_category, prefix_rows))
            else:
                prescriptions.append(build_prescription_item(fee_category, rows))
# 只在本条病历内补齐处方编号，生成的本地编号不代表收费表中的真实处方号。

        assign_prescription_order_ids(prescriptions)
        prescription_map[inquiry_id] = {
            "prescriptions": prescriptions,
            "categories": list(
                OrderedDict.fromkeys(
                    clean_cell(v) for v in group["费用类别"].tolist() if clean_cell(v)
                )
            ),
        }

    return prescription_map


def read_records(path: Path) -> list[dict[str, Any]]:
    """读取已处理的 JSON 病历列表。"""
    if not path.exists():
        raise FileNotFoundError(f"JSON 文件不存在: {path}")

    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list) or any(not isinstance(record, dict) for record in records):
        raise ValueError(f"{path} 必须包含 JSON 对象列表。")
    return records


def resolve_id_column(prescription_df: pd.DataFrame, id_column: str | None = None) -> str:
    """确定收费明细中用于关联 inquiry_id 的字段。"""
    if id_column:
        if id_column not in prescription_df.columns:
            raise ValueError(f"收费明细不存在指定 ID 字段: {id_column}")
        return id_column

    for candidate in ("问诊单ID", *ID_CANDIDATES):
        if candidate in prescription_df.columns:
            return candidate
    raise ValueError(f"收费明细无法找到 ID 字段，候选字段: 问诊单ID、{'、'.join(ID_CANDIDATES)}")


def prepare_prescription_df(
    prescription_df: pd.DataFrame,
    inquiry_ids: set[str],
    id_column: str | None = None,
) -> pd.DataFrame:
    """校验并预处理需要重建的收费明细。"""
    required_columns = {"费用类别", "退费标识"}
    missing_columns = sorted(required_columns - set(prescription_df.columns))
    if missing_columns:
        raise ValueError(f"收费明细缺少必需字段: {'、'.join(missing_columns)}")

    resolved_id_column = resolve_id_column(prescription_df, id_column)
    prepared_df = prescription_df.copy()
    prepared_df["问诊单ID"] = prepared_df[resolved_id_column].map(normalize_id)
    return prepared_df[prepared_df["问诊单ID"].isin(inquiry_ids)].copy()


def count_drugs(prescriptions: list[dict[str, Any]]) -> int:
    """统计处方中的药品数。"""
    return sum(len(prescription.get("drugs") or []) for prescription in prescriptions)


def rebuild_internal_prescriptions(
    records: list[dict[str, Any]],
    prescription_df: pd.DataFrame,
    fee_categories: set[str],
    id_column: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """只重建 internal_prescriptions，不改变病历的其他字段。"""
    rebuilt_records = copy.deepcopy(records)
    inquiry_ids = {normalize_id(record.get("inquiry_id")) for record in records}
    inquiry_ids.discard("")
    prepared_df = prepare_prescription_df(prescription_df, inquiry_ids, id_column)
    prescription_map = aggregate_prescriptions(prepared_df, fee_categories)

    stats = {
        "record_count": len(records),
        "rebuilt_record_count": 0,
        "unmatched_record_count": 0,
        "before_drug_count": 0,
        "after_drug_count": 0,
    }
    for record in rebuilt_records:
        old_prescriptions = record.get("internal_prescriptions") or []
        stats["before_drug_count"] += count_drugs(old_prescriptions)

        inquiry_id = normalize_id(record.get("inquiry_id"))
        prescription_data = prescription_map.get(inquiry_id)
        if prescription_data is None:
            stats["unmatched_record_count"] += 1
            stats["after_drug_count"] += count_drugs(old_prescriptions)
            continue

        new_prescriptions = [
            prescription for prescription in prescription_data["prescriptions"] if prescription.get("drugs")
        ]
        record["internal_prescriptions"] = new_prescriptions
        stats["rebuilt_record_count"] += 1
        stats["after_drug_count"] += count_drugs(new_prescriptions)

    return rebuilt_records, stats


def default_output_path(input_path: Path) -> Path:
    """生成默认输出路径，避免覆盖原文件。"""
    return input_path.with_name(f"{input_path.stem}_refund_filtered.json")


def write_records(records: list[dict[str, Any]], path: Path) -> None:
    """写出重建后的最终 JSON。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")


def process(args: argparse.Namespace) -> Path:
    """运行 internal_prescriptions 重建流程。"""
    output_path = args.output or default_output_path(args.input)
    records = read_records(args.input)
    prescription_df = read_excel_all_sheets(args.prescription_file)
    fee_categories = {clean_cell(category) for category in args.fee_categories if clean_cell(category)}

    rebuilt_records, stats = rebuild_internal_prescriptions(
        records,
        prescription_df,
        fee_categories,
        args.id_column,
    )
    write_records(rebuilt_records, output_path)

    print(f"✅ 已写出 {stats['record_count']} 条病历 -> {output_path}")
    print(
        "   internal_prescriptions 重建: "
        f"{stats['rebuilt_record_count']} 条；未匹配保留原处方: {stats['unmatched_record_count']} 条"
    )
    print(f"   药品数: {stats['before_drug_count']} -> {stats['after_drug_count']}")
    return output_path


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="仅重建已处理 JSON 中的 internal_prescriptions。")
    parser.add_argument("--input", type=Path, required=True, help="已处理的最终 JSON 文件。")
    parser.add_argument("--prescription-file", type=Path, required=True, help="原门诊收费明细 Excel。")
    parser.add_argument("--output", type=Path, help="输出 JSON；默认在输入名后添加 _refund_filtered。")
    parser.add_argument("--id-column", help="收费明细的关联 ID 字段；默认自动识别。")
    parser.add_argument("--fee-categories", nargs="*", default=list(FEE_CATEGORIES), help="需要重建的费用类别。")
    return parser.parse_args()


if __name__ == "__main__":
    process(parse_args())
