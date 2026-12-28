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

"""历史快照单条病历的处方归一与整方合并，保持原有药品存储结构."""

from collections import Counter, defaultdict
from collections.abc import Callable
from copy import deepcopy

from medical.data_utils.snapshot_records.prescription_merge import _dose_fields, _drug_signature, _total_dose_fields
from medical.data_utils.snapshot_records.snapshot_usage import Instructions, parse_usage


_PROCESS = {"机械煎药": "饮片", "代煎": "饮片", "自煎": "饮片", "制膏": "膏方", "打粉": "粉剂"}


def _drug_lists(ps: dict) -> list[list[dict]]:
    items = ps.get("prescription_items")
    candidates = [ps.get("drugs")]
    if isinstance(items, dict):
        candidates.extend(items.get(key) for key in ("drugList", "drugs", "items"))
    else:
        candidates.append(items)
    groups = []
    for group in candidates:
        if group is None or group == []:
            continue
        if not isinstance(group, list) or not all(isinstance(drug, dict) for drug in group):
            raise ValueError("invalid_drugs")
        if groups and groups[0] != group:
            raise ValueError("invalid_drugs")
        groups.append(group)
    return groups


def format_ps_text(ps) -> str:
    """仅展示处方明细；兼容本地旧数据中缺失或不规范的药品列表."""
    if not ps:
        return "  无处方"
    if not isinstance(ps, list):
        return "  处方格式异常"
    lines = []
    for index, item in enumerate(ps, 1):
        if not isinstance(item, dict):
            lines.append(f"  [{index}] 处方格式异常")
            continue
        number = item.get("prescription_order_id")
        if number in (None, ""):
            number = item.get("order_sn") or "-"
        lines.append(
            f"  [{index}] 处方号={number} 加工方式={item.get('drug_process_name') or '-'} "
            f"用法={item.get('usage_type') or '-'} 煎法={item.get('decocting_method') or '-'} "
            f"剂数={item.get('dosage') or '-'} use_limit={item.get('use_limit') or '-'} "
            f"用量说明={item.get('usage_desc') or '-'}"
        )
        for field, label in (("doctor_advice", "医嘱"), ("produce_merchant", "生产厂家")):
            if item.get(field):
                lines.append(f"      {label}：{item[field]}")
        try:
            groups = _drug_lists(item)
        except ValueError:
            lines.append("      药品明细格式异常")
            continue
        parts = []
        for drug in groups[0] if groups else []:
            dose = drug.get("drug_num")
            unit = drug.get("unit") or drug.get("unit_name") or ""
            method = drug.get("decoction_name")
            entry = f"{drug.get('drug_name') or '-'} {dose if dose is not None else ''}{unit}".strip()
            parts.append(f"{entry}（{method}）" if method else entry)
        lines.append("      药品：" + ("、".join(parts) or "无明细"))
    return "\n".join(lines)


def _method_name(value: str) -> str:
    return "机械煎药" if value.startswith("机械煎药") else value


def _set_instructions(ps: dict, drugs: list[dict], pair: Instructions | None) -> None:
    if pair is None:
        raise ValueError("usage_conflict")
    route, method = pair
    for key in ("用法", "usage", "usage_desc", "usage_type"):
        if not ps.get(key) or (route and method):
            continue
        try:
            inline_route, inline_method = parse_usage(ps[key])
        except ValueError as exc:
            raise ValueError("usage_conflict") from exc
        route = route or inline_route
        method = method or inline_method

    if route:
        ps["usage_type"] = route
    original = str(ps.get("decocting_method") or ps.get("煎法") or "").strip()
    raw_process = str(ps.get("drug_process_name") or "").strip()
    method = method or original
    if not method and _method_name(raw_process) in _PROCESS:
        method = raw_process
    if method == "机械煎药":
        for value in (original, raw_process):
            if value.startswith(("机械煎药（", "机械煎药(")):
                method = value
                break
    if not method and drugs:
        # 部分西区记录把整方煎法填在每味药上，不能把单味药的特殊煎法提升到整方。
        methods = {str(drug.get("decoction_name") or "").strip() for drug in drugs}
        if len(methods) == 1 and _method_name(next(iter(methods))) in _PROCESS:
            method = methods.pop()
    if method:
        ps["decocting_method"] = method
    if process := _PROCESS.get(_method_name(method)) or _PROCESS.get(_method_name(raw_process)):
        ps["drug_process_name"] = process


def normalize_ps(
    ps: list[dict],
    usage: dict[str, Instructions | None],
    *,
    map_drugs: Callable[[dict], None] | None = None,
    stats: Counter | None = None,
) -> list[dict]:
    """先补齐用法和煎法、映射药名，再按同一病历的整方内容与服用频次累加剂数."""
    if not isinstance(ps, list):
        raise ValueError("invalid_ps")
    result = deepcopy(ps)
    groups = defaultdict(list)
    formulas = Counter()
    counted_drugs = Counter()
    changes = Counter()
    for index, item in enumerate(result):
        if not isinstance(item, dict):
            raise ValueError("invalid_prescription")
        drug_lists = _drug_lists(item)
        drugs = drug_lists[0] if drug_lists else []
        numbers = [
            str(item.get(key) or "").strip().removesuffix(".0") for key in ("prescription_order_id", "order_sn")
        ]
        numbers = [number for number in numbers if number and number != "0"]
        pair = next((usage[number] for number in numbers if number in usage), ("", ""))
        _set_instructions(item, drugs, pair)

        kind = item.get("drug_process_name")
        original = ps[index]
        for field in ("usage_type", "decocting_method"):
            if item.get(field) != original.get(field):
                changes[field] += 1
        if kind != original.get("drug_process_name"):
            changes[kind] += 1
        if kind in {"中成药", "西药"}:
            for drug in drugs:
                if name := str(drug.get("drug_name") or "").strip():
                    counted_drugs[kind, name] += 1
        if not drugs or kind not in {"饮片", "颗粒", "膏方", "粉剂"}:
            continue
        if map_drugs is not None:
            # 旧快照可能同时保存扁平和嵌套明细。同步映射全部副本，整方比较只取一份。
            names = [drug.get("drug_name") for drug in drugs]
            map_drugs({"drug_process_name": kind, "drugs": [d for group in drug_lists for d in group]})
            changes["mapped_drugs"] += sum(
                name != drug.get("drug_name") for name, drug in zip(names, drugs, strict=True)
            )
        if len(ps) < 2:
            continue
        # 总院缺处方号时同一张方可能按药品拆成多条单味明细，不能把碎片当作重复整方。
        if not numbers and len(drugs) == 1:
            continue
        details = _drug_signature({"drugs": drugs}, include_details=True)
        if not details:
            continue
        # 同方候选按药品内容统计；是否可合并还取决于煎法、医嘱和频次。
        formulas[kind, details] += 1
        method = _method_name(item.get("decocting_method") or "")
        if kind == "饮片" and _PROCESS.get(method) == "饮片":
            method = "饮片"
        instructions = tuple(
            str(item.get(field) or "").strip() for field in ("usage_type", "doctor_advice", "produce_merchant")
        )
        try:
            _, frequency, _ = _dose_fields(item)
        except ValueError:
            # 单张剂数缺失或冲突不影响同一病历内其他可合并的处方。
            continue
        groups[kind, method, instructions, details, frequency].append(index)

    removed = set()
    for indices in groups.values():
        if len(indices) < 2:
            continue
        group = [result[i] for i in indices]
        group[0].update(_total_dose_fields(group, require_same_template=False))
        removed.update(indices[1:])
        changes["mergeable_groups"] += 1
    if stats is not None:
        changes["mapped_records"] = int(changes["mapped_drugs"] > 0)
        changes["duplicate_groups"] = sum(n > 1 for n in formulas.values())
        changes["duplicate_records"] = int(changes["duplicate_groups"] > 0)
        changes["same_name_groups"] = sum(n > 1 for n in counted_drugs.values())
        stats.update(changes)
    return [item for i, item in enumerate(result) if i not in removed]
