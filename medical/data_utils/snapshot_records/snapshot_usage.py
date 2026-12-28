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

"""按处方号从二期总院、西区收费明细提取用法与煎法."""

import re
from collections import Counter
from collections.abc import Iterator
from contextlib import closing
from functools import lru_cache
from glob import escape
from itertools import islice
from pathlib import Path
from typing import Any

from openpyxl import load_workbook


_USAGE = {"代茶饮", "代水饮", "灌肠", "口服", "水煎服", "水冲服", "冲服", "外敷", "外洗", "外用"}
_METHOD = {"代煎", "自煎", "打粉", "制膏", "机械煎药", "颗粒"}
_MACHINE = re.compile(r"机械煎药[（(](\d+)ml[*×x](\d+)[)）]", re.I)
_COLUMNS = {"处方号", "用法", "煎法", "退费标识", "收费标志", "费用类别"}
Instructions = tuple[str, str]


def parse_usage(value: Any) -> Instructions:
    """只读取冒号前的医嘱，避免把药品明细里的加工要求误作整方用法."""
    return _parse_header(re.split(r"[:：]", str(value or ""), maxsplit=1)[0])


@lru_cache(maxsize=1024)
def _parse_header(header: str) -> Instructions:
    route = method = ""
    for part in re.split(r"[,，;；、\n]", header):
        token = re.sub(r"\s+", "", part)
        if match := _MACHINE.fullmatch(token):
            token = f"机械煎药（{match[1]}ml*{match[2]}）"
        if token in _USAGE:
            if route and route != token:
                raise ValueError("同一处方用法冲突")
            route = token
        elif match or token in _METHOD:
            if method and method != token:
                raise ValueError("同一处方煎法冲突")
            method = token
    return route, method


def charge_instructions(raw: str, explicit: str, west: bool) -> Instructions | None:
    try:
        route, method = parse_usage(raw)
        if west and not route and not method and not re.search(r"[,，;；:：]", raw):
            route = raw
        if explicit:
            explicit = parse_usage(explicit)[1] or explicit
        return None if method and explicit and method != explicit else (route, explicit or method)
    except ValueError:
        return None


def merge_instructions(previous: Instructions | None, pair: Instructions | None) -> Instructions | None:
    if pair is None or previous is None or any(a and b and a != b for a, b in zip(previous, pair)):
        return None
    return previous[0] or pair[0], previous[1] or pair[1]


def _read_rows(path: Path, west: bool) -> Iterator[tuple[str, Instructions | None, int]]:
    with closing(load_workbook(path, read_only=True, data_only=True)) as workbook:
        found = False
        for sheet in workbook:
            # 西区导出可能把整个工作表的范围标成 A1:A1，且表头在第 4 行。
            sheet.reset_dimensions()
            rows = sheet.iter_rows(values_only=True)
            for row in islice(rows, 4):
                columns = {name: i for i, value in enumerate(row) if (name := str(value).strip()) in _COLUMNS}
                if "处方号" in columns:
                    break
            else:
                continue
            if "用法" not in columns:
                raise ValueError(f"{path.name} 缺少用法列")
            found = True
            for row in rows:
                cells = {k: str(row[i]).strip() for k, i in columns.items() if i < len(row) and row[i] is not None}
                number = re.sub(r"\.0$", "", cells.get("处方号", ""))
                if not number or number == "处方号" or cells.get("退费标识") in {"是", "1", "退费"}:
                    continue
                if "费用类别" in columns and cells.get("费用类别") not in {"中药费", "西药费", "中成药费"}:
                    continue
                status = cells.get("收费标志")
                if status and status not in {"正常", "被红冲"}:
                    continue
                pair = charge_instructions(cells.get("用法", ""), cells.get("煎法", ""), west)
                yield number, pair, -1 if status == "被红冲" else 1
        if not found:
            raise ValueError(f"{path.name} 未找到处方号、用法列")


def load_usage(data_dir: Path, doctor_name: str) -> dict[str, Instructions | None]:
    """按医生加载最新收费表；同号多行互补，冲突时返回 None，不静默选第一行."""
    if not doctor_name or Path(doctor_name).name != doctor_name:
        raise ValueError("无效医生名")
    general = list((data_dir / "二期总院").glob(f"{escape(doctor_name)}-门诊收费明细*.xlsx"))
    west = data_dir / "二期西区" / f"{doctor_name}.xlsx"
    if general and west.is_file():
        raise ValueError("同一医生在总院和西区都有收费明细，无法确定来源")
    if len(general) > 1:
        from medical.data_utils.raw_data_clear.clear_zongyuan_records import latest_phase2_prescription_file

        source = latest_phase2_prescription_file(general)
    elif general:
        source = general[0]
    elif west.is_file():
        source = west
    else:
        return {}

    # 每味药有一行相同的用法。西区红冲只抵扣同号、同用法的收费行，保留重开处方。
    counts = Counter()
    for number, pair, delta in _read_rows(source, source == west):
        counts[number, pair] += delta
    result = {}
    for (number, pair), count in counts.items():
        if count <= 0:
            continue
        result[number] = merge_instructions(result.get(number, ("", "")), pair)
    return result
