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

"""Sample complete-diagnosis records from diverse patients in a JSONL file."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer


DIAGNOSIS_FIELDS = ("diagnosis_illness", "diagnosis_sickness", "diagnosis_disease")
MISSING = {"", "无", "未知", "未填写", "未诊断", "none", "null", "-"}
HISTORY_SIMILARITY_WEIGHT = 2.0


def clean(value: Any) -> str:
    """Normalize a scalar without treating zero as missing."""
    result = str(value).strip() if value is not None else ""
    return "" if result.lower() in MISSING else result


def diagnosis(record: dict[str, Any], field: str) -> str:
    """Prefer an AI label; use the source label when that field is absent/empty."""
    return clean(record.get("ai_" + field)) or clean(record.get(field))


def labels(record: dict[str, Any]) -> tuple[str, str, str]:
    return tuple(diagnosis(record, field) for field in DIAGNOSIS_FIELDS)


def recent_history_text(records: list[dict]) -> str:
    """Use only the two latest visits when comparing patients' current illness."""
    parts = []
    for record in select_visits(records, 2):
        value = clean(record.get("ai_new_medical_history")) or clean(record.get("new_medical_history"))
        value = re.sub(r"enc:v1:[A-Za-z0-9_=-]+", "", value)
        value = re.sub(r"\s+", " ", value).strip()
        if value:
            parts.append(value)
    return " ".join(parts)


def history_vectors(patients: dict[tuple[str, str], list[dict]]) -> tuple[list[tuple[str, str]], csr_matrix, int]:
    """Fit normalized character TF-IDF vectors; empty histories get zero vectors."""
    keys = sorted(patients)
    texts = [recent_history_text(patients[key]) for key in keys]
    if not any(texts):
        return keys, csr_matrix((len(keys), 1)), 0
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), max_features=30000, sublinear_tf=True)
    try:
        matrix = vectorizer.fit_transform(texts)
    except ValueError as exc:
        if "empty vocabulary" not in str(exc):
            raise
        matrix = csr_matrix((len(keys), 1))
    return keys, matrix, sum(bool(text) for text in texts)


def age_group(record: dict[str, Any]) -> str:
    match = re.fullmatch(r"(\d{1,3})(?:岁)?", clean(record.get("patient_age")))
    if not match:
        return "unknown"
    age = int(match.group(1))
    if age > 120:
        return "unknown"
    return str(min(age // 20, 4))


def visit_key(record: dict[str, Any]) -> tuple[str, str]:
    return (clean(record.get("see_doc_time") or record.get("created_at")), clean(record.get("order_sn")))


def load_patients(
    path: Path, doctor_id: str | None, records_per_patient: int
) -> tuple[dict[tuple[str, str], list[dict]], Counter]:
    patients: dict[tuple[str, str], list[dict]] = defaultdict(list)
    stats: Counter = Counter()
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number}: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"Line {line_number} must contain a JSON object")
            stats["input_records"] += 1
            did, pid = clean(record.get("doctor_id")), clean(record.get("patient_id"))
            if doctor_id is not None and did != doctor_id:
                stats["other_doctor_records"] += 1
                continue
            if not did or not pid or pid == "0":
                stats["missing_patient_records"] += 1
                continue
            if not all(labels(record)):
                stats["incomplete_diagnosis_records"] += 1
            patients[(did, pid)].append(record)
    if len({did for did, _ in patients}) > 1 and doctor_id is None:
        raise ValueError("Input contains multiple doctors; pass --doctor-id to keep patient identities separate")
    eligible = {}
    for key, records in patients.items():
        latest = select_visits(records, records_per_patient)
        if latest and all(all(labels(record)) and visit_key(record)[0] for record in latest):
            eligible[key] = records
        else:
            stats["patients_without_complete_latest_block"] += 1
    return eligible, stats


def select_visits(records: list[dict], limit: int) -> list[dict]:
    """Take the latest consecutive distinct visits, returned in chronological order."""
    ordered = sorted(records, key=visit_key)
    latest: list[dict] = []
    seen_ids: set[str] = set()
    for index in range(len(ordered) - 1, -1, -1):
        record = ordered[index]
        key = clean(record.get("order_sn")) or f"row:{index}"
        if key not in seen_ids:
            latest.append(record)
            seen_ids.add(key)
            if len(latest) == limit:
                break
    return list(reversed(latest))


def patient_features(records: list[dict]) -> set[str]:
    features = {f"{field}:{value}" for record in records for field, value in zip(DIAGNOSIS_FIELDS, labels(record))}
    features.update("triple:" + "|".join(labels(record)) for record in records)
    return features


def diagnosis_cover(
    features: dict[tuple[str, str], set[str]], matrix: csr_matrix, indices: dict[tuple[str, str], int]
) -> list[tuple[str, str]]:
    """Find a deterministic, deduplicated patient cover for all three diagnosis fields."""
    diagnosis_features = {
        key: {item for item in values if not item.startswith("triple:")} for key, values in features.items()
    }
    uncovered = set().union(*diagnosis_features.values()) if diagnosis_features else set()
    frequency = Counter(item for values in diagnosis_features.values() for item in values)
    remaining = set(diagnosis_features)
    cover: list[tuple[str, str]] = []
    max_similarity = np.zeros(matrix.shape[0])
    while uncovered:
        best = max(
            remaining,
            key=lambda key: (
                len(diagnosis_features[key] & uncovered),
                -max_similarity[indices[key]],
                sum(1 / frequency[item] for item in diagnosis_features[key] & uncovered),
                key,
            ),
        )
        cover.append(best)
        uncovered.difference_update(diagnosis_features[best])
        remaining.remove(best)
        max_similarity = np.maximum(max_similarity, (matrix @ matrix[indices[best]].T).toarray().ravel())
    # A greedy cover may contain redundant patients; remove them before checking n.
    for key in reversed(cover.copy()):
        if diagnosis_features[key] <= set().union(*(diagnosis_features[other] for other in cover if other != key)):
            cover.remove(key)
    return cover


def sample(
    patients: dict[tuple[str, str], list[dict]], n: int, records_per_patient: int
) -> tuple[list[tuple[tuple[str, str], list[dict]]], int, dict[str, float | int]]:
    if n > len(patients):
        raise ValueError(
            f"Requested {n} patients, but only {len(patients)} have complete diagnoses in their latest visits"
        )
    packages = {key: select_visits(records, records_per_patient) for key, records in patients.items()}
    features = {key: patient_features(records) for key, records in packages.items()}
    keys, matrix, patients_with_history = history_vectors(patients)
    indices = {key: index for index, key in enumerate(keys)}
    required_cover = diagnosis_cover(features, matrix, indices)
    if n < len(required_cover):
        raise ValueError(
            f"n={n} 小于当前诊断覆盖方案去重后的患者数 {len(required_cover)}；请增大 --n"
        )
    frequency = Counter(feature for values in features.values() for feature in values)
    covered: set[str] = set()
    group_counts: Counter = Counter()
    chosen: list[tuple[tuple[str, str], list[dict]]] = []
    remaining = set(packages)
    max_similarity = np.zeros(len(keys))
    selected_max_similarity: list[float] = []

    def add_patient(key: tuple[str, str]) -> None:
        nonlocal max_similarity
        selected_max_similarity.append(float(max_similarity[indices[key]]))
        chosen.append((key, packages[key]))
        remaining.remove(key)
        covered.update(features[key])
        for field in DIAGNOSIS_FIELDS:
            group_counts[field] += len({item for item in features[key] if item.startswith(field + ":")})
        profile = (age_group(packages[key][0]), min(len(patients[key]), 4))
        group_counts[("profile", profile)] += 1
        max_similarity = np.maximum(max_similarity, (matrix @ matrix[indices[key]].T).toarray().ravel())

    for key in required_cover:
        add_patient(key)
    while len(chosen) < n:
        def score(key: tuple[str, str]) -> tuple[float, float, str, str]:
            new = features[key] - covered
            per_field = [
                sum(
                    min(3.0, math.sqrt(len(packages) / frequency[item]))
                    for item in new
                    if item.startswith(field + ":")
                )
                for field in DIAGNOSIS_FIELDS
            ]
            # Prioritize the least-covered diagnosis dimension, then new combinations and patient profiles.
            diagnosis_gain = sum(
                value / math.sqrt(1 + group_counts[field]) for field, value in zip(DIAGNOSIS_FIELDS, per_field)
            )
            triple_gain = 0.3 * sum(
                min(2.0, math.sqrt(len(packages) / frequency[item])) for item in new if item.startswith("triple:")
            )
            records = packages[key]
            profile = (age_group(records[0]), min(len(patients[key]), 4))
            patient_gain = 0.4 / math.sqrt(1 + group_counts[("profile", profile)])
            return (
                diagnosis_gain + triple_gain + patient_gain - HISTORY_SIMILARITY_WEIGHT * max_similarity[indices[key]],
                len(records),
                key[0],
                key[1],
            )

        best = max(remaining, key=score)
        add_patient(best)
    similarity_report = {
        "history_similarity_method": "TF-IDF character 2-4 grams + cosine",
        "history_comparison_visits": 2,
        "history_similarity_weight": HISTORY_SIMILARITY_WEIGHT,
        "patients_with_recent_history": patients_with_history,
        "mean_max_history_cosine_similarity": round(float(np.mean(selected_max_similarity)), 4),
    }
    return chosen, len(required_cover), similarity_report


def write_jsonl(path: Path, records: list[dict], overwrite: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {path}; pass --overwrite to replace it")
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        os.chmod(temporary, 0o600)
        if overwrite:
            os.replace(temporary, path)
        else:
            os.link(temporary, path)
    except BaseException:
        raise
    finally:
        Path(temporary).unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Source medical_records_ai.jsonl")
    parser.add_argument("--output", required=True, type=Path, help="Selected records as JSONL; created with mode 0600")
    parser.add_argument("--n", type=int, required=True, help="Exact number of patients")
    parser.add_argument("--records-per-patient", type=int, default=3, help="Maximum visits per patient (default: 3)")
    parser.add_argument("--doctor-id", help="Required when the input contains multiple doctors")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing output file")
    args = parser.parse_args()
    if args.n < 1 or args.records_per_patient < 1:
        parser.error("--n and --records-per-patient must be positive")
    if args.input.resolve() == args.output.resolve():
        parser.error("--input and --output must differ")
    patients, stats = load_patients(args.input, args.doctor_id, args.records_per_patient)
    selected, required_count, similarity_report = sample(patients, args.n, args.records_per_patient)
    records = [record for _, visits in selected for record in visits]
    write_jsonl(args.output, records, args.overwrite)
    report = {
        "selected_patients": len(selected),
        "selected_records": len(records),
        "eligible_patients": len(patients),
        "patients_required_for_diagnosis_coverage": required_count,
        "distinct_diagnoses": {
            field: len({diagnosis(record, field) for record in records}) for field in DIAGNOSIS_FIELDS
        },
        "records_per_patient": dict(sorted(Counter(len(visits) for _, visits in selected).items())),
        **similarity_report,
        **stats,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
