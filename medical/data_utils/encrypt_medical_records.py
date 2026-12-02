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

"""Encrypt patient identifiers in JSONL before clinical experience analysis."""

from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

from cryptography.fernet import Fernet


ENCRYPTED_PREFIX = "enc:v1:"
PRIVATE_FIELDS = {
    "patient_sex", "sex", "gender", "patient_gender", "patient_mobile", "mobile",
    "phone", "phone_number", "telephone", "tel", "patient_idcard", "idcard",
    "id_card", "identity_card", "identity_number", "patient_name",
}
MOBILE_PATTERN = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
ID_PATTERN = re.compile(r"(?<![0-9A-Za-z])\d{17}[0-9Xx](?![0-9A-Za-z])")
OLD_ID_PATTERN = re.compile(r"(?<![0-9A-Za-z])\d{15}(?![0-9A-Za-z])")
GENDER_PATTERN = re.compile(r"((?:患者)?性别\s*[：:]\s*)(男|女)(?![\u4e00-\u9fff])")


def _encrypt(value: str, cipher: Fernet) -> str:
    if not value or value.startswith(ENCRYPTED_PREFIX):
        return value
    return ENCRYPTED_PREFIX + cipher.encrypt(value.encode("utf-8")).decode("ascii")


def protect(value: Any, cipher: Fernet, *, field: str = "") -> Any:
    """Encrypt sensitive field values and recognizable identifiers in nested text."""
    if isinstance(value, dict):
        return {key: protect(item, cipher, field=key.lower()) for key, item in value.items()}
    if isinstance(value, list):
        return [protect(item, cipher, field=field) for item in value]
    if field in PRIVATE_FIELDS and value is not None:
        return _encrypt(str(value), cipher)
    if not isinstance(value, str) or value.startswith(ENCRYPTED_PREFIX):
        return value
    value = ID_PATTERN.sub(lambda match: _encrypt(match.group(), cipher), value)
    value = OLD_ID_PATTERN.sub(lambda match: _encrypt(match.group(), cipher), value)
    value = MOBILE_PATTERN.sub(lambda match: _encrypt(match.group(), cipher), value)
    return GENDER_PATTERN.sub(lambda match: match.group(1) + _encrypt(match.group(2), cipher), value)


def _read_key(path: Path, generate: bool) -> bytes:
    if path.exists():
        if generate:
            raise FileExistsError(f"Key already exists: {path}")
        return path.read_bytes().strip()
    if not generate:
        raise FileNotFoundError(f"Key file does not exist: {path}; use --generate-key once")
    path.parent.mkdir(parents=True, exist_ok=True)
    key = Fernet.generate_key()
    descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(descriptor, "wb") as stream:
        stream.write(key + b"\n")
    return key


def encrypt_jsonl(source: Path, destination: Path, key_path: Path, *, generate_key: bool = False) -> int:
    """Write atomically; refuse to overwrite the source or existing output."""
    if source.resolve() == destination.resolve() or destination.exists():
        raise FileExistsError("Destination must be new and different from the source")
    if not source.is_file():
        raise FileNotFoundError(source)
    if key_path.resolve() == destination.resolve() or key_path.resolve() == source.resolve():
        raise ValueError("Key path must differ from input and output")
    cipher = Fernet(_read_key(key_path, generate_key))
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".encrypted-", dir=destination.parent)
    count = 0
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as output, source.open(encoding="utf-8") as input_file:
            for line_number, line in enumerate(input_file, 1):
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON on line {line_number}") from exc
                output.write(json.dumps(protect(record, cipher), ensure_ascii=False) + "\n")
                count += 1
        os.chmod(temporary, 0o600)
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--key-file", required=True, type=Path)
    parser.add_argument("--generate-key", action="store_true")
    args = parser.parse_args()
    count = encrypt_jsonl(args.input, args.output, args.key_file, generate_key=args.generate_key)
    print(f"Encrypted {count} records to {args.output}; key file: {args.key_file}")


if __name__ == "__main__":
    main()
