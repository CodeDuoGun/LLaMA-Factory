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


import pytest

from medical.data_utils.clear_tool import build_record
from medical.schema.clear_record_basemodel import MergedVisits


@pytest.mark.parametrize(
    ("age", "expected"),
    [
        ("2岁", "2"),
        ("3", "3"),
        ("3y", "3"),
        (" ３．９ Y ", "3"),
        ("2.99岁", "2"),
        ("0.8周岁", "0"),
        (3, "3"),
        (2.8, "2"),
        (0, "0"),
        (None, ""),
        ("不详", ""),
        ("-2", ""),
    ],
)
def test_patient_age_normalization(age, expected):
    item = {"patient_age": age}
    visits = MergedVisits.model_validate({"items": [item, {}]})
    assert [visit.patient_age for visit in visits.items] == [expected, ""]
    assert build_record(item, "test", 1, 168, "test")["patient_age"] == expected
