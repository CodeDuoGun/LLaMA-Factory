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

from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

from medical.data_utils import online_record_processor as processor
from medical.data_utils.raw_data_clear.zhangzongqi_clean import load_prompts


class HistoryCleaningTest(IsolatedAsyncioTestCase):
    async def clean(self, record, **output):
        agents = processor.MedicalRecordAgents.__new__(processor.MedicalRecordAgents)
        agents.history_agent = agents.reviewer_agent = None
        result = processor.HistoryCleaningResult(**output)
        with (
            patch.object(processor, "_invoke_structured_agent", return_value=result),
            patch.object(processor, "normalize_ai_diagnosis_to_standard", return_value=""),
        ):
            await agents.clean_histories(record)

    async def test_reclean_mixed_fields_replaces_stale_values(self):
        mixed = "高血压10年，吸烟20年，每日10支，父亲有肺癌病史"
        record = {
            "old_medical_history": mixed,
            "personal_history": "吸烟史20年",
            "family_history": "父亲患肺癌",
            "ai_old_medical_history": mixed,
        }
        await self.clean(
            record,
            old_medical_history="高血压病史10年",
            personal_history="吸烟20年，每日10支",
            family_history="父亲患肺癌",
        )
        assert record["ai_old_medical_history"] == "高血压病史10年"
        assert record["ai_personal_history"] == "吸烟20年，每日10支"
        assert record["ai_family_history"] == "父亲患肺癌"

    async def test_transfer_to_empty_fields_without_copying_raw_history_back(self):
        mixed = "吸烟20年，母亲患胃癌，青霉素过敏"
        record = {"patient_appeal": "咳嗽3天", "old_medical_history": mixed, "family_history": "未填写"}
        await self.clean(
            record, personal_history="吸烟20年", family_history="母亲患胃癌", allergic_history="青霉素过敏"
        )
        assert record["old_medical_history"] == mixed
        assert record["ai_old_medical_history"] == ""
        assert record["ai_personal_history"] == "吸烟20年"
        assert record["ai_family_history"] == "母亲患胃癌"
        assert record["ai_allergic_history"] == "青霉素过敏"
        assert record["ai_new_medical_history"] == "本次就诊主要问题为咳嗽3天。"

    async def test_same_disease_in_patient_and_relative(self):
        record = {"family_history": "本人及父亲均患高血压，否认吸烟饮酒", "allergic_history": "否认过敏"}
        await self.clean(
            record, old_medical_history="高血压", family_history="父亲患高血压", personal_history="无特殊"
        )
        assert record["ai_old_medical_history"] == "高血压"
        assert record["ai_family_history"] == "父亲患高血压"
        assert record["ai_personal_history"] == ""
        assert record["ai_allergic_history"] == "无药物及食物过敏史"

    async def test_no_history_source(self):
        record = {"patient_appeal": "咳嗽3天", "old_medical_history": "不详"}
        await self.clean(record, old_medical_history="高血压", personal_history="吸烟", family_history="父亲患肺癌")
        for field in processor.CLEANED_HISTORY_FIELDS:
            assert record[f"ai_{field}"] == ""

    def test_offline_merge_includes_history_rules(self):
        _, prompt = load_prompts()
        assert "【病史字段归类与跨字段去重规则】" in prompt
        assert "【过敏史清洗规则】" in prompt
