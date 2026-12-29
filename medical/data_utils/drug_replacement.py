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

"""医生药名人工映射表，以及未命中药名的并发登记."""

from sqlalchemy import String, bindparam, insert, literal, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column


class Base(DeclarativeBase):
    pass


class DrugReplacement(Base):
    __tablename__ = "mlops_drug_replace_name"

    doctor_id: Mapped[int] = mapped_column()
    organization_id: Mapped[int] = mapped_column()
    organization_name: Mapped[str] = mapped_column(String(100))
    drug_name: Mapped[str] = mapped_column(String(255))
    replace_name: Mapped[str] = mapped_column(String(255))
    created_by: Mapped[str | None] = mapped_column(String(100))
    updated_by: Mapped[str | None] = mapped_column(String(100))

    # 只声明 ORM 身份，兼容没有物理主键的旧表。查询按列读取以识别冲突映射。
    __mapper_args__ = {"primary_key": [organization_id, doctor_id, drug_name]}


def register_missing(engine, names: set[str], defaults: dict) -> None:
    """登记前检查已存在的药名，不覆盖人工替换值."""
    model = DrugReplacement
    existing = select(model.drug_name).where(model.doctor_id == defaults["doctor_id"])
    with Session(engine) as session, session.begin():
        if engine.dialect.name == "sqlite":
            # 在一条写语句中判断并插入，避免先读后写造成的并发重复登记。
            name = bindparam("candidate")
            source = select(*(literal(v) for v in defaults.values()), name).where(
                ~existing.where(model.drug_name == name).exists()
            )
            statement = insert(model.__table__).from_select([*defaults, "drug_name"], source)
            session.execute(statement, [{"candidate": v} for v in sorted(names)])
            return

        pending = names.difference(session.scalars(existing.where(model.drug_name.in_(names))))
        if not pending:
            return
        statement = insert(model)
        if engine.dialect.name in {"mysql", "mariadb"}:
            from sqlalchemy.dialects.mysql import insert as mysql_insert

            statement = mysql_insert(model).on_duplicate_key_update(drug_name=model.drug_name)
        session.execute(statement, [dict(defaults, drug_name=name) for name in sorted(pending)])
