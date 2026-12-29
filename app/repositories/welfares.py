"""복지서비스 읽기 전용 Repository (`app/repositories/welfares.py`).

서비스 API 개발 인수인계서 규약에 따라 파일명은 복수형(`welfares.py`),
클래스명은 단수형(`WelfareRepository`)으로 작성하며,
`schema_check()` 스키마 검증과 `self.db.read()` + ORM `Session` 읽기 전용 조회를 수행한다.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sqlalchemy import Integer, case, cast, func, inspect, literal, or_, select, union_all
from sqlalchemy.orm import Session

from app.models.welfare import (
    CentralWelfareDetail,
    CentralWelfareList,
    RegionalWelfareDetail,
    RegionalWelfareList,
)

if TYPE_CHECKING:
    from app.db.connection import Database

WELFARE_MODELS = (
    CentralWelfareList,
    CentralWelfareDetail,
    RegionalWelfareList,
    RegionalWelfareDetail,
)


# 복지서비스 4개 ORM 테이블의 존재·컬럼·NULL 허용·PK 일치 여부 검증
def schema_check(db: Database) -> dict[str, Any]:
    with db.engine.connect() as connection:
        inspector = inspect(connection)
        checked_tables: list[str] = []
        for model in WELFARE_MODELS:
            expected = model.__table__
            if not inspector.has_table(expected.name, schema=expected.schema):
                raise RuntimeError(f"복지 테이블이 없습니다. {expected.fullname}")

            actual_columns = {
                col["name"]: col
                for col in inspector.get_columns(expected.name, schema=expected.schema)
            }
            errors: list[str] = []
            for column in expected.columns:
                actual = actual_columns.get(column.name)
                if actual is None:
                    errors.append(f"{expected.name}.{column.name} 컬럼 누락")
                    continue
                if actual["nullable"] != column.nullable:
                    errors.append(f"{expected.name}.{column.name} NULL 허용 여부 불일치")

            actual_pk = (
                inspector.get_pk_constraint(expected.name, schema=expected.schema).get(
                    "constrained_columns"
                )
                or []
            )
            expected_pk = list(expected.primary_key.columns.keys())
            if expected_pk != actual_pk:
                errors.append(f"{expected.name} 기본 키 불일치")
            if errors:
                raise RuntimeError(", ".join(errors))
            checked_tables.append(expected.name)
        return {"tables": checked_tables, "status": "ok"}


# 중앙·지자체 복지서비스 읽기 전용 DB 통신 Repository
class WelfareRepository:
    def __init__(self, db: Database) -> None:
        self.db = db

    # 복지 도메인 테이블 스키마 무결성 검증
    def check_schema(self) -> dict[str, Any]:
        return schema_check(self.db)

    def policy_urls(
        self, central_ids: list[str], regional_ids: list[str],
    ) -> dict[tuple[str, str], str | None]:
        query = union_all(
            select(literal("중앙부처"), CentralWelfareList.serv_id, CentralWelfareList.serv_dtl_link)
            .where(CentralWelfareList.serv_id.in_(central_ids)),
            select(literal("지자체"), RegionalWelfareList.serv_id, RegionalWelfareList.serv_dtl_link)
            .where(RegionalWelfareList.serv_id.in_(regional_ids)),
        )
        with self.db.read() as conn:
            return {(source, serv_id): (url or "").strip() or None for source, serv_id, url in conn.execute(query)}

    def policy_contacts(
        self, central_ids: list[str], regional_ids: list[str],
    ) -> dict[tuple[str, str], tuple[str | None, str | None]]:
        """하이브리드 검색 결과의 중앙·지자체 공식 연락처(`rprs_ctadr`, `detail`)를 PK 조회로 보강한다."""
        subqueries = []
        if central_ids:
            subqueries.append(
                select(
                    literal("중앙부처"),
                    CentralWelfareDetail.serv_id,
                    CentralWelfareDetail.rprs_ctadr,
                    CentralWelfareDetail.detail,
                ).where(CentralWelfareDetail.serv_id.in_(central_ids))
            )
        if regional_ids:
            subqueries.append(
                select(
                    literal("지자체"),
                    RegionalWelfareDetail.serv_id,
                    literal(None),
                    RegionalWelfareDetail.detail,
                ).where(RegionalWelfareDetail.serv_id.in_(regional_ids))
            )
        if not subqueries:
            return {}
        query = union_all(*subqueries) if len(subqueries) > 1 else subqueries[0]
        with self.db.read() as conn:
            return {
                (source, serv_id): (
                    (rprs or "").strip() or None,
                    (detail or "").strip() or None,
                )
                for source, serv_id, rprs, detail in conn.execute(query)
            }

    # 중앙부처 복지 목록·상세 ORM 읽기 전용 조회
    def search_central(
        self,
        *,
        tokens: list[str],
        life_kw: str,
        hh_kw: str,
        theme_kw: str,
        limit: int = 3,
    ) -> list[dict[str, Any]]:
        t0 = f"%{tokens[0]}%" if len(tokens) > 0 else ""
        t1 = f"%{tokens[1]}%" if len(tokens) > 1 else ""
        life_pat = f"%{life_kw}%" if life_kw else ""
        hh_pat = f"%{hh_kw}%" if hh_kw else ""
        theme_pat = f"%{theme_kw}%" if theme_kw else ""

        score_terms = []
        where_terms = []
        if t0:
            score_terms.append(case((CentralWelfareList.serv_nm.ilike(t0), 60), else_=0))
            score_terms.append(case((func.coalesce(CentralWelfareList.serv_dgst, "").ilike(t0), 20), else_=0))
            where_terms.append(CentralWelfareList.serv_nm.ilike(t0))
            where_terms.append(func.coalesce(CentralWelfareList.serv_dgst, "").ilike(t0))
        if t1:
            score_terms.append(case((CentralWelfareList.serv_nm.ilike(t1), 40), else_=0))
            where_terms.append(CentralWelfareList.serv_nm.ilike(t1))
            where_terms.append(func.coalesce(CentralWelfareList.serv_dgst, "").ilike(t1))
        if life_pat:
            score_terms.append(case((func.coalesce(CentralWelfareList.life_array, "").ilike(life_pat), 15), else_=0))
            where_terms.append(func.coalesce(CentralWelfareList.life_array, "").ilike(life_pat))
        if hh_pat:
            score_terms.append(case((func.coalesce(CentralWelfareList.trgter_indvdl_array, "").ilike(hh_pat), 12), else_=0))
        if theme_pat:
            score_terms.append(case((func.coalesce(CentralWelfareList.intrs_thema_array, "").ilike(theme_pat), 15), else_=0))
            where_terms.append(func.coalesce(CentralWelfareList.intrs_thema_array, "").ilike(theme_pat))

        if not where_terms:
            return []

        score_expr = sum(score_terms) if score_terms else cast(0, Integer)
        inq_order = cast(func.coalesce(func.nullif(CentralWelfareList.inq_num, ""), "0"), Integer)

        query = (
            select(
                CentralWelfareList.serv_id,
                CentralWelfareList.serv_nm,
                CentralWelfareList.serv_dtl_link,
                CentralWelfareList.jur_mnof_nm,
                func.coalesce(CentralWelfareDetail.rprs_ctadr, CentralWelfareList.rprs_ctadr).label("contact"),
                func.coalesce(CentralWelfareDetail.wlfare_info_outl_cn, CentralWelfareList.serv_dgst).label("summary"),
                CentralWelfareDetail.tgtr_dtl_cn.label("target_detail"),
                CentralWelfareDetail.slct_crit_cn.label("criteria"),
                CentralWelfareDetail.alw_serv_cn.label("benefit"),
                CentralWelfareDetail.detail.label("extra_detail"),
                score_expr.label("score"),
            )
            .outerjoin(CentralWelfareDetail, CentralWelfareList.serv_id == CentralWelfareDetail.serv_id)
            .where(or_(*where_terms))
            .order_by(score_expr.desc(), inq_order.desc())
            .limit(limit)
        )

        with self.db.read() as conn:
            with Session(bind=conn) as session:
                rows = session.execute(query).mappings().all()
                return [dict(r) for r in rows if int(r["score"] or 0) > 0]

    # 지자체 복지 목록·상세 ORM 읽기 전용 조회 (원칙 5: 지정 지역 외 타 지자체 혼입 차단)
    def search_regional(
        self,
        *,
        sido: str,
        sgg: str,
        allowed_sggs: tuple[str, ...] = (),
        excluded_sggs: tuple[str, ...] = (),
        tokens: list[str],
        life_kw: str,
        hh_kw: str,
        theme_kw: str,
        limit: int = 3,
    ) -> list[dict[str, Any]]:
        t0 = f"%{tokens[0]}%" if len(tokens) > 0 else ""
        t1 = f"%{tokens[1]}%" if len(tokens) > 1 else ""
        life_pat = f"%{life_kw}%" if life_kw else ""
        hh_pat = f"%{hh_kw}%" if hh_kw else ""
        theme_pat = f"%{theme_kw}%" if theme_kw else ""

        score_terms = []
        where_terms = []
        if sgg:
            score_terms.append(case((RegionalWelfareList.sgg_nm == sgg, 25), else_=0))
        if t0:
            score_terms.append(case((RegionalWelfareList.serv_nm.ilike(t0), 60), else_=0))
            score_terms.append(case((func.coalesce(RegionalWelfareList.serv_dgst, "").ilike(t0), 20), else_=0))
            where_terms.append(RegionalWelfareList.serv_nm.ilike(t0))
            where_terms.append(func.coalesce(RegionalWelfareList.serv_dgst, "").ilike(t0))
        if t1:
            score_terms.append(case((RegionalWelfareList.serv_nm.ilike(t1), 40), else_=0))
            where_terms.append(RegionalWelfareList.serv_nm.ilike(t1))
            where_terms.append(func.coalesce(RegionalWelfareList.serv_dgst, "").ilike(t1))
        if life_pat:
            score_terms.append(case((func.coalesce(RegionalWelfareList.life_nm_array, "").ilike(life_pat), 15), else_=0))
            where_terms.append(func.coalesce(RegionalWelfareList.life_nm_array, "").ilike(life_pat))
        if hh_pat:
            score_terms.append(case((func.coalesce(RegionalWelfareList.trgter_indvdl_nm_array, "").ilike(hh_pat), 12), else_=0))
        if theme_pat:
            score_terms.append(case((func.coalesce(RegionalWelfareList.intrs_thema_nm_array, "").ilike(theme_pat), 15), else_=0))
            where_terms.append(func.coalesce(RegionalWelfareList.intrs_thema_nm_array, "").ilike(theme_pat))

        if not where_terms:
            return []

        score_expr = sum(score_terms) if score_terms else cast(0, Integer)
        inq_order = cast(func.coalesce(func.nullif(RegionalWelfareList.inq_num, ""), "0"), Integer)

        filters = [or_(*where_terms)]
        if sido:
            filters.append(RegionalWelfareList.ctpv_nm == sido)
        if sgg:
            filters.append(or_(RegionalWelfareList.sgg_nm == sgg, RegionalWelfareList.sgg_nm.is_(None), RegionalWelfareList.sgg_nm == ""))
        elif allowed_sggs:
            filters.append(or_(RegionalWelfareList.sgg_nm.in_(allowed_sggs), RegionalWelfareList.sgg_nm.is_(None), RegionalWelfareList.sgg_nm == ""))
        elif excluded_sggs:
            filters.append(or_(RegionalWelfareList.sgg_nm.notin_(excluded_sggs), RegionalWelfareList.sgg_nm.is_(None), RegionalWelfareList.sgg_nm == ""))

        query = (
            select(
                RegionalWelfareList.serv_id,
                RegionalWelfareList.serv_nm,
                RegionalWelfareList.serv_dtl_link,
                RegionalWelfareList.ctpv_nm,
                RegionalWelfareList.sgg_nm,
                RegionalWelfareList.biz_chr_dept_nm,
                RegionalWelfareList.serv_dgst.label("summary"),
                RegionalWelfareDetail.sprt_trgt_cn.label("target_detail"),
                RegionalWelfareDetail.slct_crit_cn.label("criteria"),
                RegionalWelfareDetail.alw_serv_cn.label("benefit"),
                func.coalesce(RegionalWelfareDetail.aply_mtd_cn, RegionalWelfareList.aply_mtd_nm).label("apply_guide"),
                RegionalWelfareDetail.detail.label("extra_detail"),
                score_expr.label("score"),
            )
            .outerjoin(RegionalWelfareDetail, RegionalWelfareList.serv_id == RegionalWelfareDetail.serv_id)
            .where(*filters)
            .order_by(score_expr.desc(), inq_order.desc())
            .limit(limit)
        )

        with self.db.read() as conn:
            with Session(bind=conn) as session:
                rows = session.execute(query).mappings().all()
                return [dict(r) for r in rows if int(r["score"] or 0) > 0]
