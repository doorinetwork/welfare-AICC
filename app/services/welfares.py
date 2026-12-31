"""복지서비스 검색 비즈니스 로직 서비스 (`app/services/welfares.py`).

서비스 API 개발 인수인계서 규약에 따라 `ensure_schema()`로 스키마 무결성을 검증한 뒤
`WelfareRepository`를 호출해 중앙·지자체 복지서비스를 조합하고,
에이전트 프롬프트에 주입할 근거 텍스트를 포맷한다.
"""

from __future__ import annotations

import ast
import re
from threading import Lock
from typing import TYPE_CHECKING, Any

from app.guardrails.output_guard import OFFICIAL_PHONE_RE, extract_official_phones
from app.rag.debug import record, search_stage
from app.services.errors import ServiceError

if TYPE_CHECKING:
    from app.core.settings import Settings
    from app.rag.tools.hybrid import HybridWelfareSearch
    from app.repositories.welfares import WelfareRepository
    from app.schemas.intent import WelfareSlots

# DB 행정구역·관심주제 라벨 차이 보정 및 검색 불용어 사전
DB_SIDO_ALIAS = {
    "전라남도": "전남광주통합특별시",
    "광주광역시": "전남광주통합특별시",
}
GWANGJU_DISTRICTS = ("동구", "서구", "남구", "북구", "광산구")
DB_THEME_EXPAND = {
    "보육·교육": ("보육", "교육"),
    "돌봄·요양": ("보호·돌봄",),
    "생활지원": ("생활지원", "에너지"),
}
SEARCH_STOPWORDS = frozenset({
    "복지", "서비스", "지원", "추천", "알려줘", "알려주세요", "자격", "조건", "금액", "방법", "맞춤",
    "사는", "살고", "거주", "있는", "있어요", "있나요", "받을", "어디", "얼마", "어떻게", "무엇", "어떤",
    "서울", "부산", "대구", "인천", "광주", "대전", "울산", "세종", "경기", "경기도", "강원", "충북", "충남", "전북", "전남", "경북", "경남", "제주",
    "청년", "청년인데", "노인", "어르신", "중장년", "가구", "인가구",
})


# detail 컬럼의 리스트 문자열에서 전화번호·핵심 연락처만 정제 추출 (첨부파일 URL 제외, output_guard 공식 번호 패턴과 동기화)
_DETAIL_PHONE_RE = OFFICIAL_PHONE_RE


def _extract_detail_contact(raw_detail: str | None) -> str:
    if not raw_detail or raw_detail == "[]":
        return ""
    try:
        parsed = ast.literal_eval(raw_detail)
    except (ValueError, SyntaxError):
        return ""
    if not isinstance(parsed, list):
        return ""
    phone_snippets: list[str] = []
    fallback_snippets: list[str] = []
    for item in parsed:
        if isinstance(item, dict):
            for k, v in item.items():
                key = str(k).strip()
                val = str(v).strip()
                if not val or val.startswith(("http://", "https://")) or key.lower().endswith((".pdf", ".hwp", ".hwpx", ".doc", ".docx")):
                    continue
                entry = f"{key}: {val}"
                if extract_official_phones(val):
                    if entry not in phone_snippets:
                        phone_snippets.append(entry)
                elif len(fallback_snippets) < 2 and entry not in fallback_snippets:
                    fallback_snippets.append(entry)
    chosen = phone_snippets[:4] if phone_snippets else fallback_snippets[:2]
    return " / ".join(chosen)[:220]


# 슬롯과 질의에서 DB 매칭용 핵심 검색 토큰 추출
def _extract_search_tokens(
    service_name: str | None,
    keywords: list[str],
    query: str,
    *,
    extra_terms: tuple[str | None, ...] = (),
) -> list[str]:
    tokens: list[str] = []
    if service_name:
        tokens.append(service_name)
        for piece in re.split(r"[·\s]+", service_name):
            if len(piece) >= 2 and piece not in tokens:
                tokens.append(piece)
        compact = service_name.replace(" ", "")
        if len(compact) >= 4 and compact[:4] not in tokens:
            tokens.append(compact[:4])
    for kw in keywords:
        for piece in re.split(r"[·\s]+", kw):
            if len(piece) >= 2 and piece not in SEARCH_STOPWORDS and piece not in tokens:
                tokens.append(piece)
    for term in extra_terms:
        if term and len(term) >= 2 and term not in tokens:
            tokens.append(term)
    if not tokens and query:
        for piece in re.findall(r"[가-힣]{2,}", query):
            if piece in SEARCH_STOPWORDS or piece.endswith(("구", "군", "시", "도", "인데", "예요", "에요")):
                continue
            if piece not in tokens:
                tokens.append(piece)
            if len(tokens) >= 3:
                break
    return tokens[:4]


# 복지서비스 조회·조합·근거 포맷 담당 서비스 (인수인계서 Service 계층)
class WelfareService:
    def __init__(
        self, repo: WelfareRepository, settings: Settings, *, hybrid: HybridWelfareSearch | None = None,
    ) -> None:
        self.repo = repo
        self.settings = settings
        self.hybrid = hybrid
        self.lock = Lock()
        self.schema_verified = False

    # 복지 테이블 스키마 검증 실행
    def check_schema(self) -> dict[str, Any]:
        with self.lock:
            result = self.repo.check_schema()
            self.schema_verified = True
            return result

    # 최초 1회 스키마 무결성 확인 (인수인계서 ensure_schema 패턴)
    def ensure_schema(self) -> None:
        with self.lock:
            if not self.schema_verified:
                self.repo.check_schema()
                self.schema_verified = True

    # 발화 분석 슬롯 기준으로 중앙·지자체 복지서비스 검색 및 우선순위 조합
    def search_welfare(
        self,
        slots: WelfareSlots,
        *,
        query: str = "",
        limit: int = 3,
        expansions: tuple[str, ...] = (),
    ) -> list[dict[str, Any]]:
        if self.hybrid is not None:
            hits = self.hybrid.search(slots, query=query, limit=limit, expansions=expansions)
            if hits is not None:
                if hits:
                    central_ids = [hit["serv_id"] for hit in hits if hit["source"] == "중앙부처"]
                    regional_ids = [hit["serv_id"] for hit in hits if hit["source"] == "지자체"]
                    urls = {}
                    try:
                        urls = self.repo.policy_urls(central_ids, regional_ids)
                    except ServiceError as exc:
                        record("policy_url_lookup", "failed", error=type(exc).__name__)
                    contacts = {}
                    if hasattr(self.repo, "policy_contacts"):
                        try:
                            contacts = self.repo.policy_contacts(central_ids, regional_ids)
                        except ServiceError as exc:
                            record("policy_contact_lookup", "failed", error=type(exc).__name__)
                    for hit in hits:
                        key = (hit["source"], hit["serv_id"])
                        hit["url"] = urls.get(key)
                        rprs, raw_detail = contacts.get(key, (None, None))
                        detail_contact = _extract_detail_contact(raw_detail)
                        if not hit.get("contact"):
                            hit["contact"] = rprs or detail_contact or None
                        elif detail_contact and _DETAIL_PHONE_RE.search(detail_contact) and not _DETAIL_PHONE_RE.search(str(hit["contact"])):
                            hit["contact"] = f"{hit['contact']} ({detail_contact})"
                return hits

        try:
            with search_stage("schema_check"):
                self.ensure_schema()
        except Exception:
            record("fallback", "completed", reason="schema_check_failed")
            return []

        tokens = _extract_search_tokens(
            slots.service_name,
            slots.query_keywords,
            query,
            extra_terms=(slots.housing_tenure, slots.utility_type),
        )
        life_kw = "임신" if slots.life_cycle == "임신·출산" else (slots.life_cycle or "")
        hh_kw = slots.household_type[0] if slots.household_type else ""
        theme_kws: list[str] = []
        for th in slots.interest_theme:
            theme_kws.extend(DB_THEME_EXPAND.get(th, (th,)))
        theme_kw = theme_kws[0] if theme_kws else ""

        sido_db = DB_SIDO_ALIAS.get(slots.region_sido or "", slots.region_sido or "")
        sgg_db = slots.region_sigungu or ""
        has_region = bool(sido_db or sgg_db)
        allowed_sggs = GWANGJU_DISTRICTS if (slots.region_sido == "광주광역시" and not sgg_db) else ()
        excluded_sggs = GWANGJU_DISTRICTS if (slots.region_sido == "전라남도" and not sgg_db) else ()

        record(
            "prepare_query", "completed", token_count=len(tokens), db_token_count=min(len(tokens), 2),
            has_life_cycle=bool(life_kw), has_household_type=bool(hh_kw), has_theme=bool(theme_kw),
            has_province=bool(sido_db), has_district=bool(sgg_db),
            allowed_district_count=len(allowed_sggs), excluded_district_count=len(excluded_sggs),
        )

        with search_stage("central_lookup", method="ilike", limit=limit) as result:
            raw_central = self.repo.search_central(
                tokens=tokens, life_kw=life_kw, hh_kw=hh_kw, theme_kw=theme_kw, limit=limit
            )
            result["candidate_count"] = len(raw_central)
        raw_regional = []
        if has_region:
            with search_stage("regional_lookup", method="ilike", limit=limit) as result:
                raw_regional = self.repo.search_regional(
                    sido=sido_db,
                    sgg=sgg_db,
                    allowed_sggs=allowed_sggs,
                    excluded_sggs=excluded_sggs,
                    tokens=tokens,
                    life_kw=life_kw,
                    hh_kw=hh_kw,
                    theme_kw=theme_kw,
                    limit=limit,
                )
                result["candidate_count"] = len(raw_regional)
        else:
            record("regional_lookup", "skipped", reason="no_region")

        with search_stage("normalize_candidates") as result:
            central_hits = [self._normalize_central(r) for r in raw_central]
            regional_hits = [self._normalize_regional(r) for r in raw_regional]
            result["candidates"] = [
                {"serv_id": hit["serv_id"], "source": hit["source"], "score": hit["score"]}
                for hit in central_hits + regional_hits
            ]

        # 핵심 키워드 직접 매칭 결과가 있으면 무관한 저득점 노이즈 제거
        strong_match = any(h["score"] >= 60 for h in central_hits + regional_hits)
        if strong_match:
            central_hits = [h for h in central_hits if h["score"] >= 40]
            regional_hits = [h for h in regional_hits if h["score"] >= 40]
        record(
            "filter_candidates", "completed", minimum_score=40 if strong_match else None,
            central_count=len(central_hits), regional_count=len(regional_hits),
        )

        if regional_hits and not central_hits:
            ordered = regional_hits
        elif has_region and regional_hits:
            ordered = central_hits[:2] + regional_hits[:2]
        else:
            ordered = central_hits

        combined: list[dict[str, Any]] = []
        seen: set[str] = set()
        for row in ordered:
            if row["serv_id"] not in seen:
                seen.add(row["serv_id"])
                combined.append(row)
            if len(combined) >= limit:
                break
        record("select_evidence", "completed", hit_count=len(combined), limit=limit)
        return combined

    def _normalize_central(self, r: dict[str, Any]) -> dict[str, Any]:
        return {
            "source": "중앙부처",
            "serv_id": r["serv_id"],
            "serv_nm": r["serv_nm"],
            "url": (r.get("serv_dtl_link") or "").strip() or None,
            "org": r["jur_mnof_nm"] or "중앙부처",
            "region": "전국",
            "contact": r["contact"] or "129",
            "summary": (r["summary"] or "")[:240],
            "target_detail": (r["target_detail"] or "")[:240],
            "criteria": (r["criteria"] or "")[:240],
            "benefit": (r["benefit"] or "")[:260],
            "apply_guide": _extract_detail_contact(r["extra_detail"]),
            "score": int(r["score"] or 0),
        }

    def _normalize_regional(self, r: dict[str, Any]) -> dict[str, Any]:
        return {
            "source": "지자체",
            "serv_id": r["serv_id"],
            "serv_nm": r["serv_nm"],
            "url": (r.get("serv_dtl_link") or "").strip() or None,
            "org": r["biz_chr_dept_nm"] or f"{r['ctpv_nm'] or ''} {r['sgg_nm'] or ''}".strip(),
            "region": f"{r['ctpv_nm'] or ''} {r['sgg_nm'] or '광역'}".strip(),
            "contact": _extract_detail_contact(r["extra_detail"]) or "관할 주민센터 또는 129",
            "summary": (r["summary"] or "")[:240],
            "target_detail": (r["target_detail"] or "")[:240],
            "criteria": (r["criteria"] or "")[:240],
            "benefit": (r["benefit"] or "")[:260],
            "apply_guide": (r["apply_guide"] or "")[:200],
            "score": int(r["score"] or 0),
        }

    # 검색 결과를 에이전트 프롬프트에 주입할 구조화 근거 텍스트로 포맷 (공식 문의처 최상단 명시·원문 분리)
    @staticmethod
    def format_welfare_context(hits: list[dict[str, Any]]) -> str:
        if not hits:
            return ""
        blocks: list[str] = [
            "[복지 DB 공식 근거 — 아래 명시된 공식 문의처 번호·금액·자격·제외 조건 원문 그대로만 답변하세요]"
        ]
        for idx, h in enumerate(hits, 1):
            contact = (h.get("contact") or "").strip()
            contact_tag = f" | 공식 문의처: {contact}" if contact else ""
            lines = [
                f"{idx}. [{h['source']}] {h['serv_nm']} (지역: {h['region']} | 기관: {h['org']}{contact_tag})",
            ]
            if h.get("summary"):
                lines.append(f"   - 개요: {h['summary']}")
            if h.get("target_detail"):
                lines.append(f"   - 대상·제외 조건(원문): {h['target_detail']}")
            if h.get("criteria"):
                lines.append(f"   - 선정기준(원문): {h['criteria']}")
            if h.get("benefit"):
                lines.append(f"   - 지원금액·내용(원문): {h['benefit']}")
            if h.get("apply_guide"):
                lines.append(f"   - 신청·절차: {h['apply_guide']}")
            blocks.append("\n".join(lines))
        return "\n\n".join(blocks)
