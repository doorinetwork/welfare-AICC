"""P7 복지 지식 근거 검색 노드."""

from __future__ import annotations

import logging
from typing import Any

from langgraph.runtime import Runtime
from starlette.concurrency import run_in_threadpool

from app.agents.state import CounselState, TurnContext
from app.rag.age_filter import age_conflict, applicant_age
from app.rag.debug import record, record_payload, search_stage, search_trace
from app.rag.keywords import BROAD, KeywordFocus, compact, content_words
from app.rag.queries import expand, rewrite
from app.schemas.intent import SIDO_MAP, VALID_SIGUNGU_SET, starts_new_search_topic
from app.services.pipeline_router import UNKNOWN_REPLY_RE
from app.services.welfares import WelfareService

logger = logging.getLogger("uvicorn.error")
NO_EVIDENCE_ANSWER = "자료에서 확인하기 어렵습니다. 보건복지상담센터 129로 문의해 주세요. 번호는 129입니다."
E2_NO_MATCH_RERANK_THRESHOLD = 1.0
_E2_SPEAKER_NOISE = frozenset({
    "아버지", "어머니", "엄니", "엄마", "아빠", "할머니", "할아버지", "부모", "부모님",
    "어르신", "노인", "본인", "자신", "나이", "연세", "올해", "내년", "매달", "매월",
    "평생", "그대로", "궁금", "운영", "여부", "혼자", "며칠", "당장", "어제", "오늘",
    "내일", "우리", "동네", "생활비", "표",
})
_PROFILE_FOLLOWUP_WORDS = frozenset({
    "기초", "수급", "수급자", "기초수급", "기초수급자", "기초생활", "기초생활수급", "기초생활수급자",
    "생계", "생계급여", "차상위", "차상위계층", "상위", "계층", "의료급여", "주거급여", "일반", "가구",
    "혼자", "둘이", "부부", "부부가구", "집사람", "배우자", "아내", "남편", "영감", "할멈",
    "아들", "딸", "자녀", "가족", "전세", "월세", "자가", "임대", "서류", "증명서", "소득",
    "재산", "최대", "최소", "얼마", "비율", "금액", "그러면", "그럼", "그런데", "아니", "아니라",
    "아니고", "글쎄", "몰라", "모르", "장애", "장애인", "중증", "경증", "등록", "등급",
    "청년", "중장년", "노년", "살아", "살아요", "사는데",
    "잘못", "착각", "실수", "말했", "얘기", "아이고", "죄송",
})
_KNOWN_REGION_COMPACT = frozenset(
    tok
    for name in (*SIDO_MAP.keys(), *SIDO_MAP.values(), *VALID_SIGUNGU_SET)
    for tok in (
        compact(name),
        compact(name[:-1]) if len(name) >= 3 and name.endswith(("시", "군", "구")) else "",
    )
    if len(tok) >= 2
)
POLICY_FIELDS = (
    "serv_id", "serv_nm", "url", "source", "region", "org", "summary", "target_detail",
    "criteria", "benefit", "apply_guide", "contact", "reference_year", "retrieval", "score", "rerank_score",
)


def _grounding_terms(focus: KeywordFocus, query_text: str, slots) -> list[str]:
    region_compact = compact(f"{slots.region_sido or ''} {slots.region_sigungu or ''}")
    raw_terms = [
        word
        for group in focus.groups
        for word in group
        if word not in _E2_SPEAKER_NOISE and len(word) >= 2
    ]
    if not raw_terms:
        source_text = f"{slots.service_name or ''} {query_text}".strip()
        raw_terms = [
            w for w in content_words(source_text)
            if w not in _E2_SPEAKER_NOISE and len(w) >= 2
        ]
    return [t for t in dict.fromkeys(raw_terms) if not region_compact or t not in region_compact]


def _has_grounding_match(
    hits: list[dict], focus: KeywordFocus, query_text: str, slots, *, title_only: bool = False
) -> bool:
    """선택된 근거 중 사용자 발화의 핵심 주제 단서(지역명 제외)와 일치하는 문서가 있는지 판별."""
    if not hits:
        return False
    terms = _grounding_terms(focus, query_text, slots)
    if not terms:
        return True
    fields = ("serv_nm",) if title_only else ("serv_nm", "summary", "benefit", "target_detail")
    for hit in hits:
        haystack = compact(" ".join(str(hit.get(f) or "") for f in fields))
        if any(t in haystack for t in terms):
            return True
    return False


def _prior_user_topic_text(analysis, history) -> tuple[str | None, bool]:
    """현재 턴이 지역·프로필 보완, 정정, 또는 '모름' 응답이고 제도명이 비어 있으면 직전 사용자 질문의 주제를 복원.

    Returns `(prior_text, replace_current)`: `replace_current=True`이면 현재 턴의 노이즈('서류 본 적 없어요',
    '차상위가 아니라 기초수급자예요' 등)를 합치지 않고 직전 주제 발화를 검색 주제 원문으로 사용한다.
    """
    if analysis.slots.service_name or not history:
        return None, False
    if analysis.topic_changed or starts_new_search_topic(analysis.cleaned_text, None, analysis.slots):
        return None, False
    prior_user: str | None = None
    for role, content in reversed(history):
        if role == "user" and content.strip():
            prior_user = content.strip()
            break
    if not prior_user:
        return None, False
    if UNKNOWN_REPLY_RE.search(analysis.cleaned_text):
        return prior_user, True
    cur_region = compact(f"{analysis.slots.region_sido or ''} {analysis.slots.region_sigungu or ''}")
    cur_words = [
        w for w in content_words(analysis.cleaned_text)
        if w not in _E2_SPEAKER_NOISE
        and w not in _PROFILE_FOLLOWUP_WORDS
        and w not in _KNOWN_REGION_COMPACT
        and (not cur_region or w not in cur_region)
    ]
    if not cur_words:
        # 현재 턴이 프로필 보완·정정('전주가 아니라 고창군', '차상위가 아니라 기초수급자', '둘이 살아요')만 담고 있으면
        # 직전 사용자 발화의 주제를 복원한다(직전 발화에 남아 있던 옛 지역·수급 단어는 슬롯 필터에 위임).
        return prior_user, (analysis.intent == "ctrl.correct" or bool(content_words(analysis.cleaned_text)))
    return None, False


def make_rag_node(rag_service: Any, *, debug: bool = False):
    async def rag_node(state: CounselState, runtime: Runtime[TurnContext]) -> dict[str, Any]:
        ctx = runtime.context
        decision = state["decision"]
        assert decision is not None
        analysis = decision.analysis

        with search_trace(ctx.request_id, enabled=debug):
            if analysis.intent == "ctrl.repeat" and ctx.call_state and ctx.call_state.last_assistant_reply:
                record("retrieval", "skipped", reason="repeat_previous_answer")
                return {"db_hits": [], "allowed_source_ids": None}

            hits = []
            focus = KeywordFocus()
            age = applicant_age(analysis)
            failure = "no_evidence"
            prior_topic, replace_cur = _prior_user_topic_text(analysis, ctx.history)
            if prior_topic:
                effective_text = prior_topic if replace_cur else f"{prior_topic} {analysis.cleaned_text}".strip()
                # 정정(ctrl.correct) 직후 직전 발화에 있던 옛 지역·배제어가 KeywordFocus에 혼입되지 않도록 제거
                if replace_cur and analysis.slots.region_sigungu:
                    effective_text = " ".join(
                        tok for tok in effective_text.split()
                        if compact(tok).rstrip("시군구에서의로은는이가") not in _KNOWN_REGION_COMPACT
                        and compact(tok) not in _KNOWN_REGION_COMPACT
                    ) or prior_topic
                effective_analysis = analysis.model_copy(update={"cleaned_text": effective_text})
            else:
                effective_analysis = analysis
            if rag_service is not None and hasattr(rag_service, "search_welfare"):
                try:
                    record("context_resolution", "completed", outcome=state.get("context_resolution"))
                    query = analysis.standalone_query or analysis.cleaned_text
                    expansions: tuple[str, ...] = ()
                    prev_u_ctx = ""
                    if not analysis.topic_changed and ctx.history:
                        for role, content in reversed(ctx.history):
                            if role == "user" and content.strip():
                                prev_u_ctx = content.strip()
                                break
                    try:
                        with search_stage("query_rewrite") as result:
                            query = rewrite(effective_analysis, context_text=prev_u_ctx)
                            result["changed"] = query != analysis.cleaned_text
                    except (TypeError, ValueError):
                        record("query_rewrite_fallback", "completed", source="standalone_query" if analysis.standalone_query else "cleaned_text")
                    try:
                        with search_stage("query_expansion") as result:
                            expansions = expand(effective_analysis, query)
                            result["count"] = len(expansions)
                    except (TypeError, ValueError):
                        record("query_expansion_fallback", "completed", count=0)
                    focus = await run_in_threadpool(KeywordFocus.from_analysis, effective_analysis)
                    query = focus.enrich(query)
                    limit = 12 if focus.groups or focus.excluded or (age and not analysis.slots.service_name) else 3
                    record_payload(
                        "retrieval_input", "prepared", canonical_query=query, expanded_queries=expansions,
                        keywords=focus.groups, phrases=focus.phrases,
                        slots=analysis.slots.model_dump(mode="json", exclude_none=True),
                    )
                    analysis.standalone_query = query
                    if decision.turn_trace is not None:
                        decision.turn_trace["query_expansion_count"] = len(expansions)
                    with search_stage("retrieval", route=decision.action, limit=limit) as result:
                        options = {"expansions": expansions} if isinstance(rag_service, WelfareService) else {}
                        hits = await run_in_threadpool(
                            rag_service.search_welfare,
                            focus.search_slots(analysis.slots),
                            query=query,
                            limit=limit,
                            **options,
                        )
                        result["hit_count"] = len(hits)
                        result["methods"] = sorted({hit.get("retrieval", "ilike") for hit in hits})
                except Exception as exc:
                    failure = "retrieval_failed"
                    hits = []
                    logger.warning(
                        "[RAG][retrieval][failed] 복지 근거 조회 실패 request_id=%s error=%s",
                        ctx.request_id, type(exc).__name__,
                    )
            else:
                record("retrieval", "skipped", reason="service_unavailable")

            with search_stage("select_final_evidence", limit=3) as result:
                def _is_province_wide(hit: dict) -> bool:
                    if not analysis.slots.region_sido:
                        return False
                    region = (hit.get("region") or "").strip()
                    return bool(region) and (region.endswith("광역") or len(region.split()) == 1)

                eligible = [
                    hit for hit in hits
                    if hit.get("serv_id")
                    and (hit.get("retrieval") or (hit.get("score") or 0) >= 40)
                    and (
                        hit.get("source") != "지자체"
                        or analysis.slots.region_sigungu
                        or _is_province_wide(hit)
                    )
                ]
                program = analysis.slots.service_name
                exact = [hit for hit in eligible if program and hit.get("serv_nm") == program]
                # Retain an explicitly requested policy so its age limit can be explained.
                compatible = [hit for hit in eligible if not age_conflict(age, hit)]
                result["age_excluded"] = len(eligible) - len(compatible) if not exact else 0
                selected = (exact or focus.rank_evidence(compatible))[:3]
                # 근거 적합성 E2 게이트: 명시 제도(exact)가 아니고 리랭커 점수가 낮으며 핵심 주제 일치가 없으면 무관 근거로 차단
                if selected and not exact:
                    rerank_scores = [
                        float(h["rerank_score"]) for h in selected if h.get("rerank_score") is not None
                    ]
                    if rerank_scores:
                        top_score = max(rerank_scores)
                        has_any_match = _has_grounding_match(
                            selected, focus, effective_analysis.cleaned_text, analysis.slots, title_only=False
                        )
                        if top_score < E2_NO_MATCH_RERANK_THRESHOLD and not has_any_match:
                            selected = []
                            failure = "no_evidence"
                result["keyword_count"] = len(focus.groups)
                result["candidate_count"] = len(hits)
                result["source_ids"] = [hit["serv_id"] for hit in selected]
                result["policies"] = [
                    {field: hit[field] for field in POLICY_FIELDS if field in hit}
                    for hit in selected
                ]

            if selected:
                return {
                    "db_hits": selected,
                    "allowed_source_ids": {hit["serv_id"] for hit in selected},
                }

            record("retrieval_outcome", "completed", reason=failure)
            return {
                "decision": decision.model_copy(update={
                    "route": "unknown", "exit_code": "E2",
                    "coexisting_local_hint": None, "proactive_resume_hint": None,
                }),
                "db_hits": [],
                "allowed_source_ids": set(),
                "raw_answer": NO_EVIDENCE_ANSWER,
                "retrieval_failure": failure,
            }

    return rag_node
