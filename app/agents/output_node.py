"""P9 출력 가드레일·1회 교정 재생성 노드 (`output_node`).

- 출력 정제(한자·내부 태그·마크다운·220자 구어체·출처 검증)를 수행한다.
- v2.3 P9: 금지 단정어 검출(`needs_regeneration=True`) 시 1회 교정 재생성 후 재검증한다.
- CallState의 `last_assistant_reply`를 갱신하고 최종 `final` 이벤트를 송출한다.
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from langchain.messages import HumanMessage, SystemMessage
from langgraph.config import get_stream_writer
from langgraph.runtime import Runtime

from app.agents.state import CounselState, TurnContext
from app.guardrails import GuardrailError
from app.guardrails.output_guard import (
    MAX_OUTPUT_NUMBERS,
    count_quant_numbers,
    extract_official_phones,
    extract_quant_number_tokens,
)
from app.rag.debug import record_payload
from app.schemas.conversations import ConversationTopic
from app.schemas.intent import IntentAnalysisResult, extract_search_topic_keywords
from app.services.pipeline_router import finalize_assistant_output

if TYPE_CHECKING:
    from langchain_ollama import ChatOllama

    from app.core.settings import Settings

logger = logging.getLogger("uvicorn.error")

P9_REGENERATE_PROMPT = (
    "방금 답변에 개인 수급 확정·탈락·의료 진단·법률 결론·대리 처리 완료 등 금지된 단정 표현이 포함되었습니다. "
    "개별 수급 여부를 계산하거나 단정하지 말고, 일반 기준과 확인처(주소지 주민센터 또는 보건복지상담센터 129, 번호 2회)만 담아 "
    "2~3문장(220자 이내) 구어체로 다시 작성해 주세요."
)
P9_COMPRESS_SYSTEM_PROMPT = (
    "당신은 한국 공공복지 전화 상담 답변의 음성 압축 편집기입니다.\n"
    "- 초안에 없는 새로운 제도명·수치·기관·전화번호·사실을 절대 지어내지 마세요.\n"
    "- 공식 전화번호(2회 반복)를 제외한 모든 숫자(금액·연령·비율·기간·인원·시간·점수 등)는 반드시 최대 2개까지만 남기고, "
    "나머지 숫자는 삭제하거나 '일정 기준', '항목별 차등', '정해진 기간'처럼 숫자 없는 자연스러운 말로 바꾸세요.\n"
    "- 2~3문장, 220자 이내 구어체로 출력하고 마크다운·목록·'어르신,' 직접 호칭을 쓰지 마세요."
)
P9_COMPRESS_NUMBERS_PROMPT = (
    "위 초안에서 공식 전화번호를 제외한 정량 수치가 {qcount}개({tokens}) 감지되었습니다. "
    "질문자가 묻는 핵심 정보(제도명·핵심 자격 또는 핵심 금액·공식 전화번호 2회 반복)는 유지하되, "
    "본문 숫자가 반드시 2개 이하가 되도록 부가 수치를 과감히 제거해 다시 작성하세요."
)

TOPIC_LABELS = {
    "ask.apply": "신청 방법",
    "ask.contact": "문의처",
    "ask.eligibility": "지원 대상",
    "ask.amount": "지원 금액",
}


def _conversation_topic(
    analysis: IntentAnalysisResult, hits: list[dict[str, Any]], answer: str,
) -> ConversationTopic | None:
    names = list(dict.fromkeys(name for hit in hits if (name := " ".join((hit.get("serv_nm") or "").split()))))
    if not names:
        return None

    compact_answer = "".join(answer.split())
    mentioned = [name for name in names if name.replace(" ", "") in compact_answer]
    program = (analysis.slots.service_name or "").replace(" ", "")
    requested = next((name for name in names if program and program in name.replace(" ", "")), "")
    keywords = extract_search_topic_keywords(analysis.cleaned_text)
    purpose = TOPIC_LABELS.get(analysis.intent, "상담")
    if analysis.intent == "ask.explore" and not requested:
        recommendations = mentioned or names
        purpose = "추천"
        subject = "·".join(recommendations[:2])
        if len(subject) + len(purpose) + 1 > 60 and len(recommendations) > 1:
            suffix = f" 외 {len(recommendations) - 1}건"
            subject = recommendations[0][:59 - len(suffix) - len(purpose)] + suffix
    elif requested:
        subject = requested
    elif "수술" in keywords:
        subject = "수술비 지원"
    elif "의료비" in keywords:
        subject = "의료비 지원"
    else:
        subject = (mentioned or names)[0]

    return ConversationTopic(
        title=f"{subject[:59 - len(purpose)].rstrip()} {purpose}",
        summary=f"{subject} {purpose}. 검색 근거: {', '.join(names)}"[:400],
    )


def make_output_node(
    settings: Settings,
    model_factory: Callable[[], ChatOllama],
):
    async def output_node(state: CounselState, runtime: Runtime[TurnContext]) -> dict[str, Any]:
        ctx = runtime.context
        writer = get_stream_writer()
        decision = state["decision"]
        assert decision is not None

        raw_answer = state.get("raw_answer") or ""
        parts = state.get("streamed_parts") or []
        allowed_source_ids = state.get("allowed_source_ids")
        effective_prompt = state.get("effective_system_prompt") or ""
        output_warnings: list[str] = []

        hits = state.get("db_hits") or []
        compact_raw = "".join(raw_answer.split())
        req_program = "".join((decision.analysis.slots.service_name or "").split())
        _GENERIC_NM_TOKENS = frozenset({"지원", "사업", "서비스", "급여", "이용", "제도", "대상", "노인", "사회활동"})
        exact_mentioned_hits: list[dict[str, Any]] = []
        mentioned_hits: list[dict[str, Any]] = []
        other_hits: list[dict[str, Any]] = []
        for hit in hits:
            name = (hit.get("serv_nm") or "").strip()
            compact_name = "".join(name.split())
            org_name = "".join((hit.get("org") or "").split())
            region_tokens = [
                rt for rt in (hit.get("region") or "").split()
                if len(rt) >= 2 and rt.endswith(("구", "군", "시"))
            ]
            tokens = [
                t for t in name.replace("·", " ").replace("(", " ").replace(")", " ").split()
                if len(t) >= 2 and t not in _GENERIC_NM_TOKENS
            ]
            benefit_text = str(hit.get("benefit") or "")
            sub_names = [
                sub.strip()
                for sub in re.findall(r"\(([가-힣]{3,16})\)", benefit_text)
                if sub.strip() not in _GENERIC_NM_TOKENS
            ]
            org_matched = bool(
                (org_name and org_name in compact_raw)
                or any(f"{rt[:-1]}청" in compact_raw or f"{rt}청" in compact_raw for rt in region_tokens)
            )
            exact_matched = bool(
                (compact_name and compact_name in compact_raw)
                or org_matched
            )
            is_mentioned = bool(
                exact_matched
                or (req_program and compact_name and req_program in compact_name)
                or any(tok in compact_raw for tok in tokens)
                or any(sub in compact_raw for sub in sub_names)
                or ("주택연금" in compact_raw and "주택담보노후연금" in compact_name)
                or ("문화누리" in compact_raw and "통합문화이용권" in compact_name)
            )
            if exact_matched:
                exact_mentioned_hits.append(hit)
            (mentioned_hits if is_mentioned else other_hits).append(hit)
        prioritized_hits = exact_mentioned_hits or mentioned_hits
        mentioned_phones: list[str] = []
        all_hit_phones: list[str] = []
        for bucket, is_m in ((prioritized_hits, True), (mentioned_hits, False), (other_hits, False)):
            for hit in bucket:
                for field in ("contact", "apply_guide"):
                    for phone in extract_official_phones(str(hit.get(field) or "")):
                        if phone not in all_hit_phones:
                            all_hit_phones.append(phone)
                        if is_m and phone not in mentioned_phones:
                            mentioned_phones.append(phone)
        preferred_phones = mentioned_phones or all_hit_phones
        allowed_phones = (mentioned_phones or all_hit_phones) or None
        ensure_phone_repeat = bool(
            hits
            or state.get("retrieval_failure")
            or decision.action.startswith("proceed_rag_")
            or extract_official_phones(raw_answer)
        )
        suffix_hints = [
            h for h in (decision.coexisting_local_hint, decision.proactive_resume_hint) if h
        ]
        mandatory_notices = [decision.pii_notice] if decision.pii_notice else []

        max_numbers = MAX_OUTPUT_NUMBERS if decision.route == "answer" else None
        try:
            checked = finalize_assistant_output(
                raw_answer,
                allowed_source_ids=allowed_source_ids,
                preferred_phones=preferred_phones,
                allowed_phones=allowed_phones,
                ensure_phone_repeat=ensure_phone_repeat,
                suffix_hints=suffix_hints,
                mandatory_notices=mandatory_notices,
                max_numbers=max_numbers,
            )
            if checked.needs_regeneration:
                is_num_compress = checked.regeneration_reason == "too_many_numbers"
                regen_instruction = P9_COMPRESS_NUMBERS_PROMPT if is_num_compress else P9_REGENERATE_PROMPT
                logger.info(
                    "P9 교정 재생성 실행 reason=%s request_id=%s warnings=%s",
                    checked.regeneration_reason,
                    ctx.request_id,
                    checked.warnings,
                )
                try:
                    if is_num_compress:
                        num_tokens = extract_quant_number_tokens(checked.text)
                        compress_msg = P9_COMPRESS_NUMBERS_PROMPT.format(
                            qcount=len(num_tokens),
                            tokens=", ".join(num_tokens[:10]),
                        )
                        regen_messages = [
                            SystemMessage(P9_COMPRESS_SYSTEM_PROMPT),
                            HumanMessage(
                                f"고객 질문: {decision.analysis.cleaned_text}\n"
                                f"초안 답변: {checked.text}\n\n{compress_msg}"
                            ),
                        ]
                    else:
                        regen_messages = [
                            SystemMessage(effective_prompt),
                            HumanMessage(
                                f"고객 발화: {decision.analysis.cleaned_text}\n"
                                f"초안 답변: {raw_answer}\n\n{regen_instruction}"
                            ),
                        ]
                    async with asyncio.timeout(settings.llm_timeout_seconds):
                        record_payload(
                            "regeneration_prompt", "sent",
                            messages=[{"role": message.type, "content": message.content} for message in regen_messages],
                        )
                        regen = await model_factory().ainvoke(regen_messages)
                    regen_text = str(getattr(regen, "text", "") or getattr(regen, "content", "")).strip()
                    if regen_text:
                        rechecked = finalize_assistant_output(
                            regen_text,
                            allowed_source_ids=allowed_source_ids,
                            preferred_phones=preferred_phones,
                            allowed_phones=allowed_phones,
                            ensure_phone_repeat=ensure_phone_repeat,
                            suffix_hints=suffix_hints,
                            mandatory_notices=mandatory_notices,
                            max_numbers=max_numbers,
                        )
                        if is_num_compress:
                            if (
                                rechecked.regeneration_reason != "forbidden_claim"
                                and rechecked.text.strip()
                                and count_quant_numbers(rechecked.text) < count_quant_numbers(checked.text)
                            ):
                                checked = rechecked
                                checked.warnings.append("p9_numbers_compressed_once")
                        elif rechecked.regeneration_reason != "forbidden_claim":
                            checked = rechecked
                            checked.warnings.append("p9_regenerated_once")
                except Exception as exc:
                    logger.warning("P9 교정 재생성 실패 → 기존/안전 문구 유지 type=%s", type(exc).__name__)

            final_answer = checked.text
            output_warnings = checked.warnings
            if retrieval_failure := state.get("retrieval_failure"):
                output_warnings.append(retrieval_failure)

            if retrieval_failure:
                writer({"type": "delta", "text": final_answer})
            elif final_answer != raw_answer and final_answer.startswith(raw_answer):
                suffix = final_answer[len(raw_answer):]
                if suffix:
                    writer({"type": "delta", "text": suffix})
        except GuardrailError as exc:
            final_answer = str(exc)
            output_warnings = ["blocked_by_output_guard"]
            prefix = "\n\n" if parts else ""
            writer({"type": "delta", "text": f"{prefix}{final_answer}"})

        if ctx.call_state is not None:
            ctx.call_state.last_assistant_reply = final_answer

        ack_text = state.get("ack_text")
        if decision.turn_trace is not None:
            if allowed_source_ids is not None:
                hits = state.get("db_hits", [])
                decision.turn_trace["policy_ids"] = [hit["serv_id"] for hit in hits]
                decision.turn_trace["policies"] = [
                    {"serv_id": hit["serv_id"], "serv_nm": hit["serv_nm"], "url": hit.get("url")}
                    for hit in hits
                ]
            decision.turn_trace["output_warnings"] = output_warnings
            decision.turn_trace["ack_sent"] = bool(ack_text)
            decision.turn_trace["total_latency_ms"] = ctx.meter.summary()["latency_ms"]
            logger.info("turn_trace_done %s", decision.turn_trace)

        writer({
            "type": "final",
            "answer": final_answer,
            "ack": ack_text,
            "route": decision.route,
            "exit_code": decision.exit_code,
            "decision": decision,
            "conversation_topic": (
                _conversation_topic(decision.analysis, state.get("db_hits", []), final_answer)
                if final_answer.strip() and "blocked_by_output_guard" not in output_warnings else None
            ),
        })
        return {
            "final_answer": final_answer,
            "output_warnings": output_warnings,
        }

    return output_node
