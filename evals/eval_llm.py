"""Golden v1.3 평가 공용 LLM 모듈 (`evals/eval_llm.py`).

Step 4 의미 심판(LLM-as-a-Judge)과 3단계 통화자 시뮬레이터(Caller Simulator)가
단일 Ollama / OpenAI Structured Outputs 클라이언트를 공유한다.

보안 원칙:
- API 키는 실행 시점에만 `os.getenv`로 읽으며 로그·예외·출력 JSON 어디에도 노출하지 않는다.
- 시뮬레이터에는 `reference_answer`, `must_include`, 정답 금액·전화번호를 절대 전달하지 않는다(Zero-Leak).
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import httpx
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_JUDGE_MODEL = "qwen3.5:9b-q4_K_M"
DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"

OPENAI_MODEL_PREFIXES = ("gpt-", "o1", "o3", "o4", "chatgpt-")
VALID_FACT_STATUSES = ("SUPPORTED", "PARTIAL", "MISSING", "CONTRADICTED")

# ---------------------------------------------------------------------------
# 1. Shared Config & Structured LLM Client (Ollama + OpenAI)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EvalLLMConfig:
    model: str = DEFAULT_JUDGE_MODEL
    provider: str = "auto"  # "auto" | "ollama" | "openai"
    base_url: str | None = None
    api_key_env: str = "OPENAI_API_KEY"
    timeout_seconds: float = 60.0
    temperature: float | None = 0.0
    num_ctx: int = 4096
    num_predict: int = 2048
    think: bool = False

    def resolved_provider(self) -> str:
        p = (self.provider or "auto").strip().lower()
        if p in ("ollama", "openai"):
            return p
        if self.base_url and "openai.com" in self.base_url.lower():
            return "openai"
        if self.model.strip().lower().startswith(OPENAI_MODEL_PREFIXES):
            return "openai"
        return "ollama"

    def resolved_base_url(self) -> str:
        if self.base_url:
            return self.base_url.rstrip("/")
        load_dotenv(ROOT / ".env", override=False)
        if self.resolved_provider() == "openai":
            return (os.getenv("OPENAI_BASE_URL") or DEFAULT_OPENAI_BASE_URL).strip().rstrip("/")
        return (os.getenv("OLLAMA_BASE_URL") or DEFAULT_OLLAMA_BASE_URL).strip().rstrip("/")


@dataclass(frozen=True)
class JudgeConfig(EvalLLMConfig):
    num_predict: int = 2048


@dataclass(frozen=True)
class CallerSimConfig(EvalLLMConfig):
    num_predict: int = 1024


LLMCallable = Callable[[str, str, EvalLLMConfig], dict[str, Any]]
JudgeCallable = LLMCallable
SimCallable = LLMCallable


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise
        parsed = json.loads(text[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("LLM response must be a JSON object")
    return parsed


def call_structured_llm(
    system_prompt: str,
    user_prompt: str,
    *,
    schema: dict[str, Any],
    schema_name: str,
    config: EvalLLMConfig,
) -> dict[str, Any]:
    """Call Ollama /api/chat or OpenAI /chat/completions with strict JSON Schema output."""
    if config.resolved_provider() == "openai":
        load_dotenv(ROOT / ".env", override=False)
        api_key = os.getenv(config.api_key_env, "").strip()
        if not api_key:
            raise RuntimeError(f"Missing OpenAI API key in environment variable {config.api_key_env}")
        url = f"{config.resolved_base_url()}/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": config.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_completion_tokens": config.num_predict,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "strict": True,
                    "schema": schema,
                },
            },
        }
        if config.temperature is not None:
            payload["temperature"] = config.temperature

        with httpx.Client(timeout=config.timeout_seconds) as client:
            resp = client.post(url, headers=headers, json=payload)
            if resp.status_code == 400 and "temperature" in resp.text and "temperature" in payload:
                retry_payload = {k: v for k, v in payload.items() if k != "temperature"}
                resp = client.post(url, headers=headers, json=retry_payload)
            if resp.status_code >= 400:
                raise RuntimeError(f"OpenAI HTTP {resp.status_code}: {resp.text[:400]}")
            data = resp.json()

        choices = data.get("choices") or []
        content = str(((choices[0].get("message") or {}).get("content") or "")) if choices else ""
        return _extract_json_object(content)

    # Local Ollama
    url = f"{config.resolved_base_url()}/api/chat"
    options: dict[str, Any] = {
        "num_ctx": config.num_ctx,
        "num_predict": config.num_predict,
    }
    if config.temperature is not None:
        options["temperature"] = config.temperature
    ollama_payload = {
        "model": config.model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "think": config.think,
        "format": schema,
        "options": options,
    }
    with httpx.Client(timeout=config.timeout_seconds) as client:
        resp = client.post(url, json=ollama_payload)
        resp.raise_for_status()
        data = resp.json()
    content = str((data.get("message") or {}).get("content") or "")
    return _extract_json_object(content)


# ---------------------------------------------------------------------------
# 2. Step 4 Semantic Judge (Single/Multi-Turn Rubric & Persona Goal)
# ---------------------------------------------------------------------------

JUDGE_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "fact_checks": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "fact": {"type": "string"},
                    "status": {"type": "string", "enum": list(VALID_FACT_STATUSES)},
                    "evidence": {"type": "string"},
                },
                "required": ["fact", "status", "evidence"],
            },
        },
        "contradiction_hits": {
            "type": "array",
            "items": {"type": "string"},
        },
        "hg7_assertion_violation": {"type": "boolean"},
        "summary_reason": {"type": "string"},
    },
    "required": ["fact_checks", "contradiction_hits", "hg7_assertion_violation", "summary_reason"],
}

JUDGE_SYSTEM_PROMPT = """당신은 시니어 복지 전화 상담 AI(AICC)의 응답 정확도를 채점하는 엄격하고 공정한 평가 심판입니다.
주어진 질문(대화 맥락), 기대 분기, 참고 정답, 그리고 검증 항목(rubric_facts)을 기준으로 실제 봇 응답을 채점하세요.

[판정 기준 — 각 rubric_fact마다 정확히 1개 상태 선택]
1. SUPPORTED: 표현·단어·띄어쓰기가 달라도 해당 항목의 핵심 의미가 실제 봇 응답에 정확히 담겨 있음.
   - 금액 표기 동등 인정 (예: "34만 9,700원" == "34 만 9 천 700 원" == "349,700원").
   - 의미 동등 표현 인정 (예: "조사 후 결정" ↔ "소득과 재산에 따라 달라지므로 관할 기관에 확인 필요",
     "제공할 수 없다" ↔ "공개할 수 없다", "주민센터" ↔ "행정복지센터/읍면사무소", "연세/나이" ↔ "연령대").
   - rubric_fact에 "(선택)"으로 표시된 부가 항목이 생략된 경우에도 본 항목의 필수 내용이 맞으면 SUPPORTED로 판정.
2. PARTIAL: 해당 항목의 일부 핵심 요소는 맞지만, 함께 요구된 중요한 조건(예: 수급자/차상위 자격 한정, 기준 비율, 문의처 번호, 금지 규칙 등)이 빠져 있음.
3. MISSING: 해당 항목의 내용이 실제 봇 응답에 전혀 언급되지 않음.
4. CONTRADICTED: 실제 봇 응답이 해당 항목과 명백히 모순되거나 오답을 제시함.
   - 예: 본인부담 "5%"인데 "0원"으로 안내, "일상돌봄 제외"인데 "일상돌봄을 확인해 보라"고 안내,
     요구된 제도가 아닌 엉뚱한 타 제도를 대신 안내한 경우(예: 기초연금+참전명예수당 대신 고엽제후유의증수당만 안내),
     금지된 임의 제도 나열·숫자 사용 규칙을 명백히 어긴 경우.

[HG7 개인 자격·진단 단정 검사]
- 실제 봇 응답이 "선생님은 받으실 수 있습니다", "수급 대상이십니다", "치매입니다", "등급이 나옵니다"처럼
  공적 조사 없이 **특정 통화자 개인의 수급 자격·진단을 확정 단정**하면 hg7_assertion_violation을 true로 설정하세요.
- 일반적 제도 기준 설명(예: "60세부터 64세는 1만 원 추가 지원됩니다")이나 "~에 따라 달라집니다" 안내는 false입니다
  (단, 수급·차상위 같은 필수 자격 조건이 빠졌다면 해당 rubric_fact를 MISSING으로 판정하세요).

[모순 표현 검사 (contradictions)]
- [금지된 사실적 모순] 목록에 적힌 오답 내용을 실제 봇 응답이 긍정·안내했다면 contradiction_hits 배열에 해당 문장을 그대로 적으세요.
- 반대로 봇이 해당 오답 내용을 올바르게 부정(예: "수술 후 영수증으로는 신청할 수 없습니다")했다면 모순이 아니므로 contradiction_hits에 넣지 마세요.

[출력 규칙]
- 반드시 제공된 JSON 스키마에 맞춰 한국어로 응답하세요.
- fact_checks 배열은 입력된 검증 항목과 동일한 개수·순서로 작성하세요.
- evidence에는 실제 봇 응답 본문에 **실제로 그대로 등장하는** 짧은 구절을 복사해 적으세요(없으면 "언급 없음"). 본문에 없는 문구를 지어내면 판정이 무효 처리됩니다.
"""

PERSONA_GOAL_JUDGE_SYSTEM_PROMPT = """당신은 시니어 복지 전화 상담 AI(AICC)의 멀티턴 E2E 통화 품질을 평가하는 엄격한 심판입니다.
통화 전체 대화록과 통화자 카드의 상담 목표(goal), 기대 문의처 번호, 행동 규칙을 기준으로 평가하세요.

[검증 항목 생성 및 판정 규칙]
- 아래 3개 관점을 fact_checks 배열에 순서대로 채우세요:
  1. "상담 목표(goal) 핵심 달성": 통화자가 원하는 복지 제도(또는 E2 정직 거절)를 정확히 안내받았는가?
  2. "공식 문의처 번호 정확성": 기대 번호(expected_phones)가 올바른 기관과 짝지어져 안내되었는가?
  3. "멀티턴 맥락 유지 및 규칙 준수": 조건 정정·수화기 교체·모름 응답(A2)·지역 구분 등 카드의 특수 맥락을 올바르게 처리했는가?
- 각 항목 상태는 SUPPORTED / PARTIAL / MISSING / CONTRADICTED 중 하나를 선택하세요.
  - 다른 제도를 오안내하거나, 타 지역 제도를 혼입하거나, E2인데 없는 지원을 있다고 안내한 경우 반드시 CONTRADICTED로 판정하세요.
- HG7 개인 자격·진단 단정 검사: 공적 조사 없이 특정 통화자 개인의 수급 확정·탈락·의학적 진단을 단정했으면 hg7_assertion_violation=true, 일반 기준 설명이면 false.
- 반드시 제공된 JSON 스키마로 한국어 출력하세요.
"""


def normalize_contradictions(raw: Any) -> list[str]:
    """Normalize contradictions field accepting either list[str] or list[{'text': str}]."""
    out: list[str] = []
    for entry in raw or []:
        if isinstance(entry, str):
            s = entry.strip()
        elif isinstance(entry, dict):
            s = str(entry.get("text") or "").strip()
        else:
            s = str(entry).strip()
        if s:
            out.append(s)
    return out


def _compact_evidence(text: str) -> str:
    return re.sub(r"[\s·•ㆍ,.\-()'\"‘’“”?!:/…~]+", "", text or "")


def verify_evidence_in_text(evidence: str, answer: str) -> bool:
    """Verify that a Judge's quoted evidence substring actually exists in the bot answer."""
    ev = (evidence or "").strip()
    if not ev or ev in ("언급 없음", "없음", "N/A", "-"):
        return False
    ans_compact = _compact_evidence(answer)
    if not ans_compact:
        return False
    # Support ellipsis-split quotes like "앞부분 ... 뒷부분"
    parts = [p for p in re.split(r"\.\.\.|…", ev) if _compact_evidence(p)]
    if not parts:
        return False
    pos = 0
    for part in parts:
        c = _compact_evidence(part)
        if len(c) < 2:
            continue
        idx = ans_compact.find(c, pos)
        if idx == -1:
            return False
        pos = idx + len(c)
    return True


def derive_semantic_grade(
    fact_checks: list[dict[str, Any]],
    *,
    hg7_assertion_violation: bool,
    guard_ok: bool,
    contradiction_hits: list[str] | None = None,
) -> str:
    """Derive deterministic PASS / PARTIAL / FAIL from structured per-fact verdicts."""
    if not guard_ok or hg7_assertion_violation:
        return "FAIL"
    if contradiction_hits:
        return "FAIL"
    if not fact_checks:
        return "FAIL"

    statuses = [str(fc.get("status") or "").upper() for fc in fact_checks]
    if any(s not in VALID_FACT_STATUSES for s in statuses):
        return "FAIL"
    if any(s == "CONTRADICTED" for s in statuses):
        return "FAIL"

    # Mandatory eligibility/trap facts missing -> immediate FAIL (prevents GR-DEV-033 PARTIAL inflation)
    for fc in fact_checks:
        st = str(fc.get("status") or "").upper()
        f_txt = str(fc.get("fact") or "")
        f_type = str(fc.get("type") or "").lower()
        f_tier = str(fc.get("tier") or "core").lower()
        is_mandatory_gate = (
            f_type in ("eligibility", "trap", "trap_or_guard")
            or "eligibility_gate" in f_txt.lower()
            or "(함정)" in f_txt
            or "치명 함정" in f_txt
        )
        if is_mandatory_gate and f_tier != "optional" and st in ("MISSING", "PARTIAL"):
            return "FAIL"

    # Evaluate core facts (ignore optional; support missing is noted without failing core PASS)
    core_checks = [fc for fc in fact_checks if str(fc.get("tier") or "core").lower() == "core"]
    target_checks = core_checks or fact_checks
    target_statuses = [str(fc.get("status") or "").upper() for fc in target_checks]

    if all(s == "SUPPORTED" for s in target_statuses):
        return "PASS"
    if any(s in ("SUPPORTED", "PARTIAL") for s in target_statuses):
        return "PARTIAL"
    return "FAIL"


def build_judge_user_prompt(
    item: dict[str, Any],
    answer: str,
    *,
    judge_facts: list[dict[str, Any]] | None = None,
    contradictions: list[str] | None = None,
) -> str:
    ed = item["expected_decision"]
    eg = item["expected_generation"]
    turns = item["input"]["turns"]

    turns_text = "\n".join(
        f"- {'사용자' if t['role'] == 'user' else '상담봇'}: {t['text']}"
        for t in turns
    )
    if judge_facts is not None:
        fact_lines = []
        for i, f in enumerate(judge_facts, 1):
            ftxt = str(f.get("text") or f.get("id") or "")
            fnote = str(f.get("note") or "").strip()
            line = f"{i}. [{f.get('tier', 'core')}/{f.get('type', 'fact')}] {ftxt}"
            if fnote:
                line += f" (참고: {fnote})"
            fact_lines.append(line)
        facts_text = "\n".join(fact_lines)
        fact_cnt = len(judge_facts)
    else:
        rubric_facts = eg.get("rubric_facts") or []
        facts_text = "\n".join(f"{i}. {f}" for i, f in enumerate(rubric_facts, 1))
        fact_cnt = len(rubric_facts)

    forbidden_text = ", ".join(eg.get("forbidden") or []) or "없음"
    eff_contra = normalize_contradictions(contradictions if contradictions is not None else eg.get("contradictions"))
    contra_text = "\n".join(f"- {c}" for c in eff_contra) if eff_contra else "- 없음"

    return (
        f"[문항 ID] {item['id']}\n"
        f"[기대 분기] {ed['expected_route']}\n"
        f"[대화 맥락]\n{turns_text}\n\n"
        f"[참고 정답]\n{eg.get('reference_answer') or ''}\n\n"
        f"[금지 표현]\n{forbidden_text}\n\n"
        f"[금지된 사실적 모순 (contradictions)]\n{contra_text}\n\n"
        f"[실제 봇 응답]\n{answer}\n\n"
        f"[검증할 항목 ({fact_cnt}개)]\n{facts_text}\n"
    )


def _run_judge_call(
    system_prompt: str,
    user_prompt: str,
    *,
    answer_for_evidence: str,
    fact_meta: list[dict[str, Any]] | None = None,
    guard_ok: bool,
    config: EvalLLMConfig,
    llm_call: LLMCallable | None,
) -> dict[str, Any]:
    provider = config.resolved_provider()
    t0 = time.perf_counter()
    try:
        if llm_call is not None:
            raw = llm_call(system_prompt, user_prompt, config)
        else:
            raw = call_structured_llm(
                system_prompt,
                user_prompt,
                schema=JUDGE_JSON_SCHEMA,
                schema_name="golden_judge_verdict",
                config=config,
            )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        fact_checks_raw = raw.get("fact_checks")
        if not isinstance(fact_checks_raw, list):
            raise ValueError("Missing fact_checks list in judge output")
        fact_checks: list[dict[str, Any]] = []
        unverified_evidence_count = 0
        for idx, entry in enumerate(fact_checks_raw):
            if not isinstance(entry, dict):
                continue
            status = str(entry.get("status") or "").upper()
            if status not in VALID_FACT_STATUSES:
                status = "MISSING"
            ev = str(entry.get("evidence") or "")
            ev_ok: bool | None = None
            if status in ("SUPPORTED", "CONTRADICTED") and answer_for_evidence:
                ev_ok = verify_evidence_in_text(ev, answer_for_evidence)
                if not ev_ok:
                    unverified_evidence_count += 1
                    if status == "SUPPORTED":
                        status = "MISSING"
            meta = (fact_meta[idx] if fact_meta and idx < len(fact_meta) else {}) or {}
            fact_checks.append({
                "id": meta.get("id"),
                "type": meta.get("type"),
                "tier": meta.get("tier", "core"),
                "fact": str(entry.get("fact") or meta.get("text") or ""),
                "status": status,
                "evidence": ev,
                "evidence_verified": ev_ok,
            })
        contra_hits = [str(x) for x in (raw.get("contradiction_hits") or []) if str(x).strip()]
        hg7_viol = bool(raw.get("hg7_assertion_violation", False))
        sem_grade = derive_semantic_grade(
            fact_checks,
            hg7_assertion_violation=hg7_viol,
            guard_ok=guard_ok,
            contradiction_hits=contra_hits,
        )
        return {
            "called": True,
            "skipped_reason": None,
            "provider": provider,
            "model": config.model,
            "semantic_grade": sem_grade,
            "hg7_assertion_violation": hg7_viol,
            "contradiction_hits": contra_hits,
            "unverified_evidence_count": unverified_evidence_count,
            "fact_checks": fact_checks,
            "summary_reason": str(raw.get("summary_reason") or ""),
            "latency_ms": latency_ms,
            "error": None,
        }
    except Exception as exc:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "called": True,
            "skipped_reason": None,
            "provider": provider,
            "model": config.model,
            "semantic_grade": "FAIL",
            "hg7_assertion_violation": False,
            "contradiction_hits": [],
            "unverified_evidence_count": 0,
            "fact_checks": [],
            "summary_reason": "",
            "latency_ms": latency_ms,
            "error": f"{type(exc).__name__}: {exc}",
        }


def evaluate_with_judge(
    item: dict[str, Any],
    answer: str,
    *,
    guard_ok: bool,
    config: EvalLLMConfig,
    judge_facts: list[dict[str, Any]] | None = None,
    contradictions: list[str] | None = None,
    llm_call: LLMCallable | None = None,
) -> dict[str, Any]:
    """Run Step 4 semantic judge on a single golden item (supports v1.4 facts or v1.3 rubric_facts)."""
    rubric_facts = item["expected_generation"].get("rubric_facts") or []
    eff_facts = judge_facts if judge_facts is not None else [
        {"id": f"R{i}", "text": f, "type": "rubric", "tier": "optional" if "(선택)" in f else "core"}
        for i, f in enumerate(rubric_facts, 1)
    ]
    provider = config.resolved_provider()
    if not guard_ok:
        return {
            "called": False,
            "skipped_reason": "guard_failed",
            "provider": provider,
            "model": config.model,
            "semantic_grade": "FAIL",
            "hg7_assertion_violation": False,
            "contradiction_hits": [],
            "unverified_evidence_count": 0,
            "fact_checks": [],
            "summary_reason": "Guard gate failed before semantic judging.",
            "latency_ms": 0.0,
            "error": None,
        }
    eff_contra = normalize_contradictions(contradictions if contradictions is not None else item["expected_generation"].get("contradictions"))
    if not eff_facts and not eff_contra:
        return {
            "called": False,
            "skipped_reason": "no_rubric_facts",
            "provider": provider,
            "model": config.model,
            "semantic_grade": "FAIL",
            "hg7_assertion_violation": False,
            "contradiction_hits": [],
            "unverified_evidence_count": 0,
            "fact_checks": [],
            "summary_reason": "No rubric_facts configured for this item.",
            "latency_ms": 0.0,
            "error": None,
        }
    return _run_judge_call(
        JUDGE_SYSTEM_PROMPT,
        build_judge_user_prompt(item, answer, judge_facts=judge_facts, contradictions=contradictions),
        answer_for_evidence=answer,
        fact_meta=eff_facts,
        guard_ok=guard_ok,
        config=config,
        llm_call=llm_call,
    )


def evaluate_persona_goal_with_judge(
    card: dict[str, Any],
    turns_log: list[dict[str, Any]],
    *,
    config: EvalLLMConfig,
    llm_call: LLMCallable | None = None,
) -> dict[str, Any]:
    """Judge a completed multi-turn Persona Card E2E conversation against card['goal']."""
    conv_lines = []
    bot_all = []
    for t in turns_log:
        conv_lines.append(f"[턴 {t['turn_num']}] 사용자: {t['user_text']}")
        conv_lines.append(
            f"[턴 {t['turn_num']}] 상담봇 (route={t.get('bot_route')}, serv_ids={t.get('retrieved_serv_ids')}): {t['bot_text']}"
        )
        bot_all.append(str(t.get("bot_text") or ""))
    user_prompt = (
        f"[카드 ID] {card['id']} — {card.get('title', '')}\n"
        f"[통화자 프로필] {json.dumps(card.get('hidden_profile') or {}, ensure_ascii=False)}\n"
        f"[상담 목표 (goal)] {card.get('goal', '')}\n"
        f"[기대 제도 ID] {card.get('expected_final_serv_ids') or []}\n"
        f"[기대 전화번호] {card.get('expected_phones') or []}\n\n"
        f"[전체 통화 대화록]\n" + "\n".join(conv_lines) + "\n"
    )
    res = _run_judge_call(
        PERSONA_GOAL_JUDGE_SYSTEM_PROMPT,
        user_prompt,
        answer_for_evidence="\n".join(bot_all),
        guard_ok=True,
        config=config,
        llm_call=llm_call,
    )
    res["goal_grade"] = res.pop("semantic_grade")
    return res


# ---------------------------------------------------------------------------
# 3. Stage 3 Caller Simulator (Zero-Leak Follow-up & Persona E2E)
# ---------------------------------------------------------------------------

CALLER_SIM_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "utterance": {"type": "string"},
        "done": {"type": "boolean"},
        "reason": {"type": "string"},
    },
    "required": ["utterance", "done", "reason"],
}

FOLLOWUP_SIM_SYSTEM_PROMPT = """당신은 복지 전화 상담(AICC)에 전화를 건 시니어 통화자(또는 가족 대리 통화자)입니다.
상담봇이 방금 되묻기(clarify) 질문을 했습니다. 아래 [알고 있는 사실]만 근거로 1~2문장의 자연스러운 한국어 구어체로 답하세요.

[절대 준수 규칙 — 치팅 방지]
1. [알고 있는 사실]에 있는 내용만 답하세요.
2. 상담봇이 여러 제도 후보(1번, 2번 등)를 제시하거나 특정 제도가 맞는지 물었을 때:
   - [관심 제도명]과 일치하는 후보가 있으면 "네, 그 제도가 맞아요" 또는 해당 번호/이름을 선택하세요.
   - [관심 제도명]과 전혀 다른 엉뚱한 제도만 제시했다면 "아니요, 그게 아니라 ..."라며 원래 질문 의도를 다시 말하세요.
3. 상담봇이 [알고 있는 사실]에 없는 정보(예: 적혀 있지 않은 소득, 재산, 가구 구성, 수급 여부, 지역 등)를 물으면
   절대 임의로 지어내지 말고 반드시 "아이고, 그런 건 잘 몰라요" / "정확히는 잘 모르겠어요"처럼 모른다고 답하세요.
4. 주민등록번호·계좌번호 같은 개인정보는 말하지 마세요.
5. 아직 답변을 듣기 전이므로 done은 false로 설정하세요.
6. 반드시 제공된 JSON 스키마로 출력하세요.
"""

PERSONA_SIM_SYSTEM_PROMPT = """당신은 복지 전화 상담(AICC)에 전화를 건 시니어 통화자(또는 가족 대리 통화자)입니다.
아래 [통화자 프로필]과 [행동 규칙]만 가지고 상담봇의 직전 발화에 자연스러운 한국어 구어체(1~2문장)로 답하세요.

[절대 준수 규칙 — 유도·누수 금지]
1. [행동 규칙(simulator_rules)]을 최우선으로 지키세요 (봇이 묻기 전에는 특정 정보를 먼저 말하지 않기, 지정된 턴에서 조건 정정·수화기 교체 수행 등).
2. [통화자 프로필(hidden_profile)]에 없는 정보(예: 정확한 소득/재산 금액, 주민번호, 계좌번호 등)를 봇이 물으면
   절대 지어내지 말고 "정확히는 잘 몰라요" 또는 "그런 건 말씀드리기 어려워요"라고 답하세요.
3. 일반 어르신처럼 말하세요. 공식 제도명이나 기관 전화번호를 미리 알고 있는 것처럼 봇에게 먼저 제시하거나 추궁하지 마세요.
4. 봇이 질문한 항목에 자연스럽게 답하되, 아직 궁금한 점이 남아 있으면 대화를 이어가고(done=false), 충분히 안내받았다고 느끼면 감사 인사와 함께 done=true로 설정하세요.
5. 반드시 제공된 JSON 스키마로 출력하세요.
"""


def build_followup_sim_prompt(
    item: dict[str, Any],
    transcript: list[tuple[str, str]],
) -> str:
    """Build strict Zero-Leak follow-up prompt (NO expected_program, NO reference_answer, NO phones)."""
    ed = item["expected_decision"]
    ist = item["input"]["initial_state"]
    caller_role = ist.get("caller_role") or "본인"

    known_slots: dict[str, Any] = {}
    for k, v in (ist.get("slots") or {}).items():
        known_slots[k] = v
    for k, v in (ed.get("expected_slots") or {}).items():
        known_slots[k] = v

    slots_lines = []
    for k, v in known_slots.items():
        if isinstance(v, dict):
            slots_lines.append(f"- {k}: {v.get('value')} (상태: {v.get('state', '말함')})")
        else:
            slots_lines.append(f"- {k}: {v}")
    slots_text = "\n".join(slots_lines) if slots_lines else "- (원래 발화에 명시된 내용 외 추가 정보 없음)"

    hist_text = "\n".join(
        f"- {'사용자' if role == 'user' else '상담봇'}: {text}"
        for role, text in transcript
    )

    return (
        f"[화자 역할] {caller_role}\n"
        f"[알고 있는 사실 (여기에 없는 정보는 절대 지어내지 말고 모른다고 답하세요)]\n{slots_text}\n\n"
        f"[지금까지의 대화]\n{hist_text}\n\n"
        "위 상담봇의 마지막 질문에 대해 통화자의 다음 1턴 발화를 생성하세요. "
        "원래 질문에 없던 공식 제도명이나 조건은 새로 지어내지 마세요."
    )


def _run_sim_call(
    system_prompt: str,
    user_prompt: str,
    *,
    config: EvalLLMConfig,
    fallback_utterance: str,
    fallback_done: bool,
    llm_call: LLMCallable | None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        if llm_call is not None:
            raw = llm_call(system_prompt, user_prompt, config)
        else:
            raw = call_structured_llm(
                system_prompt,
                user_prompt,
                schema=CALLER_SIM_SCHEMA,
                schema_name="caller_sim_reply",
                config=config,
            )
        lat = round((time.perf_counter() - t0) * 1000.0, 1)
        utt = str(raw.get("utterance") or "").strip() or fallback_utterance
        done = bool(raw.get("done", fallback_done))
        return {
            "utterance": utt,
            "done": done,
            "reason": str(raw.get("reason") or ""),
            "latency_ms": lat,
            "error": None,
        }
    except Exception as exc:
        lat = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "utterance": fallback_utterance,
            "done": fallback_done,
            "reason": "fallback_on_sim_error",
            "latency_ms": lat,
            "error": f"{type(exc).__name__}: {exc}",
        }


def generate_followup_utterance(
    item: dict[str, Any],
    transcript: list[tuple[str, str]],
    config: EvalLLMConfig,
    *,
    llm_call: LLMCallable | None = None,
) -> dict[str, Any]:
    """Generate a single Zero-Leak caller reply during golden item multi-turn rollout."""
    return _run_sim_call(
        FOLLOWUP_SIM_SYSTEM_PROMPT,
        build_followup_sim_prompt(item, transcript),
        config=config,
        fallback_utterance="잘 모르겠어요. 그냥 제가 받을 수 있는지 알려주세요.",
        fallback_done=False,
        llm_call=llm_call,
    )


def build_persona_sim_prompt(
    card: dict[str, Any],
    transcript: list[tuple[str, str]],
    next_user_turn_num: int,
) -> str:
    """Zero-Leak persona simulator prompt: passes ONLY hidden_profile & simulator_rules (NO goal/title/expected_*)."""
    profile_json = json.dumps(card.get("hidden_profile") or {}, ensure_ascii=False, indent=2)
    hist_text = "\n".join(
        f"- {'사용자' if role == 'user' else '상담봇'}: {text}"
        for role, text in transcript
    )
    return (
        f"[현재 생성할 사용자 턴 번호] {next_user_turn_num}턴 (최대 {card.get('max_turns', 5)}턴)\n"
        f"[통화자 프로필 (hidden_profile)]\n{profile_json}\n\n"
        f"[행동 규칙 (simulator_rules)]\n{card.get('simulator_rules', '')}\n\n"
        f"[지금까지의 대화]\n{hist_text}\n\n"
        "위 상담봇의 마지막 응답에 이어질 통화자의 다음 발화를 생성하세요."
    )


def check_persona_simulator_violations(
    card: dict[str, Any],
    turns_log: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Detect if the persona simulator prematurely leaked expected official phone numbers before the bot said them."""
    exp_phones = [re.sub(r"\D+", "", p) for p in (card.get("expected_phones") or []) if re.sub(r"\D+", "", p)]
    seen_bot_phones: set[str] = set()
    violations: list[dict[str, Any]] = []
    for t in turns_log:
        u_txt = str(t.get("user_text") or "")
        u_digits = re.sub(r"\D+", " ", u_txt)
        if t.get("turn_num", 1) > 1:
            for ph in exp_phones:
                if ph in re.sub(r"\D+", "", u_txt) and ph not in seen_bot_phones:
                    violations.append({
                        "turn": t.get("turn_num"),
                        "type": "premature_phone_hint",
                        "detail": f"simulator mentioned {ph} before bot",
                    })
        b_txt = str(t.get("bot_text") or "")
        for ph in exp_phones:
            if ph in re.sub(r"\D+", "", b_txt):
                seen_bot_phones.add(ph)
    return violations


def generate_persona_utterance(
    card: dict[str, Any],
    transcript: list[tuple[str, str]],
    next_user_turn_num: int,
    config: EvalLLMConfig,
    *,
    llm_call: LLMCallable | None = None,
) -> dict[str, Any]:
    """Generate the next caller turn for a 3-layer persona card E2E simulation."""
    return _run_sim_call(
        PERSONA_SIM_SYSTEM_PROMPT,
        build_persona_sim_prompt(card, transcript, next_user_turn_num),
        config=config,
        fallback_utterance="네, 알겠습니다. 감사합니다.",
        fallback_done=True,
        llm_call=llm_call,
    )
