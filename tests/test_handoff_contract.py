"""Step 6 검증 테스트: 최소 이관 API 계약, CallState·HandoffRecord DB 영속화, 운영자 전용 엔드포인트."""

from __future__ import annotations

import asyncio
import json
import unittest
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch
from uuid import UUID, uuid4

from fastapi import FastAPI
from fastapi.testclient import TestClient
from langgraph.checkpoint.serde.encrypted import EncryptedSerializer
from pydantic import ValidationError

from app.agent import AgentService
from app.api.call import router as call_router
from app.api.messages import router as message_router
from app.api.operator import router as operator_router
from app.api.static_chat import router as static_chat_router
from app.core.settings import Settings
from app.db.message_checkpoints import MessageCheckpoints
from app.schemas.agent import AskResponse, HandoffStatus, Validation
from app.schemas.call_state import CallState
from app.schemas.handoff import HandoffRecord
from app.schemas.intent import IntentAnalysisResult, WelfareSlots
from app.schemas.messages import MessageResponse, MessageRole, MessageStatus
from app.services.chat import sse_event
from app.services.errors import ServiceError
from app.services.intent_service import IntentService, P4ResponseError
from app.services.messages import MessageService
from app.services.pipeline_router import decide_route


def _test_settings(*, operator_api_key: str = "op-secret-test-key-32bytes-0000") -> Settings:
    return Settings(
        database_url="postgresql+psycopg://user:pass@127.0.0.1:5432/welfare",
        langgraph_aes_key="0123456789abcdef",
        operator_api_key=operator_api_key,
    )


class _EncryptedMemorySaver:
    """PostgresSaver의 EncryptedSerializer·최신 checkpoint 조회 계약을 메모리에서 재현."""

    def __init__(self, key: bytes) -> None:
        self.serde = EncryptedSerializer.from_pycryptodome_aes(key=key)
        self.rows: dict[tuple[str, str], list[tuple[str, dict[str, tuple[str, bytes]]]]] = {}

    def put(self, config, checkpoint, metadata, new_versions):
        cfg = config["configurable"]
        key = (cfg["thread_id"], cfg["checkpoint_ns"])
        blobs = {
            ch: self.serde.dumps_typed(val)
            for ch, val in checkpoint["channel_values"].items()
        }
        self.rows.setdefault(key, []).append((checkpoint["id"], blobs))
        return config

    def get(self, config):
        cfg = config["configurable"]
        key = (cfg["thread_id"], cfg["checkpoint_ns"])
        items = self.rows.get(key)
        if not items:
            return None
        # PostgresSaver.get_tuple은 checkpoint_id DESC LIMIT 1을 반환
        cid, blobs = sorted(items, key=lambda x: x[0])[-1]
        return {
            "id": cid,
            "channel_values": {ch: self.serde.loads_typed(blob) for ch, blob in blobs.items()},
        }


class _InMemoryMessageRepo:
    """MessageRepository의 트랜잭션·CallState·HandoffRecord 저장 계약을 재현하는 테스트 더블."""

    def __init__(self) -> None:
        self.messages: dict[UUID, list[MessageResponse]] = {}
        self.call_states: dict[UUID, dict] = {}
        self.handoffs: dict[UUID, dict] = {}
        self.seq: dict[UUID, int] = {}

    def start(self, conversation_id: UUID, token_hash: str, content: str | None, regenerate_id: UUID | None):
        seq = self.seq.get(conversation_id, 0) + 1
        user = MessageResponse(
            id=uuid4(), role=MessageRole.USER, content=content, sequence_no=seq, status=MessageStatus.COMPLETED,
        )
        assistant = MessageResponse(
            id=uuid4(), role=MessageRole.ASSISTANT, content=None, sequence_no=seq + 1, status=MessageStatus.PENDING,
        )
        self.seq[conversation_id] = seq + 1
        self.messages.setdefault(conversation_id, []).extend([user, assistant])
        return user, assistant

    def history(self, conversation_id: UUID, before: int) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        for msg in self.messages.get(conversation_id, []):
            if msg.sequence_no < before and msg.status == MessageStatus.COMPLETED and msg.content:
                out.append(("user" if msg.role == MessageRole.USER else "assistant", msg.content))
        return out

    def get(self, conversation_id: UUID, message_id: UUID) -> MessageResponse | None:
        for msg in self.messages.get(conversation_id, []):
            if msg.id == message_id:
                return msg
        return None

    def list(self, conversation_id: UUID) -> list[MessageResponse]:
        return list(self.messages.get(conversation_id, []))

    def load_call_state(self, conversation_id: UUID) -> CallState | None:
        raw = self.call_states.get(conversation_id)
        return CallState.from_metadata(raw) if raw is not None else None

    def load_handoff(self, conversation_id: UUID) -> HandoffRecord | None:
        raw = self.handoffs.get(conversation_id)
        return HandoffRecord.model_validate(raw) if raw is not None else None

    def transition(
        self,
        conversation_id: UUID,
        message_id: UUID,
        status: MessageStatus,
        content: str | None = None,
        *,
        conversation_topic=None,
        call_state: CallState | None = None,
        handoff_record: HandoffRecord | None = None,
    ) -> MessageResponse | None:
        items = self.messages.get(conversation_id, [])
        for idx, msg in enumerate(items):
            if msg.id == message_id:
                updated = msg.model_copy(update={"status": status, "content": content if content is not None else msg.content})
                items[idx] = updated
                if status == MessageStatus.COMPLETED:
                    if call_state is not None:
                        self.call_states[conversation_id] = call_state.to_metadata()
                    if handoff_record is not None:
                        self.handoffs[conversation_id] = handoff_record.model_dump(mode="json")
                return updated
        return None


def _parse_sse(raw_events: list[str]) -> list[tuple[str, dict]]:
    parsed: list[tuple[str, dict]] = []
    for raw in raw_events:
        if not raw.startswith("event: "):
            continue
        head, _, body = raw.partition("\ndata: ")
        parsed.append((head.removeprefix("event: ").strip(), json.loads(body)))
    return parsed


class HandoffContractTests(unittest.IsolatedAsyncioTestCase):
    def test_handoff_status_forbids_summary_and_extra_fields(self):
        status = HandoffStatus(
            route="handoff_t1",
            exit_code="E5",
            escalate_to_human=True,
            escalation_tier="tier1",
            escalation_rule="R1",
            crisis_suspect_flag=False,
            p4_error=False,
        )
        resp = AskResponse(
            request_id="req-1",
            status="completed",
            answer="긴급 안내입니다.",
            validation=Validation(citations_match_context=True, required_tools_observed=True),
            latency_ms=12.5,
            handoff=status,
        )
        dumped = resp.model_dump(mode="json")
        self.assertNotIn("handoff_summary", dumped)
        self.assertNotIn("handoff_summary", dumped["handoff"])
        with self.assertRaises(ValidationError):
            HandoffStatus(route="handoff_t1", handoff_summary="leaked")  # type: ignore[call-arg]
        with self.assertRaises(ValidationError):
            AskResponse(
                request_id="req-1",
                status="completed",
                answer="답변",
                validation=Validation(citations_match_context=True, required_tools_observed=True),
                latency_ms=1.0,
                handoff_summary="leaked",  # type: ignore[call-arg]
            )

    def test_pipeline_router_populates_handoff_summary_on_locked_and_stall_paths(self):
        policy = IntentService(_test_settings()).policy
        locked_state = CallState(
            call_id="conv-lock",
            turn_id=2,
            tier1_locked=True,
            tier1_reason="R1",
            tier1_secondary_rules=["R2"],
        )
        analysis = IntentAnalysisResult(
            cleaned_text="그냥 물어봤어요",
            intent="ask.explore",
            sentiment="neutral",
            slots=WelfareSlots(),
        )
        d_locked = decide_route(analysis, policy=policy, call_state=locked_state)
        self.assertTrue(d_locked.escalate_to_human)
        self.assertEqual(d_locked.route, "handoff_t1")
        self.assertIsNotNone(d_locked.handoff_summary)
        self.assertIn("동반위기=R2", d_locked.handoff_summary or "")

        stall_state = CallState(call_id="conv-stall", turn_id=4, last_topic_key="기초연금", same_topic_turns=3)
        stall_analysis = IntentAnalysisResult(
            cleaned_text="기초연금 알려주세요",
            intent="ask.amount",
            sentiment="neutral",
            slots=WelfareSlots(service_name="기초연금"),
            needs_followup=True,
            missing_slots=["household_type"],
            followup_question="혼자 사시나요?",
        )
        d_stall = decide_route(stall_analysis, policy=policy, call_state=stall_state)
        self.assertTrue(d_stall.escalate_to_human)
        self.assertEqual(d_stall.route, "handoff_t3")
        self.assertEqual(d_stall.escalation_rule, "R9")
        self.assertIsNotNone(d_stall.handoff_summary)
        self.assertIn("tier3(R9)", d_stall.handoff_summary or "")

    def test_encrypted_checkpoints_round_trip_and_ciphertext_isolation(self):
        cid = uuid4()
        key = "0123456789abcdef"
        cp = MessageCheckpoints(key)
        saver = _EncryptedMemorySaver(key.encode())

        st1 = CallState(
            call_id=str(cid),
            turn_id=1,
            tier1_locked=True,
            tier1_reason="R1",
            tier1_secondary_rules=["R2"],
            p4_error_count=1,
            slots=WelfareSlots(region_sido="서울특별시", age=74),
        )
        cp.save_call_state(saver, cid, st1.to_metadata())

        # 원문 민감 문자열이 암호화 블롭에 평문으로 노출되지 않는지 확인
        raw_blob = saver.rows[(f"call_state:{cid}", "current")][-1][1]["call_state"][1]
        self.assertNotIn("서울특별시".encode("utf-8"), raw_blob)

        # 2회차 덮어쓰기 후 최신 상태만 복원되는지 확인
        st2 = st1.model_copy(update={"turn_id": 2, "p4_error_count": 2})
        cp.save_call_state(saver, cid, st2.to_metadata())
        loaded_meta = cp.load_call_state(saver, cid)
        loaded_state = CallState.from_metadata(loaded_meta)
        self.assertEqual(loaded_state.turn_id, 2)
        self.assertEqual(loaded_state.p4_error_count, 2)
        self.assertTrue(loaded_state.tier1_locked)
        self.assertEqual(loaded_state.tier1_secondary_rules, ["R2"])
        self.assertEqual(loaded_state.slots.region_sido, "서울특별시")

        # HandoffRecord 암호화 저장·복원 확인
        rec = HandoffRecord(
            conversation_id=cid,
            message_id=uuid4(),
            recorded_at="2026-12-31T00:00:00+00:00",  # type: ignore[arg-type]
            route="handoff_t1",
            exit_code="E5",
            escalate_to_human=True,
            escalation_tier="tier1",
            escalation_rule="R1",
            secondary_crisis_rules=["R2"],
            crisis_suspect_flag=False,
            p4_error=False,
            handoff_summary="1. 요약줄1\n2. 아들이 때려서 죽고 싶어요\n3. 없음\n4. Tier1잠금=True",
        )
        cp.save_handoff(saver, cid, rec.model_dump(mode="json"))
        handoff_blob = saver.rows[(f"handoff:{cid}", "latest")][-1][1]["handoff"][1]
        self.assertNotIn("아들이 때려서".encode("utf-8"), handoff_blob)
        loaded_rec = HandoffRecord.model_validate(cp.load_handoff(saver, cid))
        self.assertEqual(loaded_rec.handoff_summary, rec.handoff_summary)
        self.assertEqual(loaded_rec.secondary_crisis_rules, ["R2"])

        # 복호화 실패 시 안전한 ServiceError 변환 확인
        bad_saver = Mock()
        bad_saver.get.side_effect = ValueError("decryption failed")
        with self.assertRaises(ServiceError) as ctx:
            cp.load_call_state(bad_saver, cid)
        self.assertEqual(ctx.exception.reason, "message_checkpoint_decryption_failed")

    async def test_agent_and_message_service_persist_call_state_and_isolate_handoff_summary(self):
        settings = _test_settings()
        agent = AgentService(settings, repo=None, rag_service=None, model_factory=lambda: None)
        repo = _InMemoryMessageRepo()
        msg_svc = MessageService(repo, agent)  # type: ignore[arg-type]
        cid = uuid4()

        # 1턴: 복합 위기(R1+R2) → P3 즉시 잠금, LLM 미호출
        gen1 = await msg_svc.generate(cid, "tok", content="아들이 매일 때려서 이제 죽고 싶어요")
        self.assertEqual(gen1.assistant_message.status, MessageStatus.COMPLETED)
        self.assertIsNotNone(gen1.handoff)
        assert gen1.handoff is not None
        self.assertEqual(gen1.handoff.route, "handoff_t1")
        self.assertEqual(gen1.handoff.exit_code, "E5")
        self.assertTrue(gen1.handoff.escalate_to_human)
        self.assertEqual(gen1.handoff.escalation_tier, "tier1")
        self.assertEqual(gen1.handoff.escalation_rule, "R1")
        self.assertNotIn("handoff_summary", json.dumps(gen1.model_dump(mode="json"), ensure_ascii=False))

        # 운영자 전용 저장소에는 4줄 요약 + 동반위기(R2)가 영속화됨
        rec1 = msg_svc.get_handoff(cid)
        self.assertIsNotNone(rec1)
        assert rec1 is not None
        self.assertEqual(rec1.escalation_rule, "R1")
        self.assertEqual(rec1.secondary_crisis_rules, ["R2"])
        self.assertIn("동반위기=R2", rec1.handoff_summary)
        self.assertIn("109", gen1.assistant_message.content or "")
        self.assertIn("1577-1389", gen1.assistant_message.content or "")

        # 서버 재시작·500건 캐시 축출 시뮬레이션: 메모리 캐시를 완전히 비움
        msg_svc._call_states.clear()

        # 2턴: 일반 복지 질문을 보내도 DB에서 복원된 tier1_locked=True + tier1_secondary_rules=['R2']가 유지됨
        gen2 = await msg_svc.generate(cid, "tok", content="기초연금 얼마 받나요?")
        self.assertIsNotNone(gen2.handoff)
        assert gen2.handoff is not None
        self.assertEqual(gen2.handoff.route, "handoff_t1")
        self.assertEqual(gen2.handoff.exit_code, "E5")
        self.assertTrue(gen2.handoff.escalate_to_human)
        self.assertIn("109", gen2.assistant_message.content or "")
        self.assertIn("1577-1389", gen2.assistant_message.content or "")
        rec2 = msg_svc.get_handoff(cid)
        self.assertIsNotNone(rec2)
        assert rec2 is not None
        self.assertEqual(rec2.message_id, gen2.assistant_message.id)
        self.assertIn("턴=2", rec2.handoff_summary)

    async def test_failed_turn_evicts_dirty_memory_state_and_reloads_db(self):
        settings = _test_settings()
        agent = AgentService(settings, repo=None, rag_service=None, model_factory=lambda: None)
        repo = _InMemoryMessageRepo()
        msg_svc = MessageService(repo, agent)  # type: ignore[arg-type]
        cid = uuid4()

        # 정상 1턴(P3 명확 위기 R1, LLM 미호출)으로 DB 기준선 저장
        await msg_svc.generate(cid, "tok", content="죽고 싶어요")
        self.assertIn(cid, msg_svc._call_states)
        saved_turn = repo.load_call_state(cid).turn_id  # type: ignore[union-attr]
        self.assertEqual(saved_turn, 1)

        # 2턴 실행 중 예외 발생 시 캐시에서 제거되어 다음 턴이 DB 기준선에서 재복원
        async def boom(*args, **kwargs):
            kwargs["call_state"].turn_id = 999
            raise RuntimeError("boom")
            yield ""  # pragma: no cover

        with patch.object(agent, "ask", side_effect=boom):
            with self.assertRaises(ServiceError):
                await msg_svc.generate(cid, "tok", content="아무 말")
        self.assertNotIn(cid, msg_svc._call_states)
        self.assertEqual(repo.load_call_state(cid).turn_id, 1)  # type: ignore[union-attr]

    def test_caller_and_operator_http_and_websocket_contracts(self):
        settings = _test_settings(operator_api_key="super-operator-secret-key")
        agent = AgentService(settings, repo=None, rag_service=None, model_factory=lambda: None)
        repo = _InMemoryMessageRepo()
        msg_svc = MessageService(repo, agent)  # type: ignore[arg-type]
        cid = uuid4()

        app = FastAPI()
        app.include_router(message_router)
        app.include_router(static_chat_router)
        app.include_router(call_router)
        app.include_router(operator_router)

        runtime = SimpleNamespace(
            settings=settings,
            sessions=SimpleNamespace(get_active_token=lambda cookies: "caller-session-token"),
            conversations=SimpleNamespace(
                get=lambda token, conv_id: SimpleNamespace(id=UUID(conv_id), ended_at=None)
            ),
            messages=msg_svc,
        )
        app.state.get_runtime = lambda: runtime
        app.state.prompt_dir = "test"

        @asynccontextmanager
        async def fake_tts_stream(text, request, streaming):
            async def frames():
                yield bytes(480)
            yield 24000, frames()

        app.state.speech_worker = SimpleNamespace(stream=fake_tts_stream)

        with TestClient(app) as client:
            # 1) 이관 전 운영자 조회 → 404
            r_404 = client.get(
                f"/api/v1/operator/conversations/{cid}/handoff",
                headers={"X-Operator-Key": "super-operator-secret-key"},
            )
            self.assertEqual(r_404.status_code, 404)

            # 2) REST /api/v1/conversations/{id}/messages (P4 장애 + T3 후보 → handoff_t3 + p4_error=True)
            with patch.object(
                agent.intent_service, "aanalyze", new=AsyncMock(side_effect=P4ResponseError("timeout"))
            ):
                r_msg = client.post(
                    f"/api/v1/conversations/{cid}/messages",
                    json={"content": "상담원 바로 연결해 주세요"},
                )
            self.assertEqual(r_msg.status_code, 200)
            body = r_msg.json()
            self.assertEqual(body["handoff"]["route"], "handoff_t3")
            self.assertEqual(body["handoff"]["exit_code"], "E4")
            self.assertTrue(body["handoff"]["escalate_to_human"])
            self.assertTrue(body["handoff"]["p4_error"])
            self.assertNotIn("handoff_summary", r_msg.text)
            op_p4 = client.get(
                f"/api/v1/operator/conversations/{cid}/handoff",
                headers={"X-Operator-Key": "super-operator-secret-key"},
            )
            self.assertEqual(op_p4.status_code, 200)
            self.assertTrue(op_p4.json()["p4_error"])
            self.assertTrue(op_p4.json()["crisis_suspect_flag"])
            self.assertIn("위기 판정 미완료", op_p4.json()["handoff_summary"])

            # 3) SSE Accept: text/event-stream (Tier 1 위기)
            r_sse = client.post(
                f"/api/v1/conversations/{cid}/messages",
                headers={"Accept": "text/event-stream"},
                json={"content": "죽고 싶어요"},
            )
            self.assertEqual(r_sse.status_code, 200)
            events = _parse_sse(r_sse.text.split("\n\n"))
            done_payload = [p for name, p in events if name == "done"][-1]
            self.assertEqual(done_payload["handoff"]["route"], "handoff_t1")
            self.assertEqual(done_payload["handoff"]["exit_code"], "E5")
            self.assertEqual(done_payload["handoff"]["escalation_rule"], "R1")
            self.assertNotIn("handoff_summary", r_sse.text)

            # 4) 정적 /chat NDJSON
            r_chat = client.post(
                "/chat",
                headers={"X-Thread-ID": str(cid)},
                json={"message": "아무 말이나 해요"},
            )
            self.assertEqual(r_chat.status_code, 200)
            ndjson_lines = [json.loads(line) for line in r_chat.text.splitlines() if line.strip()]
            done_part = [p for p in ndjson_lines if p.get("done")][-1]
            self.assertTrue(done_part["handoff"]["escalate_to_human"])
            self.assertEqual(done_part["handoff"]["route"], "handoff_t1")
            self.assertNotIn("handoff_summary", r_chat.text)

            # 5) 음성 WebSocket /call/stream → done과 finished 모두 최소 handoff 포함, summary 미노출
            with client.websocket_connect("/call/stream", headers={"origin": "http://testserver"}) as ws:
                ws.send_json({"thread_id": str(cid), "message": "안녕하세요"})
                ws_json_events = []
                while True:
                    msg = ws.receive()
                    if msg["type"] == "websocket.close":
                        break
                    if msg.get("text"):
                        data = json.loads(msg["text"])
                        ws_json_events.append(data)
                        if data.get("finished"):
                            break
                done_ws = [e for e in ws_json_events if e.get("done")][-1]
                fin_ws = [e for e in ws_json_events if e.get("finished")][-1]
                self.assertEqual(done_ws["handoff"]["route"], "handoff_t1")
                self.assertTrue(fin_ws["handoff"]["escalate_to_human"])
                self.assertNotIn("handoff_summary", json.dumps(ws_json_events, ensure_ascii=False))

            # 6) 운영자 엔드포인트 인증 분리 검증
            # 키 누락/오류 → 401
            self.assertEqual(client.get(f"/api/v1/operator/conversations/{cid}/handoff").status_code, 401)
            self.assertEqual(
                client.get(
                    f"/api/v1/operator/conversations/{cid}/handoff",
                    headers={"X-Operator-Key": "wrong-key"},
                ).status_code,
                401,
            )
            # X-Operator-Key 정상 → 200 + 4줄 요약 + no-store
            r_op = client.get(
                f"/api/v1/operator/conversations/{cid}/handoff",
                headers={"X-Operator-Key": "super-operator-secret-key"},
            )
            self.assertEqual(r_op.status_code, 200)
            self.assertEqual(r_op.headers.get("cache-control"), "no-store")
            op_data = r_op.json()
            self.assertEqual(op_data["route"], "handoff_t1")
            self.assertEqual(op_data["escalation_rule"], "R1")
            self.assertIn("1. [통화", op_data["handoff_summary"])
            self.assertIn("Tier1잠금=True", op_data["handoff_summary"])

            # Authorization: Bearer 정상 → 200
            r_bearer = client.get(
                f"/api/v1/operator/conversations/{cid}/handoff",
                headers={"Authorization": "Bearer super-operator-secret-key"},
            )
            self.assertEqual(r_bearer.status_code, 200)

            # OPERATOR_API_KEY 미설정 시 fail-closed 503
            runtime.settings = _test_settings(operator_api_key="")
            r_503 = client.get(
                f"/api/v1/operator/conversations/{cid}/handoff",
                headers={"X-Operator-Key": "super-operator-secret-key"},
            )
            self.assertEqual(r_503.status_code, 503)


if __name__ == "__main__":
    unittest.main()
