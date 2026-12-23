import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from app.rag.tools.bm25 import LocalIndex, prepare_index, save_snapshot
from app.rag.tools.tokenizer import tokenize


class KiwiIndexTest(unittest.TestCase):
    def test_reload_and_scope_before_limit(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp) / "index"
            rows = [
                (1, "central", "", "", "청년", "월세를 지원합니다"),
                (2, "regional", "서울", "강남구", "월세", "월세 월세 월세"),
                (3, "regional", "서울", "", "월세", "월세 지원"),
                (4, "regional", "부산", "", "월세", "월세 월세"),
            ]
            source = [(kind, str(i), title, sido, district, body, {}) for i, kind, sido, district, title, body in rows]
            save_snapshot(directory, prepare_index(source), [row[:4] for row in rows])
            index = LocalIndex(directory)
            terms = tokenize("월세가")
            self.assertIn("월세", terms)
            scope = dict(regional=True, sido="서울", sigungu="강서구", limit=2)
            self.assertEqual(set(index.search(terms, **scope)), {1, 3})
            scope.update(regional=False, limit=1)
            self.assertEqual(list(index.search(terms, **scope)), [1])
            self.assertFalse(index.search(["absent"], **scope))
            self.assertFalse(index.search([], **scope))

    def test_hybrid_combines_bm25_and_vector_ranks(self):
        from types import SimpleNamespace
        from unittest.mock import MagicMock, patch

        from app.rag.tools.hybrid import HybridWelfareSearch
        from app.schemas.intent import WelfareSlots

        db = MagicMock()
        conn = db.read.return_value.__enter__.return_value
        conn.scalar.side_effect = [True, True, "generation", 2]
        settings = SimpleNamespace(rag_search_mode="hybrid", embedding_model="test", reranker_model="")
        search = HybridWelfareSearch(db, settings)

        def row(i):
            return SimpleNamespace(id=i, payload={"serv_id": str(i), "serv_nm": str(i)},
                                   body="text", distance=0.1)

        keyword = MagicMock()
        keyword.all.return_value = [row(2), row(1)]
        vector = MagicMock()
        vector.all.return_value = [row(2), row(3)]
        conn.execute.side_effect = [keyword, None, None, vector]
        with patch("app.rag.tools.bm25.load_index") as load, patch.object(
            search, "_embed_query", return_value=[0.1, 0.2]
        ):
            load.return_value.search.return_value = {1: 1.0, 2: 0.5}
            result = search.search(WelfareSlots(), query="housing", limit=3)
        self.assertEqual([item["serv_id"] for item in result], ["2", "1", "3"])
        self.assertEqual(result[0]["retrieval"], "hybrid")

    def test_hybrid_province_wide_and_partial_match_rerank(self):
        from types import SimpleNamespace
        from unittest.mock import MagicMock, patch

        from app.rag.tools.hybrid import HybridWelfareSearch
        from app.schemas.intent import WelfareSlots

        db = MagicMock()
        conn = db.read.return_value.__enter__.return_value
        conn.scalar.side_effect = [True, True, "generation", None]
        settings = SimpleNamespace(
            rag_search_mode="bm25",
            embedding_model="",
            reranker_model="fake-reranker",
            rerank_batch_size=2,
            rerank_max_length=512,
        )
        search = HybridWelfareSearch(db, settings)

        rows = [
            SimpleNamespace(id=1, payload={"serv_id": "W1", "serv_nm": "노인장기요양보험 복지용구 급여", "source": "중앙부처", "region": "전국"}, body="복지용구"),
            SimpleNamespace(id=2, payload={"serv_id": "W2", "serv_nm": "시설급여", "source": "중앙부처", "region": "전국"}, body="요양원 시설급여"),
            SimpleNamespace(id=3, payload={"serv_id": "W3", "serv_nm": "광주광역시 치매치료관리비 지원", "source": "지자체", "region": "전남광주통합특별시"}, body="광주 치매"),
        ]
        bm25_res = MagicMock()
        bm25_res.all.return_value = rows
        conn.execute.return_value = bm25_res

        with (
            patch("app.rag.tools.bm25.load_index") as load,
            patch.object(search, "_rerank", return_value=[0.5, 4.2]),
        ):
            load.return_value.search.return_value = {1: 1.0, 2: 0.9, 3: 0.8}
            result = search.search(
                WelfareSlots(region_sido="전라남도", service_name="노인장기요양보험"),
                query="시설급여 노인장기요양보험",
                limit=3,
            )
        # 1) 전라남도 시·도만 있어도 regional=True로 BM25 호출되며, 광주광역시 접두 문서는 교차 오염 차단
        call_kwargs = load.return_value.search.call_args.kwargs
        self.assertTrue(call_kwargs["regional"])
        self.assertEqual(call_kwargs["sigungu"], "")
        self.assertNotIn("W3", [r["serv_id"] for r in result])
        # 2) 부분 제목 일치(W1)가 비일치(W2 시설급여)를 폐기하지 않고 리랭커 점수(4.2 > 0.5)로 정렬 + rerank_score 포함
        self.assertEqual([r["serv_id"] for r in result], ["W2", "W1"])
        self.assertEqual(result[0]["rerank_score"], 4.2)
