from __future__ import annotations

import re
from collections import defaultdict
from threading import Lock
from typing import TYPE_CHECKING

from sqlalchemy import text

from app.rag.debug import record, search_stage
from app.services.errors import ServiceError
from app.services.welfares import DB_SIDO_ALIAS, GWANGJU_DISTRICTS, SEARCH_STOPWORDS

if TYPE_CHECKING:
    from app.core.settings import Settings
    from app.db.connection import Database
    from app.rag.tools.embeddings import Embeddings, Reranker
    from app.schemas.intent import WelfareSlots

TABLE = "public.welfare_search_documents"
SCOPE = """
    (source = 'central' OR (
        :regional AND source = 'regional'
        AND sido = :sido AND sigungu IN (:sigungu, '')
    ))
"""
VECTOR_SEARCH = text(f"""
    SELECT id, payload, body, (embedding <=> CAST(:query_vector AS vector)) AS distance
    FROM {TABLE}
    WHERE embedding_model = :model AND embedding IS NOT NULL AND {SCOPE}
    ORDER BY embedding <=> CAST(:query_vector AS vector)
    LIMIT :candidates
""")
BM25_SEARCH = text(f"""
    SELECT id, payload, body FROM {TABLE}
    WHERE id = ANY(CAST(:ids AS bigint[])) AND {SCOPE}
""")
BM25_STATE = "public.welfare_bm25_state"
BM25_GENERATION = text(f"SELECT generation FROM {BM25_STATE}")
CORPUS_DIMENSIONS = text(f"""
    SELECT vector_dims(embedding) FROM {TABLE}
    WHERE embedding_model = :model AND embedding IS NOT NULL LIMIT 1
""")
PROVINCES_FOR_DISTRICT = text(f"""
    SELECT DISTINCT sido FROM {TABLE}
    WHERE source = 'regional' AND sigungu = :district AND sido <> ''
    LIMIT 2
""")
MIN_COSINE_SIMILARITY = 0.45
TABLE_AVAILABLE = text("SELECT to_regclass(:table) IS NOT NULL")


class HybridWelfareSearch:
    def __init__(self, db: Database, settings: Settings) -> None:
        self.db = db
        self.settings = settings
        self.use_bm25 = settings.rag_search_mode in ("hybrid", "bm25")
        self.model = settings.embedding_model if settings.rag_search_mode in ("hybrid", "embedding") else ""
        self.embeddings: Embeddings | None = None
        self.reranker: Reranker | None = None
        self.model_lock = Lock()

    def _embed_query(self, query: str) -> list[float]:
        with self.model_lock:
            if self.embeddings is None:
                from app.rag.tools.embeddings import Embeddings, resolve_device

                self.embeddings = Embeddings(self.model, resolve_device("auto"))
            embeddings = self.embeddings
        vector, = embeddings.embed([query], query=True)
        return vector

    def _rerank(self, query: str, bodies: list[str]) -> list[float]:
        with self.model_lock:
            if self.reranker is None:
                from app.rag.tools.embeddings import Reranker, resolve_device

                self.reranker = Reranker(
                    self.settings.reranker_model, resolve_device("auto"),
                    self.settings.rerank_batch_size, self.settings.rerank_max_length,
                )
            reranker = self.reranker
        return reranker.score(query, bodies)

    def search(
        self, slots: WelfareSlots, *, query: str, limit: int, expansions: tuple[str, ...] = (),
    ) -> list[dict] | None:
        model = self.model
        with search_stage("search_index_check") as result, self.db.read() as conn:
            if not conn.scalar(TABLE_AVAILABLE, {"table": TABLE}):
                record("search_fallback", "completed", reason="corpus_unavailable")
                return None

            bm25 = None
            if self.use_bm25 and conn.scalar(TABLE_AVAILABLE, {"table": BM25_STATE}):
                from app.rag.tools.bm25 import load_index

                generation = conn.scalar(BM25_GENERATION)
                if generation:
                    bm25 = load_index(generation)
            bm25_available = bm25 is not None
            dimensions = conn.scalar(CORPUS_DIMENSIONS, {"model": model}) if model else None
            result.update(bm25_available=bool(bm25_available), vector_dimensions=dimensions)
            if not bm25_available and not dimensions:
                record("search_fallback", "completed", reason="index_unavailable")
                return None

            province = DB_SIDO_ALIAS.get(slots.region_sido or "", slots.region_sido or "")
            district = slots.region_sigungu or ""
            if district and not province:
                matches = conn.execute(PROVINCES_FOR_DISTRICT, {"district": district}).scalars().all()
                if len(matches) == 1:
                    province = matches[0]
            regional = bool(province)
            if slots.region_sido == "전라남도" and district in GWANGJU_DISTRICTS:
                regional = False
            if slots.region_sido == "광주광역시" and district and district not in GWANGJU_DISTRICTS:
                regional = False

        program = slots.service_name or ""
        candidate_limit = max(24, limit * 8)
        params = {
            "regional": regional, "sido": province, "sigungu": district,
            "model": model, "candidates": candidate_limit,
        }
        record("search_scope", "completed", has_province=bool(province), has_district=bool(district), regional=regional)

        best_ranks: dict[str, dict[int, int]] = {"bm25": {}, "vector": {}}
        documents: dict[int, dict] = {}
        bodies: dict[int, str] = {}
        executed: set[str] = set()
        channel_errors: list[ServiceError] = []
        canonical_query = query.strip()
        if not canonical_query:
            canonical_query = " ".join(part for part in (program, *slots.query_keywords) if part)
        variants = list(dict.fromkeys((canonical_query, *(value.strip() for value in expansions if value.strip()))))[:3]
        canonical_ids: set[int] = set()
        for query_index, search_query in enumerate(variants):
            vector_query = f"{program} {search_query}".strip() if program not in search_query else search_query
            terms = []
            if bm25:
                from app.rag.tools.tokenizer import tokenize

                tokens = tokenize(" ".join([program, search_query, *slots.query_keywords]))
                terms = list(dict.fromkeys(term for term in tokens if term not in SEARCH_STOPWORDS))[:12]
            query_params = params.copy()
            record(
                "prepare_hybrid_query", "completed", query_index=query_index,
                token_count=len(terms), has_vector_query=bool(vector_query),
            )

            if dimensions and vector_query:
                try:
                    with search_stage("query_embedding", model=model, query_index=query_index) as result:
                        vector = self._embed_query(vector_query)
                        if len(vector) != dimensions:
                            raise ValueError("Welfare embedding dimensions changed. Rebuild the search index.")
                        query_params["query_vector"] = vector
                        result["dimensions"] = len(vector)
                except (ImportError, OSError, RuntimeError, ValueError):
                    # BM25 remains available even when the local model cannot run.
                    pass

            channels = (
                ("bm25", BM25_SEARCH, bm25_available and bool(terms)),
                ("vector", VECTOR_SEARCH, "query_vector" in query_params),
            )
            for channel, statement, enabled in channels:
                if not enabled:
                    record(f"{channel}_search", "skipped", query_index=query_index, reason="index_or_query_unavailable")
                    continue
                try:
                    with search_stage(f"{channel}_search", query_index=query_index, limit=candidate_limit) as result:
                        if channel == "bm25":
                            bm25_scores = bm25.search(
                                terms, regional=regional, sido=province, sigungu=district, limit=candidate_limit,
                            )
                            query_params["ids"] = list(bm25_scores)
                        with self.db.read() as conn:
                            if channel == "vector":
                                conn.execute(text("SET LOCAL hnsw.iterative_scan = 'strict_order'"))
                                conn.execute(text("SET LOCAL enable_sort = off"))
                            rows = conn.execute(statement, query_params).all()
                        if channel == "bm25":
                            rows.sort(key=lambda row: (-bm25_scores[row.id], row.id))

                        candidates = []
                        ranks = best_ranks[channel]
                        rank = 0
                        for row in rows:
                            serv_nm = row.payload.get("serv_nm") or ""
                            if row.payload.get("source") == "지자체":
                                if slots.region_sido == "전라남도" and serv_nm.startswith("광주광역시"):
                                    continue
                                if slots.region_sido == "광주광역시" and serv_nm.startswith("전라남도"):
                                    continue
                            candidate = {"serv_id": row.payload["serv_id"], "serv_nm": serv_nm}
                            if channel == "vector":
                                similarity = 1 - row.distance
                                candidate.update(similarity=similarity, accepted=similarity >= MIN_COSINE_SIMILARITY)
                            else:
                                candidate["score"] = bm25_scores[row.id]
                            candidates.append(candidate)
                            if candidate.get("accepted", True):
                                rank += 1
                                ranks[row.id] = min(rank, ranks.get(row.id, rank))
                                if query_index == 0:
                                    canonical_ids.add(row.id)
                                documents[row.id] = row.payload
                                bodies[row.id] = row.body
                        result["candidates"] = candidates
                        if channel == "vector":
                            result["min_similarity"] = MIN_COSINE_SIMILARITY
                except ServiceError as exc:
                    channel_errors.append(exc)
                    continue
                executed.add(channel)
        if not executed:
            if channel_errors:
                raise channel_errors[0]
            record("search_fallback", "completed", reason="no_search_channel")
            return None
        scores: defaultdict[int, float] = defaultdict(float)
        for ranks in best_ranks.values():
            for doc_id, rank in ranks.items():
                scores[doc_id] += 1 / (60 + rank)

        program_terms = [
            re.sub(r"[^0-9a-z가-힣]+", "", part.lower())
            for part in re.split(r"[·/]", program)
        ]
        program_terms = [term for term in program_terms if len(term) >= 2]
        matched = {}
        for doc_id, document in documents.items():
            title = re.sub(r"[^0-9a-z가-힣]+", "", document["serv_nm"].lower())
            matched[doc_id] = max(
                (2 if title == term else int(term in title) for term in program_terms),
                default=0,
            )

        exact_ids = [doc_id for doc_id in documents if matched[doc_id] == 2]
        matching_ids = [doc_id for doc_id in documents if matched[doc_id]]
        # 정확 제목 일치(matched==2)만 후보 집합을 한정하고, 부분 일치(matched==1)는 리랭커 후보(24건)에 포함하되 타 후보를 폐기하지 않는다.
        eligible = exact_ids or list(documents)
        ranked = sorted(eligible, key=lambda doc_id: (
            -matched[doc_id], -scores[doc_id], doc_id not in canonical_ids, doc_id,
        ))
        record("rank_fusion", "completed", method="rrf", channels=sorted(executed), k=60, ranked=[
            {"serv_id": documents[doc_id]["serv_id"], "score": scores[doc_id],
             "bm25_rank": best_ranks["bm25"].get(doc_id), "vector_rank": best_ranks["vector"].get(doc_id),
             "program_match": matched[doc_id], "in_canonical_query": doc_id in canonical_ids}
            for doc_id in ranked
        ])

        relevance: dict[int, float] = {}
        if self.settings.reranker_model and canonical_query and ranked:
            try:
                with search_stage("rerank", model=self.settings.reranker_model) as result:
                    candidates = ranked[:24]
                    relevance = dict(zip(
                        candidates, self._rerank(canonical_query, [bodies[doc_id] for doc_id in candidates]),
                        strict=True,
                    ))
                    ranked = sorted(candidates, key=lambda doc_id: (-(matched[doc_id] == 2), -relevance[doc_id]))
                    result["ranked"] = [
                        {"serv_id": documents[doc_id]["serv_id"], "score": relevance[doc_id]}
                        for doc_id in ranked
                    ]
            except (ImportError, OSError, RuntimeError, ValueError):
                # Keep the RRF order when the optional model is unavailable.
                pass
        else:
            record("rerank", "skipped", reason="model_or_candidates_unavailable")

        selected = ranked[:limit]
        if exact_ids or (matching_ids and all(matched[doc_id] for doc_id in selected)):
            # 한 제도군에서 중앙 기준과 지역 추가 지원이 함께 검색된 경우 중앙이 먼저다.
            selected.sort(key=lambda doc_id: documents[doc_id]["source"] != "중앙부처")
        method = "hybrid" if len(executed) == 2 else next(iter(executed))
        record("hybrid_selection", "completed", selected=[documents[doc_id]["serv_id"] for doc_id in selected])
        return [
            {
                **documents[doc_id],
                "retrieval": method,
                **({"rerank_score": round(float(relevance[doc_id]), 4)} if doc_id in relevance else {}),
            }
            for doc_id in selected
        ]
