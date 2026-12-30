"""Turn explicit user terms into shared discovery and evidence ranking signals."""

import re
from dataclasses import dataclass
from typing import NamedTuple

from app.rag.tools.tokenizer import tokenize
from app.schemas.intent import LIFE_CYCLE_KEYWORDS, PROGRAM_ALIASES, IntentAnalysisResult, WelfareSlots, search_topic_text
from app.services.welfares import SEARCH_STOPWORDS

GENERIC = SEARCH_STOPWORDS | {
    "대상", "기준", "신청", "부담", "본인부담", "노년", "이번", "나라", "정부", "관련", "정책",
    "제도", "사업", "비용", "혜택", "지원금", "문의", "대상자", "가능", "해당", "경우", "사람",
    "지금", "현재", "정도", "어디", "안내", "필요", "정보", "요건", "지급", "신청서", "절차",
}
# These words help retrieval but do not identify a program on their own.
BROAD = {"의료비", "수술", "수술비", "연금", "요금", "감면", "할인", "대출", "자금", "교육",
         "주거", "의료", "생활", "보조", "건강", "돌봄", "장애인", "저소득", "소득", "구입"}


def compact(value: str) -> str:
    return re.sub(r"[^가-힣a-z0-9]", "", value.casefold())


# A symptom elsewhere in the sentence is not the site of the operation.
SITE = r"무릎|허리|척추|개안|백내장|녹내장|눈"
PROCEDURE = re.compile(
    rf"(?P<sites>(?:{SITE})(?:\s*(?:과|와|이랑|랑|하고|및|,)\s*(?:{SITE}))*)"
    r"\s*(?:을|를|에|의|쪽|부위)?\s*(?:인공\s*관절|디스크|협착증|관절)?\s*(?:치환|교체)?\s*수술"
)
NEGATED = re.compile(
    r"\s*(?:은|는|을|를|이|가)?\s*(?:안\s*(?:했|해|하|받)|못\s*(?:했|받)|"
    r"(?:받지|하지)\s*않|아니|아닌|아닙|아냐|제외|빼고)"
)
SITE_GROUPS = {"무릎": ("무릎",), "허리": ("허리", "척추"), "개안": ("개안", "눈", "백내장", "녹내장")}


def surgery_sites(text: str) -> set[str] | None:
    """None means unspecified. An empty set means all named procedures were denied."""
    topic = search_topic_text(text)
    sites = set()
    found = False
    for match in PROCEDURE.finditer(topic):
        found = True
        if NEGATED.match(topic, match.end()):
            continue
        for site in re.findall(SITE, match["sites"]):
            sites.add(next(group for group, aliases in SITE_GROUPS.items() if site in aliases))
    return sites if found else None


def content_words(text: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(
        word for word in tokenize(text)
        if len(word) >= 2 and word not in GENERIC and not word.isnumeric()
    ))


class Match(NamedTuple):
    title: int
    phrase: int
    details: int


@dataclass(frozen=True)
class KeywordFocus:
    # Each group holds alternatives for one user clue, not separate votes.
    groups: tuple[tuple[str, ...], ...] = ()
    excluded: tuple[str, ...] = ()
    strict: bool = False
    ambiguous: bool = False
    phrases: tuple[str, ...] = ()

    @classmethod
    def from_analysis(cls, analysis: IntentAnalysisResult) -> "KeywordFocus":
        raw = analysis.cleaned_text
        topic = search_topic_text(raw)
        if analysis.slots.service_name:
            return cls()
        # Keep a rejected topic out even if it remains in the model's slot history.
        before = ""
        excluded_compounds: list[str] = []
        if "말고" in raw:
            pre_malgo = raw.rsplit("말고", 1)[0]
            # 직전 절/명사구만 배제 대상으로 삼고, 앞선 사용자 배경 조건(장애 등록·수급 상태 등)은 유지한다.
            before = re.split(r"[,.\?!]|(?:있는데|는데|인데|이면|면)\s+", pre_malgo)[-1].strip()
            # '노인일자리 말고', '장애인연금 말고' 같은 복합어는 불용어·토큰 분해 전 원형 배제어로 보존한다.
            raw_nouns = re.findall(r"[가-힣]{2,15}", before)
            if raw_nouns:
                last_noun = re.sub(r"(?:이랑|하고|에서|으로|은|는|이|가|을|를|도|만|랑|와|과|에|의)$", "", raw_nouns[-1])
                if len(last_noun) >= 2 and last_noun not in BROAD and last_noun not in GENERIC:
                    excluded_compounds.append(compact(last_noun))
        correction = re.split(r"(?:이?아니라|이?아니고|제외하고|빼고)", topic)
        if len(correction) > 1:
            before += " " + " ".join(correction[:-1])
            topic = correction[-1]
        sites = surgery_sites(topic)
        if sites is not None:
            if not sites:
                return cls(strict=True)
            parts = tuple(alias for site in sorted(sites) for alias in SITE_GROUPS[site])
            return cls((parts, ("수술",)), strict=True, ambiguous=len(sites) > 1)

        words = content_words(topic)
        if not words and not before and not excluded_compounds:
            return cls()
        if excluded_compounds:
            rejected = tuple(dict.fromkeys(excluded_compounds))
        else:
            rejected = tuple(w for w in content_words(before) if w not in words) if before else ()
        normalized = compact(topic)
        aliases = [(compact(a), compact(b)) for a, b in PROGRAM_ALIASES.items()
                   if len(a) >= 2 and compact(a) in normalized and compact(b) != "요금감면"]
        groups = []
        for alias, canonical in sorted(aliases, key=lambda pair: -len(pair[0])):
            if not any(alias in group[0] for group in groups):
                groups.append((alias, canonical))
        for word in words:
            if word == "수술비":
                word = "수술"
            if not any(word in group[0] for group in groups):
                groups.append(("할인", "감면") if word in {"할인", "감면"} else (word,))
        # A contiguous compound (e.g. 아동수당) carries more evidence than two scattered nouns.
        phrases = [left + right for left, right in zip(words, words[1:]) if left + right in normalized]
        phrases.extend(
            label + word for label, _ in LIFE_CYCLE_KEYWORDS for word in words
            if label not in words and label + word in normalized
        )
        return cls(tuple(dict.fromkeys(groups))[:8], rejected, phrases=tuple(dict.fromkeys(phrases)))

    def enrich(self, query: str) -> str:
        if self.excluded:
            query = " ".join(part for part in query.split() if not any(w in compact(part) for w in self.excluded))
        normalized = compact(query)
        missing = [word for group in self.groups for word in group if word not in normalized]
        missing.extend(term for term in self.phrases if term not in normalized)
        return " ".join([*dict.fromkeys(missing), query]).strip()

    def search_slots(self, slots: WelfareSlots) -> WelfareSlots:
        if not self.excluded:
            return slots
        active = [term for term in slots.query_keywords if not any(w in compact(term) for w in self.excluded)]
        return slots.model_copy(update={"query_keywords": active})

    def score(self, hit: dict) -> Match | None:
        title = compact(hit.get("serv_nm") or "")
        if any(term in title for term in self.excluded):
            return None
        in_title = sum(any(word in title for word in group) for group in self.groups)
        if self.strict and (not self.groups or in_title < len(self.groups)):
            return None
        details = " ".join(compact(hit.get(field) or "") for field in ("summary", "benefit", "target_detail"))
        in_text = sum(any(word in details for word in group) for group in self.groups)
        specific = [group for group in self.groups if group[0] not in BROAD]
        if specific and not any(w in title or w in details for group in specific for w in group):
            return Match(0, 0, 0)
        return Match(in_title, sum(term in title for term in self.phrases), in_text)

    def confident(self, name: str) -> bool:
        if self.ambiguous or not self.groups:
            return False
        title = compact(name)
        specific = [group for group in self.groups if group[0] not in BROAD]
        if not specific or not all(any(word in title for word in group) for group in self.groups):
            return False
        return (
            any(phrase in title for phrase in self.phrases) or
            len(self.groups) >= 2 or len(specific[0][0]) >= 3
        )

    def rank_evidence(self, hits: list[dict]) -> list[dict]:
        if not self.groups and not self.excluded and not self.strict:
            return hits
        scored = [(score, hit) for hit in hits if (score := self.score(hit)) is not None]
        if not scored:
            return []
        has_rerank = any(hit.get("rerank_score") is not None for _, hit in scored)
        if has_rerank and not self.strict:
            # 간결한 주제(1~2개 그룹)가 제목에 정확히 일치하는 후보가 있으면 우선 보존하고, 그 외엔 크로스인코더 순위를 신뢰한다.
            if 1 <= len(self.groups) <= 2:
                title_hits = [(score, hit) for score, hit in scored if score.title == len(self.groups)]
                if title_hits:
                    scored = title_hits
            scored.sort(key=lambda pair: float(pair[1].get("rerank_score", -999.0)), reverse=True)
            return [hit for _, hit in scored]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        # Preserve semantic search when the user supplied no literal document match.
        if scored and scored[0][0].title == len(self.groups) and scored[0][0].phrase:
            best = scored[0][0]
            return [hit for score, hit in scored if (score.title, score.phrase) == (best.title, best.phrase)]
        if any(score.title or score.details for score, _ in scored):
            scored = [(score, hit) for score, hit in scored if score.title or score.details]
        return [hit for _, hit in scored]
