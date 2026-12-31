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
# 화자·가족 호칭·한글 나이 수사는 프로그램 주제어가 아니므로 KeywordFocus 리랭커 질의 확장에서 제외
_FOCUS_SPEAKER_NOISE = frozenset({
    "혼자", "옆집", "할머니", "할아버지", "어머니", "아버지", "엄마", "아빠", "부모", "부모님",
    "이모", "고모", "삼촌", "며느리", "사위", "아들", "딸", "남편", "아내", "동생", "손주", "자녀",
    "스물", "서른", "마흔", "쉰", "예순", "일흔", "여든", "아흔",
})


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
PAST_SURGERY_BG = re.compile(
    r"\s*(?:을|를)?\s*(?:하고\s*나서|받고\s*나서|받은\s*(?:뒤|후)|한\s*(?:뒤|후)|이후(?:에)?|끝나고)"
)
SURGERY_SUPPORT_ASK = re.compile(r"수술\s*비|수술\s*지원|인공\s*관절\s*지원|수술[^\n]{0,12}(?:보태|얼마|지원)")
SITE_GROUPS = {"무릎": ("무릎",), "허리": ("허리", "척추"), "개안": ("개안", "눈", "백내장", "녹내장")}


def surgery_sites(text: str) -> set[str] | None:
    """None means unspecified. An empty set means all named procedures were denied."""
    topic = search_topic_text(text)
    sites = set()
    found = False
    for match in PROCEDURE.finditer(topic):
        if PAST_SURGERY_BG.match(topic, match.end()) and not SURGERY_SUPPORT_ASK.search(topic):
            # 이미 끝난 수술 경과를 배경으로 돌봄·생활지원을 묻는 경우 수술비 전용 strict 필터를 걸지 않음
            continue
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
        # 문장 끝 해명 부정('~건 아니고요', '~게 아니고요')은 앞 문장 전체를 배제하지 않도록 제외하고,
        # 같은 문장 내 명시 교체('A가 아니라 B', 'A 제외하고 B', 'A 빼고 B')만 배제 처리한다.
        inline_corr = re.search(r"(?<!건\s)(?<!것은\s)(?<!게\s)(?<!거\s)(?:이?아니라|제외하고|빼고|(?<![가-힣])이?아니고(?!요\b|[.!?]))", topic)
        if inline_corr is not None:
            pre_corr = topic[:inline_corr.start()]
            # 직전 문장/절 경계 이후의 대상만 배제어로 취하고 앞선 문장의 주제어는 유지한다.
            prev_clause = re.split(r"[.!?]\s*", pre_corr)[-1].strip()
            prior_sentences = pre_corr[: max(0, len(pre_corr) - len(prev_clause))].strip()
            before += " " + prev_clause
            topic = f"{prior_sentences} {topic[inline_corr.end():]}".strip()
        sites = surgery_sites(topic)
        if sites is not None:
            if not sites:
                return cls(strict=True)
            parts = tuple(alias for site in sorted(sites) for alias in SITE_GROUPS[site])
            return cls((parts, ("수술",)), strict=True, ambiguous=len(sites) > 1)

        words = tuple(w for w in content_words(topic) if w not in _FOCUS_SPEAKER_NOISE)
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
