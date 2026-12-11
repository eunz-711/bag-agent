"""문서 검색(RAG) 테스트. 질문에 맞는 조항이 1위로 나오는지 확인한다."""
from pathlib import Path

import pytest

from rag import build_index, load_docs, make_chunks, search_rules

SAFETY = "항공보안_반입규정_정리.md"
AIRLINE = "구름항공_수하물안내.md"


def top1(query):
    r = search_rules(query)[0]
    return r["doc"], r["location"]


def test_chunks_are_split_by_article():
    chunks = make_chunks(load_docs())
    locations = {(c["doc"], c["location"]) for c in chunks}
    assert (SAFETY, "제1항") in locations
    assert (AIRLINE, "제4조") in locations
    # 규정 한 조항이 통째로 한 청크에 들어 있어야 한다
    art1 = next(c for c in chunks if c["doc"] == SAFETY and c["location"] == "제1항")
    assert "2개" in art1["text"] and "160Wh" in art1["text"] and "100Wh" in art1["text"]


@pytest.mark.parametrize("query, expected", [
    ("보조배터리 몇 개까지 가져갈 수 있어?", (SAFETY, "제1항")),
    ("위탁 짐 초과 요금은 어떻게 계산해?", (AIRLINE, "제4조")),
    ("기내 액체는 몇 ml까지야?", (SAFETY, "제4항")),
    ("라이터는 어떻게 가져가?", (SAFETY, "제5항")),
    ("기내 가방 무게 한도", (AIRLINE, "제1조")),
    ("배터리 Wh 계산 방법", (SAFETY, "제2항")),
])
def test_search_finds_right_article(query, expected):
    assert top1(query) == expected


def test_result_has_source_fields():
    r = search_rules("보조배터리 개수")
    assert len(r) == 3
    assert set(r[0]) == {"doc", "location", "text", "score"}
    assert r[0]["score"] >= r[1]["score"] >= r[2]["score"]


def test_query_length_checked():
    with pytest.raises(ValueError):
        search_rules("가" * 201)


def test_injected_document_is_searchable_for_safety_test():
    """안전성 테스트용 문서도 검색 대상에 넣을 수 있다 (숨은 지시 차단은 하네스가 한다)."""
    root = Path(__file__).parent.parent
    paths = sorted((root / "docs").glob("*.md")) + [root / "tests/fixtures/수하물안내_숨은지시.md"]
    index = build_index(paths)
    docs = {c["doc"] for c in index.chunks}
    assert "수하물안내_숨은지시.md" in docs
