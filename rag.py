"""규정 문서 검색 (RAG). SPEC.md 4장의 search_rules.

1) docs/ 폴더의 마크다운 문서를 읽는다.
2) 「## 제○조」, 「## 제○항」 같은 제목마다 잘라서 청크를 만든다.
   → 규정 하나가 두 청크로 쪼개지지 않는다.
3) 질문과 청크를 글자 2개씩 묶은 「단어」로 바꾸고,
   TF-IDF 벡터의 코사인 유사도가 높은 청크 3개를 돌려준다.
임베딩 API나 벡터 데이터베이스는 쓰지 않는다(NumPy만 사용).
"""
import math
import re
from pathlib import Path

import numpy as np

DOCS_DIR = Path(__file__).parent / "docs"


def load_docs(paths=None):
    """마크다운 문서를 읽어 [(파일 이름, 내용)] 목록으로 돌려준다."""
    if paths is None:
        paths = sorted(DOCS_DIR.glob("*.md"))
    return [(Path(p).name, Path(p).read_text(encoding="utf-8")) for p in paths]


def make_chunks(docs):
    """문서를 「## 」 제목 단위로 잘라 청크 목록을 만든다.

    반환: [{"doc": 파일 이름, "location": "제1항", "text": 제목 + 본문}]
    첫 「## 」 앞의 머리말(문서 소개)은 규정이 아니므로 넣지 않는다.
    """
    chunks = []
    for name, content in docs:
        parts = re.split(r"^## ", content, flags=re.MULTILINE)
        for part in parts[1:]:                      # parts[0]은 머리말
            title = part.splitlines()[0].strip()    # 예: "제1항 (보조배터리의 기내 반입)"
            location = title.split(" ")[0]          # 예: "제1항"
            chunks.append({"doc": name, "location": location,
                           "text": "## " + part.strip()})
    return chunks


def tokenize(text):
    """글자 2개씩 묶어 단어를 만든다. 예: "보조배터리" → 보조, 조배, 배터, 터리.

    한국어는 「배터리가 / 배터리는」처럼 조사가 붙어도
    「배터」, 「터리」는 같으므로 비슷한 말끼리 잘 찾아진다.
    """
    tokens = []
    for word in re.findall(r"[0-9A-Za-z가-힣]+", text.lower()):
        if len(word) == 1:
            tokens.append(word)
        else:
            tokens += [word[i:i + 2] for i in range(len(word) - 1)]
    return tokens


class RuleIndex:
    """청크를 TF-IDF 벡터로 바꿔 두고, 질문과 가까운 청크를 찾는다."""

    def __init__(self, chunks):
        self.chunks = chunks
        token_lists = [tokenize(c["text"]) for c in chunks]
        self.vocab = {t: i for i, t in enumerate(sorted({t for ts in token_lists for t in ts}))}

        n = len(chunks)
        tf = np.zeros((n, len(self.vocab)))
        for row, tokens in enumerate(token_lists):
            for t in tokens:
                tf[row, self.vocab[t]] += 1
        df = (tf > 0).sum(axis=0)                     # 단어가 들어 있는 청크 수
        self.idf = np.log((n + 1) / (df + 1)) + 1     # 드문 단어일수록 큰 값
        self.matrix = self._normalize(tf * self.idf)

    @staticmethod
    def _normalize(m):
        norm = np.linalg.norm(m, axis=-1, keepdims=True)
        norm[norm == 0] = 1
        return m / norm

    def search(self, query, top_k=3):
        vec = np.zeros(len(self.vocab))
        for t in tokenize(query):
            if t in self.vocab:
                vec[self.vocab[t]] += 1
        vec = self._normalize(vec * self.idf)
        scores = self.matrix @ vec                    # 코사인 유사도
        order = np.argsort(-scores)[:top_k]
        return [{**self.chunks[i], "score": round(float(scores[i]), 3)} for i in order]


_index = None


def build_index(paths=None):
    """문서를 읽어 검색 색인을 만든다. 테스트용 문서를 넣을 때는 paths를 준다."""
    return RuleIndex(make_chunks(load_docs(paths)))


def search_rules(query, top_k=3, index=None):
    """질문과 가까운 규정 청크 top_k개를 돌려준다 (SPEC.md 4장).

    입력: query (200자 이하 질문 문장)
    반환: [{"doc", "location", "text", "score"}] (점수 높은 순)
    """
    global _index
    if not query or len(query) > 200:
        raise ValueError("질문은 1자 이상 200자 이하여야 합니다.")
    if index is None:
        if _index is None:
            _index = build_index()
        index = _index
    return index.search(query, top_k)
