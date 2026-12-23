"""Chinese/English mixed tokenization and query expansion helpers."""

from __future__ import annotations

import re
from collections import Counter

WORD_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.+-]{1,}|[\u4e00-\u9fff]+")
STOP_TOKENS = {
    "什么", "多少", "如何", "哪些", "是否", "请问", "一下", "规定", "要求", "相关",
    "以及", "同时", "分别", "多少天", "多久", "的", "和", "与", "及", "是", "在",
}


def tokenize(text: str) -> list[str]:
    """English words + CJK bigrams so SQLite's default tokenizer handles Chinese."""
    text = (text or "").lower()
    toks: list[str] = []
    for m in WORD_RE.findall(text):
        if re.match(r"^[\u4e00-\u9fff]+$", m):
            if len(m) == 1:
                toks.append(m)
            else:
                for i in range(len(m) - 1):
                    toks.append(m[i:i + 2])
        else:
            toks.append(m)
    return toks


def fts_match_query(query: str, max_terms: int = 48) -> str:
    cnt = Counter(t for t in tokenize(query) if t not in STOP_TOKENS)
    terms = [t for t, _ in cnt.most_common(max_terms)]
    if not terms:
        terms = [t for t in tokenize(query)[:max_terms]] or ["the"]
    return " OR ".join(f'"{t}"' for t in terms)


def query_token_set(query: str) -> set[str]:
    return {t for t in tokenize(query) if t not in STOP_TOKENS}


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"[。！？!?\n]+", text or "") if len(s.strip()) >= 4]
