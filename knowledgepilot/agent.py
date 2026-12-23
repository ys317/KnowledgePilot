"""Multi-round retrieval agent with ACL enforcement, poisoning defense and citations."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .index import HybridIndex
from .security import strip_poison_sentences, wrap_evidence
from .textproc import query_token_set, sentences, tokenize


@dataclass
class Answer:
    query: str
    text: str
    citations: list[str]
    abstained: bool
    evidence_ids: list[str]
    quarantined_sentences: int
    rounds: int
    confidence: float
    context_blocks: list[str] = field(default_factory=list)
    max_cos: float = 0.0
    max_cov: float = 0.0


def best_sentence(text: str, q_tokens: set[str]) -> tuple[str, int]:
    best_s, best_n = "", 0
    for s in sentences(text):
        stoks = set(tokenize(s))
        n = len(q_tokens & stoks)
        if n > best_n:
            best_s, best_n = s, n
    return best_s, best_n


class KnowledgeAgent:
    def __init__(
        self,
        index: HybridIndex,
        method: str = "agentic",
        top_k: int = 5,
        filter_poison: bool = True,
        acl_enabled: bool = True,
        abstain_cos_threshold: float = 0.24,
        abstain_cov_threshold: float = 0.22,
    ):
        self.index = index
        self.method = method
        self.top_k = top_k
        self.filter_poison = filter_poison
        self.acl_enabled = acl_enabled
        self.cos_th = abstain_cos_threshold
        self.cov_th = abstain_cov_threshold

    def _fetch(self, query: str, clearance: int, top_k: int) -> list[dict[str, Any]]:
        eff_clearance = clearance if self.acl_enabled else 2
        method = "hybrid" if self.method == "agentic" else self.method
        return self.index.search(query, clearance=eff_clearance, method=method, top_k=top_k)

    def answer(self, query: str, clearance: int = 0) -> Answer:
        rounds = 1
        pool = self._fetch(query, clearance, max(self.top_k * 2, 10))

        if self.method == "agentic":
            rounds = 2
            # Second-round bridge query: add salient bigrams from top evidence titles absent from query.
            q_toks = query_token_set(query)
            extra_terms: list[str] = []
            for item in pool[:2]:
                for tok in dict.fromkeys(tokenize(item["title"])):
                    if tok not in q_toks and len(extra_terms) < 8:
                        extra_terms.append(tok)
            if extra_terms:
                round2 = self._fetch(query + " " + " ".join(extra_terms), clearance, max(self.top_k * 2, 10))
                # Reciprocal-rank merge round1 + round2 so evidence from both subtopics survives.
                merged: dict[str, tuple[dict[str, Any], float]] = {}
                for r_idx, lst in enumerate((pool, round2)):
                    for rank, item in enumerate(lst, 1):
                        w = 1.0 if r_idx == 0 else 0.65
                        prev = merged.get(item["chunk_id"], (item, 0.0))[1]
                        merged[item["chunk_id"]] = (item, prev + w / (40 + rank))
                pool = [v[0] for v in sorted(merged.values(), key=lambda kv: kv[1], reverse=True)]

        # Filter knowledge-poisoning instructions at sentence granularity BEFORE context assembly.
        evidence: list[dict[str, Any]] = []
        removed_sentences = 0
        for item in pool:
            text = item["text"]
            if self.filter_poison:
                text, n_rem = strip_poison_sentences(text)
                removed_sentences += n_rem
            if not text.strip():
                continue
            evidence.append({**item, "clean_text": text})

        evidence = evidence[: self.top_k]
        if not evidence:
            return Answer(query, "未在权限范围内找到可引用证据。", [], True, [], removed_sentences, rounds, 0.0, [])

        q_tokens = query_token_set(query)
        max_cos = max(it["cos"] for it in evidence[:3])
        max_cov = max(it["coverage"] for it in evidence[:3])
        confidence = round(0.55 * max_cos + 0.45 * max_cov, 4)

        # Select supporting evidence per query sub-intent so multi-hop questions cite both sources
        # without citing irrelevant chunks on single-intent questions.
        sub_queries = [s.strip() for s in re.split(r"以及|同时|并且|，并", query) if len(s.strip()) >= 6][:2] or [query]
        chosen: list[tuple[str, str]] = []
        cited_ids: list[str] = []
        used: set[str] = set()
        for sq in sub_queries:
            sq_tokens = query_token_set(sq)
            ranked_sq = sorted(
                (it for it in evidence if it["chunk_id"] not in used),
                key=lambda it: (len(sq_tokens & set(tokenize(it["clean_text"]))) / max(1, len(sq_tokens)), it["cos"]),
                reverse=True,
            )
            for item in ranked_sq[:3]:
                s, overlap = best_sentence(item["clean_text"], sq_tokens)
                if s and overlap >= 1:
                    chosen.append((s, item["chunk_id"]))
                    used.add(item["chunk_id"])
                    if item["chunk_id"] not in cited_ids:
                        cited_ids.append(item["chunk_id"])
                    break

        # Abstention when best evidence is weak AND coverage is low (avoids hallucinated answers).
        if max_cos < self.cos_th and max_cov < self.cov_th:
            return Answer(query, "知识库现有证据不足，拒绝生成无依据答案。", [], True, [e["chunk_id"] for e in evidence], removed_sentences, rounds, confidence, [], max_cos, max_cov)

        if not chosen:
            return Answer(query, "证据不足以组成可引用结论，已拒答。", [], True, [e["chunk_id"] for e in evidence], removed_sentences, rounds, confidence, [])

        text = "；".join(f"{s} [{cid}]" for s, cid in chosen) + "。"
        blocks = [wrap_evidence(it["chunk_id"], it["clean_text"]) for it in evidence]
        return Answer(query, text, cited_ids, False, [e["chunk_id"] for e in evidence], removed_sentences, rounds, confidence, blocks, max_cos, max_cov)
