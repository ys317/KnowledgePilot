"""SQLite FTS5 BM25 + sparse vector index with ACL pre-filtering and RRF fusion."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .embeddings import HashingVectorizer, cosine_sparse
from .textproc import fts_match_query, query_token_set, tokenize

ACL_LEVELS = {"public": 0, "internal": 1, "confidential": 2}


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    text: str
    acl: str = "public"  # public | internal | confidential
    source: str = "kb"


class HybridIndex:
    def __init__(self, db_path: str | Path = ":memory:", vectorizer: HashingVectorizer | None = None):
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.vec = vectorizer or HashingVectorizer()
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        with self._lock, self.conn:
            self.conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    text TEXT NOT NULL,
                    acl TEXT NOT NULL,
                    clearance INTEGER NOT NULL,
                    content_hash TEXT NOT NULL,
                    vec TEXT NOT NULL
                );
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(fts_text, chunk_id UNINDEXED);
                """
            )

    def close(self) -> None:
        self.conn.close()

    def upsert(self, chunks: list[Chunk]) -> dict[str, int]:
        added = updated = skipped = 0
        with self._lock, self.conn:
            for c in chunks:
                clear = ACL_LEVELS.get(c.acl, 0)
                raw = f"{c.title}\n{c.text}\n{c.acl}"
                h = hashlib.sha256(raw.encode("utf-8")).hexdigest()
                row = self.conn.execute("SELECT content_hash FROM chunks WHERE chunk_id=?", (c.chunk_id,)).fetchone()
                if row and row["content_hash"] == h:
                    skipped += 1
                    continue
                is_new = row is None
                v = self.vec.embed(raw)
                self.conn.execute("DELETE FROM chunks_fts WHERE chunk_id=?", (c.chunk_id,))
                self.conn.execute(
                    "INSERT OR REPLACE INTO chunks VALUES(?,?,?,?,?,?,?,?)",
                    (c.chunk_id, c.doc_id, c.title, c.text, c.acl, clear, h, json.dumps(v)),
                )
                fts_tokens = " ".join(tokenize(c.title + " " + c.title + " " + c.text))
                self.conn.execute("INSERT INTO chunks_fts(fts_text, chunk_id) VALUES(?,?)", (fts_tokens, c.chunk_id))
                if is_new:
                    added += 1
                else:
                    updated += 1
        self._reload_cache()
        return {"added": added, "updated": updated, "skipped": skipped}

    def _reload_cache(self) -> None:
        with self._lock:
            rows = self.conn.execute("SELECT * FROM chunks").fetchall()
            cached = []
            for r in rows:
                d = dict(r)
                d["vec_dict"] = {int(k): v for k, v in json.loads(d.pop("vec")).items()}
                cached.append(d)
            self._cache = cached

    def _acl_rows(self, clearance: int) -> list[dict[str, Any]]:
        cache = getattr(self, "_cache", None)
        if cache is None:
            self._reload_cache()
            cache = self._cache
        return [r for r in cache if r["clearance"] <= clearance]

    def _bm25_ranking(self, query: str, clearance: int, limit: int) -> list[tuple[str, float]]:
        q = fts_match_query(query)
        with self._lock:
            rows = self.conn.execute(
                """SELECT f.chunk_id, bm25(chunks_fts) AS rank
                   FROM chunks_fts f
                   WHERE f.chunks_fts MATCH ? AND f.chunk_id IN (SELECT chunk_id FROM chunks WHERE clearance <= ?)
                   ORDER BY rank LIMIT ?""",
                (q, clearance, limit),
            ).fetchall()
        # SQLite FTS5 bm25() returns negative scores (smaller is better).
        return [(r["chunk_id"], -float(r["rank"])) for r in rows]

    def _vector_ranking(self, acl_rows: list[dict[str, Any]], limit: int, qv: dict[int, float]) -> list[tuple[str, float]]:
        scored = [(r["chunk_id"], cosine_sparse(qv, r["vec_dict"])) for r in acl_rows]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:limit]

    def search(self, query: str, clearance: int = 0, method: str = "hybrid",
               pool_k: int = 24, top_k: int = 8, rrf_k: int = 60, mmr_lambda: float = 0.75) -> list[dict[str, Any]]:
        acl_rows = self._acl_rows(clearance)
        by_id = {r["chunk_id"]: r for r in acl_rows}
        qvec = self.vec.embed(query)

        bm_list = self._bm25_ranking(query, clearance, pool_k) if method in ("bm25", "hybrid", "agentic") else []
        vec_list = self._vector_ranking(acl_rows, pool_k, qvec) if method in ("vector", "hybrid", "agentic") else []

        rrf: dict[str, float] = {}
        if method == "bm25":
            for rank, (cid, _) in enumerate(bm_list, 1):
                rrf[cid] = 1.0 / (rrf_k + rank)
        elif method == "vector":
            for rank, (cid, _) in enumerate(vec_list, 1):
                rrf[cid] = 1.0 / (rrf_k + rank)
        else:
            for rank, (cid, _) in enumerate(bm_list, 1):
                rrf[cid] = rrf.get(cid, 0.0) + 1.0 / (rrf_k + rank)
            for rank, (cid, _) in enumerate(vec_list, 1):
                rrf[cid] = rrf.get(cid, 0.0) + 1.0 / (rrf_k + rank)

        candidates = sorted(rrf.items(), key=lambda kv: kv[1], reverse=True)[:pool_k]
        if not candidates:
            return []

        # MMR diversification (avoid returning near-duplicate chunks of the same topic).
        q_tokens = query_token_set(query)
        selected: list[tuple[str, float]] = []
        cand_ids = [cid for cid, _ in candidates]
        while candidates and len(selected) < top_k:
            best_item = None
            best_mmr = -1e9
            for cid, rel in candidates:
                cvec = by_id[cid]["vec_dict"]
                redundancy = max((cosine_sparse(cvec, by_id[sid]["vec_dict"]) for sid, _ in selected), default=0.0)
                mmr = mmr_lambda * (rel / candidates[0][1]) - (1 - mmr_lambda) * redundancy if method != "bm25" and method != "vector" else rel
                if mmr > best_mmr:
                    best_mmr = mmr
                    best_item = (cid, rel)
            if best_item is None:
                break
            selected.append(best_item)
            candidates = [c for c in candidates if c[0] != best_item[0]]

        results = []
        max_bm = bm_list[0][1] if bm_list else 0.0
        max_vec = vec_list[0][1] if vec_list else 0.0
        for cid, rel in selected:
            row = by_id[cid]
            doc_tokens = set(tokenize(row["title"] + " " + row["text"]))
            coverage = len(q_tokens & doc_tokens) / max(1, len(q_tokens))
            results.append({**{k: row[k] for k in ("chunk_id", "doc_id", "title", "text", "acl")}, "score": round(rel, 6), "coverage": round(coverage, 4)})
        for item in results:
            item["cos"] = round(cosine_sparse(qvec, by_id[item["chunk_id"]]["vec_dict"]), 4)
        return results
