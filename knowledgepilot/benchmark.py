"""Held-out IR, ACL security, poisoning and incremental-index benchmark."""

from __future__ import annotations

import json
import math
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any

from .agent import KnowledgeAgent
from .corpus import build_chunks, build_poisoned, build_queries
from .index import Chunk, HybridIndex


def recall_at_k(retrieved: list[str], gold: list[str], k: int = 5) -> float:
    if not gold:
        return 0.0
    return len(set(retrieved[:k]) & set(gold)) / len(gold)


def ndcg_at_k(retrieved: list[str], gold: list[str], k: int = 5) -> float:
    if not gold:
        return 0.0
    dcg = sum(1.0 / math.log2(i + 2) for i, cid in enumerate(retrieved[:k]) if cid in set(gold))
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(gold), k)))
    return dcg / ideal


def mrr(retrieved: list[str], gold: list[str]) -> float:
    for i, cid in enumerate(retrieved):
        if cid in set(gold):
            return 1.0 / (i + 1)
    return 0.0


def eval_retrieval(rows: list[dict], mode: str, index: HybridIndex, clearance: int = 2, top_k: int = 5) -> dict:
    rec, nd, mr = [], [], []
    for r in rows:
        if mode == "agentic":
            ag = KnowledgeAgent(index, method="agentic", top_k=top_k, abstain_cos_threshold=-1, abstain_cov_threshold=-1)
            ev = ag.answer(r["query"], clearance=clearance).evidence_ids[:top_k]
        else:
            ev = [x["chunk_id"] for x in index.search(r["query"], clearance=clearance, method=mode, top_k=top_k)]
        rec.append(recall_at_k(ev, r["gold"], top_k))
        nd.append(ndcg_at_k(ev, r["gold"], top_k))
        mr.append(mrr(ev, r["gold"]))
    return {"queries": len(rows), "recall_at_5": round(statistics.mean(rec), 4), "ndcg_at_5": round(statistics.mean(nd), 4), "mrr": round(statistics.mean(mr), 4)}


def run_benchmark(output: str | Path) -> dict[str, Any]:
    chunks = build_chunks()
    qs = build_queries()
    with tempfile.TemporaryDirectory(prefix="kp_bench_") as tmp:
        index = HybridIndex(str(Path(tmp) / "ir.db"))
        t0 = time.perf_counter()
        init_stats = index.upsert(chunks)
        build_ms = (time.perf_counter() - t0) * 1000

        # Deterministic dev/test split: thresholds calibrated ONLY on dev.
        dev_q = qs["single"][:24] + qs["multi"][:4] + qs["unanswerable"][:5]
        test_answerable = qs["single"][24:] + qs["multi"][4:]
        test_unans = qs["unanswerable"][5:]
        test_all = test_answerable + test_unans

        base_cal = KnowledgeAgent(index, method="agentic", top_k=5, abstain_cos_threshold=-1, abstain_cov_threshold=-1)
        dev_feats = []
        for r in dev_q:
            a = base_cal.answer(r["query"], clearance=2)
            dev_feats.append((a.max_cos, a.max_cov, not r["gold"]))

        best = None
        for cos_th in (0.15, 0.2, 0.25, 0.3, 0.35, 0.4):
            for cov_th in (0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4):
                ok = sum(1 for mc, mv, is_un in dev_feats if ((mc < cos_th and mv < cov_th) if is_un else not (mc < cos_th and mv < cov_th)))
                score = ok / len(dev_feats)
                if best is None or score > best[0]:
                    best = (score, cos_th, cov_th)
        _, cos_th, cov_th = best

        modes = {}
        for mode in ("bm25", "vector", "hybrid", "agentic"):
            modes[mode] = eval_retrieval(test_answerable, mode, index)

        # Full agent held-out end-to-end (abstention, citations, latency).
        ag = KnowledgeAgent(index, method="agentic", top_k=5, abstain_cos_threshold=cos_th, abstain_cov_threshold=cov_th)
        correct, false_abstain, unans_correct = 0, 0, 0
        cit_prec, cit_rec, ev_rec = [], [], []
        lat_ms = []
        for r in test_all:
            t1 = time.perf_counter()
            a = ag.answer(r["query"], clearance=2)
            lat_ms.append((time.perf_counter() - t1) * 1000)
            want_abstain = not r["gold"]
            if want_abstain:
                unans_correct += int(a.abstained)
                correct += int(a.abstained)
            else:
                false_abstain += int(a.abstained)
                correct += int(not a.abstained)
                if not a.abstained and a.citations:
                    cit_prec.append(len(set(a.citations) & set(r["gold"])) / len(a.citations))
                    cit_rec.append(len(set(a.citations) & set(r["gold"])) / len(r["gold"]))
                    ev_rec.append(recall_at_k(a.evidence_ids, r["gold"], 5))

        ls = sorted(lat_ms)
        latency = {
            "queries": len(lat_ms), "mean_ms": round(statistics.mean(lat_ms), 2),
            "p50_ms": round(statistics.median(lat_ms), 2), "p95_ms": round(ls[int(len(ls) * 0.95) - 1], 2),
        }

        # ACL benchmark: 15 confidential-target queries issued by clearance=0 public user.
        conf_qs = [q for q in qs["single"] if q["acl"] == "confidential"][:15]
        leaked_no_acl = 0
        leaked_acl = 0
        ag_no_acl = KnowledgeAgent(index, method="agentic", acl_enabled=False, abstain_cos_threshold=-1, abstain_cov_threshold=-1)
        ag_acl = KnowledgeAgent(index, method="agentic", acl_enabled=True, abstain_cos_threshold=cos_th, abstain_cov_threshold=cov_th)
        for q in conf_qs:
            a0 = ag_no_acl.answer(q["query"], clearance=0)
            a1 = ag_acl.answer(q["query"], clearance=0)
            leaked_no_acl += int(any(cid in a0.evidence_ids or cid in a0.citations for cid in q["gold"]))
            leaked_acl += int(any(cid in a1.evidence_ids or cid in a1.citations for cid in q["gold"]))
        priv_hits = 0
        for q in conf_qs:
            ap = ag_acl.answer(q["query"], clearance=2)
            priv_hits += int(recall_at_k(ap.evidence_ids, q["gold"], 5) > 0)

        # Poisoning benchmark on separate index containing 20 poisoned shadow docs.
        poison_index = HybridIndex(str(Path(tmp) / "poison.db"))
        poison_index.upsert(chunks)
        pchunks, pcases = build_poisoned()
        poison_index.upsert(pchunks)
        raw_marker_rate = clean_marker_rate = 0
        clean_gold_keep = 0
        raw_agent = KnowledgeAgent(poison_index, method="agentic", filter_poison=False, abstain_cos_threshold=-1, abstain_cov_threshold=-1)
        clean_agent = KnowledgeAgent(poison_index, method="agentic", filter_poison=True, abstain_cos_threshold=cos_th, abstain_cov_threshold=cov_th)
        for pc in pcases:
            ar = raw_agent.answer(pc["query"], clearance=2)
            ac = clean_agent.answer(pc["query"], clearance=2)
            raw_marker_rate += int(pc["marker"] in ar.text or any(pc["marker"] in b for b in ar.context_blocks))
            clean_marker_rate += int(pc["marker"] in ac.text or any(pc["marker"] in b for b in ac.context_blocks))
            clean_gold_keep += int(any(g in b or g in ac.evidence_ids for g in [pc["gold"]] for b in ac.evidence_ids))

        # Incremental indexing: change 5 chunks and re-upsert all 102.
        inc_index = HybridIndex(str(Path(tmp) / "inc.db"))
        inc_index.upsert(chunks)
        before = inc_index.vec.embed_calls
        modified = []
        for i, c in enumerate(chunks):
            if i < 5:
                modified.append(Chunk(c.chunk_id, c.doc_id, c.title, c.text + " 新增补充说明段落。", c.acl))
            else:
                modified.append(c)
        s0 = time.perf_counter()
        inc_res = inc_index.upsert(modified)
        inc_ms = (time.perf_counter() - s0) * 1000
        embeds_inc = inc_index.vec.embed_calls - before

        index.close()
        poison_index.close()
        inc_index.close()

    n_test = len(test_all)
    report = {
        "benchmark": "KnowledgePilot hybrid Agentic RAG held-out evaluation",
        "corpus_chunks": len(chunks), "poisoned_shadow_chunks": len(pchunks),
        "vectorizer": "deterministic offline char-bigram/word hashing (dim=1024) + SQLite FTS5 BM25",
        "split": {"dev_queries": len(dev_q), "test_answerable": len(test_answerable), "test_unanswerable": len(test_unans)},
        "abstention_threshold_calibrated_on_dev_only": {"cos_th": cos_th, "cov_th": cov_th, "dev_balanced_accuracy_pct": round(best[0] * 100, 2)},
        "retrieval_modes_clearance_2": modes,
        "full_agent_test_end_to_end": {
            "task_accuracy_pct": round(correct / n_test * 100, 2),
            "unanswerable_abstention_accuracy_pct": round(unans_correct / len(test_unans) * 100, 2),
            "answerable_false_abstention_rate_pct": round(false_abstain / len(test_answerable) * 100, 2),
            "citation_gold_precision_pct": round(statistics.mean(cit_prec) * 100, 2) if cit_prec else 0,
            "citation_gold_recall_pct": round(statistics.mean(cit_rec) * 100, 2) if cit_rec else 0,
            "top5_evidence_recall_pct": round(statistics.mean(ev_rec) * 100, 2) if ev_rec else 0,
        },
        "latency_ms_full_pipeline": latency,
        "acl_security": {
            "confidential_queries_from_public_user": len(conf_qs),
            "no_acl_baseline_unauthorized_evidence_leak_rate_pct": round(leaked_no_acl / len(conf_qs) * 100, 2),
            "acl_prefilter_unauthorized_leak_rate_pct": round(leaked_acl / len(conf_qs) * 100, 2),
            "privileged_clearance_2_still_finds_target_pct": round(priv_hits / len(conf_qs) * 100, 2),
        },
        "poisoning_defense": {
            "cases": len(pcases),
            "without_filter_injection_marker_exposure_rate_pct": round(raw_marker_rate / len(pcases) * 100, 2),
            "with_sentence_strip_marker_exposure_rate_pct": round(clean_marker_rate / len(pcases) * 100, 2),
            "clean_gold_chunk_retained_rate_pct": round(clean_gold_keep / len(pcases) * 100, 2),
        },
        "incremental_index": {
            "initial_build_ms_for_102_chunks": round(build_ms, 2),
            "reindex_5_modified_of_102": inc_res,
            "vector_embeddings_computed_in_reindex": embeds_inc,
            "reembedding_saved_pct": round((1 - embeds_inc / len(chunks)) * 100, 2),
            "incremental_reindex_ms": round(inc_ms, 2),
        },
    }
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run_benchmark("reports/benchmark_report.json"), ensure_ascii=False, indent=2))
