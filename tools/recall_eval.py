"""Offline, one-query-at-a-time evaluation of historical prompt evidence."""
import argparse
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from statistics import mean
from time import perf_counter
from unittest.mock import patch

import numpy as np

from guga.memory import manager
from guga.memory_source_validity import active_event_ids, uses_only_active_event_sources
from guga.rag.embedder import build_embedder
from guga.rag.schemas import DocumentChunk

CASES = Path(__file__).with_name("recall_cases.json")
MODEL = "BAAI/bge-m3"


def metrics(order, labels, k):
    if not labels:
        return {"reject": int(not order)}
    seen = set()
    dcg = rr = 0
    for rank, key in enumerate(order[:k], 1):
        fact = labels.get(key)
        if fact and fact not in seen:
            seen.add(fact)
            rr = rr or 1 / rank
            dcg += 1 / math.log2(rank + 1)
    count = len(set(labels.values()))
    ideal = sum(1 / math.log2(i + 2) for i in range(min(count, k)))
    return {"shown_precision": len(seen) / max(1, len(order[:k])),
            "precision": len(seen) / k, "recall": len(seen) / count,
            "rr": rr, "ndcg": dcg / ideal}


def read(path):
    return [json.loads(line) for line in path.read_text("utf8").splitlines()]


def development(root, cases):
    for group in ("lifecycle", "continuous"):
        src = root / group
        idx = src / "memory/rag/index"
        chunks = [DocumentChunk.from_dict(c) for c in read(idx / "chunks.jsonl")]
        vectors = json.loads((idx / "vectors.json").read_text())
        turns = read(src / "turns.jsonl")
        meta = json.loads((idx / "index_meta.json").read_text())
        if meta["embedding_model"] != MODEL or len(chunks) != len(vectors):
            raise ValueError("Unexpected index")
        rows = read(src / "memory/session_memories.jsonl")
        if not (len(rows) == len(turns) and all(
                r["summary"] == t["q"] for r, t in zip(rows, turns))):
            raise ValueError("Snapshot mismatch")
        positions = {c.source_id: i for i, c in enumerate(chunks)}
        extra = {}
        if group == "lifecycle":
            for name in ("archival_memory", "semantic_events", "event_summaries"):
                extra[name] = [r for r in read(src / f"memory/{name}.jsonl")
                               if r["source_session_id"] in {"seed", "plan", "move", "cancel"}]
        for case, facts in cases[group].items():
            i = next(j for j, t in enumerate(turns) if t["id"] == case)
            end = positions[rows[i]["id"]] + 1
            if [c.source_id for c in chunks[:end] if c.source_id.startswith("turn_")] != [
                    r["id"] for r in rows[:i + 1]]:
                raise ValueError("Unexpected turn order")
            yield case, facts, dict(extra, session_memories=rows[:i + 1]), chunks[:end], vectors[:end]


def holdout(data):
    history = data["history"]
    texts = history + [q for q, _ in data["queries"]]
    vectors = build_embedder(MODEL).encode(texts)
    with tempfile.TemporaryDirectory() as folder:
        m = isolated(Path(folder))
        rows, chunks = [], []
        for i, text in enumerate(texts):
            row = m._build_session_memory(f"s{i}", f"msg_{i}", text,
                                          f"2026-01-{i+1:02}T08:00:00+08:00")
            rows.append(row)
            chunks.append(DocumentChunk(str(i), text, "memory", row["id"],
                                        source_session_id=f"s{i}", source_message_id=f"msg_{i}"))
        for i, (_, facts) in enumerate(data["queries"], len(history)):
            def prefix(items):
                return items[:len(history)] + [items[i]]
            yield f"held-{i-len(history)+1}", facts, {"session_memories": prefix(rows)}, prefix(chunks), prefix(vectors)


def isolated(base):
    m = manager.MemoryManager(memory_root=base / "memory", documents_dir=base / "docs",
                              model=None, enable_semantic=True)
    m.decay_enabled = False
    return m


def describe(hits):
    return [{"id": h.id, "score": h.score, "source": h.score_source,
             "layer": h.memory_type, "components": dict(h.score_components)} for h in hits]


def trace_prompt(m, query, session):
    stages = {}
    rank, select, render = manager.rank_evidence, m._filter_memory_hits, m._format_memory_hit
    prompt = []

    def evidence(hits, query, preference):
        stages["merged"] = describe(hits)
        result = rank(hits, query, preference)
        stages["weighted"] = describe(hits)
        kept = {"".join(h.summary.split()) for h in result if not h.is_current_turn}
        stages["duplicates"] = [h.id for h in hits if h not in result
                                and "".join(h.summary.split()) in kept]
        stages["ranked"] = describe(result)
        return result

    def layers(hits):
        result = select(hits)
        stages["selected"] = describe(result)
        return result

    def record(hit):
        prompt.append(hit.id)
        return render(hit)

    with patch.object(manager, "rank_evidence", evidence), patch.object(m, "_filter_memory_hits", layers), \
            patch.object(m, "_format_memory_hit", record):
        start = perf_counter()
        context = m.prepare_context(query, session)
        stages["context_ms"] = round((perf_counter() - start) * 1000, 3)
        stages["distinct"] = describe(context.hits)
        m.compose_system_prompt("", context)
    stages["prompt"] = prompt
    return stages


def reason(key, stages, minimum):
    if key in stages["duplicates"]:
        return "duplicate_text"
    if not any(h["id"] == key for h in stages["raw"]):
        return "vector_limit"
    score = 0
    for stage, cause in (("merged", "record_filter"), ("weighted", "preference_replaced"),
                         ("ranked", "relative_floor"), ("selected", "layer_quota"),
                         ("distinct", "event_overlap")):
        if not any(h["id"] == key for h in stages[stage]):
            if stage == "selected" and score < minimum:
                return "absolute_floor"
            return cause
        score = next(h["score"] for h in stages[stage] if h["id"] == key)
    return "shown" if key in stages["prompt"] else "prompt_filter"


def evaluate(case, facts, files, chunks, vectors):
    current = chunks[-1]
    if len({c.source_id for c in chunks}) != len(chunks) or any(
            not 1 <= i < len(chunks) for ids in facts.values() for i in ids):
        raise ValueError("Expected one chunk per source and historical labels")
    labels = {chunks[i-1].source_id: fact for fact, ids in facts.items() for i in ids}
    if len(labels) != sum(map(len, facts.values())) or current.source_id in labels:
        raise ValueError("Invalid evidence labels")
    matrix = np.asarray(vectors, dtype=np.float32)
    if not np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=.002):
        raise ValueError("Expected normalized vectors")
    with tempfile.TemporaryDirectory() as folder:
        m = isolated(Path(folder))
        for name, rows in files.items():
            for row in rows:
                m._append_jsonl(m.memory_root / (name + ".jsonl"), row)
        active = active_event_ids(files.get("semantic_events", []))
        invalid = [r["id"] for rows in files.values() for r in rows
                   if not uses_only_active_event_sources(r, active)]
        pipeline = m.rag_pipeline
        pipeline.store.rebuild(chunks, vectors)
        pipeline._loaded = m._semantic_ready = True
        m._turn_state[current.source_session_id] = {"session_memory_id": current.source_id,
                                                   "user_message_id": current.source_message_id}
        raw = []
        retrieve = pipeline.retrieve

        def capture(**kwargs):
            memory, docs = retrieve(**kwargs)
            raw.extend(dict(id=h.source_id, score=h.score) for h in memory)
            return memory, docs

        with patch.object(pipeline.embedder, "encode", return_value=[vectors[-1]]), \
                patch.object(pipeline, "retrieve", capture):
            stages = trace_prompt(m, current.text, current.source_session_id)
        stages["raw"] = raw
        stages["input_sha256"] = hashlib.sha256(matrix.tobytes() + json.dumps(
            [c.text for c in chunks]).encode()).hexdigest()
        scores = matrix[:-1] @ matrix[-1]
        candidates = []
        for j in np.argsort(-scores):
            key = chunks[j].source_id
            why = reason(key, stages, m.memory_min_score)
            candidates.append(dict(id=key, cosine=round(float(scores[j]), 6),
                                   fact=labels.get(key), outcome=why))
        return dict(case=case, labels=labels, invalid_sources=invalid, candidates=candidates,
                    top_k=m.top_k, minimum=m.memory_min_score, **stages)


def distribution(values):
    return dict(n=len(values), **{f"p{p}": round(float(np.percentile(values, p)), 4)
                                  for p in (5, 50, 95)}) if values else {"n": 0}


def summary(rows):
    report = {'mrr': round(mean(metrics(r['prompt'], r['labels'], len(r['prompt']))['rr']
                                for r in rows if r['labels']), 4)}
    for k in (1, 3, 5):
        values = [metrics(r["prompt"], r["labels"], k) for r in rows]
        report[k] = {key: round(mean(v[key] for v in values if key in v), 4)
                     for key in sorted(set().union(*values))}
    for relevant in (True, False):
        report["positive" if relevant else "negative"] = distribution([
            c["cosine"] for r in rows for c in r["candidates"] if bool(c["fact"]) == relevant])
    report["context_ms"] = distribution([r["context_ms"] for r in rows])
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    cases = json.loads(CASES.read_text("utf8"))
    if args.output.resolve().is_relative_to(CASES.resolve().parents[1]):
        parser.error("Keep traces outside the repository")
    source = development(args.snapshot, cases) if args.snapshot else holdout(cases["holdout"])
    rows = [evaluate(*item) for item in source]
    report = summary(rows)
    with args.output.open("x", encoding="utf8") as f:
        json.dump(dict(summary=report, rows=rows, cases_sha256=hashlib.sha256(CASES.read_text("utf8").encode()).hexdigest()),
                  f, ensure_ascii=False, indent=2)
    print(report)


if __name__ == "__main__":
    main()
