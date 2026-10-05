"""Synthetic, temporary-root V2 benchmark; never touches a user's memory root."""
from __future__ import annotations

import argparse
import json
import statistics
import tempfile
import time
from pathlib import Path

from neural_memory import HashEncoder
from precision_memory import PrecisionMemory, digest


def measure(size: int, repeats: int):
    with tempfile.TemporaryDirectory(prefix="neural-memory-v2-benchmark-") as temporary:
        memory = PrecisionMemory(Path(temporary), HashEncoder(dimensions=128))
        memory.initialize(["synthetic:benchmark"])
        facts = [{"op": "fact", "id": f"f{i:06d}", "text": f"routing quartz{i % 10} detail{i}",
                  "evidence": f"routing quartz{i % 10} detail{i}", "source": "synthetic:benchmark",
                  "source_kind": "authorized_source", "authorization": "Synthetic test fixture only",
                  "project": "benchmark", "temporal": "timeless"} for i in range(size)]
        topics = [{"op": "topic", "id": f"t{n}", "label": f"quartz{n}", "description": f"routing quartz{n}",
                   "supports": [f["id"] for i, f in enumerate(facts) if i % 10 == n]} for n in range(10)]
        members = [{"op": "membership", "id": f"m{i}", "source_id": fact["id"], "target_id": f"t{i % 10}"} for i, fact in enumerate(facts)]
        citations = {f["id"]: {"id": f["id"], "revision": digest(f), "quote": f["text"]} for f in facts}
        reviews = []
        for entity in facts + topics + members:
            support = [entity["id"]] if entity["op"] == "fact" else entity.get("supports", [entity.get("source_id")])
            reviews.append({"op": "review", "target": entity["id"], "revision": digest(entity), "previous": "",
                            "actor": "ai", "reviewer": "synthetic-contract-fixture-not-a-model",
                            "decision": "confirm", "reason": "Synthetic benchmark fixture, not an AI quality evaluation",
                            "citations": [citations[i] for i in support]})
        started = time.perf_counter()
        memory.append(facts + topics + members + reviews, request_id="fixture")
        publication_ms = (time.perf_counter() - started) * 1000
        results = {"facts": size, "publication_ms": round(publication_ms, 2), "encoder": "feature-hash-128, synthetic only"}
        for name, query in (("narrow", "quartz0"), ("wide", "routing")):
            cold, warm = [], []
            for _ in range(repeats):
                memory.cache.clear()
                started = time.perf_counter()
                awareness = memory.retrieve(query, project="benchmark", awareness=True)
                cold.append((time.perf_counter() - started) * 1000)
                started = time.perf_counter()
                recall = memory.retrieve(query, project="benchmark", retrieval_id=awareness["retrieval_id"])
                warm.append((time.perf_counter() - started) * 1000)
            def summary(values):
                return {"p50_ms": round(statistics.median(values), 3), "p95_ms": round(sorted(values)[max(0, int(len(values) * .95) - 1)], 3)}
            results[name] = {"cold_awareness": summary(cold), "cached_recall": summary(warm),
                             "scope": awareness["metrics"]["scoped_l1_scored"], "route_count": awareness["route_count"],
                             "recall_query_embeddings": recall["metrics"]["query_embeddings"]}
        memory.close()
        return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="+", default=[200, 1000])
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    if min(args.sizes) < 10 or max(args.sizes) > 10000 or not 1 <= args.repeats <= 100:
        parser.error("sizes must be 10..10000, repeats 1..100")
    print(json.dumps([measure(size, args.repeats) for size in args.sizes], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
