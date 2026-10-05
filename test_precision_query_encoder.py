"""Role-aware query encoding without network calls or a real memory root."""
from __future__ import annotations

import contextlib
import hashlib
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from neural_memory import HashEncoder, LocalHTTPEncoder, features, load_encoder_config
from precision_memory import PrecisionMemory, digest, document_encoder_identity, encoder_identity


class Response:
    def __init__(self, payload):
        self.payload = json.dumps(payload).encode()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return self.payload


def encoder(instruction="", provider="ollama"):
    return LocalHTTPEncoder(provider, "http://127.0.0.1:11434/api/embed", "test-embedding", 8,
                            query_instruction=instruction)


class QueryEncoderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.requests = []
        def local_response(request, timeout):
            body = json.loads(request.data)
            self.requests.append(body)
            vectors = [[1.] + [0.] * 7 for _ in body["input"]]
            return Response({"embeddings": vectors, "data": [{"embedding": vector} for vector in vectors]})
        self.transport = patch("neural_memory.LOCAL_URL_OPENER.open", side_effect=local_response)
        self.transport.start()

    def tearDown(self):
        self.transport.stop()
        self.temp.cleanup()

    def fixture(self, selected_encoder):
        memory = PrecisionMemory(self.root, selected_encoder, clock=lambda: "2026-10-02T12:00:00Z")
        memory.initialize(["user:test"])
        fact = {"op": "fact", "id": "f1", "text": "quartz recall preference", "evidence": "quartz recall preference",
                "source": "user:test", "source_kind": "user_statement", "authorization": "explicit fixture input",
                "project": "test", "temporal": "timeless"}
        topic = {"op": "topic", "id": "t1", "label": "Quartz", "description": "quartz recall preference", "supports": ["f1"]}
        member = {"op": "membership", "id": "m1", "source_id": "f1", "target_id": "t1"}
        citation = {"id": "f1", "revision": digest(fact), "quote": fact["text"]}
        reviews = [{"op": "review", "target": op["id"], "revision": digest(op), "previous": "",
                    "actor": "ai", "reviewer": "fixture", "decision": "confirm", "reason": "Fixture support",
                    "citations": [citation]} for op in (fact, topic, member)]
        memory.append([fact, topic, member, *reviews], request_id="fixture")
        return memory

    def files(self):
        return {str(path.relative_to(self.root)): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in self.root.rglob("*") if path.is_file()}

    def document_cache(self):
        with contextlib.closing(sqlite3.connect((self.root / "memory.sqlite3").as_uri() + "?mode=ro", uri=True)) as db:
            return dict(db.execute("SELECT key,vector FROM p_embedding_cache"))

    def test_query_only_uses_official_format_and_document_batch_stays_raw(self):
        for provider in ("ollama", "openai-compatible"):
            instance = encoder("Retrieve relevant stored passages.", provider)
            instance.encode_query("如何记录偏好？")
            instance.encode("ordinary document")
            instance.encode_many(["document A", "document B"])
            self.assertEqual(self.requests[-3]["input"], ["Instruct: Retrieve relevant stored passages.\nQuery:如何记录偏好？"])
            self.assertEqual(self.requests[-2]["input"], ["ordinary document"])
            self.assertEqual(self.requests[-1]["input"], ["document A", "document B"])

    def test_query_text_is_not_rewritten_or_double_wrapped_by_document_encode(self):
        instance = encoder("Retrieve evidence.")
        text = "Instruct: a literal user phrase\nQuery: keep this text"
        instance.encode_query(text)
        self.assertEqual(self.requests[-1]["input"], ["Instruct: Retrieve evidence.\nQuery:" + text])
        instance.encode(text)
        self.assertEqual(self.requests[-1]["input"], [text])

    def test_empty_instruction_preserves_wire_format_and_old_identity(self):
        for instruction in ("", "   "):
            instance = encoder(instruction)
            instance.encode_query("raw query")
            self.assertEqual(self.requests[-1]["input"], ["raw query"])
            old_identity = digest({"name": instance.name, "dimensions": instance.dimensions,
                                   "model": instance.model, "endpoint": instance.endpoint})
            self.assertEqual(encoder_identity(instance), old_identity)
            self.assertEqual(document_encoder_identity(instance), old_identity)

    def test_query_instruction_and_format_version_change_full_identity_only(self):
        first, second = encoder("Retrieve facts."), encoder("Retrieve applicable rules.")
        self.assertNotEqual(encoder_identity(first), encoder_identity(second))
        self.assertEqual(document_encoder_identity(first), document_encoder_identity(second))
        previous = encoder_identity(first)
        first.query_format_version = "hypothetical-format-v2"
        self.assertNotEqual(encoder_identity(first), previous)
        self.assertEqual(document_encoder_identity(first), document_encoder_identity(second))

    def test_invalid_instruction_type_or_length_is_rejected_without_network(self):
        for value in (None, 123, True, [], {}, "x" * 1001):
            with self.subTest(value=type(value).__name__):
                with self.assertRaisesRegex(ValueError, "query_instruction"):
                    encoder(value)
        self.assertEqual(self.requests, [])
        self.assertEqual(len(encoder("x" * 1000).query_instruction), 1000)

    def test_load_encoder_config_reads_explicit_instruction_and_preserves_missing(self):
        path = self.root / "encoder.json"
        config = {"provider": "ollama", "endpoint": "http://127.0.0.1:11434/api/embed", "model": "test", "dimensions": 8}
        path.write_text(json.dumps(config))
        self.assertEqual(load_encoder_config(path).query_instruction, "")
        config["query_instruction"] = "  Retrieve useful evidence.  "
        path.write_text(json.dumps(config))
        self.assertEqual(load_encoder_config(path).query_instruction, "Retrieve useful evidence.")
        for invalid in (None, 17, {"text": "bad"}, "x" * 1001):
            path.write_text(json.dumps({**config, "query_instruction": invalid}))
            with self.assertRaisesRegex(ValueError, "query_instruction"):
                load_encoder_config(path)

    def test_hash_configuration_cannot_silently_ignore_nonempty_instruction(self):
        path = self.root / "hash.json"
        path.write_text(json.dumps({"provider": "hash", "query_instruction": "ignored instruction"}))
        with self.assertRaisesRegex(ValueError, "local HTTP encoder"):
            load_encoder_config(path)
        path.write_text(json.dumps({"provider": "hash", "query_instruction": ""}))
        self.assertIsInstance(load_encoder_config(path), HashEncoder)

    def test_v2_awareness_recall_encodes_once_and_lexical_features_stay_raw(self):
        memory = self.fixture(encoder("Retrieve relevant stored passages."))
        try:
            self.assertTrue(all(not text.startswith("Instruct:") for request in self.requests for text in request["input"]))
            self.requests.clear()
            before = self.files()
            query = "quartz recall preference"
            awareness = memory.retrieve(query, awareness=True)
            recall = memory.retrieve(query, retrieval_id=awareness["retrieval_id"])
            self.assertTrue(awareness["known"])
            self.assertEqual(awareness["metrics"]["query_embeddings"], 1)
            self.assertEqual(recall["metrics"]["query_embeddings"], 0)
            self.assertEqual(len(self.requests), 1)
            self.assertEqual(self.requests[0]["input"], ["Instruct: Retrieve relevant stored passages.\nQuery:" + query])
            plan = next(iter(memory.cache.values()))[1]
            self.assertEqual(set(plan["terms"]), set(features(query)))
            self.assertEqual(before, self.files())
        finally:
            memory.close()

    def test_profile_change_rejects_old_index_and_snapshot_but_reuses_document_cache(self):
        memory = self.fixture(encoder())
        try:
            query = "quartz recall preference"
            old = memory.retrieve(query, awareness=True)
            cached_documents = self.document_cache()
            previous_generation = old["generation"]
            for instruction in ("Retrieve relevant stored passages.", "Retrieve stored task instructions."):
                memory.encoder = encoder(instruction)
                self.requests.clear()
                rejected = memory.retrieve(query, retrieval_id=old["retrieval_id"])
                self.assertEqual(rejected["status"], "index_unavailable")
                self.assertIn("incompatible", rejected["reason"])
                self.assertEqual(self.requests, [])
                rebuilt = memory.rebuild()
                self.assertNotEqual(rebuilt["generation"], previous_generation)
                self.assertEqual(self.document_cache(), cached_documents)
                self.assertEqual(self.requests, [])  # No document embedding work.
                self.assertEqual(memory.cache, {})
                stale = memory.retrieve(query, retrieval_id=old["retrieval_id"])
                self.assertEqual(stale["reason"], "snapshot_changed")
                self.assertEqual(self.requests, [])
                current = memory.retrieve(query, awareness=True)
                self.assertTrue(current["known"])
                self.assertNotEqual(current["retrieval_id"], old["retrieval_id"])
                self.assertEqual(len(self.requests), 1)
                self.assertEqual(self.requests[0]["input"], ["Instruct: " + instruction + "\nQuery:" + query])
                self.assertEqual(memory.retrieve(query, retrieval_id=current["retrieval_id"])["metrics"]["query_embeddings"], 0)
                self.assertEqual(len(self.requests), 1)
                old, previous_generation = current, current["generation"]
        finally:
            memory.close()

    def test_encoders_without_query_method_use_legacy_compatible_fallback(self):
        instance = HashEncoder(32)
        memory = self.fixture(instance)
        try:
            with patch.object(instance, "encode", wraps=instance.encode) as plain_encode:
                result = memory.retrieve("quartz recall preference", awareness=True)
                self.assertTrue(result["known"])
                plain_encode.assert_called_once_with("quartz recall preference")
        finally:
            memory.close()


if __name__ == "__main__":
    unittest.main()
