from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import urllib.error
from uuid import NAMESPACE_URL, uuid4, uuid5

from fastapi.testclient import TestClient
import pymupdf
from qdrant_client import models
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.config import Settings, settings
from backend.database import Base, get_db
from backend.main import app
from backend.services.indexing import deterministic_point_id
from backend.services.pdf_processor import normalize_pdf_text
from backend.services.vector_store import COLLECTION_NAME, VECTOR_DIMENSION, qdrant_session


FIXTURE_TEXTBOOK_PAGES = [
    (
        "Section 1.1 Ohm's Law\n"
        "Ohm's law is defined as the relationship between\n"
        "voltage V, current I, and resistance R:\n"
        "V = I R, provided temperature remains constant."
    ),
    (
        "Section 1.2 Electrical Power Formulas\n"
        "Electric power is given by P = I^2 R and\n"
        "P = V^2 / R, and also P = V I watts."
    ),
    (
        "Section 1.3 Resistance vs Resistivity Comparison\n"
        "Difference between resistance and resistivity:\n"
        "Resistance depends on conductor length and\n"
        "cross-sectional area, whereas resistivity is an\n"
        "intrinsic material property measured in ohm-meter."
    ),
    (
        "Section 1.4 Series Equivalent Resistance Derivation\n"
        "To derive the expression for equivalent resistance\n"
        "in series: total voltage V = V1 + V2.\n"
        "Substituting V1 = I R1 and V2 = I R2,\n"
        "we obtain Req = R1 + R2."
    ),
    (
        "Section 1.5 Worked Numerical Example\n"
        "Example 1.1: Calculate the electrical power\n"
        "dissipated in a 100 ohm resistor carrying 2 A current.\n"
        "Solution: Using P = I^2 R,\n"
        "we get P = (2)^2 * 100 = 400 W."
    ),
]


def build_pdf_bytes(pages_text: list[str]) -> bytes:
    """Create a valid in-memory PDF with one page per entry in pages_text."""
    doc = pymupdf.open()
    try:
        for text in pages_text:
            page = doc.new_page()
            if text:
                page.insert_text((72, 72), text, fontsize=11)
        return doc.tobytes()
    finally:
        doc.close()


def count_qdrant_points(resource_id: str | None = None) -> int:
    with qdrant_session() as client:
        if not client.collection_exists(COLLECTION_NAME):
            return 0
        if resource_id is None:
            return client.get_collection(COLLECTION_NAME).points_count
        result = client.count(
            collection_name=COLLECTION_NAME,
            count_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="resource_id",
                        match=models.MatchValue(value=resource_id),
                    )
                ]
            ),
            exact=True,
        )
        return result.count


class TestSahaBackendIsolated(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_dir = tempfile.TemporaryDirectory(prefix="saha_test_")
        cls.temp_root = Path(cls.temp_dir.name)

        # Save original settings so tests never touch user storage or saha.db.
        cls._orig_storage = settings.STORAGE_DIR
        cls._orig_originals = settings.ORIGINALS_DIR
        cls._orig_processed = settings.PROCESSED_DIR
        cls._orig_backups = settings.BACKUPS_DIR

        settings.STORAGE_DIR = cls.temp_root / "storage"
        settings.ORIGINALS_DIR = settings.STORAGE_DIR / "originals"
        settings.PROCESSED_DIR = settings.STORAGE_DIR / "processed"
        settings.BACKUPS_DIR = settings.STORAGE_DIR / "backups"
        for d in (
            settings.STORAGE_DIR,
            settings.ORIGINALS_DIR,
            settings.PROCESSED_DIR,
            settings.BACKUPS_DIR,
        ):
            d.mkdir(parents=True, exist_ok=True)

        test_db_path = cls.temp_root / "test_saha.db"
        cls.test_engine = create_engine(
            f"sqlite:///{test_db_path.as_posix()}",
            connect_args={"check_same_thread": False, "timeout": 15},
        )
        cls.TestSessionLocal = sessionmaker(
            autocommit=False, autoflush=False, bind=cls.test_engine
        )
        Base.metadata.create_all(bind=cls.test_engine)

        def override_get_db():
            db = cls.TestSessionLocal()
            try:
                yield db
            finally:
                db.close()

        app.dependency_overrides[get_db] = override_get_db
        cls._engine_patcher = patch("backend.main.engine", cls.test_engine)
        cls._engine_patcher.start()

        cls.client = TestClient(app)

        # Upload and ingest the controlled multi-page fixture textbook once for retrieval/answer tests.
        fixture_bytes = build_pdf_bytes(FIXTURE_TEXTBOOK_PAGES)
        upload_resp = cls.client.post(
            "/api/v1/resources/",
            files={"file": ("fixture_electrical.pdf", fixture_bytes, "application/pdf")},
        )
        assert upload_resp.status_code == 201, upload_resp.text
        cls.fixture_resource_id = upload_resp.json()["resource"]["id"]

        ingest_resp = cls.client.post(f"/api/v1/resources/{cls.fixture_resource_id}/ingest")
        assert ingest_resp.status_code == 200, ingest_resp.text
        cls.fixture_chunk_count = ingest_resp.json()["stages"]["indexing"]["indexed_count"]

    @classmethod
    def tearDownClass(cls):
        cls.client.close()
        cls._engine_patcher.stop()
        app.dependency_overrides.clear()
        cls.test_engine.dispose()

        settings.STORAGE_DIR = cls._orig_storage
        settings.ORIGINALS_DIR = cls._orig_originals
        settings.PROCESSED_DIR = cls._orig_processed
        settings.BACKUPS_DIR = cls._orig_backups

        cls.temp_dir.cleanup()
        assert not cls.temp_root.exists(), "Temporary test directory was not cleaned up."

    def _upload_pdf(self, pages_text: list[str], filename: str = "sample.pdf") -> str:
        resp = self.client.post(
            "/api/v1/resources/",
            files={"file": (filename, build_pdf_bytes(pages_text), "application/pdf")},
        )
        self.assertEqual(resp.status_code, 201, resp.text)
        return resp.json()["resource"]["id"]

    # ------------------------------------------------------------------
    # A. Configuration, CORS, Health, Readiness & Routes
    # ------------------------------------------------------------------
    def test_a_env_overrides_and_cors_config(self):
        env_file = self.temp_root / ".env.override"
        env_file.write_text(
            "OLLAMA_URL=http://127.0.0.1:22434\n"
            "OLLAMA_MODEL=mistral:7b-instruct\n"
            "OLLAMA_TIMEOUT=45\n"
            "CORS_ORIGINS=http://localhost:5173, https://saha.example.com/, *\n"
            "FRONTEND_ORIGIN=https://portal.example.edu/\n",
            encoding="utf-8",
        )
        loaded = Settings(_env_file=env_file)
        self.assertEqual(loaded.OLLAMA_URL, "http://127.0.0.1:22434")
        self.assertEqual(loaded.OLLAMA_MODEL, "mistral:7b-instruct")
        self.assertEqual(loaded.OLLAMA_TIMEOUT, 45)

        origins = loaded.get_cors_origins()
        self.assertIn("http://localhost:5173", origins)
        self.assertIn("https://saha.example.com", origins)
        self.assertIn("https://portal.example.edu", origins)
        self.assertNotIn("*", origins)

    def test_a_cors_middleware_preflight_and_headers(self):
        allowed = self.client.options(
            "/api/v1/search/",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "POST",
            },
        )
        self.assertEqual(allowed.status_code, 200)
        self.assertEqual(
            allowed.headers.get("access-control-allow-origin"),
            "http://localhost:5173",
        )
        self.assertEqual(allowed.headers.get("access-control-allow-credentials"), "true")

        disallowed = self.client.options(
            "/api/v1/search/",
            headers={
                "Origin": "https://untrusted.example.com",
                "Access-Control-Request-Method": "POST",
            },
        )
        self.assertIsNone(disallowed.headers.get("access-control-allow-origin"))

    def test_a_health_and_readiness_endpoints(self):
        self.assertEqual(self.client.get("/").json()["status"], "running")

        health_resp = self.client.get("/health")
        self.assertEqual(health_resp.status_code, 200)
        self.assertEqual(health_resp.json()["database"], "connected")

        with patch("sqlalchemy.orm.Session.execute", side_effect=RuntimeError("db down")):
            unhealthy = self.client.get("/health")
        self.assertEqual(unhealthy.status_code, 503)
        self.assertEqual(unhealthy.json()["database"], "disconnected")

        # 1. Server unavailable -> /ready returns 200 degraded; ingestion/search stay ready; answer_generation is False.
        with patch(
            "urllib.request.urlopen",
            side_effect=urllib.error.URLError("connection refused"),
        ):
            degraded_down = self.client.get("/ready")
        self.assertEqual(degraded_down.status_code, 200)
        down_body = degraded_down.json()
        self.assertEqual(down_body["status"], "degraded")
        self.assertTrue(down_body["capabilities"]["ingestion"])
        self.assertTrue(down_body["capabilities"]["search"])
        self.assertFalse(down_body["capabilities"]["answer_generation"])
        self.assertEqual(down_body["dependencies"]["qdrant"]["status"], "ready")
        self.assertEqual(down_body["dependencies"]["ollama"]["server_status"], "unavailable")
        self.assertEqual(down_body["dependencies"]["ollama"]["model_status"], "unknown")
        self.assertFalse(down_body["dependencies"]["ollama"]["model_available"])

        # 2. Server available, configured model missing -> /ready returns 200 degraded; answer_generation is False.
        class _FakeTagResponse:
            def __init__(self, models_list: list[str]):
                import json as _json
                self._data = _json.dumps({"models": [{"name": m} for m in models_list]}).encode("utf-8")

            def read(self):
                return self._data

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        with patch(
            "urllib.request.urlopen",
            return_value=_FakeTagResponse(["llama3.2:latest"]),
        ):
            degraded_missing = self.client.get("/ready")
        self.assertEqual(degraded_missing.status_code, 200)
        missing_body = degraded_missing.json()
        self.assertEqual(missing_body["status"], "degraded")
        self.assertTrue(missing_body["capabilities"]["ingestion"])
        self.assertTrue(missing_body["capabilities"]["search"])
        self.assertFalse(missing_body["capabilities"]["answer_generation"])
        self.assertEqual(missing_body["dependencies"]["ollama"]["server_status"], "available")
        self.assertEqual(missing_body["dependencies"]["ollama"]["model_status"], "missing")
        self.assertFalse(missing_body["dependencies"]["ollama"]["model_available"])

        # 3. Server available and configured model installed -> /ready returns 200 ready; answer_generation is True.
        with patch(
            "urllib.request.urlopen",
            return_value=_FakeTagResponse([settings.OLLAMA_MODEL]),
        ):
            ready = self.client.get("/ready")
        self.assertEqual(ready.status_code, 200)
        ready_body = ready.json()
        self.assertEqual(ready_body["status"], "ready")
        self.assertTrue(ready_body["capabilities"]["answer_generation"])
        self.assertEqual(ready_body["dependencies"]["ollama"]["server_status"], "available")
        self.assertEqual(ready_body["dependencies"]["ollama"]["model_status"], "installed")
        self.assertTrue(ready_body["dependencies"]["ollama"]["model_available"])

        # 4. Qdrant unavailable -> /ready returns 503.
        with patch("backend.main.qdrant_session", side_effect=RuntimeError("qdrant locked")):
            q_down = self.client.get("/ready")
        self.assertEqual(q_down.status_code, 503)
        self.assertEqual(q_down.json()["status"], "unavailable")

    # ------------------------------------------------------------------
    # B. Resource Management
    # ------------------------------------------------------------------
    def test_b_upload_metadata_download_and_validation(self):
        rid = self._upload_pdf(
            ["Capacitors store energy in an electric field. C = Q / V."],
            filename="capacitors.pdf",
        )

        meta = self.client.get(f"/api/v1/resources/{rid}")
        self.assertEqual(meta.status_code, 200)
        self.assertEqual(meta.json()["filename"], "capacitors.pdf")

        listing = self.client.get("/api/v1/resources/")
        self.assertEqual(listing.status_code, 200)
        self.assertTrue(any(r["id"] == rid for r in listing.json()["resources"]))

        dl = self.client.get(f"/api/v1/resources/{rid}/download")
        self.assertEqual(dl.status_code, 200)
        self.assertEqual(dl.headers["content-type"], "application/pdf")
        self.assertTrue(dl.content.startswith(b"%PDF-"))

        self.assertEqual(
            self.client.post(
                "/api/v1/resources/",
                files={"file": ("notes.txt", b"%PDF-1.4 fake", "text/plain")},
            ).status_code,
            400,
        )
        self.assertEqual(
            self.client.post(
                "/api/v1/resources/",
                files={"file": ("fake.pdf", b"not a pdf", "application/pdf")},
            ).status_code,
            400,
        )
        with patch("backend.api.resources.MAX_FILE_SIZE", 32):
            self.assertEqual(
                self.client.post(
                    "/api/v1/resources/",
                    files={"file": ("big.pdf", build_pdf_bytes(["Hello"]), "application/pdf")},
                ).status_code,
                413,
            )
        self.assertEqual(self.client.get(f"/api/v1/resources/{uuid4()}").status_code, 404)

    # ------------------------------------------------------------------
    # C. Step-by-Step Processing, Chunking, Embedding, Indexing
    # ------------------------------------------------------------------
    def test_c_step_by_step_pipeline(self):
        rid = self._upload_pdf(
            [
                "Page one introduction.\n" + ("Kirchhoff law conservation of charge. " * 20),
                "Page two power formula P = I^2 R.",
            ],
            filename="kirchhoff.pdf",
        )

        proc = self.client.post(f"/api/v1/resources/{rid}/process")
        self.assertEqual(proc.status_code, 200, proc.text)
        self.assertEqual(proc.json()["resource"]["total_pages"], 2)
        self.assertEqual(
            normalize_pdf_text("A\r\nB   \n\n\n\nC\x00", rid),
            "A\nB\n\nC",
        )

        chunk_resp = self.client.post(f"/api/v1/resources/{rid}/chunk")
        self.assertEqual(chunk_resp.status_code, 200, chunk_resp.text)
        total_chunks = chunk_resp.json()["total_chunks"]
        self.assertGreaterEqual(total_chunks, 2)

        chunks_get = self.client.get(f"/api/v1/resources/{rid}/chunks")
        self.assertEqual(chunks_get.status_code, 200)
        self.assertEqual(chunks_get.json()["content_analysis_version"], "1.2")

        embed_resp = self.client.post(f"/api/v1/resources/{rid}/embed")
        self.assertEqual(embed_resp.status_code, 200, embed_resp.text)
        self.assertEqual(embed_resp.json()["embedding_dimension"], VECTOR_DIMENSION)
        self.assertEqual(embed_resp.json()["total_embeddings"], total_chunks)

        index_resp = self.client.post(f"/api/v1/resources/{rid}/index")
        self.assertEqual(index_resp.status_code, 200, index_resp.text)
        self.assertEqual(index_resp.json()["indexed_count"], total_chunks)
        self.assertEqual(index_resp.json()["distance"], "Cosine")

    # ------------------------------------------------------------------
    # D. Idempotency, Multi-Resource Isolation & Stale Cleanup
    # ------------------------------------------------------------------
    def test_d_ingest_idempotency_isolation_and_stale_cleanup(self):
        rid_a = self._upload_pdf(
            [
                "Thermodynamics Zeroth Law defines thermal equilibrium.",
                "First Law states conservation of internal energy dU = dQ - dW.",
                "Entropy of an isolated system never decreases.",
            ],
            filename="thermo_a.pdf",
        )
        rid_b = self._upload_pdf(
            ["Quantum tunneling allows particles to cross a potential barrier."],
            filename="quantum_b.pdf",
        )

        ing_a1 = self.client.post(f"/api/v1/resources/{rid_a}/ingest")
        self.assertEqual(ing_a1.status_code, 200, ing_a1.text)
        count_a1 = ing_a1.json()["stages"]["indexing"]["indexed_count"]
        self.assertEqual(count_qdrant_points(rid_a), count_a1)

        first_cid = self.client.get(f"/api/v1/resources/{rid_a}/chunks").json()["chunks"][0]["chunk_id"]
        self.assertEqual(deterministic_point_id(first_cid), str(uuid5(NAMESPACE_URL, first_cid)))

        # Idempotent re-ingest
        ing_a2 = self.client.post(f"/api/v1/resources/{rid_a}/ingest")
        self.assertEqual(ing_a2.status_code, 200)
        self.assertEqual(ing_a2.json()["stages"]["indexing"]["stale_points_removed"], 0)
        self.assertEqual(count_qdrant_points(rid_a), count_a1)

        # Ingest B and verify isolation
        ing_b = self.client.post(f"/api/v1/resources/{rid_b}/ingest")
        self.assertEqual(ing_b.status_code, 200)
        count_b = ing_b.json()["stages"]["indexing"]["indexed_count"]

        search_a = self.client.post(
            "/api/v1/search/",
            json={"query": "quantum tunneling potential barrier", "top_k": 5, "resource_id": rid_a},
        )
        self.assertEqual(search_a.status_code, 200)
        self.assertTrue(all(item["resource_id"] == rid_a for item in search_a.json()["results"]))

        search_b = self.client.post(
            "/api/v1/search/",
            json={"query": "quantum tunneling potential barrier", "top_k": 5, "resource_id": rid_b},
        )
        self.assertEqual(search_b.status_code, 200)
        self.assertGreater(search_b.json()["total_results"], 0)
        self.assertIn("quantum tunneling", search_b.json()["results"][0]["text"].lower())

        # Replace A with 1-page PDF and re-ingest -> stale points removed only for A
        (settings.ORIGINALS_DIR / f"{rid_a}.pdf").write_bytes(
            build_pdf_bytes(["Updated single page thermodynamics summary only."])
        )
        ing_a3 = self.client.post(f"/api/v1/resources/{rid_a}/ingest")
        self.assertEqual(ing_a3.status_code, 200)
        self.assertEqual(ing_a3.json()["stages"]["indexing"]["indexed_count"], 1)
        self.assertEqual(ing_a3.json()["stages"]["indexing"]["stale_points_removed"], count_a1 - 1)
        self.assertEqual(count_qdrant_points(rid_a), 1)
        self.assertEqual(count_qdrant_points(rid_b), count_b)
        self.assertEqual(count_qdrant_points(self.fixture_resource_id), self.fixture_chunk_count)

    # ------------------------------------------------------------------
    # E. Retrieval Relevance Assertions on Controlled Fixture
    # ------------------------------------------------------------------
    def test_e_retrieval_returns_expected_relevant_passages(self):
        cases = [
            (
                "What is Ohm's law?",
                1,
                "v = i r",
            ),
            (
                "What is the formula for electrical power using current and resistance?",
                2,
                "p = i^2 r",
            ),
            (
                "Explain the difference between resistance and resistivity.",
                3,
                "intrinsic material property",
            ),
            (
                "Derive the expression for equivalent resistance in series",
                4,
                "req = r1 + r2",
            ),
            (
                "Calculate electrical power in a 100 ohm resistor carrying 2 A current",
                5,
                "400 w",
            ),
        ]

        for query, expected_page, expected_phrase in cases:
            resp = self.client.post(
                "/api/v1/search/",
                json={"query": query, "top_k": 3, "resource_id": self.fixture_resource_id},
            )
            self.assertEqual(resp.status_code, 200, resp.text)
            results = resp.json()["results"]
            self.assertGreater(len(results), 0, f"No results for {query}")
            matched = [
                r for r in results[:2]
                if r["page_number"] == expected_page and expected_phrase in r["text"].lower()
            ]
            self.assertTrue(
                matched,
                f"Expected page {expected_page} containing '{expected_phrase}' in top-2 for '{query}', got {results}",
            )

        empty_resp = self.client.post(
            "/api/v1/search/",
            json={"query": "Ohm's law", "top_k": 3, "resource_id": str(uuid4())},
        )
        self.assertEqual(empty_resp.status_code, 200)
        self.assertEqual(empty_resp.json()["total_results"], 0)
        self.assertEqual(empty_resp.json()["results"], [])

    # ------------------------------------------------------------------
    # F. Mocked Answer Generation & Source-to-Citation Mapping
    # ------------------------------------------------------------------
    def test_f_mocked_answer_generation_and_citation_mapping(self):
        def fake_ollama(prompt: str) -> str:
            self.assertIn("Direct Textbook Evidence", prompt)
            return (
                "**Direct Textbook Evidence**\n"
                "Electric power is given by P = I^2 R and P = V^2 / R [S1] (Page 2).\n\n"
                "**Explanation / Reasoning**\n"
                "For a 100 ohm resistor carrying 2 A, P = 400 W [S2] (Page 5)."
            )

        with patch("backend.services.answer_generation.call_ollama", side_effect=fake_ollama):
            resp = self.client.post(
                "/api/v1/answer/",
                json={
                    "query": "What is the formula for electrical power using current and resistance?",
                    "top_k": 3,
                    "resource_id": self.fixture_resource_id,
                },
            )

        self.assertEqual(resp.status_code, 200, resp.text)
        data = resp.json()
        self.assertTrue(data["grounded"])
        self.assertEqual(data["citation_validation"], "source_markers_validated_only")
        self.assertIn("factual accuracy is not independently verified", data["verification_note"])
        self.assertIn("formula", data["intent"])

        # Verify source-to-citation mapping matches retrieved passages
        sources_by_id = {src["source_id"]: src for src in data["sources"]}
        self.assertIn("S1", sources_by_id)
        self.assertIn("S2", sources_by_id)
        self.assertEqual(sources_by_id["S1"]["page_number"], 2)
        self.assertIn("P = I^2 R", sources_by_id["S1"]["excerpt"])
        self.assertEqual(sources_by_id["S1"]["resource_id"], self.fixture_resource_id)
        self.assertTrue(sources_by_id["S1"]["chunk_id"].startswith(f"{self.fixture_resource_id}-p2-"))

        # Verify settings.OLLAMA_MODEL is reflected dynamically
        orig_model = settings.OLLAMA_MODEL
        try:
            settings.OLLAMA_MODEL = "mistral:custom-test"
            with patch(
                "backend.services.answer_generation.call_ollama",
                return_value="Ohm's law states V = I R [S1] (Page 1).",
            ):
                custom_resp = self.client.post(
                    "/api/v1/answer/",
                    json={"query": "What is Ohm's law?", "top_k": 2, "resource_id": self.fixture_resource_id},
                )
            self.assertEqual(custom_resp.json()["model"], "mistral:custom-test")
        finally:
            settings.OLLAMA_MODEL = orig_model

        # Insufficient evidence (cited and uncited)
        with patch(
            "backend.services.answer_generation.call_ollama",
            return_value="Based on [S1], there is insufficient evidence to answer.",
        ):
            insuff = self.client.post(
                "/api/v1/answer/",
                json={"query": "What is the melting point of tungsten?", "top_k": 2, "resource_id": self.fixture_resource_id},
            )
        self.assertFalse(insuff.json()["grounded"])
        self.assertEqual(insuff.json()["evidence_status"], "insufficient")

        with patch(
            "backend.services.answer_generation.call_ollama",
            return_value="The provided passages do not contain this value.",
        ):
            insuff_uncited = self.client.post(
                "/api/v1/answer/",
                json={"query": "What is the melting point of tungsten?", "top_k": 2, "resource_id": self.fixture_resource_id},
            )
        self.assertFalse(insuff_uncited.json()["grounded"])
        self.assertEqual(insuff_uncited.json()["citation_validation"], "insufficient_evidence")

        # Invalid citation [S99] rejected
        with patch(
            "backend.services.answer_generation.call_ollama",
            return_value="V = I R [S99].",
        ):
            bad_cite = self.client.post(
                "/api/v1/answer/",
                json={"query": "What is Ohm's law?", "top_k": 2, "resource_id": self.fixture_resource_id},
            )
        self.assertFalse(bad_cite.json()["grounded"])
        self.assertEqual(bad_cite.json()["citation_validation"], "failed")

    # ------------------------------------------------------------------
    # G. Error Handling, Concurrency & Ingestion Without Ollama
    # ------------------------------------------------------------------
    def test_g_error_handling_security_and_concurrency(self):
        for bad_id in ("bad id!", "foo..bar", "a" * 80):
            self.assertEqual(self.client.get(f"/api/v1/resources/{bad_id}").status_code, 400)

        rid = self._upload_pdf(["Sample page text for error handling."])
        self.assertEqual(self.client.post(f"/api/v1/resources/{rid}/embed").status_code, 404)
        self.assertEqual(self.client.post(f"/api/v1/resources/{rid}/index").status_code, 404)

        (settings.PROCESSED_DIR / f"{rid}.json").write_text("{bad", encoding="utf-8")
        self.assertEqual(self.client.post(f"/api/v1/resources/{rid}/chunk").status_code, 422)

        (settings.PROCESSED_DIR / f"{rid}_chunks.json").write_text("{bad", encoding="utf-8")
        self.assertEqual(self.client.get(f"/api/v1/resources/{rid}/chunks").status_code, 422)
        self.assertEqual(self.client.post(f"/api/v1/resources/{rid}/embed").status_code, 422)

        (settings.PROCESSED_DIR / f"{rid}_embeddings.json").write_text("{bad", encoding="utf-8")
        self.assertEqual(self.client.post(f"/api/v1/resources/{rid}/index").status_code, 422)

        blank_rid = self._upload_pdf([""], filename="blank.pdf")
        self.assertEqual(self.client.post(f"/api/v1/resources/{blank_rid}/ingest").status_code, 422)

        (settings.ORIGINALS_DIR / f"{rid}.pdf").write_bytes(b"%PDF-1.4\ncorrupted")
        self.assertEqual(self.client.post(f"/api/v1/resources/{rid}/ingest").status_code, 422)

        (settings.ORIGINALS_DIR / f"{rid}.pdf").unlink(missing_ok=True)
        self.assertEqual(self.client.post(f"/api/v1/resources/{rid}/ingest").status_code, 404)

        # Ingestion and search succeed even when Ollama is completely unavailable
        with patch(
            "urllib.request.urlopen",
            side_effect=urllib.error.URLError("connection refused"),
        ):
            ing_ok_rid = self._upload_pdf(["Superconductivity has zero electrical resistance below Tc."])
            self.assertEqual(self.client.post(f"/api/v1/resources/{ing_ok_rid}/ingest").status_code, 200)
            self.assertEqual(
                self.client.post(
                    "/api/v1/search/",
                    json={"query": "zero electrical resistance", "top_k": 2, "resource_id": ing_ok_rid},
                ).status_code,
                200,
            )
            ans_fail = self.client.post(
                "/api/v1/answer/",
                json={"query": "What is superconductivity?", "top_k": 2, "resource_id": ing_ok_rid},
            )
            self.assertEqual(ans_fail.status_code, 503)
            self.assertIn("Ollama unavailable", ans_fail.json()["detail"])

        # Concurrent searches do not trigger Qdrant local lock errors
        def _do_search(q: str):
            return self.client.post(
                "/api/v1/search/",
                json={"query": q, "top_k": 2, "resource_id": self.fixture_resource_id},
            )

        with ThreadPoolExecutor(max_workers=4) as pool:
            responses = list(
                pool.map(
                    _do_search,
                    [
                        "Ohm's law",
                        "electric power formula",
                        "resistance and resistivity",
                        "series equivalent resistance",
                    ],
                )
            )
        for r in responses:
            self.assertEqual(r.status_code, 200, r.text)
            self.assertGreater(r.json()["total_results"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
