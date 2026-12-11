import json
from pathlib import Path
import shutil
import unittest
from unittest.mock import patch
import urllib.error
from uuid import NAMESPACE_URL, uuid4, uuid5

from fastapi.testclient import TestClient
import pymupdf
from qdrant_client import models

from backend.config import settings
from backend.database import SessionLocal
from backend.main import app
from backend.models import Resource
from backend.services.indexing import delete_resource_points, deterministic_point_id
from backend.services.pdf_processor import normalize_pdf_text
from backend.services.vector_store import COLLECTION_NAME, VECTOR_DIMENSION, qdrant_session

TEXTBOOK_RESOURCE_ID = "52db34dc-13bf-4966-a6e4-1926eceb3f64"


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


class TestSahaBackendComprehensive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.initial_total_points = count_qdrant_points()
        cls.initial_textbook_points = count_qdrant_points(TEXTBOOK_RESOURCE_ID)
        assert cls.initial_textbook_points == 148, (
            f"Expected 148 textbook points before tests, got {cls.initial_textbook_points}"
        )

    def setUp(self):
        self.created_resource_ids: list[str] = []

    def tearDown(self):
        for rid in self.created_resource_ids:
            try:
                delete_resource_points(rid)
            except Exception:
                pass

            db = SessionLocal()
            try:
                row = db.query(Resource).filter(Resource.id == rid).first()
                if row is not None:
                    db.delete(row)
                    db.commit()
            finally:
                db.close()

            for path in [
                settings.ORIGINALS_DIR / f"{rid}.pdf",
                settings.ORIGINALS_DIR / f"{rid}.part",
                settings.PROCESSED_DIR / f"{rid}.json",
                settings.PROCESSED_DIR / f"{rid}_chunks.json",
                settings.PROCESSED_DIR / f"{rid}_embeddings.json",
            ]:
                path.unlink(missing_ok=True)

    @classmethod
    def tearDownClass(cls):
        cls.client.close()
        final_textbook_points = count_qdrant_points(TEXTBOOK_RESOURCE_ID)
        final_total_points = count_qdrant_points()
        assert final_textbook_points == 148, (
            f"Original textbook points changed: {final_textbook_points}"
        )
        assert final_total_points == cls.initial_total_points, (
            f"Total Qdrant points leaked: before={cls.initial_total_points}, after={final_total_points}"
        )

    def _upload_test_pdf(self, pages_text: list[str], filename: str = "test_notes.pdf") -> str:
        pdf_bytes = build_pdf_bytes(pages_text)
        response = self.client.post(
            "/api/v1/resources/",
            files={"file": (filename, pdf_bytes, "application/pdf")},
        )
        self.assertEqual(response.status_code, 201, response.text)
        rid = response.json()["resource"]["id"]
        self.created_resource_ids.append(rid)
        return rid

    # ------------------------------------------------------------------
    # A. Application & Health
    # ------------------------------------------------------------------
    def test_a_app_startup_routes_and_health(self):
        root_resp = self.client.get("/")
        self.assertEqual(root_resp.status_code, 200)
        self.assertEqual(root_resp.json()["status"], "running")

        health_resp = self.client.get("/health")
        self.assertEqual(health_resp.status_code, 200)
        self.assertEqual(
            health_resp.json(),
            {
                "status": "healthy",
                "application": settings.APP_NAME,
                "database": "connected",
            },
        )

        paths = set(app.openapi()["paths"].keys())
        expected_paths = {
            "/",
            "/health",
            "/api/v1/resources/",
            "/api/v1/resources/{resource_id}",
            "/api/v1/resources/{resource_id}/download",
            "/api/v1/resources/{resource_id}/process",
            "/api/v1/resources/{resource_id}/chunk",
            "/api/v1/resources/{resource_id}/chunks",
            "/api/v1/resources/{resource_id}/embed",
            "/api/v1/resources/{resource_id}/index",
            "/api/v1/resources/{resource_id}/ingest",
            "/api/v1/search/",
            "/api/v1/answer/",
        }
        self.assertTrue(expected_paths.issubset(paths))

    def test_a_health_reports_db_disconnect(self):
        with patch("sqlalchemy.orm.Session.execute", side_effect=RuntimeError("db down")):
            resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 503)
        self.assertEqual(resp.json()["database"], "disconnected")

    # ------------------------------------------------------------------
    # B. Resource Management
    # ------------------------------------------------------------------
    def test_b_upload_metadata_download_and_validation(self):
        pages = [
            "Capacitors store energy in an electric field. Capacitance C = Q / V.",
            "Inductors store energy in a magnetic field. Inductance is measured in Henry.",
        ]
        rid = self._upload_test_pdf(pages, filename="circuits_intro.pdf")

        meta_resp = self.client.get(f"/api/v1/resources/{rid}")
        self.assertEqual(meta_resp.status_code, 200)
        meta = meta_resp.json()
        self.assertEqual(meta["id"], rid)
        self.assertEqual(meta["filename"], "circuits_intro.pdf")
        self.assertGreater(meta["size_bytes"], 0)

        list_resp = self.client.get("/api/v1/resources/")
        self.assertEqual(list_resp.status_code, 200)
        self.assertTrue(any(item["id"] == rid for item in list_resp.json()["resources"]))

        dl_resp = self.client.get(f"/api/v1/resources/{rid}/download")
        self.assertEqual(dl_resp.status_code, 200)
        self.assertEqual(dl_resp.headers["content-type"], "application/pdf")
        self.assertTrue(dl_resp.content.startswith(b"%PDF-"))

        # Reject invalid extension
        bad_ext = self.client.post(
            "/api/v1/resources/",
            files={"file": ("notes.txt", b"%PDF-1.4 fake", "text/plain")},
        )
        self.assertEqual(bad_ext.status_code, 400)

        # Reject invalid PDF header
        bad_hdr = self.client.post(
            "/api/v1/resources/",
            files={"file": ("fake.pdf", b"not a pdf at all", "application/pdf")},
        )
        self.assertEqual(bad_hdr.status_code, 400)

        # Reject oversized upload using patched limit
        with patch("backend.api.resources.MAX_FILE_SIZE", 32):
            too_big = self.client.post(
                "/api/v1/resources/",
                files={"file": ("big.pdf", build_pdf_bytes(["Hello world"]), "application/pdf")},
            )
        self.assertEqual(too_big.status_code, 413)

        # Reject missing resource
        missing_resp = self.client.get(f"/api/v1/resources/{uuid4()}")
        self.assertEqual(missing_resp.status_code, 404)

    # ------------------------------------------------------------------
    # C. Processing, Chunking, Embedding (step-by-step endpoints)
    # ------------------------------------------------------------------
    def test_c_step_by_step_processing_chunking_embedding(self):
        long_para = " ".join(["Kirchhoff current law states algebraic sum of currents at a node is zero."] * 18)
        pages = [
            f"Page one introduction.\n\n{long_para}",
            "Page two formula.\nElectric power is given by P = I^2 R and P = V^2 / R.",
        ]
        rid = self._upload_test_pdf(pages, filename="kirchhoff.pdf")

        proc_resp = self.client.post(f"/api/v1/resources/{rid}/process")
        self.assertEqual(proc_resp.status_code, 200, proc_resp.text)
        proc_data = proc_resp.json()["resource"]
        self.assertEqual(proc_data["total_pages"], 2)
        self.assertEqual(proc_data["pages_with_text"], 2)
        self.assertEqual(proc_data["normalization_method"], "general_text_normalization_v1")

        # Verify normalization works for general documents and preserves textbook symbol map
        self.assertEqual(normalize_pdf_text("Line1\r\nLine2   \n\n\n\nLine3\x00", rid), "Line1\nLine2\n\nLine3")
        self.assertEqual(normalize_pdf_text("\uf03d", TEXTBOOK_RESOURCE_ID), "=")

        chunk_resp = self.client.post(f"/api/v1/resources/{rid}/chunk")
        self.assertEqual(chunk_resp.status_code, 200, chunk_resp.text)
        chunk_summary = chunk_resp.json()
        self.assertEqual(chunk_summary["total_pages"], 2)
        self.assertGreaterEqual(chunk_summary["total_chunks"], 2)

        chunks_get = self.client.get(f"/api/v1/resources/{rid}/chunks")
        self.assertEqual(chunks_get.status_code, 200)
        chunks_payload = chunks_get.json()
        self.assertEqual(chunks_payload["content_analysis_version"], "1.2")
        self.assertIn("content_features", chunks_payload["chunks"][0])

        embed_resp = self.client.post(f"/api/v1/resources/{rid}/embed")
        self.assertEqual(embed_resp.status_code, 200, embed_resp.text)
        embed_summary = embed_resp.json()
        self.assertEqual(embed_summary["embedding_dimension"], VECTOR_DIMENSION)
        self.assertEqual(embed_summary["total_embeddings"], chunk_summary["total_chunks"])

        index_resp = self.client.post(f"/api/v1/resources/{rid}/index")
        self.assertEqual(index_resp.status_code, 200, index_resp.text)
        index_summary = index_resp.json()
        self.assertEqual(index_summary["indexed_count"], embed_summary["total_embeddings"])
        self.assertEqual(index_summary["vector_dimension"], 384)
        self.assertEqual(index_summary["distance"], "Cosine")

    # ------------------------------------------------------------------
    # D. Indexing, Idempotency, Resource Isolation, Stale Point Cleanup
    # ------------------------------------------------------------------
    def test_d_ingest_idempotency_isolation_and_stale_cleanup(self):
        rid_a = self._upload_test_pdf(
            [
                "Thermodynamics Zeroth Law defines thermal equilibrium between two systems.",
                "First Law of Thermodynamics states conservation of internal energy dU = dQ - dW.",
                "Entropy of an isolated system never decreases in a spontaneous process.",
            ],
            filename="thermo_a.pdf",
        )
        rid_b = self._upload_test_pdf(
            [
                "Quantum tunneling allows particles to pass through a potential barrier.",
            ],
            filename="quantum_b.pdf",
        )

        ingest_a1 = self.client.post(f"/api/v1/resources/{rid_a}/ingest")
        self.assertEqual(ingest_a1.status_code, 200, ingest_a1.text)
        report_a1 = ingest_a1.json()
        self.assertEqual(report_a1["status"], "completed")
        self.assertTrue(report_a1["searchable"])
        count_a1 = report_a1["stages"]["indexing"]["indexed_count"]
        self.assertEqual(count_qdrant_points(rid_a), count_a1)

        # Deterministic UUID5 check
        chunks_a = self.client.get(f"/api/v1/resources/{rid_a}/chunks").json()["chunks"]
        first_cid = chunks_a[0]["chunk_id"]
        self.assertEqual(deterministic_point_id(first_cid), str(uuid5(NAMESPACE_URL, first_cid)))

        # Idempotent re-ingest
        ingest_a2 = self.client.post(f"/api/v1/resources/{rid_a}/ingest")
        self.assertEqual(ingest_a2.status_code, 200, ingest_a2.text)
        self.assertEqual(ingest_a2.json()["stages"]["indexing"]["stale_points_removed"], 0)
        self.assertEqual(count_qdrant_points(rid_a), count_a1)

        # Ingest resource B and verify isolation
        ingest_b = self.client.post(f"/api/v1/resources/{rid_b}/ingest")
        self.assertEqual(ingest_b.status_code, 200, ingest_b.text)
        count_b = ingest_b.json()["stages"]["indexing"]["indexed_count"]
        self.assertEqual(count_qdrant_points(rid_b), count_b)

        search_a = self.client.post(
            "/api/v1/search/",
            json={"query": "quantum tunneling potential barrier", "top_k": 5, "resource_id": rid_a},
        )
        self.assertEqual(search_a.status_code, 200)
        for item in search_a.json()["results"]:
            self.assertEqual(item["resource_id"], rid_a)

        search_b = self.client.post(
            "/api/v1/search/",
            json={"query": "quantum tunneling potential barrier", "top_k": 5, "resource_id": rid_b},
        )
        self.assertEqual(search_b.status_code, 200)
        self.assertGreater(search_b.json()["total_results"], 0)
        self.assertEqual(search_b.json()["results"][0]["resource_id"], rid_b)

        # Replace resource A's PDF with a 1-page PDF and re-ingest -> stale points removed ONLY for A
        (settings.ORIGINALS_DIR / f"{rid_a}.pdf").write_bytes(
            build_pdf_bytes(["Updated single page thermodynamics summary only."])
        )
        ingest_a3 = self.client.post(f"/api/v1/resources/{rid_a}/ingest")
        self.assertEqual(ingest_a3.status_code, 200, ingest_a3.text)
        indexing_a3 = ingest_a3.json()["stages"]["indexing"]
        self.assertEqual(indexing_a3["indexed_count"], 1)
        self.assertEqual(indexing_a3["stale_points_removed"], count_a1 - 1)
        self.assertEqual(count_qdrant_points(rid_a), 1)
        self.assertEqual(count_qdrant_points(rid_b), count_b)
        self.assertEqual(count_qdrant_points(TEXTBOOK_RESOURCE_ID), 148)

    # ------------------------------------------------------------------
    # E. Retrieval on Verified Textbook
    # ------------------------------------------------------------------
    def test_e_textbook_retrieval_queries(self):
        queries = [
            "What is the formula for electrical power using current and resistance?",
            "What is Ohm's law?",
            "Explain the difference between resistance and resistivity.",
            "Calculate current when 12 V is applied across 4 ohm resistor",
            "Derive the expression for equivalent resistance in series",
        ]
        for q in queries:
            resp = self.client.post(
                "/api/v1/search/",
                json={"query": q, "top_k": 3, "resource_id": TEXTBOOK_RESOURCE_ID},
            )
            self.assertEqual(resp.status_code, 200, resp.text)
            body = resp.json()
            self.assertGreater(body["total_results"], 0, f"No results for: {q}")
            for hit in body["results"]:
                self.assertEqual(hit["resource_id"], TEXTBOOK_RESOURCE_ID)

        empty_resp = self.client.post(
            "/api/v1/search/",
            json={"query": "Ohm's law voltage current", "top_k": 3, "resource_id": str(uuid4())},
        )
        self.assertEqual(empty_resp.status_code, 200)
        self.assertEqual(empty_resp.json()["total_results"], 0)
        self.assertEqual(empty_resp.json()["results"], [])

    # ------------------------------------------------------------------
    # F. Answer Generation Quality & Citation Validation (mocked Ollama)
    # ------------------------------------------------------------------
    def test_f_answer_generation_and_citations(self):
        sample_queries = [
            ("What is the formula for electrical power using current and resistance?", "formula"),
            ("What is Ohm's law?", "definition"),
            ("Explain the difference between resistance and resistivity.", "comparison"),
            ("Calculate power of a 100 ohm resistor carrying 2 A current", "calculation"),
        ]

        for query, expected_intent in sample_queries:
            with patch(
                "backend.services.answer_generation.call_ollama",
                return_value="**Direct Textbook Evidence**\nSupported statement from textbook [S1] (Page 1).\n\n**Explanation / Reasoning**\nClear explanation [S1].",
            ) as mock_ollama:
                resp = self.client.post(
                    "/api/v1/answer/",
                    json={"query": query, "top_k": 3, "resource_id": TEXTBOOK_RESOURCE_ID},
                )
            self.assertEqual(resp.status_code, 200, resp.text)
            data = resp.json()
            self.assertTrue(data["grounded"])
            self.assertEqual(data["citation_validation"], "source_markers_validated_only")
            self.assertIn(expected_intent, data["intent"])
            self.assertIn("factual accuracy is not independently verified", data["verification_note"])
            self.assertGreater(len(data["sources"]), 0)
            prompt_sent = mock_ollama.call_args[0][0]
            self.assertIn("Direct Textbook Evidence", prompt_sent)

        # Insufficient evidence (with citation)
        with patch(
            "backend.services.answer_generation.call_ollama",
            return_value="Based on the provided passages [S1] (Page 1), there is insufficient evidence to answer this question.",
        ):
            insuff_resp = self.client.post(
                "/api/v1/answer/",
                json={"query": "What is the melting point of tungsten?", "top_k": 2, "resource_id": TEXTBOOK_RESOURCE_ID},
            )
        self.assertEqual(insuff_resp.status_code, 200)
        self.assertFalse(insuff_resp.json()["grounded"])
        self.assertEqual(insuff_resp.json()["evidence_status"], "insufficient")

        # Insufficient evidence (without citation marker)
        with patch(
            "backend.services.answer_generation.call_ollama",
            return_value="The provided passages do not contain information about this topic.",
        ):
            insuff_uncited = self.client.post(
                "/api/v1/answer/",
                json={"query": "What is the melting point of tungsten?", "top_k": 2, "resource_id": TEXTBOOK_RESOURCE_ID},
            )
        self.assertEqual(insuff_uncited.status_code, 200)
        self.assertFalse(insuff_uncited.json()["grounded"])
        self.assertEqual(insuff_uncited.json()["citation_validation"], "insufficient_evidence")

        # Invalid citation marker [S99]
        with patch(
            "backend.services.answer_generation.call_ollama",
            return_value="The formula is P = I^2 R [S99].",
        ):
            bad_cite = self.client.post(
                "/api/v1/answer/",
                json={"query": "What is Ohm's law?", "top_k": 2, "resource_id": TEXTBOOK_RESOURCE_ID},
            )
        self.assertEqual(bad_cite.status_code, 200)
        self.assertFalse(bad_cite.json()["grounded"])
        self.assertEqual(bad_cite.json()["citation_validation"], "failed")

        # Empty retrieval -> no_passages
        no_hit = self.client.post(
            "/api/v1/answer/",
            json={"query": "What is Ohm's law?", "top_k": 2, "resource_id": str(uuid4())},
        )
        self.assertEqual(no_hit.status_code, 200)
        self.assertFalse(no_hit.json()["grounded"])
        self.assertEqual(no_hit.json()["citation_validation"], "no_passages")

    # ------------------------------------------------------------------
    # G. Error Handling
    # ------------------------------------------------------------------
    def test_g_error_handling_and_security(self):
        # Path traversal / invalid resource_id
        for bad_id in ("bad id!", "foo..bar", "a" * 80):
            r = self.client.get(f"/api/v1/resources/{bad_id}")
            self.assertEqual(r.status_code, 400)

        # Missing prerequisite stage files
        rid = self._upload_test_pdf(["Sample page text for error tests."])
        self.assertEqual(self.client.post(f"/api/v1/resources/{rid}/embed").status_code, 404)
        self.assertEqual(self.client.post(f"/api/v1/resources/{rid}/index").status_code, 404)

        # Corrupted JSON handling
        (settings.PROCESSED_DIR / f"{rid}.json").write_text("{corrupt json", encoding="utf-8")
        self.assertEqual(self.client.post(f"/api/v1/resources/{rid}/chunk").status_code, 422)

        (settings.PROCESSED_DIR / f"{rid}_chunks.json").write_text("{corrupt json", encoding="utf-8")
        self.assertEqual(self.client.get(f"/api/v1/resources/{rid}/chunks").status_code, 422)
        self.assertEqual(self.client.post(f"/api/v1/resources/{rid}/embed").status_code, 422)

        (settings.PROCESSED_DIR / f"{rid}_embeddings.json").write_text("{corrupt json", encoding="utf-8")
        self.assertEqual(self.client.post(f"/api/v1/resources/{rid}/index").status_code, 422)

        # Empty-text / image-only PDF handling
        blank_rid = self._upload_test_pdf([""], filename="blank.pdf")
        blank_ingest = self.client.post(f"/api/v1/resources/{blank_rid}/ingest")
        self.assertEqual(blank_ingest.status_code, 422)

        # Corrupted PDF bytes on disk
        (settings.ORIGINALS_DIR / f"{rid}.pdf").write_bytes(b"%PDF-1.4\ncorrupted-bytes")
        self.assertEqual(self.client.post(f"/api/v1/resources/{rid}/ingest").status_code, 422)

        # Missing PDF on disk
        (settings.ORIGINALS_DIR / f"{rid}.pdf").unlink(missing_ok=True)
        self.assertEqual(self.client.post(f"/api/v1/resources/{rid}/ingest").status_code, 404)

        # Embedding runtime failure -> 503 clean message, unexpected error -> 500 clean message
        rid2 = self._upload_test_pdf(["Valid text for mocked embedding failure."])
        with patch("backend.api.ingestion.generate_embeddings", side_effect=RuntimeError("onnx failure")):
            emb_fail = self.client.post(f"/api/v1/resources/{rid2}/ingest")
        self.assertEqual(emb_fail.status_code, 503)
        self.assertNotIn("Traceback", emb_fail.text)

        with patch("backend.api.ingestion.generate_embeddings", side_effect=OSError("disk error")):
            unexpected_fail = self.client.post(f"/api/v1/resources/{rid2}/ingest")
        self.assertEqual(unexpected_fail.status_code, 500)
        self.assertEqual(unexpected_fail.json()["detail"], "Resource ingestion failed.")
        self.assertNotIn("Traceback", unexpected_fail.text)

        # Concurrent search requests do not trigger Qdrant local lock errors
        from concurrent.futures import ThreadPoolExecutor

        def _do_search(q: str):
            return self.client.post(
                "/api/v1/search/",
                json={"query": q, "top_k": 2, "resource_id": TEXTBOOK_RESOURCE_ID},
            )

        with ThreadPoolExecutor(max_workers=4) as pool:
            responses = list(
                pool.map(
                    _do_search,
                    [
                        "Ohm's law",
                        "electric power formula",
                        "resistance and resistivity",
                        "series circuit current",
                    ],
                )
            )
        for resp in responses:
            self.assertEqual(resp.status_code, 200, resp.text)
            self.assertGreater(resp.json()["total_results"], 0)

        # Qdrant failure -> 503 clean message
        with patch(
            "backend.services.semantic_search.qdrant_session",
            side_effect=RuntimeError("Vector database is currently locked by another process."),
        ):
            q_fail = self.client.post(
                "/api/v1/search/",
                json={"query": "Ohm's law", "top_k": 3},
            )
        self.assertEqual(q_fail.status_code, 503)

        # Ollama unavailable -> 503 clean message
        with patch(
            "urllib.request.urlopen",
            side_effect=urllib.error.URLError("connection refused"),
        ):
            o_fail = self.client.post(
                "/api/v1/answer/",
                json={"query": "What is Ohm's law?", "top_k": 2, "resource_id": TEXTBOOK_RESOURCE_ID},
            )
        self.assertEqual(o_fail.status_code, 503)
        self.assertIn("Ollama unavailable", o_fail.json()["detail"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
