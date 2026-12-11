import unittest

from backend.config import settings
from backend.services.answer_generation import (
    build_grounded_prompt,
    call_ollama,
    check_ollama_status,
)


class TestOllamaLiveSmoke(unittest.TestCase):
    def test_live_ollama_inference_independent_of_db_and_qdrant(self):
        status = check_ollama_status(timeout=3.0)
        if status.get("server_status") != "available":
            self.skipTest(
                f"Ollama server unavailable at {settings.OLLAMA_URL}: "
                f"{status.get('detail', 'connection failed')}"
            )
        if not status.get("model_available"):
            self.skipTest(
                f"Configured model '{settings.OLLAMA_MODEL}' is not installed in Ollama."
            )

        sample_passages = [
            {
                "page_number": 1,
                "passage_type": "definition",
                "unresolved_glyph_count": 0,
                "text": (
                    "Ohm's law states that the voltage V across a conductor is "
                    "directly proportional to the current I flowing through it, "
                    "written as V = I R, provided temperature remains constant."
                ),
            }
        ]
        prompt = build_grounded_prompt("What is Ohm's law?", sample_passages)
        answer = call_ollama(prompt)
        self.assertTrue(answer.strip())
        self.assertIn("[S1]", answer)


if __name__ == "__main__":
    unittest.main(verbosity=2)
