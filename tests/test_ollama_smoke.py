import os
import unittest

from backend.services.answer_generation import check_ollama_status, generate_grounded_answer


class TestOllamaLiveSmoke(unittest.TestCase):
    @unittest.skipUnless(
        os.getenv("RUN_OLLAMA_SMOKE") == "1",
        "Set RUN_OLLAMA_SMOKE=1 to run live Ollama inference smoke test.",
    )
    def test_live_ollama_status_and_generation(self):
        status = check_ollama_status(timeout=3.0)
        self.assertEqual(status["status"], "available", f"Ollama unavailable: {status}")
        self.assertTrue(
            status["model_available"],
            f"Configured model {status['configured_model']} is not pulled in Ollama.",
        )

        result = generate_grounded_answer("What is Ohm's law?", top_k=3)
        self.assertIn("answer", result)
        self.assertIn("citation_validation", result)


if __name__ == "__main__":
    unittest.main(verbosity=2)
