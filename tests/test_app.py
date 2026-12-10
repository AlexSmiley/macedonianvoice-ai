import shutil
import unittest

from fastapi.testclient import TestClient

from app import app

client = TestClient(app)


class AppTest(unittest.TestCase):
    def test_index(self):
        self.assertIn("MacedonianVoice", client.get("/").text)

    def test_annotate(self):
        body = client.post("/annotate", json={"text": "Не го знам"}).json()
        self.assertEqual(body["stressed"], "не́ го знам")

    def test_rejects_empty(self):
        self.assertEqual(client.post("/analyze", json={"text": ""}).status_code, 422)

    @unittest.skipUnless(shutil.which("espeak-ng"), "espeak-ng not installed")
    def test_synthesize_both_modes(self):
        for mode in ("frontend", "espeak"):
            response = client.post("/synthesize", json={"text": "Македонски јазик", "mode": mode})
            self.assertEqual(response.status_code, 200, mode)
            self.assertEqual(response.content[:4], b"RIFF")


if __name__ == "__main__":
    unittest.main()


class NeuralModeTest(unittest.TestCase):
    def test_without_a_voice_explains_what_to_set(self):
        import os
        os.environ.pop("VOICE_MODEL", None)
        response = client.post("/synthesize", json={"text": "Добар ден", "mode": "neural"})
        self.assertEqual(response.status_code, 503)
        self.assertIn("VOICE_MODEL", response.json()["detail"])

    def test_with_a_trained_voice(self):
        import os
        model = os.environ.get("TEST_VOICE_MODEL")
        if not model:
            self.skipTest("set TEST_VOICE_MODEL to a trained Piper .onnx voice to run this")
        os.environ["VOICE_MODEL"] = model
        try:
            response = client.post("/synthesize", json={"text": "Не го знам.", "mode": "neural"})
        finally:
            os.environ.pop("VOICE_MODEL")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.content[:4], b"RIFF")
