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
