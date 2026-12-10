import json
import os
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient


class ReviewAppTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        folder = Path(self.tmp.name) / "prepared_a"
        folder.mkdir()
        (folder / "a_0.wav").write_bytes(b"RIFF....WAVE")
        (Path(self.tmp.name) / "secret.txt").write_text("private")
        segments = [
            {"audio": "a_0.wav", "start": 0.0, "end": 60.0, "text": "Нашата цел је.", "reviewed": False,
             "foreign_letters": [], "suspect_words": [{"word": "је", "standard": "е", "reason": "Serbian"}]},
            {"audio": "a_1.wav", "start": 60.0, "end": 66.0, "text": "ћерка", "reviewed": False,
             "foreign_letters": ["ћ"], "suspect_words": []},
        ]
        self.path = folder / "a.transcribed.json"
        self.path.write_text(json.dumps({"segments": segments}, ensure_ascii=False), encoding="utf-8")
        os.environ["REVIEW_DIR"] = self.tmp.name
        from review_app import app
        self.client = TestClient(app)

    def tearDown(self):
        os.environ.pop("REVIEW_DIR", None)
        self.tmp.cleanup()

    def saved(self):
        return json.loads(self.path.read_text(encoding="utf-8"))["segments"]

    def test_list_and_open(self):
        files = self.client.get("/api/manifests").json()
        self.assertEqual((files[0]["id"], files[0]["segments"], files[0]["flagged"]), ("prepared_a", 2, 2))
        rows = self.client.get("/api/manifests/prepared_a").json()
        self.assertEqual(rows[0]["status"], "pending")

    def test_approve_corrected_text(self):
        r = self.client.post("/api/manifests/prepared_a/0", json={"text": "Нашата цел е.", "status": "approved", "speaker": "A"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["suspect_words"], [])
        seg = self.saved()[0]
        self.assertEqual((seg["text"], seg["reviewed"], seg["speaker"]), ("Нашата цел е.", True, "A"))
        self.assertEqual(self.client.get("/api/manifests").json()[0]["approved_minutes"], 1.0)

    def test_cannot_approve_foreign_letters(self):
        r = self.client.post("/api/manifests/prepared_a/1", json={"text": "ћерка", "status": "approved"})
        self.assertEqual(r.status_code, 422)
        self.assertFalse(self.saved()[1]["reviewed"])

    def test_non_macedonian_is_not_training_data(self):
        self.client.post("/api/manifests/prepared_a/0", json={"text": "Нашата цел је.", "status": "non_macedonian"})
        seg = self.saved()[0]
        self.assertEqual((seg["review_status"], seg["reviewed"]), ("non_macedonian", False))

    def test_audio_only_for_listed_clips(self):
        self.assertEqual(self.client.get("/audio/prepared_a/a_0.wav").status_code, 200)
        self.assertEqual(self.client.get("/audio/prepared_a/..%2Fsecret.txt").status_code, 404)
        self.assertEqual(self.client.get("/audio/prepared_a/b.wav").status_code, 404)
        self.assertEqual(self.client.get("/audio/nope/a_0.wav").status_code, 404)


if __name__ == "__main__":
    unittest.main()
