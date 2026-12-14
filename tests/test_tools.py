import json
import tempfile
import unittest
from pathlib import Path

from tools.export_dataset import main as export
from tools.prepare_audio import plan_clips

SR = 100  # one sample per 10 ms keeps the numbers readable


class PlanClipsTest(unittest.TestCase):
    def test_merges_short_pauses(self):
        clips = plan_clips([(0, 200), (220, 400)], SR, min_len=1, max_len=12, max_gap=0.35)
        self.assertEqual(clips, [(0, 400)])

    def test_long_pause_starts_new_clip(self):
        clips = plan_clips([(0, 200), (300, 500)], SR, min_len=1, max_len=12, max_gap=0.35)
        self.assertEqual(clips, [(0, 200), (300, 500)])

    def test_drops_too_short(self):
        self.assertEqual(plan_clips([(0, 50)], SR, min_len=1, max_len=12, max_gap=0.35), [])

    def test_splits_long_interval_at_quietest_frame(self):
        from tools import prepare_audio
        hop = prepare_audio.HOP
        sr = hop  # one RMS frame per second
        rms = [1.0] * 30
        rms[7] = 0.0
        clips = plan_clips([(0, 30 * sr)], sr, min_len=2, max_len=12, max_gap=0, rms=rms)
        self.assertEqual(clips[0], (0, 7 * sr))
        self.assertTrue(all((b - a) / sr <= 12 for a, b in clips))


    def test_zero_min_length_terminates(self):
        clips = plan_clips([(0, 24000 * 30)], 24000, 0, 12, 0.35, rms=[0.0] + [1.0] * 3000)
        self.assertTrue(all(b > a for a, b in clips))
        self.assertEqual(clips[-1][1], 24000 * 30)


class ExportTest(unittest.TestCase):
    def test_refuses_serbian_letters(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            segments = [{"audio": "a_0.wav", "source": "a.wav", "text": "ћерка", "reviewed": True}]
            (tmp / "m.json").write_text(json.dumps({"segments": segments}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Serbian"):
                export([str(tmp / "m.json"), "--out", str(tmp / "out")])

    def test_refuses_serbian_words(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            segments = [{"audio": "a_0.wav", "source": "a.wav", "text": "Они што доцнат", "reviewed": True}]
            (tmp / "m.json").write_text(json.dumps({"segments": segments}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "оние"):
                export([str(tmp / "m.json"), "--out", str(tmp / "out")])

    def test_skips_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            segments = [
                {"audio": "a_0.wav", "source": "a.wav", "text": "Добар ден.", "reviewed": True,
                 "review_status": "approved"},
                {"audio": "a_1.wav", "source": "a.wav", "text": "друг говорител", "reviewed": True,
                 "review_status": "rejected"},
            ]
            (tmp / "m.json").write_text(json.dumps({"segments": segments}), encoding="utf-8")
            export([str(tmp / "m.json"), "--out", str(tmp / "out")])
            train = (tmp / "out" / "train.txt").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(train), 1)
        self.assertIn("Добар ден.", train[0])

    def test_only_reviewed_and_split_by_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            segments = [
                {"audio": "a_0.wav", "source": "a.wav", "text": "Не го знам.", "reviewed": True},
                {"audio": "a_1.wav", "source": "a.wav", "text": "непроверено", "reviewed": False},
                {"audio": "b_0.wav", "source": "b.wav", "text": "Македонски јазик", "reviewed": True},
            ]
            (tmp / "m.json").write_text(json.dumps({"segments": segments}), encoding="utf-8")
            segments[2].pop("source")  # an older manifest: source falls back to the manifest name "b"
            (tmp / "b.json").write_text(json.dumps({"segments": [segments.pop()]}), encoding="utf-8")
            (tmp / "m.json").write_text(json.dumps({"segments": segments}), encoding="utf-8")
            export([str(tmp / "m.json"), str(tmp / "b.json"), "--out", str(tmp / "out"), "--val-sources", "b.wav"])
            train = (tmp / "out" / "train.txt").read_text(encoding="utf-8").splitlines()
            val = (tmp / "out" / "val.txt").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(train), 1)
        self.assertEqual(train[0].split("|")[1:], ["Не го знам.", "не́ го знам.", "nˈɛɡɔznam."])
        self.assertEqual(len(val), 1)
        self.assertIn("маке́донски ја́зик", val[0])


if __name__ == "__main__":
    unittest.main()


class TranscribeHelpersTest(unittest.TestCase):
    def test_write_json_is_atomic(self):
        from tools.transcribe import write_json
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.partial.json"
            write_json(path, {"segments": [1]})
            write_json(path, {"segments": [1, 2]})
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"segments": [1, 2]})
            self.assertEqual([p.name for p in Path(tmp).iterdir()], ["m.partial.json"])


class PiperExportTest(unittest.TestCase):
    def test_piper_folder_and_speaker_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for name in ("a_0.wav", "a_1.wav", "b_0.wav"):
                (tmp / name).write_bytes(b"RIFF")
            segments = [
                {"audio": "a_0.wav", "source": "a.wav", "text": "Не го знам.", "reviewed": True, "speaker": "Ана"},
                {"audio": "a_1.wav", "source": "a.wav", "text": "Прст.", "reviewed": True, "speaker_auto": "S2"},
                {"audio": "b_0.wav", "source": "b.wav", "text": "Ѓорѓи ќе дојде.", "reviewed": True, "speaker": "Ана"},
            ]
            (tmp / "m.json").write_text(json.dumps({"segments": segments}), encoding="utf-8")
            out = tmp / "out"
            export([str(tmp / "m.json"), "--out", str(out), "--format", "piper", "--speaker", "Ана",
                    "--val-sources", "b.wav"])
            self.assertEqual((out / "metadata.csv").read_text(encoding="utf-8"), "a_0.wav|nˈɛɡɔznam.\n")
            self.assertEqual((out / "metadata_val.csv").read_text(encoding="utf-8"), "b_0.wav|ɟˈɔrɟi cɛ dˈɔjdɛ.\n")
            self.assertEqual(sorted(p.name for p in (out / "wavs").iterdir()), ["a_0.wav", "b_0.wav"])
            self.assertIn("не́ го знам.", (out / "transcripts.tsv").read_text(encoding="utf-8"))
