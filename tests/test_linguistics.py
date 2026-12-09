import unittest
from linguistics import analyze, IPA

class LinguisticsTest(unittest.TestCase):
    def test_alphabet(self):
        self.assertEqual(len(IPA),31)
    def test_stress(self):
        self.assertEqual(analyze("Македонски")[0]["stress_vowel_index"],1)
    def test_empty(self):
        self.assertEqual(analyze("!"),[])
    def test_unverified(self):
        self.assertEqual(analyze("книга")[0]["status"],"heuristic_unverified")
