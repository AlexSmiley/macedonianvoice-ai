import unittest

from linguistics import IPA, analyze, annotate, normalize, number_to_words, to_espeak, to_ipa


def stress(text):
    return [(w["word"], w["stress_vowel_index"]) for w in analyze(text)]


class AlphabetTest(unittest.TestCase):
    def test_alphabet(self):
        self.assertEqual(len(IPA), 31)

    def test_empty(self):
        self.assertEqual(analyze("!"), [])

    def test_latin_is_unsupported(self):
        self.assertEqual(analyze("hello")[0]["status"], "unsupported")


class StressTest(unittest.TestCase):
    def test_lexicon(self):
        self.assertEqual(analyze("Македонски")[0]["stress_vowel_index"], 1)
        self.assertEqual(analyze("Македонски")[0]["status"], "seed_lexicon")

    def test_antepenultimate_rule(self):
        self.assertEqual(stress("Македонија"), [("македонија", 2)])
        self.assertEqual(analyze("книга")[0]["status"], "heuristic_unverified")
        self.assertEqual(stress("книга"), [("книга", 0)])

    def test_lexicon_exception(self):
        self.assertEqual(annotate("литература"), "литерату́ра")

    def test_explicit_mark_overrides(self):
        word = analyze("лите́ратура")[0]
        self.assertEqual((word["stress_vowel_index"], word["status"]), (1, "explicit_mark"))

    def test_syllabic_r(self):
        self.assertEqual(analyze("прст")[0]["syllables"], 1)
        self.assertEqual(stress("прстен"), [("прстен", 0)])
        self.assertEqual(analyze("црвен")[0]["syllables"], 2)
        self.assertEqual(analyze("рака")[0]["syllables"], 2)

    def test_accentual_units(self):
        self.assertEqual(stress("не знам"), [("не", 0), ("знам", None)])
        self.assertEqual(stress("не ми го даде"), [("не", None), ("ми", None), ("го", 0), ("даде", None)])
        self.assertEqual(stress("за мене"), [("за", 0), ("мене", None)])
        self.assertEqual(annotate("ѝ рече"), "ѝ рече")
        self.assertEqual(analyze("ѝ рече")[0]["stress_vowel_index"], 0)

    def test_punctuation_breaks_units(self):
        self.assertEqual(stress("не, знам"), [("не", 0), ("знам", 0)])

    def test_function_words_unstressed(self):
        self.assertEqual(stress("за книга"), [("за", None), ("книга", 0)])
        self.assertEqual(analyze("и")[0]["status"], "function_word")


class PhonologyTest(unittest.TestCase):
    def phonetic(self, text):
        return "".join(analyze(text)[0]["phonetic"])

    def test_final_devoicing(self):
        self.assertEqual(self.phonetic("хлеб"), "xlɛp")
        self.assertEqual(self.phonetic("грозд"), "ɡrɔst")

    def test_regressive_assimilation(self):
        self.assertEqual(self.phonetic("градски"), "ɡratski")
        self.assertEqual(self.phonetic("сватба"), "svadba")
        self.assertEqual(self.phonetic("вторник"), "ftɔrnik")
        self.assertEqual(self.phonetic("свет"), "svɛt")

    def test_preposition_takes_next_voicing(self):
        self.assertEqual(analyze("без бол")[0]["phonetic"][-1], "z")
        self.assertEqual(analyze("од куќа")[0]["phonetic"][-1], "t")

    def test_ipa(self):
        self.assertEqual(to_ipa("Не го знам."), "nˈɛɡɔznam.")


class NumberTest(unittest.TestCase):
    def test_words(self):
        cases = {0: "нула", 5: "пет", 11: "единаесет", 21: "дваесет и еден", 105: "сто и пет",
                 120: "сто и дваесет", 125: "сто дваесет и пет", 1000: "илјада", 1001: "илјада и еден",
                 2026: "две илјади дваесет и шест", 21000: "дваесет и една илјада",
                 1250000: "еден милион двесте и педесет илјади", 2000000: "два милиони"}
        for number, words in cases.items():
            self.assertEqual(number_to_words(number), words, number)

    def test_feminine(self):
        self.assertEqual(number_to_words(22, "f"), "дваесет и две")

    def test_normalize(self):
        self.assertEqual(normalize("Во 2026"), "во две илјади дваесет и шест")
        self.assertEqual(normalize("1.500 луѓе"), "илјада и петстотини луѓе")
        self.assertEqual(normalize("3,5%"), "три запирка пет проценти")
        self.assertEqual(normalize("21%"), "дваесет и еден процент")
        self.assertEqual(normalize("007"), "нула нула седум")

    def test_agreement_with_noun(self):
        self.assertEqual(normalize("21 книга"), "дваесет и една книга")
        self.assertEqual(normalize("1 дете"), "едно дете")
        self.assertEqual(normalize("2 книги"), "две книги")
        self.assertEqual(normalize("22 деца"), "дваесет и две деца")
        self.assertEqual(normalize("2 дена"), "два дена")
        self.assertEqual(normalize("1 ден"), "еден ден")

    def test_year_ordinal(self):
        self.assertEqual(normalize("во 2026 година"), "во две илјади дваесет и шеста година")
        self.assertEqual(normalize("1991 година"), "илјада деветстотини деведесет и прва година")


class EspeakTest(unittest.TestCase):
    def test_units_and_full_vowels(self):
        self.assertEqual(to_espeak("Не го знам."), "[[n'eg%ozn%am]].")
        self.assertEqual(to_espeak("Македонски"), "[[m%ak'ed%onsk%i]]")

    def test_syllabic_r(self):
        self.assertEqual(to_espeak("прст"), "[[p'R-st]]")

    def test_unsupported_passthrough(self):
        self.assertEqual(to_espeak("Hello свет"), "hello [[sv'et]]")


if __name__ == "__main__":
    unittest.main()
