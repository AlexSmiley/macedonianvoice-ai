import tempfile
import unittest
from pathlib import Path

from linguistics import ALPHABET, IPA, PIPER, to_piper_phonemes, _load_lexicon, foreign_letters, suspect_words, analyze, annotate, normalize, number_to_words, to_espeak, to_ipa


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

    def test_accusative_clitic(self):
        self.assertEqual(stress("нѐ видоа"), [("не", None), ("видоа", 0)])

    def test_punctuation_breaks_units(self):
        self.assertEqual(stress("не, знам"), [("не", 0), ("знам", 0)])

    def test_function_words_unstressed(self):
        self.assertEqual(stress("за книга"), [("за", None), ("книга", 0)])
        self.assertEqual(analyze("и")[0]["status"], "function_word")


class MacedonianOnlyTest(unittest.TestCase):
    def test_macedonian_text_is_clean(self):
        self.assertEqual(foreign_letters("Ѓорѓи ќе дојде, ѕвезда, љубов, коњ, џеб, ѝ рече, нѐ."), [])

    def test_serbian_letters(self):
        self.assertEqual([c for c, _ in foreign_letters("ћерка и ђак")], ["ђ", "ћ"])

    def test_bulgarian_and_russian_letters(self):
        self.assertEqual([c for c, _ in foreign_letters("България щастие ябълка")], ["щ", "ъ", "я"])

    def test_suspect_words(self):
        found = suspect_words("Ке се размрда. Ето ова е почетакот, Театр.")
        self.assertEqual([(w, std) for w, std, _ in found], [("ке", "ќе"), ("почетакот", "почетокот"), ("театр", "театар")])
        self.assertEqual(suspect_words("Ќе дојдам на почетокот."), [])

    def test_latin(self):
        self.assertEqual(foreign_letters("Македонски OK")[0][1], "Latin")
        self.assertEqual(foreign_letters("đ ć č š ž"), [(c, "Latin") for c in sorted("đćčšž")])

    def test_kakvo_is_macedonian(self):
        self.assertEqual(suspect_words("какво дете"), [])


class LexiconTest(unittest.TestCase):
    def test_mark_on_consonant_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "lexicon.tsv"
            path.write_text("кн\u0301ига\tseed_lexicon\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "not a vowel"):
                _load_lexicon(path)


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

    def test_no_digit_is_dropped(self):
        self.assertEqual(normalize("12.05.2026"), "дванаесетти мај две илјади дваесет и шеста")
        self.assertEqual(normalize("од 1.5. до 21.5."), "од први мај до дваесет и први мај")
        self.assertEqual(normalize("3.14"), "три точка четиринаесет")
        self.assertEqual(normalize("10км"), "десет км")
        self.assertEqual(normalize("2,3,4"), "два запирка три, четири")
        self.assertEqual(normalize("-5"), "минус пет")
        for text in ("12.05.2026", "3.14", "10км", "2,3,4", "5-ти", "v2.0", "1:30"):
            self.assertFalse(any(c.isdigit() for c in normalize(text)), text)

    def test_year_ordinal(self):
        self.assertEqual(normalize("во 2026 година"), "во две илјади дваесет и шеста година")
        self.assertEqual(normalize("1991 година"), "илјада деветстотини деведесет и прва година")


class EspeakTest(unittest.TestCase):
    def test_units_and_full_vowels(self):
        self.assertEqual(to_espeak("Не го знам."), "[[n'eg%ozn%am]].")
        self.assertEqual(to_espeak("Македонски"), "[[m%ak'ed%onsk%i]]")

    def test_syllabic_r(self):
        self.assertEqual(to_espeak("прст"), "[[p'R-st]]")

    def test_dashes_become_pauses(self):
        self.assertEqual(to_espeak("а -- б"), "[[%a]], [[p]]")

    def test_unsupported_passthrough(self):
        self.assertEqual(to_espeak("Hello свет"), "hello [[sv'et]]")



class WikipediaRulesTest(unittest.TestCase):
    """Examples from mk.wikipedia, "Фонетика и фонологија на македонскиот јазик"."""

    def test_stress_examples(self):
        for word, ipa in [("дете", "dˈɛtɛ"), ("мајка", "mˈajka"), ("татко", "tˈatkɔ"), ("таткото", "tˈatkɔtɔ"),
                          ("татковци", "tˈatkɔft͡si"), ("татковците", "tatkˈɔft͡sitɛ")]:
            self.assertEqual(to_ipa(word), ipa, word)

    def test_verbal_adverbs(self):
        self.assertEqual(to_ipa("викајќи"), "vikˈajci")
        self.assertEqual(to_ipa("одејќи"), "ɔdˈɛjci")

    def test_loanwords(self):
        self.assertEqual(to_ipa("клише"), "kliʃˈɛ")
        self.assertEqual(to_ipa("генеза"), "ɡɛnˈɛza")
        self.assertEqual(to_ipa("литература"), "litɛratˈura")

    def test_apostrophe_marks_syllabic_r(self):
        self.assertEqual(to_ipa("’рж"), "ˈr̩ʃ")
        self.assertEqual(to_ipa("’рбет"), "ˈr̩bɛt")
        self.assertIn("r̩", to_ipa("за’ржи"))


class PiperPhonemeTest(unittest.TestCase):
    def test_31_phonemes_one_symbol_each(self):
        self.assertEqual(len(ALPHABET), 31)
        symbols = [PIPER[c] for c in ALPHABET]
        self.assertEqual(len(set(symbols)), 31)
        self.assertTrue(all(len(s) == 1 for s in symbols), symbols)

    def test_symbols_in_piper_map(self):
        try:
            from piper_tts.phoneme_ids import DEFAULT_PHONEME_ID_MAP
        except ImportError:
            self.skipTest("piper-tts not installed")
        self.assertEqual([c for c in ALPHABET if PIPER[c] not in DEFAULT_PHONEME_ID_MAP], [])

    def test_affricate_is_not_a_cluster(self):
        self.assertNotEqual(to_piper_phonemes("оцека"), to_piper_phonemes("отсека"))
        self.assertNotEqual(to_piper_phonemes("ѕвезда"), to_piper_phonemes("цвезда"))
        self.assertEqual(to_piper_phonemes("чичко"), "ʂˈiʂkɔ")


if __name__ == "__main__":
    unittest.main()
