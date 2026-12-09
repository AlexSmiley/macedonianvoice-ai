import re
import unicodedata

VOWELS = set("аеиоу")
ALPHABET = "абвгдѓежзѕијклљмнњопрстќуфхцчџш"
IPA = dict(zip(ALPHABET, "a b v ɡ d ɟ ɛ ʒ z d͡z i j k l ʎ m n ɲ ɔ p r s t c u f x t͡s t͡ʃ d͡ʒ ʃ".split()))
# Zero-based vowel index; illustrative entries, not a validated dictionary.
LEXICON = {"македонски": 1, "јазик": 0}

def analyze(text):
    text = unicodedata.normalize("NFC", text.lower())
    result = []
    for word in re.findall(r"[а-яѓќѕјљњџ]+", text):
        if any(c not in IPA for c in word):
            result.append({"word":word,"status":"unsupported"})
            continue
        vowels = [i for i,c in enumerate(word) if c in VOWELS]
        index = LEXICON.get(word, max(0,len(vowels)-3))
        result.append({"word":word,"phonemes":[IPA[c] for c in word],
                       "stress_vowel_index":index if vowels else None,
                       "status":"seed_lexicon" if word in LEXICON else "heuristic_unverified"})
    return result
