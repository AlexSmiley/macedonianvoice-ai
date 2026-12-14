"""Macedonian text front-end: normalization, phonology and lexical stress.

Everything here is rule-based and provisional. Rules follow the standard
literary norm (fixed antepenultimate stress counted over the accentual unit,
no vowel reduction, word-final devoicing, regressive voicing assimilation,
syllabic р) but have not been validated by a linguist. Every result carries a
``status`` so callers can tell lexicon facts from heuristics.
"""
import csv
import re
import unicodedata
from pathlib import Path

VOWELS = set("аеиоу")
ALPHABET = "абвгдѓежзѕијклљмнњопрстќуфхцчџш"
IPA = dict(zip(ALPHABET, "a b v ɡ d ɟ ɛ ʒ z d͡z i j k l ʎ m n ɲ ɔ p r s t c u f x t͡s t͡ʃ d͡ʒ ʃ".split()))
# Macedonian has 31 phonemes, one per letter. A Piper voice (phoneme_type "text") reads one codepoint per
# phoneme, so each letter gets exactly one symbol from Piper's default phoneme map. Piper has ʦ but no
# ʣ ʧ ʤ, so ѕ /ʣ/, ч /ʧ/, џ /ʤ/ use symbols Macedonian never needs (ʑ ʂ ʐ) as labels. ц stays apart from т+с.
PIPER = {**IPA, "ѕ": "ʑ", "ц": "ʦ", "ч": "ʂ", "џ": "ʐ"}
# eSpeak NG phoneme mnemonics for the "mk" voice, checked with
# `espeak-ng -v mk --ipa "[[...]]"` (eSpeak NG 1.51). Vowels are always full:
# standard Macedonian has no unstressed vowel reduction.
ESPEAK = dict(zip(ALPHABET, "a b v g d J e Z z dz i j k l l^ m n n^ o p R s t c u f x ts tS dZ S".split()))

VOICED_TO_VOICELESS = dict(zip("бвгдѓжзѕџ", "пфктќшсцч"))
VOICELESS_TO_VOICED = {v: k for k, v in VOICED_TO_VOICELESS.items()}
OBSTRUENTS = set(VOICED_TO_VOICELESS) | set(VOICELESS_TO_VOICED) | {"х"}
# в assimilates to a following obstruent but never voices the one before it (свет, твој).
NON_TRIGGERS = {"в"}

# Clitics that join the next word into one accentual unit: не знам -> нѐ знам,
# ми рече -> мѝ рече, не ми го даде -> не ми гò даде.
PROCLITICS = {"не", "нѐ", "да", "ме", "те", "го", "ја", "ги", "ми", "ти", "му", "ѝ", "ни", "ви", "им", "се", "си"}
PREPOSITIONS = {"за", "од", "на", "со", "во", "до", "по", "без", "низ", "кон", "пред", "зад", "над", "под", "меѓу"}
# Preposition + short personal pronoun is one accentual unit: за мене -> зà мене.
PRONOUNS = {"мене", "тебе", "него", "неа", "нас", "вас", "нив"}
# Unstressed function words when they stand alone: prepositions before a noun (за кнѝга),
# conjunctions, and the particles ќе and ли.
UNSTRESSED = (PREPOSITIONS - {"меѓу"}) | {"и", "а", "но", "ни", "ќе", "ли"}

STRESS_MARKS = {"́", "̀"}
# Precomposed letters that standard orthography uses to tell homographs apart.
ORTHOGRAPHIC = {"ѝ": "и", "ѐ": "е"}  # ѝ, ѐ

LEXICON_PATH = Path(__file__).parent / "data" / "lexicon.tsv"

# Letters of other Cyrillic alphabets that never occur in Macedonian. Whisper and other
# multilingual models sometimes write Serbian ћ/ђ for Macedonian ќ/ѓ, or Bulgarian/Russian ъ, щ, я.
FOREIGN_CYRILLIC = {
    "ћ": "Serbian (Macedonian: ќ)", "ђ": "Serbian (Macedonian: ѓ)",
    "ъ": "Bulgarian/Russian", "щ": "Bulgarian/Russian", "ь": "Bulgarian/Russian", "ю": "Bulgarian/Russian",
    "я": "Bulgarian/Russian", "й": "Bulgarian/Russian", "ы": "Russian", "э": "Russian", "ё": "Russian",
    "є": "Ukrainian", "і": "Ukrainian/Belarusian", "ї": "Ukrainian", "ў": "Belarusian",
}


# Words written only with Macedonian letters that are still not standard Macedonian: Serbian or
# Bulgarian forms, or non-standard pronunciations a transcriber or a voice may produce.
# word -> (standard Macedonian, reason). Flagged for a listener to check, never corrected silently.
SUSPECT_WORDS = {
    "ке": ("ќе", "к for ќ: Whisper error or non-standard pronunciation"),
    "театр": ("театар", "Serbian/Russian form"),
    "умират": ("умираат", "Serbian/Russian form"),
    "врф": ("врв", "spelled as pronounced"),
    "је": ("е", "Serbian"), "није": ("не е", "Serbian"), "један": ("еден", "Serbian"),
    "једна": ("една", "Serbian"), "кад": ("кога", "Serbian"), "где": ("каде", "Serbian"),
    "шта": ("што", "Serbian"), "хвала": ("благодарам", "Serbian"), "овај": ("овој", "Serbian"),
    "този": ("овој", "Bulgarian"), "тази": ("оваа", "Bulgarian"),
    "това": ("тоа", "Bulgarian"),
    "своје": ("свое", "Serbian"), "ге": ("ќе", "Whisper error"), "ушче": ("уште", "dialect"),
    "позицији": ("позиции", "Serbian"),
    "они": ("оние", "Serbian/Russian"), "негде": ("некаде", "Serbian"),
    "мегу": ("меѓу", "г for ѓ"), "јако": ("многу", "Serbian"),
    "пејат": ("пеат", "non-standard spelling"), "постоат": ("постојат", "Whisper error"),
}
SUSPECT_PREFIXES = {
    "почетак": ("почеток", "Serbian form"),
    "председател": ("претседател", "Russian/Bulgarian/Serbian form"),
    "граган": ("граѓан", "г for ѓ"),
    "действ": ("дејств", "Russian/Bulgarian spelling"),
    "мощн": ("моќн", "Russian/Bulgarian form"),
    "существ": ("суштеств", "Russian/Bulgarian form"),
    "обшт": ("општ", "Bulgarian form"),
    "предход": ("претход", "Serbian/Russian spelling"),
}


def suspect_words(text):
    """Words that use Macedonian letters but look Serbian, Bulgarian or non-standard.

    Returns a list of (word as written, standard Macedonian, reason), in text order.
    """
    found = []
    for word in re.findall(r"[^\W\d_]+", unicodedata.normalize("NFC", text.lower())):
        if word in SUSPECT_WORDS:
            found.append((word, *SUSPECT_WORDS[word]))
            continue
        for prefix, (standard, reason) in SUSPECT_PREFIXES.items():
            if word.startswith(prefix):
                found.append((word, standard + word[len(prefix):], reason))
    return found


def foreign_letters(text):
    """Letters in ``text`` that are not Macedonian: other Cyrillic alphabets and Latin.

    Returns a sorted list of (letter, explanation). Empty means the text is Macedonian-only.
    """
    found = {}
    for char in unicodedata.normalize("NFC", text.lower()):
        if char in FOREIGN_CYRILLIC:
            found[char] = FOREIGN_CYRILLIC[char]
        elif char.isalpha() and char not in IPA and char not in ORTHOGRAPHIC:
            # Any other letter: Latin (including Serbian/Croatian č ć đ š ž), other scripts.
            name = unicodedata.name(char, "")
            found[char] = "Latin" if name.startswith("LATIN") else (name.split(" ")[0].title() or "unknown")
    return sorted(found.items())


def _load_lexicon(path=LEXICON_PATH):
    """word -> (stressed nucleus index, status). Stress is marked with U+0301 in the file."""
    lexicon = {}
    if not path.exists():
        return lexicon
    with path.open(encoding="utf-8") as handle:
        rows = (row for row in csv.reader(handle, delimiter="\t") if row and not row[0].startswith("#"))
        for row in rows:
            marked = unicodedata.normalize("NFC", row[0].strip().lower())
            status = row[1].strip() if len(row) > 1 else "seed_lexicon"
            letters, marks, syllabic = _strip_marks(marked)
            if len(marks) != 1:
                raise ValueError(f"lexicon entry needs exactly one stress mark: {row[0]!r}")
            nuclei = syllable_nuclei(letters, syllabic)
            if marks[0] not in nuclei:
                raise ValueError(f"lexicon entry marks a letter that is not a vowel or syllabic р: {row[0]!r}")
            lexicon["".join(letters)] = (nuclei.index(marks[0]), status)
    return lexicon


# ---------------------------------------------------------------- numbers

UNITS = "нула еден два три четири пет шест седум осум девет".split()
TEENS = "десет единаесет дванаесет тринаесет четиринаесет петнаесет шеснаесет седумнаесет осумнаесет деветнаесет".split()
TENS = {2: "дваесет", 3: "триесет", 4: "четириесет", 5: "педесет", 6: "шеесет",
        7: "седумдесет", 8: "осумдесет", 9: "деведесет"}
HUNDREDS = {1: "сто", 2: "двесте", 3: "триста", 4: "четиристотини", 5: "петстотини",
            6: "шестотини", 7: "седумстотини", 8: "осумстотини", 9: "деветстотини"}
# (value, singular, plural, grammatical gender of the noun)
SCALES = [(10**9, "милијарда", "милијарди", "f"), (10**6, "милион", "милиони", "m"), (10**3, "илјада", "илјади", "f")]


def _join(parts):
    """Macedonian puts и before the last element: сто дваесет и пет, сто и пет, илјада и сто.

    A last element that already contains и gets no second one: милион двесте и педесет илјади.
    """
    if len(parts) < 2:
        return "".join(parts)
    if " и " in parts[-1]:
        return " ".join(parts)
    return " ".join(parts[:-1]) + " и " + parts[-1]


def _singular(n):
    """Counts ending in 1 (but not 11) take the singular noun: дваесет и една илјада."""
    return n % 10 == 1 and n % 100 != 11


def _below_thousand(n, gender):
    parts = []
    if n >= 100:
        parts.append(HUNDREDS[n // 100])
    n %= 100
    if 10 <= n < 20:
        parts.append(TEENS[n - 10])
    else:
        if n >= 20:
            parts.append(TENS[n // 10])
        if n % 10:
            unit = UNITS[n % 10]
            if gender == "f":
                unit = {"еден": "една", "два": "две"}.get(unit, unit)
            parts.append(unit)
    return parts


def number_to_words(n, gender="m"):
    """Cardinal number in words, e.g. 2026 -> 'две илјади дваесет и шест'."""
    if n < 0:
        return "минус " + number_to_words(-n, gender)
    if n == 0:
        return UNITS[0]
    if n >= 10**12:
        return " ".join(UNITS[int(d)] for d in str(n))
    parts = []
    for value, singular, plural, noun_gender in SCALES:
        count, n = divmod(n, value)
        if not count:
            continue
        if count == 1:
            parts.append(singular if value == 1000 else f"{'една' if noun_gender == 'f' else 'еден'} {singular}")
        else:
            noun = singular if _singular(count) else plural
            parts.append(f"{_join(_below_thousand(count, noun_gender))} {noun}")
    parts += _below_thousand(n, gender)
    return _join(parts)


NUMBER = re.compile(r"(?<![\w.,])(\d{1,3}(?:\.\d{3})+|\d+)(?:,(\d+))?(\s?%)?(?![\w])")


# Feminine ordinals for the last element of a year: во 2026 година -> ... дваесет и шеста година.
ORDINAL_F = dict(zip(UNITS[1:], "прва втора трета четврта петта шеста седма осма деветта".split()))
ORDINAL_F.update({word: word + "та" for word in TEENS + list(TENS.values())})
ORDINAL_F["една"], ORDINAL_F["две"] = "прва", "втора"
NEXT_WORD = re.compile(r"\s+([^\W\d_]+)")


def _gender_of(noun, singular):
    """Guess the gender that еден/два must agree with, from the noun's ending.

    After a count ending in 1 the noun is singular: -а feminine (една книга),
    -о/-е neuter (едно дете). After 2 it is plural: feminine and neuter plurals in -и,
    -иња or деца take две (две книги, две кучиња); the masculine count form in -а takes
    два (два дена). Wrong for masculine nouns in -а (судија) and some neuter plurals (села).
    """
    if singular:
        if noun.endswith("а"):
            return "f"
        return "n" if noun.endswith(("о", "е")) else "m"
    return "f" if noun.endswith(("и", "иња", "ца")) else "m"


def _number_match(match):
    whole, fraction, percent = match.groups()
    digits = whole.replace(".", "")
    following = NEXT_WORD.match(match.string, match.end())
    noun = following.group(1).lower() if following and not percent and not fraction else ""
    if len(digits) > 1 and digits.startswith("0"):
        words = " ".join(UNITS[int(d)] for d in digits)
    elif noun == "година" and 1000 <= int(digits) <= 2999 and int(digits) % 100:
        words = number_to_words(int(digits))
        head, _, last = words.rpartition(" ")
        words = (head + " " if head else "") + ORDINAL_F.get(last, last)
    else:
        gender = _gender_of(noun, _singular(int(digits))) if noun else "m"
        words = number_to_words(int(digits), "f" if gender == "f" else "m")
        if gender == "n" and words.endswith("еден"):
            words = words[:-4] + "едно"
        elif gender == "n" and words.endswith("два"):
            words = words[:-3] + "две"
    if fraction:
        words += " запирка " + (" ".join(UNITS[int(d)] for d in fraction) if fraction.startswith("0") else number_to_words(int(fraction)))
    if percent:
        words += " процент" if _singular(int(digits)) and not fraction else " проценти"
    return words


MONTHS = "јануари февруари март април мај јуни јули август септември октомври ноември декември".split()
# Masculine ordinals for the day of a date: 1.5. -> први мај, 21.5. -> дваесет и први мај.
ORDINAL_M = dict(zip(UNITS[1:], "први втори трети четврти петти шести седми осми деветти".split()))
ORDINAL_M.update({word: word + "ти" for word in TEENS + list(TENS.values())})
DATE = re.compile(r"(?<![\w.,])(\d{1,2})\.\s?(\d{1,2})\.(?:\s?(\d{4})(?:\.)?)?(?![\w,]|\.\d)")
DOT_DECIMAL = re.compile(r"(?<![\w.,])(\d+)\.(\d{1,2}|\d{4,})(?![\w.,]\d|\w)")
MINUS = re.compile(r"(?<![\w\d])[-−](?=\d)")
ANY_DIGITS = re.compile(r"\d+")


def _ordinal(words, table):
    head, _, last = words.rpartition(" ")
    return (head + " " if head else "") + table.get(last, last)


def _date_match(match):
    day, month, year = (int(g) if g else None for g in match.groups())
    if not (1 <= day <= 31 and 1 <= month <= 12):
        return match.group(0).replace(".", " ")
    words = f"{_ordinal(number_to_words(day), ORDINAL_M)} {MONTHS[month - 1]}"
    if year is not None:
        year_words = number_to_words(year)
        words += " " + (_ordinal(year_words, ORDINAL_F) if year % 100 else year_words)
    return words


def normalize(text):
    """Unicode NFC, lowercase, numbers expanded to words. No digit is left unread."""
    text = unicodedata.normalize("NFC", text)
    text = DATE.sub(_date_match, text)
    text = MINUS.sub("минус ", text)
    text = DOT_DECIMAL.sub(lambda m: f"{m.group(1)} точка {m.group(2)}", text)
    text = NUMBER.sub(_number_match, text)
    # Whatever is left (digits glued to letters as in 10км, lists such as 2,3,4) is still read.
    text = ANY_DIGITS.sub(lambda m: f" {number_to_words(int(m.group(0)))} ", text)
    text = re.sub(r"[ \t]{2,}", " ", text).strip()
    return text.lower()


# ---------------------------------------------------------------- phonology

def _strip_marks(word):
    """Split a word into bare letters, the indexes of letters carrying an explicit stress mark, and the
    indexes of р written with an apostrophe before it, which marks it syllabic: 'рж, за'ржи, 'рбет."""
    letters, marks, syllabic = [], [], []
    apostrophe = False
    for char in word:
        if char in STRESS_MARKS and letters:
            marks.append(len(letters) - 1)
        elif char in ORTHOGRAPHIC:
            letters.append(ORTHOGRAPHIC[char])
            if len(word) > 2:  # нѐ, сѐ, ѝ are spelling conventions; inside longer words ѐ/ѝ mark stress.
                marks.append(len(letters) - 1)
        elif char in "'’":
            apostrophe = True
            continue
        else:
            if apostrophe and char == "р":
                syllabic.append(len(letters))
            letters.append(char)
        apostrophe = False
    return letters, marks, syllabic


def syllable_nuclei(letters, syllabic=()):
    """Indexes of syllable nuclei: vowels, р written as syllabic ('р, see _strip_marks), plus р between
    consonants or at a word edge next to one (прст, рж, црвен)."""
    nuclei = []
    for i, char in enumerate(letters):
        if char in VOWELS or i in syllabic:
            nuclei.append(i)
        elif char == "р":
            before = letters[i - 1] if i else None
            after = letters[i + 1] if i + 1 < len(letters) else None
            consonant = lambda c: c is not None and c not in VOWELS
            if (consonant(before) or before is None) and (consonant(after) or after is None) and (before or after):
                nuclei.append(i)
    return nuclei


def assimilate(letters):
    """Final devoicing and regressive voicing assimilation over one phonological word.

    хлеб -> хлеп, градски -> гратски, сватба -> свадба, вторник -> фторник.
    """
    out = list(letters)
    if out and out[-1] in VOICED_TO_VOICELESS:
        out[-1] = VOICED_TO_VOICELESS[out[-1]]
    for i in range(len(out) - 2, -1, -1):
        current, following = out[i], out[i + 1]
        if current not in OBSTRUENTS or following not in OBSTRUENTS or following in NON_TRIGGERS:
            continue
        if following in VOICED_TO_VOICELESS:
            out[i] = VOICELESS_TO_VOICED.get(current, current)
        else:
            out[i] = VOICED_TO_VOICELESS.get(current, current)
    return out


# ---------------------------------------------------------------- analysis

TOKEN = re.compile(r"([^\W\d_][^\W\d_̀́'’]*(?:[̀́'’][^\W\d_]*)*)|([.!?…;:,—–-]+)", re.UNICODE)


def tokenize(text):
    """Normalized words and punctuation, in order. Each token: ('word'|'punct', text)."""
    return [("word", m.group(1)) if m.group(1) else ("punct", m.group(2)) for m in TOKEN.finditer(normalize(text))]


def _word_info(token, lexicon):
    token = unicodedata.normalize("NFC", token)
    letters, marks, syllabic = _strip_marks(token)
    word = "".join(letters)
    # The spelling form tells clitics apart from homographs: ѝ (to her) is not и (and).
    key = "".join(c for c in token if c not in STRESS_MARKS and c not in "'’")
    info = {"word": word, "key": key, "letters": letters}
    if not letters or any(c not in IPA for c in letters):
        info["status"] = "unsupported"
        return info
    info["nuclei"] = syllable_nuclei(letters, syllabic)
    marked = [info["nuclei"].index(m) for m in marks if m in info["nuclei"]]
    if marked:
        info["explicit"] = marked[0]
    if word in lexicon:
        info["lexicon"] = lexicon[word]
    elif word.endswith("јќи") and len(info["nuclei"]) >= 3:
        # Verbal adverbs keep stress before -јќи: вика́јќи, оде́јќи, зборува́јќи (a fixed exception to the rule).
        info["lexicon"] = (len(info["nuclei"]) - 2, "rule_verbal_adverb")
    return info


def _group(words):
    """Group consecutive supported words into accentual units."""
    groups, current = [], []
    for i, info in enumerate(words):
        current.append(i)
        nxt = words[i + 1] if i + 1 < len(words) else None
        joins = (
            nxt is not None and info["status"] != "unsupported" and nxt["status"] != "unsupported"
            and "lexicon" not in info and "explicit" not in info
            and (info["key"] in PROCLITICS or (info["key"] in PREPOSITIONS and nxt["key"] in PRONOUNS))
            and not info.get("boundary_after")
        )
        if not joins:
            groups.append(current)
            current = []
    return groups


def analyze_tokens(text, lexicon=None):
    """Analyze text into a list of tokens; word tokens carry stress, phonemes and accentual-unit ids."""
    lexicon = LEXICON if lexicon is None else lexicon
    tokens = []
    words = []
    for kind, value in tokenize(text):
        if kind == "punct":
            if words:
                words[-1]["boundary_after"] = True
            tokens.append({"punct": value})
            continue
        info = _word_info(value, lexicon)
        info.setdefault("status", "pending")
        words.append(info)
        tokens.append(info)

    for unit, members in enumerate(_group(words)):
        infos = [words[i] for i in members]
        for info in infos:
            info["unit"] = unit
            info["unit_size"] = len(infos)
            info["stressed"] = False
        if infos[0]["status"] == "unsupported":
            continue
        # Stress: explicit mark > lexicon > antepenultimate rule over the whole unit.
        last = infos[-1]
        if len(infos) == 1 and "explicit" in last:
            target, index, status = last, last["explicit"], "explicit_mark"
        elif "explicit" in last or "lexicon" in last:
            target = last
            index, status = (last["explicit"], "explicit_mark") if "explicit" in last else last["lexicon"]
        elif len(infos) == 1 and last["key"] in UNSTRESSED:
            target, index, status = last, None, "function_word"
        else:
            flat = [(info, n) for info in infos for n in range(len(info["nuclei"]))]
            if flat:
                target, index = flat[max(0, len(flat) - 3)]
            else:
                target, index = last, None
            status = "heuristic_unverified"
        for info in infos:
            info["status"] = status
        if index is not None:
            target["stressed"] = True
            target["stress_index"] = index

        # Voicing rules run over the unit as one phonological word: без бол keeps its з.
        joined = [c for info in infos for c in info["letters"]]
        sounds = assimilate(joined)
        position = 0
        for info in infos:
            info["sounds"] = sounds[position:position + len(info["letters"])]
            position += len(info["letters"])

    # A preposition ending in an obstruent takes the voicing of the next word: без бол, од куќа -> от куќа.
    for info, nxt in zip(words, words[1:]):
        if (info["key"] in PREPOSITIONS and nxt["unit"] != info["unit"] and not info.get("boundary_after")
                and "sounds" in info and "sounds" in nxt):
            following = nxt["sounds"][0]
            if following in OBSTRUENTS and following not in NON_TRIGGERS:
                final = info["letters"][-1]
                if following in VOICED_TO_VOICELESS:
                    info["sounds"][-1] = VOICELESS_TO_VOICED.get(final, final)
                else:
                    info["sounds"][-1] = VOICED_TO_VOICELESS.get(final, final)
    return tokens


def _public(info):
    if info["status"] == "unsupported":
        return {"word": info["word"], "status": "unsupported"}
    index = info.get("stress_index") if info["stressed"] else None
    return {
        "word": info["word"],
        "stressed_form": stressed_form(info),
        "phonemes": [IPA[c] for c in info["letters"]],
        "phonetic": [IPA[c] for c in info["sounds"]],
        "syllables": len(info["nuclei"]),
        "stress_vowel_index": index,
        "accentual_unit": info["unit"],
        "status": info["status"],
    }


def analyze(text):
    """Per-word analysis. ``stress_vowel_index`` counts syllable nuclei (vowels and syllabic р) from 0;
    it is None for words that lose their stress to another word of the same accentual unit."""
    return [_public(t) for t in analyze_tokens(text) if "word" in t]


def stressed_form(info):
    """The word with U+0301 on its stressed nucleus, e.g. маке́донски. Monosyllables are left unmarked."""
    if info.get("key") == "ѝ":
        return "ѝ"
    if (info["status"] == "unsupported" or not info["stressed"] or info.get("stress_index") is None
            or len(info["nuclei"]) < 2 and not info["unit_size"] > 1):
        return info["word"]
    position = info["nuclei"][info["stress_index"]]
    letters = list(info["letters"])
    letters[position] += "́"
    return "".join(letters)


def annotate(text):
    """Normalized text with stress marks, for human review."""
    out = ""
    for token in analyze_tokens(text):
        if "punct" in token:
            out += token["punct"]
        else:
            out += (" " if out else "") + stressed_form(token)
    return out


def to_espeak(text):
    """eSpeak NG input: one [[phoneme]] word per accentual unit, punctuation kept for phrasing.

    Unsupported words (e.g. Latin script) are passed through for eSpeak to read itself.
    """
    pieces, unit_parts, current_unit = [], [], None

    def flush():
        if unit_parts:
            pieces.append(" [[" + "".join(unit_parts) + "]]")
            unit_parts.clear()

    for token in analyze_tokens(text):
        if "punct" in token:
            flush()
            current_unit = None
            pieces.append("," if set(token["punct"]) <= set("-–—") else token["punct"])
            continue
        if token["status"] == "unsupported":
            flush()
            current_unit = None
            pieces.append(" " + token["word"])
            continue
        if token["unit"] != current_unit:
            flush()
            current_unit = token["unit"]
        nuclei = token["nuclei"]
        stressed = nuclei[token["stress_index"]] if token["stressed"] and token.get("stress_index") is not None else None
        for i, sound in enumerate(token["sounds"]):
            phoneme = ESPEAK[sound]
            if i in nuclei:
                if sound == "р":
                    phoneme = "R-"
                phoneme = ("'" if i == stressed else "%") + phoneme
            unit_parts.append(phoneme)
    flush()
    return "".join(pieces).strip()


LEXICON = _load_lexicon()


def _transcribe(text, symbols, syllabic_mark):
    out, current_unit = "", None
    for token in analyze_tokens(text):
        if "punct" in token:
            out += token["punct"]
            current_unit = None
            continue
        if token["status"] == "unsupported":
            out += " " + token["word"]
            current_unit = None
            continue
        if token["unit"] != current_unit and out:
            out += " "
        current_unit = token["unit"]
        stressed = token["nuclei"][token["stress_index"]] if token["stressed"] and token.get("stress_index") is not None else None
        for i, sound in enumerate(token["sounds"]):
            symbol = symbols[sound] + (syllabic_mark if sound == "р" and i in token["nuclei"] else "")
            out += ("ˈ" if i == stressed else "") + symbol
    return out.strip()


def to_ipa(text):
    """Phonetic IPA after voicing rules, ˈ before each stressed nucleus, one space between accentual units."""
    return _transcribe(text, IPA, "\u0329")


def to_piper_phonemes(text):
    """Phoneme string for a Piper voice trained with phoneme_type "text": exactly one symbol per phoneme
    (see PIPER), plus ˈ for stress and spaces between accentual units. Same rules as to_ipa."""
    return _transcribe(text, PIPER, "")
