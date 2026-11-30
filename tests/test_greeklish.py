# greeklish in questions (R1 part 2, D120, D129): a Latin word finds the Greek word it was typed for
# a Greek word and its greeklish spellings get the same rough Latin key ("sound key")
import pytest

from rag_fs.index.greeklish import (
    KEEP,
    MAX_KEYS,
    SHORT_FORMS,
    GreeklishLookup,
    expand_query,
    greek_key,
    is_greek,
    is_latin,
    latin_keys,
)
from rag_fs.index.tokenizer import STOP_WORDS, normalize, tokenize

# spellings people really write (23/11, D120), the Greek word first
SPELLINGS_2311 = [
    ("πτυχιακή", ["ptyxiakh", "ptixiaki", "ptuxiakh", "ptychiaki"]),
    ("δήλωσα", ["dhlwsa", "dilosa", "dhlosa", "dilwsa"]),
    ("θέλω", ["thelw", "8elw", "thelo"]),
    ("την", ["thn", "tin"]),
    ("είναι", ["einai", "ine", "inai"]),
    ("χρειάζεται", ["xreiazetai", "xriazete", "chreiazetai"]),
    ("ξέρω", ["xerw", "ksero", "kserw"]),
    ("αυτό", ["auto", "afto", "avto"]),
    ("μπαίνω", ["mpainw", "baino", "beno"]),
    ("ντουλάπα", ["ntoulapa", "doulapa"]),
    ("υπολογιστής", ["ypologisths", "upologistis", "ipologistis"]),
    ("ψυχολογία", ["psyxologia", "psixologia", "psuxologia"]),
    ("εργασία", ["ergasia"]),
    ("μάθημα", ["mathima", "ma8hma", "mathhma"]),
    ("ευχαριστώ", ["euxaristw", "efxaristo", "eyxaristw"]),
    ("γκρουπ", ["gkroup", "groop", "group"]),
    ("εξάμηνο", ["eksamhno", "eksamino", "examino"]),
    ("αλλαγή", ["allagh", "alagi"]),
    ("οικονομικά", ["oikonomika", "ikonomika"]),
    ("χρόνος", ["xronos", "hronos", "chronos"]),
]

# words from real chat messages (30/11, D129): common words, typed by the sound
CHAT = [
    ("kai", "και"), ("den", "δεν"), ("kane", "κάνε"), ("pame", "πάμε"), ("ine", "είναι"), ("auto", "αυτό"),
    ("thelw", "θέλω"), ("egrapsa", "έγραψα"), ("pws", "πώς"), ("episis", "επίσης"), ("ekana", "έκανα"),
    ("diorthosa", "διόρθωσα"), ("kanoume", "κάνουμε"), ("ama", "άμα"), ("kodika", "κώδικα"), ("katalava", "κατάλαβα"),
    ("exw", "έχω"), ("exigise", "εξήγησε"), ("epomeno", "επόμενο"), ("twra", "τώρα"), ("oxi", "όχι"),
    ("wraia", "ωραία"), ("afou", "αφού"), ("thn", "την"), ("nai", "ναι"), ("dose", "δώσε"), ("xriazete", "χρειάζεται"),
    ("exoume", "έχουμε"), ("akoma", "ακόμα"), ("prepei", "πρέπει"), ("doulevei", "δουλεύει"), ("xana", "ξανά"),
    ("voitha", "βοήθα"), ("ginete", "γίνεται"), ("ixame", "είχαμε"), ("ligo", "λίγο"), ("mesa", "μέσα"),
    ("arxeia", "αρχεία"), ("ftiaxoume", "φτιάξουμε"), ("kati", "κάτι"), ("exigiseis", "εξηγήσεις"), ("mhn", "μην"),
    ("kalitero", "καλύτερο"), ("kwdika", "κώδικα"), ("borei", "μπορεί"), ("dwse", "δώσε"), ("katalavenw", "καταλαβαίνω"),
    ("grapse", "γράψε"), ("boroume", "μπορούμε"), ("alios", "αλλιώς"), ("lathos", "λάθος"), ("htan", "ήταν"),
    ("poli", "πολύ"), ("xwris", "χωρίς"), ("iparxei", "υπάρχει"), ("isos", "ίσως"), ("akrivos", "ακριβώς"),
    ("telios", "τελείως"), ("eki", "εκεί"), ("grammh", "γραμμή"), ("voithise", "βοήθησε"), ("sinartish", "συνάρτηση"),
    ("perisotero", "περισσότερο"), ("vhma", "βήμα"), ("ellinika", "ελληνικά"),
    ("swsta", "σωστά"), ("prwto", "πρώτο"), ("idi", "ήδη"), ("proxorisoume", "προχωρήσουμε"), ("mipos", "μήπως"),
    ("analitika", "αναλυτικά"), ("xriazomaste", "χρειαζόμαστε"), ("alazei", "αλλάζει"), ("ektos", "εκτός"),
    ("provlimata", "προβλήματα"), ("paradigma", "παράδειγμα"), ("agglika", "αγγλικά"), ("girisoume", "γυρίσουμε"),
    ("xerei", "ξέρει"), ("xristis", "χρήστης"), ("glwsses", "γλώσσες"), ("onomata", "ονόματα"), ("logikh", "λογική"),
    ("pada", "πάντα"), ("simadiko", "σημαντικό"), ("axristo", "άχρηστο"), ("endiaferei", "ενδιαφέρει"),
    ("katevasoume", "κατεβάσουμε"), ("berdeftei", "μπερδευτεί"), ("kathigiti", "καθηγητή"), ("apotelesmata", "αποτελέσματα"),
    ("simadika", "σημαντικά"), ("anagastika", "αναγκαστικά"), ("niothw", "νιώθω"), ("periptoseis", "περιπτώσεις"),
    ("pisteveis", "πιστεύεις"), ("xekinisw", "ξεκινήσω"), ("prosthese", "πρόσθεσε"), ("xriazode", "χρειάζονται"),
    ("apadise", "απάντησε"), ("berdepses", "μπέρδεψες"), ("stile", "στείλε"), ("ginode", "γίνονται"),
    ("aresei", "αρέσει"), ("teliosei", "τελειώσει"), ("fenete", "φαίνεται"), ("enimerose", "ενημέρωσε"),
    ("plevras", "πλευράς"), ("avrio", "αύριο"), ("xexname", "ξεχνάμε"), ("milaw", "μιλάω"), ("kapioi", "κάποιοι"),
    ("xrisimopioun", "χρησιμοποιούν"), ("siberilavoume", "συμπεριλάβουμε"), ("afstira", "αυστηρά"),
    ("fonitika", "φωνητικά"), ("nwhma", "νόημα"), ("enow", "ενώ"),
]

# letters chosen by how they look: 8 and 0 are θ, 3 is ξ; y is also the γ before ι and ε
VISUAL = [
    ("8elw", "θέλω"), ("ma8hma", "μάθημα"), ("ka8olou", "καθόλου"), ("0elw", "θέλω"), ("3erw", "ξέρω"),
    ("e3amhno", "εξάμηνο"), ("pai3e", "παίξε"), ("yia", "για"), ("yiati", "γιατί"), ("kalhmera", "καλημέρα"),
]


def key(greek):
    return greek_key(normalize(greek))


def pairs_2311():
    return [(s, g) for g, spellings in SPELLINGS_2311 for s in spellings]


# --- the key of a Greek word ---

def test_greek_key_sounds():
    assert key("πτυχιακή") == "ptixiaki"   # η, ι, υ sound the same
    assert key("ώρα") == key("όρα")         # ο and ω
    assert key("και") == "ke"               # αι is ε
    assert key("είχα") == key("ήχα") == key("οίχα") == "ixa"


def test_greek_key_two_letters():
    assert key("μπαίνω") == "beno"
    assert key("ντουλάπα") == "dulapa"
    assert key("αγγλικά") == "aglika"
    assert key("αγκαλιά") == "agalia"
    assert key("αύριο") == "avrio"
    assert key("ευχαριστώ") == "evxaristo"


# χ and ξ share one letter, because people write x for both
def test_greek_key_x():
    assert key("χρόνος")[0] == key("ξέρω")[0] == "x"


def test_greek_key_double_letters_count_once():
    assert key("αλλαγή") == "alagi"
    assert key("περισσότερο") == "perisotero"


def test_greek_key_keeps_what_it_does_not_know():
    assert key("ηυ345") == "i345"
    assert greek_key("") == ""


# --- the keys of a Latin word ---

@pytest.mark.parametrize("spelling,greek", pairs_2311())
def test_spellings_of_2311(spelling, greek):
    assert key(greek) in latin_keys(spelling)


@pytest.mark.parametrize("spelling,greek", CHAT)
def test_chat_spellings(spelling, greek):
    assert key(greek) in latin_keys(spelling)


@pytest.mark.parametrize("spelling,greek", VISUAL)
def test_visual_letters(spelling, greek):
    assert key(greek) in latin_keys(spelling)


# oi, ai, ei are one sound or two letters: "voitha" is β-ο-ή-θ-α, "kai" is κ-αι
def test_vowel_pairs_both_ways():
    assert key("βοήθα") in latin_keys("voitha")
    assert key("οικονομικά") in latin_keys("oikonomika")
    assert key("και") in latin_keys("kai")
    assert key("αηδόνι") in latin_keys("aidoni")   # α then η, not αι
    assert latin_keys("oi") == {"i", "oi"}
    assert latin_keys("ai") == {"e", "ai"}
    assert latin_keys("ei") == {"i", "ei"}


# h is η or χ, u is ου or υ, b is μπ or β: one Latin word gives more than one key
def test_one_letter_two_meanings():
    assert {"iroas", "xroas"} <= latin_keys("hroas")
    assert key("ήρωας") == "iroas"
    assert key("μπορεί") in latin_keys("borei")
    assert key("βάση") in latin_keys("bash")


def test_latin_keys_empty():
    assert latin_keys("") == {""}


# a word with many letters of two meanings stops at MAX_KEYS keys instead of growing without end
# real words give at most 8 keys (30/11, 691 chat words), so 16 to 256 leaves room without slowing a question
def test_keys_have_a_limit():
    assert 16 <= MAX_KEYS <= 256
    assert len(latin_keys("huhuhuhuhuhuhuhuhuhu")) <= MAX_KEYS
    assert len(latin_keys("bhbhbhbhbhbhbhbhbhbh")) <= MAX_KEYS


# --- which words are which ---

def test_is_greek():
    assert is_greek("πτυχιακη")
    assert is_greek("ηυ345")
    assert not is_greek("ptyxiakh")
    assert not is_greek("2024")


def test_is_latin():
    assert is_latin("ptyxiakh")
    assert is_latin("8elw") and is_latin("e3amhno") and is_latin("0elw")
    assert not is_latin("cs345")        # 4 and 5 are no letters: a course code, not greeklish
    assert not is_latin("2024")
    assert not is_latin("888")          # digits only
    assert not is_latin("πτυχιακη")
    assert not is_latin("main.py")      # a name, not one word
    assert not is_latin("")


# --- the lookup: from a Latin word to the Greek words of the index ---

VOCAB = {"πτυχιακη": 40, "πτυχιακησ": 12, "δηλωσα": 3, "θελω": 9, "θελο": 1, "χρονοσ": 20, "χρονουσ": 7,
         "ξερω": 5, "μαθημα": 30, "μαθηματα": 25, "δουλευει": 4, "readme": 50, "python": 60,
         "την": 500, "και": 900, "γιατι": 15}


@pytest.fixture
def lookup():
    return GreeklishLookup(VOCAB)


def test_to_greek_finds_the_word(lookup):
    assert lookup.to_greek("ptyxiakh") == ["πτυχιακη"]
    assert lookup.to_greek("dhlwsa") == ["δηλωσα"]
    assert lookup.to_greek("ma8hma") == ["μαθημα"]


# all Greek words with the same key, most common first; a tie goes by the word, so the order never changes
def test_to_greek_most_common_first():
    look = GreeklishLookup({"ορα": 5, "ωρα": 9, "ορρα": 5})
    assert look.to_greek("wra") == ["ωρα", "ορα", "ορρα"]


def test_to_greek_limit():
    look = GreeklishLookup({"ορα": 5, "ωρα": 9, "ορρα": 5, "οορα": 1})
    assert look.to_greek("ora") == ["ωρα", "ορα", "ορρα"]
    assert look.to_greek("ora", limit=1) == ["ωρα"]


def test_to_greek_nothing_found(lookup):
    assert lookup.to_greek("zzzz") == []


# only Greek words of the index are answers; a Latin word of the index is not
def test_to_greek_only_greek_words(lookup):
    assert lookup.to_greek("readme") == []


def test_to_greek_not_for_greek_or_numbers(lookup):
    assert lookup.to_greek("πτυχιακη") == []
    assert lookup.to_greek("2024") == []
    assert lookup.to_greek("cs345") == []


def test_to_greek_empty_index():
    assert GreeklishLookup({}).to_greek("ptyxiakh") == []


# a short form becomes its word even if the index does not have it
def test_short_forms(lookup):
    assert lookup.to_greek("gt") == ["γιατι"]
    assert lookup.to_greek("nmzw") == ["νομιζω"]
    assert lookup.to_greek("ksr") == ["ξερω"]


def test_short_forms_table():
    for short, word in SHORT_FORMS.items():
        assert is_latin(short), short
        assert normalize(word) == word, word   # written like the tokens
    assert {"gt", "dld", "nmz", "nmzw", "tpt", "tpta", "kt", "ksr", "tn", "mn", "sn"} <= set(SHORT_FORMS)


# --- small words: the greeklish of a stop word goes, like the stop word itself ---

@pytest.mark.parametrize("word", ["ti", "gia", "sthn", "sto", "kai", "na", "den", "tha", "einai", "ine",
                                  "mou", "pou", "apo", "oti", "pws", "tis", "tous", "auto", "afto", "alla", "omws"])
def test_greeklish_stop_words_are_small(lookup, word):
    assert lookup.is_small(word)


# short forms of small words are small too: "gt" in a question is "why", not "greater than"
@pytest.mark.parametrize("word", ["gt", "dld", "tpt", "tpta", "kt", "tn", "mn", "sn"])
def test_short_stop_words_are_small(lookup, word):
    assert lookup.is_small(word)


def test_short_content_words_are_not_small(lookup):
    assert not lookup.is_small("nmzw")
    assert not lookup.is_small("ksr")


# English and computer words that sound like a small Greek word must stay (OS, meta, ton, ego)
@pytest.mark.parametrize("word", sorted(KEEP))
def test_keep_words_stay(lookup, word):
    assert not lookup.is_small(word)


def test_keep_list():
    assert {"os", "meta", "pos", "ton", "tin", "pros", "ego", "su", "sas"} <= KEEP


@pytest.mark.parametrize("word", ["readme", "python", "review", "commit", "next", "check", "test", "file",
                                  "index", "code", "data", "time", "game", "phase", "sort", "line"])
def test_english_words_are_not_small(lookup, word):
    assert not lookup.is_small(word)


def test_greek_and_numbers_are_not_small(lookup):
    assert not lookup.is_small("πτυχιακη")
    assert not lookup.is_small("2024")


# --- the whole question: one group per word of the question (D130) ---
# the words of a group are "or": BM25 counts them as one word, so a word with many variants does not weigh more

def test_expand_question(lookup):
    tokens = tokenize("ti dhlwsa sthn ptyxiakh mou")
    assert expand_query(tokens, lookup) == [["dhlwsa", "δηλωσα"], ["ptyxiakh", "πτυχιακη"]]


# every Latin word is searched as it is too: it may be English, or a name in the files
def test_expand_keeps_english(lookup):
    assert expand_query(tokenize("python readme"), lookup) == [["python"], ["readme"]]


def test_expand_greek_stays(lookup):
    assert expand_query(tokenize("Η πτυχιακή μου"), lookup) == [["πτυχιακη"]]


def test_expand_mixed(lookup):
    tokens = tokenize("θέλω to readme gia ma8hma")
    assert tokens == ["θελω", "readme", "gia", "ma8hma"]
    assert expand_query(tokens, lookup) == [["θελω"], ["readme"], ["ma8hma", "μαθημα"]]


# the short form goes in the place of the word: "gt" is not searched, "nmzw" becomes "νομιζω"
def test_expand_short_forms(lookup):
    assert expand_query(["gt", "den", "doulevei", "bm25"], lookup) == [["doulevei", "δουλευει"], ["bm25"]]
    assert expand_query(["nmzw", "ksr"], lookup) == [["νομιζω"], ["ξερω"]]


# a Greek answer that is a stop word is not added
def test_expand_no_greek_stop_words():
    look = GreeklishLookup({"την": 500, "τιν": 1})
    assert look.to_greek("tin") == ["την", "τιν"]
    assert expand_query(["tin"], look) == [["tin", "τιν"]]


def test_expand_keep_word(lookup):
    assert expand_query(["os", "meta"], lookup) == [["os"], ["meta"]]


def test_expand_empty(lookup):
    assert expand_query([], lookup) == []
    assert expand_query(["ti", "gia"], lookup) == []      # only small words: no empty groups


# a word typed twice is two groups: BM25 may count it twice, as it does for any repeated word
def test_expand_repeated_word(lookup):
    assert expand_query(["ptyxiakh", "ptyxiakh"], lookup) == [["ptyxiakh", "πτυχιακη"], ["ptyxiakh", "πτυχιακη"]]


# the chat words that the tokenizer now drops as stop words (D129)
def test_chat_stop_words():
    assert {"γιατι", "δηλαδη", "σαν", "κατι", "τιποτα"} <= STOP_WORDS
