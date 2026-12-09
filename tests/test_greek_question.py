# a question in greeklish becomes greek before the embedding (R3.2a, D139, D140): the model does not read greeklish
# the words are found by their sound among the words of the index, the most common first
import pytest

from rag_fs.index.greeklish import GREEK_ONE, GreeklishLookup, greek_question

# words of the index: how many chunks have each one
VOCAB = {"μερα": 19, "μαιρα": 3, "παραδοση": 81, "παραδοσησ": 80, "εργασιασ": 30, "δεικτεσ": 41, "στατιστικη": 12,
         "σοκολατα": 4, "βιβλιοθηκη": 25, "πανεπιστημιου": 60, "νομιζω": 2, "συναρτηση": 33,
         "mera": 2, "java": 1385, "project": 2975, "pointers": 370, "c": 8075, "python": 631, "data": 900, "δατα": 1}


@pytest.fixture(scope="module")
def lookup():
    return GreeklishLookup(VOCAB)


def convert(text, vocab=None):
    return greek_question(text, GreeklishLookup(vocab) if vocab is not None else GreeklishLookup(VOCAB))


# --- what stays as it was ---

@pytest.mark.parametrize("question", ["Πότε είναι η παράδοση της εργασίας;", "where is the java project", "python data",
                                      "ti einai oi pointers", "ti einai", "C++ 2024", "", "   ", "!!", "τι einai to java",
                                      "  Πότε   είναι\tη παράδοση; "])
def test_unchanged(lookup, question):
    assert greek_question(question, lookup) == question


# --- greeklish ---

def test_the_example_of_d139(lookup):
    assert greek_question("poia mera einai h paradosh ths ergasias?", lookup) == "μερα παραδοση εργασιας"


@pytest.mark.parametrize("question,expected", [
    ("mera", "μερα"),
    ("MERA Paradosh", "μερα παραδοση"),
    ("paradosh?", "παραδοση"),
    ("(mera)", "μερα"),
    ("parádosh", "παραδοση"),
    ("pou einai h vivliothiki tou panepistimiou", "βιβλιοθηκη πανεπιστημιου"),
    ("pws grafw mia synarthsh sthn python", "grafw συναρτηση python"),
])
def test_greeklish(lookup, question, expected):
    assert greek_question(question, lookup) == expected


# english words, names and code stay as they were written, with their capitals and symbols
@pytest.mark.parametrize("question,expected", [("deiktes sth C", "δεικτες C"), ("paradosh C++", "παραδοση C++"),
                                               ("paradosh tou Java project", "παραδοση Java project"),
                                               ("paradosh 2024", "παραδοση 2024"), ("paradosh, java!", "παραδοση java!")])
def test_other_words_stay(lookup, question, expected):
    assert greek_question(question, lookup) == expected


# greek words in the question stay as they are, also the small ones
def test_greek_and_greeklish(lookup):
    assert greek_question("Πότε είναι η paradosh", lookup) == "Πότε είναι η παραδοση"


# the small words of greeklish (που, της, ...) go: they cannot be found by sound and the model does not need them
@pytest.mark.parametrize("question", ["ti einai h mera", "h mera", "mera ths", "to na h mera"])
def test_small_words_go(lookup, question):
    assert greek_question(question, lookup) == "μερα"


# --- which greek word ---

# the most common of the words that sound the same
def test_most_common(lookup):
    assert greek_question("mera", lookup) == "μερα"
    assert convert("mera", {"μερα": 3, "μαιρα": 19}) == "μαιρα"


# the latin word stays when the files have it more often than the greek one
@pytest.mark.parametrize("latin,greek,expected", [(50, 19, "mera"), (19, 19, "mera"), (18, 19, "μερα"), (0, 1, "μερα")])
def test_latin_or_greek(latin, greek, expected):
    assert convert("mera", {"mera": latin, "μερα": greek}) == expected


def test_data_stays(lookup):
    assert greek_question("data", lookup) == "data"


# a word that is not in the files stays latin
def test_unknown_word(lookup):
    assert greek_question("keik me sokolata", lookup) == "keik σοκολατα"


# greek stop words are never the answer for a normal word
def test_no_stop_words():
    assert convert("pou mera", {"πουμ": 1, "μερα": 2}) == "μερα"
    assert convert("pws", {}) == "pws"


# words that are english too (meta, pos, ego) are not small, but their greek form is a stop word: they stay
def test_english_that_sounds_greek():
    assert convert("meta mera", {"μετα": 500, "μερα": 19, "meta": 3}) == "meta μερα"


# --- short forms of the chat ---

# a short form of a small word goes; one of a normal word becomes the word, even if the files do not have it
def test_short_forms(lookup):
    assert greek_question("nmz", lookup) == "νομιζω"
    assert greek_question("gt mera", lookup) == "μερα"
    assert greek_question("nmz java", lookup) == "νομιζω java"
    assert convert("nmz", {}) == "νομιζω"


# --- the final sigma ---

def test_final_sigma(lookup):
    assert greek_question("ergasias", lookup) == "εργασιας"
    assert greek_question("deiktes", lookup) == "δεικτες"
    assert greek_question("statistikh", lookup) == "στατιστικη"


def test_sigma_inside_stays():
    assert convert("sos", {"σοσ": 3}) == "σος"
    assert convert("sosta", {"σοστα": 3}) == "σοστα"


# --- many words: written in greeklish the simple way, back to the same word ---

WORDS = ["βιβλιοθηκη", "πανεπιστημιο", "εργασια", "μαθημα", "εξεταση", "βαθμολογια", "συναρτηση", "μεταβλητη",
         "προγραμμα", "αρχειο", "φακελοσ", "εικονα", "κειμενο", "ημερομηνια", "προθεσμια", "λυση", "ασκηση",
         "παρουσιαση", "αναφορα", "πινακασ", "γραφημα", "δικτυο", "βαση", "δεδομενα", "αλγοριθμοσ"]


def simple_greeklish(word):
    return "".join(GREEK_ONE.get(c, c) for c in word)


@pytest.mark.parametrize("word", WORDS)
def test_round_trip(word):
    vocab = {w: 10 for w in WORDS}
    expected = word[:-1] + "ς" if word.endswith("σ") else word
    assert convert(simple_greeklish(word), vocab) == expected


def test_round_trip_sentence():
    vocab = {w: 10 for w in WORDS}
    question = "pou einai to " + " ".join(simple_greeklish(w) for w in WORDS[:6]) + " tou mathimatos?"
    assert convert(question, vocab) == " ".join(WORDS[:6]) + " mathimatos?"


# --- it does not change anything ---

def test_same_answer_twice(lookup):
    before = dict(lookup.vocabulary)
    first = greek_question("poia mera einai h paradosh", lookup)
    assert greek_question("poia mera einai h paradosh", lookup) == first
    assert lookup.vocabulary == before


def test_returns_a_string(lookup):
    assert type(greek_question("mera", lookup)) is str and type(greek_question("java", lookup)) is str
