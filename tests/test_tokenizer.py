# the tokenizer of BM25 (Step 7, R1): the same for chunks and questions
# each word gives its whole form and its parts, so "playerMovement", "player_movement" and "player movement" meet
import pytest

from rag_fs.index.tokenizer import STOP_WORDS, TokenizerOptions, normalize, tokenize

ALL = TokenizerOptions(stop_words=False)


# --- normalize: no accents, lower case, one sigma ---

def test_normalize_greek():
    assert normalize("Πτυχιακή") == "πτυχιακη"
    assert normalize("ΠΡΟΣΟΧΉΣ") == "προσοχησ"
    assert normalize("προσοχής") == "προσοχησ"


def test_normalize_dialytika():
    assert normalize("Ϊ ΐ ϋ ΰ") == "ι ι υ υ"


def test_normalize_latin():
    assert normalize("Café Ñandú") == "cafe nandu"


# NFKD and not NFD: text from pdf has ligatures and superscripts
def test_normalize_pdf_characters():
    assert normalize("ﬁle ﬂow m²") == "file flow m2"


# --- plain words ---

def test_empty_and_blank():
    assert tokenize("") == []
    assert tokenize("   \n\t ") == []


def test_only_punctuation():
    assert tokenize("!!! ... ;;; --- ()[]{} « » · ;") == []


# a run of underscores (lines of a form) has no letter or digit, so it is no word
def test_no_letter_no_token():
    assert tokenize("Όνομα: ________ ____") == ["ονομα"]


def test_words_in_order_with_repeats():
    # the repeats stay: BM25 counts how many times a word is in a chunk
    assert tokenize("data, Data; DATA.", ALL) == ["data", "data", "data"]


def test_whitespace_kinds():
    assert tokenize("alpha\tbeta\ngamma\r\ndelta", ALL) == ["alpha", "beta", "gamma", "delta"]


def test_greek_sentence():
    assert tokenize("Η Πτυχιακή μου είναι έτοιμη.", ALL) == ["η", "πτυχιακη", "μου", "ειναι", "ετοιμη"]


# the Greek question mark is ";" and the Greek colon is "·"
def test_greek_punctuation():
    assert tokenize("ναι· όχι;", ALL) == ["ναι", "οχι"]


def test_final_sigma_everywhere():
    assert tokenize("ΣΑΣ σας Σας", ALL) == ["σασ", "σασ", "σασ"]


def test_numbers():
    assert tokenize("2024 0031 7", ALL) == ["2024", "0031", "7"]


# --- stop words ---

def test_stop_words_go():
    assert tokenize("Τι δήλωσα στην πτυχιακή;") == ["δηλωσα", "πτυχιακη"]
    assert tokenize("What is the size of my file") == ["is", "size", "file"]


def test_stop_words_kept_when_off():
    assert tokenize("the a of", ALL) == ["the", "a", "of"]
    assert tokenize("the a of") == []


# words that are also code keywords never go: "for x in range" must still be found
def test_code_keywords_stay():
    assert tokenize("for x in range if not and or with this do where is") == [
        "for", "x", "in", "range", "if", "not", "and", "or", "with", "this", "do", "where", "is"]


# the list is compared with normalized tokens, so it must be written like them (no accents, no ς)
def test_stop_list_is_normalized():
    assert STOP_WORDS
    for w in STOP_WORDS:
        assert normalize(w) == w, w


def test_stop_words_default_is_on():
    assert TokenizerOptions().stop_words is True


# a stop word inside a longer name: the name stays, the small part goes
def test_stop_word_inside_a_name():
    assert tokenize("the_end") == ["the_end", "theend", "end"]


# --- names: the whole form, then the parts ---

def test_camel_case():
    assert tokenize("playerMovement") == ["playermovement", "player", "movement"]


def test_snake_case_meets_camel_case():
    assert tokenize("player_movement") == ["player_movement", "playermovement", "player", "movement"]
    common = set(tokenize("playerMovement")) & set(tokenize("player_movement"))
    assert {"playermovement", "player", "movement"} <= common


def test_upper_run_then_word():
    assert tokenize("HTTPServer") == ["httpserver", "http", "server"]
    assert tokenize("parseXMLFile") == ["parsexmlfile", "parse", "xml", "file"]


def test_all_upper_is_one_word():
    assert tokenize("README ΠΤΥΧΙΑΚΗ") == ["readme", "πτυχιακη"]


def test_greek_camel_case():
    assert tokenize("ΤοΚείμενο", ALL) == ["τοκειμενο", "το", "κειμενο"]


def test_hyphen_word_and_joined():
    assert tokenize("e-mail", ALL) == ["e-mail", "email", "e", "mail"]


def test_id_with_hyphens():
    assert tokenize("INV-2024-0031") == ["inv-2024-0031", "inv20240031", "inv", "2024", "0031"]


def test_joined_with_digits():
    assert tokenize("covid-19") == ["covid-19", "covid19", "covid", "19"]


def test_leading_and_trailing_underscores():
    assert tokenize("__init__") == ["__init__", "init"]


# a hyphen joins only between two word characters
def test_hyphen_not_between_words():
    assert tokenize("--force -x y- x--y", ALL) == ["force", "x", "y", "x", "y"]


# --- letters and digits ---

def test_course_code():
    assert tokenize("cs345") == ["cs345", "cs", "345"]
    assert tokenize("ΗΥ345") == ["ηυ345", "ηυ", "345"]


def test_one_switch_splits():
    assert tokenize("utf8 2nd") == ["utf8", "utf", "8", "2nd", "2", "nd"]


# a hash or a long id switches many times: it stays whole, or it would give many junk tokens
def test_many_switches_stay_whole():
    assert tokenize("87103a2c a1b2") == ["87103a2c", "a1b2"]


def test_camel_part_with_digits():
    assert tokenize("parseXml2") == ["parsexml2", "parse", "xml2", "xml", "2"]


# --- files, paths, dates ---

def test_file_name():
    assert tokenize("budget_2024.xlsx") == [
        "budget_2024.xlsx", "budget_2024", "budget2024", "budget", "2024", "xlsx"]


def test_file_name_in_a_sentence():
    # the dot at the end of the sentence is not part of the name
    assert tokenize("Δες το main.py.", ALL) == ["δεσ", "το", "main.py", "main", "py"]
    assert tokenize("(main.py),") == ["main.py", "main", "py"]


def test_dunder_file():
    assert tokenize("__init__.py") == ["__init__.py", "__init__", "init", "py"]


def test_two_extensions():
    assert tokenize("data.tar.gz") == ["data.tar.gz", "data.tar", "data", "tar", "gz"]


def test_hyphen_file_name():
    assert tokenize("my-notes.md", ALL) == ["my-notes.md", "my-notes", "mynotes", "my", "notes", "md"]


def test_unix_path():
    assert tokenize("src/rag_fs/cli.py") == [
        "src/rag_fs/cli.py", "src/rag_fs/cli", "src", "rag_fs", "ragfs", "rag", "fs", "cli", "py"]


def test_windows_path():
    assert tokenize(r"C:\Docs\Work\notes.txt") == [
        r"c:\docs\work\notes.txt", r"c:\docs\work\notes", "c", "docs", "work", "notes", "txt"]


# "://" and ":\" are two joiners in a row, but they keep a link or a drive in one name
def test_link():
    assert tokenize("https://example.com/docs/index.html") == [
        "https://example.com/docs/index.html", "https://example.com/docs/index",
        "https", "example", "com", "docs", "index", "html"]


def test_greek_file_name():
    assert tokenize("Εργασία_Τελική.docx") == [
        "εργασια_τελικη.docx", "εργασια_τελικη", "εργασιατελικη", "εργασια", "τελικη", "docx"]


def test_date_and_time():
    assert tokenize("28/11/2026 10:30") == ["28/11/2026", "28", "11", "2026", "10:30", "10", "30"]


def test_decimal():
    assert tokenize("3.14") == ["3.14", "3", "14"]


def test_email_address():
    assert tokenize("user@example.com") == ["user@example.com", "user@example", "user", "example", "com"]


# --- the same for chunks and questions ---

# a word from a name and the same word typed alone give the same token
def test_question_meets_the_name():
    chunk = set(tokenize("def updatePlayerMovement(self):"))
    question = tokenize("player movement")
    assert question == ["player", "movement"]
    assert set(question) <= chunk


def test_accents_do_not_matter():
    assert tokenize("ΠΤΥΧΙΑΚΗ") == tokenize("πτυχιακή") == tokenize("Πτυχιακη")


def test_options_are_frozen():
    with pytest.raises(AttributeError):
        TokenizerOptions().stop_words = False  # type: ignore[misc]
