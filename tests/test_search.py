"""Tests for the parts that the experiments and the backend share."""

from bm25 import question_vector, tokenize, word_id
from prepare_chunks import split_page
from utils.answer_text import split_answer
from utils.fusion import combine


def pages(*numbers):
    return [{"doc_name": "pdf", "page_id": number} for number in numbers]


def test_fair_rrf_does_not_punish_scanned_pages():
    # Page 7 is scanned: best in the image search, and impossible to find by text
    text, images = pages(1, 2, 3), pages(7, 2, 1)
    with_text = {("pdf", 1), ("pdf", 2), ("pdf", 3)}
    assert combine(text, images, with_text, fair=False)[0] == pages(1)[0]
    assert combine(text, images, with_text, fair=True)[0] == pages(7)[0]


def test_split_page_repeats_words_between_chunks():
    words = [str(number) for number in range(300)]
    first, second = split_page(" ".join(words))
    assert first.split() == words[:200]
    assert second.split() == words[160:]


def test_split_page_ignores_pages_without_text():
    assert split_page("only four words here") == []


def test_tokenize_keeps_numbers_and_drops_stopwords():
    assert tokenize("What was the goodwill of $11,258 in 2.5 years?") == ["goodwill", "11258", "2.5", "years"]


def test_question_counts_every_word_once():
    assert question_vector("cash and cash").indices == [word_id("cash")]


def test_split_answer_uses_the_first_answer():
    assert split_answer("Answer: 17.5%\nSource: Page 2\nAnswer: 9%\nSource: 3") == ("17.5%", 2)
    assert split_answer("NOT FOUND") == ("NOT FOUND", None)
