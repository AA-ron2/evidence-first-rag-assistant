import pytest

from rag_assistant.ingest import clean_text, split_text


def test_clean_text_removes_dot_leaders_and_extra_whitespace():
    assert clean_text("  Intro .......... 3\n\n  next\tline ") == "Intro 3 next line"


def test_split_text_overlaps_chunks():
    text = "abcdefghij"

    assert split_text(text, chunk_size=4, overlap=1) == ["abcd", "defg", "ghij", "j"]


def test_split_text_short_text_is_one_chunk():
    assert split_text("short", chunk_size=100, overlap=10) == ["short"]


def test_split_text_accepts_smallest_valid_settings():
    assert split_text("abc", chunk_size=1, overlap=0) == ["a", "b", "c"]


def test_split_text_empty_text_gives_no_chunks():
    assert split_text("", chunk_size=10, overlap=2) == []


@pytest.mark.parametrize(
    ("chunk_size", "overlap", "message"),
    [
        (0, 0, "chunk_size must be greater than 0"),
        (10, -1, "overlap cannot be negative"),
        (10, 10, "overlap must be smaller than chunk_size"),
    ],
)
def test_split_text_rejects_bad_settings(chunk_size, overlap, message):
    with pytest.raises(ValueError, match=f"^{message}$"):
        split_text("text", chunk_size=chunk_size, overlap=overlap)
