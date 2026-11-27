import pytest

from pdfai.chunking import chunk_text


def test_empty_text_returns_no_chunks():
    assert chunk_text("") == []
    assert chunk_text("   \n  ") == []


def test_short_text_returns_single_chunk():
    chunks = chunk_text("hello world", chunk_size=1000, chunk_overlap=100)
    assert len(chunks) == 1
    assert chunks[0].text == "hello world"
    assert chunks[0].index == 0


def test_long_text_is_split_into_multiple_chunks():
    text = "word " * 1000  # 5000 characters
    chunks = chunk_text(text, chunk_size=500, chunk_overlap=50)
    assert len(chunks) > 1
    # every chunk should respect (roughly) the requested size
    for chunk in chunks:
        assert len(chunk.text) <= 500


def test_chunks_cover_the_whole_text_without_losing_words():
    text = "The quick brown fox jumps over the lazy dog. " * 50
    chunks = chunk_text(text, chunk_size=200, chunk_overlap=20)
    reconstructed_words = set()
    for chunk in chunks:
        reconstructed_words.update(chunk.text.split())
    original_words = set(text.split())
    assert original_words.issubset(reconstructed_words)


def test_chunk_indices_are_sequential():
    text = "word " * 500
    chunks = chunk_text(text, chunk_size=300, chunk_overlap=30)
    indices = [chunk.index for chunk in chunks]
    assert indices == list(range(len(chunks)))


def test_rejects_invalid_chunk_size():
    with pytest.raises(ValueError):
        chunk_text("some text", chunk_size=0)


def test_rejects_overlap_larger_than_chunk_size():
    with pytest.raises(ValueError):
        chunk_text("some text", chunk_size=100, chunk_overlap=100)


def test_rejects_negative_overlap():
    with pytest.raises(ValueError):
        chunk_text("some text", chunk_size=100, chunk_overlap=-1)


def test_always_makes_forward_progress_on_pathological_input():
    # A single very long "word" with no spaces must not infinite-loop.
    text = "a" * 5000
    chunks = chunk_text(text, chunk_size=100, chunk_overlap=90)
    assert len(chunks) > 0
    full_text = "".join(chunk.text for chunk in chunks)
    assert "a" in full_text
