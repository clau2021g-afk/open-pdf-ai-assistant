import pytest

from pdfai.vectorstore import InMemoryVectorStore


def test_empty_store_search_returns_nothing():
    store = InMemoryVectorStore()
    assert store.search([1.0, 0.0], top_k=3) == []
    assert len(store) == 0


def test_add_and_search_returns_most_similar_first():
    store = InMemoryVectorStore()
    store.add(
        ids=["a", "b", "c"],
        texts=["about cats", "about dogs", "about finance"],
        embeddings=[[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]],
    )
    results = store.search([1.0, 0.0], top_k=2)
    assert len(results) == 2
    # "a" is an exact match, should be first
    assert results[0][0].id == "a"
    assert results[0][1] == pytest.approx(1.0)
    assert results[1][0].id == "b"


def test_top_k_limits_results():
    store = InMemoryVectorStore()
    store.add(
        ids=["1", "2", "3", "4"],
        texts=["t1", "t2", "t3", "t4"],
        embeddings=[[1, 0], [1, 0], [1, 0], [1, 0]],
    )
    assert len(store.search([1, 0], top_k=2)) == 2
    assert len(store.search([1, 0], top_k=10)) == 4


def test_mismatched_lengths_raise():
    store = InMemoryVectorStore()
    with pytest.raises(ValueError):
        store.add(ids=["a"], texts=["x", "y"], embeddings=[[1, 0]])


def test_clear_empties_the_store():
    store = InMemoryVectorStore()
    store.add(ids=["a"], texts=["x"], embeddings=[[1, 0]])
    assert len(store) == 1
    store.clear()
    assert len(store) == 0


def test_metadata_is_preserved():
    store = InMemoryVectorStore()
    store.add(
        ids=["a"],
        texts=["hello"],
        embeddings=[[1, 0]],
        metadatas=[{"source": "doc.pdf", "page": 1}],
    )
    results = store.search([1, 0], top_k=1)
    assert results[0][0].metadata == {"source": "doc.pdf", "page": 1}


def test_zero_vector_query_returns_empty():
    store = InMemoryVectorStore()
    store.add(ids=["a"], texts=["x"], embeddings=[[1, 0]])
    assert store.search([0, 0], top_k=1) == []
