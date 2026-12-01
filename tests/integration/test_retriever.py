"""Real embedding model and real PDF parsing on a tiny generated corpus.

Slower than the unit tests (loads the model; the first run downloads it), but
needs no Ollama and no papers in data/raw.
"""

from functools import cache

import pymupdf
import pytest
from sentence_transformers import SentenceTransformer

import rag_assistant.ingest
import rag_assistant.retriever
from rag_assistant.retriever import Retriever


# Load the model once per test run instead of once per Retriever.
load_model_once = cache(SentenceTransformer)


ATTENTION_PAGE = (
    "Multi-head attention lets the Transformer attend to information from "
    "different representation subspaces at different positions. Each head "
    "computes scaled dot-product attention over queries, keys and values."
)
TOKENIZER_PAGE = (
    "Byte pair encoding builds a subword vocabulary by repeatedly merging the "
    "most frequent pair of adjacent symbols, so rare words are split into "
    "known subword units instead of being mapped to an unknown token."
)


def write_pdf(path, pages):
    document = pymupdf.open()
    for text in pages:
        page = document.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 550, 800), text)
    document.save(path)
    document.close()


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    data_dir = tmp_path / "raw"
    artifacts = tmp_path / "artifacts"
    data_dir.mkdir()

    monkeypatch.setattr(rag_assistant.retriever, "SentenceTransformer", load_model_once)
    monkeypatch.setattr(rag_assistant.ingest, "DATA_DIR", data_dir)
    monkeypatch.setattr(rag_assistant.retriever, "ARTIFACTS_DIR", artifacts)
    monkeypatch.setattr(rag_assistant.retriever, "EMBEDDINGS_PATH", artifacts / "passage_embeddings.npy")
    monkeypatch.setattr(rag_assistant.retriever, "CACHE_META_PATH", artifacts / "embedding_cache.json")

    write_pdf(data_dir / "paper.pdf", [ATTENTION_PAGE, TOKENIZER_PAGE])
    return data_dir, artifacts


@pytest.mark.parametrize(
    ("question", "expected_page"),
    [
        ("How does multi-head attention work?", 1),
        ("Hoe splitst byte pair encoding zeldzame woorden op?", 2),  # Dutch question, English text
    ],
)
def test_search_returns_the_right_page(corpus, question, expected_page):
    results = Retriever().search(question, k=2)

    assert results[0]["source"] == "paper.pdf"
    assert results[0]["page"] == expected_page
    assert results[0]["score"] > results[1]["score"]


def test_embedding_cache_is_reused_then_rebuilt_when_corpus_changes(corpus):
    data_dir, artifacts = corpus
    embeddings_file = artifacts / "passage_embeddings.npy"

    assert Retriever().embeddings.shape == (2, 384)
    first_write = embeddings_file.stat().st_mtime_ns

    Retriever()
    assert embeddings_file.stat().st_mtime_ns == first_write  # cache hit

    write_pdf(data_dir / "extra.pdf", [ATTENTION_PAGE + " Extra page about positional encodings."])
    assert Retriever().embeddings.shape == (3, 384)  # rebuilt
