import pytest

from autostream import config
from autostream.ingest import chunk_text, load_corpus, load_pdf, split_sentences


def test_every_pdf_is_loaded():
    sources = {c.source for c in load_corpus(config.DOCS_DIR)}
    assert sources == {"AutoStream_FAQ.pdf", "AutoStream_Policies.pdf", "AutoStream_Pricing.pdf"}


def test_pdf_title_is_not_merged_into_first_sentence():
    text = load_pdf(config.DOCS_DIR / "AutoStream_Policies.pdf")
    assert text.startswith("AutoStream Policies. Refund policy:")


def test_chunks_respect_size_and_never_cut_a_sentence():
    text = load_pdf(config.DOCS_DIR / "AutoStream_Pricing.pdf")
    sentences = set(split_sentences(text))
    for chunk in chunk_text(text, "x.pdf", chunk_size=200):
        assert all(s in sentences for s in split_sentences(chunk.text))
        # a chunk may only exceed the size when a single sentence is longer than it
        assert len(chunk.text) <= 200 or len(split_sentences(chunk.text)) <= 2


def test_overlap_repeats_the_last_sentence():
    text = "One is here. Two is here. Three is here. Four is here."
    chunks = chunk_text(text, "x.pdf", chunk_size=50, overlap=1)
    last_of_first = split_sentences(chunks[0].text)[-1]
    assert chunks[1].text.startswith(last_of_first)


def test_tiny_chunk_size_is_rejected():
    with pytest.raises(ValueError):
        chunk_text("Some text here.", "x.pdf", chunk_size=10)
