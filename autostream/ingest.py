"""Document ingestion: load the PDFs in docs/ and split them into chunks."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    source: str          # file name the text came from, used for citations


def load_pdf(path: Path) -> str:
    """Extract the text of every page and normalise whitespace."""
    reader = PdfReader(str(path))
    lines = "\n".join(page.extract_text() or "" for page in reader.pages).strip().split("\n")
    # the first line is the document title; end it with a full stop so it is not merged
    # into the first sentence ("AutoStream Policies Refund policy: ...")
    if lines and not lines[0].rstrip().endswith((".", "?", "!", ":")):
        lines[0] = lines[0].rstrip() + "."
    return re.sub(r"\s+", " ", " ".join(lines)).strip()


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def chunk_text(text: str, source: str, chunk_size: int = 300, overlap: int = 1) -> list[Chunk]:
    """Pack whole sentences into chunks of about `chunk_size` characters.

    Sentences are never cut in half, and the last `overlap` sentences of a chunk
    are repeated at the start of the next, so a fact near a boundary is not lost.
    """
    if chunk_size < 50:
        raise ValueError("chunk_size must be at least 50 characters")
    sentences = split_sentences(text)
    chunks: list[Chunk] = []
    current: list[str] = []
    for sentence in sentences:
        if current and len(" ".join(current + [sentence])) > chunk_size:
            chunks.append(Chunk(f"{source}#{len(chunks)}", " ".join(current), source))
            current = current[-overlap:] if overlap else []
        current.append(sentence)
    if current:
        chunks.append(Chunk(f"{source}#{len(chunks)}", " ".join(current), source))
    return chunks


def load_corpus(docs_dir: Path, chunk_size: int = 300) -> list[Chunk]:
    """Load every PDF in docs_dir as chunks."""
    chunks: list[Chunk] = []
    for pdf in sorted(docs_dir.glob("*.pdf")):
        chunks += chunk_text(load_pdf(pdf), pdf.name, chunk_size)
    if not chunks:
        raise FileNotFoundError(f"No documents found in {docs_dir}")
    return chunks
