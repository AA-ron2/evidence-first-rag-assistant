from pathlib import Path
import pymupdf
import re

from rag_assistant.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DATA_DIR,
    MIN_CHUNK_CHARS,
)

def clean_text(text: str) -> str:
    """
    Normalize PDF text and remove common formatting noise.
    """

    # Remove long dotted leaders commonly found in tables of contents.
    text = re.sub(r"\.{3,}", " ", text)

    # Collapse repeated whitespace.
    text = " ".join(text.split())

    return text.strip()

def split_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """
    Split text into overlapping character-based chunks.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")

    if overlap < 0:
        raise ValueError("overlap cannot be negative")

    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks = []

    start = 0
    step = chunk_size - overlap

    while start < len(text):
        end = start + chunk_size

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += step

    return chunks

def extract_pdf(path: Path) -> list[dict]:
    """
    Extract page-aware chunks from one PDF.
    """
    records = []

    with pymupdf.open(path) as document:

        for page_number, page in enumerate(
            document,
            start=1,
        ):
            text = page.get_text(
                "text",
                sort=True,
            )

            text = clean_text(text)

            if not text:
                continue

            page_chunks = split_text(text)

            for chunk_number, chunk in enumerate(
                page_chunks,
                start=1,
            ):
                if len(chunk) < MIN_CHUNK_CHARS:
                    continue

                records.append(
                    {
                        "source": path.name,
                        "page": page_number,
                        "chunk": chunk_number,
                        "text": chunk,
                    }
                )

    return records

def load_corpus() -> list[dict]:
    """
    Load all PDFs from the configured raw-data directory.
    """
    if not DATA_DIR.exists():
        raise FileNotFoundError(
            f"Data directory does not exist: {DATA_DIR}"
        )

    pdf_paths = sorted(DATA_DIR.glob("*.pdf"))

    if not pdf_paths:
        raise FileNotFoundError(
            f"No PDF files found in {DATA_DIR}"
        )

    records = []

    for pdf_path in pdf_paths:
        print(f"Processing: {pdf_path.name}")
        records.extend(extract_pdf(pdf_path))

    return records

def main() -> None:
    corpus = load_corpus()

    sources = sorted(
        set(item["source"] for item in corpus)
    )

    print("\n" + "=" * 80)

    print(
        f"Loaded {len(corpus)} chunks "
        f"from {len(sources)} PDFs."
    )

    print("\nChunks per document:")

    for source in sources:
        count = sum(
            1
            for item in corpus
            if item["source"] == source
        )

        print(f"  - {source}: {count}")

    print("\nExample chunks:")

    for item in corpus[:5]:
        print("\n" + "=" * 80)
        print(f"Source: {item['source']}")
        print(f"Page:   {item['page']}")
        print(f"Chunk:  {item['chunk']}")
        print("-" * 80)
        print(item["text"][:500])


if __name__ == "__main__":
    main()