import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import (
    EMBEDDING_MODEL,
    TOP_K,
)
from src.ingest import load_corpus


class Retriever:
    """
    Semantic retriever using multilingual E5 embeddings.
    """

    def __init__(self) -> None:
        print("Loading corpus...")

        self.chunks = load_corpus()

        if not self.chunks:
            raise RuntimeError(
                "The corpus contains no chunks."
            )

        print(
            f"Loaded {len(self.chunks)} chunks."
        )

        print(
            f"Loading embedding model: "
            f"{EMBEDDING_MODEL}"
        )

        self.model = SentenceTransformer(
            EMBEDDING_MODEL
        )

        passages = [
            f"passage: {chunk['text']}"
            for chunk in self.chunks
        ]

        print("Creating passage embeddings...")

        self.embeddings = self.model.encode(
            passages,
            normalize_embeddings=True,
            show_progress_bar=True,
        )

        print(
            "Embedding matrix shape:",
            self.embeddings.shape,
        )

    def search(
        self,
        query: str,
        k: int = TOP_K,
    ) -> list[dict]:
        """
        Retrieve the k most semantically similar chunks.
        """

        if not query.strip():
            raise ValueError(
                "Query cannot be empty."
            )

        query_embedding = self.model.encode(
            [f"query: {query}"],
            normalize_embeddings=True,
        )[0]

        scores = (
            self.embeddings
            @ query_embedding
        )

        best_indices = np.argsort(
            scores
        )[::-1][:k]

        results = []

        for index in best_indices:

            result = dict(
                self.chunks[index]
            )

            result["score"] = float(
                scores[index]
            )

            results.append(result)

        return results


def print_results(
    query: str,
    results: list[dict],
) -> None:
    """
    Pretty-print retrieved passages.
    """

    print("\n" + "=" * 80)
    print(f"QUERY: {query}")
    print("=" * 80)

    for rank, result in enumerate(
        results,
        start=1,
    ):
        print(
            f"\nRank {rank}"
        )

        print(
            f"Score:  "
            f"{result['score']:.4f}"
        )

        print(
            f"Source: "
            f"{result['source']}"
        )

        print(
            f"Page:   "
            f"{result['page']}"
        )

        print("-" * 80)

        print(
            result["text"][:700]
        )


def main() -> None:

    retriever = Retriever()

    test_queries = [
        (
            "Welke risico's brengt generatieve AI "
            "met zich mee voor privacy?"
        ),
        (
        "Hoe vervang ik de koppeling "
        "van een Volkswagen Golf?"
        ),
    ]

    for query in test_queries:

        results = retriever.search(
            query
        )

        print_results(
            query,
            results,
        )


if __name__ == "__main__":
    main()