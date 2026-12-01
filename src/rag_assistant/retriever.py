import hashlib
import json

import numpy as np
from sentence_transformers import SentenceTransformer

from rag_assistant.config import (
    ARTIFACTS_DIR,
    EMBEDDING_MODEL,
    TOP_K,
)
from rag_assistant.ingest import load_corpus


EMBEDDINGS_PATH = (
    ARTIFACTS_DIR
    / "passage_embeddings.npy"
)

CACHE_META_PATH = (
    ARTIFACTS_DIR
    / "embedding_cache.json"
)


def corpus_hash(
    chunks: list[dict],
) -> str:
    """
    Create a deterministic fingerprint of the
    corpus and embedding model.
    """

    hasher = hashlib.sha256()

    hasher.update(
        EMBEDDING_MODEL.encode("utf-8")
    )

    for chunk in chunks:

        payload = (
            f"{chunk['source']}|"
            f"{chunk['page']}|"
            f"{chunk['chunk']}|"
            f"{chunk['text']}"
        )

        hasher.update(
            payload.encode("utf-8")
        )

    return hasher.hexdigest()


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

        self.embeddings = (
            self._load_or_create_embeddings()
        )

        print(
            "Embedding matrix shape:",
            self.embeddings.shape,
        )

    def _load_or_create_embeddings(
        self,
    ) -> np.ndarray:
        """
        Load cached embeddings when the corpus
        has not changed. Otherwise rebuild them.
        """

        ARTIFACTS_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        current_hash = corpus_hash(
            self.chunks
        )

        cache_valid = False

        if (
            EMBEDDINGS_PATH.exists()
            and CACHE_META_PATH.exists()
        ):
            try:
                with open(
                    CACHE_META_PATH,
                    encoding="utf-8",
                ) as file:
                    metadata = json.load(file)

                cache_valid = (
                    metadata.get("corpus_hash")
                    == current_hash
                    and metadata.get(
                        "embedding_model"
                    )
                    == EMBEDDING_MODEL
                )

            except (
                json.JSONDecodeError,
                OSError,
            ):
                cache_valid = False

        if cache_valid:

            print(
                "Loading cached passage embeddings..."
            )

            embeddings = np.load(
                EMBEDDINGS_PATH
            )

            if (
                embeddings.shape[0]
                == len(self.chunks)
            ):
                return embeddings

            print(
                "Cached embedding count does "
                "not match corpus. Rebuilding..."
            )

        passages = [
            f"passage: {chunk['text']}"
            for chunk in self.chunks
        ]

        print(
            "Creating passage embeddings..."
        )

        embeddings = self.model.encode(
            passages,
            normalize_embeddings=True,
            show_progress_bar=True,
        )

        np.save(
            EMBEDDINGS_PATH,
            embeddings,
        )

        metadata = {
            "corpus_hash": current_hash,
            "embedding_model":
                EMBEDDING_MODEL,
            "chunk_count":
                len(self.chunks),
            "embedding_dimensions":
                int(embeddings.shape[1]),
        }

        with open(
            CACHE_META_PATH,
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                metadata,
                file,
                indent=2,
            )

        print(
            "Saved passage embedding cache."
        )

        return embeddings

    def search(
        self,
        query: str,
        k: int = TOP_K,
    ) -> list[dict]:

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