import re

from src.config import (
    ABSTENTION_THRESHOLD,
    TOP_K,
)
from src.generator import generate_answer
from src.retriever import Retriever


DUTCH_MARKERS = {
    "hoe",
    "wat",
    "waar",
    "waarom",
    "welke",
    "welk",
    "wie",
    "ik",
    "jij",
    "je",
    "de",
    "het",
    "een",
    "van",
    "voor",
    "met",
    "om",
    "zijn",
    "wordt",
    "kunnen",
    "moeten",
}


def is_dutch(question: str) -> bool:
    """
    Lightweight deterministic language check for the
    Dutch/English proof-of-concept.
    """

    words = set(
        re.findall(
            r"\b[\w'-]+\b",
            question.lower(),
        )
    )

    matches = words & DUTCH_MARKERS

    return len(matches) >= 2


def refusal_message(question: str) -> str:
    """
    Return an abstention message in the same supported language
    as the user's question.
    """

    if is_dutch(question):
        return (
            "Ik kan deze vraag niet betrouwbaar "
            "beantwoorden op basis van de "
            "aangeleverde documenten."
        )

    return (
        "I cannot answer this question reliably "
        "from the supplied documents."
    )


class EvidenceFirstRAG:
    """
    Evidence-grounded Retrieval-Augmented Generation pipeline.

    Workflow:
    1. Retrieve the most relevant document chunks.
    2. Inspect the top retrieval score.
    3. Abstain if the score is below the calibrated threshold.
    4. Otherwise send the retrieved evidence to the local LLM.
    """

    def __init__(self) -> None:
        self.retriever = Retriever()

    def ask(
        self,
        question: str,
    ) -> dict:
        """
        Answer a question using retrieved evidence.

        Returns:
            dict containing:
            - question
            - answer
            - sources
            - top_score
            - abstained
        """

        if not question.strip():
            raise ValueError(
                "Question cannot be empty."
            )

        contexts = self.retriever.search(
            question,
            k=TOP_K,
        )

        top_score = contexts[0]["score"]

        abstained = (
            top_score < ABSTENTION_THRESHOLD
        )

        if abstained:
            answer = refusal_message(
                question
            )
        else:
            answer = generate_answer(
                question,
                contexts,
            )

        return {
            "question": question,
            "answer": answer,
            "sources": contexts,
            "top_score": top_score,
            "abstained": abstained,
        }


def print_response(
    result: dict,
) -> None:
    """
    Pretty-print a complete RAG result in the terminal.
    """

    print("\n" + "=" * 80)
    print("ANSWER")
    print("=" * 80)

    print(result["answer"])

    print(
        f"\nTop retrieval score: "
        f"{result['top_score']:.4f}"
    )

    print(
        f"Abstained: "
        f"{result['abstained']}"
    )

    print("\n" + "=" * 80)
    print("RETRIEVED EVIDENCE")
    print("=" * 80)

    for index, source in enumerate(
        result["sources"],
        start=1,
    ):
        print(
            f"\n[S{index}] "
            f"{source['source']} "
            f"— page {source['page']} "
            f"— score {source['score']:.4f}"
        )


def main() -> None:
    """
    Simple smoke test covering:
    - normal Dutch grounding
    - cross-lingual grounding
    - unsupported-query abstention
    """

    rag = EvidenceFirstRAG()

    questions = [
        (
            "Welke vaardigheden hebben studenten nodig "
            "om verantwoord met AI om te gaan?"
        ),
        (
            "Welke risico's brengt generatieve AI "
            "met zich mee voor privacy?"
        ),
        (
            "Hoe vervang ik de koppeling van "
            "een Volkswagen Golf?"
        ),
    ]

    for question in questions:

        print("\n\n")
        print("#" * 80)
        print(
            f"QUESTION: {question}"
        )
        print("#" * 80)

        result = rag.ask(
            question
        )

        print_response(
            result
        )


if __name__ == "__main__":
    main()
