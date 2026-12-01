import re

from rag_assistant.config import (
    ABSTENTION_THRESHOLD,
    TOP_K,
)
from rag_assistant.generator import generate_answer
from rag_assistant.retriever import Retriever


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
    3. Abstain if the score is below the threshold.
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
