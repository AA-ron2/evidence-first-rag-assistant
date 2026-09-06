from src.config import TOP_K
from src.generator import generate_answer
from src.retriever import Retriever


class EvidenceFirstRAG:
    """
    Retrieval-Augmented Generation pipeline.

    Version 1:
    - retrieve evidence
    - generate an answer grounded in that evidence

    Abstention calibration will be added after evaluation.
    """

    def __init__(self) -> None:
        self.retriever = Retriever()

    def ask(
        self,
        question: str,
    ) -> dict:
        """
        Retrieve evidence and generate an answer.
        """

        contexts = self.retriever.search(
            question,
            k=TOP_K,
        )

        answer = generate_answer(
            question,
            contexts,
        )

        return {
            "question": question,
            "answer": answer,
            "sources": contexts,
        }


def print_response(result: dict) -> None:

    print("\n" + "=" * 80)
    print("ANSWER")
    print("=" * 80)

    print(result["answer"])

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
            "Hoe vervang ik de koppeling "
            "van een Volkswagen Golf?"
        ),
    ]

    for question in questions:

        print("\n\n")
        print("#" * 80)
        print(f"QUESTION: {question}")
        print("#" * 80)

        result = rag.ask(question)

        print_response(result)


if __name__ == "__main__":
    main()