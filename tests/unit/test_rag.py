import pytest

import rag_assistant.rag
from rag_assistant.config import ABSTENTION_THRESHOLD, TOP_K
from rag_assistant.generator import clean_model_output, format_evidence
from rag_assistant.rag import EvidenceFirstRAG, is_dutch, refusal_message


class FakeRetriever:
    def __init__(self, score):
        self.score = score
        self.k = None
        self.question = None

    def search(self, question, k):
        self.question = question
        self.k = k
        return [{"source": "paper.pdf", "page": 4, "chunk": 1, "text": "evidence", "score": self.score}]


def make_rag(score, monkeypatch):
    calls = []
    monkeypatch.setattr(rag_assistant.rag, "generate_answer", lambda q, c: calls.append((q, c)) or "answer [S1]")

    # ponytail: skip __init__, which loads the embedding model and all PDFs
    rag = EvidenceFirstRAG.__new__(EvidenceFirstRAG)
    rag.retriever = FakeRetriever(score)
    return rag, calls


class TestAsk:
    class TestHappyFlow:
        def test_answers_with_sources(self, monkeypatch):
            rag, calls = make_rag(ABSTENTION_THRESHOLD, monkeypatch)

            result = rag.ask("How does attention work?")
            sources = [{"source": "paper.pdf", "page": 4, "chunk": 1, "text": "evidence", "score": ABSTENTION_THRESHOLD}]

            assert (rag.retriever.question, rag.retriever.k) == ("How does attention work?", TOP_K)
            assert calls == [("How does attention work?", sources)]  # the LLM gets the retrieved passages
            assert result == {
                "question": "How does attention work?",
                "answer": "answer [S1]",
                "sources": sources,
                "top_score": ABSTENTION_THRESHOLD,
                "abstained": False,
            }

    class TestSadFlow:
        def test_refuses_off_topic_question_without_llm(self, monkeypatch):
            rag, calls = make_rag(ABSTENTION_THRESHOLD - 0.01, monkeypatch)

            result = rag.ask("Hoe vervang ik de koppeling van een Volkswagen Golf?")

            assert result["abstained"] is True
            assert result["answer"].startswith("Ik kan deze vraag niet")
            assert calls == []

        def test_rejects_empty_question(self, monkeypatch):
            rag, _ = make_rag(1.0, monkeypatch)

            with pytest.raises(ValueError, match="^Question cannot be empty.$"):
                rag.ask("   ")


@pytest.mark.parametrize(
    ("question", "dutch"),
    [
        ("Waarom helpt retrieval tegen hallucinaties van een taalmodel?", True),
        ("How does multi-head attention work in the Transformer?", False),
        ("Wat is een token?", True),  # exactly two markers is enough
        ("Wat is BPE?", False),  # one marker is not
    ],
)
def test_is_dutch(question, dutch):
    assert is_dutch(question) is dutch


def test_refusal_message_follows_question_language():
    assert refusal_message("Wat is de hoofdstad van Canada?") == (
        "Ik kan deze vraag niet betrouwbaar beantwoorden op basis van de aangeleverde documenten."
    )
    assert refusal_message("How do I bake bread?") == "I cannot answer this question reliably from the supplied documents."


def test_clean_model_output_strips_reasoning():
    assert clean_model_output("<think>hmm</think> Answer [S1]") == "Answer [S1]"
    assert clean_model_output("reasoning...</think>\nAnswer") == "Answer"
    assert clean_model_output(" Plain answer ") == "Plain answer"


def test_clean_model_output_handles_case_newlines_and_position():
    assert clean_model_output("<THINK>line 1\nline 2</Think>Answer") == "Answer"
    # A complete block in the middle is removed; the text around it stays.
    assert clean_model_output("Before <think>x</think> after") == "Before  after"
    assert clean_model_output("Before <THINK>a\nb</THINK> after") == "Before  after"
    # Only the text after the last closing tag is kept.
    assert clean_model_output("a</think>b</think>c") == "c"


def test_format_evidence_numbers_sources():
    evidence = format_evidence(
        [
            {"source": "a.pdf", "page": 1, "text": "first"},
            {"source": "b.pdf", "page": 2, "text": "second"},
        ]
    )

    assert evidence == (
        "[S1]\nSource: a.pdf\nPage: 1\nEvidence:\nfirst"
        "\n\n"
        "[S2]\nSource: b.pdf\nPage: 2\nEvidence:\nsecond"
    )
