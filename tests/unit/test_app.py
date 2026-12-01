import importlib

import ollama
import pytest

from rag_assistant.rag import EvidenceFirstRAG


class FakeRAG:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.questions = []

    def ask(self, question):
        self.questions.append(question)
        if self.error:
            raise self.error
        return self.result


@pytest.fixture
def app(monkeypatch):
    # ponytail: rag_assistant.app builds the RAG at import; stub __init__ so no model or PDFs load
    monkeypatch.setattr(EvidenceFirstRAG, "__init__", lambda self: None)
    return importlib.import_module("rag_assistant.app")


class TestAnswerQuestion:
    class TestHappyFlow:
        def test_shows_answer_decision_and_evidence(self, app, monkeypatch):
            result = {
                "answer": "Attention weighs the input tokens [S1].",
                "abstained": False,
                "top_score": 0.91,
                "sources": [
                    {"source": "vaswani2017.pdf", "page": 4, "score": 0.91, "text": "Attention..."},
                    {"source": "bahdanau2015.pdf", "page": 2, "score": 0.85, "text": "Alignment..."},
                ],
            }
            rag = FakeRAG(result=result)
            monkeypatch.setattr(app, "rag", rag)

            answer, decision, evidence = app.answer_question("How does attention work?")

            assert rag.questions == ["How does attention work?"]
            assert answer == "Attention weighs the input tokens [S1]."
            assert decision.startswith("### Retrieval decision\n")
            assert "**Abstained:** No" in decision
            assert "`0.9100`" in decision
            assert evidence.startswith("### [S1] vaswani2017.pdf")
            assert "**Page:** 4" in evidence
            assert "\n### [S2] bahdanau2015.pdf" in evidence

        def test_refusal_shows_abstained_with_score(self, app, monkeypatch):
            result = {"answer": "I cannot answer...", "abstained": True, "top_score": 0.71, "sources": []}
            monkeypatch.setattr(app, "rag", FakeRAG(result=result))

            answer, decision, _ = app.answer_question("How do I bake bread?")

            assert answer == "I cannot answer..."
            assert decision.startswith("### Retrieval decision\n")
            assert "**Abstained:** Yes" in decision
            assert "`0.7100`" in decision

    class TestSadFlow:
        def test_empty_question_asks_for_input(self, app, monkeypatch):
            monkeypatch.setattr(app, "rag", FakeRAG(error=AssertionError("must not be called")))

            assert app.answer_question("  ") == ("Please enter a question.", "", "")

        def test_ollama_down_shows_friendly_message(self, app, monkeypatch):
            monkeypatch.setattr(app, "rag", FakeRAG(error=ConnectionError("Failed to connect to Ollama")))

            assert app.answer_question("How does attention work?") == (
                "The local language model is not reachable. Check that Ollama is running, then ask again.",
                "",
                "",
            )

        def test_model_missing_shows_ollama_error(self, app, monkeypatch):
            error = ollama.ResponseError('model "qwen3:4b-instruct" not found, try pulling it first', 404)
            monkeypatch.setattr(app, "rag", FakeRAG(error=error))

            answer, decision, evidence = app.answer_question("How does attention work?")

            assert answer.startswith("The local language model returned an error: ")
            assert "not found" in answer
            assert (decision, evidence) == ("", "")
