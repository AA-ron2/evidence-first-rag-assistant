"""Real call to the local Ollama model. Skipped when Ollama or the model is missing."""

import ollama
import pytest

from rag_assistant.config import OLLAMA_MODEL
from rag_assistant.generator import generate_answer


def model_available() -> bool:
    try:
        return any(m.model == OLLAMA_MODEL for m in ollama.list().models)
    except (ConnectionError, ollama.ResponseError):
        return False


pytestmark = pytest.mark.skipif(
    not model_available(),
    reason=f"Ollama is not running or {OLLAMA_MODEL} is not pulled",
)


def test_generate_answer_cites_the_evidence():
    contexts = [
        {
            "source": "vaswani2017.pdf",
            "page": 4,
            "text": "Multi-head attention allows the model to jointly attend to "
            "information from different representation subspaces at different positions.",
        }
    ]

    answer = generate_answer("What does multi-head attention allow the model to do?", contexts)

    assert answer
    assert "<think>" not in answer.lower()
    assert "[S1]" in answer
