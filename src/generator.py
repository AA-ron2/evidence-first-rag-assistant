import ollama

from src.config import OLLAMA_MODEL


SYSTEM_PROMPT = """
You are an evidence-grounded assistant about responsible AI
and higher education.

You must answer only using the evidence supplied with the question.

Rules:

1. Do not use outside knowledge.
2. Every factual claim must be supported by the supplied evidence.
3. Cite supporting evidence using [S1], [S2], [S3], etc.
4. Never invent sources, page numbers, policies, or facts.
5. If the supplied evidence is insufficient, explicitly state
   that you cannot answer the question reliably from the supplied
   documents. Say this in the same language as the user's question.
6. Answer in the same language as the user's question.
7. Keep the answer concise and directly address the question.
"""


def format_evidence(contexts: list[dict]) -> str:
    """
    Convert retrieved chunks into numbered evidence blocks.
    """
    blocks = []

    for index, context in enumerate(
        contexts,
        start=1,
    ):
        block = (
            f"[S{index}]\n"
            f"Source: {context['source']}\n"
            f"Page: {context['page']}\n"
            f"Evidence:\n"
            f"{context['text']}"
        )

        blocks.append(block)

    return "\n\n".join(blocks)


def generate_answer(
    question: str,
    contexts: list[dict],
) -> str:
    """
    Generate an answer using only retrieved evidence.
    """

    evidence = format_evidence(contexts)

    user_prompt = f"""
Question:
{question}

Evidence:
{evidence}

Answer the question using only the evidence above.
"""

    response = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ],
    )

    return response.message.content