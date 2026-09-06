import re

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
5. If the evidence is insufficient, explicitly state that you cannot
   answer reliably from the supplied documents.
6. Answer in the same language as the user's question.
7. Directly address the question in at most three concise sentences.
   Do not use a list, and always finish the final sentence.
8. Write in natural, grammatically correct, professional language.
9. You may paraphrase awkward PDF text for readability, but do not add
   information that is not supported by the supplied evidence.
10. When answering in Dutch, use fluent and idiomatic Dutch rather than
    literal translations from English source material.
11. Treat broken or interleaved PDF fragments as unreliable. Use only
    relationships that are explicit in the supplied evidence and do not
    reconstruct claims from nearby fragments.
12. Match the requested answer type. When asked for risks, describe only
    supported harms; do not present regulations, safeguards, or age limits
    as risks.
"""


def format_evidence(
    contexts: list[dict],
) -> str:
    """
    Format retrieved chunks as numbered evidence blocks.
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


def clean_model_output(
    text: str,
) -> str:
    """
    Defensively remove reasoning traces if a model/runtime
    unexpectedly returns them.
    """

    # Remove complete <think>...</think> blocks.
    text = re.sub(
        r"<think>.*?</think>",
        "",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )

    # Some model/runtime combinations may return the reasoning
    # followed only by a closing </think> tag. In that case,
    # retain only the final answer after the tag.
    lower_text = text.lower()

    if "</think>" in lower_text:
        position = lower_text.rfind(
            "</think>"
        )

        text = text[
            position + len("</think>"):
        ]

    return text.strip()


def generate_answer(
    question: str,
    contexts: list[dict],
) -> str:
    """
    Generate a concise answer grounded only in retrieved evidence.
    """

    evidence = format_evidence(
        contexts
    )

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
        think=False,
        options={
            "temperature": 0,
            "seed": 42,
            # Leave enough room for concise multi-point answers to finish.
            "num_predict": 320,
        },
        keep_alive="15m",
    )

    return clean_model_output(
        response.message.content
    )
