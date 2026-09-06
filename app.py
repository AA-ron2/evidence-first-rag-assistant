import gradio as gr

from src.config import ABSTENTION_THRESHOLD
from src.rag import EvidenceFirstRAG


print("Initializing Evidence-First RAG Assistant...")

rag = EvidenceFirstRAG()


def answer_question(question: str):
    """
    Run the complete RAG pipeline and format the
    answer and evidence for the web interface.
    """

    if not question.strip():
        return (
            "Please enter a question.",
            "",
            "",
        )

    result = rag.ask(question)

    answer = result["answer"]

    if result["abstained"]:
        decision = (
            "### Retrieval decision\n"
            f"**Abstained:** Yes  \n"
            f"**Top similarity:** "
            f"`{result['top_score']:.4f}`  \n"
            f"**Calibrated threshold:** "
            f"`{ABSTENTION_THRESHOLD:.4f}`"
        )
    else:
        decision = (
            "### Retrieval decision\n"
            f"**Abstained:** No  \n"
            f"**Top similarity:** "
            f"`{result['top_score']:.4f}`  \n"
            f"**Calibrated threshold:** "
            f"`{ABSTENTION_THRESHOLD:.4f}`"
        )

    evidence_parts = []

    for index, source in enumerate(
        result["sources"],
        start=1,
    ):
        evidence_parts.append(
            f"### [S{index}] {source['source']}\n\n"
            f"**Page:** {source['page']}  \n"
            f"**Similarity:** `{source['score']:.4f}`\n\n"
            f"> {source['text']}\n"
        )

    evidence = "\n".join(
        evidence_parts
    )

    return (
        answer,
        decision,
        evidence,
    )


with gr.Blocks(
    title="Evidence-First RAG Assistant",
) as demo:

    gr.Markdown(
        """
# Evidence-First RAG Assistant

### Responsible AI guidance for higher education

A multilingual Retrieval-Augmented Generation proof-of-concept
that answers questions using evidence from authoritative guidance
documents.

**Key properties**

- Dutch and English questions
- Multilingual semantic retrieval
- Locally hosted LLM
- Page-level source attribution
- Evidence-grounded answers
- Calibrated abstention for unsupported questions
"""
    )

    question = gr.Textbox(
        label="Ask a question",
        placeholder=(
            "Bijvoorbeeld: Welke risico's brengt "
            "generatieve AI met zich mee voor privacy?"
        ),
        lines=2,
    )

    ask_button = gr.Button(
        "Ask",
        variant="primary",
    )

    gr.Markdown("## Answer")

    answer = gr.Markdown()

    decision = gr.Markdown()

    gr.Markdown("## Retrieved evidence")

    evidence = gr.Markdown()

    ask_button.click(
        fn=answer_question,
        inputs=question,
        outputs=[
            answer,
            decision,
            evidence,
        ],
    )

    question.submit(
        fn=answer_question,
        inputs=question,
        outputs=[
            answer,
            decision,
            evidence,
        ],
    )


if __name__ == "__main__":
    demo.launch()
