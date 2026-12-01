# Evaluation

## Results

None yet on the papers. The test questions are written while reading the papers, each with the page that answers it (milestone M4).

For reference, v0.1 on the old policy corpus was tested with 15 hand-written questions: 8 to calibrate the threshold and 7 held out.

| v0.1 held-out test (7 questions) | Result |
|---|---:|
| Right document in the top 3, answerable questions | 5 of 5 |
| Correct choice between answering and refusing | 7 of 7 |

A manual review of 8 generated v0.1 answers found that all 8 behaved as expected (5 answers, 3 refusals). The claims in all 5 answers were in the retrieved passages, but in 2 of them one citation pointed at the wrong passage, and all 4 Dutch answers had awkward phrasing or grammar errors. The [questions](https://github.com/AA-ron2/evidence-first-rag-assistant/blob/v0.1-policy-corpus/evaluation/questions.json), [retrieval results](https://github.com/AA-ron2/evidence-first-rag-assistant/blob/v0.1-policy-corpus/artifacts/retrieval_results.csv) and [answer review](https://github.com/AA-ron2/evidence-first-rag-assistant/blob/v0.1-policy-corpus/evaluation/generation_review.csv) are at the tag. That benchmark was small and covered one corpus, so it says little about the papers.

Known limits: character-based chunks cut two-column papers, formulas and tables badly; embedding search can miss exact terms; similarity scores are not probabilities; and grounding lowers the risk of made-up answers but doesn't remove it.

## Running the evaluation

The evaluation measures the real models on the papers. The tests in `tests/` are separate and pass or fail: `tests/unit` checks the code's logic with fakes, `tests/integration` checks the real embedding model on a generated PDF and, if Ollama is running, one real answer.


`uv run rag-eval` runs the retrieval test. It needs answerable questions from the reading list, so for now it stops with a message saying so.
