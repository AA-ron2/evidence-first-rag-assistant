# Architecture

The diagram in the [README](../README.md#how-it-works) shows how the parts connect.

## The pipeline step by step

1. **Ingestion.** PyMuPDF reads each PDF page by page, so every chunk keeps its file name and page number. Chunks are 1,200 characters with a 200-character overlap. Chunks under 100 characters are dropped.
2. **Embeddings.** `intfloat/multilingual-e5-small` turns Dutch and English text into normalised 384-dimensional vectors, with the `passage:` prefix for documents and `query:` for questions. The vectors are cached and rebuilt when the documents or the model change.
3. **Search.** A dot product over the vectors returns the top 3 passages. No vector database is needed at this size.
4. **Refusal.** If the best score is below 0.8418, the assistant refuses in Dutch or English and the language model is not called. That threshold was chosen on the v0.1 corpus; it will be recalibrated on the papers.
5. **Answer.** `qwen3:4b-instruct` runs locally through Ollama at temperature 0. The prompt allows only the retrieved evidence and asks for a short answer with `[S1]`-style citations.
6. **UI.** Gradio shows the answer, the refusal decision with the top score, and every retrieved passage with its file, page and score.

![v0.1 answering a Dutch question from an English UNESCO document](https://raw.githubusercontent.com/AA-ron2/evidence-first-rag-assistant/v0.1-policy-corpus/artifacts/screenshots/demo_multilingual.png)

*v0.1 on the old policy corpus: a Dutch question answered in Dutch from an English document, with the passages it used. The pipeline is the same; the documents have changed.*

## Repository layout

```text
evidence-first-rag-assistant/
├── pyproject.toml         dependencies, commands (rag-app, rag-eval), tool settings
├── uv.lock                exact versions of every package
├── compose.yaml           app + Ollama, one profile per GPU type
├── LICENSE                MIT
├── container/
│   ├── Dockerfile         app image
│   └── setup.sh           detects the GPU, writes .env, starts compose
├── docs/                  setup, architecture, evaluation and references
├── src/rag_assistant/     the Python package (all code)
│   ├── config.py          paths, models, chunk size, top-k, threshold
│   ├── ingest.py          PDF extraction and chunking
│   ├── retriever.py       embeddings, cache and search
│   ├── generator.py       evidence-only prompt, local generation
│   ├── rag.py             search, refuse or answer
│   ├── app.py             Gradio UI (rag-app)
│   └── evaluation.py      threshold calibration and retrieval test (rag-eval)
├── evaluation/
│   └── questions.json     labelled test questions (so far 5 the papers can't answer)
├── tests/
│   ├── unit/              fast, with fakes; no models, PDFs or Ollama
│   └── integration/       real embedding model on a generated PDF; real Ollama call (skipped if it isn't running)
└── data/
    └── README.md          the reading list, with links and file names
```

The code lives in `src/` (the standard *src layout*); data, questions and generated files stay outside the package. Paths are relative to the repository root, or to `RAG_ROOT` if set (the Docker image sets it to `/app`).

`artifacts/` is created on the first run and holds the embedding cache and evaluation results. tinygpt will live in a `tinygpt/` Rust folder in this repo once work on it starts.
