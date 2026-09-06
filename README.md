# Evidence-First RAG Assistant

A multilingual, evidence-grounded Retrieval-Augmented Generation (RAG) assistant for responsible AI guidance in higher education.

![Evidence-First RAG demo](artifacts/screenshots/demo_grounded.png)

The system retrieves evidence from authoritative Dutch and international guidance documents, generates answers using a locally hosted instruction-tuned LLM, exposes page-level source evidence, and abstains when the retrieved corpus does not provide sufficient support.

The project was built as a compact proof-of-concept to explore multilingual semantic retrieval, local LLM integration, grounding, abstention, evaluation, and responsible AI design.

## Key Results

| Metric | Result |
|---|---:|
| Documents | 3 |
| Indexed chunks | 298 |
| Embedding dimensions | 384 |
| Retrieval | Top-3 semantic search |
| Calibrated abstention threshold | 0.8418 |
| Held-out retrieval Hit@3 | 100% |
| Held-out answerability accuracy | 100% |
| Held-out balanced accuracy | 100% |

These results apply only to the small project-specific benchmark and should not be interpreted as evidence of general 100% system accuracy.

## Why This Project?

LLMs can produce plausible but unsupported answers. RAG reduces that risk by grounding generation in retrieved passages, but retrieval can fail too. This assistant therefore exposes its evidence, attributes every passage, rejects low-confidence queries before generation, and evaluates retrieval separately from answer quality.

## Architecture

```mermaid
flowchart LR

A[Policy PDFs] --> B[PyMuPDF extraction]
B --> C[Page-aware chunks]
C --> D[Multilingual E5 embeddings]
D --> E[Cached embedding matrix]

Q[User question] --> F[Query embedding]
F --> G[Semantic similarity search]
E --> G

G --> H[Top-3 evidence]
H --> I{Top score >= 0.8418?}

I -->|No| J[Abstain]
I -->|Yes| K[Qwen3 4B Instruct via Ollama]

K --> L[Grounded answer + citations]

J --> M[Gradio UI]
L --> M
H --> M
```

## How It Works

### 1. Ingestion

PyMuPDF extracts text while retaining filenames and page numbers. The pipeline normalizes whitespace and PDF noise, creates overlapping character-based chunks, and filters very short chunks.

### 2. Embeddings

`intfloat/multilingual-e5-small` maps both Dutch and English text to normalized 384-dimensional vectors. Documents use the E5 `passage:` prefix; questions use `query:`.

### 3. Retrieval

The retriever computes dot products over normalized vectors and returns the Top-3 passages. A vector database is unnecessary for this 298-chunk corpus.

### 4. Caching

Passage embeddings are stored locally. A fingerprint of the corpus contents and embedding model invalidates the cache when either changes.

### 5. Abstention

The calibrated threshold is `0.8418`. When the best similarity score falls below it, the system returns a Dutch or English refusal without calling the LLM.

### 6. Generation

`qwen3:4b-instruct` runs locally through Ollama. An evidence-only prompt requires a concise answer in the question's language with numbered citations such as `[S1]`, `[S2]`, and `[S3]`. A defensive output cleaner removes unexpected reasoning tags.

### 7. UI

The Gradio interface shows the answer, retrieval decision, top score, calibrated threshold, abstention state, and all retrieved passages with filenames, pages, and similarity scores.

## Evaluation

The retrieval benchmark contains 15 manually constructed, project-specific questions: 8 for threshold calibration and 7 held out for testing. It includes supported questions across all three sources and unsupported questions from outside the corpus.

The evaluation reports:

- retrieval Hit@3 for answerable questions;
- answerability accuracy at the selected threshold; and
- balanced accuracy across answerable and unanswerable questions.

| Split / metric | Result |
|---|---:|
| Selected threshold (calibration only) | 0.8418 |
| Calibration balanced accuracy | 100% |
| Held-out retrieval Hit@3 | 100% |
| Held-out answerability accuracy | 100% |
| Held-out balanced accuracy | 100% |

Detailed retrieval results are committed in [`artifacts/retrieval_results.csv`](artifacts/retrieval_results.csv). Generation is reviewed separately using eight fixed cases in [`evaluation/generation_review.csv`](evaluation/generation_review.csv), with manual checks for correctness, citations, evidence support, and response language. All eight cases produced the expected answer or abstention behavior, and all five grounded outputs contained citations supported by the retrieved evidence. Four of eight outputs passed the stricter language-quality check, with the remaining Dutch answers showing awkward phrasing or agreement errors. The benchmark and generation review are too small to establish general system performance.

## Responsible AI Design

### Evidence grounding

The LLM is instructed to answer only from the retrieved passages.

### Source attribution

Every retrieved chunk retains its source filename, page number, and similarity score. Generated claims use numbered citations that map to the displayed evidence.

### Abstention

Unsupported questions are rejected before generation, preventing the local LLM from answering from general knowledge.

### Calibrated threshold

The threshold was selected using a labelled calibration split rather than chosen arbitrarily. It is specific to this corpus, model, and benchmark.

### Local generation

Qwen runs locally through Ollama, reducing the need to send source content to an external LLM API.

### Separate evaluation

Retrieval and answerability are measured programmatically; generation quality is inspected manually. This separation makes retrieval and generation failures easier to distinguish.

Grounding and abstention reduce hallucination risk but do not eliminate it. Generated answers still require critical evaluation, particularly in educational or policy contexts.

## Demo

### Supported Dutch query

> Welke vaardigheden hebben studenten nodig om verantwoord met AI om te gaan?

The system retrieves `npuls_ai_go_2026.pdf`, answers in Dutch, and cites the displayed evidence.

### Cross-lingual query

> Welke risico's brengt generatieve AI met zich mee voor privacy?

The multilingual embedding model retrieves English evidence from `unesco_genai_education_research.pdf`; the local LLM answers in Dutch with citations:

```text
Dutch question -> English evidence -> Dutch answer
```

### Unsupported query

> Hoe vervang ik de koppeling van een Volkswagen Golf?

The best observed score is approximately `0.7679`, below `0.8418`, so the system abstains without generation.

### Screenshots

The repository includes three captured portfolio examples:

- `artifacts/screenshots/demo_grounded.png`
- `artifacts/screenshots/demo_multilingual.png` (preferred README image)
- `artifacts/screenshots/demo_abstention.png`

Each shows the question, answer, retrieval decision, and retrieved evidence. The abstention image also shows `Abstained: Yes`, the top score (`0.7679`), and threshold `0.8418`.

## Project Structure

```text
evidence-first-rag-assistant/
|
|-- app.py
|-- README.md
|-- requirements.txt
|
|-- src/
|   |-- config.py
|   |-- ingest.py
|   |-- retriever.py
|   |-- generator.py
|   `-- rag.py
|
|-- evaluation/
|   |-- questions.json
|   |-- evaluate.py
|   `-- generation_review.csv
|
|-- artifacts/
|   |-- retrieval_results.csv
|   `-- screenshots/
|
`-- data/
    `-- README.md
```

Raw PDFs and generated embedding caches are local-only and intentionally omitted from the public tree.

## Installation

Create a Python 3.12 Conda environment and install the direct Python dependencies:

```powershell
conda create -n evidence-rag python=3.12 -y
conda activate evidence-rag
pip install -r requirements.txt
```

Install the [Ollama runtime](https://ollama.com/download) separately, make sure its local service is running, and download the configured model:

```powershell
ollama pull qwen3:4b-instruct
```

The Python `ollama` package is only the client library; it does not install the Ollama desktop/server runtime.

The embedding model is downloaded from Hugging Face on first use and then reused from the local cache.

## Data Setup

Obtain the source documents from their publishers as described in [`data/README.md`](data/README.md), then place them at exactly these local paths:

```text
data/raw/hr_taalbeleid_2026.pdf
data/raw/npuls_ai_go_2026.pdf
data/raw/unesco_genai_education_research.pdf
```

The PDFs are not included in Git. Keep the filenames unchanged because the evaluation benchmark uses them as source identifiers.

## Usage

Start the Gradio application:

```powershell
python app.py
```

Open the local Gradio URL shown in the terminal, normally `http://127.0.0.1:7860`.

Run the three-case CLI smoke test:

```powershell
python -m src.rag
```

Reproduce the retrieval and abstention evaluation:

```powershell
python -m evaluation.evaluate
```

Inspect corpus extraction independently with:

```powershell
python -m src.ingest
```

## Limitations

- The corpus contains only three documents.
- The benchmark contains only 15 manually constructed questions.
- Character-based chunking may split semantic units.
- Dense retrieval may miss exact lexical terminology.
- Similarity scores are not probabilities.
- The threshold is corpus- and model-specific and may not generalize to a larger corpus.
- The local LLM may paraphrase evidence imperfectly.
- Only Dutch and English are explicitly supported.
- PDF extraction may retain formatting artefacts.
- Grounding reduces but does not eliminate hallucination risk.

## Future Work

Potential extensions include hybrid BM25 and dense retrieval, reranking, semantic chunking, automatic citation verification, a larger evaluation benchmark, more source documents, and deployment.
