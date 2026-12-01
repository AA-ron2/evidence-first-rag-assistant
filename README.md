# Evidence-First RAG Assistant

A local question-answering assistant that answers from a reading list of papers on how large language models work, cites the page, and refuses when the papers don't cover the question.

[![Licence: MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)

## Status

**Corpus.** The documents are a reading list on large language models: six chapters of the *Speech and Language Processing* textbook and 14 papers, from the Transformer to RAG and LLM agents. [`data/README.md`](data/README.md) lists them with download links.

**What works.** The pipeline built in v0.1: page-aware PDF extraction, multilingual search, local answers with page citations, and a refusal when the best match scores too low. It takes Dutch and English questions and runs on your own machine.

**Not done yet.** The pipeline hasn't been tested on the papers, so there are no results for this corpus. The refusal threshold still comes from the old corpus and has to be recalibrated. Automatic ingestion, the test set, tinygpt and the agents haven't started.

**Earlier version.** v0.1 ran on three policy documents about AI in higher education. That version, its results and its README are frozen at tag [`v0.1-policy-corpus`](https://github.com/AA-ron2/evidence-first-rag-assistant/tree/v0.1-policy-corpus).

## The question

Language models write fluent answers whether they are right or not. Retrieval-augmented generation (RAG) lets a model answer from retrieved documents instead of from memory alone ([Lewis et al., 2020](https://arxiv.org/abs/2005.11401)). But retrieval can miss, and the model can still stray from its sources ([Gao et al., 2023](https://arxiv.org/abs/2312.10997)).

This project asks:

1. Can a small local RAG answer questions about how LLMs work from a fixed reading list, cite the page that supports each answer, and refuse when the reading list has no answer? How often is it right?
2. What does it take to build the parts of a GPT yourself (tokenizer, transformer, training, sampling) and show they are correct against a known model?
3. Later: when does an agent that uses the RAG as a tool beat the plain pipeline, once cost counts as much as accuracy ([Yao et al., 2023](https://arxiv.org/abs/2210.03629); [Kapoor et al., 2024](https://arxiv.org/abs/2407.01502v1))?

Why it matters: an answer that shows its evidence can be checked, and an assistant that says "I can't answer this" is easier to trust than one that always answers. Adding documents automatically brings its own risk: a document can hide instructions for the model ([Greshake et al., 2023](https://arxiv.org/abs/2302.12173)).

## How it works

Green parts are built. Yellow parts are in progress. Grey dashed parts are planned.

```mermaid
flowchart LR
  question["Question (Dutch or English)"]
  subgraph Corpus
    paper_corpus["LLM reading list (PDFs in data/raw)"]
    auto_ingest["Automatic ingestion, changed files only (planned)"]
  end
  subgraph RAG["RAG (Python)"]
    pdf_ingest["PDF extraction, page-aware chunks"]
    embeddings["Multilingual E5 embeddings, cached"]
    retriever["Top-3 semantic search"]
    hybrid_search["Keyword and embedding search, re-ranking (planned)"]
    abstention["Refusal threshold (to recalibrate)"]
    injection_guard["Prompt-injection defences (planned)"]
    generator["Answer with citations (Qwen3 4B via Ollama)"]
    ui["Gradio UI"]
  end
  subgraph Evaluation
    evaluation["Retrieval and refusal evaluation"]
    paper_eval["Test set from the reading list (planned)"]
  end
  subgraph Model["tinygpt (Rust, planned)"]
    tinygpt["Tokenizer, transformer, backprop, AdamW, sampling (planned)"]
    gpt2_check["Check against GPT-2 small weights (planned)"]
  end
  subgraph Agents["Agents (planned)"]
    agent_loop["Agent loop: reason, act, observe (planned)"]
    trace_log["Trace of each step: tokens, cost, time (planned)"]
    trace_ui["Trace viewer and cost evaluation (planned)"]
  end
  paper_corpus -->|PDFs| pdf_ingest
  paper_corpus -->|new papers| auto_ingest
  auto_ingest -->|new or changed files| pdf_ingest
  pdf_ingest -->|chunks| embeddings
  embeddings -->|vectors| retriever
  question --> retriever
  retriever -->|top-3 passages| abstention
  retriever -->|candidates| hybrid_search
  hybrid_search -->|re-ranked passages| abstention
  abstention -->|evidence| generator
  injection_guard -->|filtered evidence| generator
  generator -->|answer and citations| ui
  retriever -->|scores| evaluation
  paper_eval -->|questions| evaluation
  tinygpt -->|forward pass| gpt2_check
  retriever -->|search tool| agent_loop
  agent_loop -->|steps| trace_log
  trace_log -->|traces| trace_ui
  class question,pdf_ingest,embeddings,retriever,generator,ui,evaluation done
  class paper_corpus,abstention doing
  class auto_ingest,hybrid_search,injection_guard,paper_eval,tinygpt,gpt2_check,agent_loop,trace_log,trace_ui planned
  classDef done fill:#d3f9d8,stroke:#2b8a3e,color:#1b4332
  classDef doing fill:#fff3bf,stroke:#e67700,color:#5c3c00
  classDef planned fill:#f1f3f5,stroke:#868e96,color:#343a40,stroke-dasharray:4 4
```

### The pipeline step by step

1. **Ingestion.** PyMuPDF reads each PDF page by page, so every chunk keeps its file name and page number. Chunks are 1,200 characters with a 200-character overlap. Chunks under 100 characters are dropped.
2. **Embeddings.** `intfloat/multilingual-e5-small` turns Dutch and English text into normalised 384-dimensional vectors, with the `passage:` prefix for documents and `query:` for questions. The vectors are cached and rebuilt when the documents or the model change.
3. **Search.** A dot product over the vectors returns the top 3 passages. No vector database is needed at this size.
4. **Refusal.** If the best score is below 0.8418, the assistant refuses in Dutch or English and the language model is not called. That threshold was chosen on the v0.1 corpus; it will be recalibrated on the papers.
5. **Answer.** `qwen3:4b-instruct` runs locally through Ollama at temperature 0. The prompt allows only the retrieved evidence and asks for a short answer with `[S1]`-style citations.
6. **UI.** Gradio shows the answer, the refusal decision with the top score, and every retrieved passage with its file, page and score.

![v0.1 answering a Dutch question from an English UNESCO document](https://raw.githubusercontent.com/AA-ron2/evidence-first-rag-assistant/v0.1-policy-corpus/artifacts/screenshots/demo_multilingual.png)

*v0.1 on the old policy corpus: a Dutch question answered in Dutch from an English document, with the passages it used. The pipeline is the same; the documents have changed.*

## Results

None yet on the papers. The test questions are written while reading the papers, each with the page that answers it (milestone M4).

For reference, v0.1 on the old policy corpus was tested with 15 hand-written questions: 8 to calibrate the threshold and 7 held out.

| v0.1 held-out test (7 questions) | Result |
|---|---:|
| Right document in the top 3, answerable questions | 5 of 5 |
| Correct choice between answering and refusing | 7 of 7 |

A manual review of 8 generated v0.1 answers found that all 8 behaved as expected (5 answers, 3 refusals). The claims in all 5 answers were in the retrieved passages, but in 2 of them one citation pointed at the wrong passage, and all 4 Dutch answers had awkward phrasing or grammar errors. The [questions](https://github.com/AA-ron2/evidence-first-rag-assistant/blob/v0.1-policy-corpus/evaluation/questions.json), [retrieval results](https://github.com/AA-ron2/evidence-first-rag-assistant/blob/v0.1-policy-corpus/artifacts/retrieval_results.csv) and [answer review](https://github.com/AA-ron2/evidence-first-rag-assistant/blob/v0.1-policy-corpus/evaluation/generation_review.csv) are at the tag. That benchmark was small and covered one corpus, so it says little about the papers.

Known limits: character-based chunks cut two-column papers, formulas and tables badly; embedding search can miss exact terms; similarity scores are not probabilities; and grounding lowers the risk of made-up answers but doesn't remove it.

## Roadmap

Milestones in order. M7 starts after M4.

- [x] v0.1: RAG on three policy PDFs, with evaluation ([`v0.1-policy-corpus`](https://github.com/AA-ron2/evidence-first-rag-assistant/tree/v0.1-policy-corpus))
- [ ] M1 Set-up: reading list collected; `main` protected, all changes through reviewed pull requests
- [ ] M2 Paper corpus: the reading list replaces the policy PDFs; refusal threshold recalibrated
- [ ] M3 Automatic ingestion: new papers indexed automatically, only changed documents re-indexed, chunking that copes with two-column PDFs, prompt-injection defences
- [ ] M4 Evaluation on the papers: questions written while reading, each with the page that answers it, plus questions the papers can't answer; scored on retrieval, citation correctness and refusals
- [ ] M5 tinygpt in Rust: BPE tokenizer, transformer, backpropagation, AdamW and sampling; trains a small model on a laptop CPU; gives the same next-token probabilities as GPT-2 small when loaded with its public weights
- [ ] M6 Explainer: a 20-minute talk for non-specialists, with a live tinygpt demo of tokens and next-token probabilities
- [ ] M7 Agents: an agent loop built from scratch (reason, call a tool, observe) with the RAG as its first tool, judged on accuracy and cost together
- [ ] M8 Trace UI: every agent step and tool call per run, with tokens, cost and time, logged in the OpenTelemetry GenAI format

## Repository layout

```text
evidence-first-rag-assistant/
├── app.py                 Gradio UI
├── requirements.txt       pinned Python dependencies
├── compose.yaml           app + Ollama, one profile per GPU type
├── LICENSE                MIT
├── container/
│   ├── Dockerfile         app image
│   └── setup.sh           detects the GPU, writes .env, starts compose
├── src/
│   ├── config.py          paths, models, chunk size, top-k, threshold
│   ├── ingest.py          PDF extraction and chunking
│   ├── retriever.py       embeddings, cache and search
│   ├── generator.py       evidence-only prompt, local generation
│   └── rag.py             search, refuse or answer; terminal demo
├── evaluation/
│   ├── questions.json     labelled test questions (so far 5 the papers can't answer)
│   └── evaluate.py        threshold calibration and retrieval test
└── data/
    └── README.md          the reading list, with links and file names
```

`artifacts/` is created on the first run and holds the embedding cache and evaluation results. tinygpt will live in a `tinygpt/` Rust folder in this repo once work on it starts.

## Getting started (Docker)

Download the PDFs listed in [`data/README.md`](data/README.md) into `data/raw/` under the file names given there, then:

```bash
sh container/setup.sh   # first run on a machine
docker compose up       # every run after that
```

Open http://localhost:7860. The first run builds the image and downloads the model (about 2.5 GB), so it takes a few minutes.

`setup.sh` picks the fastest way to run Ollama on your machine and saves it as `COMPOSE_PROFILES` in `.env`:

| Machine | Profile | Ollama runs |
|---|---|---|
| Mac, or Windows with an AMD/Intel GPU | `native` | on the host: install [Ollama](https://ollama.com/download) and start it before `setup.sh` |
| NVIDIA GPU (Windows or Linux) | `gpu-nvidia` | in a container, CUDA |
| Linux with AMD | `gpu-amd` | in a container, ROCm |
| Linux with Intel, or AMD without ROCm | `gpu-vulkan` | in a container, Vulkan |
| anything else | `cpu` | in a container, CPU only (slow) |

To choose a profile yourself, edit `COMPOSE_PROFILES` in `.env`. To detect again, for example after installing Ollama, run `sh container/setup.sh --redetect`.

What you need once per machine:

- **Mac:** [Docker Desktop](https://www.docker.com/products/docker-desktop/) and [Ollama](https://ollama.com/download) (macOS 14 or newer).
- **Windows:** WSL2 (`wsl --install -d Ubuntu`) and Docker Desktop with WSL integration turned on for Ubuntu. Clone the repo inside WSL (for example `~/`), not under `C:\`, and run the commands there. With an NVIDIA card, install the Windows NVIDIA driver; with an AMD or Intel GPU, install Ollama for Windows.
- **Linux:** Docker Engine (Docker Desktop for Linux has no GPU access). For NVIDIA, also the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

## Getting started without Docker (Windows)

You need [Git](https://git-scm.com/download/win), Python 3.12 and [Ollama](https://ollama.com/download). In PowerShell:

```powershell
git clone https://github.com/AA-ron2/evidence-first-rag-assistant.git
cd evidence-first-rag-assistant
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
ollama pull qwen3:4b-instruct
mkdir data\raw
```

Download the PDFs listed in [`data/README.md`](data/README.md) into `data\raw\` under the file names given there. Then, with Ollama running:

```powershell
.venv\Scripts\python app.py        # web UI, usually at http://127.0.0.1:7860
.venv\Scripts\python -m src.rag    # three example questions in the terminal
```

The first run downloads the embedding model from Hugging Face and embeds all papers, so it takes longer. Until the threshold is recalibrated, expect some wrong refusals or off-topic answers.

`python -m evaluation.evaluate` runs the retrieval test. It needs answerable questions from the reading list, so for now it stops with a message saying so.

## Data

**Corpus.** Six chapters of the free online draft of Jurafsky and Martin's textbook, and 14 papers from arXiv and the ACL Anthology. [`data/README.md`](data/README.md) lists each one with its link and file name. Each paper keeps the licence its authors or publisher chose; it is shown on the paper's page.

**Earlier corpus.** Up to v0.1: three public policy documents about AI in higher education, from UNESCO, Npuls and Hogeschool Rotterdam, listed in [`data/README.md` at the tag](https://github.com/AA-ron2/evidence-first-rag-assistant/blob/v0.1-policy-corpus/data/README.md).

**Kept out of Git:**

- `data/raw/*.pdf`, the papers: their licences differ, so they are not redistributed here.
- `artifacts/passage_embeddings.npy` and `artifacts/embedding_cache.json`, the embedding cache: generated, and rebuilt automatically.
- The models: the embedding model downloads from Hugging Face on first run, and Qwen is pulled with Ollama.
- `.venv/` and `.env`.

## References

**Textbook and LLM foundations**

- Jurafsky & Martin (2026). *Speech and Language Processing*, 3rd edition draft of 19 August 2026. https://web.stanford.edu/~jurafsky/slp3/
- Sennrich et al. (2016). *Neural Machine Translation of Rare Words with Subword Units*. ACL. https://aclanthology.org/P16-1162/
- Vaswani et al. (2017). *Attention Is All You Need*. NeurIPS. https://arxiv.org/abs/1706.03762
- Brown et al. (2020). *Language Models are Few-Shot Learners*. NeurIPS. https://arxiv.org/abs/2005.14165
- Hoffmann et al. (2022). *Training Compute-Optimal Large Language Models*. arXiv. https://arxiv.org/abs/2203.15556
- Ouyang et al. (2022). *Training language models to follow instructions with human feedback*. NeurIPS. https://arxiv.org/abs/2203.02155v1

**Retrieval-augmented generation and its risks**

- Lewis et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*. NeurIPS. https://arxiv.org/abs/2005.11401
- Gao et al. (2023). *Retrieval-Augmented Generation for Large Language Models: A Survey*. arXiv. https://arxiv.org/abs/2312.10997
- Greshake et al. (2023). *Not what you've signed up for: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection*. AISec workshop at ACM CCS. https://arxiv.org/abs/2302.12173

**Agents**

- Wang et al. (2024). *A Survey on Large Language Model based Autonomous Agents*. Frontiers of Computer Science. https://doi.org/10.1007/s11704-024-40231-1
- Yao et al. (2023). *ReAct: Synergizing Reasoning and Acting in Language Models*. ICLR. https://arxiv.org/abs/2210.03629
- Shinn et al. (2023). *Reflexion: Language Agents with Verbal Reinforcement Learning*. NeurIPS. https://arxiv.org/abs/2303.11366
- Wu et al. (2023). *AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation*. arXiv. https://arxiv.org/abs/2308.08155v2
- Kapoor et al. (2024). *AI Agents That Matter*. arXiv. https://arxiv.org/abs/2407.01502v1
- Singh et al. (2025). *Agentic Retrieval-Augmented Generation: A Survey on Agentic RAG*. arXiv. https://arxiv.org/abs/2501.09136

## Licence

MIT. See [LICENSE](LICENSE).

Author: [AA-ron2](https://github.com/AA-ron2) and [Rayel Nabie](https://github.com/RayelNabie)
