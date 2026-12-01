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

Step by step, with the repository layout: [docs/architecture.md](docs/architecture.md).

## Quick start

Download the PDFs listed in [`data/README.md`](data/README.md) into `data/raw/` under the file names given there, then:

```bash
sh container/setup.sh   # first run on a machine
docker compose up       # every run after that
```

Open http://localhost:7860. For what each machine needs, the GPU profiles and running without Docker, see [docs/setup.md](docs/setup.md).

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

## Documentation

- [Setup](docs/setup.md): Docker, GPU profiles, running without Docker on Windows, and what is kept out of Git
- [Architecture](docs/architecture.md): the pipeline step by step and the repository layout
- [Evaluation](docs/evaluation.md): results, the v0.1 benchmark, known limits and how to run the evaluation
- [References](docs/references.md): the papers cited in this project
- [Reading list](data/README.md): the papers in the corpus, with download links and file names

## Licence

MIT. See [LICENSE](LICENSE).

Author: [AA-ron2](https://github.com/AA-ron2) and [Rayel Nabie](https://github.com/RayelNabie)
