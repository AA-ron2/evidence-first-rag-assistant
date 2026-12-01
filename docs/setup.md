# Setup

## With Docker

Download the PDFs listed in [`data/README.md`](../data/README.md) into `data/raw/` under the file names given there, then:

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

## Without Docker

You need [Git](https://git-scm.com/downloads), [uv](https://docs.astral.sh/uv/getting-started/installation/) and [Ollama](https://ollama.com/download). uv installs the right Python version itself (from `.python-version`). On Windows, run these in PowerShell:

```bash
git clone https://github.com/AA-ron2/evidence-first-rag-assistant.git
cd evidence-first-rag-assistant
uv sync                       # creates .venv with the exact versions from uv.lock
ollama pull qwen3:4b-instruct
mkdir -p data/raw             # PowerShell: mkdir data\raw
```

Download the PDFs listed in [`data/README.md`](../data/README.md) into `data/raw/` under the file names given there. Then, with Ollama running:

```bash
uv run rag-app                # web UI, usually at http://127.0.0.1:7860
uv run pytest tests/unit      # unit tests, seconds; no Ollama, PDFs or model needed
uv run pytest                 # also integration tests: real embedding model, and Ollama if it runs
```

Mutation testing checks whether the unit tests actually catch bugs: mutmut makes small changes to the code (`>=` to `>`, a string to `None`) and reports each change the tests don't notice.

```bash
uv run mutmut run             # about 30 seconds; results go to mutants/ (ignored by Git)
uv run mutmut browse          # survivors per function, with the change that survived
```

To add or upgrade a dependency, use `uv add <package>` or `uv lock --upgrade-package <package>` and commit both `pyproject.toml` and `uv.lock`.

The first run downloads the embedding model from Hugging Face and embeds all papers, so it takes longer. Until the threshold is recalibrated, expect some wrong refusals or off-topic answers.

## Data

**Corpus.** Six chapters of the free online draft of Jurafsky and Martin's textbook, and 14 papers from arXiv and the ACL Anthology. [`data/README.md`](../data/README.md) lists each one with its link and file name. Each paper keeps the licence its authors or publisher chose; it is shown on the paper's page.

**Earlier corpus.** Up to v0.1: three public policy documents about AI in higher education, from UNESCO, Npuls and Hogeschool Rotterdam, listed in [`data/README.md` at the tag](https://github.com/AA-ron2/evidence-first-rag-assistant/blob/v0.1-policy-corpus/data/README.md).

**Kept out of Git:**

- `data/raw/*.pdf`, the papers: their licences differ, so they are not redistributed here.
- `artifacts/passage_embeddings.npy` and `artifacts/embedding_cache.json`, the embedding cache: generated, and rebuilt automatically.
- The models: the embedding model downloads from Hugging Face on first run, and Qwen is pulled with Ollama.
- `.venv/` and `.env`.
