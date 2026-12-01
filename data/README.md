# Source documents

The corpus is a reading list on how large language models work: six chapters of a textbook and 14 research papers. The PDFs are not in this repository, because their licences differ. Download each one from the link below and save it in `data/raw/` under the file name shown.

Every PDF in `data/raw/` is indexed, so you can leave papers out or add your own. Answers show the file name as the source of each passage, so keep the names short and readable. When the documents change, the embedding cache is rebuilt on the next run.

## Textbook

| Source | Link | File names |
|---|---|---|
| Jurafsky & Martin, *Speech and Language Processing*, 3rd edition draft of 19 August 2026: chapters 2, 5, 6, 7, 8 and 11 | [web.stanford.edu/~jurafsky/slp3](https://web.stanford.edu/~jurafsky/slp3/) | `slp3_ch02.pdf`, `slp3_ch05.pdf`, `slp3_ch06.pdf`, `slp3_ch07.pdf`, `slp3_ch08.pdf`, `slp3_ch11.pdf` |

## How LLMs work

| Paper | Link | File name |
|---|---|---|
| Sennrich et al. (2016). *Neural Machine Translation of Rare Words with Subword Units* | [ACL Anthology P16-1162](https://aclanthology.org/P16-1162/) | `sennrich2016.pdf` |
| Vaswani et al. (2017). *Attention Is All You Need* | [arXiv 1706.03762](https://arxiv.org/abs/1706.03762) | `vaswani2017.pdf` |
| Brown et al. (2020). *Language Models are Few-Shot Learners* | [arXiv 2005.14165](https://arxiv.org/abs/2005.14165) | `brown2020.pdf` |
| Hoffmann et al. (2022). *Training Compute-Optimal Large Language Models* | [arXiv 2203.15556](https://arxiv.org/abs/2203.15556) | `hoffmann2022.pdf` |
| Ouyang et al. (2022). *Training language models to follow instructions with human feedback* | [arXiv 2203.02155](https://arxiv.org/abs/2203.02155v1) | `ouyang2022.pdf` |

## Retrieval-augmented generation and its risks

| Paper | Link | File name |
|---|---|---|
| Lewis et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* | [arXiv 2005.11401](https://arxiv.org/abs/2005.11401) | `lewis2020.pdf` |
| Gao et al. (2023). *Retrieval-Augmented Generation for Large Language Models: A Survey* | [arXiv 2312.10997](https://arxiv.org/abs/2312.10997) | `gao2023.pdf` |
| Greshake et al. (2023). *Not what you've signed up for: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection* | [arXiv 2302.12173](https://arxiv.org/abs/2302.12173) | `greshake2023.pdf` |

## Agents

| Paper | Link | File name |
|---|---|---|
| Wang et al. (2024). *A Survey on Large Language Model based Autonomous Agents* | [arXiv 2308.11432](https://arxiv.org/abs/2308.11432) | `wang2024.pdf` |
| Yao et al. (2023). *ReAct: Synergizing Reasoning and Acting in Language Models* | [arXiv 2210.03629](https://arxiv.org/abs/2210.03629) | `yao2023.pdf` |
| Shinn et al. (2023). *Reflexion: Language Agents with Verbal Reinforcement Learning* | [arXiv 2303.11366](https://arxiv.org/abs/2303.11366) | `shinn2023.pdf` |
| Wu et al. (2023). *AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation* | [arXiv 2308.08155](https://arxiv.org/abs/2308.08155v2) | `wu2023.pdf` |
| Kapoor et al. (2024). *AI Agents That Matter* | [arXiv 2407.01502](https://arxiv.org/abs/2407.01502v1) | `kapoor2024.pdf` |
| Singh et al. (2025). *Agentic Retrieval-Augmented Generation: A Survey on Agentic RAG* | [arXiv 2501.09136](https://arxiv.org/abs/2501.09136) | `singh2025.pdf` |

## Licences

The textbook draft is free to read on the authors' site. Each paper keeps the licence its authors or publisher chose; it is shown on the paper's arXiv or ACL Anthology page. Check it before you share a PDF.

## Earlier corpus

Up to v0.1 the corpus was three policy documents about AI in higher education. They are listed in [`data/README.md` at tag `v0.1-policy-corpus`](https://github.com/AA-ron2/evidence-first-rag-assistant/blob/v0.1-policy-corpus/data/README.md).
