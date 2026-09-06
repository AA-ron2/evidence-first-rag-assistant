# Source documents

The application uses three public policy and guidance documents about responsible AI and higher education. Download each document from its original publisher and keep the expected filename shown below.

| Source | Publisher | Official page | Expected local filename |
|---|---|---|---|
| *Taalbeleid* (January 2026) | Hogeschool Rotterdam | [Hogeschool Rotterdam: Taalbeleid](https://www.hogeschoolrotterdam.nl/onderzoek/kenniscentra/talentontwikkeling/go/hogeschool-rotterdam-en-taal/) | `hr_taalbeleid_2026.pdf` |
| *AI-GO in Actie: Handreiking voor AI-geletterdheid in het onderwijs* (2026) | Npuls | [Npuls knowledge base](https://npuls.nl/kennisbank/ai-go-in-actie) | `npuls_ai_go_2026.pdf` |
| *Guidance for generative AI in education and research* (2023) | UNESCO | [UNESCO publication page](https://www.unesco.org/en/articles/guidance-generative-ai-education-and-research) | `unesco_genai_education_research.pdf` |

Place the files in `data/raw/`:

```text
data/raw/hr_taalbeleid_2026.pdf
data/raw/npuls_ai_go_2026.pdf
data/raw/unesco_genai_education_research.pdf
```

The raw PDFs are intentionally excluded from Git. Users are responsible for obtaining and using the source documents in accordance with the publishers' terms and applicable licences.

This small multilingual corpus supports demonstrations of PDF extraction, semantic retrieval, page-level evidence attribution, grounded local generation, abstention for unsupported questions, and separate retrieval and generation evaluation.
