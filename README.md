# Multi-Hop RAG Ablation Study

Ablation study on [MultiHop-RAG](https://huggingface.co/datasets/yixuantt/MultiHopRAG) (Tang & Yang, 2024): do stronger dense retrievers and instruct LLMs compose for multi-hop news QA?

Corpus: 609 documents, 2,556 queries. Best pipeline **BGE-base + Qwen2-7B** at overall F1 **0.42**. Swapping retrievers moved end-to-end F1 by under 1%; the reader was the bottleneck. On 301 unanswerable queries, Qwen2 abstained correctly ~77% of the time while Llama-2 hallucinated on 99.3%.

## Report

Write-up source: [`report/report.tex`](report/report.tex) (XeLaTeX, STIX Two). Figures: `report/figures/`. Built PDF: [`report/report.pdf`](report/report.pdf).

```sh
cd report && xelatex report.tex && xelatex report.tex
```

## Setup

Four dense retrievers (`rankerA`-`D`) and an eight-way RAG matrix (`ragA1`-`A4`, `ragB1`-`B4`: top-2 retrievers × Llama-2/3, Mistral, Qwen2). Eval helpers and run scripts live in `scripts/`. Summary metrics and failure samples are under `logs/`.

Dataset: download MultiHop-RAG separately (not vendored here). Sample fixtures for smoke tests are in `data/`.

```sh
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

GPU run scripts assume a conda env (`CONDA_ENV`, default `rag`) and optional `WORKING_DIR` / `ZONE_LOGS` overrides.

## Results (summary)

| Retriever | Hits@10 |
|---|---|
| BGE-base-en-v1.5 | 0.77 |
| llm-embedder | 0.70 |
| all-MiniLM-L6-v2 | 0.67 |
| gte-base | 0.65 |

Best RAG F1: **0.42** (BGE + Qwen2). Full tables: `logs/summary_statistics.txt`.

## Layout

| Path | Contents |
|---|---|
| `rankerA.py`-`rankerD.py` | Stage 1 dense retrievers |
| `ragA1.py`-`ragB4.py` | Stage 2 RAG pipelines |
| `scripts/` | Eval, figures, GPU run helpers |
| `staging/` | Smoke-test retriever stubs |
| `data/` | Small fixtures (not the full corpus) |
| `logs/` | Summary stats and failure samples |
| `report/` | LaTeX source + figures |
| `output/` | Large prediction dumps (gitignored) |
