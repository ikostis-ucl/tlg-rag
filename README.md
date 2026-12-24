# TLG-RAG

Implementation of **TimeLineGraph-RAG (TLG-RAG)**: a temporally-structured GraphRAG
system built around an event-centered knowledge graph. Events are extracted from text
chunks with a "who did what and when" schema (`ACTOR`, `DETAIL`, `TIMEPOINT` nodes
around `EVENT` anchors), grouped into subject-coherent timeline threads, and queried by
deterministic boundary-state retrieval so that only the single factual state valid at the
queried timepoint is returned.

## About

Standard Retrieval-Augmented Generation (RAG) struggles with dynamic databases where current and historical facts coexist, often returning outdated evidence that violates a query's temporal constraints. While recent graph RAGs model chronology, they typically retrieve full event histories, shifting the burden of temporal disambiguation onto the generator. We propose TimeLineGraph-RAG (TLG-RAG), a framework that encodes temporal validity structurally. TLG-RAG extracts events using a "who did what and when" schema and clusters them into strictly ordered, subject-coherent timeline threads. This enables deterministic boundary-event retrieval, analytically condensing these threads to return only the single factual state valid at the queried timepoint. By reducing the generator's exposure to historical noise, TLG-RAG improves retrieval accuracy and grounds generation in a compact, consistent context, as demonstrated on the HoH benchmark and ConMM dataset.

---

## Branches

| Branch | Contents |
|---|---|
| `main` | The TLG-RAG pipeline: graph construction (`run_kg_generation.py`) and retrieval with answer generation (`run_inference.py`). |
| `experiments` | Everything on `main`, plus the code used only for the paper's experiments: the graph-construction diagnostic (`run_kg_diagnostics.py`), the gold-graph builder that validates it (`build_golden_graph.py`), the ablation switches (`--ablation-mode` and the `--abl-*` flags) and the retrieval animation. Its README describes these runs and reports their results. |

Use `main` to run TLG-RAG on your own data. Use `experiments` to reproduce the paper's results.

---

## How it works

- **Graph construction.** Each evidence chunk is parsed into one or more `EVENT`
  anchors, each surrounded by `ACTOR` (who), `DETAIL` (what), and `TIMEPOINT` (when)
  nodes. `ACTOR`/`DETAIL` mentions are deduplicated by embedding similarity, with an
  LLM-as-a-judge resolving borderline pairs. Events are then grouped into
  subject-coherent threads and spliced onto a single time-ordered chain per thread,
  connected by untyped bidirectional `SAME_THREAD` edges between temporal neighbours.
- **Retrieval.** A natural-language query is parsed into `ACTOR`/`DETAIL`/`TIMEPOINT`
  anchors, which are resolved against the graph. For each matched thread the retriever
  selects the boundary state valid at the query timepoint (chain-boundary collapse over
  the `SAME_THREAD` connected component) and ranks candidates by the paper's Eq. 1,
  `s = (1 - mu) * cos + mu * exp(-|dt| / sigma)`, combining semantic similarity with an
  exponential temporal decay.
- **Generation.** The compact boundary-state context is passed to a Groq LLM for answer
  generation.

The knowledge base is stored in PostgreSQL: node/edge structure in an Apache AGE graph
and evidence embeddings in a pgvector table.

---

## Prerequisites

| Requirement | Notes |
|---|---|
| Python 3.10 (`>=3.10,<3.11`) | See `.python-version` / `pyproject.toml` |
| [uv](https://github.com/astral-sh/uv) | Recommended package manager (or use `pip`) |
| PostgreSQL with [Apache AGE](https://age.apache.org/) | AGE extension must be loaded in the target database |
| [pgvector](https://github.com/pgvector/pgvector) | Required for the vector evidence table |
| [Groq API key](https://console.groq.com/) | Used for event splitting, entity deduplication, query anchor resolution, and answer generation |

---

## Installation

```bash
git clone <repo-url>
cd tlg-rag

# Install with uv (creates .venv automatically)
uv sync

# Or with pip into an existing venv
pip install -e .
```

Optional extra:

```bash
uv sync --extra gpu             # GPU-accelerated FAISS
```

---

## Configuration

Runtime parameters can be supplied as CLI flags, environment variables, or a `config.ini`
file at the project root. Environment variables mirror the long flag names in
upper-snake-case (for example `--postgres-db` -> `POSTGRES_DB`). On startup the app loads
variables from `assets/env/.env` (git-ignored), so create that file with your values:

```ini
# assets/env/.env
POSTGRES_DB=mydb
POSTGRES_USER=myuser
POSTGRES_PASSWORD=mypassword
GROQ_API_KEY=gsk_...
```

Common optional overrides (shown with defaults):

```ini
POSTGRES_HOST=localhost
POSTGRES_PORT=5432
COLLECTION_NAME=documents
EMBEDDING_MODEL=Qwen/Qwen3-Embedding-0.6B
MODEL_CACHE_DIR=assets/model_cache
LLM_MODEL=llama-3.3-70b-versatile
EVENT_SPLITTING_MODEL=llama-3.1-8b-instant
DEDUP_LLM_MODEL=llama-3.1-8b-instant
LLM_SEED=42
```

The embedding model must match between KG generation and inference. The `--graph-name`
is inferred from the collection name (and event-linking strategy) when not given.

---

## Knowledge Graph Generation

Reads evidence rows from the pgvector table, runs entity extraction and event splitting,
deduplicates `ACTOR`/`DETAIL` nodes, writes the AGE graph, and links `EVENT` nodes into
subject threads.

```bash
# Basic run — graph name inferred from the collection name
python run_kg_generation.py \
  --postgres-db mydb \
  --postgres-user myuser \
  --postgres-password mypassword \
  --collection-name documents \
  --dataset-type auto

# Explicit graph name and larger batch size
python run_kg_generation.py \
  --postgres-db mydb --postgres-user myuser --postgres-password mypassword \
  --collection-name documents --graph-name my_graph --batch-size 50

# Dry run: process at most 20 rows
python run_kg_generation.py \
  --postgres-db mydb --postgres-user myuser --postgres-password mypassword \
  --collection-name documents --limit 20

# Non-interactive (headless) drop-and-rebuild
python run_kg_generation.py \
  --postgres-db mydb --postgres-user myuser --postgres-password mypassword \
  --collection-name documents --headless-action drop
```

`--dataset-type` accepts `auto` (default), `hoh`, or `conmm`; `auto` infers the parser
from the collection name. If a graph already exists the CLI prompts for `(u)pdate`,
`(d)rop`, or `(c)ancel`; pass `--headless-action {update,drop,cancel}` to skip the prompt.

Key graph-construction flags:

| Flag | Default | Description |
|---|---|---|
| `--event-linking-strategy` | `thread_cluster` | Groups events into subject threads, then links temporal neighbours with untyped `SAME_THREAD` edges |
| `--event-link-thread-attach-threshold` | `0.80` | Cosine similarity at/above which an event joins an existing thread; below it starts a new thread |
| `--entity-match-sim-high` | `0.95` | Cosine at/above which two mentions auto-merge (dedup), without the LLM judge |
| `--entity-match-sim-low` | `0.80` | Floor above which a borderline pair is referred to the LLM judge |
| `--batch-size` | `1` | Evidence rows per batch |

---

## Inference

Parses a natural-language query into anchors, resolves them against the graph, retrieves
the boundary state at the query timepoint, and generates an answer.

### Interactive mode

```bash
python run_inference.py \
  --postgres-db mydb --postgres-user myuser --postgres-password mypassword \
  --collection-name documents --graph-name my_graph \
  --mode interactive

# Pass an initial query directly
python run_inference.py \
  --postgres-db mydb ... --mode interactive \
  --query "What changed in the port authority policy after 2022?"
```

### Random mode — sample N queries from the collection

```bash
python run_inference.py \
  --postgres-db mydb ... --mode random --limit 20
```

### Benchmark mode — full evaluation run with checkpoint/resume

```bash
python run_inference.py \
  --postgres-db mydb ... --mode benchmark --test-size-pct 100
```

Benchmark mode replays generation across every context size in `--slice-ks` and every
model in `--gen-models`, checkpoints progress to `benchmark_progress.jsonl`, and writes
per-cell run logs. Results are written as JSON to `data/output/<collection_name>/`
(or under `--output-subdir` when set).

Key inference flags:

| Flag | Default | Description |
|---|---|---|
| `--retriever-mode` | `local` | Retriever selector |
| `--local-top-k` | `5` | Top-k events returned after boundary selection and re-ranking |
| `--retrieval-mu` | `0.4` | Temporal weight `mu` in Eq. 1 (`1 - mu` is the semantic weight) |
| `--retrieval-time-decay-sigma-days` | `365.0` | Sigma (days) of the exponential temporal decay |
| `--llm-model` | `llama-3.3-70b-versatile` | Groq model for answer generation |
| `--test-size-pct` | `15.0` | Fraction of queries used in benchmark mode `[0.1, 100.0]` |
| `--slice-ks` | `15,10,5` | Generator context sizes to slice retrieved evidence to (benchmark) |
| `--gen-models` | `llama-3.3-70b-versatile,llama-3.1-8b-instant` | Generator models replayed in benchmark |
| `--output-subdir` | (collection name) | Subdirectory under `data/output/` for results |
| `--debug` | off | Verbose retrieval and linking logs |
