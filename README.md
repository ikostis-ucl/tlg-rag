# tlg-rag

Implementation of **TLG-RAG**: a temporally-structured GraphRAG system built around an event-centered knowledge graph. The graph encodes WHO-WHAT-WHEN information from text chunks (ACTOR, DETAIL, TIMEPOINT nodes around EVENT anchors) and uses boundary-aware local retrieval for time-bounded question answering.

See `documentation/methodology.tex` for the full paper methodology.

---

## Prerequisites

| Requirement | Notes |
|---|---|
| Python ≥ 3.10 | Tested with 3.10 |
| [uv](https://github.com/astral-sh/uv) | Recommended package manager (or use `pip`) |
| PostgreSQL with [Apache AGE](https://age.apache.org/) | AGE extension must be loaded in the target database |
| [pgvector](https://github.com/pgvector/pgvector) | Required for the vector evidence table |
| [Groq API key](https://console.groq.com/) | Used for entity extraction, event splitting, deduplication, and answer generation |

---

## Installation

```bash
# Clone
git clone <repo-url>
cd tlg-rag

# Install with uv (creates .venv automatically)
uv sync

# Or with pip into an existing venv
pip install -e .
```

For GPU-accelerated FAISS (optional):

```bash
uv sync --extra gpu
```

---

## Configuration

All runtime parameters can be supplied as CLI flags, environment variables, or a `config.ini` file at the project root. The environment variables mirror the long flag names (upper-snake-case, e.g. `POSTGRES_DB`).

Copy the example env file and fill in your values:

```bash
cp assets/env/.env.example assets/env/.env   # edit as needed
```

Minimum required values:

```ini
POSTGRES_DB=mydb
POSTGRES_USER=myuser
POSTGRES_PASSWORD=mypassword
GROQ_API_KEY=gsk_...
```

Optional overrides (shown with defaults):

```ini
POSTGRES_HOST=localhost
POSTGRES_PORT=5432
COLLECTION_NAME=documents
EMBEDDING_MODEL=Qwen/Qwen3-Embedding-0.6B
MODEL_CACHE_DIR=assets/model_cache
LLM_MODEL=llama-3.3-70b-versatile
LLM_SEED=42
```

---

## Knowledge Graph Generation

Reads all evidence rows from the pgvector table, runs entity extraction + event splitting, deduplicates ACTOR/DETAIL nodes, writes the AGE graph, and links EVENT nodes into temporal threads.

```bash
# Basic run — graph name inferred from collection name
python run_kg_generation.py \
  --postgres-db mydb \
  --postgres-user myuser \
  --postgres-password mypassword \
  --collection-name documents \
  --dataset-type auto

# Explicit graph name and larger batch size
python run_kg_generation.py \
  --postgres-db mydb \
  --postgres-user myuser \
  --postgres-password mypassword \
  --collection-name documents \
  --graph-name my_graph \
  --batch-size 50

# Dry run: process at most 20 rows
python run_kg_generation.py \
  --postgres-db mydb \
  --postgres-user myuser \
  --postgres-password mypassword \
  --collection-name documents \
  --limit 20

# Non-interactive (headless) drop-and-rebuild
python run_kg_generation.py \
  --postgres-db mydb \
  --postgres-user myuser \
  --postgres-password mypassword \
  --collection-name documents \
  --headless-action drop
```

`--dataset-type` accepts `auto` (default), `hoh`, `mhqa`, or `conmm`. `auto` infers from the collection name.

Key event-linking flags:

| Flag | Default | Description |
|---|---|---|
| `--event-link-max-predecessors` | `3` | Max thread predecessors a new event may attach to |
| `--event-link-stable-similarity-threshold` | `0.97` | Cosine similarity above which pairs are labeled STABLE\_WITH |
| `--event-link-relation-judge-band-low` | `0.85` | Lower bound of the LLM relation-judge band |
| `--event-link-relation-judge-band-high` | `0.97` | Upper bound of the LLM relation-judge band |
| `--event-link-thread-attach-threshold` | `0.6` | Weighted-Jaccard threshold for soft thread attachment (§Thread Assignment) |

---

## Inference

Parses a natural-language query into ACTOR/DETAIL/TIMEPOINT anchors, resolves them against the graph, retrieves boundary events, and generates an answer.

### Interactive mode (default)

```bash
python run_inference.py \
  --postgres-db mydb \
  --postgres-user myuser \
  --postgres-password mypassword \
  --collection-name documents \
  --graph-name my_graph \
  --mode interactive
```

Pass an initial query directly:

```bash
python run_inference.py \
  --postgres-db mydb ... \
  --mode interactive \
  --query "What changed in the port authority policy after 2022?"
```

### Random mode — sample N queries from the collection

```bash
python run_inference.py \
  --postgres-db mydb ... \
  --mode random \
  --limit 20
```

### Benchmark mode — full evaluation run with checkpoint/resume

```bash
python run_inference.py \
  --postgres-db mydb ... \
  --mode benchmark \
  --test-size-pct 100
```

Results are written as JSON to `data/output/<collection_name>/`.

Key inference flags:

| Flag | Default | Description |
|---|---|---|
| `--local-top-k` | `5` | Top-k events returned after boundary selection and re-ranking |
| `--llm-model` | `llama-3.3-70b-versatile` | Groq model for answer generation |
| `--test-size-pct` | `15.0` | Fraction of queries used in benchmark mode `[0.1, 100.0]` |
| `--debug` | off | Enable verbose retrieval and linking logs |

---

## Graph Visualization

Renders an existing AGE graph as an interactive HTML file saved to `assets/graph_viz/`.

```bash
# By explicit graph name
python run_graph_visualization.py --graph-name my_graph

# Omit --graph-name to list available graphs and pick interactively
python run_graph_visualization.py \
  --postgres-db mydb \
  --postgres-user myuser \
  --postgres-password mypassword

# Infer graph name from the same args used for KG generation (HoH-S collections)
python run_graph_visualization.py \
  --postgres-db hoh_qa_s \
  --collection-name hoh_qa_s_collection \
  --event-linking-strategy thread_cluster

# Cap rendered nodes/edges for large graphs
python run_graph_visualization.py --graph-name my_graph --max-nodes 300 --max-edges 600
```

---

## Running Tests

```bash
PYTHONPATH=. pytest -q
```

---

## Documentation

All specification and design documents live under `documentation/` (not tracked by git):

| File | Contents |
|---|---|
| `documentation/methodology.tex` | Full paper methodology |
| `documentation/GRAPH_SCHEMA.md` | AGE graph schema and node/edge definitions |
| `documentation/RETRIEVAL.md` | Local retrieval algorithm detail |
| `documentation/DATA.md` | Dataset and database schema contract |
| `documentation/INFERENCE.md` | Inference runtime and execution contract |
| `documentation/OUTPUT.md` | Output JSON schema |

---

## Notes

- If a graph already exists, the CLI prompts for `(u)pdate`, `(d)rop`, or `(c)ancel`; pass `--headless-action` to skip.
- Transitive reduction is always enforced by the event linker: chain insertion replaces an existing boundary edge with two new edges routed through the interjected event.
- Debug logs use `EVAL:` for candidate-pair assessment, `PLAN:` for committed link actions, and `MERGE:` for entity deduplication decisions.
- The embedding model must match between KG generation and inference runs.
- Work-in-progress algorithms (three-stage anchor detector, global retriever) are preserved locally under `.wip/` and excluded from git.

## Statement on AI Assistance

GitHub Copilot was used solely as a programming aid for boilerplate code generation and testing support in this codebase. The core research concept, methodological design, and algorithmic contributions originate from the authors, who retain full ownership of the work and full responsibility for its contents.