# TLG-RAG experiments

This branch holds the code and the instructions to reproduce the experiments of the
TLG-RAG paper: the main benchmark, the ablation study, the sensitivity sweep, the
graph-construction diagnostic and the retrieval animation.
The method itself, its installation and its configuration options are described in the
README of the [`main`](../../tree/main) branch.

## Branches

| Branch | Contents |
|---|---|
| `main` | The TLG-RAG pipeline: graph construction (`run_kg_generation.py`) and retrieval with answer generation (`run_inference.py`). |
| `experiments` (this branch) | Everything on `main`, plus the code used only for the paper's experiments: the graph-construction diagnostic (`run_kg_diagnostics.py`), the gold-graph builder that validates it (`build_golden_graph.py`), the ablation switches (`--ablation-mode` and the `--abl-*` flags) and the retrieval animation. |

Use `main` to run TLG-RAG on your own data. Use `experiments` to reproduce the paper's results.

---

## Setup

```bash
git clone <repo-url>
cd tlg-rag
git checkout experiments
uv sync
uv sync --extra visualization   # only for the retrieval animation
```

The experiments need PostgreSQL with [Apache AGE](https://age.apache.org/) and
[pgvector](https://github.com/pgvector/pgvector), and a [Groq API key](https://console.groq.com/).
Put the connection settings and the key in `assets/env/.env` (git-ignored):

```ini
# assets/env/.env
POSTGRES_USER=myuser
POSTGRES_PASSWORD=mypassword
GROQ_API_KEY=gsk_...
```

The two evaluation sets are prepared and loaded into PostgreSQL by
[data_processing](https://anonymous.4open.science/r/data_processing-2473)
(`build_hoh_eval.sh` for HoH, `run_conmm.py` for ConMM).
All run logs are scored with [rag_eval](https://anonymous.4open.science/r/rag_eval-4308).

## Evaluation setting

| | HoH | ConMM |
|---|---|---|
| Database | `hoh_eval` | `conmm` |
| Collection | `hoh_eval_collection` | `conmm_collection` |
| Base graph | `hoh_eval_collection_graph_tegl` | `conmm_collection_graph_tegl` |
| Dataset type | `hoh` | `conmm` |

Every configuration runs with the LLM seeds 40, 41 and 42 on one fixed graph, and results
are reported as mean ± std over the three seeds.
TLG-RAG keeps its defaults throughout: `theta_high` = 0.95 and `theta_low` = 0.80 for
entity matching, `theta_thread` = 0.80 for threading, `mu` = 0.4 and `sigma` = 365 days.

All results are written under `data/output/`:

| Experiment | Output folder |
|---|---|
| Main benchmark | `data/output/<collection>/seed_<n>/` |
| Ablation | `data/output/<collection>/internal_comparisons/ablation/<case>/seed_<n>/` |
| Sensitivity | `data/output/hoh_eval_collection/internal_comparisons/sensitivity/<case>/seed_42/` |

---

## 1. Build the base graphs

Each collection gets one graph, built once and reused by every seed and every
retrieval-side experiment.

```bash
python run_kg_generation.py \
  --postgres-db hoh_eval --collection-name hoh_eval_collection \
  --graph-name hoh_eval_collection_graph_tegl --dataset-type hoh \
  --headless-action drop

python run_kg_generation.py \
  --postgres-db conmm --collection-name conmm_collection \
  --graph-name conmm_collection_graph_tegl --dataset-type conmm \
  --headless-action drop
```

`--headless-action drop` rebuilds the graph from scratch. Use `update` to resume an
interrupted build.

## 2. Main benchmark

Run the benchmark once per seed and per dataset. Retrieval runs once per query, and
generation is replayed for each context size in `--slice-ks` (default `15,10,5`) and each
generator in `--gen-models` (default `llama-3.3-70b-versatile,llama-3.1-8b-instant`), so
each seed writes six run logs.

```bash
for seed in 40 41 42; do
  python run_inference.py \
    --postgres-db hoh_eval --collection-name hoh_eval_collection \
    --graph-name hoh_eval_collection_graph_tegl \
    --mode benchmark --retriever-mode local --test-size-pct 100 \
    --llm-seed "$seed" --output-subdir "hoh_eval_collection/seed_$seed"
done
```

For ConMM, replace the database, collection and graph with the ConMM values from the
table above.
Progress is checkpointed in `benchmark_progress.jsonl`, so an interrupted run resumes
where it stopped.
The run logs are named `run_logs_seed_<n>_k<k>_<model>_<timestamp>.json`.

## 3. Ablation

Component ablations are gated behind `--ablation-mode`. The per-component `--abl-*` flags
are honored only when that flag is set, so a run without it is identical to the main
pipeline.
The ablation runs on both datasets, at top-k 5, with Llama3.3-70B as the generator, over
the full evaluation set, for the seeds 40, 41 and 42.

| Case (output folder) | Switch | Stage | Graph |
|---|---|---|---|
| `full_model` | none | | base graph |
| `no_thread` | `--abl-no-thread-isolation` | graph construction | `<base graph>_abl_nothread` |
| `no_boundary` | `--abl-no-boundary-selection` (rank the full history instead of collapsing to the boundary state) | retrieval | base graph |
| `no_temporal` | `--retrieval-mu 0` | retrieval | base graph |
| `no_dedup_judge` | `--abl-no-dedup-judge` | graph construction | `<base graph>_abl_nodedupjudge` |
| `no_anchor_judge` | `--abl-no-anchor-judge` | retrieval | base graph |

A graph-construction ablation builds a new graph next to the base one, so the base graph
is never modified:

```bash
python run_kg_generation.py \
  --postgres-db hoh_eval --collection-name hoh_eval_collection --dataset-type hoh \
  --graph-name hoh_eval_collection_graph_tegl_abl_nothread \
  --ablation-mode --abl-no-thread-isolation --headless-action update
```

Each case is then benchmarked on its graph with the command below. A retrieval ablation
adds its switch (and `--ablation-mode`) to it, and `full_model` runs it unchanged.

```bash
for seed in 40 41 42; do
  python run_inference.py \
    --postgres-db hoh_eval --collection-name hoh_eval_collection \
    --graph-name hoh_eval_collection_graph_tegl \
    --mode benchmark --retriever-mode local --test-size-pct 100 \
    --local-top-k 5 --slice-ks 5 --gen-models llama-3.3-70b-versatile \
    --llm-seed "$seed" \
    --output-subdir "hoh_eval_collection/internal_comparisons/ablation/full_model/seed_$seed"
done
```

The full model is the same configuration as the k = 5, Llama3.3-70B cell of the main
benchmark, so its run logs can be copied from there instead of being produced again.
The ablation table of the paper is built by
`rag_eval/table_generation/generate_ablation_latex_tables.py`.

| Condition | HoH F1 | HoH Gen. | ConMM F1 | ConMM Gen. |
|---|---|---|---|---|
| Full model | 0.636 ± 0.004 | 0.643 ± 0.003 | 0.470 ± 0.011 | 0.437 ± 0.032 |
| w/o thread isolation | 0.528 ± 0.006 | 0.556 ± 0.014 | 0.404 ± 0.007 | 0.333 ± 0.014 |
| w/o boundary selection | 0.510 ± 0.003 | 0.537 ± 0.010 | 0.414 ± 0.005 | 0.368 ± 0.009 |
| w/o temporal scoring | 0.601 ± 0.004 | 0.560 ± 0.005 | 0.463 ± 0.008 | 0.435 ± 0.009 |
| w/o dedup judge | 0.670 ± 0.006 | 0.661 ± 0.006 | 0.477 ± 0.007 | 0.423 ± 0.028 |
| w/o anchor judge | 0.705 ± 0.002 | 0.683 ± 0.005 | 0.540 ± 0.011 | 0.410 ± 0.010 |

## 4. Sensitivity

On HoH, one hyperparameter at a time is set to each value below while the others keep
their defaults. The sweep uses the ablation benchmark command (top-k 5, Llama3.3-70B)
with seed 42 only, and writes to
`hoh_eval_collection/internal_comparisons/sensitivity/<case>/seed_42`, where `<case>` is
the hyperparameter and its value, for example `mu_0p2` or `theta_thread_0p60`.

| Hyperparameter | Flag | Values | Graph |
|---|---|---|---|
| Temporal weight `mu` | `--retrieval-mu` | 0.0, 0.2, 0.4, 0.6, 0.8 | base graph |
| Thread threshold `theta_thread` | `--event-link-thread-attach-threshold` | 0.50, 0.60, 0.70, 0.80, 0.90 | rebuilt per value |
| Entity-matching threshold `theta_high` | `--entity-match-sim-high` | 0.80, 0.85, 0.90, 0.95 | rebuilt per value |

`theta_thread` is a graph-construction setting, so each value needs its own graph, built
without `--ablation-mode`:

```bash
python run_kg_generation.py \
  --postgres-db hoh_eval --collection-name hoh_eval_collection --dataset-type hoh \
  --graph-name hoh_eval_collection_graph_tegl_sens_thth_0p60 \
  --event-link-thread-attach-threshold 0.60 --headless-action update
```

`theta_high` is used both when the graph is built (entity deduplication) and at retrieval
(anchor matching), so pass the same `--entity-match-sim-high` value to both
`run_kg_generation.py` and `run_inference.py`.
The run at the default value of each hyperparameter is the seed 42 run of the full model,
and `mu` = 0.0 is the `no_temporal` ablation.
The tables are built by `rag_eval/table_generation/generate_sensitivity_tables.py`.
H is the share of responses judged harmful.

| Setting | Gen. | F1 | Jaccard | H |
|---|---|---|---|---|
| `mu` = 0.0 | 0.552 | 0.598 | 0.560 | 13.6% |
| `mu` = 0.2 | 0.639 | 0.640 | 0.602 | 9.3% |
| `mu` = 0.4 | 0.640 | 0.635 | 0.597 | 9.2% |
| `mu` = 0.6 | 0.636 | 0.641 | 0.604 | 9.5% |
| `mu` = 0.8 | 0.653 | 0.647 | 0.610 | 9.1% |
| `theta_thread` = 0.50 | 0.555 | 0.578 | 0.533 | 12.4% |
| `theta_thread` = 0.60 | 0.580 | 0.613 | 0.576 | 11.3% |
| `theta_thread` = 0.70 | 0.628 | 0.622 | 0.580 | 10.7% |
| `theta_thread` = 0.80 | 0.640 | 0.635 | 0.597 | 9.2% |
| `theta_thread` = 0.90 | 0.664 | 0.638 | 0.586 | 8.5% |
| `theta_high` = 0.80 | 0.652 | 0.566 | 0.492 | 10.4% |
| `theta_high` = 0.85 | 0.681 | 0.628 | 0.578 | 8.1% |
| `theta_high` = 0.90 | 0.653 | 0.641 | 0.599 | 9.1% |
| `theta_high` = 0.95 | 0.640 | 0.635 | 0.597 | 9.2% |

## 5. Graph-construction diagnostic

`run_kg_diagnostics.py` compares a constructed AGE graph against the ground truth that
the HoH sampler stores in the metadata table, and localizes where graph construction
diverges: event extraction, thread assignment, thread-link structure, and the
downstream boundary-retrieval consequence.

```bash
python run_kg_diagnostics.py --db hoh_eval --collection hoh_eval_collection \
  --graph hoh_eval_collection_graph_tegl --output-dir data/output/diag
```

It writes `kg_diag_report.json` (the aggregate construction-accuracy table),
`kg_diag_per_thread.csv` and `kg_diag_faults.json`.

To validate the measurement, `build_golden_graph.py` builds a graph directly from the
gold threads, which the diagnostic should score as perfect:

```bash
python build_golden_graph.py --db hoh_eval --collection hoh_eval_collection \
  --source-graph hoh_eval_collection_graph_tegl \
  --golden-graph hoh_eval_collection_graph_tegl_golden
python run_kg_diagnostics.py --db hoh_eval --collection hoh_eval_collection \
  --graph hoh_eval_collection_graph_tegl_golden --output-dir data/output/diag_golden
```

## 6. Retrieval animation

Random mode with a single query can capture the retrieval process as an animation
(requires the `visualization` extra):

```bash
python run_inference.py \
  --postgres-db hoh_eval --collection-name hoh_eval_collection \
  --graph-name hoh_eval_collection_graph_tegl \
  --mode random --limit 1 \
  --enable-animation --animation-format gif
```

Artifacts are written under `data/output/animations/`.
