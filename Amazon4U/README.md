# Amazon4U: how much does knowledge-graph information improve a GNN recommender?

This branch holds the final submission. The paper asks how much product facts from a
knowledge graph (KG) improve a graph neural network (GNN) recommender over collaborative
filtering (LightGCN), and why. All results are on the validation split of the Amazon Reviews
2023 Musical_Instruments benchmark. The test split was never read.

Toys_and_Games and Electronics are in the project's scope but have not been run. Their cells
in the paper's tables are blank.

## Where things are

| What | Path |
|---|---|
| The paper (PDF and LaTeX source) | [`docs/paper/kg-gnn-paper.pdf`](docs/paper/kg-gnn-paper.pdf), `kg-gnn-paper.tex`, `references.bib` |
| Figure 1, how the KG is built | `data/visualizations/kg-gnn-v3-redesign/kg-build.tex` and `.pdf` |
| Figure 2, the model | `data/visualizations/kg-gnn-v3-redesign/combined-model-shorter-version.tex` and `.pdf` |
| A longer five-panel model figure, for slides | `data/visualizations/kg-gnn-v3-redesign/combined-model.tex` and `.pdf` |
| The scripts that compute every number in the paper, and their outputs | `data/reports/paper-v1/` |
| The length-dial check (Figure 3) | `data/reports/kg-gnn-v3-hillclimb-v1/learning-checks/` |
| One row per design experiment, with its result and decision | `data/reports/kg-gnn-v3-hillclimb-v1/decision.tsv` |
| The research questions, agreed before the experiments | [`docs/research-questions.md`](docs/research-questions.md) |
| The paper plan and its decisions | [`docs/paper-outline.md`](docs/paper-outline.md) |
| The model redesign: suspected issues, ideas tried, results | [`docs/kg-gnn-v3-redesign.md`](docs/kg-gnn-v3-redesign.md) |
| Evaluation rules, training rules, graph schema | `docs/evaluation-protocol.md`, `docs/training-semantics.md`, `docs/kg-v3-graph-build.md`, `docs/kg-schema.md` |

## The code

The model is `SchemaHeteroGNN` in `scripts/graph_variants.py`. Each design in the paper is a
`Design` there: `buyers_full_weight` is SchemaHeteroGNN-base, and `combined` is the full model
with attention, user-fact links and the neighbour cap. `scripts/graph_check_run.py` trains one
model and writes its validation result.

| Script | Role |
|---|---|
| `scripts/kg_v3_graph.py`, `graph_facts.py`, `kg_v2_facts.py`, `kg_accessory.py` | Build the KG facts from training products |
| `scripts/graph_variants.py` | The GNN and its designs |
| `scripts/vectorized_models.py` | LightGCN and the softmax loss |
| `scripts/graph_check_run.py`, `training_run.py`, `vector_trainer.py` | Training and epoch selection |
| `scripts/vectorized_evaluation.py`, `recommendation_evaluation.py` | Full-catalog ranking metrics |
| `scripts/epoch_diagnostics.py`, `end_of_run_checks.py` | AUC, fact probes and fact-removal checks |
| `scripts/kg_ppr.py`, `kg_ppr_validation.py` | The KG-only baseline (personalized PageRank) |
| `scripts/popularity.py` | The Popularity baseline |
| `scripts/bootstrap.py` | Paired bootstrap intervals |
| `scripts/rq_behaviour.py` | RQ1 and RQ3 measures |

## Run the tests

From `Amazon4U/`, with Python 3.13, PyTorch 2.10 and the packages in `requirements.txt`:

```sh
python -m unittest discover -s tests
```

The tests use small built-in graphs. They need no downloaded data.

## Reproduce the paper's numbers

The scripts in `data/reports/paper-v1/` read the saved training runs and the dataset, which
are not in this branch. The runs are about 500 MB and the raw Amazon data is downloaded with
`scripts/download_5core.py`. The scripts use absolute paths from the machine they ran on.
Each script's first lines say what it reads and writes. Every output JSON in that folder is
the exact file the paper's tables were copied from.

Models were trained on NVIDIA Tesla T4 and RTX A4000 GPUs, at seeds 42, 2026 and 3407.
