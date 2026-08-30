# OVERVIEW.md

PhyloVAE (**Phylo**genetic inference with **V**ariational **A**uto**E**ncoders,
ICLR 2025) is an unsupervised method for estimating the distribution over tree
topologies directly from sequence data. This repository packages a **CPU-only
port** of PhyloVAE for Windows, together with a thesis **"Gap-1"**: replacing the
original GNN inference encoder with a **Transformer encoder**, as a controlled
A/B experiment.

```
paper PhyloVAE (ggnn encoder)
        |
        +-- (this repo) Windows packaging: numbered .bat files, CPU-only
        |
        +-- thesis Gap-1 extension: Transformer encoder (drop-in for ggnn)
                |  identical everything else (node feats, latent, decoder,
                |  IWAE objective, dataset, preprocessing)
                +--> run ggnn vs transformer to compare empirically
```

## What it does

- Models tree topology density: learns a latent variable `z in R^2` over tree
  topologies sampled via IWAE (importance-weighted autoencoder).
- **Inference encoder** maps node features + adjacency to a latent `z`:
  - `ggnn` — the original L=2 GGNN message-passing encoder (baseline).
  - `transformer` — the Gap-1 extension: Pre-LN multi-head self-attention with
    a learnable adjacency (structure) bias, reusing the original graph pooling.
- **Decoder** maps `z` back to a tree-topology distribution.
- Modes: `train`, `test` (marginal likelihood), `rep` (tree-topology
  representations). Runs end-to-end on CPU.

## Scope

### In scope

- CPU-based implementation of PhyloVAE (ICLR 2025) matching the paper protocol.
- The Transformer encoder extension (`src/reverse_models.py`), exposed via
  `encoder.gnn_type = transformer`.
- One-click Windows workflow via `.bat` files: `1_setup`, `2_train_transformer_FULL`,
  `3_evaluate_transformer`, optional `2b_train_ggnn_FULL` / `3b_evaluate_ggnn`.
- Marginal-likelihood evaluation via `python eval_mll.py <encoder> <model|ema> <reps>`.
- Smoke-test protocol for verifying code changes without a full 200k run.
- Out-of-the-box data: `DS1` (reps 1-10), `DS2`, `DS3`, `DS4` in
  `data/short_run_data/`; only `DS1/rep_1` is pre-embedded.

### Out of scope / not shipped

- Ground-truth KL evaluation (`data.empFreq=True`): requires `data/raw_data/` +
  `process_empFreq`, which are **not** shipped — only `data/short_run_data/` exists.
- The full DS5-DS8 benchmark datasets (not bundled; see README for the Google Drive).
- GPU-first performance tuning; this port is single-threaded CPU by default.
- Agentic/training-automation tooling (this is a standalone research repo, not a
  service or MCP server).

## Repository layout (what matters)

| Path | Role |
|------|------|
| `main.py` | Entrypoint; all modes and OmegaConf CLI overrides |
| `config.yaml` | Single source of hyperparameters (data, encoder, decoder, IWAE, optimizer) |
| `src/reverse_models.py` | `GNNModel` (baseline) + `TransformerModel` (extension) |
| `src/latent_tree_model.py` | `VAETree`, encoder selection by `gnn_type`, decoder, IWAE |
| `src/datasets.py` | `EmbedData`, `process_data`, `process_empFreq` |
| `eval_mll.py` | Quick marginal-likelihood check (K=1000, N passes) |
| `1_setup.bat` | One-time env setup (creates `.venv`, installs deps) |
| `2/3_*.bat`, `2b/3b_*.bat` | Train / evaluate (transformer, ggnn) |
| `data/short_run_data/` | Training topology data (`.trprobs`) for DS1-4 |
| `embed_data/DS1/repo1/` | Pre-embedded node features/adjacency for DS1/rep_1 |
| `results/tde/.../` | Outputs: `final.log`, `final.pt` (keys `model`, `ema`), `*_mlls.npy` |

## Key entrypoints / commands

All commands run from the repo root with the `.venv` active. Overrides use
OmegaConf dot-paths.

- Train (full, 200k iters): `python main.py base.mode=train encoder.gnn_type=transformer base.datetime=full-transformer`
- Train (smoke test): add `optimizer.maxIter=50 optimizer.test_freq=25 optimizer.lb_freq=50 optimizer.save_freq=50`
- Marginal likelihood (paper-style, 50 passes): `base.mode=test ...`
- Quick MLL: `python eval_mll.py transformer model 5 full-transformer`
- Representations: `base.mode=rep`
- Build data for another rep: `python -c "from src.datasets import process_data; process_data('DS1', 2)"`

## Evaluation results

The committed `results/tde/DS1/rep_1/..._transformer_sum_full-transformer/`
contains a full 200k-iteration transformer run (`final.pt`, checkpoints, log).
Smoke-test comparison (50 iters) of ggnn vs transformer is in `IMPLEMENTATION.md`
§8; see §9 for why the iter-50 gap is not a convergence claim.

## References

- Paper: arXiv:2502.04730, ICLR 2025 Poster (Xie, Richman, Gao, Matsen, Zhang).
- Theses/related: VBPI, ARTreeFormer, PhyloGFN (see README).
- Upstream README: `README.md` (installation, full dataset instructions).
- Implementation report: `IMPLEMENTATION.md` (architectural details, smoke results).
