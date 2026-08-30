# AGENTS.md

PhyloVAE (ICLR 2025, CPU) plus a thesis "Gap-1" Transformer encoder extension, packaged for Windows and driven by the numbered `.bat` files. Not a git repo; no tests/linter/formatter — verify code changes with a smoke run (see §Smoke test).

## Setup
- One-time: run `1_setup.bat` — creates `.venv` and pip-installs torch, omegaconf, ema-pytorch, ete3, biopython, etc. Prefer this `.venv` (activate via `call .venv\Scripts\activate.bat`); the repo-root `environment.yaml` (conda, python 3.10) is the reference spec and older.
- Python 3.13+ needs `pip install legacy-cgi` for ete3 (`1_setup.bat` auto-handles). Avoid Python 3.13+ if you can.
- Every `.bat` starts with `cd /d "%~dp0"`; run all python from the repo root.

## Commands (repo root, `.venv` active; all overrides via OmegaConf dot-path)
- Train: `python main.py base.mode=train data.dataset=DS1 data.rep_id=1 encoder.gnn_type=transformer base.datetime=run1`
- Test / marginal likelihood: `base.mode=test` (same flags as train; cmd averages 50 K=1000 passes — slow on CPU, prefer `eval_mll.py`)
- KL to ground truth: add `data.empFreq=True` — needs `data/raw_data/` + `process_empFreq`, **not shipped** (only `data/short_run_data/` exists), so not runnable out of the box.
- Representations: `base.mode=rep` loads the `ema` key from the trained checkpoint.
- Quick MLL: `python eval_mll.py <ggnn|transformer> <model|ema> <reps> [datetime_tag]` (default tag `full-<encoder>`).
- Other data / reps: `python -c "from src.datasets import process_data; process_data('DS1', 2)"` — reads `data/short_run_data/DS1/rep_2/DS1.trprobs`, writes `embed_data/DS1/repo2/`. Only DS1/rep_1 is pre-embedded.

### Smoke test
Full run is 200,000 iterations (`optimizer.maxIter`). Fast check: `... optimizer.maxIter=50 optimizer.test_freq=25 optimizer.lb_freq=50 optimizer.save_freq=50` — expected DS1/rep_1 ggnn vs transformer results in IMPLEMENTATION.md §8.

## Config & code gotchas
- **The shipped `.venv` is machine-broken**: `.venv\Scripts\python.exe` is a stub pointing at `C:\Users\Mahdi\...\Python.3.11` which does not exist on other machines. If `.venv` fails to activate, just run `1_setup.bat` to rebuild it (creates a fresh venv + installs deps). `__pycache__/*.cpython-311.pyc` confirm the venv was built with CPython 3.11.
- `config.yaml` defaults train DS1/rep_1, `base.datetime=2024-01-01`, 200,000 iters. Data present in `data/short_run_data/`: DS1 (reps 1–10), DS2, DS3, DS4. Only DS1/rep_1 is pre-embedded → any other data/rep needs `process_data` first.
- `encoder.gnn_type` selects encoder: `ggnn` (original, default) vs `transformer` (extension). `TransformerModel` in `src/reverse_models.py` is a drop-in for `GNNModel` — identical `mp_forward(node_features, edge_index) -> [B, 2*latent_dim]`, reuses original `GraphPooling`. GGNN path untouched; downstream/decoder/IWAE shared.
- Transformer keys: `n_heads`, `tf_layers`, `tf_ff_dim`, `tf_dropout`, `tf_struct_bias`. `encoder.hidden_dim` **must** be divisible by `n_heads` (default 100/4). Transformer adds `input_proj` (Linear ntips→hidden_dim) where the GNN zero-pads.
- **CRITICAL**: `main.py` builds the result folder with `exist_ok=False` when `base.mode=train` — reusing an existing `base.datetime` crashes immediately. Always change `base.datetime` per train run (`.bat`s use `full-transformer` / `full-ggnn`).
- CPU threads default to **1** (`TORCH_THREADS` env; `.bat`s export `%NUMBER_OF_PROCESSORS%`). `num_workers=0` everywhere (Windows compat).

## Results
`results/tde/{dataset}/rep_{rep_id}/latent_dim_{d}_batch_size_{bs}_n_particles_{K}_{gnn_type}_{aggr}_{datetime}/` containing `final.log` (watch `Iter` / `>>>` lines), `final.pt` (dict keys `model`, `ema`; `save_freq` checkpoints named `<it>.pt`), `*_mlls.npy`, `tb_log/`. `eval_mll.py` recomputes this exact path to load a checkpoint.