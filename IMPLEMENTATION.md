# Transformer Encoder Extension for PhyloVAE — Implementation Report

This document records the Gap-1 (encoder) extension only: replacing PhyloVAE's
L=2 GGNN inference encoder with a Transformer encoder, while keeping every other
component (node embeddings, latent dim = 2, Gaussian latent, decoder, IWAE
objective, dataset, preprocessing) identical. It is a controlled A/B experiment.

## 1. Exact files modified

| File | Change |
|------|--------|
| `src/reverse_models.py` | **Added** Transformer classes (135 new lines). GNN classes untouched. |
| `src/latent_tree_model.py` | Import line + a branch in `Encoder.__init__` selecting encoder by `cfg.encoder.gnn_type`. GGNN path unchanged in the `else`. |
| `config.yaml` | Added 5 transformer hyperparameters under `encoder`. `gnn_type: ggnn` kept as default. |

No changes to `main.py`, `datasets.py`, `vector_representation.py`, `utils.py`,
`treeManipulation.py`, the decoder, the objective, or the data pipeline.

## 2. Classes/functions ADDED (`src/reverse_models.py`)

- `MultiHeadSelfAttention` — scaled dot-product MHSA with an optional additive
  attention bias `[B, n_heads, L, L]`.
- `TransformerEncoderLayer` — Pre-LN block: MHSA + position-wise FFN, each with a
  residual connection.
- `TransformerModel` — drop-in replacement for `GNNModel`. Exposes the identical
  `mp_forward(node_features, edge_index) -> [B, 2*latent_dim]` and **reuses the
  original `GraphPooling`** for the graph-level readout.

## 3. Classes/functions CHANGED

- `src/latent_tree_model.py :: Encoder.__init__` — now branches:
  `gnn_type == 'transformer'` builds `TransformerModel`; anything else builds the
  original `GNNModel` (baseline path bit-for-bit preserved).
- Import: `from src.reverse_models import GNNModel, TransformerModel`.

## 4. Architecture: before vs after

```
BEFORE (encoder = ggnn)                AFTER (encoder = transformer)
node_features [B,52,27]                node_features [B,52,27]
edge_index    [B,52,3]                 edge_index    [B,52,3]
      |                                      |
GatedGraphConv  (L=2 GRU message         Linear(27->100)
passing, 2-hop receptive field)              |
      |                                 tf_layers x { MHSA(4 heads) + FFN(256) }
                                        global receptive field + adjacency bias
      |                                      |
GraphPooling (net->sum->readout)  <==  GraphPooling  (SAME module reused)
      |                                      |
   [B, 4]                                 [B, 4]
      |                                      |
 chunk -> mu[B,2], std[B,2]            chunk -> mu[B,2], std[B,2]   (identical downstream)
      |                                      |
 reparameterize -> decoder -> IWAE     reparameterize -> decoder -> IWAE  (UNCHANGED)
```

## 5. Transformer hyperparameters (and why)

| Hyperparameter | Value | Reason |
|---|---|---|
| `hidden_dim` (d_model) | 100 | Same width the GGNN used (`encoder.hidden_dim`), keeps capacity comparable. |
| `n_heads` | 4 | 100 is divisible by 4 (head dim 25); small enough for 52-node trees. |
| `tf_layers` | 2 | Matches the GGNN's 2 rounds for a fair depth comparison; self-attention already gives global reach at each layer (the whole point of Gap 1). Kept as a **separate** key so the GGNN's `num_layers` is not overloaded. |
| `tf_ff_dim` | 256 | Standard ~2–3x d_model FFN width. |
| `tf_dropout` | 0.0 | Matches the deterministic baseline (no dropout in the GGNN encoder). |
| `tf_struct_bias` | True | Injects tree structure into attention (the "positionally-aware" requirement). Init to 0 so training begins at plain global attention. |

## 6. Provenance (thesis vs ARTreeFormer vs my choice)

- **Thesis:** replace GRU message passing with positionally-aware multi-head
  self-attention over the node set; keep everything else identical; motivation =
  global vs 2-hop receptive field.
- **ARTreeFormer [17]:** the idea that global attention replaces local GNN
  message passing to capture global structure in one pass. Its fixed-point node
  embeddings are **deliberately not adopted** (the experiment keeps PhyloVAE's
  original Dirichlet-energy node features).
- **My implementation decisions (not specified by the thesis):** Pre-LN block
  layout; d_model=100; 4 heads; FFN=256; tf_layers=2; reuse of `GraphPooling`
  for the readout; and the specific learnable per-head adjacency attention-bias
  form. All are config-exposed.

## 7. Commands used

Build data (unchanged pipeline):
```
python -c "from src.datasets import process_data; process_data('DS1', 1)"
```

Train (identical flags; only `encoder.gnn_type` differs; monitoring cadence set
so the 50-iter run logs an initial and final window mean + a K=1000 estimate):
```
# baseline
python main.py base.mode=train data.dataset=DS1 data.rep_id=1 \
  decoder.num_layers=4 decoder.latent_dim=2 objective.batch_size=10 \
  objective.n_particles=32 encoder.gnn_type=ggnn \
  optimizer.maxIter=50 optimizer.test_freq=25 optimizer.lb_freq=50 \
  optimizer.save_freq=50 base.seed=2024 base.datetime=smoke2-ggnn

# transformer (only encoder.gnn_type changes)
python main.py base.mode=train data.dataset=DS1 data.rep_id=1 \
  decoder.num_layers=4 decoder.latent_dim=2 objective.batch_size=10 \
  objective.n_particles=32 encoder.gnn_type=transformer \
  optimizer.maxIter=50 optimizer.test_freq=25 optimizer.lb_freq=50 \
  optimizer.save_freq=50 base.seed=2024 base.datetime=smoke2-transformer
```

Marginal likelihood (K=1000). The paper's test script averages 50 passes; on
CPU that is ~67 min/encoder, so a reduced-rep evaluation (`eval_mll.py`, 3 reps)
was used. Single-pass K=1000 estimates are also in the training logs (`>>>` line).
```
python eval_mll.py ggnn model 3
python eval_mll.py ggnn ema 3
python eval_mll.py transformer model 3
python eval_mll.py transformer ema 3
```

## 8. Smoke-test results (DS1 rep_1, 1278 trees, 50 iterations, seed 2024, CPU)

| Metric | Original PhyloVAE (ggnn) | Transformer-PhyloVAE |
|---|---|---|
| Initial lower bound (mean iters 1–25) | -16.4760 | -20.5466 |
| Final lower bound (mean iters 26–50) | -6.3502 | -6.8708 |
| Marginal likelihood, model (K=1000, 3 reps) | -5.6353 ± 0.0196 | -5.8842 ± 0.0397 |
| Marginal likelihood, EMA (K=1000, 3 reps) | -5.6212 ± 0.0286 | -5.8802 ± 0.0261 |
| Single-pass K=1000, model / EMA (iter 50 log) | -5.6915 / -5.6651 | -5.7733 / -5.9677 |
| Training time (50 iters, CPU) | ~4.9 s | ~7.6 s |
| Encoder params / total params | 111,304 / 1,220,920 | 218,220 / 1,327,836 |
| Warnings / errors / NaNs | none | none |

Cross-check: the ggnn initial value -16.476 reproduces the teammate's reported
-16.48, confirming the baseline re-run is faithful.

## 9. Interpretation (important)

This is a **50-iteration smoke test**, not the paper's 200,000-iteration
protocol. It confirms the Transformer encoder is a correct drop-in: the pipeline
runs end-to-end, shapes match at every stage, the IWAE loss is untouched, and
both encoders converge to a similar ballpark from the same initialization.

Do **not** read the ~0.25-nat gap at iter 50 as "the GGNN is better." At 50
iterations both models are far from converged; the Transformer has more
parameters and a different loss surface, so it may simply need more steps or a
tuned learning rate. Any real claim requires the full training budget (and ideally
a GPU), plus KL-to-ground-truth on DS1–DS8 as in the paper.

## 10. Limitations / deviations from the thesis

- **Monitoring cadence** (`test_freq`, `lb_freq`) was set for a 50-iter run so
  it logs useful numbers. This changes nothing about the model, data, or loss.
- **Reduced MLL repetitions** (3 vs the test script's 50) purely to fit CPU time.
  Single-pass K=1000 estimates agree with the averaged ones.
- The thesis mentions ARTreeFormer's fixed-point node embeddings; these are not
  used here by design (controlled experiment keeps original node features).
- "Positionally-aware" is realized as (a) the already-structural input node
  features plus (b) a learnable adjacency attention bias. The exact bias form is
  an implementation choice, flagged as such.
