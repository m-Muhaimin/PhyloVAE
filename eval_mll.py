# Quick marginal-likelihood check for a trained checkpoint.
# Usage:  python eval_mll.py <encoder> <key> <reps> [datetime_tag]
#   encoder      : ggnn | transformer
#   key          : model | ema
#   reps         : number of K=1000 passes to average (e.g. 5)
#   datetime_tag : the base.datetime you trained with (default: full-<encoder>)
import sys, time, torch, numpy as np
from omegaconf import OmegaConf
from src.datasets import EmbedData
from src.latent_tree_model import VAETree
from torch.utils.data import DataLoader

enc  = sys.argv[1]
key  = sys.argv[2]
reps = int(sys.argv[3])
tag  = sys.argv[4] if len(sys.argv) > 4 else f'full-{enc}'

cfg = OmegaConf.load('config.yaml')
cfg.encoder.gnn_type = enc
cfg.decoder.num_layers = 4
cfg.base.device = 'cuda' if torch.cuda.is_available() else 'cpu'

folder = (f'results/tde/{cfg.data.dataset}/rep_{cfg.data.rep_id}/'
          f'latent_dim_2_batch_size_10_n_particles_32_{enc}_sum_{tag}')
path = folder + '/final.pt'

taxa = np.load(f'embed_data/{cfg.data.dataset}/repo{cfg.data.rep_id}/taxa.npy')
ds = EmbedData(cfg.data.dataset, repo=cfg.data.rep_id)
dl = DataLoader(ds, batch_size=10)
model = VAETree(taxa, dl, None, cfg=cfg).to(cfg.base.device)
model.load_state_dict(torch.load(path, map_location=cfg.base.device)[key])
model.eval()

t = -time.time()
with torch.no_grad():
    mlls = np.array([model.lower_bound_batch(n_particles=1000) for _ in range(reps)])
t += time.time()
print(f'{enc} [{tag}] {key}: MLL mean={mlls.mean():.4f} std={mlls.std():.4f} (reps={reps}, {t:.1f}s)')
np.save(folder + f'/{key}_mlls.npy', mlls)
