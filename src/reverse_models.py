import torch
import torch.nn as nn
import math
from torch import Tensor


def uniform(size, value):
    if isinstance(value, Tensor):
        bound = 1. / math.sqrt(size)
        value.data.uniform_(-bound, bound)
        

class GatedGraphConv(nn.Module):
    def __init__(self, out_channels, num_layers=1, bias=True, device='cpu', **kwargs):
        super().__init__()
        self.out_channels = out_channels
        self.num_layers = num_layers
        self.device = device
        self.weight = nn.Parameter(torch.randn(num_layers, self.out_channels, self.out_channels))
        self.rnn = nn.GRUCell(out_channels, out_channels, bias=bias)
        
    def reset_parameters(self):
        uniform(self.out_channels, self.weight)
        self.rnn.reset_parameters()
        
    def forward(self, x, edge_index, *args):
        if x.size(-1) > self.out_channels:
            raise ValueError('The number of input channels is not allowed to '
                             'be larger than the number of output channels')
        
        if x.size(-1) < self.out_channels:
            x = torch.cat((x, x.new_zeros(x.size(0), self.out_channels - x.size(-1), device=self.device)), dim=1)
    
        for i in range(self.num_layers):
            m = torch.matmul(x, self.weight[i])
            
            node_feature_padded = torch.cat((m, torch.zeros(1, self.out_channels, device=self.device)))
            neigh_feature = node_feature_padded[edge_index]
            m = neigh_feature.sum(1)
            
            x = self.rnn(m, x)
        
        return x
    
class GraphPooling(nn.Module):
    def __init__(self, in_channels, out_channels, n_dim=1, bias=True, aggr='mean', **kwargs):
        super().__init__()
        self.in_channels, self.out_channels = in_channels, out_channels
        self.aggr = aggr
        
        self.net = nn.Sequential(nn.Linear(self.in_channels, self.out_channels, bias=bias),
                                 nn.ELU(),
                                 nn.Linear(self.out_channels, self.out_channels, bias=bias),
                                 nn.ELU(),)
        
        self.readout = nn.Sequential(nn.Linear(self.out_channels, self.out_channels, bias=bias),
                                     nn.ELU(),
                                     nn.Linear(self.out_channels, n_dim, bias=bias),)
    
    def forward(self, x):
        output = self.net(x)
        if self.aggr == 'mean':
            output = torch.mean(output, dim=-2, keepdim=True)
        elif self.aggr == 'sum':
            output = torch.sum(output, dim=-2, keepdim=True)
        elif self.aggr == 'max':
            output = torch.max(output, dim=-2, keepdim=True)
        else:
            raise NotImplementedError
        
        return self.readout(output) 
        
        

class GNNModel(nn.Module):         
    def __init__(self, ntips, n_dim, hidden_dim=100, num_layers=1, gnn_type='gcn', aggr='sum', project=False, bias=True, device='cpu', **kwargs):
        super().__init__()
        self.ntips = ntips
        self.device=device
        
        if gnn_type == 'ggnn':
            self.gnn = GatedGraphConv(hidden_dim, num_layers=num_layers, bias=bias, device=device).to(device=device)
        else:
            raise NotImplementedError
                   
        self.pooling_net = GraphPooling(hidden_dim, hidden_dim, n_dim=n_dim, bias=bias, aggr=aggr, device=device).to(device=device)
        
    def mp_forward(self, node_features, edge_index):
        batch_size, nnodes = edge_index.shape[0], edge_index.shape[1]
        compact_node_features = node_features.view(-1, node_features.shape[-1])
        compact_edge_index = torch.where(edge_index>-1, edge_index + torch.arange(0, batch_size, device=self.device)[:,None,None]*nnodes, -1)
        compact_edge_index = compact_edge_index.view(-1, compact_edge_index.shape[-1])

        compact_node_features = self.gnn(compact_node_features, compact_edge_index)
        node_features = compact_node_features.view(batch_size, nnodes, compact_node_features.shape[-1])
        out = self.pooling_net(node_features).squeeze(1)

        return out


# =============================================================================
# Transformer inference encoder (thesis Gap 1 / Limitation 1).
#
# This is an ADDITIVE, drop-in replacement for GNNModel. It exposes the SAME
# `mp_forward(node_features, edge_index) -> [B, n_dim]` signature and reuses the
# ORIGINAL PhyloVAE `GraphPooling` for the graph-level readout, so every
# downstream component (mean/std split, reparameterization, decoder, IWAE) is
# untouched. The GNN classes above are left exactly as they were.
#
# Motivation (from the thesis): the original encoder does L=2 GRU message
# passing, so information propagates at most 2 hops. Self-attention gives every
# node a global receptive field in a single layer. The "global attention
# replaces local GNN message passing" idea follows ARTreeFormer [17]; we do NOT
# adopt its fixed-point node embeddings because the controlled experiment keeps
# PhyloVAE's original Dirichlet-energy node features.
# =============================================================================

class MultiHeadSelfAttention(nn.Module):
    """Standard scaled-dot-product multi-head self-attention with an optional
    additive attention bias of shape [B, n_heads, L, L] (used to inject the
    tree's structural/positional information)."""
    def __init__(self, d_model, n_heads, bias=True):
        super().__init__()
        assert d_model % n_heads == 0, \
            'd_model ({}) must be divisible by n_heads ({})'.format(d_model, n_heads)
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=bias)
        self.k_proj = nn.Linear(d_model, d_model, bias=bias)
        self.v_proj = nn.Linear(d_model, d_model, bias=bias)
        self.out_proj = nn.Linear(d_model, d_model, bias=bias)

    def forward(self, x, attn_bias=None):
        # x: [B, L, d_model]
        B, L, _ = x.shape
        q = self.q_proj(x).view(B, L, self.n_heads, self.d_head).transpose(1, 2)  # [B,H,L,dh]
        k = self.k_proj(x).view(B, L, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(x).view(B, L, self.n_heads, self.d_head).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)     # [B,H,L,L]
        if attn_bias is not None:
            scores = scores + attn_bias                                            # global attention + structural bias
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v)                                                # [B,H,L,dh]
        out = out.transpose(1, 2).contiguous().view(B, L, self.d_model)            # [B,L,d_model]
        return self.out_proj(out)


class TransformerEncoderLayer(nn.Module):
    """Pre-LayerNorm transformer block: MHSA + position-wise feed-forward, each
    wrapped in a residual connection. Pre-LN is used for training stability."""
    def __init__(self, d_model, n_heads, ff_dim, dropout=0.0, bias=True):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, n_heads, bias=bias)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_dim, bias=bias),
            nn.ELU(),
            nn.Linear(ff_dim, d_model, bias=bias),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, attn_bias=None):
        x = x + self.dropout(self.attn(self.norm1(x), attn_bias=attn_bias))
        x = x + self.dropout(self.ff(self.norm2(x)))
        return x


class TransformerModel(nn.Module):
    """Transformer replacement for GNNModel's message passing.

    mp_forward(node_features, edge_index) -> [B, n_dim], identical in/out to
    GNNModel. Positional/structural awareness comes from two sources:
      (1) the input node features, which are PhyloVAE's Dirichlet-energy
          topological embeddings (already encode a node's position in the tree),
      (2) an optional learnable per-head additive attention bias built from the
          tree adjacency (edge_index): adjacent node pairs receive a learned
          bias, while attention stays global everywhere else.
    """
    def __init__(self, ntips, n_dim, hidden_dim=100, num_layers=2, n_heads=4,
                 ff_dim=256, dropout=0.0, struct_bias=True, aggr='sum', bias=True,
                 device='cpu', **kwargs):
        super().__init__()
        self.ntips = ntips
        self.device = device
        self.d_model = hidden_dim
        self.n_heads = n_heads
        self.struct_bias = struct_bias

        # Input projection: node features have dim = ntips (one-hot-derived
        # Dirichlet-energy embedding). Lift to the model width. This mirrors the
        # GNN, which pads ntips -> hidden_dim; here we use a learnable Linear.
        self.input_proj = nn.Linear(ntips, hidden_dim, bias=bias).to(device=device)

        self.layers = nn.ModuleList([
            TransformerEncoderLayer(hidden_dim, n_heads, ff_dim, dropout=dropout, bias=bias).to(device=device)
            for _ in range(num_layers)
        ])

        # Learnable per-head bias applied to adjacent node pairs (structural /
        # positionally-aware attention). Initialized to 0 so training starts
        # from plain global self-attention and learns how much structure to use.
        if struct_bias:
            self.adj_bias = nn.Parameter(torch.zeros(n_heads))

        # Reuse the ORIGINAL PhyloVAE pooling/readout unchanged -> guarantees the
        # output interface ([B, n_dim] = [B, 2*latent_dim]) matches the GNN.
        self.pooling_net = GraphPooling(hidden_dim, hidden_dim, n_dim=n_dim, bias=bias, aggr=aggr, device=device).to(device=device)

    def _build_attn_bias(self, edge_index):
        # edge_index: [B, nnodes, deg] with -1 padding for missing neighbors.
        B, nnodes, deg = edge_index.shape
        adj = torch.zeros(B, nnodes, nnodes, device=self.device)
        valid = edge_index >= 0
        src = torch.arange(nnodes, device=self.device).view(1, nnodes, 1).expand(B, nnodes, deg)
        bidx = torch.arange(B, device=self.device).view(B, 1, 1).expand(B, nnodes, deg)
        tgt = edge_index.clamp(min=0)
        adj[bidx[valid], src[valid], tgt[valid]] = 1.0
        # Symmetrize (parent<->child are both listed, but be safe).
        adj = torch.maximum(adj, adj.transpose(1, 2))
        # [B, n_heads, L, L] additive bias; non-adjacent pairs get 0 (stay global).
        attn_bias = adj.unsqueeze(1) * self.adj_bias.view(1, self.n_heads, 1, 1)
        return attn_bias

    def mp_forward(self, node_features, edge_index):
        # node_features: [B, nnodes, ntips]; edge_index: [B, nnodes, deg]
        x = self.input_proj(node_features)                                   # [B, nnodes, d_model]
        attn_bias = self._build_attn_bias(edge_index) if self.struct_bias else None
        for layer in self.layers:
            x = layer(x, attn_bias=attn_bias)                                # global self-attention
        out = self.pooling_net(x).squeeze(1)                                 # [B, n_dim] (same as GNN)
        return out
