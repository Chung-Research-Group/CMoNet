"""CMoNet: fuses the charged crystal graph, the electrostatic grid (variable-length set of valid patch tokens) and the cell volume."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .graph_encoder import GraphEncoder
from .grid_encoder import SmallGridEncoder


def pool_by_crystal(atom_tokens: torch.Tensor, crystal_atom_idx: torch.Tensor, batch_size: int) -> torch.Tensor:
    """Mean-pool atom features per crystal."""
    d = atom_tokens.shape[-1]
    pooled = atom_tokens.new_zeros(batch_size, d)
    counts = atom_tokens.new_zeros(batch_size, 1)
    pooled.index_add_(0, crystal_atom_idx, atom_tokens)
    counts.index_add_(0, crystal_atom_idx, atom_tokens.new_ones(atom_tokens.size(0), 1))
    return pooled / counts.clamp_min(1.0)


def masked_mean(tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean over valid tokens; a structure with no valid token gets the zero vector."""
    m = mask.unsqueeze(-1).to(tokens.dtype)
    return (tokens * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)


def patch_aux_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Smooth-L1 on accessible patches only: mean over channels and valid patches of each
    structure, then mean over structures that have >= 1 valid patch (large structures do not dominate).
    With every patch valid and equal T this equals the original F.smooth_l1_loss(pred, target) (mean)."""
    per = F.smooth_l1_loss(pred, target, reduction='none').mean(dim=-1)          # (B, T)
    m = mask.to(per.dtype)
    cnt = m.sum(dim=1)
    has = cnt > 0
    if not bool(has.any()):
        return per.sum() * 0.0
    per_struct = (per * m).sum(dim=1)[has] / cnt[has]
    return per_struct.mean()


class ClassificationHead(nn.Module):
    def __init__(self, embed_dim: int, n_classes: int = 2, dropout: float = 0.1):
        """Two-layer MLP from the fused vector to the outputs."""
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, n_classes),
        )

    def forward(self, x):
        """Outputs of the head."""
        return self.net(x)


class GraphElectrostaticModel(nn.Module):
    """CMoNet with gate / gcca / none (mean) grid pooling."""
    def __init__(self, config):
        """Graph encoder, grid encoder, volume projection, pooling of the grid tokens and the head, as set in config."""
        super().__init__()
        self.config = config
        self.use_graph = bool(getattr(config, 'use_graph', True))
        self.use_grid = bool(config.use_grid)
        self.use_volume = bool(getattr(config, 'use_volume', True))
        if not (self.use_graph or self.use_grid):
            raise ValueError('use_graph and use_grid cannot both be False')
        self.fusion_type = config.fusion_type

        if self.use_graph:
            self.graph_encoder = GraphEncoder(
                atom_init_fea_len=config.atom_init_fea_len,
                atom_fea_len=config.atom_fea_len,
                nbr_fea_len=config.nbr_fea_len,
                n_conv=config.n_conv,
                graph_hidden_dim=config.graph_hidden_dim,
                use_charge_embedding=config.use_charge_embedding,
                charge_embed_dim=config.charge_embed_dim,
            )
        else:
            self.graph_encoder = None

        if self.use_grid:
            self.grid_encoder = SmallGridEncoder(
                in_channels=config.in_channels,
                embed_dim=config.grid_hidden_dim,
                patch_size=config.patch_size,
                dropout=config.dropout,
            )
            if (not self.use_graph) or self.fusion_type == 'none':
                self.graph_gate = None
                self.grid_attn = None
                self.query_proj = None
            elif self.fusion_type == 'gate':
                self.graph_gate = nn.Sequential(nn.Linear(config.graph_hidden_dim, config.grid_hidden_dim), nn.Sigmoid())
                self.grid_attn = None
                self.query_proj = None
            elif self.fusion_type == 'gcca':
                self.graph_gate = None
                self.grid_attn = nn.MultiheadAttention(
                    embed_dim=config.grid_hidden_dim,
                    num_heads=config.n_attn_heads,
                    batch_first=True,
                    dropout=config.dropout,
                )
                self.query_proj = nn.Linear(config.graph_hidden_dim, config.grid_hidden_dim)
            else:
                raise ValueError(
                    f"Unknown fusion_type={self.fusion_type}; "
                    "expected 'gate', 'gcca' or 'none'")
            self.patch_recon_head = nn.Linear(config.grid_hidden_dim, config.in_channels)
        else:
            self.grid_encoder = None
            self.graph_gate = None
            self.grid_attn = None
            self.query_proj = None
            self.patch_recon_head = None

        fusion_in = 0
        if self.use_graph:
            fusion_in += config.graph_hidden_dim
        if self.use_grid:
            fusion_in += config.grid_hidden_dim
        if self.use_volume:
            fusion_in += config.graph_hidden_dim

        self.volume_proj = nn.Sequential(
            nn.Linear(1, config.graph_hidden_dim),
            nn.LayerNorm(config.graph_hidden_dim),
            nn.GELU(),
        ) if self.use_volume else None
        self.fusion = nn.Sequential(
            nn.Linear(fusion_in, config.fusion_hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.fusion_hidden_dim, config.embed_dim),
        )
        self.final_norm = nn.LayerNorm(config.embed_dim)
        self.classifier = ClassificationHead(config.embed_dim, config.n_classes, config.dropout)

    def _fuse_grid(self, graph_summary, grid_tokens, token_mask):
        """token_mask (B, T) bool, True = valid token. Structures without valid tokens -> zero summary."""
        has = token_mask.any(dim=1)
        if (not self.use_graph) or self.fusion_type == 'none':
            return grid_tokens, masked_mean(grid_tokens, token_mask), None
        if self.fusion_type == 'gate':
            gate = self.graph_gate(graph_summary).unsqueeze(1)
            conditioned_grid_tokens = grid_tokens * gate
            grid_summary = masked_mean(conditioned_grid_tokens, token_mask)
            attn_weights = None
        else:
            query = self.query_proj(graph_summary).unsqueeze(1)
            # key_padding_mask: True = ignore. A row with every key masked would give NaN (softmax of all -inf),
            # so for those structures key 0 is left open and the output is replaced by the zero vector.
            kpm = ~token_mask
            if not bool(has.all()):
                kpm = kpm.clone()
                kpm[~has, 0] = False
            grid_summary, attn_weights = self.grid_attn(
                query=query,
                key=grid_tokens,
                value=grid_tokens,
                key_padding_mask=kpm,
                need_weights=True,
                average_attn_weights=True,
            )
            conditioned_grid_tokens = grid_tokens
            grid_summary = grid_summary.squeeze(1)
            grid_summary = torch.where(has.unsqueeze(-1), grid_summary, torch.zeros_like(grid_summary))
        return conditioned_grid_tokens, grid_summary, attn_weights

    def encode(self, atom_fea, charges, nbr_fea, nbr_fea_idx, crystal_atom_idx, grid, volume, token_mask=None):
        """Return the fused latent vector and intermediate outputs.
        grid: (B, T, C, p, p, p) valid-patch sets padded to the batch maximum, or packed valid patches
              (N, C, p, p, p) with token_mask (B, T) (None if use_grid is False)."""
        batch_size = int(crystal_atom_idx.max().item()) + 1 if crystal_atom_idx.numel() \
            else grid.shape[0]
        out = {}
        parts = []

        if self.use_graph:
            atom_tokens = self.graph_encoder(atom_fea, charges, nbr_fea, nbr_fea_idx)
            graph_summary = pool_by_crystal(atom_tokens, crystal_atom_idx, batch_size)
            out['atom_tokens'] = atom_tokens
            out['graph_summary'] = graph_summary
            parts.append(graph_summary)
        else:
            graph_summary = None

        if self.use_grid:
            if grid.dim() == 5:
                # packed: grid = valid patches of the batch (N, C, p, p, p) in (structure, token) order;
                # token_mask (B, Tmax) tells where they go. Padded slots stay 0 and are masked downstream.
                if token_mask is None:
                    raise ValueError('packed grids need token_mask')
                valid = self.grid_encoder.forward_packed(grid)
                grid_tokens = valid.new_zeros(*token_mask.shape, valid.shape[-1])
                grid_tokens[token_mask] = valid
            else:
                if token_mask is None:
                    token_mask = torch.ones(grid.shape[:2], dtype=torch.bool, device=grid.device)
                grid_tokens = self.grid_encoder(grid)
            conditioned_grid_tokens, grid_summary, attn_weights = self._fuse_grid(
                graph_summary, grid_tokens, token_mask)
            out.update({'grid_tokens': grid_tokens,
                        'conditioned_grid_tokens': conditioned_grid_tokens,
                        'grid_summary': grid_summary})
            if attn_weights is not None:
                out['attn_weights'] = attn_weights
            parts.append(grid_summary)

        if self.use_volume:
            volume_summary = self.volume_proj(torch.log10(volume.clamp_min(1.0)))
            out['volume_summary'] = volume_summary
            parts.append(volume_summary)

        fused = torch.cat(parts, dim=-1)
        latent = self.final_norm(self.fusion(fused))
        out['latent'] = latent
        return out

    def forward(self, atom_fea, charges, nbr_fea, nbr_fea_idx, crystal_atom_idx, grid, volume, token_mask=None,
                return_aux=False, return_attention=False):
        """Predicted target (and, on request, auxiliary outputs and attention weights) of a batch."""
        encoded = self.encode(atom_fea, charges, nbr_fea, nbr_fea_idx, crystal_atom_idx, grid, volume, token_mask)
        logits = self.classifier(encoded['latent'])
        if not return_aux and not return_attention:
            return logits
        aux = {'logits': logits}
        if self.use_grid:
            aux['patch_recon_pred'] = self.patch_recon_head(encoded['grid_tokens'])
        if return_attention:
            aux['latent'] = encoded['latent']
            aux['atom_tokens'] = encoded['atom_tokens']
            aux['graph_summary'] = encoded['graph_summary']
            if 'attn_weights' in encoded:
                aux['attn_weights'] = encoded['attn_weights']
        return aux
