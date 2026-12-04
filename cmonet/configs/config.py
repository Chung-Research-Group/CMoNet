"""Default MEFNet (CMoNet) hyperparameters, ablation switches and data paths.
Data paths are relative to the package root; the job scripts pass them explicitly."""
from dataclasses import dataclass, fields


@dataclass
class Config:
    """All model, training and data settings."""
    embed_dim: int = 256
    graph_hidden_dim: int = 128
    grid_hidden_dim: int = 256
    fusion_hidden_dim: int = 128
    dropout: float = 0.20

    atom_init_fea_len: int = 92
    atom_fea_len: int = 128
    nbr_fea_len: int = 41
    n_conv: int = 3
    use_charge_embedding: bool = True
    charge_embed_dim: int = 16
    use_graph: bool = True
    use_volume: bool = True

    use_grid: bool = True
    in_channels: int = 4          # phi, Ex, Ey, Ez
    grid_size: int = 30           # legacy only (not used by the fixed-spacing grids)
    patch_size: int = 5
    # revision (R03/R09/R54): fixed 0.5 A grids with accessibility mask
    grid_format: str = "fixed05"  # fixed05: <grid_dir>/<id>.npz (grid raw, accessible) | legacy_npy: old 30^3 z-scored .npy
    norm_stats_file: str = ""     # per-split json (train accessible points); required for fixed05

    fusion_type: str = "gate"     # gate | gcca | none (mean)
    n_attn_heads: int = 8

    n_classes: int = 2

    lr: float = 4.26e-5
    weight_decay: float = 2.09e-1
    max_epochs: int = 300
    batch_size: int = 32
    patience: int = 30
    grad_clip: float = 1.0
    random_seed: int = 42
    use_amp: bool = False

    cls_weight: float = 1.0
    patch_aux_weight: float = 0.20

    n_strong: int = 559
    n_weak: int = 1530

    graph_dir: str = "data/graphs"
    grid_dir: str = "../grids_fixed05"
    label_file: str = "data/dataset/labels_KH_Label_binary.csv"
    split_file: str = "data/splits/group/split_fold0.json"
    group_file: str = "data/splits/split_assignment_new.csv"
    checkpoint_dir: str = "checkpoints"
    result_dir: str = "results/mefnet"
    num_workers: int = 2
    pin_memory: bool = True

    persistent_workers: bool = False
    prefetch_factor: int = 2

    @property
    def class_weights(self):
        """Inverse-frequency class weights for the loss."""
        total = self.n_strong + self.n_weak
        return [total / (2 * self.n_weak), total / (2 * self.n_strong)]


def normalize_fusion_type(v):
    """Configs saved before the renaming use the former name of GCCA (graph-conditioned cross-attention)."""
    return "gcca" if v == "gcsa" else v  # compatibility line (CHANGES_code_cleanup.md)


def _release_paths(d):
    """[release] input paths stored in config.json are relative to the repository folder (CMONET_ROOT): make them absolute."""
    import os
    from pathlib import Path
    root = Path(os.environ.get('CMONET_ROOT') or next(p for p in Path(os.path.realpath(__file__)).parents if (p / '.cmonet_root').exists()))
    return {k: (str(root / v) if isinstance(v, str) and v and (k.endswith('_dir') or k.endswith('_file')) and not os.path.isabs(v)
                and k not in ('checkpoint_dir',) else v) for k, v in d.items()}


def config_from_dict(d):
    """Config from a saved config.json; keys of removed options are ignored."""
    names = {f.name for f in fields(Config)}
    d = _release_paths(d)
    c = Config(**{k: v for k, v in d.items() if k in names})
    c.fusion_type = normalize_fusion_type(c.fusion_type)
    return c
