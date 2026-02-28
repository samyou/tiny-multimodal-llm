from dataclasses import dataclass


@dataclass
class ModelConfig:
    vocab_size: int = 4096
    d_model: int = 256
    n_heads: int = 4
    n_layers: int = 6
    mlp_ratio: int = 4
    dropout: float = 0.1
    max_seq_len: int = 256
    image_size: int = 128
    patch_size: int = 16


@dataclass
class TrainConfig:
    batch_size: int = 8
    grad_accum_steps: int = 4
    total_steps: int = 3000
    lr: float = 3e-4
    min_lr: float = 3e-5
    warmup_steps: int = 200
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    num_workers: int = 0
    seed: int = 42
    log_every: int = 20
    save_every: int = 500


SPECIAL_TOKENS = {
    "img": "<img>",
    "img_patch": "<img_patch>",
    "img_end": "<img_end>",
    "user": "<user>",
    "assistant": "<assistant>",
}
