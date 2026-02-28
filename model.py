from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import ModelConfig


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, mlp_ratio: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.dropout1 = nn.Dropout(dropout)

        self.ln2 = nn.LayerNorm(d_model)
        hidden_dim = d_model * mlp_ratio
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, d_model),
        )
        self.dropout2 = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        causal_mask: torch.Tensor,
        key_padding_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        h = self.ln1(x)
        attn_out, _ = self.attn(
            h,
            h,
            h,
            attn_mask=causal_mask,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        x = x + self.dropout1(attn_out)

        h = self.ln2(x)
        x = x + self.dropout2(self.mlp(h))
        return x


@dataclass
class ModelOutput:
    logits: torch.Tensor
    loss: torch.Tensor | None


class TinyMultiModalLM(nn.Module):
    def __init__(self, config: ModelConfig, img_patch_id: int):
        super().__init__()
        self.config = config
        self.img_patch_id = img_patch_id

        if config.image_size % config.patch_size != 0:
            raise ValueError("image_size must be divisible by patch_size")

        self.num_image_patches = (config.image_size // config.patch_size) ** 2

        self.token_embed = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_embed = nn.Embedding(config.max_seq_len, config.d_model)
        self.drop = nn.Dropout(config.dropout)

        self.patch_embed = nn.Conv2d(
            in_channels=3,
            out_channels=config.d_model,
            kernel_size=config.patch_size,
            stride=config.patch_size,
        )

        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=config.d_model,
                    n_heads=config.n_heads,
                    mlp_ratio=config.mlp_ratio,
                    dropout=config.dropout,
                )
                for _ in range(config.n_layers)
            ]
        )

        self.ln_f = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.token_embed.weight

    def _encode_image_patches(self, images: torch.Tensor) -> torch.Tensor:
        patches = self.patch_embed(images)
        patches = patches.flatten(2).transpose(1, 2)
        return patches

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        images: torch.Tensor | None = None,
    ) -> ModelOutput:
        batch_size, seq_len = input_ids.shape
        if seq_len > self.config.max_seq_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds max_seq_len {self.config.max_seq_len}"
            )

        x = self.token_embed(input_ids)

        if images is not None:
            patch_embeddings = self._encode_image_patches(images)
            patch_mask = input_ids.eq(self.img_patch_id)

            expected_patch_slots = batch_size * self.num_image_patches
            actual_patch_slots = int(patch_mask.sum().item())
            if actual_patch_slots != expected_patch_slots:
                raise ValueError(
                    "Image patch token count mismatch. "
                    f"Expected {expected_patch_slots}, found {actual_patch_slots}."
                )

            x = x.clone()
            x[patch_mask] = patch_embeddings.reshape(-1, self.config.d_model)

        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        x = self.drop(x + self.pos_embed(positions))

        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, dtype=torch.bool, device=input_ids.device),
            diagonal=1,
        )

        if attention_mask is not None:
            key_padding_mask = ~attention_mask.bool()
        else:
            key_padding_mask = None

        for block in self.blocks:
            x = block(x, causal_mask=causal_mask, key_padding_mask=key_padding_mask)

        logits = self.lm_head(self.ln_f(x))

        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        return ModelOutput(logits=logits, loss=loss)

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
        images: torch.Tensor | None,
        max_new_tokens: int,
        temperature: float,
        top_k: int,
        eos_id: int | None = None,
    ) -> torch.Tensor:
        self.eval()

        cur_ids = input_ids
        cur_mask = (
            attention_mask
            if attention_mask is not None
            else torch.ones_like(input_ids, dtype=torch.bool)
        )

        for _ in range(max_new_tokens):
            if cur_ids.size(1) >= self.config.max_seq_len:
                break

            output = self(
                input_ids=cur_ids,
                attention_mask=cur_mask,
                labels=None,
                images=images,
            )
            next_token_logits = output.logits[:, -1, :]

            if temperature <= 0:
                next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            else:
                next_token_logits = next_token_logits / max(temperature, 1e-5)
                if top_k > 0:
                    k = min(top_k, next_token_logits.size(-1))
                    topk_vals, topk_idx = torch.topk(next_token_logits, k=k, dim=-1)
                    probs = torch.softmax(topk_vals, dim=-1)
                    next_idx = torch.multinomial(probs, num_samples=1)
                    next_token = topk_idx.gather(-1, next_idx)
                else:
                    probs = torch.softmax(next_token_logits, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)

            cur_ids = torch.cat([cur_ids, next_token], dim=1)
            cur_mask = torch.cat(
                [
                    cur_mask,
                    torch.ones(
                        (cur_mask.size(0), 1), dtype=torch.bool, device=cur_mask.device
                    ),
                ],
                dim=1,
            )

            if eos_id is not None and bool(
                torch.all(next_token.squeeze(-1).eq(eos_id))
            ):
                break

        return cur_ids
