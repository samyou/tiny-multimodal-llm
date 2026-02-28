from __future__ import annotations

import argparse
import math
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import ModelConfig, TrainConfig
from data import CausalCollator, TextDataset, Tokenizer, VisionLanguageDataset
from model import TinyMultiModalLM


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a tiny multimodal language model"
    )
    parser.add_argument("--stage", choices=["text", "vl"], required=True)
    parser.add_argument("--tokenizer", type=str, required=True)
    parser.add_argument(
        "--train-data",
        type=str,
        required=True,
        help="Text file for text stage, JSONL for vl stage",
    )
    parser.add_argument(
        "--image-root",
        type=str,
        default=None,
        help="Optional root for image paths in JSONL",
    )
    parser.add_argument("--out-dir", type=str, default="checkpoints")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument(
        "--device", type=str, default="auto", choices=["auto", "mps", "cuda", "cpu"]
    )

    parser.add_argument("--batch-size", type=int, default=TrainConfig.batch_size)
    parser.add_argument("--grad-accum", type=int, default=TrainConfig.grad_accum_steps)
    parser.add_argument("--steps", type=int, default=TrainConfig.total_steps)
    parser.add_argument("--lr", type=float, default=TrainConfig.lr)
    parser.add_argument("--min-lr", type=float, default=TrainConfig.min_lr)
    parser.add_argument("--warmup-steps", type=int, default=TrainConfig.warmup_steps)
    parser.add_argument("--weight-decay", type=float, default=TrainConfig.weight_decay)
    parser.add_argument(
        "--max-grad-norm", type=float, default=TrainConfig.max_grad_norm
    )
    parser.add_argument("--log-every", type=int, default=TrainConfig.log_every)
    parser.add_argument("--save-every", type=int, default=TrainConfig.save_every)
    parser.add_argument("--seed", type=int, default=TrainConfig.seed)
    parser.add_argument("--num-workers", type=int, default=TrainConfig.num_workers)

    parser.add_argument("--d-model", type=int, default=ModelConfig.d_model)
    parser.add_argument("--n-heads", type=int, default=ModelConfig.n_heads)
    parser.add_argument("--n-layers", type=int, default=ModelConfig.n_layers)
    parser.add_argument("--dropout", type=float, default=ModelConfig.dropout)
    parser.add_argument("--max-seq-len", type=int, default=ModelConfig.max_seq_len)
    parser.add_argument("--image-size", type=int, default=ModelConfig.image_size)
    parser.add_argument("--patch-size", type=int, default=ModelConfig.patch_size)

    return parser.parse_args()


def pick_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(device_arg)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_dataset(
    stage: str,
    train_data: str,
    tokenizer: Tokenizer,
    model_config: ModelConfig,
    image_root: str | None,
):
    if stage == "text":
        return TextDataset(
            text_path=train_data,
            tokenizer=tokenizer,
            max_seq_len=model_config.max_seq_len,
        )

    return VisionLanguageDataset(
        jsonl_path=train_data,
        tokenizer=tokenizer,
        image_size=model_config.image_size,
        max_seq_len=model_config.max_seq_len,
        num_image_patches=(model_config.image_size // model_config.patch_size) ** 2,
        image_root=image_root,
    )


def get_lr(
    step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr: float
) -> float:
    if step <= warmup_steps:
        return max_lr * step / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + cosine * (max_lr - min_lr)


def cycle(loader: DataLoader):
    while True:
        for batch in loader:
            yield batch


def save_checkpoint(
    path: Path,
    model: TinyMultiModalLM,
    optimizer: torch.optim.Optimizer,
    step: int,
    model_config: ModelConfig,
    args: argparse.Namespace,
) -> None:
    payload = {
        "step": step,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "model_config": asdict(model_config),
        "train_args": vars(args),
    }
    torch.save(payload, path)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = pick_device(args.device)
    if device.type == "mps":
        torch.set_float32_matmul_precision("high")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = Tokenizer(args.tokenizer)

    model_config = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        dropout=args.dropout,
        max_seq_len=args.max_seq_len,
        image_size=args.image_size,
        patch_size=args.patch_size,
    )

    model = TinyMultiModalLM(model_config, img_patch_id=tokenizer.img_patch_id).to(
        device
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    start_step = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        start_step = int(checkpoint.get("step", 0))
        print(f"Resumed from step {start_step}: {args.resume}")

    dataset = build_dataset(
        stage=args.stage,
        train_data=args.train_data,
        tokenizer=tokenizer,
        model_config=model_config,
        image_root=args.image_root,
    )

    collator = CausalCollator(pad_id=tokenizer.pad_id)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collator,
        pin_memory=(device.type == "cuda"),
    )
    data_iter = cycle(loader)

    progress = tqdm(
        range(start_step + 1, args.steps + 1), initial=start_step, total=args.steps
    )

    for step in progress:
        model.train()
        optimizer.zero_grad(set_to_none=True)

        running_loss = 0.0
        for _ in range(args.grad_accum):
            batch = next(data_iter)

            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            images = batch["images"]
            if images is not None:
                images = images.to(device)

            output = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                images=images,
            )

            if output.loss is None:
                raise RuntimeError("Loss is None during training")

            loss = output.loss / args.grad_accum
            loss.backward()
            running_loss += float(output.loss.item())

        lr = get_lr(step, args.steps, args.warmup_steps, args.lr, args.min_lr)
        for group in optimizer.param_groups:
            group["lr"] = lr

        clip_grad_norm_(model.parameters(), args.max_grad_norm)
        optimizer.step()

        if step % args.log_every == 0:
            avg_loss = running_loss / args.grad_accum
            progress.set_postfix(
                loss=f"{avg_loss:.4f}", lr=f"{lr:.2e}", device=device.type
            )

        if step % args.save_every == 0 or step == args.steps:
            step_path = out_dir / f"step_{step}.pt"
            latest_path = out_dir / "latest.pt"
            save_checkpoint(step_path, model, optimizer, step, model_config, args)
            save_checkpoint(latest_path, model, optimizer, step, model_config, args)

    print(f"Training complete. Latest checkpoint: {out_dir / 'latest.pt'}")


if __name__ == "__main__":
    main()
