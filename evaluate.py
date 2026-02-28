from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from config import ModelConfig
from data import (
    CausalCollator,
    TextDataset,
    Tokenizer,
    VisionLanguageDataset,
    load_image_tensor,
)
from model import TinyMultiModalLM


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate tiny multimodal model")
    parser.add_argument("--stage", choices=["text", "vl"], required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--tokenizer", type=str, required=True)
    parser.add_argument("--eval-data", type=str, required=True)
    parser.add_argument("--image-root", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument(
        "--device", type=str, default="auto", choices=["auto", "mps", "cuda", "cpu"]
    )

    parser.add_argument("--gen-samples", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=0)
    return parser.parse_args()


def pick_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(device_arg)


def load_model_and_tokenizer(
    checkpoint_path: str,
    tokenizer_path: str,
    device: torch.device,
) -> tuple[TinyMultiModalLM, Tokenizer]:
    tokenizer = Tokenizer(tokenizer_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")

    saved_cfg = checkpoint.get("model_config", {})
    model_config = (
        ModelConfig(**saved_cfg)
        if saved_cfg
        else ModelConfig(vocab_size=tokenizer.vocab_size)
    )
    model_config.vocab_size = tokenizer.vocab_size

    model = TinyMultiModalLM(model_config, img_patch_id=tokenizer.img_patch_id).to(
        device
    )
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, tokenizer


def build_dataset(
    stage: str,
    eval_data: str,
    tokenizer: Tokenizer,
    model: TinyMultiModalLM,
    image_root: str | None,
):
    if stage == "text":
        return TextDataset(
            text_path=eval_data,
            tokenizer=tokenizer,
            max_seq_len=model.config.max_seq_len,
        )

    return VisionLanguageDataset(
        jsonl_path=eval_data,
        tokenizer=tokenizer,
        image_size=model.config.image_size,
        max_seq_len=model.config.max_seq_len,
        num_image_patches=model.num_image_patches,
        image_root=image_root,
    )


@torch.no_grad()
def evaluate_teacher_forced(
    model: TinyMultiModalLM,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    total_nll = 0.0
    total_target_tokens = 0
    total_correct = 0

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        images = batch["images"]
        if images is not None:
            images = images.to(device)

        output = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=None,
            images=images,
        )

        shift_logits = output.logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()

        nll = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
            reduction="sum",
        )
        total_nll += float(nll.item())

        valid_mask = shift_labels.ne(-100)
        preds = shift_logits.argmax(dim=-1)
        total_correct += int(
            preds.eq(shift_labels).logical_and(valid_mask).sum().item()
        )
        total_target_tokens += int(valid_mask.sum().item())

    if total_target_tokens == 0:
        return {
            "avg_nll": float("nan"),
            "perplexity": float("nan"),
            "token_accuracy": float("nan"),
            "target_tokens": 0,
        }

    avg_nll = total_nll / total_target_tokens
    perplexity = math.exp(min(avg_nll, 20.0))
    token_accuracy = total_correct / total_target_tokens

    return {
        "avg_nll": avg_nll,
        "perplexity": perplexity,
        "token_accuracy": token_accuracy,
        "target_tokens": float(total_target_tokens),
    }


def extract_response(tokenizer: Tokenizer, generated_ids: list[int]) -> str:
    if tokenizer.assistant_id not in generated_ids:
        return tokenizer.decode(generated_ids, skip_special=True).strip()

    start = generated_ids.index(tokenizer.assistant_id) + 1
    response_ids: list[int] = []
    for token_id in generated_ids[start:]:
        if token_id == tokenizer.eos_id:
            break
        response_ids.append(token_id)
    return tokenizer.decode(response_ids, skip_special=True).strip()


def normalize_text(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def unigram_f1(pred: str, ref: str) -> float:
    pred_tokens = normalize_text(pred)
    ref_tokens = normalize_text(ref)

    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0

    pred_counts = Counter(pred_tokens)
    ref_counts = Counter(ref_tokens)
    overlap = sum(min(pred_counts[t], ref_counts[t]) for t in pred_counts)

    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def resolve_image_path(image_name: str, image_root: str | None) -> Path:
    path = Path(image_name)
    if image_root and not path.is_absolute():
        path = Path(image_root) / path
    return path


@torch.no_grad()
def evaluate_generation_vl(
    model: TinyMultiModalLM,
    tokenizer: Tokenizer,
    eval_data: str,
    image_root: str | None,
    device: torch.device,
    gen_samples: int,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
) -> dict[str, float]:
    rows = []
    with open(eval_data, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    if gen_samples > 0:
        rows = rows[:gen_samples]

    if not rows:
        return {
            "exact_match": float("nan"),
            "avg_unigram_f1": float("nan"),
            "samples": 0.0,
        }

    exact = 0
    f1_sum = 0.0

    for row in rows:
        prompt = row.get("prompt") or "Describe this image."
        ref = row.get("answer") or row.get("caption") or row.get("text") or ""

        prompt_ids = tokenizer.encode(prompt)
        text_prefix = (
            [tokenizer.bos_id, tokenizer.user_id]
            + prompt_ids
            + [tokenizer.assistant_id]
        )

        image_prefix = (
            [tokenizer.img_id]
            + [tokenizer.img_patch_id] * model.num_image_patches
            + [tokenizer.img_end_id]
        )
        input_ids = image_prefix + text_prefix

        image_path = resolve_image_path(row["image"], image_root)
        image_tensor = (
            load_image_tensor(image_path, model.config.image_size)
            .unsqueeze(0)
            .to(device)
        )

        input_tensor = torch.tensor([input_ids], dtype=torch.long, device=device)
        attention_mask = torch.ones_like(input_tensor, dtype=torch.bool, device=device)

        out_ids = model.generate(
            input_ids=input_tensor,
            attention_mask=attention_mask,
            images=image_tensor,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            eos_id=tokenizer.eos_id,
        )[0].tolist()

        pred = extract_response(tokenizer, out_ids)

        pred_norm = " ".join(normalize_text(pred))
        ref_norm = " ".join(normalize_text(ref))
        if pred_norm == ref_norm:
            exact += 1
        f1_sum += unigram_f1(pred, ref)

    total = len(rows)
    return {
        "exact_match": exact / total,
        "avg_unigram_f1": f1_sum / total,
        "samples": float(total),
    }


def main() -> None:
    args = parse_args()
    device = pick_device(args.device)

    model, tokenizer = load_model_and_tokenizer(
        checkpoint_path=args.checkpoint,
        tokenizer_path=args.tokenizer,
        device=device,
    )

    dataset = build_dataset(
        stage=args.stage,
        eval_data=args.eval_data,
        tokenizer=tokenizer,
        model=model,
        image_root=args.image_root,
    )

    if args.max_samples > 0:
        dataset = Subset(dataset, list(range(min(len(dataset), args.max_samples))))

    collator = CausalCollator(pad_id=tokenizer.pad_id)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collator,
        pin_memory=(device.type == "cuda"),
    )

    tf_metrics = evaluate_teacher_forced(model=model, loader=loader, device=device)

    print("Teacher-forced metrics")
    print(f"  avg_nll:        {tf_metrics['avg_nll']:.4f}")
    print(f"  perplexity:     {tf_metrics['perplexity']:.4f}")
    print(f"  token_accuracy: {100.0 * tf_metrics['token_accuracy']:.2f}%")
    print(f"  target_tokens:  {int(tf_metrics['target_tokens'])}")

    if args.stage == "vl" and args.gen_samples > 0:
        gen_metrics = evaluate_generation_vl(
            model=model,
            tokenizer=tokenizer,
            eval_data=args.eval_data,
            image_root=args.image_root,
            device=device,
            gen_samples=args.gen_samples,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        )
        print("Generation metrics (VL)")
        print(f"  exact_match:    {100.0 * gen_metrics['exact_match']:.2f}%")
        print(f"  avg_unigram_f1: {100.0 * gen_metrics['avg_unigram_f1']:.2f}%")
        print(f"  samples:        {int(gen_metrics['samples'])}")


if __name__ == "__main__":
    main()
