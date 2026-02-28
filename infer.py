from __future__ import annotations

import argparse

import torch

from config import ModelConfig
from data import Tokenizer, load_image_tensor
from model import TinyMultiModalLM


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run inference with tiny multimodal LM"
    )
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--tokenizer", type=str, required=True)
    parser.add_argument("--prompt", type=str, required=True)
    parser.add_argument("--image", type=str, default=None)
    parser.add_argument(
        "--device", type=str, default="auto", choices=["auto", "mps", "cuda", "cpu"]
    )
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    return parser.parse_args()


def pick_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(device_arg)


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


def main() -> None:
    args = parse_args()
    device = pick_device(args.device)

    tokenizer = Tokenizer(args.tokenizer)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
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

    prompt_ids = tokenizer.encode(args.prompt)
    text_prefix = (
        [tokenizer.bos_id, tokenizer.user_id] + prompt_ids + [tokenizer.assistant_id]
    )

    images = None
    if args.image:
        image_prefix = (
            [tokenizer.img_id]
            + [tokenizer.img_patch_id] * model.num_image_patches
            + [tokenizer.img_end_id]
        )
        input_ids = image_prefix + text_prefix
        image_tensor = load_image_tensor(args.image, model_config.image_size)
        images = image_tensor.unsqueeze(0).to(device)
    else:
        input_ids = text_prefix

    input_tensor = torch.tensor([input_ids], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_tensor, dtype=torch.bool, device=device)

    generated = model.generate(
        input_ids=input_tensor,
        attention_mask=attention_mask,
        images=images,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        eos_id=tokenizer.eos_id,
    )

    generated_ids = generated[0].tolist()
    response = extract_response(tokenizer, generated_ids)

    print(response)


if __name__ == "__main__":
    main()
