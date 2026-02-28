from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import sentencepiece as spm
import torch
from PIL import Image
from torch.utils.data import Dataset

from config import SPECIAL_TOKENS


DEFAULT_PROMPTS = [
    "Describe this image.",
    "What is happening in this image?",
    "Give a short caption for this image.",
]


class Tokenizer:
    def __init__(self, model_path: str):
        self.sp = spm.SentencePieceProcessor(model_file=model_path)
        self.pad_id = self.sp.pad_id()
        self.unk_id = self.sp.unk_id()
        self.bos_id = self.sp.bos_id()
        self.eos_id = self.sp.eos_id()

        self.img_id = self.piece_to_id(SPECIAL_TOKENS["img"])
        self.img_patch_id = self.piece_to_id(SPECIAL_TOKENS["img_patch"])
        self.img_end_id = self.piece_to_id(SPECIAL_TOKENS["img_end"])
        self.user_id = self.piece_to_id(SPECIAL_TOKENS["user"])
        self.assistant_id = self.piece_to_id(SPECIAL_TOKENS["assistant"])

        self.special_ids = {
            self.pad_id,
            self.unk_id,
            self.bos_id,
            self.eos_id,
            self.img_id,
            self.img_patch_id,
            self.img_end_id,
            self.user_id,
            self.assistant_id,
        }

    @property
    def vocab_size(self) -> int:
        return self.sp.vocab_size()

    def piece_to_id(self, piece: str) -> int:
        token_id = self.sp.piece_to_id(piece)
        if token_id < 0:
            raise ValueError(f"Missing token in tokenizer model: {piece}")
        return token_id

    def encode(self, text: str) -> list[int]:
        return list(self.sp.encode(text, out_type=int))

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        if skip_special:
            ids = [token_id for token_id in ids if token_id not in self.special_ids]
        if not ids:
            return ""
        return self.sp.decode(ids)


def load_image_tensor(image_path: str | Path, image_size: int) -> torch.Tensor:
    image = Image.open(image_path).convert("RGB")
    image = image.resize((image_size, image_size), Image.Resampling.BICUBIC)
    array = np.asarray(image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1)
    return tensor


class TextDataset(Dataset):
    def __init__(self, text_path: str, tokenizer: Tokenizer, max_seq_len: int):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        path = Path(text_path)
        self.lines = [
            line.strip()
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not self.lines:
            raise ValueError(f"No non-empty lines in text dataset: {text_path}")

    def __len__(self) -> int:
        return len(self.lines)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        line = self.lines[idx]
        text_ids = self.tokenizer.encode(line)

        available = self.max_seq_len - 2
        text_ids = text_ids[:available]

        input_ids = [self.tokenizer.bos_id] + text_ids + [self.tokenizer.eos_id]
        labels = input_ids.copy()
        return {
            "input_ids": input_ids,
            "labels": labels,
            "image": None,
        }


class VisionLanguageDataset(Dataset):
    def __init__(
        self,
        jsonl_path: str,
        tokenizer: Tokenizer,
        image_size: int,
        max_seq_len: int,
        num_image_patches: int,
        image_root: str | None = None,
    ):
        self.tokenizer = tokenizer
        self.image_size = image_size
        self.max_seq_len = max_seq_len
        self.num_image_patches = num_image_patches
        self.image_root = Path(image_root) if image_root else None

        self.samples: list[dict[str, Any]] = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                sample = json.loads(line)
                if "image" not in sample:
                    raise ValueError("Every JSONL row must contain an 'image' field")
                if not any(k in sample for k in ("answer", "caption", "text")):
                    raise ValueError(
                        "Every JSONL row must contain one of: answer, caption, text"
                    )
                self.samples.append(sample)

        if not self.samples:
            raise ValueError(f"No samples found in {jsonl_path}")

    def __len__(self) -> int:
        return len(self.samples)

    def _resolve_image_path(self, image_name: str) -> Path:
        image_path = Path(image_name)
        if self.image_root and not image_path.is_absolute():
            image_path = self.image_root / image_path
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
        return image_path

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sample = self.samples[idx]
        image_path = self._resolve_image_path(sample["image"])
        answer = sample.get("answer") or sample.get("caption") or sample.get("text")
        prompt = sample.get("prompt") or DEFAULT_PROMPTS[idx % len(DEFAULT_PROMPTS)]

        image_tensor = load_image_tensor(image_path, self.image_size)

        prompt_ids = self.tokenizer.encode(prompt)
        answer_ids = self.tokenizer.encode(answer)

        image_prefix = (
            [self.tokenizer.img_id]
            + [self.tokenizer.img_patch_id] * self.num_image_patches
            + [self.tokenizer.img_end_id]
        )
        text_prefix = (
            [self.tokenizer.bos_id, self.tokenizer.user_id]
            + prompt_ids
            + [self.tokenizer.assistant_id]
        )

        max_answer_len = self.max_seq_len - len(image_prefix) - len(text_prefix) - 1
        if max_answer_len < 1:
            max_prompt_len = max(1, self.max_seq_len - len(image_prefix) - 6)
            prompt_ids = prompt_ids[:max_prompt_len]
            text_prefix = (
                [self.tokenizer.bos_id, self.tokenizer.user_id]
                + prompt_ids
                + [self.tokenizer.assistant_id]
            )
            max_answer_len = max(
                1, self.max_seq_len - len(image_prefix) - len(text_prefix) - 1
            )

        answer_ids = answer_ids[:max_answer_len]

        input_ids = image_prefix + text_prefix + answer_ids + [self.tokenizer.eos_id]
        labels = (
            [-100] * (len(image_prefix) + len(text_prefix))
            + answer_ids
            + [self.tokenizer.eos_id]
        )

        return {
            "input_ids": input_ids,
            "labels": labels,
            "image": image_tensor,
        }


class CausalCollator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, torch.Tensor | None]:
        max_len = max(len(sample["input_ids"]) for sample in batch)

        input_ids: list[list[int]] = []
        labels: list[list[int]] = []
        attention_mask: list[list[int]] = []

        has_image = batch[0]["image"] is not None
        images = [] if has_image else None

        for sample in batch:
            seq = sample["input_ids"]
            lab = sample["labels"]
            pad_len = max_len - len(seq)

            input_ids.append(seq + [self.pad_id] * pad_len)
            labels.append(lab + [-100] * pad_len)
            attention_mask.append([1] * len(seq) + [0] * pad_len)

            if has_image:
                images.append(sample["image"])

        output: dict[str, torch.Tensor | None] = {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.bool),
            "images": None,
        }

        if has_image and images is not None:
            output["images"] = torch.stack(images, dim=0)

        return output
