from __future__ import annotations

import argparse
import json
from pathlib import Path

import sentencepiece as spm

from config import SPECIAL_TOKENS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a small BPE tokenizer")
    parser.add_argument("--out-dir", type=str, default="tokenizer")
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--text-files", type=str, nargs="*", default=[])
    parser.add_argument("--jsonl-files", type=str, nargs="*", default=[])
    parser.add_argument("--character-coverage", type=float, default=1.0)
    return parser.parse_args()


def iter_jsonl_text(path: str):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            sample = json.loads(line)
            for key in ("prompt", "answer", "caption", "text", "question"):
                value = sample.get(key)
                if isinstance(value, str) and value.strip():
                    yield value.strip()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    corpus_path = out_dir / "corpus.txt"
    written = 0

    with corpus_path.open("w", encoding="utf-8") as corpus:
        for text_file in args.text_files:
            with open(text_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    corpus.write(line + "\n")
                    written += 1

        for jsonl_file in args.jsonl_files:
            for text in iter_jsonl_text(jsonl_file):
                corpus.write(text + "\n")
                written += 1

        corpus.write("Describe this image.\n")
        corpus.write("What is happening in this image?\n")
        corpus.write("Give a short caption for this image.\n")
        written += 3

    if written == 0:
        raise ValueError(
            "Tokenizer corpus is empty. Provide --text-files and/or --jsonl-files."
        )

    user_symbols = ",".join(
        [
            SPECIAL_TOKENS["img"],
            SPECIAL_TOKENS["img_patch"],
            SPECIAL_TOKENS["img_end"],
            SPECIAL_TOKENS["user"],
            SPECIAL_TOKENS["assistant"],
        ]
    )

    model_prefix = out_dir / "tokenizer"
    spm.SentencePieceTrainer.train(
        input=str(corpus_path),
        model_prefix=str(model_prefix),
        model_type="bpe",
        vocab_size=args.vocab_size,
        character_coverage=args.character_coverage,
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3,
        user_defined_symbols=user_symbols,
        hard_vocab_limit=False,
    )

    print(f"Tokenizer model: {model_prefix}.model")
    print(f"Tokenizer vocab: {model_prefix}.vocab")


if __name__ == "__main__":
    main()
