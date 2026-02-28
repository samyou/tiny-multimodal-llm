from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Split text and JSONL datasets into train/validation files"
    )
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--shuffle",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Shuffle before split (default: true)",
    )
    return parser.parse_args()


def split_count(n: int, val_ratio: float) -> int:
    if n <= 1:
        return 0

    val_n = int(round(n * val_ratio))
    val_n = max(1, val_n)
    val_n = min(n - 1, val_n)
    return val_n


def read_nonempty_lines(path: Path) -> list[str]:
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    return [line for line in lines if line]


def write_lines(path: Path, lines: list[str]) -> None:
    if not lines:
        path.write_text("", encoding="utf-8")
        return
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def split_items(
    items: list[str], val_ratio: float, seed: int, shuffle: bool
) -> tuple[list[str], list[str]]:
    n = len(items)
    if n == 0:
        return [], []

    idx = list(range(n))
    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(idx)

    val_n = split_count(n, val_ratio)
    val_idx = set(idx[:val_n])

    train = [items[i] for i in range(n) if i not in val_idx]
    val = [items[i] for i in range(n) if i in val_idx]
    return train, val


def split_text(data_dir: Path, val_ratio: float, seed: int, shuffle: bool) -> None:
    src = data_dir / "text.txt"
    if not src.exists():
        print(f"Skip text split (missing file): {src}")
        return

    lines = read_nonempty_lines(src)
    train, val = split_items(lines, val_ratio=val_ratio, seed=seed, shuffle=shuffle)

    train_path = data_dir / "text_train.txt"
    val_path = data_dir / "text_val.txt"
    write_lines(train_path, train)
    write_lines(val_path, val)

    print(
        f"Text split -> train: {train_path} ({len(train)} lines), val: {val_path} ({len(val)} lines)"
    )


def split_jsonl(data_dir: Path, val_ratio: float, seed: int, shuffle: bool) -> None:
    src = data_dir / "mm.jsonl"
    if not src.exists():
        print(f"Skip JSONL split (missing file): {src}")
        return

    rows = read_nonempty_lines(src)

    valid_rows: list[str] = []
    for row in rows:
        json.loads(row)
        valid_rows.append(row)

    train, val = split_items(
        valid_rows, val_ratio=val_ratio, seed=seed, shuffle=shuffle
    )

    train_path = data_dir / "mm_train.jsonl"
    val_path = data_dir / "mm_val.jsonl"
    write_lines(train_path, train)
    write_lines(val_path, val)

    print(
        f"JSONL split -> train: {train_path} ({len(train)} rows), val: {val_path} ({len(val)} rows)"
    )


def main() -> None:
    args = parse_args()
    if not (0.0 < args.val_ratio < 1.0):
        raise ValueError("--val-ratio must be between 0 and 1")

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    split_text(data_dir, val_ratio=args.val_ratio, seed=args.seed, shuffle=args.shuffle)
    split_jsonl(
        data_dir, val_ratio=args.val_ratio, seed=args.seed, shuffle=args.shuffle
    )


if __name__ == "__main__":
    main()
