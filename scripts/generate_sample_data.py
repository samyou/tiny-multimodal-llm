from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw


PROMPTS = [
    "Describe this image.",
    "What is in this image?",
    "Give a short caption for this image.",
    "What shapes and colors do you see?",
]


COLORS = [
    ("red", (220, 60, 60)),
    ("blue", (50, 110, 220)),
    ("green", (60, 180, 100)),
    ("yellow", (240, 210, 70)),
    ("orange", (235, 145, 60)),
    ("pink", (230, 120, 180)),
    ("black", (40, 40, 40)),
    ("white", (240, 240, 240)),
]


BACKGROUNDS = [
    ("light gray", (225, 225, 225)),
    ("soft blue", (200, 220, 245)),
    ("pale green", (205, 235, 215)),
    ("warm beige", (235, 225, 205)),
]


SHAPES = ["circle", "square", "triangle"]


def draw_shape(
    draw: ImageDraw.ImageDraw,
    shape: str,
    center: tuple[int, int],
    size: int,
    color: tuple[int, int, int],
) -> None:
    cx, cy = center
    half = size // 2
    left, top, right, bottom = cx - half, cy - half, cx + half, cy + half

    if shape == "circle":
        draw.ellipse((left, top, right, bottom), fill=color)
    elif shape == "square":
        draw.rectangle((left, top, right, bottom), fill=color)
    elif shape == "triangle":
        points = [(cx, top), (left, bottom), (right, bottom)]
        draw.polygon(points, fill=color)
    else:
        raise ValueError(f"Unknown shape: {shape}")


def make_text_warmup_lines() -> list[str]:
    subjects = [
        "A tiny robot",
        "The small cat",
        "A quiet child",
        "An old painter",
        "A friendly dog",
        "The silver drone",
        "A young teacher",
        "The curious fox",
    ]
    verbs = [
        "walks through",
        "looks at",
        "learns from",
        "draws",
        "builds",
        "finds",
        "describes",
        "carries",
    ]
    objects = [
        "a bright garden",
        "a quiet street",
        "a small library",
        "a wooden bridge",
        "a clean workshop",
        "a glass window",
        "a blue backpack",
        "a paper map",
    ]

    lines: list[str] = []
    for subject in subjects:
        for idx, verb in enumerate(verbs):
            obj = objects[(idx + len(subject)) % len(objects)]
            lines.append(f"{subject} {verb} {obj}.")

    lines.extend(
        [
            "Describe the scene in one short sentence.",
            "Write a clear caption for the image.",
            "Answer the question using simple words.",
            "Focus on color, shape, and position.",
            "Use one sentence and end with a period.",
        ]
    )
    return lines


def build_caption(
    color_a: str,
    shape_a: str,
    color_b: str,
    shape_b: str,
    background: str,
    relation: str,
) -> str:
    if relation == "left":
        return (
            f"A {color_a} {shape_a} is on the left and a {color_b} {shape_b} "
            f"is on the right over a {background} background."
        )
    if relation == "top":
        return (
            f"A {color_a} {shape_a} is above a {color_b} {shape_b} "
            f"on a {background} background."
        )
    return f"A {color_a} {shape_a} and a {color_b} {shape_b} appear on a {background} background."


def generate_samples(
    out_dir: Path, image_size: int, num_samples: int, seed: int
) -> None:
    random.seed(seed)

    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    text_path = out_dir / "text.txt"
    jsonl_path = out_dir / "mm.jsonl"

    text_lines = make_text_warmup_lines()
    text_path.write_text("\n".join(text_lines) + "\n", encoding="utf-8")

    rows = []
    for idx in range(num_samples):
        background_name, background_rgb = BACKGROUNDS[idx % len(BACKGROUNDS)]
        color_a_name, color_a_rgb = COLORS[(idx * 3) % len(COLORS)]
        color_b_name, color_b_rgb = COLORS[(idx * 5 + 1) % len(COLORS)]
        shape_a = SHAPES[idx % len(SHAPES)]
        shape_b = SHAPES[(idx + 1) % len(SHAPES)]

        relation_mode = ["left", "top", "none"][idx % 3]

        image = Image.new("RGB", (image_size, image_size), color=background_rgb)
        draw = ImageDraw.Draw(image)

        size = image_size // 4

        if relation_mode == "left":
            center_a = (image_size // 3, image_size // 2)
            center_b = (2 * image_size // 3, image_size // 2)
        elif relation_mode == "top":
            center_a = (image_size // 2, image_size // 3)
            center_b = (image_size // 2, 2 * image_size // 3)
        else:
            center_a = (image_size // 3, image_size // 3)
            center_b = (2 * image_size // 3, 2 * image_size // 3)

        draw_shape(draw, shape_a, center_a, size, color_a_rgb)
        draw_shape(draw, shape_b, center_b, size, color_b_rgb)

        image_name = f"{idx + 1:04d}.jpg"
        image.save(images_dir / image_name, quality=95)

        caption = build_caption(
            color_a=color_a_name,
            shape_a=shape_a,
            color_b=color_b_name,
            shape_b=shape_b,
            background=background_name,
            relation=relation_mode,
        )

        row = {
            "image": f"images/{image_name}",
            "prompt": PROMPTS[idx % len(PROMPTS)],
            "caption": caption,
        }
        rows.append(row)

    with jsonl_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    print(f"Wrote text warmup file: {text_path}")
    print(f"Wrote multimodal jsonl: {jsonl_path}")
    print(f"Wrote images: {images_dir} ({num_samples} files)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate tiny synthetic training data"
    )
    parser.add_argument("--out-dir", type=str, default="data")
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--num-samples", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    generate_samples(
        out_dir=out_dir,
        image_size=args.image_size,
        num_samples=args.num_samples,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
