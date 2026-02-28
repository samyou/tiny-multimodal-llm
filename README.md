# tiny-multimodal-llm

A tiny multi model llm. This is a small, readable decoder-only vision-language model that takes text and image input.

Goals:
- minimal code
- easy to read and modify
- train on Apple Silicon (`mps`)

## What this model is

- One autoregressive Transformer for both text and image.
- Image is split into patches and inserted as special `<img_patch>` tokens.
- Same next-token loss used in modern LLM training.

The model is intentionally tiny. It is for learning, not production quality.
If there is an olympic for the worst llm, this is the one.

## Files

- `train_tokenizer.py` - trains a small SentencePiece BPE tokenizer
- `data.py` - tokenizer wrapper, datasets, image loader, collator
- `model.py` - tiny multimodal decoder-only Transformer
- `train.py` - training loop (text stage and vision-language stage)
- `infer.py` - one-shot inference with `--prompt` and optional `--image`
- `evaluate.py` - validation metrics (loss, perplexity, token accuracy, generation)
- `scripts/split_data.py` - train/validation split utility for `text.txt` and `mm.jsonl`

## Install (uv)

```bash
uv sync
```

## Data format

Quick start: generate a tiny synthetic dataset (text + images + JSONL):

```bash
uv run python scripts/generate_sample_data.py --out-dir data --num-samples 24
```

Create train/validation splits:

```bash
uv run python scripts/split_data.py --data-dir data --val-ratio 0.2 --seed 42
```

This creates:
- `data/text_train.txt`, `data/text_val.txt`
- `data/mm_train.jsonl`, `data/mm_val.jsonl`

### 1) Text warmup file (optional but recommended)

Plain text file, one sample per line.

Example `data/text.txt`:

```text
Once upon a time there was a small red robot.
The cat jumped over the box and sat by the window.
```

### 2) Vision-language JSONL

Each line is one JSON object with `image` and one of `answer`, `caption`, or `text`.

Example `data/mm.jsonl`:

```json
{"image":"images/0001.jpg","caption":"A dog runs through grass."}
{"image":"images/0002.jpg","answer":"Two people ride bikes on a road."}
{"image":"images/0003.jpg","prompt":"What do you see?","text":"A child holding a yellow balloon."}
```

If image paths are relative, pass `--image-root` in training.

## 1) Train tokenizer

```bash
uv run python train_tokenizer.py \
  --out-dir tokenizer \
  --vocab-size 4096 \
  --text-files data/text_train.txt \
  --jsonl-files data/mm_train.jsonl
```

Output:
- `tokenizer/tokenizer.model`
- `tokenizer/tokenizer.vocab`

## 2) Stage A: text warmup (optional)

```bash
uv run python train.py \
  --stage text \
  --tokenizer tokenizer/tokenizer.model \
  --train-data data/text_train.txt \
  --out-dir ckpt_text \
  --device auto \
  --steps 1500
```

## 3) Stage B: vision-language tuning

You can start from scratch or resume from text warmup checkpoint.

From scratch:

```bash
uv run python train.py \
  --stage vl \
  --tokenizer tokenizer/tokenizer.model \
  --train-data data/mm_train.jsonl \
  --image-root data \
  --out-dir ckpt_vl \
  --device auto \
  --steps 3000
```

Resume from text warmup:

```bash
uv run python train.py \
  --stage vl \
  --tokenizer tokenizer/tokenizer.model \
  --train-data data/mm_train.jsonl \
  --image-root data \
  --out-dir ckpt_vl \
  --resume ckpt_text/latest.pt \
  --device auto \
  --steps 3000
```

## 4) Inference

Text only:

```bash
uv run python infer.py \
  --checkpoint ckpt_vl/latest.pt \
  --tokenizer tokenizer/tokenizer.model \
  --prompt "Write a short story about a tiny robot."
```

Image + text:

```bash
uv run python infer.py \
  --checkpoint ckpt_vl/latest.pt \
  --tokenizer tokenizer/tokenizer.model \
  --image data/images/0001.jpg \
  --prompt "Describe this image in one sentence."
```

## 5) Evaluation

Evaluate on a held-out validation set with the same format as training data.

Teacher-forced metrics (fast and stable):

```bash
uv run python evaluate.py \
  --stage vl \
  --checkpoint ckpt_vl/latest.pt \
  --tokenizer tokenizer/tokenizer.model \
  --eval-data data/mm_val.jsonl \
  --image-root data
```

Printed metrics:
- average NLL (lower is better)
- perplexity (lower is better)
- token accuracy (higher is better)

Optional generation metrics on a subset:

```bash
uv run python evaluate.py \
  --stage vl \
  --checkpoint ckpt_vl/latest.pt \
  --tokenizer tokenizer/tokenizer.model \
  --eval-data data/mm_val.jsonl \
  --image-root data \
  --gen-samples 5 \
  --temperature 0.0 \
  --top-k 0
```

Additional generation metrics:
- exact match (strict string match after normalization)
- average unigram F1 (more forgiving overlap score)

## Apple Silicon

- `--device auto` picks `mps` when available. Also support cuda and cpu.
- Default config is tuned for M1 16GB (small model, grad accumulation).
- If you hit OOM, reduce `--batch-size` first, then `--max-seq-len`, then `--image-size`.

## Educational limitations

- No FlashAttention/kv-cache optimizations.
- No instruction tuning datasets included.
- Quality depends heavily on your data.
