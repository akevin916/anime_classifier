# Anime Character Classifier (CV)

This project provides a practical baseline for anime character classification under domain shift.

## Why this pipeline

It directly targets three common issues:

1. Domain shift (official frames vs fan-art styles):
- Use diverse data sources and stronger augmentation.
- Use pretrained backbone and regularization (mixup + label smoothing).

2. Background overfitting:
- Use random resized crop and color augmentation to reduce dependence on fixed backgrounds.
- Recommend optional character/face crop before training.

3. Duplicate and imbalance data:
- Perceptual-hash deduplication to remove near-identical frames.
- Weighted sampler during training to reduce class imbalance bias.

## Project structure

- `configs/train_config.yaml`: training hyperparameters
- `configs/danbooru_tags.yaml`: Danbooru tags map
- `configs/pixiv_tags.yaml`: Pixiv query map
- `scripts/fetch_pixiv.py`: data fetching from Pixiv API
- `scripts/fetch_danbooru.py`: data fetching from Danbooru API
- `scripts/prepare_dataset.py`: validation, deduplication, split
- `scripts/train.py`: model training
- `scripts/predict.py`: single-image inference

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Pixiv Token Setup (Auto)

You can generate and store `PIXIV_REFRESH_TOKEN` automatically using `gppt`:

```bash
python scripts/get_pixiv_token.py --mode interactive
```

This command writes token into project-root `.env`.

If you need non-browser mode:

```bash
python scripts/get_pixiv_token.py --mode headless --username your_pixiv_id --password your_password
```

After that, `scripts/fetch_pixiv.py` will read `.env` automatically.

## Step 1: Collect data

### Option A (recommended): Pixiv by tag/query

Prepare your query map in YAML.

Example (`configs/pixiv_tags.yaml`):

```yaml
ganyu: "甘雨 原神"
hatsune_miku: "初音ミク"
marin_kitagawa: "喜多川海夢"
```

Set your refresh token (recommended: project root `.env` file):

Then create/edit `.env` and fill your token:

```text
PIXIV_REFRESH_TOKEN=your_refresh_token_here
```

Alternative (Windows CMD):

```bash
set PIXIV_REFRESH_TOKEN=your_refresh_token_here
```

Run fetch:

```bash
python scripts/fetch_pixiv.py --config configs/pixiv_tags.yaml --output data/raw --max-per-character 800 --search-target partial_match_for_tags --sort date_desc --min-bookmarks 50
```

### Option B: Danbooru tags

Prepare your tag map in YAML.

Quick start file: `configs/danbooru_tags.yaml`

Example (`configs/danbooru_tags.yaml`):

```yaml
naruto_uzumaki: "uzumaki_naruto rating:g"
saber: "saber_(fate) rating:g"
rem_(re_zero): "rem_(re_zero) rating:g"
```

Run fetch:

```bash
python scripts/fetch_danbooru.py --config configs/danbooru_tags.yaml --output data/raw --max-per-character 800
```

If Pixiv has login issues, run:

```bash
python scripts/fetch_danbooru.py --config configs/danbooru_tags.yaml --output data/raw --max-per-character 300
```

You can also manually add images into:

```text
data/raw/
  character_a/
  character_b/
```

## Step 2: Prepare dataset

```bash
python scripts/prepare_dataset.py --input data/raw --output data/processed --clear-output --hamming-threshold 4 --val-ratio 0.2
```

Output:

```text
data/processed/
  train/<class_name>/*.jpg
  val/<class_name>/*.jpg
```

## Step 3: Train

Edit `configs/train_config.yaml` if needed, then:

```bash
python scripts/train.py --config configs/train_config.yaml
```

Best checkpoint is saved to:

```text
outputs/checkpoints/best_model.pt
```

## Step 4: Predict

```bash
python scripts/predict.py --image path/to/image.jpg --checkpoint outputs/checkpoints/best_model.pt
```

## Practical recommendations

1. Start with 10-30 characters and 300-1000 images per class.
2. Keep class counts within 1:3 ratio when possible.
3. Remove NSFW/noisy labels in tag queries.
4. Add a crop stage (face/character detector) if backgrounds are complex.
5. For stronger performance, add TTA and k-fold validation.

## Notes on Pixiv

Pixiv data collection requires authenticated workflow (refresh token) and should respect usage/license terms.
This repository includes an authenticated Pixiv fetch script (`scripts/fetch_pixiv.py`).
