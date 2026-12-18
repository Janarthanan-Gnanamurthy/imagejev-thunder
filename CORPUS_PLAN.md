# Corpus Engineering Plan — `imagejev-thunder`

Target: train a 4B visual decision model (`Qwen/Qwen3-VL-4B-Instruct` + frozen vision tower + language-tower LoRA) on Google Colab (L4 GPU) that outperforms `visual-jev-4b-raw` and closes the gap to `H2O-Lightning-4B` (66.2 capability on ImageJevBench v0.3), while preserving GQA val >= 0.89 and SNLI-VE >= 0.78.

> **corpus_v3 (2026-12-18):** `build_drive_slice.py --preset v3` builds `corpus_v3` on top of this
> corpus. It adds claims, GQA replay, counting and three task families, an 8k calib split with
> per-shape floors, a cross-source photo screen, and v2's lockbox kept verbatim. This document
> describes v2; the v3 additions and the two v2 parsing bugs they exposed are in
> [LIGHTNING_PLAN.md](LIGHTNING_PLAN.md), Phase C.

---

## 1. Autopsy of the Original `build_drive_slice.py`

Before rewriting, here are the concrete bugs and structural weaknesses found in the original script (verified against `V-JEV/code/vdm/training/`):

1. **Broken `image_path` contract**: Wrote relative paths (`images/scienceqa/...`), whereas `vdm/training/dataset.py` calls `Image.open(it["image_path"])` directly without joining a root directory.
2. **Broken `ahmed-masry/ChartQA` image decoding**: That repo stores `image` as a raw base64 string, which crashes `Image.open(image)`. Switching to `HuggingFaceM4/ChartQA` (28,299 rows) provides native Parquet `PIL.Image` objects.
3. **Transparent PNG alpha corruption**: Calling `image.convert("RGB")` directly on RGBA/LA/palette charts and diagrams composites transparent backgrounds onto black `(0, 0, 0)`, turning dark text/lines into unreadable black-on-black squares. Images with alpha must be composited onto white `(255, 255, 255)` first.
4. **Severe candidate-set leakage in `score_options()`**:
   - Constructed symmetric offsets `gold + (-10, -5, -2, -1, 0, +1, +2, +5, +10)` — so **gold was always the exact median** of the option set. A 4B LM learns to sort and pick the median without looking at the chart.
   - Produced negative distractors for non-negative quantities (`gold = 0` -> `-10, -5, -2, -1`).
   - **Shuffled** `score` options, contradicting `prompts.py` (`"Choose one level on the ordered scale below."`), which requires a monotonic ascending scale.
5. **Broken image-level split isolation & duplicate image writes**: Used `image_id = f"chartqa-{i:06d}"` per question row instead of hashing image content, saving duplicate copies of shared images and breaking `parent_image_id` isolation across `train` / `calib` / `lockbox`.
6. **Google Drive FUSE I/O bottleneck**: Writing 100k+ loose `.jpg` files onto `/content/drive/MyDrive` triggers severe Drive FUSE metadata throttling during build and starves the L4 GPU during training.
7. **No resume/checkpointing**: A single Colab disconnect wiped the entire output file (`open(out, "w")`).
8. **Tiny, lopsided domain & `qtype` coverage**: Only ~21k rows (ScienceQA + numeric ChartQA), missing documents, receipts, tables, infographics, UI/web screenshots, counting, spatial verification, safety/moderation, ordinal quality/bucket scales, GQA/SNLI-VE replay, and `meta.use_case` annotations needed by `vdm/training/quality/curriculum.py`.
9. **No sealed `calib` or `lockbox` splits and no contamination audit**: Nothing held out for temperature calibration (Phase 3, `ECE <= 0.05`) or local pre-submission gating (Phase 2).

---

## 2. Alignment with `vdm` Training & Lightning Curriculum

`vdm/training/quality/curriculum.py` samples batches by `(qtype, meta.use_case)` using the published H2O-Lightning stage targets:

- **Question types (`Q_FINAL`)**: `choice` (46%, includes `claim`), `noul` (34%), `score` (20%).
- **Use cases (`USE_FINAL`)**: `rules` (36%), `support` (16%), `maths` (15%), `everyday` (15%), `safety` (9%), `games` (6%), `coding` (3%), `finance` (1%).
- **Modality note**: `vdm/training/dataset.py`'s `Collator` always calls `Image.open(it["image_path"])`. Every row must have a real image (`meta.modality = "image"`); `curriculum.py` automatically falls back to the multimodal pool for its first two stages while still honoring `use_case` and `qtype` shares.
- **Hard ship-rule exclusions (`ship_rules.json`)**: `textvqa`, `tallyqa`, `jevbench`, `imagejevbench` are **strictly blocked** in both the source registry and the post-build audit gate.
- **Audit metadata requirements (`audit.py`)**: Every row must carry valid `meta.license`, `meta.label_source = "dataset_gold"`, `meta.split`, `meta.role`, `2 <= len(candidates) <= 16` (`K == 2` for `noul`), `0 <= label < K`, and non-empty `instruction`.

---

## 3. Target Corpus Composition (~180k–210k Rows, Full Profile)

All sources are public, un-gated, Parquet-backed Hugging Face datasets verified to stream cleanly on `datasets>=3.0` (no legacy loading scripts):

| # | Source Key | HF Dataset (Subset) | Domain | `use_case` | `qtype`(s) | Full Target |
|---|---|---|---|---|---|---:|
| 1 | `scienceqa` | `derek-thomas/ScienceQA` | STEM diagrams, maps | `rules`, `maths`, `everyday` | `choice`, `noul` | ~6,000 |
| 2 | `ai2d` | `HuggingFaceM4/the_cauldron` (`ai2d`) | Science diagrams (native MC) | `rules` | `choice` | ~2,400 |
| 3 | `chartqa` | `HuggingFaceM4/ChartQA` | Charts (numeric, categorical, yes/no) | `maths`, `finance` | `score`, `choice`, `noul` | ~24,000 |
| 4 | `figureqa` | `HuggingFaceM4/the_cauldron` (`figureqa`) | Chart property verification (real negatives) | `maths`, `rules` | `noul` | ~18,000 |
| 5 | `dvqa` | `HuggingFaceM4/the_cauldron` (`dvqa`) | Bar chart reading & counting | `maths` | `choice`, `score` | ~10,000 |
| 6 | `docvqa` | `HuggingFaceM4/DocumentVQA` | Scanned documents, forms, invoices | `support`, `rules`, `finance` | `choice`, `score`, `noul` | ~22,000 |
| 7 | `infographic_vqa` | `HuggingFaceM4/the_cauldron` (`infographic_vqa`) | Dense visual infographics | `support`, `maths` | `choice`, `score` | ~7,000 |
| 8 | `cord_v2` | `naver-clova-ix/cord-v2` | Receipts (totals, tax, item prices, counts) | `finance` | `choice`, `score`, `noul` | ~4,500 |
| 9 | `tat_qa` | `HuggingFaceM4/the_cauldron` (`tat_qa`) | Financial tables & numerical QA | `finance` | `score`, `choice` | ~6,000 |
| 10 | `finqa` | `HuggingFaceM4/the_cauldron` (`finqa`) | Financial statements & numeric logic | `finance`, `maths` | `score`, `noul` | ~5,000 |
| 11 | `rico_screenqa` | `bevaya/RICO-ScreenQA` | Mobile app UI screenshots | `support`, `coding` | `choice`, `noul`, `score` | ~18,000 |
| 12 | `visualmrc` | `HuggingFaceM4/the_cauldron` (`visualmrc`) | Web page screenshots (yes/no verification) | `support`, `coding` | `noul` | ~4,000 |
| 13 | `aokvqa` | `HuggingFaceM4/A-OKVQA` | Commonsense photo MC (native 4-way) | `everyday` | `choice` | ~15,000 |
| 14 | `visual7w` | `HuggingFaceM4/the_cauldron` (`visual7w`) | Visual grounding MC (native 4-way) | `everyday` | `choice` | ~15,000 |
| 15 | `iconqa` | `HuggingFaceM4/the_cauldron` (`iconqa`) | Icons, counting, visual patterns | `games`, `maths` | `choice`, `noul`, `score` | ~12,000 |
| 16 | `vsr` | `HuggingFaceM4/the_cauldron` (`vsr`) | Spatial relation verification (real negatives) | `rules`, `everyday` | `noul` | ~6,500 |
| 17 | `hateful_memes` | `HuggingFaceM4/the_cauldron` (`hateful_memes`) | Multimodal moderation / safety | `safety` | `noul` | ~8,000 |
| 18 | `clevr` | `HuggingFaceM4/the_cauldron` (`clevr`) | Compositional counting, spatial, yes/no | `games`, `maths`, `rules` | `choice`, `score`, `noul` | ~15,000 |
| 19 | `vqav2` | `HuggingFaceM4/the_cauldron` (`vqav2`) | Real-photo counting & balanced yes/no | `everyday`, `maths` | `noul`, `choice`, `score` | ~18,000 |
| 20 | `legibility_score` | Derived from train-only clean images | 5-level ordinal visual clarity / legibility | `support`, `rules` | `score` | ~5,000 |
| 21 | `replay` (optional) | Existing local/Drive GQA + SNLI-VE JSONLs | Regression anchor (GQA >= 0.89, SNLI-VE >= 0.78) | `everyday`, `rules` | `choice`, `claim` | ~15,000 |

**Built-in build profiles**:
- `--profile smoke`: ~100 rows per source (~2k total) — runs in ~2 minutes to verify end-to-end pipeline.
- `--profile medium`: ~80k rows (~2 GB on Drive, ~30–45 min on Colab CPU).
- `--profile full`: ~195k rows (~4.5 GB on Drive, ~1.5–2 hours on Colab CPU, fully resumable per source).

---

## 4. Anti-Leakage Distractor & Question Engineering

To prevent the 4B LM from exploiting text-only shortcuts:

### A. `score` (Ordered Scale) — Three Distinct Rubrics
1. **Ordered numeric scales** (ChartQA, TAT-QA, FinQA, DVQA, DocVQA, CORD-v2):
   - Choose scale width `K ∈ {4, 5, 6, 7, 8}` and pick the gold answer's rank `r ∈ [0, K-1]` **uniformly at random** (verified in `manifest.json` so gold is never biased to the median).
   - Step size scales cleanly with `|gold|` (e.g., 1/2/5/10/25/50/100 or 0.5/1/2/5 for decimals) and preserves units (`%`, `$`).
   - Non-negativity is enforced whenever `gold >= 0` (shifts the window upward if `gold - r * step < 0`, adjusting `r` accordingly while tracking global rank uniformity).
   - Candidates are **always kept in strictly ascending order** (never shuffled).
2. **Ordered interval/bucket scales** (counts, prices, percentages):
   - e.g., counts: `["0", "1 to 2", "3 to 5", "6 to 10", "11 or more"]`; prices/amounts: dynamic clean currency bands; percentages: `["0% to 20%", "21% to 40%", "41% to 60%", "61% to 80%", "81% to 100%"]`.
3. **5-point ordinal visual clarity / legibility scale** (`legibility_score`):
   - Strictly derived from `train`-split-only clean images (never touching `calib`/`lockbox` images) via deterministic physical degradations (5 levels: crisp -> mild blur/compression -> moderate -> heavy -> unreadable), teaching genuine Likert-style `1`–`5` ordinal calibration.

### B. `choice` — Hard, Same-Shape Distractors
1. **Native human distractors** used untouched where available (`scienceqa`, `ai2d`, `aokvqa`, `visual7w`, `iconqa` MC).
2. **Template + shape-grouped distractor pools** for extractive QA (`docvqa`, `infographic_vqa`, `rico_screenqa`, `chartqa` categorical, `dvqa`, `tat_qa`, `vqav2`):
   - Every answer is classified by shape (`year`, `date`, `currency`, `percent`, `integer`, `float`, `short_text`) and grouped by normalized leading question tokens (4 -> 3 -> 2 words).
   - Distractors are drawn strictly from the same `(template, shape)` pool (falling back to same `shape` within the same source only for well-typed entities, never mixing dates with names or numbers with sentences).
   - Near-duplicate / compatible strings (case, punctuation, singular/plural, numeric equivalence, substring overlap) are filtered out.
   - Questions without enough clean distractors are dropped rather than padded with weak global distractors.
3. **In-document hard distractors** (`cord_v2` receipts):
   - Distractors for a receipt's total, tax, or item price are mined from *other numbers on the same receipt* first, then nearby plausible values.
4. **Counting without TallyQA** (`clevr`, `vqav2`, `iconqa`):
   - Nearby integer distractors (`±1, ±2, ±3, ...`) with randomized gold rank (for `choice`, shuffled; for `score`, sorted ascending).

### C. `noul` (Yes/No) — Real Visual Negatives & 50/50 Balance
- Real negative pairs from `vsr`, `hateful_memes`, `figureqa`, `chartqa`, `clevr`, `vqav2`, `scienceqa`, `visualmrc`, plus **in-document hard-negative verification** on `cord_v2` and `docvqa` (testing a true extracted field vs. a wrong value from the same receipt/document or same-template pool).
- Each source caps class skew (target 50/50 `Yes`/`No` balance).
- Option order is randomized per item (`["Yes", "No"]` vs `["No", "Yes"]`) so the model cannot cheat via letter position bias (`A` vs `B`), while `balance.py` still tracks exact `"Yes"`/`"No"` gold shares.

---

## 5. Image-Isolated Splits (`train` / `calib` / `lockbox`) & Contamination Gate

1. **Content-hashed `parent_image_id`**: Every image is normalized (EXIF transpose -> alpha composited on white -> resized so max side <= 1024px -> RGB JPEG q=88) and keyed by `f"{source}_{sha1(jpeg_bytes)[:16]}"`. Shared images across multiple questions automatically deduplicate on disk and share one `parent_image_id`.
2. **Deterministic image-level splitting**: Hash `parent_image_id` into buckets:
   - `train`: 94.0%
   - `calib`: 2.5% (capped & stratified to ~3,000 rows for Phase 3 temperature scaling)
   - `lockbox`: 3.5% (capped & stratified to ~4,000 rows for Phase 2 local pre-submission eval)
   - `legibility_score` and `replay` are restricted strictly to `train`.
3. **Built-in audit & contamination check**:
   - Rejects any blocked source (`textvqa`, `tallyqa`, `jevbench`, `imagejevbench`).
   - Exact deduplication within `train`.
   - Image-key + exact + 13-gram/5-gram near-duplicate screening of `train` against `calib`, `lockbox`, and any optional external eval JSONLs (`--eval-jsonl`).
   - Writes `manifests/corpus_manifest.json` (full breakdown by split/source/qtype/use_case/K/score-rank distribution) and `manifests/audit_report.json`.

---

## 6. Google Drive + Colab Storage & Training Workflow

### On Google Drive (`MyDrive/imagejev-thunder/corpus_v2/`)
```text
corpus_v2/
  sources/
    <source_name>/
      rows.jsonl          # portable relative image paths (source/img_hash.jpg)
      images_000.tar      # uncompressed tar shards (~3,000-4,000 JPEGs, ~200MB each)
      done.json           # completion marker for automatic resume
  manifests/
    train.jsonl           # merged, audited, deduped training split
    calib.jsonl           # image-isolated calibration split
    lockbox.jsonl         # image-isolated local benchmark lockbox
    corpus_manifest.json  # full distribution & quality diagnostics
    audit_report.json     # audit + contamination gate output
```

### Step 1 — Build Corpus on Colab (CPU Runtime, No GPU Units Burned!)
- Run `build_drive_slice.ipynb` on a free **CPU** Colab runtime.
- Each source writes locally to `/content/tmp_build/<source>` and packs `.tar` shards before copying to Google Drive.
- If Colab disconnects, simply re-run the cell: finished sources with `done.json` are skipped automatically.

### Step 2 — Fast Local Staging on Colab L4 Before Training
- At the start of the GPU training session, run:
  ```bash
  python corpus/stage_from_drive.py \
    --drive /content/drive/MyDrive/imagejev-thunder/corpus_v2 \
    --local /content/corpus_local
  ```
- Sequentially reads `.tar` shards from Drive and extracts in parallel onto Colab's local NVMe SSD (`/content/corpus_local/images/`) in ~45 seconds, rewriting `image_path` / `parent_image_path` to local SSD paths.
- Then launch `vdm.training.train` with `--routine lightning --variant a2 --train_items /content/corpus_local/train.jsonl --lockbox /content/corpus_local/lockbox.jsonl --eval_items /content/corpus_local/calib.jsonl ...`.
- **Result**: Full L4 GPU utilization (~4–6x faster than reading loose JPEGs over Drive FUSE), clean Drive storage (~4.5 GB across ~30 tar files instead of 100,000+ loose JPEGs), and zero path errors.

### Step 3 — Recommended Colab L4 Training Settings (Phase 2 & Phase 3)
- **Init**: Start from `Qwen/Qwen3-VL-4B-Instruct` with LoRA `r=16, alpha=32` (or `r=32, alpha=64` for 200k corpus capacity; fits easily on L4 24GB with `--grad_ckpt`).
- **Resolution**: `--max_pixels 401408` (~632×632, ~400 visual tokens — big win on DocVQA, receipts, charts, and screenshots compared to the old 448×448 default; use `--batch_size 4 --accum 2` if VRAM approaches 20GB).
- **Budget**: `6,000`–`10,000` optimizer steps (~48k–80k seen examples across the 5 Lightning curriculum stages, ~5–8 hours on L4 with `--save_every 500` to Drive).
- **Calibration (Phase 3)**: Score `/content/corpus_local/calib.jsonl`, fit per-`qtype` temperatures via `vdm.training.quality.calibrate`, verify `ECE <= 0.05` and argmax preservation on `lockbox.jsonl`, verify GQA >= 0.89 & SNLI-VE >= 0.78, then push LoRA + calibrator to Hugging Face and submit to ImageJevBench!
