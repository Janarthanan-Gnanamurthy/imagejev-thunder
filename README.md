# imagejev-thunder

Follow-on to [visual-jev-4b-raw](https://github.com/Janarthanan-Gnanamurthy/visual-jev-4b-raw). That adapter reproduces Visual Jev on GQA and SNLI-VE. [H2O-Lightning-4B](https://huggingface.co/h2oai/h2o-lightning-4b) and the [ImageJevBench](https://benchmarkheaven.com/image-jev-bench) leaders are the target.

The plan is in [PLAN.md](PLAN.md). Update the status table in this file on every push so the repo is the log.

## Where we are

| Date | What changed | Evidence |
|---|---|---|
| 2026-12-10 | Project opened. Baseline is the seed-0 Visual Jev adapter. | [visual-jev-4b-raw](https://huggingface.co/Janarthanan-Gnanamurthy/visual-jev-4b-raw) |
| 2026-12-10 | ImageJevBench submission sent for that adapter. Results are expected in a few weeks. | Submitted at benchmarkheaven.com. Score not back yet. |
| 2026-12-10 | Slice 1 builder added. It writes ScienceQA and numeric ChartQA onto Google Drive from Colab. | `build_drive_slice.ipynb` |
| 2026-12-10 | Rewrote corpus pipeline for ImageJevBench: 19 Parquet sources + derived legibility scores + tar-sharded Drive storage + image-isolated train/calib/lockbox splits + Colab SSD stager. | [CORPUS_PLAN.md](CORPUS_PLAN.md), `corpus/` |
| 2026-12-10 | Built `corpus_v2` onto Google Drive (175,641 train / 3,000 calib / 4,000 lockbox across all 8 use cases & 3 qtypes, 0 overlap) and added Colab L4 training + calibration pipeline. | `train_thunder.ipynb`, `training/` |
| 2026-12-11 | `thunder_v1` trained (Lightning, 6,000 steps, L4, 7h 38m). Lockbox n=4,000: accuracy 0.888 → 0.923, calibrated ECE 0.081 → 0.018, Brier 0.184 → 0.111. Argmax preserved. Paper-benchmark gates pending. | `runs/thunder_v1/eval_summary.json` on Drive |
| 2026-12-12 | `thunder_v2_a100` trained (A100, 21,956 steps = 1 epoch, LoRA r=32, **no GQA/SNLI-VE replay**). Lockbox 0.9215 (calibrated ECE 0.017), no better than v1. Paper gates fail and are worse than v1: GQA 0.871, SNLI-VE 0.642, TextVQA 0.966, TallyQA 0.402. Not shippable. SNLI-VE ECE stayed 0.285 because the calibrator had no `claim\|k=3` temperature. | `runs/thunder_v2_a100/eval_summary.json`, `paper_gates.json` on Drive |
| 2026-12-13 | Residual calibrator wired. Eval captures the readout residual at layers 10/16/21/26, compressed to 132 features per row, and fits a per-question temperature multiplier that ships only if it beats plain temperatures on held-out calib NLL. Unseen (qtype, K) shapes now fall back to pooled temperatures instead of 1.0. Not yet run on GPU. | `vdm_overlay/vdm/training/quality/calibrate.py`, `training/eval_and_calibrate.py` |
| 2026-12-13 | Re-ran `thunder_v2_a100` eval with the new calibrator. Accuracy unchanged, as expected. Calibrated ECE: GQA 0.024, SNLI-VE 0.196 (was 0.285), TextVQA 0.006, TallyQA 0.020. SNLI-VE stays high because the calib split has no `claim` rows, so it gets the global temperature. | `runs/thunder_v2_a100/paper_gates.json` on Drive |
| 2026-12-18 | Added `--out-tag` to both eval scripts so probe evals (another `--max-pixels`) write to `eval_<tag>/`, `calibrator_<tag>.json` and `eval_summary_<tag>.json`/`paper_gates_<tag>.json` instead of reusing or overwriting the main eval. The scripts now refuse to mix cached rows across `--max-pixels`. Next: eval-only resolution probe on `thunder_v2_a100` at 1,638,400 px on an L4. Note that `corpus_v2` stores images at ≤1024 px on the longest side, so the probe can only see up to about 1M px of real detail. | `training/eval_and_calibrate.py`, `training/eval_paper_gates.py` |
| 2026-12-18 | Added a zero-shot base-model probe to test whether `Qwen/Qwen3.5-4B` (H2O-Lightning-4B's base) starts ahead of `Qwen/Qwen3-VL-4B-Instruct` before any training run on it. It runs each untouched model through its own standard forward with the pipeline's prompts and option-letter readout. That is necessary because Qwen3.5 is a hybrid with 24 of 32 layers on linear attention, so the prefix-sharing paths don't apply. `--parity-file` checks the probe against the pipeline's Qwen3-VL base rows. Not yet run on GPU. | `training/probe_base_model.py` |
| 2026-12-18 | Base probe result (L4, 401,408 px, zero-shot). Lockbox: Qwen3-VL-4B 0.8838 (matches the pipeline's 0.884), Qwen3.5-4B 0.8755. TextVQA K=8: 0.9656 vs 0.9632. Qwen3.5 is better calibrated raw (lockbox ECE 0.021 vs 0.083, NLL 0.31 vs 0.50) and about 40% slower per item. | `runs/base_probe/*/summary.json` on Drive |
| 2026-12-18 | Moved the pipeline to support Qwen3.5-4B (`--model Qwen/Qwen3.5-4B`). The backbone loads by config. Hybrid towers run eval through `run_full_batch` (right-padded full sequences, no prefix sharing), and the prefix-share and left-padded paths refuse them. LoRA also targets the Gated DeltaNet projections (`in_proj_qkv`, `in_proj_z`, `out_proj`). Training is causal only on hybrid towers, because two-way attention cannot reach linear-attention layers. Also fixed DeepStack features on newer transformers for Qwen3-VL. Tested on tiny random Qwen3.5 and Qwen3-VL models (CPU): Qwen3.5 batch = single-question forward to 1e-7, LoRA gradients reach the linear-attention layers, and Qwen3-VL paths are unchanged. Not yet run on GPU. | `vdm_overlay/vdm/models/vdm_model.py`, `vdm_overlay/vdm/training/train.py` |
| 2026-12-18 | Two-way attention on Qwen3.5-4B, as H2O-Lightning-4B trains and reads it ("its full-attention layers see the whole prompt"): `forward_train` passes one mask per layer type, two-way on the 8 full-attention layers and padding-only on the linear-attention layers. `train.py` aborts if two-way leaves the readout unchanged. Option logits are computed in fp32. Both eval scripts take `--read-mode causal|bidirectional`. Phased plan in [LIGHTNING_PLAN.md](LIGHTNING_PLAN.md). Tested on tiny models only. | `vdm_overlay/vdm/models/vdm_model.py`, `vdm_overlay/vdm/training/train.py`, `training/eval_*.py`, `LIGHTNING_PLAN.md` |
| 2026-12-18 | RLCD stage 1 (OpenJev-RLCD v1, arXiv 2609.38850) as `--variant rlcd` / `rlcd_log`: 4 on-policy rationales per question, Brier or log reward on the letter readout after each, pathwise. Both eval scripts take `--rationale greedy|sample` (cached, resumable rationales). `training/compare_rlcd.py` applies the pre-registered rule in `training/rlcd_decision.json` (Brier CI, Cov@5% +5 pts, McNemar, paper benchmarks). Pilot plan and L4 commands in [RLCD.md](RLCD.md). Tested on tiny models only. | `vdm_overlay/vdm/training/rlcd.py`, `training/compare_rlcd.py`, `training/rlcd_decision.json`, `RLCD.md` |

## Baseline

Seed 0, answer-supervised LoRA on `Qwen/Qwen3-VL-4B-Instruct`, 3,000 steps, one L4.

| Benchmark | Base | visual-jev-4b-raw | Paper answer-supervised |
|---|---:|---:|---:|
| GQA val | 0.881 | 0.912 | 0.916 |
| SNLI-VE | 0.638 | 0.803 | 0.808 |
| TextVQA, K=8 | 0.974 | 0.971 | 0.975 |
| TallyQA short | 0.353 | 0.349 | 0.345 |

ImageJevBench v0.3 places H2O-Lightning-4B v1.4.1 at capability 66.2. That number is accuracy plus calibration on documents, screenshots, charts, and counting. `visual-jev-4b-raw` was submitted on 10 Dec 2026. The score is not back yet. The board said it will take a few weeks.

## Training data

Colab builds the corpus onto `MyDrive/imagejev-thunder/corpus_v2` using tar-sharded image archives (`sources/*/images_*.tar`) and image-isolated manifests (`manifests/train.jsonl`, `calib.jsonl`, `lockbox.jsonl`). See [CORPUS_PLAN.md](CORPUS_PLAN.md) for the full source mix, anti-leakage design, and Colab training workflow.

1. **Build on Colab (CPU runtime)**: open `build_drive_slice.ipynb` and run it (`PROFILE="smoke"`, `"medium"`, or `"full"`). Resumes automatically per source via `done.json`.
2. **Stage + train + calibrate on Colab L4 GPU**: open `train_thunder.ipynb` (wraps `training/run_train.py` and `training/eval_and_calibrate.py`). It unpacks Drive `.tar` shards to `/content/corpus_local` in ~45s, optionally adds GQA + SNLI-VE replay anchors, trains `Qwen/Qwen3-VL-4B-Instruct` LoRA with the Lightning routine (`--save_every 500` to Drive with `--auto-resume`), and fits per-`(qtype, K)` temperature scaling on `calib.jsonl` before scoring `lockbox.jsonl`.

## How to track

Each chunk of work is one commit on `main`, with the status table updated in the same commit. Do not put datasets, checkpoints, or API keys in this repo. Weights go to Hugging Face. Scores go in the table above.
