# General visual decisions

Next project after [visual-jev-4b-raw](https://github.com/Janarthanan-Gnanamurthy/visual-jev-4b-raw). That adapter reproduces Visual Jev on GQA and SNLI-VE. It is not yet a general visual decision model. [H2O-Lightning-4B](https://huggingface.co/h2oai/h2o-lightning-4b) and the [ImageJevBench](https://benchmarkheaven.com/image-jev-bench) leaders are the target.

The plan is in [PLAN.md](PLAN.md). Update the status table in this file on every push so the repo is the log.

## Where we are

| Date | What changed | Evidence |
|---|---|---|
| 2026-12-10 | Project opened. Baseline is the seed-0 Visual Jev adapter. No ImageJevBench score yet. | [visual-jev-4b-raw](https://huggingface.co/Janarthanan-Gnanamurthy/visual-jev-4b-raw) |

## Baseline

Seed 0, answer-supervised LoRA on `Qwen/Qwen3-VL-4B-Instruct`, 3,000 steps, one L4.

| Benchmark | Base | visual-jev-4b-raw | Paper answer-supervised |
|---|---:|---:|---:|
| GQA val | 0.881 | 0.912 | 0.916 |
| SNLI-VE | 0.638 | 0.803 | 0.808 |
| TextVQA, K=8 | 0.974 | 0.971 | 0.975 |
| TallyQA short | 0.353 | 0.349 | 0.345 |

ImageJevBench v0.3 places H2O-Lightning-4B v1.4.1 at capability 66.2. That number is accuracy plus calibration on documents, screenshots, charts, and counting. Our adapter has not been measured there.

## How to track

Each chunk of work is one commit on `main`, with the status table updated in the same commit. Do not put datasets, checkpoints, or API keys in this repo. Weights go to Hugging Face. Scores go in the table above.
