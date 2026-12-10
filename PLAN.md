# Plan: a 4B general visual decision model

## The gap

visual-jev-4b-raw does one job well. It looks at an image once and picks among supplied choices. Trained on about 57,000 GQA and SNLI-VE questions, it matches the Visual Jev paper on those two families and does not move TextVQA or TallyQA.

H2O-Lightning-4B is the same size class and a different product. The published training process is about 2.2 million examples across choice, yes/no, score, and box questions, with replay, a held-out lockbox, and calibration treated as a release requirement. On ImageJevBench v0.3 its capability score is 66.2. The leaders above it are mostly 31B models or closed APIs. The throne at 4B is Lightning, not the 31B row.

Their training questions and weights are private. Copying the recipe without the data will not close the gap. The work is to build a broader public decision corpus, train the 4B model we already know how to train, and get an official ImageJevBench number.

## Rules that stay fixed

- Do not train on ImageJevBench, JevBench, TextVQA, or TallyQA. Those stay held out. The ship rules in the Visual Jev repo already block those sources.
- Do not upload benchmark images or the Visual Jev paper PDF.
- Vision tower stays frozen. The trainable piece stays a LoRA on the language tower.
- A run that gains ImageJev-style tasks by dropping GQA under 0.89 or SNLI-VE under 0.78 is not a ship.
- Box output that draws a rectangle is a later project. This model answers by choosing among given options. Score questions are choices over a numeric scale. Yes/no questions are choices of width 2.

## Phase 0 — measure the throne

`Janarthanan-Gnanamurthy/visual-jev-4b-raw` was submitted to ImageJevBench on 10 Dec 2026. The sealed questions are not public, so their run is the only honest baseline. They said the result will take a few weeks.

When the score arrives, record capability, intelligence, calibration, and the latency note in the README status table.

Submitted. Waiting on the number.

## Phase 1 — a broader public corpus

Build a training pool the current adapter never saw, from public data only:

- Choice questions on documents, receipts, charts, and UI screenshots.
- Yes/no questions with a real negative, not a restated positive.
- Score questions whose options are an ordered scale.
- Counting questions whose options are nearby counts, the same idea as the TallyQA build, but from a source that is not TallyQA.

Run the checks already written in `V-JEV/code/vdm/training/quality`: seal the ship rules first, drop held-out sources, exact and near-duplicate removal against the eval sets, and a lockbox that is never trained on. Target a first corpus of about 100,000 to 200,000 questions. That is far below Lightning's 2.2 million, and large enough that a 4B LoRA can learn something other than GQA wording.

Keep a slice of the original GQA and SNLI-VE training questions in the mix so those scores do not fall off.

Done when a manifest lists counts by question type and use case, the lockbox is sealed, and the overlap check against ImageJev public items is clean.

## Phase 2 — one training run

Same backbone: `Qwen/Qwen3-VL-4B-Instruct`. Same answer-supervised loss through the existing language-model head. Add the Lightning routine already in the training code: curriculum with replay, and bidirectional attention on half the steps.

Fit on an L4 the way the last run did: batch 8 with gradient checkpointing, or batch 4 with two accumulation steps if memory runs out. Save a checkpoint every 500 steps to Drive.

Before calling it a result, score the four paper benchmarks again and a lockbox that was not in the training mix.

Done when GQA is at least 0.89, SNLI-VE is at least 0.78, and the lockbox beats visual-jev-4b-raw.

## Phase 3 — calibration, then a second submission

Fit a per-type temperature on a calibration split that shares no images with training. The temperature may change confidence. It must not change the chosen answer. Held-out ECE at most 0.05, which is the cap already written in the ship rules.

Publish the new LoRA under a new Hugging Face name. Submit that repo to ImageJevBench.

Done when the new capability score is on the board and is higher than the Phase 0 score for visual-jev-4b-raw. The 4B reference to beat after that is H2O-Lightning-4B at 66.2, not the 31B models.

## What we will not do in this round

- Train an 8B or 31B model. The L4 does not have the memory, and a 4B comparison is the fair one.
- Claim a win from the public ImageJev examples alone. Eight example cards are not the benchmark.
- Mix the official Visual Jev adapter with this one and call it a new model.

## Order of work

1. Submission is in. Write down the score when it arrives. Corpus work can start during the wait.
2. Collect and audit the broader corpus.
3. Train once.
4. Calibrate.
5. Submit again.
