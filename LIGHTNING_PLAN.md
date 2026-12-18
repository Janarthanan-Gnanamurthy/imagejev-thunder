# Lightning-class training plan (Qwen3.5-4B)

Goal: a model that matches H2O-Lightning-4B in how it is trained, read, calibrated
and shipped. It must pass the sealed gates (GQA ≥ 0.89, SNLI-VE ≥ 0.78, ECE ≤ 0.05,
argmax preserved), and spend as few L4 hours as possible. All GPU times below are
L4 estimates; measure them in the smoke run before the long run.

## 1. What H2O actually published (card read 2026-12-18)

| H2O-Lightning-4B | Source | Here |
|---|---|---|
| Base Qwen3.5-4B (32 layers, 3 linear-attention : 1 full-attention) | card, `config.json` | `--model Qwen/Qwen3.5-4B` (ported `ffd48db`) |
| "reads its prompt two-way (its full-attention layers see the whole prompt), as it was trained" | card | **done**: per-layer-type mask, two-way on the 8 full-attention layers |
| "dual-mode weights (two-way recommended default, one-way available)" | v1.3 commit | `--attention-mode both` (half the steps two-way); eval `--read-mode` |
| Output head in float32 | card | **done**: option logits computed in fp32 from the head rows |
| Images ≤ 1,638,400 px (~1,600 tokens) | card | needs corpus at max side 2048 (Phase C) |
| Image re-read at 3,276,800 px when top prob < 0.80, mean of the two reads | card | to build (Phase E) |
| Residual calibration head on layers 10/16/21/26, fitted on 498,334 answers from 705 task families | `calhead_4b_yfr.json` | head exists (same layers); our calib split is 3,000 rows |
| Per-type temperatures by option count, separate image temperatures | `calhead_4b_yfr.json` | exists (`qtype\|k` with fallbacks) |
| "I don't know" below 0.80, set on 2,000 items, confirmed on a disjoint 2,000 | card | one global cutoff, same protocol (Phase E) |
| Option-order averaging off | card | off |
| Two-way reads prefill each prompt whole, no prefix cache | card | `run_group` uses full sequences when two-way or hybrid |

The card does **not** publish: LoRA vs full fine-tune, learning rate, steps, batch,
loss, data mix, or training resolution. The repo ships full bf16 weights and no
adapter, which a merged LoRA also produces. Anything below that the card doesn't
state comes from our code, our runs, or the Jev Atlas, and says so.

## 2. Where the gap actually is

| | v2 (A100) | Gate | Missing |
|---|---|---|---|
| GQA | 0.871 | ≥ 0.89 | 0.019 |
| SNLI-VE | 0.642 | ≥ 0.78 | **0.138** |
| SNLI-VE calibrated ECE | 0.196 | ≤ 0.05 | **0.146** |
| Lockbox | 0.9215 | regression veto | v1 had 0.923 after 6k steps |

- **Steps aren't the problem.** v1 (6,000 steps × 8 = 48k examples) and v2
  (1 epoch = 175k examples) score the same on the lockbox. More steps on the
  same 175,641 rows buy nothing.
- **Coverage is.** corpus_v2 has 3 qtypes and no `claim` rows. That one gap
  causes both SNLI-VE misses (accuracy, and ECE through the missing
  `claim|k=3` temperature). v2 also dropped the GQA/SNLI-VE replay.
- H2O's calibration head alone saw 705 task families. Our corpus has 8 use cases.

So no training trick below fixes the gates on its own. The data phase does.
The tricks make each L4 hour count, and they make the model read and calibrate
the way H2O does.

## 3. Phases, gates and cost

### A. Engineering (done in this change, CPU-tested on tiny models)
- Two-way on hybrid towers. Full-attention layers get the two-way mask and
  linear-attention layers get the padding mask. Verified: residuals through
  layers 0–2 are unchanged, and two-way enters at the first full-attention layer.
  A padded two-way batch equals unpadded rows (1.5e-7).
- `train.py` aborts before the first two-way step if two-way leaves the readout
  unchanged. This catches a transformers build that ignores the mask dict.
- fp32 option readout.
- Eval `--read-mode causal|bidirectional`. Cached rows refuse a mode or
  resolution change.

### B. Smoke + throughput (≈ 1 h L4)
1. `pip install -q flash-linear-attention causal-conv1d`. The torch fallback
   for `chunk_gated_delta_rule` is "correct but much slower". Make sure that
   warning is absent from the log.
2. 100 steps, `--attention-mode both`. The log must show
   `two-way attention check passed (hybrid: full-attention layers only)`.
3. Record s/step for causal and two-way steps separately, and peak memory.

**Gate:** ≤ ~5 s/step at batch 4 × accum 2 (v1: 4.6). If not, fix it before Phase D.

### C. Data v3 (CPU runtime only, no GPU units)
| Item | Why | Size |
|---|---|---|
| `claim` rows (entailment / neutral / contradiction), licensed, image-isolated from gate splits by `dedup.py` | SNLI-VE accuracy and ECE | ≥ 20k train, ≥ 500 calib |
| GQA + SNLI-VE replay (CORPUS_PLAN row 21) | v2 dropped it and regressed both gates | ~15k |
| Counting rows from licensed non-TallyQA sources | TallyQA 0.40 is the weakest capability | ~10k |
| More task families per use case | Breadth is what the lockbox can't measure | as many as the audit passes |
| Calib split 3k → ~20k, stratified on qtype × K × use case | every shape gets its own temperature; H2O fit on 498k | CPU only |
| Store images at max side 2048, not 1024 | 1.6M px training/eval and the 3.28M px re-read are impossible at 1024 (~1M px max) | ~2× Drive space |

Never train on ImageJevBench, JevBench, TextVQA or TallyQA.
`box` stays out: H2O answers it by constrained generation, not the letter readout.

**Gate:** the gap report lists every qtype × K shape with support in calib, and
dedup reports 0 overlap with eval and the lockbox.

### D. Training run (≈ 9–12 h L4)
- Fresh LoRA, r = 16, on q/k/v/o, MLP and the Gated DeltaNet projections. The
  vision tower stays frozen. Lightning routine: sealed rules, dedup, curriculum
  with replay (H2O replay mass 1.3%), `--attention-mode both`.
- Steps: 6,000–8,000 over the **broader** mix, not more epochs (see §2).
- **Progressive resolution** (to build): early stages at 401k px, last stage at
  1.6M px. A 1.6M px step has about 4× the image tokens (~3× time, measure in B),
  so this pays for high resolution only where it matters.
- **Checkpoint averaging** (to build): mean of the last 3–4 LoRA saves
  (`save_every=500`). Pick by calib NLL, never by the lockbox.
- Unchanged: AdamW β (0.9, 0.95), cosine LR 1e-4, warmup 150, clip 1.0. Only
  the 16 option-letter logits are computed, never the 248k-token vocab.

**Gate:** lockbox ≥ 0.92 with no qtype regression past the sealed margin. GQA
and SNLI-VE above the base probe.

### E. Read, calibrate, abstain (≈ 2–3 h L4)
1. Score the lockbox in both read modes (the weights are dual-mode, so no
   retraining). Ship the better mode. Atlas evidence on two-way is mixed:
   StartLux gained at 4 of 5 sizes, Small Heads lost 3.5–6 points. H2O's own
   one-way read scores 202/231 vs 207/231 two-way.
2. Fit the calibrator in the shipped read mode, on the larger calib split.
3. **Image re-read** (to build): if top prob < 0.80, read again at 2× the pixel
   budget and average the two reads. Fit the calibrator on the post-re-read
   probabilities, and give it a re-read feature as H2O's head has.
4. "I don't know" at one global cutoff, chosen on half of a held-out read and
   confirmed on the other half (H2O protocol). Only for scoring modes that reward
   abstention.

**Gate:** sealed ship rules. GQA ≥ 0.89, SNLI-VE ≥ 0.78, ECE ≤ 0.05, argmax
preserved.

### F. Ship
- Merge the LoRA into bf16 weights (what H2O ships), with the option head in fp32.
- Measure p50 latency per question. H2O reports 28 ms on an L40S at 100–300 tokens.
- Stock vLLM serves one-way only. Two-way serving needed a vLLM build with 37
  changed files at H2O, so serve one-way unless Phase E shows two-way is clearly
  better.

**Total GPU:** about 13–17 L4 hours for one full cycle (B + D + E). Phase C is CPU only.

## 4. Deliberately not doing
- **Full fine-tune.** 4B params with AdamW needs about 56 GB, more than an
  L4's 24 GB. A merged LoRA ships in the same format.
- **Training the vision tower.** Project rule.
- **RL by assumption.** It is being tested instead: [RLCD.md](RLCD.md) is a pre-registered pilot,
  RLCD stage 1 with rationales against CE on the same 3,200 questions.
- **Thinking / reasoning.** H2O piloted it, found no gain, and ships no router.
- **Option-order averaging or permutation.** H2O ships it off, and v1 tests
  showed no order sensitivity.
- **Per-use-case thresholds.**
- **torch.compile.** Graph breaks around the DeltaNet kernels; not worth the risk.
