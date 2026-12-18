# RLCD pilot: does RL belong in the recipe?

RLCD here is OpenJev-RLCD v1 (arXiv 2609.38850), Algorithm 1, stage 1.
The code is in `vdm_overlay/vdm/training/rlcd.py`.

1. For each question, the model writes M = 4 short rationales, sampled from
   the policy itself at temperature 1 with no top-k or top-p.
2. After each rationale it reads its option distribution `u` at "Answer:".
   This is the same letter readout as the direct prompt.
3. Reward = a proper score of that distribution. Brier: `1 - ||u - e_y||^2`.
   Log, as `rlcd_log`: `log u_y`.
4. Loss = minus the mean reward, differentiated through `u`. Rationales are
   sampled on-policy but not reinforced ("pathwise only").

**Why the rationale is the whole point.** Without a rationale, RLCD's gradient
*is* the Brier-loss gradient. The paper says so in §5.4, and
`test_rlcd.py` checks it to 1e-6. That case is the `c_brier` variant we
already have, and the paper says it "cannot beat supervised training on the
same labels". Its gains come from the rationale: on GSM8K-Verify, RLCD decided
81% of items at ≤ 5% error, against 19% for GRPO and 6% for CE + temperature.

**Not implemented: stage 2**, which reinforces the rationales with a KL anchor.
The paper's own v2: "a second stage that also reinforced the rationales gave no
detectable improvement."

## Design

Both arms start from base Qwen3.5-4B with a fresh LoRA (r 16). They see the
same questions in the same order: lightning routine, seed 0, 400 steps × 8
questions = 3,200 questions, which is the paper's budget. Both use LR 1e-4,
warmup 20, one-way attention. They differ only in the objective.

| Arm | Variant | What it is |
|---|---|---|
| Control | `c_ce` | Direct scorer, CE on the option letters. Our recipe's objective. |
| Candidate | `rlcd` | Stage 1, 4 rationales per question (≤ 256 tokens), Brier reward. |
| Reference (optional) | `rlcd` run's `step_0` | Base model + rationale, no training. Separates what reasoning gives from what RLCD training gives. |

Each arm gets its own calibrator, fit on calib, never the lockbox.
`training/compare_rlcd.py` then applies the rule in `training/rlcd_decision.json`.
**Commit that file before the runs**: the commit is the pre-registration.
RLCD is adopted only if all of these hold on the 4,000 paired lockbox items:

- Calibrated Brier is lower, with the paired-bootstrap 95% CI below 0.
- Cov@5% rises by at least 5 points. Cov@5% is the share of items that can be
  decided, most confident first, at ≤ 5% error: the paper's metric.
- Accuracy is not significantly worse (McNemar exact, p < 0.05).
- No paper benchmark loses more than 1 point of accuracy.

Generation cost per item is reported, not gated. A shipped RLCD model writes
up to 256 tokens before every answer, which takes seconds on a single request.
The direct scorer takes about 0.2 s.

## Colab commands (L4)

Before running: `pip install -q flash-linear-attention causal-conv1d`, and
`jinja2>=3.1.6` (transformers 5.x needs it to render the chat template).
RLCD refuses to start if Qwen3.5's thinking-off opener can't be rendered.

```bash
C=/content/drive/MyDrive/imagejev-thunder/corpus_v2
R=/content/drive/MyDrive/imagejev-thunder/runs
COMMON="--drive-corpus $C --vdm-code /content/Visual-Jev/code --model Qwen/Qwen3.5-4B \
  --routine lightning --attention-mode causal --steps 400 --batch-size 8 --accum 1 \
  --lr 1e-4 --warmup 20 --lora-r 16 --lora-alpha 32 --max-pixels 401408 --save-every 100 --seed 0"

# 0. smoke (~15 min): s/step, gen_s, rationale_tokens, hit_cap, empty_rationale in the log
python training/run_train.py $COMMON --variant rlcd --steps 5 --out $R/rlcd_smoke

# 1. arms
python training/run_train.py $COMMON --variant c_ce --out $R/rlcd_pilot_ce
python training/run_train.py $COMMON --variant rlcd --out $R/rlcd_pilot_rlcd

# 2. eval: the control reads directly, the candidate after a greedy rationale
python training/eval_and_calibrate.py --run-dir $R/rlcd_pilot_ce   --model Qwen/Qwen3.5-4B --skip-base
python training/eval_and_calibrate.py --run-dir $R/rlcd_pilot_rlcd --model Qwen/Qwen3.5-4B --rationale greedy --out-tag reason
python training/eval_paper_gates.py   --run-dir $R/rlcd_pilot_ce   --model Qwen/Qwen3.5-4B --benchmarks gqa_val snli_ve tallyqa
python training/eval_paper_gates.py   --run-dir $R/rlcd_pilot_rlcd --model Qwen/Qwen3.5-4B --benchmarks gqa_val snli_ve tallyqa \
  --rationale greedy --out-tag reason

# optional reference: base + rationale, untrained (step_0 is the zero-initialised LoRA)
python training/eval_and_calibrate.py --run-dir $R/rlcd_pilot_rlcd --lora-subdir step_0/lora --model Qwen/Qwen3.5-4B \
  --rationale greedy --out-tag base_reason

# 3. decision
python training/compare_rlcd.py --control $R/rlcd_pilot_ce --candidate $R/rlcd_pilot_rlcd --candidate-tag reason
```

**Smoke-run checks before spending the long run:**
- `hit_cap` near 1: the model never reaches "Answer:" within 256 tokens.
- `empty_rationale` near 1: the model answers without reasoning, so RLCD
  collapses to `c_brier`.
- s/step: multiply by 400 for the arm's cost.

## Cost (L4, estimates; the smoke run replaces them)

| Step | Estimate |
|---|---|
| Smoke | ~15 min |
| CE arm, train + eval | ~0.5 h + ~1.5 h |
| RLCD arm, train | ~40–50 s/step × 400 ≈ 4.5–5.5 h (32 sampled sequences + 32 backward rows per step) |
| RLCD arm, eval | ~2–2.5 h (7,000 lockbox/calib rationales + 3 benchmarks) |
| Optional base + rationale reference | ~2 h |

That's about 9–10 hours without the reference.

**Half-size fallback:** `--batch-size 4` (1,600 questions). It halves the RLCD
training cost, at the price of less power. Change both arms together.

## Tested locally (tiny random models, CPU)

`test_rlcd.py` checks, for both Qwen3.5 and Qwen3-VL:

- the Brier reward equals the paper's `J`, and the pathwise gradient equals the Brier-loss gradient;
- sampling ignores the checkpoint's top-k, top-p, temperature and repetition defaults;
- left-padded batched greedy rationales equal one-at-a-time ones;
- the training readout after a rationale equals the eval readout, including prefix-shared groups;
- the rationale cache resumes and never mixes adapters;
- LoRA gradients reach attention and DeltaNet, and never the vision tower;
- `train.py --variant rlcd` and `--variant c_ce` run end to end;
- `compare_rlcd.py` adopts a clearly better arm and rejects a worse one.

Real-GPU speed and behaviour are unmeasured.
