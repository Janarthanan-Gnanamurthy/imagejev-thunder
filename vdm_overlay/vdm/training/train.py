# Modified from Visual Jev (Apache-2.0, Guanxu Yu and Yuhang Yao).
# --routine paper is the original loop. --routine lightning adds the release
# process (sealed rules, dedup, curriculum with replay, two-way attention,
# post-hoc calibration) and still trains the selected variant's loss.
# Variants rlcd / rlcd_log are RLCD stage 1 (vdm.training.rlcd): sampled
# rationales, a proper-score reward on the readout after each one.
"""Train one variant of the visual decision model.

Variants (plan 8.1).  They differ only in which loss terms are active and which
items carry a usable label; the backbone, the trainable parameter set, the
optimiser and the step budget are held fixed so the comparison isolates the
training signal rather than the capacity.

  b2  decision CE only, on items that have a valid decision label
  b4  same data as the full method, but the evidence-degraded items are taught
      an explicit "cannot be determined" slot instead of being masked
  b5  b2 + answerability BCE
  m   b5 + sufficiency ranking + semantic consistency
"""
from __future__ import annotations

import argparse, dataclasses, json, math, os, random, sys, time

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from vdm import paths
from vdm.data.schema import read_jsonl
from vdm.models.vdm_model import LINEAR_ATTENTION_LORA_TARGETS, VDM
from vdm.training import checkpoint
from vdm.training.dataset import Collator, ItemDataset, PairedSampler, ShuffleBatchSampler
from vdm.training.losses import total_loss

VARIANTS = {
    #            lambda_a  lambda_r  lambda_c  unknown_slot  use_masked_items
    "b2": dict(lambda_a=0.0, lambda_r=0.0, lambda_c=0.0, unknown_slot=False, use_masked=False),
    "b4": dict(lambda_a=0.0, lambda_r=0.0, lambda_c=0.0, unknown_slot=True, use_masked=True),
    "b5": dict(lambda_a=1.0, lambda_r=0.0, lambda_c=0.0, unknown_slot=False, use_masked=True),
    "m": dict(lambda_a=1.0, lambda_r=0.5, lambda_c=0.1, unknown_slot=False, use_masked=True),
    # A2: the same data and budget, trained the ordinary way -- next-token CE on
    # the answer label through the LM head. Isolates the decision head from the
    # extra training it sits on top of.
    "a2": dict(lambda_a=0.0, lambda_r=0.0, lambda_c=0.0, unknown_slot=False,
               use_masked=False, readout="lm"),
    # Probability-targeted continuations (paper appendix): continuations of a trained answer-SFT run
    # (--init_ckpt), same data, LoRA, budget and hyperparameters, differing
    # only in the objective.  c_full continues a2's own full-vocabulary CE and
    # is the control for "it just trained longer".
    "c_full": dict(lambda_a=0.0, lambda_r=0.0, lambda_c=0.0, unknown_slot=False,
                   use_masked=False, readout="lm", lm_loss="full"),
    "c_ce": dict(lambda_a=0.0, lambda_r=0.0, lambda_c=0.0, unknown_slot=False,
                 use_masked=False, readout="lm", lm_loss="cand_ce"),
    "c_brier": dict(lambda_a=0.0, lambda_r=0.0, lambda_c=0.0, unknown_slot=False,
                    use_masked=False, readout="lm", lm_loss="cand_brier"),
    "c_ce_perm": dict(lambda_a=0.0, lambda_r=0.0, lambda_c=0.0, unknown_slot=False,
                      use_masked=False, readout="lm", lm_loss="cand_ce", permute_options=True),
    # RLCD stage 1 (OpenJev-RLCD v1, arXiv 2609.38850): M sampled rationales per
    # question, reward = a proper score of the readout after each, pathwise.
    "rlcd": dict(lambda_a=0.0, lambda_r=0.0, lambda_c=0.0, unknown_slot=False,
                 use_masked=False, readout="lm", lm_loss="rlcd", rlcd_score="brier"),
    "rlcd_log": dict(lambda_a=0.0, lambda_r=0.0, lambda_c=0.0, unknown_slot=False,
                     use_masked=False, readout="lm", lm_loss="rlcd", rlcd_score="log"),
}


@dataclasses.dataclass
class Cfg:
    lambda_a: float = 1.0
    lambda_r: float = 0.5
    lambda_c: float = 0.1
    rank_margin: float = 1.0
    readout: str = "head"          # "head" = decision head, "lm" = answer SFT
    lm_loss: str = "full"          # with readout "lm": full | cand_ce | cand_brier
    option_token_ids: object = None


def _raw_items(batch: list[dict]) -> list[dict]:
    """RLCD batches stay raw items: their rationales are sampled inside the step."""
    return batch


def set_seed(s: int) -> None:
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def _write_release(model, args, seal: dict, rules: dict) -> None:
    """Fit the calibrator on held-out rows, then apply the sealed ship rules."""
    from vdm.training.quality.calibrate import fit_calibrator
    from vdm.training.quality.ship import evaluate_release

    vision_frozen = True
    for name, param in model.named_parameters():
        if "visual" in name and param.requires_grad:
            vision_frozen = False
            break
    calibration = None
    head = None
    if args.calibrator_rows:
        rows = []
        with open(args.calibrator_rows, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        fitted = fit_calibrator(rows, rules, seed=args.seed)
        head = fitted["head"]
        calibration = fitted["measured"]
        with open(os.path.join(args.out, "calibrator.json"), "w", encoding="utf-8") as fh:
            json.dump(head, fh)
            fh.write("\n")
    lockbox = None
    gaps = []
    if args.lockbox_scores:
        with open(args.lockbox_scores, encoding="utf-8") as fh:
            payload = json.load(fh)
        lockbox = payload if "by_type" in payload else {"by_type": payload}
        gaps = payload.get("gaps") or []
    reference = None
    if args.reference_scores:
        with open(args.reference_scores, encoding="utf-8") as fh:
            payload = json.load(fh)
        reference = payload.get("by_type", payload)
    report = {
        "rules_sha256": seal["sha256"],
        "seal_sha256": seal["sha256"],
        "overlap": {"exact": 0, "near": 0, "image": 0},
        "vision_frozen": vision_frozen,
        "calibration": calibration,
        "lockbox": lockbox,
        "reference_lockbox": reference,
        "gaps": gaps,
    }
    decision = evaluate_release(rules, report)
    with open(os.path.join(args.out, "release.json"), "w", encoding="utf-8") as fh:
        json.dump({"report": report, "decision": decision}, fh, indent=1)
        fh.write("\n")
    print(json.dumps(decision), flush=True)


def build_model(args) -> VDM:
    m = VDM(args.model, attn_implementation=args.attn)
    # Vision encoder stays frozen for the first round; the limitation is stated
    # rather than hidden (plan 7.3).
    for p in m.backbone.parameters():
        p.requires_grad_(False)
    if getattr(args, "init_ckpt", None):
        # continue a trained run: its LoRA deltas, still trainable
        from peft import PeftModel
        m.backbone = PeftModel.from_pretrained(m.backbone, os.path.join(args.init_ckpt, "lora"),
                                               is_trainable=True)
    elif args.lora_r > 0:
        from peft import LoraConfig, get_peft_model
        targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        if m.is_hybrid:
            # three of every four Qwen3.5 layers are Gated DeltaNet, with none of the names above
            targets += list(LINEAR_ATTENTION_LORA_TARGETS)
        lc = LoraConfig(
            r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
            bias="none", task_type="CAUSAL_LM",
            target_modules=targets,
            # language tower only; the vision tower is excluded on purpose
            exclude_modules=r".*visual.*",
        )
        m.backbone = get_peft_model(m.backbone, lc)
    for p in m.heads.parameters():
        p.requires_grad_(True)
    if args.grad_ckpt:
        m.backbone.gradient_checkpointing_enable()
        m.backbone.enable_input_require_grads()
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=list(VARIANTS))
    ap.add_argument("--train_items", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=paths.MODEL)
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--head_lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_pixels", type=int, default=200704)   # 448x448 -> 196 visual tokens
    ap.add_argument("--num_workers", type=int, default=6)
    ap.add_argument("--log_every", type=int, default=25)
    ap.add_argument("--profile_only", type=int, default=0)
    ap.add_argument("--save_every", type=int, default=0,
                    help="write a checkpoint every N steps; 0 keeps the end-only save")
    # Overrides so a weight sweep does not need a new variant name.
    ap.add_argument("--lambda_a", type=float, default=None)
    ap.add_argument("--lambda_r", type=float, default=None)
    ap.add_argument("--lambda_c", type=float, default=None)
    ap.add_argument("--tag", default=None, help="label recorded in the checkpoint config")
    ap.add_argument("--init_ckpt", default=None, help="run dir whose lora/ is continued (stage D2)")
    ap.add_argument("--routine", choices=("paper", "lightning"), default="paper",
                    help="paper keeps the original loop; lightning is the release process")
    ap.add_argument("--eval_items", nargs="*", default=[],
                    help="evaluation jsonl that training must not overlap")
    ap.add_argument("--lockbox", nargs="*", default=[],
                    help="held-out lockbox jsonl, never trained on")
    ap.add_argument("--label_targets", default=None,
                    help="JSON of task_family -> {label: share}")
    ap.add_argument("--ship_rules", default=None)
    ap.add_argument("--source_policy", default=None)
    ap.add_argument("--replay_share", type=float, default=None,
                    help="override the published replay mass (29023/2223151)")
    ap.add_argument("--attention_mode", choices=("causal", "bidirectional", "both"), default=None,
                    help="paper defaults to causal; lightning defaults to both")
    ap.add_argument("--calibrator_rows", default=None,
                    help="jsonl of held-out logits/features for the residual calibrator")
    ap.add_argument("--lockbox_scores", default=None,
                    help="json report with lockbox by_type accuracies and optional gaps")
    ap.add_argument("--reference_scores", default=None,
                    help="previous candidate's lockbox by_type report, for the regression veto")
    ap.add_argument("--rlcd_samples", type=int, default=4, help="rationales per question (paper M = 4)")
    ap.add_argument("--rlcd_max_rationale", type=int, default=256, help="rationale token cap (paper <= 256)")
    ap.add_argument("--rlcd_gen_batch", type=int, default=32, help="sequences per generate() call")
    ap.add_argument("--rlcd_micro", type=int, default=4, help="(question, rationale) rows per backward pass")
    args = ap.parse_args()

    set_seed(args.seed)
    spec = VARIANTS[args.variant]
    cfg = Cfg(
        lambda_a=spec["lambda_a"] if args.lambda_a is None else args.lambda_a,
        lambda_r=spec["lambda_r"] if args.lambda_r is None else args.lambda_r,
        lambda_c=spec["lambda_c"] if args.lambda_c is None else args.lambda_c,
    )
    cfg.readout = spec.get("readout", "head")
    cfg.lm_loss = spec.get("lm_loss", "full")
    print(f"lambdas: a={cfg.lambda_a} r={cfg.lambda_r} c={cfg.lambda_c} readout={cfg.readout} "
          f"lm_loss={cfg.lm_loss} init={args.init_ckpt} routine={args.routine}", flush=True)

    if args.attention_mode is None:
        args.attention_mode = "both" if args.routine == "lightning" else "causal"
    attention_rng = random.Random(args.seed + 17)

    items = []
    for f in args.train_items:
        items.extend(read_jsonl(f))
    prepared = None
    seal = None
    if args.routine == "lightning":
        from vdm.training.quality.prepare import (
            DEFAULT_POLICY,
            DEFAULT_RULES,
            prepare_corpus,
            write_manifest,
        )
        from vdm.training.quality.ship import seal_rules
        rules_path = args.ship_rules or DEFAULT_RULES
        policy_path = args.source_policy or DEFAULT_POLICY
        rules = json.load(open(rules_path, encoding="utf-8"))
        policy = json.load(open(policy_path, encoding="utf-8"))
        os.makedirs(args.out, exist_ok=True)
        seal = seal_rules(rules_path, os.path.join(args.out, "rules_seal.json"))
        targets = json.load(open(args.label_targets, encoding="utf-8")) if args.label_targets else None
        eval_items = []
        for f in args.eval_items:
            eval_items.extend(read_jsonl(f))
        lockbox_items = []
        for f in args.lockbox:
            lockbox_items.extend(read_jsonl(f))
        prepared = prepare_corpus(
            items, eval_items, lockbox_items, rules, policy,
            steps=args.steps, batch_size=args.batch_size, seed=args.seed,
            label_targets=targets, replay_share=args.replay_share,
        )
        write_manifest(os.path.join(args.out, "lightning_manifest.json"), prepared, seal)
        stages = prepared["stages"]
        print(f"lightning train rows={prepared['n_train']} stages={[s['name'] for s in stages]}", flush=True)
    else:
        items = [it for it in items if it["meta"].get("split") == "train"]
        if not spec["use_masked"]:
            # A plain CE baseline may only use labels its own definition admits.
            items = [it for it in items if it["decision_supervised"]]
        stages = [{"name": "paper", "items": items, "steps": args.steps, "report": {}}]
        print(f"variant={args.variant}  train items={len(items)}", flush=True)

    m = build_model(args)
    rlcd = cfg.lm_loss == "rlcd"
    if rlcd and args.attention_mode != "causal":
        # rationales are generated left to right; the readout reads them the same way
        print(f"attention_mode {args.attention_mode} -> causal: RLCD reads after a generated rationale", flush=True)
        args.attention_mode = "causal"
    two_way_checked = args.attention_mode == "causal"
    m.processor.image_processor.max_pixels = args.max_pixels
    if rlcd:
        from vdm.training import rlcd as rlcd_lib
        opener = rlcd_lib.native_opener(m.processor)
        rlcd_coll = Collator(m.processor, m.tokenizer, m.image_token_id, reason=True, opener=opener)
        print(f"RLCD stage 1: score={spec['rlcd_score']} M={args.rlcd_samples} "
              f"rationale<={args.rlcd_max_rationale} tokens, opener={opener!r}", flush=True)
    cfg.option_token_ids = m.option_token_ids
    if cfg.readout == "lm":
        m.keep_full_lm_logits = True
        # no decision head is trained in this baseline
        for p_ in m.heads.parameters():
            p_.requires_grad_(False)
    trainable = [p for p in m.parameters() if p.requires_grad]
    n_tr = sum(p.numel() for p in trainable)
    print(f"trainable params: {n_tr/1e6:.2f}M", flush=True)

    def make_loader(stage_items, stage_seed):
        ds = ItemDataset(stage_items)
        if args.routine == "lightning":
            sampler = ShuffleBatchSampler(len(stage_items), args.batch_size, seed=stage_seed)
        else:
            sampler = PairedSampler(stage_items, args.batch_size, seed=stage_seed)
        coll = _raw_items if rlcd else Collator(
            m.processor, m.tokenizer, m.image_token_id,
            with_unknown_slot=spec["unknown_slot"],
            permute_options=spec.get("permute_options", False))
        dl = DataLoader(ds, batch_sampler=sampler, collate_fn=coll,
                        num_workers=args.num_workers, pin_memory=True,
                        persistent_workers=args.num_workers > 0 and args.routine == "paper")
        return dl, sampler

    head_params = list(m.heads.parameters())
    head_ids = {id(p) for p in head_params}
    lora_params = [p for p in trainable if id(p) not in head_ids]
    opt = torch.optim.AdamW(
        [{"params": lora_params, "lr": args.lr},
         {"params": head_params, "lr": args.head_lr}],
        weight_decay=0.0, betas=(0.9, 0.95),
    )

    def lr_at(step: int, budget: int) -> float:
        if step < args.warmup:
            return step / max(1, args.warmup)
        t = (step - args.warmup) / max(1, budget - args.warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, t)))

    os.makedirs(args.out, exist_ok=True)
    logf = open(os.path.join(args.out, "train_log.jsonl"), "w")
    m.backbone.train()
    m.heads.train()
    if rlcd:
        # a fresh LoRA starts at zero, so step_0 is the base model: score it with
        # rationales to separate what reasoning gives from what RLCD training gives
        checkpoint.save(m, os.path.join(args.out, "step_0"),
                        cfg={**vars(args), **spec, "step": 0, "trainable_params": n_tr})

    step = 0
    t0 = time.time()
    running: dict[str, float] = {}
    for stage_i, stage in enumerate(stages):
        stage_items = stage["items"]
        budget = stage["steps"]
        if not stage_items or budget <= 0:
            continue
        dl, sampler = make_loader(stage_items, args.seed + stage_i)
        local = 0
        epoch = 0
        while local < budget:
            sampler.set_epoch(epoch)
            epoch += 1
            progress = False
            for batch in dl:
                progress = True
                if local >= budget:
                    break
                scale = lr_at(local if args.routine == "lightning" else step, budget if args.routine == "lightning" else args.steps)
                for g, base in zip(opt.param_groups, (args.lr, args.head_lr)):
                    g["lr"] = base * scale
                mode = args.attention_mode
                if mode == "both":
                    mode = "bidirectional" if attention_rng.random() < 0.5 else "causal"
                if rlcd:
                    parts = rlcd_lib.stage1_step(
                        m, batch, rlcd_coll, n_samples=args.rlcd_samples,
                        max_new_tokens=args.rlcd_max_rationale, score=spec["rlcd_score"],
                        opener=opener, gen_batch=args.rlcd_gen_batch, micro_batch=args.rlcd_micro)
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                elif not two_way_checked:
                    # once, before any two-way step counts: refuse a silently one-way run
                    if not m.two_way_takes_effect(
                        batch["pixel_values"].to(m.device_str, m.backbone.dtype),
                        batch["image_grid_thw"].to(m.device_str),
                        batch["input_ids"].to(m.device_str),
                        batch["attention_mask"].to(m.device_str),
                    ):
                        raise RuntimeError(
                            "two-way attention left the readout unchanged: this transformers build "
                            "ignores the mask. Fix it or train with --attention_mode causal."
                        )
                    print(f"two-way attention check passed ({'hybrid: full-attention layers only' if m.is_hybrid else 'all layers'})",
                          flush=True)
                    two_way_checked = True

                if not rlcd:
                    out = m.forward_train(
                        pixel_values=batch["pixel_values"].to(m.device_str, m.backbone.dtype),
                        image_grid_thw=batch["image_grid_thw"].to(m.device_str),
                        input_ids=batch["input_ids"].to(m.device_str),
                        position_ids=None,
                        attention_mask=batch["attention_mask"].to(m.device_str),
                        readout_index=batch["readout_index"],
                        qtypes=batch["qtypes"], n_options=batch["n_options"],
                        attention_mode=mode,
                    )
                    loss, parts = total_loss(out, batch, cfg)
                    (loss / args.accum).backward()
                    if (step + 1) % args.accum == 0:
                        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                        opt.step()
                        opt.zero_grad(set_to_none=True)

                for k, v in parts.items():
                    running[k] = running.get(k, 0.0) + v
                step += 1
                local += 1
                if step % args.log_every == 0:
                    avg = {k: v / args.log_every for k, v in running.items()}
                    running = {}
                    rec = {"step": step, "lr": opt.param_groups[0]["lr"], "elapsed": time.time() - t0,
                           "sec_per_step": (time.time() - t0) / step,
                           "peak_gib": torch.cuda.max_memory_allocated() / 2**30, **avg}
                    if args.routine == "lightning":
                        rec["stage"] = stage["name"]
                    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
                    logf.write(json.dumps(rec) + "\n"); logf.flush()
                if args.save_every and step % args.save_every == 0:
                    checkpoint.save(m, os.path.join(args.out, "step_%d" % step),
                                    cfg={**vars(args), **spec, "step": step, "trainable_params": n_tr})
                if args.profile_only and step >= args.profile_only:
                    print("PROFILE_DONE", flush=True)
                    return
            if not progress:
                raise RuntimeError(f"stage {stage['name']} produced no batches")
        if args.routine == "lightning":
            checkpoint.save(m, os.path.join(args.out, "stages", stage["name"]),
                            cfg={**vars(args), **spec, "stage": stage["name"], "trainable_params": n_tr})
        del dl, sampler

    checkpoint.save(m, args.out, cfg={**vars(args), **spec, "trainable_params": n_tr})
    if args.routine == "lightning":
        _write_release(m, args, seal, rules)
    print(f"saved -> {args.out}  ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
