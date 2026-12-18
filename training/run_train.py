"""Colab L4 training launcher for imagejev-thunder (Qwen3-VL-4B-Instruct LoRA).

`--variant rlcd` (or rlcd_log) is RLCD stage 1: the model writes M rationales per
question and is trained on a proper score of its readout after each. See RLCD.md.

`--model Qwen/Qwen3.5-4B` trains the hybrid tower instead. LoRA then also covers its
Gated DeltaNet projections, and two-way steps reach its full-attention layers only, as
H2O-Lightning-4B does. train.py checks once that two-way actually changes the readout.

Wraps `vdm.training.train --variant a2 --routine lightning` with:
- Automatic staging from Google Drive tar shards -> local NVMe SSD (fast DataLoader)
- Automatic inclusion of optional GQA / SNLI-VE replay JSONLs (so GQA >= 0.89 & SNLI-VE >= 0.78)
- Optional `--auto-resume` from the latest `step_*` checkpoint in `--out` on Drive
- L4-safe defaults: `max_pixels=401408` (~632x632 OCR/chart/UI crispness), `batch_size=4`,
  `accum=2` (effective batch 8), `grad_ckpt`, `save_every=500`, `lora_r=16`, `lora_alpha=32`.

Example usage on Colab L4:

    python /content/imagejev-thunder/training/run_train.py \\
        --drive-corpus /content/drive/MyDrive/imagejev-thunder/corpus_v2 \\
        --local-corpus /content/corpus_local \\
        --vdm-code /content/Visual-Jev/code \\
        --out /content/drive/MyDrive/imagejev-thunder/runs/thunder_v1 \\
        --replay-items /content/vdm_root/work/gqa_full/gqa_items.jsonl \\
                       /content/vdm_root/work/other/snli_ve_train.jsonl \\
        --steps 6000
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from training import apply_vdm_overlay

_STEP_RE = re.compile(r"^step_(\d+)$")
_RESUME_RE = re.compile(r"^resume_(\d+)$")


def find_latest_checkpoint(run_dir: str) -> tuple[str | None, int]:
    """Return (checkpoint_dir, cumulative_steps) across base run and any resume_* subdirs."""
    if not os.path.isdir(run_dir):
        return None, 0
    best_path = None
    best_step = 0

    def _scan(base_dir: str, offset: int) -> None:
        nonlocal best_path, best_step
        if not os.path.isdir(base_dir):
            return
        for name in os.listdir(base_dir):
            m = _STEP_RE.match(name)
            if not m:
                continue
            total_step = offset + int(m.group(1))
            cand = os.path.join(base_dir, name)
            if os.path.isfile(os.path.join(cand, "lora", "adapter_config.json")) and total_step > best_step:
                best_step = total_step
                best_path = cand

    _scan(run_dir, 0)
    for name in os.listdir(run_dir):
        rm = _RESUME_RE.match(name)
        if rm:
            _scan(os.path.join(run_dir, name), int(rm.group(1)))
    return best_path, best_step


def ensure_staged(drive_corpus: str, local_corpus: str, workers: int) -> None:
    """Unpack Drive tar shards to local SSD once per Colab session.

    The staged copy is reused only if its stamp names this Drive corpus and the
    same manifest. Otherwise a session that staged corpus_v2 would silently
    train a corpus_v3 run on v2 rows.
    """
    from corpus.stage_from_drive import staged_matches

    if staged_matches(drive_corpus, local_corpus):
        print(f"[STAGE] Reusing already-staged local corpus at {local_corpus}", flush=True)
        return
    if os.path.isfile(os.path.join(local_corpus, "train.jsonl")):
        print(f"[STAGE] {local_corpus} holds another corpus (or predates staging stamps); restaging "
              f"from {drive_corpus}. Images already on disk are kept.", flush=True)
    stager = os.path.join(_REPO_ROOT, "corpus", "stage_from_drive.py")
    cmd = [
        sys.executable,
        "-u",
        stager,
        "--drive",
        drive_corpus,
        "--local",
        local_corpus,
        "--workers",
        str(workers),
    ]
    print("[STAGE] Unpacking Drive shards to local SSD ...", flush=True)
    subprocess.check_call(cmd)


def main() -> None:
    ap = argparse.ArgumentParser(description="Launch imagejev-thunder Lightning training on Colab.")
    ap.add_argument(
        "--drive-corpus",
        required=True,
        help="Built corpus directory on Drive (e.g. /content/drive/MyDrive/imagejev-thunder/corpus_v2)",
    )
    ap.add_argument(
        "--local-corpus",
        default="/content/corpus_local",
        help="Local NVMe SSD staging directory for fast DataLoader reads.",
    )
    ap.add_argument(
        "--vdm-code",
        default="/content/Visual-Jev/code",
        help="Path to Visual-Jev/code containing vdm.training.train.",
    )
    ap.add_argument(
        "--out",
        required=True,
        help="Run output directory on Drive (checkpoints + lightning_manifest.json).",
    )
    ap.add_argument(
        "--replay-items",
        nargs="*",
        default=[],
        help="Optional GQA / SNLI-VE train JSONLs to mix into --train_items.",
    )
    ap.add_argument(
        "--extra-eval-items",
        nargs="*",
        default=[],
        help="Optional additional eval JSONLs (e.g. GQA val / SNLI-VE test) to screen against.",
    )
    ap.add_argument("--variant", default="a2", choices=("a2", "c_ce", "c_ce_perm", "c_brier", "b2", "rlcd", "rlcd_log"))
    ap.add_argument("--rlcd-samples", type=int, default=4, help="RLCD: rationales per question (paper M = 4).")
    ap.add_argument("--rlcd-max-rationale", type=int, default=256, help="RLCD: rationale token cap.")
    ap.add_argument("--rlcd-gen-batch", type=int, default=32, help="RLCD: sequences per generate() call.")
    ap.add_argument("--rlcd-micro", type=int, default=4, help="RLCD: (question, rationale) rows per backward.")
    ap.add_argument("--routine", default="lightning", choices=("lightning", "paper"))
    ap.add_argument("--attention-mode", default="both", choices=("causal", "bidirectional", "both"))
    ap.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument("--steps", type=int, default=6000, help="Total optimizer steps (6000-10000 recommended).")
    ap.add_argument("--batch-size", type=int, default=4, help="Per-step micro-batch size (4 fits L4 with max_pixels=401408).")
    ap.add_argument("--accum", type=int, default=2, help="Gradient accumulation steps (4*2 = effective batch 8).")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=150)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument(
        "--max-pixels",
        type=int,
        default=401408,
        help="Max image pixels (~632x632 = 401408 gives strong OCR/chart/UI reading on L4).",
    )
    ap.add_argument("--save-every", type=int, default=500, help="Save checkpoint to Drive every N steps.")
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--stage-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--init-ckpt",
        default=None,
        help="Explicit checkpoint directory (containing lora/) to initialize/continue from.",
    )
    ap.add_argument(
        "--auto-resume",
        action="store_true",
        help="Automatically continue from the latest step_* checkpoint in --out if present.",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the resolved vdm.training.train command without executing it.",
    )
    args = ap.parse_args()

    if not args.dry_run:
        import torch

        if not torch.cuda.is_available():
            raise SystemExit("No CUDA GPU detected. In Colab: Runtime -> Change runtime type -> L4 GPU.")
        name = torch.cuda.get_device_name(0)
        major, minor = torch.cuda.get_device_capability(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"[GPU] {name} (cc {major}.{minor}, {vram_gb:.1f} GB VRAM)", flush=True)
        if major < 8:
            raise SystemExit("GPU lacks native bfloat16 (compute capability < 8.0). Switch to L4/A100.")
        apply_vdm_overlay(args.vdm_code)
        ensure_staged(args.drive_corpus, args.local_corpus, workers=args.stage_workers)

    train_jsonl = os.path.join(args.local_corpus, "train.jsonl")
    calib_jsonl = os.path.join(args.local_corpus, "calib.jsonl")
    lockbox_jsonl = os.path.join(args.local_corpus, "lockbox.jsonl")

    train_items = [train_jsonl]
    for rp in args.replay_items:
        if os.path.isfile(rp) or args.dry_run:
            train_items.append(rp)
        else:
            print(f"[WARN] Replay file not found, skipping: {rp}", flush=True)

    eval_items = [p for p in [calib_jsonl, *args.extra_eval_items] if os.path.isfile(p) or args.dry_run]
    lockbox_items = [lockbox_jsonl] if (os.path.isfile(lockbox_jsonl) or args.dry_run) else []

    init_ckpt = args.init_ckpt
    steps = args.steps
    train_out = args.out
    resumed_from = 0
    if init_ckpt is None and args.auto_resume:
        found, done_steps = find_latest_checkpoint(args.out)
        if found is not None:
            init_ckpt = found
            remaining = max(0, args.steps - done_steps)
            if remaining == 0:
                print(
                    f"[RESUME] Checkpoint {found} already reached {done_steps}/{args.steps} steps. Done.",
                    flush=True,
                )
                return
            print(
                f"[RESUME] Continuing from {found} ({done_steps} done, {remaining} remaining steps)",
                flush=True,
            )
            steps = remaining
            resumed_from = done_steps
            train_out = os.path.join(args.out, f"resume_{done_steps}")

    os.makedirs(train_out, exist_ok=True)

    cmd = [
        sys.executable,
        "-u",
        "-m",
        "vdm.training.train",
        "--variant",
        args.variant,
        "--routine",
        args.routine,
        "--attention_mode",
        args.attention_mode,
        "--model",
        args.model,
        "--train_items",
        *train_items,
        "--out",
        train_out,
        "--steps",
        str(steps),
        "--batch_size",
        str(args.batch_size),
        "--accum",
        str(args.accum),
        "--lr",
        str(args.lr),
        "--warmup",
        str(args.warmup),
        "--lora_r",
        str(args.lora_r),
        "--lora_alpha",
        str(args.lora_alpha),
        "--lora_dropout",
        str(args.lora_dropout),
        "--max_pixels",
        str(args.max_pixels),
        "--save_every",
        str(args.save_every),
        "--log_every",
        str(args.log_every),
        "--num_workers",
        str(args.num_workers),
        "--seed",
        str(args.seed),
        "--grad_ckpt",
    ]
    if eval_items:
        cmd.extend(["--eval_items", *eval_items])
    if lockbox_items:
        cmd.extend(["--lockbox", *lockbox_items])
    if init_ckpt:
        cmd.extend(["--init_ckpt", init_ckpt])
    if args.variant.startswith("rlcd"):
        cmd.extend([
            "--rlcd_samples", str(args.rlcd_samples),
            "--rlcd_max_rationale", str(args.rlcd_max_rationale),
            "--rlcd_gen_batch", str(args.rlcd_gen_batch),
            "--rlcd_micro", str(args.rlcd_micro),
        ])

    print("[TRAIN CMD]\n  " + " \\\n  ".join(cmd), flush=True)
    if args.dry_run:
        return

    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env.pop("HF_HUB_ENABLE_HF_TRANSFER", None)

    proc = subprocess.Popen(
        cmd,
        cwd=args.vdm_code,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    code = proc.wait()
    if code != 0:
        raise SystemExit(f"vdm.training.train exited with code {code}")
    if resumed_from > 0 and train_out != args.out:
        # Promote final resumed adapter & artifacts to the top-level run directory
        for item_name in ("lora", "heads.pt", "config.json", "lightning_manifest.json", "rules_seal.json"):
            src = os.path.join(train_out, item_name)
            dst = os.path.join(args.out, item_name)
            if os.path.isdir(src):
                shutil.rmtree(dst, ignore_errors=True)
                shutil.copytree(src, dst)
            elif os.path.isfile(src):
                shutil.copy2(src, dst)
    print(f"TRAIN_DONE -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
