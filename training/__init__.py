"""Training, evaluation, and calibration helpers for imagejev-thunder."""
from __future__ import annotations

import os
import shutil

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def apply_vdm_overlay(vdm_code_dir: str) -> int:
    """Copy the repo's Lightning vdm_overlay/vdm/* onto a cloned Visual-Jev/code tree.

    Upstream `guanxuyu-sv/Visual-Jev` does not include the Lightning extensions
    (--routine lightning, --attention_mode both, --save_every, noul/score prompts,
    or vdm.training.quality.*). Overlaying them here keeps imagejev-thunder
    self-contained on Colab.
    """
    overlay_vdm = os.path.join(_REPO_ROOT, "vdm_overlay", "vdm")
    target_vdm = os.path.join(vdm_code_dir, "vdm")
    if not os.path.isdir(overlay_vdm):
        return 0
    if not os.path.isdir(target_vdm):
        raise SystemExit(f"Expected Visual-Jev package at {target_vdm}; clone Visual-Jev first.")
    copied = 0
    for root, _, files in os.walk(overlay_vdm):
        rel = os.path.relpath(root, overlay_vdm)
        dst_dir = target_vdm if rel == "." else os.path.join(target_vdm, rel)
        os.makedirs(dst_dir, exist_ok=True)
        for fn in files:
            if fn.endswith(".pyc"):
                continue
            shutil.copy2(os.path.join(root, fn), os.path.join(dst_dir, fn))
            copied += 1
    print(f"[OVERLAY] Synced {copied} Lightning vdm files into {target_vdm}", flush=True)
    return copied
