"""Fast Colab training unstager: unpack Drive tar shards onto local NVMe SSD.

Why this exists:
Reading 100k+ individual JPEGs directly from `/content/drive/MyDrive` over Google
Drive FUSE starves an L4 GPU. Sequentially unpacking ~250MB `.tar` shards onto
Colab's local SSD (`/content/corpus_local`) takes ~30-60 seconds once per session
and lets `vdm.training.train` run at full GPU speed with valid absolute paths.

Usage on Colab (before launching `vdm.training.train`):

    python corpus/stage_from_drive.py \\
        --drive /content/drive/MyDrive/imagejev-thunder/corpus_v2 \\
        --local /content/corpus_local
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import tarfile
import time


def _extract_tar(args: tuple[str, str]) -> tuple[str, int]:
    tar_path, images_root = args
    count = 0
    with tarfile.open(tar_path, "r") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            # Prevent path traversal
            norm = os.path.normpath(member.name).replace("\\", "/")
            if norm.startswith("..") or os.path.isabs(norm):
                continue
            out_path = os.path.join(images_root, norm.replace("/", os.sep))
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            if not (os.path.isfile(out_path) and os.path.getsize(out_path) > 0):
                src = tf.extractfile(member)
                if src is not None:
                    with open(out_path, "wb") as dst:
                        shutil.copyfileobj(src, dst)
            count += 1
    return os.path.basename(tar_path), count


def _copy_loose_images(src_images_dir: str, images_root: str) -> int:
    count = 0
    for root, _, files in os.walk(src_images_dir):
        for fn in files:
            src_p = os.path.join(root, fn)
            rel = os.path.relpath(src_p, src_images_dir)
            dst_p = os.path.join(images_root, rel)
            os.makedirs(os.path.dirname(dst_p), exist_ok=True)
            if not os.path.isfile(dst_p):
                shutil.copy2(src_p, dst_p)
            count += 1
    return count


def _rewrite_manifest(
    src_jsonl: str,
    dst_jsonl: str,
    images_root: str,
    *,
    verify: bool = True,
) -> tuple[int, int]:
    kept = 0
    missing = 0
    os.makedirs(os.path.dirname(dst_jsonl) or ".", exist_ok=True)
    with open(src_jsonl, encoding="utf-8") as fin, open(dst_jsonl, "w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            rel = str(row["image_path"]).lstrip("/\\")
            abs_img = os.path.join(images_root, rel.replace("/", os.sep))
            if verify and not os.path.isfile(abs_img):
                missing += 1
                continue
            row["image_path"] = abs_img
            # Also resolve parent_image_path if it points to a relative image path
            p_rel = str(row.get("parent_image_path") or rel).lstrip("/\\")
            p_abs = os.path.join(images_root, p_rel.replace("/", os.sep))
            row["parent_image_path"] = p_abs if os.path.isfile(p_abs) else abs_img
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            kept += 1
    return kept, missing


STAMP = "STAGED_FROM.json"


def corpus_stamp(drive: str) -> dict[str, str]:
    """Which built corpus a staged copy came from: its Drive path and manifest hash."""
    man = os.path.join(drive, "manifests", "corpus_manifest.json")
    digest = hashlib.sha256(open(man, "rb").read()).hexdigest() if os.path.isfile(man) else ""
    return {"drive": os.path.abspath(drive).rstrip("/\\"), "corpus_manifest_sha256": digest}


def staged_matches(drive: str, local: str) -> bool:
    path = os.path.join(local, STAMP)
    if not os.path.isfile(path):
        return False
    try:
        return json.load(open(path, encoding="utf-8")) == corpus_stamp(drive)
    except Exception:
        return False


def source_dirs_of(drive: str) -> list[str]:
    """Every source directory a corpus draws on (data v3 reuses corpus_v2's sources/ in place)."""
    roots_file = os.path.join(drive, "manifests", "source_roots.json")
    if os.path.isfile(roots_file):
        with open(roots_file, encoding="utf-8") as fh:
            return [d for _, d in sorted(json.load(fh)["sources"].items())]
    sources_dir = os.path.join(drive, "sources")
    return [os.path.join(sources_dir, n) for n in sorted(os.listdir(sources_dir))
            if os.path.isdir(os.path.join(sources_dir, n))]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage Drive tar-sharded corpus onto Colab local SSD for fast training."
    )
    parser.add_argument("--drive", required=True, help="Drive corpus root (contains sources/ and manifests/)")
    parser.add_argument("--local", required=True, help="Local SSD directory (e.g. /content/corpus_local)")
    parser.add_argument("--workers", type=int, default=4, help="Parallel tar extraction workers.")
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="Skip checking that every rewritten image_path exists on disk.",
    )
    args = parser.parse_args()

    t0 = time.time()
    manifests_dir = os.path.join(args.drive, "manifests")
    images_root = os.path.join(args.local, "images")
    os.makedirs(images_root, exist_ok=True)
    stamp_path = os.path.join(args.local, STAMP)
    if os.path.isfile(stamp_path):
        os.remove(stamp_path)          # a half-finished restage must not look complete

    tar_jobs: list[tuple[str, str]] = []
    loose_count = 0
    for sdir in source_dirs_of(args.drive):
        if not os.path.isdir(sdir):
            raise SystemExit(f"source directory {sdir} listed by the corpus is missing")
        tars = sorted(f for f in os.listdir(sdir) if f.endswith(".tar"))
        for tf in tars:
            tar_jobs.append((os.path.join(sdir, tf), images_root))
        loose_dir = os.path.join(sdir, "images")
        if os.path.isdir(loose_dir):
            loose_count += _copy_loose_images(loose_dir, images_root)

    extracted = 0
    if tar_jobs:
        print(f"Extracting {len(tar_jobs)} tar shards to {images_root} ...", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
            for shard_name, cnt in ex.map(_extract_tar, tar_jobs):
                extracted += cnt
                print(f"  unpacked {shard_name}: {cnt:,} images", flush=True)

    print(
        f"Images staged: {extracted + loose_count:,} in {time.time() - t0:.1f}s",
        flush=True,
    )

    for split in ("train", "calib", "lockbox", "lockbox_frozen"):
        src_j = os.path.join(manifests_dir, f"{split}.jsonl")
        dst_stale = os.path.join(args.local, f"{split}.jsonl")
        if not os.path.isfile(src_j):
            if os.path.isfile(dst_stale):
                os.remove(dst_stale)   # left over from another corpus
            continue
        dst_j = os.path.join(args.local, f"{split}.jsonl")
        kept, missing = _rewrite_manifest(
            src_j, dst_j, images_root, verify=not args.skip_verify
        )
        print(f"Manifest {split:<7}: {kept:,} rows -> {dst_j} (missing={missing})", flush=True)
        if missing > 0:
            raise SystemExit(
                f"ERROR: {missing} rows in {split}.jsonl had missing images after staging!"
            )

    for meta_file in ("corpus_manifest.json", "audit_report.json"):
        src_m = os.path.join(manifests_dir, meta_file)
        if os.path.isfile(src_m):
            shutil.copy2(src_m, os.path.join(args.local, meta_file))
    with open(stamp_path, "w", encoding="utf-8") as fh:
        json.dump(corpus_stamp(args.drive), fh, indent=2)

    print(
        f"\nSTAGE_DONE in {time.time() - t0:.1f}s\n"
        f"Example training call:\n"
        f"  python -m vdm.training.train \\\n"
        f"    --variant a2 --routine lightning \\\n"
        f"    --train_items {os.path.join(args.local, 'train.jsonl')} \\\n"
        f"    --eval_items {os.path.join(args.local, 'calib.jsonl')} \\\n"
        f"    --lockbox {os.path.join(args.local, 'lockbox.jsonl')} \\\n"
        f"    --steps 6000 --batch_size 4 --accum 2 --grad_ckpt --max_pixels 401408 \\\n"
        f"    --save_every 500 --out /content/drive/MyDrive/imagejev-thunder/runs/v2_a2_lightning",
        flush=True,
    )


if __name__ == "__main__":
    main()
