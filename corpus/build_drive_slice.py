"""Build the imagejev-thunder multimodal decision training corpus onto Google Drive.

Colab usage (CPU runtime — no GPU required), after mounting Drive:

    python corpus/build_drive_slice.py \\
        --drive /content/drive/MyDrive/imagejev-thunder/corpus_v2 \\
        --profile full

Key features:
- 19 verified Parquet-native Hugging Face sources covering documents, receipts,
  charts, diagrams, tables, mobile/web UI screenshots, counting (no TallyQA),
  spatial verification, visual moderation/safety, and commonsense visual MC.
- Derived 5-point visual clarity/legibility ordinal score items (train-only).
- Optional GQA + SNLI-VE replay import (`--replay-jsonl`) to anchor baseline scores.
- Anti-leakage distractor generation: monotonic ordered `score` scales with
  randomized gold rank, same-template + same-shape distractors, in-document hard
  negatives, and balanced 50/50 `noul` with randomized option order.
- Resumable per-source builds stored as uncompressed `.tar` image shards on Drive
  (zero Drive FUSE small-file throttling).
- Automatic image-content-hash `train` / `calib` / `lockbox` splitting, exact &
  n-gram near-duplicate contamination screening, and full manifest diagnostics.

TextVQA, TallyQA, JevBench, and ImageJevBench are strictly blocked.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
import traceback
from typing import Any

# Allow running both as `python corpus/build_drive_slice.py` and `python -m corpus.build_drive_slice`
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from corpus.audit_and_split import (
    assemble_splits_and_audit,
    is_train_image,
    write_jsonl,
)
from corpus.images import SourceImageStore
from corpus.sources import (
    LEGIBILITY_LIMITS,
    REPLAY_LIMITS,
    SOURCE_REGISTRY,
    BuildContext,
    build_legibility_score,
    import_replay_jsonls,
)

PROFILES = ("smoke", "medium", "full")


def _read_jsonl(path: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _source_done_matches(done_path: str, limit: int, storage_mode: str, seed: int) -> dict[str, Any] | None:
    if not os.path.isfile(done_path):
        return None
    try:
        with open(done_path, encoding="utf-8") as fh:
            meta = json.load(fh)
        if (
            meta.get("limit") == limit
            and meta.get("storage_mode") == storage_mode
            and meta.get("seed") == seed
            and meta.get("rows", 0) > 0
        ):
            return meta
    except Exception:
        return None
    return None


def _write_json_atomic(path: str, payload: Any) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    os.replace(tmp, path)


def _dir_size_bytes(path: str) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            try:
                total += os.path.getsize(os.path.join(root, fn))
            except OSError:
                pass
    return total


def build_one_source(
    source_name: str,
    *,
    sources_root: str,
    stage_root: str,
    limit: int,
    storage_mode: str,
    max_side: int,
    quality: int,
    seed: int,
    streaming: bool,
    force: bool,
) -> dict[str, Any]:
    spec = SOURCE_REGISTRY[source_name]
    dest_dir = os.path.join(sources_root, source_name)
    done_path = os.path.join(dest_dir, "done.json")
    rows_path = os.path.join(dest_dir, "rows.jsonl")

    if not force:
        prev = _source_done_matches(done_path, limit, storage_mode, seed)
        if prev is not None and os.path.isfile(rows_path):
            print(
                f"[SKIP] {source_name:<16} already built ({prev['rows']:,} rows, "
                f"{prev.get('unique_images', 0):,} imgs)",
                flush=True,
            )
            return prev

    # Clean partial artifacts before rebuilding this source
    if os.path.isdir(dest_dir):
        shutil.rmtree(dest_dir)
    os.makedirs(dest_dir, exist_ok=True)

    src_stage = os.path.join(stage_root, source_name)
    if os.path.isdir(src_stage):
        shutil.rmtree(src_stage)
    os.makedirs(src_stage, exist_ok=True)

    t0 = time.time()
    print(f"[BUILD] {source_name:<16} limit={limit:,} ({spec.description})", flush=True)
    with SourceImageStore(
        source_name,
        dest_dir,
        stage_dir=src_stage,
        storage_mode=storage_mode,
        max_side=max_side,
        quality=quality,
    ) as store:
        ctx = BuildContext(
            source=source_name,
            license_name=spec.license_name,
            store=store,
            seed=seed,
            streaming=streaming,
        )
        rows = spec.builder(ctx, limit)
        # Pack ONLY images actually referenced by kept rows (zero Drive waste!)
        ref_paths = {r["image_path"] for r in rows}
        store.finalize(ref_paths)
        n_imgs = store.unique_images
        n_bytes = store.total_bytes
        shards = list(store.shard_files)

    # Re-read final shard list after close()
    shards = sorted(f for f in os.listdir(dest_dir) if f.endswith(".tar"))
    write_jsonl(rows_path, rows)
    elapsed = round(time.time() - t0, 1)
    summary = {
        "source": source_name,
        "rows": len(rows),
        "unique_images": n_imgs,
        "bytes": n_bytes,
        "shards": shards,
        "limit": limit,
        "storage_mode": storage_mode,
        "seed": seed,
        "elapsed_sec": elapsed,
    }
    _write_json_atomic(done_path, summary)
    shutil.rmtree(src_stage, ignore_errors=True)
    print(
        f"[DONE]  {source_name:<16} rows={len(rows):,} imgs={n_imgs:,} "
        f"shards={len(shards)} size={n_bytes / 1e6:.1f}MB ({elapsed}s)",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the imagejev-thunder visual decision corpus onto Google Drive."
    )
    parser.add_argument(
        "--drive",
        required=True,
        help="Destination corpus directory on Google Drive (e.g. /content/drive/MyDrive/imagejev-thunder/corpus_v2)",
    )
    parser.add_argument(
        "--profile",
        choices=PROFILES,
        default="full",
        help="Size profile: smoke (~2k rows), medium (~80k rows), full (~195k rows).",
    )
    parser.add_argument(
        "--sources",
        nargs="*",
        default=None,
        help=f"Subset of sources to build (default: all). Choices: {', '.join(SOURCE_REGISTRY.keys())}",
    )
    parser.add_argument(
        "--limit-override",
        type=int,
        default=0,
        help="Optional uniform per-source row cap overriding the profile table (0 = use profile defaults).",
    )
    parser.add_argument(
        "--storage-mode",
        choices=("tar", "loose"),
        default="tar",
        help="Image storage format on Drive. Use 'tar' (default) to avoid Google Drive FUSE slowdowns.",
    )
    parser.add_argument(
        "--stage-dir",
        default=None,
        help="Local SSD scratch directory for building tar shards before copying to Drive.",
    )
    parser.add_argument("--max-side", type=int, default=1024, help="Max image edge in pixels.")
    parser.add_argument("--jpeg-quality", type=int, default=88, help="JPEG compression quality.")
    parser.add_argument("--seed", type=int, default=0, help="Deterministic RNG and split seed.")
    parser.add_argument(
        "--no-streaming",
        action="store_true",
        help="Download full HF datasets before iterating instead of streaming.",
    )
    parser.add_argument(
        "--no-legibility",
        action="store_true",
        help="Skip deriving 5-point visual clarity/legibility score items.",
    )
    parser.add_argument(
        "--replay-jsonl",
        nargs="*",
        default=[],
        help="Optional existing GQA / SNLI-VE train JSONL files to import into the corpus as replay anchors.",
    )
    parser.add_argument(
        "--eval-jsonl",
        nargs="*",
        default=[],
        help="Optional external eval JSONLs (e.g., GQA val, SNLI-VE test, public ImageJev items) for contamination screening.",
    )
    parser.add_argument("--calib-cap", type=int, default=3000, help="Max calibration split rows.")
    parser.add_argument("--lockbox-cap", type=int, default=4000, help="Max lockbox split rows.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild selected sources even if done.json already exists.",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Log a failed source and keep building remaining sources instead of aborting.",
    )
    parser.add_argument(
        "--merge-only",
        action="store_true",
        help="Skip downloading sources and only re-run splitting/audit/manifest on existing sources/.",
    )
    args = parser.parse_args()

    selected = list(SOURCE_REGISTRY.keys()) if not args.sources else list(args.sources)
    unknown = [s for s in selected if s not in SOURCE_REGISTRY]
    if unknown:
        raise SystemExit(
            f"Unknown source(s): {unknown}. Valid choices: {list(SOURCE_REGISTRY.keys())}"
        )

    os.makedirs(args.drive, exist_ok=True)
    sources_root = os.path.join(args.drive, "sources")
    manifests_root = os.path.join(args.drive, "manifests")
    os.makedirs(sources_root, exist_ok=True)
    os.makedirs(manifests_root, exist_ok=True)

    owns_stage = args.stage_dir is None
    stage_root = args.stage_dir or tempfile.mkdtemp(prefix="imagejev_stage_")
    os.makedirs(stage_root, exist_ok=True)

    source_summaries: dict[str, Any] = {}
    failed_sources: dict[str, str] = {}

    try:
        if not args.merge_only:
            for src in selected:
                spec = SOURCE_REGISTRY[src]
                lim = args.limit_override if args.limit_override > 0 else spec.limits[args.profile]
                try:
                    source_summaries[src] = build_one_source(
                        src,
                        sources_root=sources_root,
                        stage_root=stage_root,
                        limit=lim,
                        storage_mode=args.storage_mode,
                        max_side=args.max_side,
                        quality=args.jpeg_quality,
                        seed=args.seed,
                        streaming=not args.no_streaming,
                        force=args.force,
                    )
                except Exception as exc:
                    msg = f"{type(exc).__name__}: {exc}"
                    print(f"[ERROR] {src}: {msg}", flush=True)
                    traceback.print_exc()
                    failed_sources[src] = msg
                    if not args.continue_on_error:
                        raise

            # Derived 5-point visual legibility ordinal score (strictly train-only parent images!)
            if not args.no_legibility:
                leg_limit = (
                    args.limit_override
                    if args.limit_override > 0
                    else LEGIBILITY_LIMITS[args.profile]
                )
                leg_dir = os.path.join(sources_root, "legibility_score")
                leg_done = os.path.join(leg_dir, "done.json")
                leg_rows_path = os.path.join(leg_dir, "rows.jsonl")
                if not args.force and _source_done_matches(
                    leg_done, leg_limit, args.storage_mode, args.seed
                ) and os.path.isfile(leg_rows_path):
                    print("[SKIP] legibility_score already built", flush=True)
                else:
                    if os.path.isdir(leg_dir):
                        shutil.rmtree(leg_dir)
                    print(f"[BUILD] legibility_score limit={leg_limit:,} (train-only images)", flush=True)
                    leg_rows, leg_stats = build_legibility_score(
                        sources_root,
                        leg_dir,
                        stage_dir=os.path.join(stage_root, "legibility_score"),
                        storage_mode=args.storage_mode,
                        limit=leg_limit,
                        seed=args.seed,
                        train_only_check=lambda pid: is_train_image(pid, seed=args.seed),
                    )
                    write_jsonl(leg_rows_path, leg_rows)
                    leg_stats.update(
                        {
                            "limit": leg_limit,
                            "storage_mode": args.storage_mode,
                            "seed": args.seed,
                            "shards": sorted(f for f in os.listdir(leg_dir) if f.endswith(".tar")),
                        }
                    )
                    _write_json_atomic(leg_done, leg_stats)
                    source_summaries["legibility_score"] = leg_stats
                    print(
                        f"[DONE]  legibility_score rows={len(leg_rows):,} imgs={leg_stats['unique_images']:,}",
                        flush=True,
                    )

            # Optional GQA / SNLI-VE anchor replay import
            if args.replay_jsonl:
                rep_limit = (
                    args.limit_override
                    if args.limit_override > 0
                    else REPLAY_LIMITS[args.profile]
                )
                rep_dir = os.path.join(sources_root, "replay")
                if os.path.isdir(rep_dir):
                    shutil.rmtree(rep_dir)
                print(f"[BUILD] replay limit={rep_limit:,} from {args.replay_jsonl}", flush=True)
                rep_rows, rep_stats = import_replay_jsonls(
                    args.replay_jsonl,
                    rep_dir,
                    stage_dir=os.path.join(stage_root, "replay"),
                    storage_mode=args.storage_mode,
                    limit=rep_limit,
                    seed=args.seed,
                )
                write_jsonl(os.path.join(rep_dir, "rows.jsonl"), rep_rows)
                rep_stats.update(
                    {
                        "limit": rep_limit,
                        "storage_mode": args.storage_mode,
                        "seed": args.seed,
                        "shards": sorted(f for f in os.listdir(rep_dir) if f.endswith(".tar")),
                    }
                )
                _write_json_atomic(os.path.join(rep_dir, "done.json"), rep_stats)
                source_summaries["replay"] = rep_stats
                print(f"[DONE]  replay rows={len(rep_rows):,}", flush=True)

        # Merge every built source under sources/
        all_rows: list[dict[str, Any]] = []
        included_sources: list[str] = []
        for name in sorted(os.listdir(sources_root)):
            rpath = os.path.join(sources_root, name, "rows.jsonl")
            if os.path.isfile(rpath):
                src_rows = _read_jsonl(rpath)
                all_rows.extend(src_rows)
                included_sources.append(name)

        if not all_rows:
            raise SystemExit("No source rows found to assemble.")

        external_eval: list[dict[str, Any]] = []
        for ep in args.eval_jsonl:
            if os.path.isfile(ep):
                external_eval.extend(_read_jsonl(ep))

        print(
            f"\n[ASSEMBLE] Merging {len(all_rows):,} rows across {len(included_sources)} sources "
            f"(external eval screened: {len(external_eval):,}) ...",
            flush=True,
        )
        result = assemble_splits_and_audit(
            all_rows,
            external_eval_rows=external_eval,
            calib_cap=args.calib_cap,
            lockbox_cap=args.lockbox_cap,
            seed=args.seed,
        )

        write_jsonl(os.path.join(manifests_root, "train.jsonl"), result["train"])
        write_jsonl(os.path.join(manifests_root, "calib.jsonl"), result["calib"])
        write_jsonl(os.path.join(manifests_root, "lockbox.jsonl"), result["lockbox"])

        total_disk_bytes = _dir_size_bytes(args.drive)
        manifest = result["manifest"]
        manifest["profile"] = args.profile
        manifest["storage_mode"] = args.storage_mode
        manifest["included_sources"] = included_sources
        manifest["failed_sources"] = failed_sources
        manifest["total_disk_mb"] = round(total_disk_bytes / (1024 * 1024), 2)

        _write_json_atomic(os.path.join(manifests_root, "corpus_manifest.json"), manifest)
        _write_json_atomic(os.path.join(manifests_root, "audit_report.json"), result["audit_report"])

        tr_diag = manifest["splits"]["train"]
        cb_diag = manifest["splits"]["calib"]
        lb_diag = manifest["splits"]["lockbox"]
        print("\n=== CORPUS READY ===", flush=True)
        print(f"Drive dir : {args.drive} ({manifest['total_disk_mb']:.1f} MB)", flush=True)
        print(
            f"Splits    : train={tr_diag['rows']:,} ({tr_diag['unique_parent_images']:,} imgs) | "
            f"calib={cb_diag['rows']:,} | lockbox={lb_diag['rows']:,}",
            flush=True,
        )
        print(f"Train qtype    : {tr_diag['by_qtype']}", flush=True)
        print(f"Train use_case : {tr_diag['by_use_case']}", flush=True)
        print(f"Train noul bal : {tr_diag['noul_gold_balance']}", flush=True)
        print(f"Score quintiles: {tr_diag['score_rank_quintiles']}", flush=True)
        print(f"Audit drops    : {result['audit_report']}", flush=True)
        if failed_sources:
            print(f"WARNING failed sources: {failed_sources}", flush=True)
    finally:
        if owns_stage:
            shutil.rmtree(stage_root, ignore_errors=True)


if __name__ == "__main__":
    main()
