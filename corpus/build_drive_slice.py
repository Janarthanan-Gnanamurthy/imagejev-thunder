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

Data v3 (LIGHTNING_PLAN.md Phase C) reuses the built v2 sources read-only and
adds SNLI-VE claims, GQA replay, counting and three task families:

    python corpus/build_drive_slice.py --preset v3 \\
        --drive /content/drive/MyDrive/imagejev-thunder/corpus_v3 \\
        --reuse-sources /content/drive/MyDrive/imagejev-thunder/corpus_v2/sources \\
        --freeze-lockbox /content/drive/MyDrive/imagejev-thunder/corpus_v2/manifests/lockbox.jsonl \\
        --stage-dir /content/tmp_stage --continue-on-error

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
from corpus.heldout_images import (
    DEFAULT_MAX_BITS,
    HELDOUT_SETS,
    PHOTO_SOURCES,
    build_heldout_index,
    hash_source_images,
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
from corpus.sources_v3 import V3_REGISTRY

PROFILES = ("smoke", "medium", "full")
REGISTRY = {**SOURCE_REGISTRY, **V3_REGISTRY}

# Shapes the paper gates are scored in: SNLI-VE claims and GQA's option counts.
GATE_SHAPES = ["claim|k=3", "choice|k=2", "choice|k=3", "choice|k=4", "choice|k=5", "choice|k=6", "choice|k=8"]

# v2 reproduces corpus_v2. v3: every source, a 5% calib share capped at 8,000
# rows with at least 300 per (qtype, K) shape, and the photo screen on. The
# calib cap is 8k, not the plan's 20k: scoring costs ~0.18 L4-seconds a row, so
# 20k would add about an hour of L4 to every eval, and 300 rows a shape already
# pins a temperature.
PRESETS = {
    "v2": {"sources": list(SOURCE_REGISTRY), "calib_frac": 0.025, "calib_cap": 3000,
           "calib_shape_floor": 0, "screen_benchmarks": [], "photo_screen": False},
    "v3": {"sources": list(REGISTRY), "calib_frac": 0.05, "calib_cap": 8000,
           "calib_shape_floor": 300, "screen_benchmarks": list(HELDOUT_SETS), "photo_screen": True},
}


def _read_jsonl(path: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _source_done_matches(
    done_path: str, limit: int, storage_mode: str, seed: int, max_side: int = 1024, quality: int = 88
) -> dict[str, Any] | None:
    if not os.path.isfile(done_path):
        return None
    try:
        with open(done_path, encoding="utf-8") as fh:
            meta = json.load(fh)
        # corpus_v2 done.json files predate max_side/quality; they were built at 1024 / q88.
        if (
            meta.get("limit") == limit
            and meta.get("storage_mode") == storage_mode
            and meta.get("seed") == seed
            and meta.get("max_side", 1024) == max_side
            and meta.get("jpeg_quality", 88) == quality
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
    download_dir: str = "",
) -> dict[str, Any]:
    spec = REGISTRY[source_name]
    dest_dir = os.path.join(sources_root, source_name)
    done_path = os.path.join(dest_dir, "done.json")
    rows_path = os.path.join(dest_dir, "rows.jsonl")

    if not force:
        prev = _source_done_matches(done_path, limit, storage_mode, seed, max_side, quality)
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
            download_dir=download_dir,
        )
        rows = spec.builder(ctx, limit)
        if not rows:
            # No done.json, so the next run retries instead of skipping an empty source.
            raise RuntimeError(f"{source_name}: builder returned 0 rows")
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
        "max_side": max_side,
        "jpeg_quality": quality,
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


def _find_built(name: str, roots: list[str]) -> str | None:
    """First root holding a finished build of `name` (done.json + rows.jsonl)."""
    for root in roots:
        d = os.path.join(root, name)
        if os.path.isfile(os.path.join(d, "done.json")) and os.path.isfile(os.path.join(d, "rows.jsonl")):
            return d
    return None


def _photo_hashes(rows: list[dict[str, Any]], source_dirs: dict[str, str], cache_dir: str) -> dict[str, Any]:
    wanted: dict[str, set[str]] = {}
    for r in rows:
        # Derived legibility tiers are not hashed (blur moves the hash); they follow
        # their parent image instead (`derived_from_dropped` in the screen report).
        if r.get("source") in PHOTO_SOURCES:
            src_dir_name = str(r["image_path"]).split("/", 1)[0]
            wanted.setdefault(src_dir_name, set()).add(str(r["image_path"]))
    out: dict[str, Any] = {}
    for name, paths in sorted(wanted.items()):
        sdir = source_dirs.get(name)
        if sdir is None:
            print(f"  [SCREEN] no built directory for {name}; its photos are not screened", flush=True)
            continue
        out.update(hash_source_images(sdir, paths, cache_path=os.path.join(cache_dir, f"dhash_{name}.npz")))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the imagejev-thunder visual decision corpus onto Google Drive."
    )
    parser.add_argument(
        "--drive",
        required=True,
        help="Destination corpus directory on Google Drive (e.g. /content/drive/MyDrive/imagejev-thunder/corpus_v2)",
    )
    parser.add_argument("--preset", choices=sorted(PRESETS), default="v2",
                        help="v2 reproduces corpus_v2; v3 adds claims, GQA replay, counting, a larger calib and the photo screen.")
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
        help=f"Subset of sources to build (default: the preset's). Choices: {', '.join(REGISTRY.keys())}",
    )
    parser.add_argument(
        "--reuse-sources",
        nargs="*",
        default=[],
        help="Read-only sources/ directories of earlier builds (e.g. corpus_v2/sources). A source built "
             "there is merged as is instead of rebuilt, and staging reads its shards from there.",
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
    parser.add_argument("--download-dir", default=None,
                        help="Local SSD cache for whole-file downloads (Flickr30k zip, GQA shards). Default <stage-dir>/_downloads.")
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
    parser.add_argument("--calib-cap", type=int, default=None, help="Max calibration split rows (preset default).")
    parser.add_argument("--calib-frac", type=float, default=None, help="Share of the image-hash range used for calib (preset default).")
    parser.add_argument("--calib-shape-floor", type=int, default=None,
                        help="Calib rows reserved per (qtype, K) shape before the rest of the cap (preset default).")
    parser.add_argument("--lockbox-cap", type=int, default=4000, help="Max lockbox split rows (without --freeze-lockbox).")
    parser.add_argument("--freeze-lockbox", default=None,
                        help="An earlier lockbox.jsonl to keep verbatim (scores on it stay comparable). New sources add "
                             "up to --lockbox-new-cap rows next to it.")
    parser.add_argument("--lockbox-new-cap", type=int, default=2000)
    parser.add_argument("--allow-frozen-missing", action="store_true",
                        help="Proceed when frozen lockbox rows are not in this build (their sources were rebuilt).")
    parser.add_argument("--screen-benchmarks", nargs="*", default=None, choices=list(HELDOUT_SETS),
                        help="Benchmark photo sets to screen out of train and calib (preset default).")
    parser.add_argument("--no-photo-screen", action="store_true", help="Skip the cross-source photo screen.")
    parser.add_argument("--photo-max-bits", type=int, default=DEFAULT_MAX_BITS)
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

    preset = PRESETS[args.preset]
    calib_cap = preset["calib_cap"] if args.calib_cap is None else args.calib_cap
    calib_frac = preset["calib_frac"] if args.calib_frac is None else args.calib_frac
    shape_floor = preset["calib_shape_floor"] if args.calib_shape_floor is None else args.calib_shape_floor
    benchmarks = preset["screen_benchmarks"] if args.screen_benchmarks is None else args.screen_benchmarks
    photo_screen = preset["photo_screen"] and not args.no_photo_screen

    selected = list(preset["sources"]) if not args.sources else list(args.sources)
    unknown = [s for s in selected if s not in REGISTRY]
    if unknown:
        raise SystemExit(f"Unknown source(s): {unknown}. Valid choices: {list(REGISTRY.keys())}")

    os.makedirs(args.drive, exist_ok=True)
    sources_root = os.path.join(args.drive, "sources")
    manifests_root = os.path.join(args.drive, "manifests")
    cache_root = os.path.join(args.drive, "cache")
    os.makedirs(sources_root, exist_ok=True)
    os.makedirs(manifests_root, exist_ok=True)
    reuse_roots = [os.path.abspath(p) for p in args.reuse_sources]
    for p in reuse_roots:
        if not os.path.isdir(p):
            raise SystemExit(f"--reuse-sources {p} is not a directory")
        if os.path.abspath(p) == os.path.abspath(sources_root):
            raise SystemExit("--reuse-sources must not be this build's own sources/ directory")

    owns_stage = args.stage_dir is None
    stage_root = args.stage_dir or tempfile.mkdtemp(prefix="imagejev_stage_")
    os.makedirs(stage_root, exist_ok=True)
    download_dir = args.download_dir or os.path.join(stage_root, "_downloads")

    source_summaries: dict[str, Any] = {}
    failed_sources: dict[str, str] = {}
    reused: dict[str, str] = {}

    try:
        if not args.merge_only:
            for src in selected:
                spec = REGISTRY[src]
                if not args.force:
                    hit = _find_built(src, reuse_roots)
                    if hit is not None and _find_built(src, [sources_root]) is None:
                        reused[src] = hit
                        print(f"[REUSE] {src:<16} from {hit}", flush=True)
                        continue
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
                        download_dir=download_dir,
                    )
                except Exception as exc:
                    msg = f"{type(exc).__name__}: {exc}"
                    print(f"[ERROR] {src}: {msg}", flush=True)
                    traceback.print_exc()
                    failed_sources[src] = msg
                    if not args.continue_on_error:
                        raise

            # Derived 5-point visual legibility ordinal score (strictly train-only parent images!)
            leg_reused = None if args.force else _find_built("legibility_score", reuse_roots)
            if leg_reused is not None and _find_built("legibility_score", [sources_root]) is None:
                reused["legibility_score"] = leg_reused
                print(f"[REUSE] legibility_score  from {leg_reused}", flush=True)
            elif not args.no_legibility:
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
                        train_only_check=lambda pid: is_train_image(pid, seed=args.seed, calib_frac=calib_frac),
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

        # Merge: this build's sources first, then reused roots for names not built here.
        # From reused trees only the selected sources (and the derived legibility tiers) come in.
        reusable = set(selected) | (set() if args.no_legibility else {"legibility_score"})
        source_dirs: dict[str, str] = {}
        for root in [sources_root, *reuse_roots]:
            for name in sorted(os.listdir(root)):
                d = os.path.join(root, name)
                if name in source_dirs or not os.path.isfile(os.path.join(d, "rows.jsonl")):
                    continue
                if root != sources_root and name not in reusable:
                    continue
                source_dirs[name] = d
        all_rows: list[dict[str, Any]] = []
        included_sources: list[str] = []
        for name in sorted(source_dirs):
            src_rows = _read_jsonl(os.path.join(source_dirs[name], "rows.jsonl"))
            all_rows.extend(src_rows)
            included_sources.append(name)

        if not all_rows:
            raise SystemExit("No source rows found to assemble.")

        external_eval: list[dict[str, Any]] = []
        for ep in args.eval_jsonl:
            if os.path.isfile(ep):
                external_eval.extend(_read_jsonl(ep))

        frozen_rows = None
        if args.freeze_lockbox:
            frozen_rows = _read_jsonl(args.freeze_lockbox)
            print(f"[FREEZE] keeping {len(frozen_rows):,} lockbox rows from {args.freeze_lockbox}", flush=True)

        photo_hashes = None
        bench_index = None
        bench_counts: dict[str, int] = {}
        if photo_screen:
            print("[SCREEN] hashing photo-source images (cached per source) ...", flush=True)
            photo_hashes = _photo_hashes(all_rows + list(frozen_rows or []), source_dirs, cache_root)
            if benchmarks:
                bench_index, bench_counts = build_heldout_index(benchmarks, download_dir, cache_root)

        print(
            f"\n[ASSEMBLE] Merging {len(all_rows):,} rows across {len(included_sources)} sources "
            f"(external eval screened: {len(external_eval):,}) ...",
            flush=True,
        )
        result = assemble_splits_and_audit(
            all_rows,
            external_eval_rows=external_eval,
            calib_cap=calib_cap,
            lockbox_cap=args.lockbox_cap,
            seed=args.seed,
            calib_frac=calib_frac,
            calib_shape_floor=shape_floor,
            frozen_lockbox_rows=frozen_rows,
            lockbox_new_cap=args.lockbox_new_cap,
            photo_hashes=photo_hashes,
            benchmark_index=bench_index,
            photo_max_bits=args.photo_max_bits,
            required_shapes=GATE_SHAPES if args.preset == "v3" else [],
        )
        freeze = result["audit_report"].get("lockbox_freeze") or {}
        if freeze.get("frozen_missing_from_build") and not args.allow_frozen_missing:
            raise SystemExit(
                f"{freeze['frozen_missing_from_build']} frozen lockbox rows are not in this build "
                f"(e.g. {freeze['frozen_missing_examples']}). Their sources were rebuilt or not reused, so the "
                f"frozen lockbox would not match its images. Reuse the original sources or pass --allow-frozen-missing."
            )

        write_jsonl(os.path.join(manifests_root, "train.jsonl"), result["train"])
        write_jsonl(os.path.join(manifests_root, "calib.jsonl"), result["calib"])
        write_jsonl(os.path.join(manifests_root, "lockbox.jsonl"), result["lockbox"])
        if result.get("lockbox_frozen") is not None:
            write_jsonl(os.path.join(manifests_root, "lockbox_frozen.jsonl"), result["lockbox_frozen"])
        _write_json_atomic(
            os.path.join(manifests_root, "source_roots.json"),
            {"sources": {name: os.path.abspath(d) for name, d in sorted(source_dirs.items())}},
        )

        total_disk_bytes = _dir_size_bytes(args.drive)
        manifest = result["manifest"]
        manifest["preset"] = args.preset
        manifest["profile"] = args.profile
        manifest["storage_mode"] = args.storage_mode
        manifest["included_sources"] = included_sources
        manifest["reused_sources"] = reused
        manifest["benchmark_photos_screened"] = bench_counts
        manifest["failed_sources"] = failed_sources
        manifest["total_disk_mb"] = round(total_disk_bytes / (1024 * 1024), 2)

        _write_json_atomic(os.path.join(manifests_root, "corpus_manifest.json"), manifest)
        _write_json_atomic(os.path.join(manifests_root, "audit_report.json"), result["audit_report"])

        tr_diag = manifest["splits"]["train"]
        cb_diag = manifest["splits"]["calib"]
        lb_diag = manifest["splits"]["lockbox"]
        print("\n=== CORPUS READY ===", flush=True)
        print(f"Drive dir : {args.drive} ({manifest['total_disk_mb']:.1f} MB, preset {args.preset})", flush=True)
        print(
            f"Splits    : train={tr_diag['rows']:,} ({tr_diag['unique_parent_images']:,} imgs) | "
            f"calib={cb_diag['rows']:,} | lockbox={lb_diag['rows']:,}"
            + (f" (frozen {freeze.get('frozen_rows', 0):,} + new {freeze.get('new_rows', 0):,})" if freeze else ""),
            flush=True,
        )
        print(f"Train qtype    : {tr_diag['by_qtype']}", flush=True)
        print(f"Train use_case : {tr_diag['by_use_case']}", flush=True)
        print(f"Train noul bal : {tr_diag['noul_gold_balance']}", flush=True)
        print(f"Score quintiles: {tr_diag['score_rank_quintiles']}", flush=True)
        ss = manifest["shape_support"]
        print(f"\nShape support (train / calib / lockbox), calib needs >= {ss['min_support']}:", flush=True)
        for shape, c in ss["by_shape"].items():
            flag = "  <- calib gap" if shape in ss["calib_gaps"] else ""
            gate = "  [gate]" if shape in ss["required"] else ""
            print(f"  {shape:<14} {c.get('train', 0):>7,} {c.get('calib', 0):>6,} {c.get('lockbox', 0):>6,}{gate}{flag}", flush=True)
        ps = result["audit_report"].get("photo_screen")
        if ps:
            print(f"\nPhoto screen   : {ps}", flush=True)
        print(f"Audit drops    : { {k: v for k, v in result['audit_report'].items() if k != 'photo_screen'} }", flush=True)
        if ss["calib_gaps"]:
            print(f"WARNING calib shapes below {ss['min_support']} rows: {ss['calib_gaps']}", flush=True)
        if failed_sources:
            print(f"WARNING failed sources: {failed_sources}", flush=True)
    finally:
        if owns_stage:
            shutil.rmtree(stage_root, ignore_errors=True)


if __name__ == "__main__":
    main()
