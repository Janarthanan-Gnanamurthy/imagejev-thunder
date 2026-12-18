"""Perceptual photo screen: keep held-out and benchmark photos out of training.

Content-hash ids (`{source}_{sha1}`) catch byte-identical images inside one
source only. The same COCO, Visual Genome or Flickr30k photo reaches the corpus
through several datasets (VQAv2, A-OKVQA, Visual7W, VSR, GQA, COCO-QA, SNLI-VE)
with different bytes. It then gets a different id in each source and lands in a
split by its own hash, so one photo can sit in train under one source and in
the lockbox under another. The paper benchmarks are the same photo pools: GQA
val is Visual Genome, TallyQA is COCO + Visual Genome, SNLI-VE is Flickr30k.

A 256-bit difference hash (16 x 16 horizontal gradients of a grey thumbnail)
survives re-encoding and resizing, so it finds a photo again across sources and
against the benchmark images. Only natural-photo sources are hashed. Synthetic
charts, CLEVR scenes and document scans share layouts, and a thumbnail hash
would match unrelated images there.
"""
from __future__ import annotations

import glob
import hashlib
import io
import json
import os
import tarfile
import zipfile
from typing import Any, Iterable, Iterator

import numpy as np
from PIL import Image

# Sources whose images are natural photos from shared pools (COCO, Visual Genome,
# Flickr30k). Everything else is synthetic, a chart, a document or a screenshot.
PHOTO_SOURCES = frozenset(
    {"aokvqa", "vqav2", "vqav2_count", "visual7w", "vsr", "gqa", "snli_ve", "cocoqa"}
)

# Out of 256 bits, measured on 300 Flickr30k photos. The same photo after
# re-encoding (448/1024/2048 px, JPEG q60-95, PNG, a third of the size) stayed
# at or below 30 bits, and a 2% border crop averaged 30. The nearest *different*
# photo was 71 bits away (median nearest neighbour 99). 40 sits between the two.
DEFAULT_MAX_BITS = 40
HASH_BYTES = 32

_POP8 = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1).astype(np.uint16)


def dhash256(raw: Any) -> np.ndarray | None:
    """32-byte difference hash of an image given as bytes, a path or a PIL image."""
    try:
        if isinstance(raw, Image.Image):
            im = raw
        elif isinstance(raw, (bytes, bytearray, memoryview)):
            im = Image.open(io.BytesIO(bytes(raw)))
        else:
            im = Image.open(raw)
        try:
            im.draft("L", (68, 64))      # DCT downscale for JPEGs: fast, same thumbnail
        except Exception:
            pass
        im = im.convert("L").resize((17, 16), Image.Resampling.LANCZOS)
        px = np.asarray(im, dtype=np.int16)
        bits = (px[:, 1:] > px[:, :-1]).reshape(-1)
        return np.packbits(bits)
    except Exception:
        return None


class HashIndex:
    """Reference hashes with a blockwise nearest-distance query."""

    def __init__(self, hashes: np.ndarray | None = None, labels: list[str] | None = None) -> None:
        self.hashes = np.zeros((0, HASH_BYTES), dtype=np.uint8) if hashes is None else np.asarray(hashes, dtype=np.uint8)
        self.labels = list(labels or [""] * len(self.hashes))

    def __len__(self) -> int:
        return len(self.hashes)

    def extend(self, hashes: np.ndarray, labels: Iterable[str]) -> None:
        hashes = np.asarray(hashes, dtype=np.uint8).reshape(-1, HASH_BYTES)
        self.hashes = np.concatenate([self.hashes, hashes], axis=0)
        self.labels.extend(labels)

    def nearest(self, queries: np.ndarray, block: int = 64) -> tuple[np.ndarray, np.ndarray]:
        """(min Hamming distance, index of the closest reference) per query row."""
        q = np.asarray(queries, dtype=np.uint8).reshape(-1, HASH_BYTES)
        dist = np.full(len(q), 10_000, dtype=np.int32)
        arg = np.full(len(q), -1, dtype=np.int64)
        if not len(self.hashes) or not len(q):
            return dist, arg
        use_u64 = hasattr(np, "bitwise_count")
        # Word-major layout: one contiguous [n_ref] row per word, summed word by word.
        # Reducing over a short trailing axis (.sum(-1) on [b, n_ref, 4]) was 40% of the time.
        if use_u64:
            ref_w = np.ascontiguousarray(self.hashes.view(np.uint64).T)          # [4, n_ref]
            q_w = q.view(np.uint64)
        else:
            ref_w = np.ascontiguousarray(self.hashes.T)                           # [32, n_ref]
            q_w = q
        for s in range(0, len(q), block):
            qb = q_w[s:s + block]
            d = np.zeros((len(qb), ref_w.shape[1]), dtype=np.uint16)
            for w in range(ref_w.shape[0]):
                x = qb[:, w, None] ^ ref_w[w][None, :]
                d += np.bitwise_count(x) if use_u64 else _POP8[x]
            a = d.argmin(1)
            arg[s:s + block] = a
            dist[s:s + block] = d[np.arange(len(d)), a]
        return dist, arg


def save_hashes(path: str, keys: list[str], hashes: np.ndarray, signature: str = "") -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, keys=np.asarray(keys, dtype=object), hashes=np.asarray(hashes, dtype=np.uint8),
                        signature=np.asarray(signature))
    os.replace(tmp, path)


def load_hashes(path: str, signature: str | None = None) -> tuple[list[str], np.ndarray] | None:
    if not os.path.isfile(path):
        return None
    try:
        z = np.load(path, allow_pickle=True)
        if signature is not None and str(z["signature"]) != signature:
            return None
        return [str(k) for k in z["keys"]], np.asarray(z["hashes"], dtype=np.uint8).reshape(-1, HASH_BYTES)
    except Exception:
        return None


def _hash_many(items: Iterator[tuple[str, Any]]) -> tuple[list[str], np.ndarray, int]:
    keys, out, failed = [], [], 0
    for key, raw in items:
        h = dhash256(raw)
        if h is None:
            failed += 1
            continue
        keys.append(key)
        out.append(h)
    arr = np.stack(out) if out else np.zeros((0, HASH_BYTES), dtype=np.uint8)
    return keys, arr, failed


# ---------------------------------------------------------------------------
# Corpus images (tar shards or loose files under a built source directory)
# ---------------------------------------------------------------------------
def source_signature(source_dir: str) -> str:
    done = os.path.join(source_dir, "done.json")
    if not os.path.isfile(done):
        return ""
    return hashlib.sha1(open(done, "rb").read()).hexdigest()


def hash_source_images(source_dir: str, wanted: set[str], cache_path: str | None = None,
                       log=print) -> dict[str, np.ndarray]:
    """rel_path -> hash for the wanted images of one built source, cached per done.json."""
    sig = source_signature(source_dir)
    have: dict[str, np.ndarray] = {}
    if cache_path:
        cached = load_hashes(cache_path, signature=sig)
        if cached is not None:
            have = dict(zip(cached[0], cached[1]))
    todo = set(wanted) - set(have)
    if todo:
        def _iter() -> Iterator[tuple[str, bytes]]:
            for tar_path in sorted(glob.glob(os.path.join(source_dir, "*.tar"))):
                with tarfile.open(tar_path, "r") as tf:
                    for m in tf:
                        if m.isfile() and m.name in todo:
                            fh = tf.extractfile(m)
                            if fh is not None:
                                yield m.name, fh.read()
            loose = os.path.join(source_dir, "images")
            if os.path.isdir(loose):
                for rel in todo:
                    p = os.path.join(loose, rel.replace("/", os.sep))
                    if os.path.isfile(p):
                        yield rel, open(p, "rb").read()

        keys, arr, failed = _hash_many(_iter())
        have.update(zip(keys, arr))
        log(f"  [SCREEN] hashed {len(keys):,} images in {os.path.basename(source_dir)}"
            + (f" ({failed} unreadable)" if failed else ""))
        if cache_path:
            ks = sorted(have)
            save_hashes(cache_path, ks, np.stack([have[k] for k in ks]) if ks else np.zeros((0, HASH_BYTES), np.uint8), sig)
    return {k: have[k] for k in wanted if k in have}


# ---------------------------------------------------------------------------
# Benchmark photo sets (never trained on; hashed only to screen them out)
# ---------------------------------------------------------------------------
# Bump a set's signature when what it hashes changes, so a stale cache on Drive is
# rebuilt. gqa_val's first cache (unsigned) also held 10,308 GQA train photos.
HELDOUT_CACHE_SIGNATURES = {"gqa_val": "val+testdev:v2"}

HELDOUT_SETS = ("gqa_val", "snli_ve_eval", "tallyqa")


def _hf_download(repo: str, filename: str, download_dir: str) -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo, filename, repo_type="dataset", local_dir=os.path.join(download_dir, repo.replace("/", "__")))


def _hf_snapshot(repo: str, patterns: list[str], download_dir: str) -> str:
    from huggingface_hub import snapshot_download

    return snapshot_download(repo, repo_type="dataset", allow_patterns=patterns,
                             local_dir=os.path.join(download_dir, repo.replace("/", "__")))


def _parquet_images(files: list[str], id_cols: tuple[str, ...] = ("id", "imageId", "image_id")) -> Iterator[tuple[str, bytes]]:
    import pyarrow.parquet as pq

    n = 0
    for f in sorted(files):
        pf = pq.ParquetFile(f)
        names = pf.schema_arrow.names
        img_col = "image" if "image" in names else next((c for c in names if "image" in c.lower() and c not in id_cols), None)
        id_col = next((c for c in id_cols if c in names), None)
        if img_col is None:
            continue
        cols = [img_col] + ([id_col] if id_col else [])
        for batch in pf.iter_batches(batch_size=128, columns=cols):
            d = batch.to_pydict()
            for i, img in enumerate(d[img_col]):
                raw = img.get("bytes") if isinstance(img, dict) else img
                if raw:
                    key = str(d[id_col][i]) if id_col else f"{os.path.basename(f)}:{n}"
                    n += 1
                    yield key, raw


def flickr_zip_members(zip_path: str) -> dict[str, str]:
    """Flickr30K id -> zip member name."""
    with zipfile.ZipFile(zip_path) as zf:
        return {os.path.splitext(os.path.basename(n))[0]: n for n in zf.namelist() if n.lower().endswith(".jpg")}


def snli_ve_eval_ids(download_dir: str) -> set[str]:
    ids: set[str] = set()
    for name in ("snli_ve_dev.jsonl", "snli_ve_test.jsonl"):
        with open(_hf_download("HuggingFaceM4/SNLI-VE", name, download_dir), encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    ids.add(str(json.loads(line)["Flickr30K_ID"]))
    return ids


GQA_HELDOUT_SPLITS = ("val", "testdev")


def gqa_split_files(root: str, kind: str, splits: Iterable[str] = GQA_HELDOUT_SPLITS) -> list[str]:
    """Parquet files of the named GQA splits only (kind: "instructions" or "images").

    The GQA download folder is shared with the train replay builder, which puts
    `train_balanced_*` there too. Globbing `*_balanced_*` once pulled those in:
    every train image counted as held out, so the replay came out empty and
    10,308 train photos joined the benchmark screen (corpus_v3, 2026-12-18).
    """
    files: list[str] = []
    for split in splits:
        files.extend(sorted(glob.glob(os.path.join(root, f"{split}_balanced_{kind}", "*.parquet"))))
    return files


def gqa_val_image_ids(download_dir: str) -> set[str]:
    import pyarrow.parquet as pq

    root = _hf_snapshot("lmms-lab/GQA", [f"{s}_balanced_instructions/*.parquet" for s in GQA_HELDOUT_SPLITS], download_dir)
    files = gqa_split_files(root, "instructions")
    if len(files) < len(GQA_HELDOUT_SPLITS):
        raise SystemExit(f"GQA val/testdev instructions missing under {root}: found {files}")
    ids: set[str] = set()
    for f in files:
        ids.update(str(x) for x in pq.read_table(f, columns=["imageId"]).column("imageId").to_pylist())
    return ids


def build_heldout_index(names: Iterable[str], download_dir: str, cache_dir: str, log=print) -> tuple[HashIndex, dict[str, int]]:
    """Hash every photo of the named benchmark sets (cached on Drive)."""
    index = HashIndex()
    counts: dict[str, int] = {}
    for name in names:
        if name not in HELDOUT_SETS:
            raise SystemExit(f"unknown held-out set {name!r}; choose from {HELDOUT_SETS}")
        cache = os.path.join(cache_dir, f"heldout_{name}.npz")
        sig = HELDOUT_CACHE_SIGNATURES.get(name, "")
        got = load_hashes(cache, signature=sig)
        if got is None:
            log(f"[SCREEN] hashing benchmark photos: {name}")
            if name == "gqa_val":
                root = _hf_snapshot("lmms-lab/GQA", [f"{s}_balanced_images/*.parquet" for s in GQA_HELDOUT_SPLITS], download_dir)
                files = gqa_split_files(root, "images")
                if not any("testdev_balanced_images" in f for f in files) or not any("val_balanced_images" in f for f in files):
                    raise SystemExit(f"GQA val/testdev images missing under {root}: found {files}")
                keys, arr, _ = _hash_many(_parquet_images(files))
            elif name == "tallyqa":
                root = _hf_snapshot("Schnowflake/TallyQA_short", ["*.parquet", "**/*.parquet"], download_dir)
                files = glob.glob(os.path.join(root, "**", "*.parquet"), recursive=True)
                keys, arr, _ = _hash_many(_parquet_images(files))
            else:  # snli_ve_eval: SNLI-VE dev + test images (the gate draws from test)
                ids = snli_ve_eval_ids(download_dir)
                zpath = _hf_download("nlphuji/flickr30k", "flickr30k-images.zip", download_dir)
                members = flickr_zip_members(zpath)
                with zipfile.ZipFile(zpath) as zf:
                    keys, arr, _ = _hash_many((fid, zf.read(members[fid])) for fid in sorted(ids) if fid in members)
            save_hashes(cache, keys, arr, signature=sig)
            got = (keys, arr)
        keys, arr = got
        index.extend(arr, [f"{name}:{k}" for k in keys])
        counts[name] = len(keys)
        log(f"[SCREEN] benchmark {name}: {len(keys):,} photos")
    return index, counts
