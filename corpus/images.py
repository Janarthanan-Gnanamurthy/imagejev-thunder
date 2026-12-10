"""Image normalization, content-hash deduplication, tar sharding, and legibility degradations.

Key fixes over the legacy script:
1. Alpha-safe RGB conversion: transparent PNGs (charts/diagrams/UI) are composited
   onto WHITE (255, 255, 255) instead of black, preventing unreadable black-on-black images.
2. EXIF orientation normalization and max-edge resizing (default 1024px) to keep Drive
   footprint compact (~45KB/img) while preserving crisp OCR/chart/UI legibility.
3. Content-hashed image IDs (`{source}_{sha1[:16]}`): deduplicates shared images across
   multi-question datasets AND guarantees exact `parent_image_id` split isolation.
4. Sharded uncompressed `.tar` archives built locally and atomically copied to Google Drive,
   avoiding Drive FUSE's 100k-small-file metadata bottleneck.
"""
from __future__ import annotations

import base64
import hashlib
import io
import os
import shutil
import tarfile
import warnings
from typing import Any

from PIL import Image, ImageEnhance, ImageFilter, ImageOps

Image.MAX_IMAGE_PIXELS = 120_000_000
warnings.simplefilter("ignore", Image.DecompressionBombWarning)


def decode_pil(raw: Any, *, max_side: int = 1024) -> Image.Image | None:
    """Decode PIL Image, bytes, HF image dict, base64 string, or path."""
    if raw is None:
        return None
    try:
        if isinstance(raw, Image.Image):
            im = raw
        elif isinstance(raw, (bytes, bytearray, memoryview)):
            im = Image.open(io.BytesIO(raw))
        elif isinstance(raw, dict):
            b = raw.get("bytes")
            if b:
                im = Image.open(io.BytesIO(b))
            elif raw.get("path"):
                im = Image.open(raw["path"])
            else:
                return None
        elif isinstance(raw, str):
            if os.path.isfile(raw):
                im = Image.open(raw)
            else:
                # Handle base64-encoded images (e.g. legacy ChartQA mirrors)
                payload = raw.split(",", 1)[-1] if raw.startswith("data:image") else raw
                im = Image.open(io.BytesIO(base64.b64decode(payload)))
        else:
            return None
        w, h = im.size
        if w * h > 120_000_000:
            return None
        # Fast DCT subsampling for giant JPEGs before full decode
        if max_side > 0 and max(w, h) > max_side * 2:
            try:
                im.draft("RGB", (max_side * 2, max_side * 2))
            except Exception:
                pass
        im.load()
        return im
    except Exception:
        return None


def to_rgb_white_bg(im: Image.Image) -> Image.Image:
    """Convert any PIL image mode to RGB, compositing alpha onto crisp white."""
    im = ImageOps.exif_transpose(im)
    if im.mode == "RGB":
        return im
    has_alpha = im.mode in ("RGBA", "LA") or (
        im.mode == "P" and "transparency" in im.info
    )
    if has_alpha:
        rgba = im.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.getchannel("A"))
        return bg
    return im.convert("RGB")


def normalize_image_bytes(
    raw: Any,
    *,
    max_side: int = 1024,
    quality: int = 88,
    min_side: int = 24,
    max_aspect: float = 18.0,
) -> tuple[bytes, int, int] | None:
    """Decode, validate, resize, and encode an image to canonical JPEG bytes."""
    im = decode_pil(raw, max_side=max_side)
    if im is None:
        return None
    try:
        rgb = to_rgb_white_bg(im)
        w, h = rgb.size
        if min(w, h) < min_side:
            return None
        if max(w, h) / max(1, min(w, h)) > max_aspect:
            return None
        if max_side > 0 and max(w, h) > max_side:
            scale = max_side / float(max(w, h))
            nw = max(min_side, int(round(w * scale)))
            nh = max(min_side, int(round(h * scale)))
            # reducing_gap=3.0 makes 68MP -> 1024px ~8x faster with identical sharpness
            rgb = rgb.resize((nw, nh), Image.Resampling.LANCZOS, reducing_gap=3.0)
            w, h = rgb.size
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=quality, optimize=True)
        return buf.getvalue(), w, h
    except Exception:
        return None


def content_image_id(source: str, jpeg_bytes: bytes) -> str:
    """Stable content-addressed ID for deduplication and image-level split isolation."""
    digest = hashlib.sha1(jpeg_bytes).hexdigest()[:16]
    return f"{source}_{digest}"


# 5-level deterministic physical legibility degradations.
# Output is resized back to original (w, h) so visual token count gives zero shortcut.
LEGIBILITY_SCALE = [
    "1 - Very Poor (unreadable or severely blurred)",
    "2 - Poor (heavily degraded, hard to read)",
    "3 - Fair (moderate blur or compression artifacts)",
    "4 - Good (minor softness, clearly readable)",
    "5 - Excellent (crisp and clear)",
]


def degrade_for_legibility(jpeg_bytes: bytes, level: int) -> bytes:
    """Apply deterministic physical clarity degradation for level in {0, 1, 2, 3, 4}."""
    if level == 4:
        return jpeg_bytes
    im = Image.open(io.BytesIO(jpeg_bytes)).convert("RGB")
    w, h = im.size
    specs = {
        3: (0.70, 0.7, 0.95, 58),
        2: (0.42, 1.5, 0.85, 32),
        1: (0.24, 2.5, 0.72, 18),
        0: (0.12, 4.0, 0.55, 10),
    }
    scale, blur_r, contrast, q = specs[level]
    sw = max(16, int(round(w * scale)))
    sh = max(16, int(round(h * scale)))
    out = im.resize((sw, sh), Image.Resampling.BILINEAR)
    out = out.resize((w, h), Image.Resampling.BILINEAR)
    if blur_r > 0:
        out = out.filter(ImageFilter.GaussianBlur(radius=blur_r))
    if contrast != 1.0:
        out = ImageEnhance.Contrast(out).enhance(contrast)
    buf = io.BytesIO()
    out.save(buf, format="JPEG", quality=q)
    return buf.getvalue()


class SourceImageStore:
    """Deduplicating image writer supporting tar-sharded (Drive) and loose (local) storage.

    Images are staged in `stage_dir` (local SSD on Colab) and copied atomically to
    `dest_dir` (Google Drive) shard by shard.
    """

    def __init__(
        self,
        source: str,
        dest_dir: str,
        *,
        stage_dir: str | None = None,
        storage_mode: str = "tar",
        max_shard_images: int = 4000,
        max_shard_bytes: int = 220 * 1024 * 1024,
        max_side: int = 1024,
        quality: int = 88,
    ) -> None:
        if storage_mode not in ("tar", "loose"):
            raise ValueError(f"Unsupported storage_mode: {storage_mode}")
        self.source = source
        self.dest_dir = dest_dir
        self.stage_dir = stage_dir or dest_dir
        self.storage_mode = storage_mode
        self.max_shard_images = max_shard_images
        self.max_shard_bytes = max_shard_bytes
        self.max_side = max_side
        self.quality = quality

        os.makedirs(self.dest_dir, exist_ok=True)
        os.makedirs(self.stage_dir, exist_ok=True)

        self._seen: dict[str, str] = {}  # image_id -> rel_path
        self._raw_cache: dict[bytes, tuple[str, str]] = {}  # sha1(raw_bytes) -> (img_id, rel_path)
        self.raw_cache_hits = 0
        self._staged_paths: dict[str, str] = {}  # image_id -> local raw jpg path (when deferred)
        self._pool_dir = os.path.join(self.stage_dir, "_pool")
        os.makedirs(self._pool_dir, exist_ok=True)
        self._shard_idx = 0
        self._shard_count = 0
        self._shard_bytes = 0
        self._tar: tarfile.TarFile | None = None
        self._tar_local_path: str | None = None
        self.shard_files: list[str] = []
        self.total_bytes = 0
        self._finalized = False

    @property
    def unique_images(self) -> int:
        return len(self._seen)

    def _open_next_tar(self) -> None:
        name = f"images_{self._shard_idx:03d}.tar"
        local_path = os.path.join(self.stage_dir, f".building_{name}")
        self._tar_local_path = local_path
        self._tar = tarfile.open(local_path, "w")
        self._shard_count = 0
        self._shard_bytes = 0

    def _flush_tar(self) -> None:
        if self._tar is None or self._tar_local_path is None:
            return
        self._tar.close()
        self._tar = None
        final_name = f"images_{self._shard_idx:03d}.tar"
        dest_path = os.path.join(self.dest_dir, final_name)
        tmp_dest = dest_path + ".tmp"
        if os.path.abspath(self._tar_local_path) != os.path.abspath(dest_path):
            shutil.copy2(self._tar_local_path, tmp_dest)
            os.replace(tmp_dest, dest_path)
            try:
                os.remove(self._tar_local_path)
            except OSError:
                pass
        else:
            os.replace(self._tar_local_path, dest_path)
        self.shard_files.append(final_name)
        self._shard_idx += 1
        self._tar_local_path = None
        self._shard_count = 0
        self._shard_bytes = 0

    def add_normalized_bytes(
        self, jpeg_bytes: bytes, image_id: str | None = None
    ) -> tuple[str, str]:
        """Stage normalized JPEG bytes on local SSD; returns (image_id, rel_path).

        Actual tar packing / loose copy happens in `finalize(referenced_rel_paths)`
        so dropped/unselected buffered rows never waste Google Drive space.
        """
        img_id = image_id or content_image_id(self.source, jpeg_bytes)
        rel_path = f"{self.source}/{img_id}.jpg"
        if img_id in self._seen:
            return img_id, self._seen[img_id]

        raw_path = os.path.join(self._pool_dir, f"{img_id}.jpg")
        with open(raw_path, "wb") as fh:
            fh.write(jpeg_bytes)

        self._seen[img_id] = rel_path
        self._staged_paths[img_id] = raw_path
        return img_id, rel_path

    def add_image(self, raw: Any) -> tuple[str, str, bytes] | None:
        """Normalize and stage a raw image, skipping PIL decode on duplicate raw bytes."""
        raw_digest: bytes | None = None
        if isinstance(raw, dict) and raw.get("bytes"):
            raw_digest = hashlib.sha1(raw["bytes"]).digest()
        elif isinstance(raw, (bytes, bytearray, memoryview)):
            raw_digest = hashlib.sha1(raw).digest()
        if raw_digest is not None and raw_digest in self._raw_cache:
            self.raw_cache_hits += 1
            img_id, rel_path = self._raw_cache[raw_digest]
            return img_id, rel_path, b""

        norm = normalize_image_bytes(raw, max_side=self.max_side, quality=self.quality)
        if norm is None:
            return None
        jpeg_bytes, _, _ = norm
        img_id, rel_path = self.add_normalized_bytes(jpeg_bytes)
        if raw_digest is not None:
            self._raw_cache[raw_digest] = (img_id, rel_path)
        return img_id, rel_path, jpeg_bytes

    def finalize(self, referenced_rel_paths: set[str] | None = None) -> None:
        """Pack only referenced images (or all if None) into Drive tar shards or loose files."""
        if self._finalized:
            return
        self._finalized = True
        self.total_bytes = 0
        kept_ids = []
        for img_id, rel_path in self._seen.items():
            if referenced_rel_paths is not None and rel_path not in referenced_rel_paths:
                continue
            kept_ids.append((img_id, rel_path))

        for img_id, rel_path in kept_ids:
            raw_path = self._staged_paths[img_id]
            size = os.path.getsize(raw_path)
            if self.storage_mode == "tar":
                if self._tar is None:
                    self._open_next_tar()
                assert self._tar is not None
                self._tar.add(raw_path, arcname=rel_path)
                self._shard_count += 1
                self._shard_bytes += size
                if (
                    self._shard_count >= self.max_shard_images
                    or self._shard_bytes >= self.max_shard_bytes
                ):
                    self._flush_tar()
            else:
                out_path = os.path.join(self.dest_dir, "images", rel_path.replace("/", os.sep))
                os.makedirs(os.path.dirname(out_path), exist_ok=True)
                shutil.copy2(raw_path, out_path)
            self.total_bytes += size

        if self.storage_mode == "tar":
            self._flush_tar()
        # Keep only finalized count
        self._seen = {img_id: rel for img_id, rel in kept_ids}
        shutil.rmtree(self._pool_dir, ignore_errors=True)

    def close(self) -> None:
        if not self._finalized:
            self.finalize(None)

    def __enter__(self) -> "SourceImageStore":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self.close()
        elif self._tar is not None:
            try:
                self._tar.close()
            except Exception:
                pass
            if self._tar_local_path and os.path.exists(self._tar_local_path):
                try:
                    os.remove(self._tar_local_path)
                except OSError:
                    pass
