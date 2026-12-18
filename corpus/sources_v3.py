"""Data v3 sources (LIGHTNING_PLAN.md Phase C): claims, GQA replay, counting, breadth.

corpus_v2 has no `claim` rows and no GQA/SNLI-VE replay. Both paper gates fail
by the margins those cover (SNLI-VE 0.64 vs 0.78, GQA 0.888 vs 0.89 after the
RLCD pilot's CE arm), and the calibrator has no `claim|k=3` temperature. v1 built
the replay on the GPU runtime each session (about 10 GB of downloads, outside
calib and the lockbox). Here it is built once on a CPU runtime, image-isolated
from the gate splits, and split into train/calib/lockbox like every other source.

Gate formats are matched exactly. Claims use the SNLI-VE label map of
`vdm.data.build_other` (entailment -> supported, contradiction -> contradicted,
neutral -> not_determined) and the hypothesis is the instruction; the premise
caption is never shown. GQA items follow `vdm.data.gqa.build_items`: verify and
logical questions become yes/no choices, choose questions use the two options
in the question, query questions get K in {2, 3, 4, 5, 6, 8} with distractors
from answers of the same detailed type.

Isolation from the gates is by dataset id here (SNLI-VE dev+test Flickr30k ids,
GQA val+testdev image ids) and again by photo hash at assembly
(`corpus/heldout_images.py`), which also catches the same photo arriving
through another dataset.
"""
from __future__ import annotations

import collections
import glob
import json
import math
import os
import random
import zipfile
from typing import Any

from corpus.heldout_images import _hf_download, _hf_snapshot, flickr_zip_members, snli_ve_eval_ids
from corpus.schema import make_item
from corpus.sources import (
    BuildContext,
    SourceSpec,
    _COUNT_Q_RE,
    _iter_cauldron_extractive,
    _iter_cauldron_mc,
    _Progress,
)

SNLI_LABEL = {"entailment": 0, "contradiction": 1, "neutral": 2}   # -> CLAIM_LABELS order
GQA_K_CHOICES = (2, 3, 4, 5, 6, 8)                                 # the GQA gate's option counts


def _download_dir(ctx: BuildContext) -> str:
    d = ctx.download_dir or os.path.join(ctx.store.stage_dir, "_downloads")
    os.makedirs(d, exist_ok=True)
    return d


# ---------------------------------------------------------------------------
# SNLI-VE claims (Flickr30k), image-isolated from SNLI-VE dev and test
# ---------------------------------------------------------------------------
def build_snli_ve_claims(ctx: BuildContext, limit: int, *, per_image: int = 3) -> list[dict[str, Any]]:
    dl = _download_dir(ctx)
    train_jsonl = _hf_download("HuggingFaceM4/SNLI-VE", "snli_ve_train.jsonl", dl)
    held = snli_ve_eval_ids(dl)

    by_img: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    dropped_eval = 0
    with open(train_jsonl, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("gold_label") not in SNLI_LABEL:
                continue
            fid = str(r["Flickr30K_ID"])
            if fid in held:
                dropped_eval += 1
                continue
            by_img[fid].append(r)
    print(f"  [snli_ve] {sum(map(len, by_img.values())):,} train pairs over {len(by_img):,} images; "
          f"{dropped_eval:,} pairs dropped for sharing an image with SNLI-VE dev/test", flush=True)

    zpath = _hf_download("nlphuji/flickr30k", "flickr30k-images.zip", dl)
    members = flickr_zip_members(zpath)
    fids = sorted(by_img)
    ctx.rng("images").shuffle(fids)
    prog = _Progress(ctx.source, limit)
    rows: list[dict[str, Any]] = []
    missing = 0
    with zipfile.ZipFile(zpath) as zf:
        for fid in fids:
            if limit and len(rows) >= limit:
                break
            member = members.get(fid)
            if member is None:
                missing += 1
                continue
            # One pair per label first, so every image teaches the three-way split.
            rng = ctx.rng(fid)
            by_label: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
            for r in by_img[fid]:
                by_label[r["gold_label"]].append(r)
            for v in by_label.values():
                rng.shuffle(v)
            picks: list[dict[str, Any]] = []
            while len(picks) < per_image and any(by_label.values()):
                for lab in sorted(by_label):
                    if by_label[lab] and len(picks) < per_image:
                        picks.append(by_label[lab].pop())
            stored = ctx.store.add_image(zf.read(member))
            if stored is None:
                continue
            img_id, rel_path, _ = stored
            for r in picks:
                it = make_item(
                    source=ctx.source,
                    task_family="snli_ve_claim",
                    qtype="claim",
                    use_case="rules",
                    image_path=rel_path,
                    parent_image_id=img_id,
                    question_id=str(r["pairID"]),
                    instruction=str(r["sentence2"]).strip(),
                    candidates=None,
                    label=SNLI_LABEL[r["gold_label"]],
                    license_name=ctx.license_name,
                    extra_meta={"flickr30k_id": fid, "gold_label": r["gold_label"]},
                )
                if it:
                    rows.append(it)
                    prog.tick(len(rows), ctx.store, "rows")
    if missing:
        print(f"  [snli_ve] {missing} images not in the Flickr30k zip", flush=True)
    return rows[:limit] if limit else rows


# ---------------------------------------------------------------------------
# GQA replay (train_balanced), in the gate's item format
# ---------------------------------------------------------------------------
_SYNONYM_GROUPS = [
    {"man", "person", "guy", "male"},
    {"woman", "person", "lady", "female"},
    {"kid", "child", "boy", "girl"},
    {"large", "big"},
    {"small", "little", "tiny"},
    {"gray", "grey"},
    {"couch", "sofa"},
    {"bike", "bicycle"},
    {"cellphone", "phone", "cell phone"},
    {"tv", "television"},
]


def _gqa_compatible(a: str, b: str) -> bool:
    """Port of vdm.data.gqa._compatible: answers that must not be distractors for each other."""
    a, b = a.lower(), b.lower()
    if a == b:
        return True
    for g in _SYNONYM_GROUPS:
        if a in g and b in g:
            return True
    return a in b or b in a


def _gqa_choose_options(question: str) -> list[str] | None:
    """Port of vdm.data.gqa.parse_choose_options ("Is it red or blue?")."""
    q = question.rstrip("?").strip()
    if " or " not in q:
        return None
    head, tail = q.rsplit(" or ", 1)
    left = head.split(",")[-1].strip().split(" ")
    for n in (1, 2, 3):
        if len(left) >= n:
            cand = " ".join(left[-n:]).strip(" ,")
            if cand and tail.strip():
                opts = [cand.lower(), tail.strip().lower()]
                if opts[0] != opts[1] and all(len(o) < 30 for o in opts):
                    return opts
    return None


def _gqa_items_for(recs: list[dict[str, Any]], rng: random.Random) -> list[tuple[dict[str, Any], list[str], str]]:
    """(record, candidates, family) per usable question, as vdm.data.gqa.build_items builds them."""
    pools: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for r in recs:
        pools[(r.get("types") or {}).get("detailed") or "unknown"][str(r["answer"]).lower()] += 1
    out = []
    for r in recs:
        types = r.get("types") or {}
        structural = types.get("structural") or "unknown"
        detailed = types.get("detailed") or "unknown"
        gold = str(r["answer"]).lower()
        if structural in ("verify", "logical") and gold in ("yes", "no"):
            cands, family = ["yes", "no"], "gqa_verify"
        elif structural == "choose":
            opts = _gqa_choose_options(str(r["question"]))
            if not opts or gold not in opts:
                continue
            cands, family = opts, "gqa_choose"
        elif structural == "query":
            k = rng.choice(GQA_K_CHOICES)
            pool = [a for a, _ in pools[detailed].most_common() if not _gqa_compatible(a, gold)]
            if len(pool) < k - 1:
                k = 4
            if len(pool) < k - 1:
                continue
            head = pool[: max((k - 1) * 4, 12)]
            cands, family = [gold] + rng.sample(head, k - 1), "gqa_query_choice"
        else:
            continue
        order = list(range(len(cands)))
        rng.shuffle(order)
        out.append((r, [cands[i] for i in order], family))
    return out


def build_gqa_replay(ctx: BuildContext, limit: int, *, image_shards: int = 3, max_q_per_image: int = 5) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq
    from huggingface_hub import list_repo_files

    dl = _download_dir(ctx)
    repo = "lmms-lab/GQA"
    files = list_repo_files(repo, repo_type="dataset")
    shard_names = sorted(f for f in files if f.startswith("train_balanced_images/") and f.endswith(".parquet"))
    # Enough shards for the requested rows: one shard holds ~3,400 images (~5 kept questions each).
    need = max(1, min(len(shard_names), max(image_shards, math.ceil(limit / 12000)))) if limit else len(shard_names)
    root = _hf_snapshot(repo, ["train_balanced_instructions/*.parquet", *shard_names[:need]], dl)
    image_files = [os.path.join(root, f) for f in shard_names[:need]]

    from corpus.heldout_images import gqa_val_image_ids

    def _id_col(path: str) -> str:
        names = pq.ParquetFile(path).schema_arrow.names
        return "id" if "id" in names else "imageId"

    val_ids = gqa_val_image_ids(dl)
    available: set[str] = set()
    for f in image_files:
        c = _id_col(f)
        available.update(str(x) for x in pq.read_table(f, columns=[c]).column(c).to_pylist())
    overlap = available & val_ids
    print(f"  [gqa] {len(available) - len(overlap):,} train images in {need} shard(s); "
          f"{len(overlap)} shared with val/testdev dropped", flush=True)
    # GQA splits by image, so train and val/testdev should share (almost) none.
    if len(overlap) > max(20, 0.01 * len(available)):
        raise RuntimeError(f"gqa: {len(overlap):,} of {len(available):,} train images are listed as val/testdev; "
                           "the held-out id list is wrong (GQA splits by image)")
    available -= val_ids

    by_image: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    want = ["id", "imageId", "question", "answer", "types"]
    for f in glob.glob(os.path.join(root, "train_balanced_instructions", "*.parquet")):
        pf = pq.ParquetFile(f)
        missing = [c for c in want if c not in pf.schema_arrow.names]
        if missing:
            raise SystemExit(f"GQA instructions {f} lack columns {missing}")
        for batch in pf.iter_batches(batch_size=65536, columns=want):
            for r in batch.to_pylist():
                if str(r["imageId"]) in available:
                    by_image[str(r["imageId"])].append(r)

    # Prefer images with many questions, as the gate's sampler does, then shuffle.
    rng = ctx.rng("images")
    ordered = sorted(by_image.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    est_images = math.ceil((limit or 10**9) * 1.25 / max_q_per_image)
    head = ordered[: est_images * 2]
    rng.shuffle(head)
    chosen = head[:est_images]
    sel: list[dict[str, Any]] = []
    for _, rs in chosen:
        rs = sorted(rs, key=lambda r: str(r["id"]))
        rng.shuffle(rs)
        sel.extend(rs[:max_q_per_image])
    if not sel:
        raise RuntimeError("gqa: no train questions matched the downloaded image shards")
    built = _gqa_items_for(sel, ctx.rng("items"))
    keep_ids = {str(r["imageId"]) for r, _, _ in built}

    paths: dict[str, tuple[str, str]] = {}
    for f in image_files:
        pf = pq.ParquetFile(f)
        c = _id_col(f)
        for batch in pf.iter_batches(batch_size=64, columns=[c, "image"]):
            d = batch.to_pydict()
            for gid, img in zip(d[c], d["image"]):
                gid = str(gid)
                if gid in keep_ids and gid not in paths:
                    stored = ctx.store.add_image(img)
                    if stored is not None:
                        paths[gid] = stored[:2]

    prog = _Progress(ctx.source, limit)
    rows: list[dict[str, Any]] = []
    for r, cands, family in built:
        if limit and len(rows) >= limit:
            break
        gid = str(r["imageId"])
        if gid not in paths:
            continue
        img_id, rel_path = paths[gid]
        gold = str(r["answer"]).lower()
        types = r.get("types") or {}
        it = make_item(
            source=ctx.source,
            task_family=family,
            qtype="choice",
            use_case="everyday",
            image_path=rel_path,
            parent_image_id=img_id,
            question_id=str(r["id"]),
            instruction=str(r["question"]),
            candidates=cands,
            label=cands.index(gold),
            license_name=ctx.license_name,
            extra_meta={"gqa_image_id": gid, "structural": types.get("structural"),
                        "detailed": types.get("detailed"), "gold_answer": gold},
        )
        if it:
            rows.append(it)
            prog.tick(len(rows), ctx.store, "rows")
    return rows


# ---------------------------------------------------------------------------
# Counting (never TallyQA) and task breadth from the_cauldron
# ---------------------------------------------------------------------------
def build_clevr_count(ctx: BuildContext, limit: int) -> list[dict[str, Any]]:
    """CLEVR counting turns only, read from the subset's last shards.

    The cauldron's `clevr_math` subset carries no image bytes (each record points
    at a dead build-machine path), so CLEVR counting comes from the `clevr` subset
    instead. v2's `clevr` read that subset from the front (about 3 of its 24
    shards at the full limit) and kept few count forms because of the
    trailing-period bug in `clean_answer`. Reading from the back keeps the two
    sources' images apart: image ids are per-source content hashes, so a shared
    render would otherwise get two ids and could land in different splits.
    CLEVR scenes hold at most 10 objects.
    """
    return _iter_cauldron_extractive(
        ctx, "clevr", lambda _q, _a: "maths", limit,
        max_turns_per_img=6, only_count=True, max_count=10, reverse_shards=True,
    )


def build_vqav2_count(ctx: BuildContext, limit: int) -> list[dict[str, Any]]:
    """Real-photo counting from VQAv2 (COCO), read from the last shards; v2's `vqav2` read the first."""
    return _iter_cauldron_extractive(
        ctx, "vqav2", lambda _q, _a: "maths", limit,
        max_turns_per_img=5, only_count=True, max_count=20, reverse_shards=True,
    )


def build_tqa(ctx: BuildContext, limit: int) -> list[dict[str, Any]]:
    """TQA textbook diagrams with native multiple choice."""
    return _iter_cauldron_mc(ctx, "tqa", lambda q: "maths" if _COUNT_Q_RE.search(q) else "rules", limit)


def build_intergps(ctx: BuildContext, limit: int) -> list[dict[str, Any]]:
    """Inter-GPS geometry problems with native multiple choice."""
    return _iter_cauldron_mc(ctx, "intergps", lambda _q: "maths", limit)


def build_cocoqa(ctx: BuildContext, limit: int) -> list[dict[str, Any]]:
    """COCO-QA object, colour, count and location questions as same-template choices."""
    return _iter_cauldron_extractive(
        ctx, "cocoqa", lambda q, _a: "maths" if _COUNT_Q_RE.search(q) else "everyday", limit,
        max_turns_per_img=4, score_prob=0.5,
    )


V3_REGISTRY: dict[str, SourceSpec] = {
    "snli_ve": SourceSpec(
        name="snli_ve",
        description="SNLI-VE claims (supported / contradicted / not determined) on Flickr30k, gate images excluded",
        license_name="SNLI-VE / Flickr30k terms",
        limits={"smoke": 150, "medium": 12000, "full": 26000},
        builder=build_snli_ve_claims,
    ),
    "gqa": SourceSpec(
        name="gqa",
        description="GQA train_balanced replay in the gate format (K in 2,3,4,5,6,8), val images excluded",
        license_name="GQA / Visual Genome terms",
        limits={"smoke": 150, "medium": 8000, "full": 15000},
        builder=build_gqa_replay,
    ),
    "clevr_count": SourceSpec(
        name="clevr_count",
        description="CLEVR counting only (via the_cauldron clevr, last shards; v2's clevr read the first)",
        license_name="CLEVR dataset terms (CC-BY 4.0)",
        limits={"smoke": 100, "medium": 4000, "full": 8000},
        builder=build_clevr_count,
    ),
    "vqav2_count": SourceSpec(
        name="vqav2_count",
        description="VQAv2 real-photo counting only (not TallyQA), rows past the v2 vqav2 scan",
        license_name="VQAv2 dataset terms (CC-BY 4.0)",
        limits={"smoke": 100, "medium": 4000, "full": 8000},
        builder=build_vqav2_count,
    ),
    "tqa": SourceSpec(
        name="tqa",
        description="TQA textbook diagram multiple choice (via the_cauldron)",
        license_name="TQA dataset terms (CC-BY-NC 3.0)",
        limits={"smoke": 100, "medium": 3000, "full": 6000},
        builder=build_tqa,
    ),
    "intergps": SourceSpec(
        name="intergps",
        description="Inter-GPS geometry multiple choice (via the_cauldron)",
        license_name="Inter-GPS dataset terms (MIT)",
        limits={"smoke": 80, "medium": 1500, "full": 3000},
        builder=build_intergps,
    ),
    "cocoqa": SourceSpec(
        name="cocoqa",
        description="COCO-QA object/colour/count/location choices (via the_cauldron)",
        license_name="COCO-QA dataset terms",
        limits={"smoke": 100, "medium": 4000, "full": 8000},
        builder=build_cocoqa,
    ),
}
