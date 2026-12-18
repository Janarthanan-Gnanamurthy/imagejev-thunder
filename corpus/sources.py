"""Modular dataset source builders for imagejev-thunder.

Every source is a verified, un-gated, Parquet-native Hugging Face dataset
(zero legacy loading scripts) OR an explicitly derived/imported local dataset.
TextVQA, TallyQA, JevBench, and ImageJevBench are strictly excluded.
"""
from __future__ import annotations

import collections
import dataclasses
import json
import os
import random
import re
import tarfile
import time
from typing import Any, Callable

from datasets import Image as HFImage, Sequence, load_dataset

from corpus.cauldron import (
    parse_cauldron_mc,
    parse_finqa_turn,
    parse_yesno,
    split_context_and_question,
    strip_cauldron_boilerplate,
)
from corpus.images import (
    LEGIBILITY_SCALE,
    SourceImageStore,
    content_image_id,
    degrade_for_legibility,
    normalize_image_bytes,
)
from corpus.options import (
    BAD_ANSWERS,
    TemplateShapePool,
    build_count_bucket_score,
    build_nearby_count_choice,
    build_noul,
    build_ordered_numeric_score,
    build_percent_bucket_score,
    classify_shape,
    clean_answer,
    compatible,
    parse_number,
)
from corpus.schema import assert_source_allowed, make_item, stable_id

_COUNT_Q_RE = re.compile(r"\b(how many|number of|count of|total number)\b", re.IGNORECASE)


@dataclasses.dataclass(frozen=True)
class SourceSpec:
    name: str
    description: str
    license_name: str
    limits: dict[str, int]  # profile -> target row limit
    builder: Callable[["BuildContext", int], list[dict[str, Any]]]
    streaming_default: bool = True


@dataclasses.dataclass
class BuildContext:
    source: str
    license_name: str
    store: SourceImageStore
    seed: int
    streaming: bool = True
    download_dir: str = ""        # local SSD cache for whole-file downloads (data v3 sources)

    def rng(self, *parts: object) -> random.Random:
        return random.Random(stable_id(self.seed, self.source, *parts))


def _cauldron_shards(subset: str, reverse: bool = False) -> list[str]:
    from huggingface_hub import list_repo_files

    files = [f for f in list_repo_files("HuggingFaceM4/the_cauldron", repo_type="dataset")
             if f.startswith(f"{subset}/") and f.endswith(".parquet")]
    return sorted(files, reverse=reverse)


def _load_hf(repo: str, config: str | None, split: str, streaming: bool, data_files: list[str] | None = None):
    if data_files:
        ds = load_dataset(repo, data_files=data_files, split=split, streaming=streaming)
    elif config:
        ds = load_dataset(repo, config, split=split, streaming=streaming)
    else:
        ds = load_dataset(repo, split=split, streaming=streaming)
    # Keep images as raw compressed bytes so duplicate shared images (e.g. DocVQA,
    # RICO-ScreenQA, ChartQA) hit SourceImageStore._raw_cache WITHOUT PIL decoding!
    feats = getattr(ds, "features", None) or {}
    try:
        if "image" in feats:
            ds = ds.cast_column("image", HFImage(decode=False))
        elif "images" in feats:
            ds = ds.cast_column("images", Sequence(HFImage(decode=False)))
    except Exception:
        pass
    return ds


class _Progress:
    """Lightweight periodic stdout heartbeat so large streaming sources never look stuck."""

    def __init__(self, source: str, target: int, every_sec: float = 12.0, every_n: int = 500) -> None:
        self.source = source
        self.target = target
        self.every_sec = every_sec
        self.every_n = every_n
        self.t0 = time.time()
        self.last_t = self.t0
        self.last_n = 0

    def tick(self, count: int, store: SourceImageStore, phase: str = "scan") -> None:
        now = time.time()
        if (count - self.last_n >= self.every_n) or (now - self.last_t >= self.every_sec):
            tgt = f"/{self.target:,}" if self.target else ""
            rate = count / max(0.1, now - self.t0)
            print(
                f"  [{self.source}] {phase}={count:,}{tgt} unique_imgs={store.unique_images:,} "
                f"cache_hits={store.raw_cache_hits:,} ({rate:.1f}/s, {now - self.t0:.0f}s)",
                flush=True,
            )
            self.last_t = now
            self.last_n = count


def _balance_yesno_rows(rows: list[dict[str, Any]], limit: int, seed: int) -> list[dict[str, Any]]:
    """Keep noul rows balanced ~50/50 between Yes and No (max 55/45 skew)."""
    yes_rows, no_rows, other_rows = [], [], []
    for r in rows:
        if r["qtype"] == "noul":
            gold = r["candidates"][r["label"]].lower()
            if gold == "yes":
                yes_rows.append(r)
            elif gold == "no":
                no_rows.append(r)
            else:
                other_rows.append(r)
        else:
            other_rows.append(r)
    if not yes_rows or not no_rows:
        return (rows[:limit] if limit else rows)
    rng = random.Random(seed)
    rng.shuffle(yes_rows)
    rng.shuffle(no_rows)
    # Allow at most 1.15x imbalance between Yes and No
    min_side = min(len(yes_rows), len(no_rows))
    cap_side = int(round(min_side * 1.15))
    kept_noul = yes_rows[:cap_side] + no_rows[:cap_side]
    rng.shuffle(kept_noul)
    merged = other_rows + kept_noul
    rng.shuffle(merged)
    return merged[:limit] if limit else merged


def _emit_numeric_or_choice(
    ctx: BuildContext,
    *,
    img_id: str,
    rel_path: str,
    qid: str,
    question: str,
    answer: str,
    use_case: str,
    pool: TemplateShapePool,
    shared_context: str = "",
    score_prob: float = 0.65,
    extra_hard: list[str] | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Convert an open/short QA pair into a clean score or choice item."""
    ans = clean_answer(answer)
    if not ans or ans.lower() in BAD_ANSWERS or len(ans) > 64:
        return None
    rng = ctx.rng(img_id, qid, question)

    # 1. Yes/No -> noul
    yn = parse_yesno(ans)
    if yn is not None:
        opts, label = build_noul(yn, rng)
        return make_item(
            source=ctx.source,
            task_family=f"{ctx.source}_noul",
            qtype="noul",
            use_case=use_case,
            image_path=rel_path,
            parent_image_id=img_id,
            question_id=qid,
            instruction=question,
            candidates=opts,
            label=label,
            license_name=ctx.license_name,
            shared_context=shared_context,
            extra_meta=extra_meta,
        )

    # 2. Counting questions -> mix of score (ordered/bucket) and nearby choice
    val, prefix, suffix = parse_number(ans)
    shape = classify_shape(ans)
    is_count = (
        val is not None
        and isinstance(val, int)
        and not prefix
        and not suffix
        and 0 <= val <= 50
        and bool(_COUNT_Q_RE.search(question))
    )
    if is_count:
        roll = rng.random()
        if roll < 0.25:
            res = build_count_bucket_score(val)
            qtype, fam = "score", f"{ctx.source}_count_bucket_score"
        elif roll < 0.60:
            res = build_ordered_numeric_score(val, rng, k_choices=(5, 6, 7), allow_negative=False)
            qtype, fam = "score", f"{ctx.source}_count_score"
        else:
            res = build_nearby_count_choice(val, rng, k_choices=(4, 5, 6))
            qtype, fam = "choice", f"{ctx.source}_count_choice"
        if res is None:
            return None
        opts, label = res
        return make_item(
            source=ctx.source,
            task_family=fam,
            qtype=qtype,
            use_case="maths" if qtype == "score" else use_case,
            image_path=rel_path,
            parent_image_id=img_id,
            question_id=qid,
            instruction=question,
            candidates=opts,
            label=label,
            license_name=ctx.license_name,
            shared_context=shared_context,
            extra_meta={**(extra_meta or {}), "gold_count": val},
        )

    # 3. Numeric (currency / percent / year / integer / float) -> ordered score or same-shape choice
    if val is not None:
        is_year = shape == "year"
        if rng.random() < score_prob:
            if suffix == "%" and 0 <= float(val) <= 100 and rng.random() < 0.20:
                res = build_percent_bucket_score(float(val))
            else:
                res = build_ordered_numeric_score(
                    val,
                    rng,
                    prefix=prefix,
                    suffix=suffix,
                    k_choices=(5, 6, 7),
                    is_year=is_year,
                    allow_negative=(float(val) < 0),
                    use_commas=("," in ans),
                )
            if res is not None:
                opts, label = res
                return make_item(
                    source=ctx.source,
                    task_family=f"{ctx.source}_score",
                    qtype="score",
                    use_case=use_case,
                    image_path=rel_path,
                    parent_image_id=img_id,
                    question_id=qid,
                    instruction=question,
                    candidates=opts,
                    label=label,
                    license_name=ctx.license_name,
                    shared_context=shared_context,
                    extra_meta={**(extra_meta or {}), "gold_value": ans},
                )

    # 4. Categorical / extractive choice using anti-leakage TemplateShapePool
    res = pool.sample_choice(
        question,
        ans,
        rng,
        k_choices=(4, 5, 6),
        extra_hard=extra_hard or (),
    )
    if res is None:
        return None
    opts, label = res
    return make_item(
        source=ctx.source,
        task_family=f"{ctx.source}_choice",
        qtype="choice",
        use_case=use_case,
        image_path=rel_path,
        parent_image_id=img_id,
        question_id=qid,
        instruction=question,
        candidates=opts,
        label=label,
        license_name=ctx.license_name,
        shared_context=shared_context,
        extra_meta=extra_meta,
    )


# ---------------------------------------------------------------------------
# 1. ScienceQA (native MC + noul)
# ---------------------------------------------------------------------------
def build_scienceqa(ctx: BuildContext, limit: int) -> list[dict[str, Any]]:
    ds = _load_hf("derek-thomas/ScienceQA", None, "train", ctx.streaming)
    prog = _Progress(ctx.source, limit)
    rows: list[dict[str, Any]] = []
    for i, r in enumerate(ds):
        if limit and len(rows) >= limit:
            break
        raw_img = r.get("image")
        if raw_img is None:
            continue
        choices = [clean_answer(c) for c in (r.get("choices") or []) if clean_answer(c)]
        answer = r.get("answer")
        question = str(r.get("question") or "").strip()
        if not question or not isinstance(answer, int) or not (0 <= answer < len(choices)):
            continue
        if not (2 <= len(choices) <= 16):
            continue
        stored = ctx.store.add_image(raw_img)
        if stored is None:
            continue
        img_id, rel_path, _ = stored

        lowered = [c.lower() for c in choices]
        rng = ctx.rng(i, question)
        if lowered in (["yes", "no"], ["no", "yes"]):
            is_yes = lowered[answer] == "yes"
            opts, label = build_noul(is_yes, rng)
            qtype = "noul"
        else:
            perm = list(range(len(choices)))
            rng.shuffle(perm)
            opts = [choices[j] for j in perm]
            label = perm.index(answer)
            qtype = "choice"

        subj = str(r.get("subject") or "").lower()
        use_case = "maths" if "math" in subj else ("rules" if "science" in subj else "everyday")
        item = make_item(
            source=ctx.source,
            task_family=f"scienceqa_{qtype}",
            qtype=qtype,
            use_case=use_case,
            image_path=rel_path,
            parent_image_id=img_id,
            question_id=str(i),
            instruction=question,
            candidates=opts,
            label=label,
            license_name=ctx.license_name,
            shared_context=str(r.get("hint") or "").strip(),
            extra_meta={"subject": r.get("subject"), "topic": r.get("topic")},
        )
        if item:
            rows.append(item)
            prog.tick(len(rows), ctx.store, "rows")
    return rows


# ---------------------------------------------------------------------------
# 2. A-OKVQA (native 4-way human MC)
# ---------------------------------------------------------------------------
def build_aokvqa(ctx: BuildContext, limit: int) -> list[dict[str, Any]]:
    ds = _load_hf("HuggingFaceM4/A-OKVQA", None, "train", ctx.streaming)
    prog = _Progress(ctx.source, limit)
    rows: list[dict[str, Any]] = []
    for i, r in enumerate(ds):
        if limit and len(rows) >= limit:
            break
        choices = [clean_answer(c) for c in (r.get("choices") or []) if clean_answer(c)]
        idx = r.get("correct_choice_idx")
        question = str(r.get("question") or "").strip()
        if not question or not isinstance(idx, int) or not (0 <= idx < len(choices)):
            continue
        stored = ctx.store.add_image(r.get("image"))
        if stored is None:
            continue
        img_id, rel_path, _ = stored
        rng = ctx.rng(i, question)
        perm = list(range(len(choices)))
        rng.shuffle(perm)
        opts = [choices[j] for j in perm]
        item = make_item(
            source=ctx.source,
            task_family="aokvqa_choice",
            qtype="choice",
            use_case="everyday",
            image_path=rel_path,
            parent_image_id=img_id,
            question_id=str(r.get("question_id") or i),
            instruction=question,
            candidates=opts,
            label=perm.index(idx),
            license_name=ctx.license_name,
        )
        if item:
            rows.append(item)
            prog.tick(len(rows), ctx.store, "rows")
    return rows


# ---------------------------------------------------------------------------
# 3. ChartQA (HuggingFaceM4/ChartQA — numeric score + categorical choice + noul)
# ---------------------------------------------------------------------------
def build_chartqa(ctx: BuildContext, limit: int) -> list[dict[str, Any]]:
    ds = _load_hf("HuggingFaceM4/ChartQA", None, "train", ctx.streaming)
    scan_cap = max(int(limit * 1.45), 180) if limit else 0
    prog = _Progress(ctx.source, scan_cap)
    pool = TemplateShapePool()
    buffered: list[tuple[str, str, str, str, str, int]] = []
    for i, r in enumerate(ds):
        if scan_cap and len(buffered) >= scan_cap:
            break
        q = str(r.get("query") or "").strip()
        raw_lbl = r.get("label")
        if isinstance(raw_lbl, list):
            ans = clean_answer(raw_lbl[0]) if raw_lbl else ""
        else:
            ans = clean_answer(str(raw_lbl or ""))
        if not q or not ans or ans.lower() in BAD_ANSWERS:
            continue
        stored = ctx.store.add_image(r.get("image"))
        if stored is None:
            continue
        img_id, rel_path, _ = stored
        pool.add(q, ans)
        buffered.append((img_id, rel_path, str(i), q, ans, int(r.get("human_or_machine", 0))))
        prog.tick(len(buffered), ctx.store)

    rows: list[dict[str, Any]] = []
    for img_id, rel_path, qid, q, ans, hm in buffered:
        use_case = "finance" if any(k in q.lower() for k in ("revenue", "price", "sales", "gdp", "cost", "billion", "million", "$")) else "maths"
        it = _emit_numeric_or_choice(
            ctx,
            img_id=img_id,
            rel_path=rel_path,
            qid=qid,
            question=q,
            answer=ans,
            use_case=use_case,
            pool=pool,
            score_prob=0.72,
            extra_meta={"human_or_machine": hm},
        )
        if it:
            rows.append(it)
    return _balance_yesno_rows(rows, limit, ctx.seed)


# ---------------------------------------------------------------------------
# 4. DocumentVQA (scanned documents, forms, invoices -> choice + score + verification noul)
# ---------------------------------------------------------------------------
def build_docvqa(ctx: BuildContext, limit: int) -> list[dict[str, Any]]:
    ds = _load_hf("HuggingFaceM4/DocumentVQA", None, "train", ctx.streaming)
    scan_cap = max(int(limit * 1.4), 180) if limit else 0
    prog = _Progress(ctx.source, scan_cap)
    pool = TemplateShapePool()
    buffered: list[tuple[str, str, str, str, str, list[str]]] = []
    for i, r in enumerate(ds):
        if scan_cap and len(buffered) >= scan_cap:
            break
        q = str(r.get("question") or "").strip()
        answers = [clean_answer(a) for a in (r.get("answers") or []) if clean_answer(a)]
        if not q or not answers:
            continue
        gold = collections.Counter(answers).most_common(1)[0][0]
        if gold.lower() in BAD_ANSWERS or len(gold) > 64:
            continue
        stored = ctx.store.add_image(r.get("image"))
        if stored is None:
            continue
        img_id, rel_path, _ = stored
        pool.add(q, gold)
        qtypes_meta = [str(x) for x in (r.get("question_types") or [])]
        buffered.append((img_id, rel_path, str(r.get("questionId") or i), q, gold, qtypes_meta))
        prog.tick(len(buffered), ctx.store)

    rows: list[dict[str, Any]] = []
    for img_id, rel_path, qid, q, gold, qtypes_meta in buffered:
        ql = q.lower()
        if any(k in ql for k in ("total", "amount", "cost", "price", "invoice", "tax", "budget", "$", "fee")):
            use_case = "finance"
        elif any(k in ql for k in ("form", "date", "address", "fax", "phone", "email", "to whom", "sender")):
            use_case = "support"
        else:
            use_case = "rules"

        rng = ctx.rng(img_id, qid)
        # 15% clean document-verification noul (hard negative from same template/shape pool)
        if rng.random() < 0.15 and parse_yesno(gold) is None:
            hard_choice = pool.sample_choice(q, gold, rng, k_choices=(4,))
            if hard_choice is not None:
                cands, g_idx = hard_choice
                wrong_cands = [c for idx, c in enumerate(cands) if idx != g_idx]
                if wrong_cands:
                    is_pos = rng.random() < 0.5
                    claimed = gold if is_pos else rng.choice(wrong_cands)
                    opts, lbl = build_noul(is_pos, rng)
                    it = make_item(
                        source=ctx.source,
                        task_family="docvqa_verify_noul",
                        qtype="noul",
                        use_case=use_case,
                        image_path=rel_path,
                        parent_image_id=img_id,
                        question_id=f"{qid}:ver",
                        instruction=f"According to the document, is '{claimed}' the correct answer to: {q}",
                        candidates=opts,
                        label=lbl,
                        license_name=ctx.license_name,
                        extra_meta={"question_types": qtypes_meta},
                    )
                    if it:
                        rows.append(it)
                    continue

        it = _emit_numeric_or_choice(
            ctx,
            img_id=img_id,
            rel_path=rel_path,
            qid=qid,
            question=q,
            answer=gold,
            use_case=use_case,
            pool=pool,
            score_prob=0.45,
            extra_meta={"question_types": qtypes_meta},
        )
        if it:
            rows.append(it)
    return _balance_yesno_rows(rows, limit, ctx.seed)


# ---------------------------------------------------------------------------
# 5. CORD-v2 (Receipts -> finance choice + score + noul with IN-DOCUMENT distractors!)
# ---------------------------------------------------------------------------
def build_cord_v2(ctx: BuildContext, limit: int) -> list[dict[str, Any]]:
    ds = _load_hf("naver-clova-ix/cord-v2", None, "train", ctx.streaming)
    # Each receipt yields ~4-5 questions; cap scanned receipts tightly for small limits
    receipt_cap = max(int(limit // 2) + 15, 25) if limit else 0
    prog = _Progress(ctx.source, receipt_cap, every_n=100)
    all_item_names: list[str] = []
    parsed_receipts: list[tuple[str, str, int, dict[str, Any]]] = []
    for i, r in enumerate(ds):
        if receipt_cap and len(parsed_receipts) >= receipt_cap:
            break
        try:
            gt = json.loads(r["ground_truth"]).get("gt_parse") or {}
        except Exception:
            continue
        stored = ctx.store.add_image(r.get("image"))
        if stored is None:
            continue
        img_id, rel_path, _ = stored
        menu = gt.get("menu") or []
        if isinstance(menu, dict):
            menu = [menu]
        for m in menu:
            if isinstance(m, dict) and m.get("nm"):
                nm = clean_answer(str(m["nm"]))
                if 2 <= len(nm) <= 45:
                    all_item_names.append(nm)
        parsed_receipts.append((img_id, rel_path, i, gt))
        prog.tick(len(parsed_receipts), ctx.store, "receipts")

    unique_names = list(dict.fromkeys(all_item_names))
    rows: list[dict[str, Any]] = []
    for img_id, rel_path, i, gt in parsed_receipts:
        rng = ctx.rng(img_id, i)
        menu = gt.get("menu") or []
        if isinstance(menu, dict):
            menu = [menu]
        menu = [m for m in menu if isinstance(m, dict)]

        # Collect all numeric prices on THIS receipt for in-document hard distractors
        doc_prices: list[tuple[str, int | float, str]] = []  # (raw_str, num, prefix)
        doc_items: list[tuple[str, str, int | float, str]] = []  # (name, price_str, num, prefix)
        for m in menu:
            nm = clean_answer(str(m.get("nm") or ""))
            pr = clean_answer(str(m.get("price") or ""))
            val, pfx, _ = parse_number(pr)
            if val is not None and float(val) > 0:
                doc_prices.append((pr, val, pfx))
                if 2 <= len(nm) <= 45:
                    doc_items.append((nm, pr, val, pfx))

        total_block = gt.get("total") if isinstance(gt.get("total"), dict) else {}
        sub_block = gt.get("sub_total") if isinstance(gt.get("sub_total"), dict) else {}
        total_raw = clean_answer(str(total_block.get("total_price") or ""))
        sub_raw = clean_answer(str(sub_block.get("subtotal_price") or ""))
        tax_raw = clean_answer(str(sub_block.get("tax_price") or ""))

        for extra_raw in (total_raw, sub_raw, tax_raw):
            v, pfx, _ = parse_number(extra_raw)
            if v is not None and float(v) > 0:
                doc_prices.append((extra_raw, v, pfx))

        # Q1: Total price ordered score
        t_val, t_pfx, _ = parse_number(total_raw)
        if t_val is not None and float(t_val) > 0:
            sc = build_ordered_numeric_score(
                t_val, rng, prefix=t_pfx, k_choices=(5, 6), allow_negative=False, use_commas=("," in total_raw)
            )
            if sc:
                opts, lbl = sc
                it = make_item(
                    source=ctx.source,
                    task_family="cord_total_score",
                    qtype="score",
                    use_case="finance",
                    image_path=rel_path,
                    parent_image_id=img_id,
                    question_id=f"{i}:total_score",
                    instruction="What is the total amount due shown on this receipt?",
                    candidates=opts,
                    label=lbl,
                    license_name=ctx.license_name,
                )
                if it:
                    rows.append(it)

            # Q2: Total verification noul (positive vs in-document wrong number or perturbed close value)
            is_pos = rng.random() < 0.5
            wrong_nums = [p[0] for p in doc_prices if not compatible(p[0], total_raw)]
            if is_pos:
                claim_val = total_raw
            elif wrong_nums:
                claim_val = rng.choice(wrong_nums)
            else:
                delta = max(1, int(round(float(t_val) * rng.choice([0.1, 0.2, 0.25]))))
                alt = t_val + rng.choice([-delta, delta])
                if alt <= 0:
                    alt = t_val + delta
                claim_val = f"{t_pfx}{alt:,}" if "," in total_raw else f"{t_pfx}{alt}"
            opts, lbl = build_noul(is_pos, rng)
            it = make_item(
                source=ctx.source,
                task_family="cord_total_noul",
                qtype="noul",
                use_case="finance",
                image_path=rel_path,
                parent_image_id=img_id,
                question_id=f"{i}:total_noul",
                instruction=f"Does this receipt show a total price of {claim_val}?",
                candidates=opts,
                label=lbl,
                license_name=ctx.license_name,
            )
            if it:
                rows.append(it)

        # Q3: Line-item price choice with IN-DOCUMENT price distractors
        if doc_items:
            nm, pr, val, pfx = rng.choice(doc_items)
            other_prs = [p[0] for p in doc_prices if not compatible(p[0], pr)]
            other_prs = list(dict.fromkeys(other_prs))
            rng.shuffle(other_prs)
            cands = [pr] + other_prs[:4]
            if len(cands) >= 3:
                rng.shuffle(cands)
                it = make_item(
                    source=ctx.source,
                    task_family="cord_item_price_choice",
                    qtype="choice",
                    use_case="finance",
                    image_path=rel_path,
                    parent_image_id=img_id,
                    question_id=f"{i}:item_price",
                    instruction=f"What is the listed price for '{nm}' on this receipt?",
                    candidates=cands,
                    label=cands.index(pr),
                    license_name=ctx.license_name,
                )
                if it:
                    rows.append(it)

            # Q4: Item presence noul (positive vs another receipt's item name)
            doc_name_set = {x[0].lower() for x in doc_items}
            is_pos = rng.random() < 0.5
            if is_pos:
                probe_name = nm
            else:
                neg_pool = [x for x in unique_names if x.lower() not in doc_name_set]
                probe_name = rng.choice(neg_pool) if neg_pool else None
            if probe_name:
                opts, lbl = build_noul(is_pos, rng)
                it = make_item(
                    source=ctx.source,
                    task_family="cord_item_noul",
                    qtype="noul",
                    use_case="finance",
                    image_path=rel_path,
                    parent_image_id=img_id,
                    question_id=f"{i}:item_noul",
                    instruction=f"Is '{probe_name}' listed as an item on this receipt?",
                    candidates=opts,
                    label=lbl,
                    license_name=ctx.license_name,
                )
                if it:
                    rows.append(it)

        # Q5: Line-item count score/choice
        n_items = len(menu)
        if 1 <= n_items <= 25:
            if rng.random() < 0.5:
                res = build_ordered_numeric_score(n_items, rng, k_choices=(5, 6), allow_negative=False)
                qtype = "score"
            else:
                res = build_nearby_count_choice(n_items, rng, k_choices=(4, 5))
                qtype = "choice"
            if res:
                opts, lbl = res
                it = make_item(
                    source=ctx.source,
                    task_family=f"cord_count_{qtype}",
                    qtype=qtype,
                    use_case="finance",
                    image_path=rel_path,
                    parent_image_id=img_id,
                    question_id=f"{i}:count",
                    instruction="How many distinct menu line items are listed on this receipt?",
                    candidates=opts,
                    label=lbl,
                    license_name=ctx.license_name,
                )
                if it:
                    rows.append(it)

    return _balance_yesno_rows(rows, limit, ctx.seed)


# ---------------------------------------------------------------------------
# 6. RICO-ScreenQA (Mobile UI screenshots -> support / coding)
# ---------------------------------------------------------------------------
def build_rico_screenqa(ctx: BuildContext, limit: int) -> list[dict[str, Any]]:
    ds = _load_hf("bevaya/RICO-ScreenQA", None, "train", ctx.streaming)
    scan_cap = max(int(limit * 1.45), 180) if limit else 0
    prog = _Progress(ctx.source, scan_cap)
    pool = TemplateShapePool()
    buffered: list[tuple[str, str, str, str, str]] = []
    for i, r in enumerate(ds):
        if scan_cap and len(buffered) >= scan_cap:
            break
        q = str(r.get("question") or "").strip()
        gts = r.get("ground_truth") or []
        if not q or not gts:
            continue
        gt0 = gts[0] if isinstance(gts[0], dict) else {}
        ui_els = gt0.get("ui_elements") or []
        ans = " ".join(
            clean_answer(str(el.get("text") or ""))
            for el in ui_els
            if isinstance(el, dict) and clean_answer(str(el.get("text") or ""))
        ).strip()
        if not ans:
            ans = clean_answer(str(gt0.get("full_answer") or ""))
        if not ans or ans.lower() in BAD_ANSWERS or len(ans) > 56:
            continue
        stored = ctx.store.add_image(r.get("image"))
        if stored is None:
            continue
        img_id, rel_path, _ = stored
        pool.add(q, ans)
        buffered.append((img_id, rel_path, f"{r.get('screen_id', i)}_{i}", q, ans))
        prog.tick(len(buffered), ctx.store)

    rows: list[dict[str, Any]] = []
    for img_id, rel_path, qid, q, ans in buffered:
        ql = q.lower()
        use_case = "coding" if any(k in ql for k in ("button", "icon", "tab", "menu", "toggle", "switch", "input", "field")) else "support"
        it = _emit_numeric_or_choice(
            ctx,
            img_id=img_id,
            rel_path=rel_path,
            qid=qid,
            question=q,
            answer=ans,
            use_case=use_case,
            pool=pool,
            score_prob=0.40,
        )
        if it:
            rows.append(it)
    return _balance_yesno_rows(rows, limit, ctx.seed)


# ---------------------------------------------------------------------------
# 7-18. HuggingFaceM4/the_cauldron builders
# ---------------------------------------------------------------------------
def _iter_cauldron_mc(
    ctx: BuildContext,
    subset: str,
    use_case_fn: Callable[[str], str],
    limit: int,
) -> list[dict[str, Any]]:
    ds = _load_hf("HuggingFaceM4/the_cauldron", subset, "train", ctx.streaming)
    prog = _Progress(ctx.source, limit)
    rows: list[dict[str, Any]] = []
    for i, r in enumerate(ds):
        if limit and len(rows) >= limit:
            break
        imgs = r.get("images") or []
        texts = r.get("texts") or []
        if not imgs or not texts:
            continue
        stored = ctx.store.add_image(imgs[0])
        if stored is None:
            continue
        img_id, rel_path, _ = stored
        for t_idx, turn in enumerate(texts):
            if limit and len(rows) >= limit:
                break
            parsed = parse_cauldron_mc(turn.get("user", ""), turn.get("assistant", ""))
            if parsed is None:
                continue
            q, options, label = parsed
            rng = ctx.rng(i, t_idx, q)
            lowered = [c.lower() for c in options]
            if lowered in (["yes", "no"], ["no", "yes"]):
                is_yes = lowered[label] == "yes"
                opts, lbl = build_noul(is_yes, rng)
                qtype = "noul"
            else:
                perm = list(range(len(options)))
                rng.shuffle(perm)
                opts = [options[j] for j in perm]
                lbl = perm.index(label)
                qtype = "choice"
            it = make_item(
                source=ctx.source,
                task_family=f"{ctx.source}_{qtype}",
                qtype=qtype,
                use_case=use_case_fn(q),
                image_path=rel_path,
                parent_image_id=img_id,
                question_id=f"{i}_{t_idx}",
                instruction=q,
                candidates=opts,
                label=lbl,
                license_name=ctx.license_name,
            )
            if it:
                rows.append(it)
                prog.tick(len(rows), ctx.store, "rows")
    return _balance_yesno_rows(rows, limit, ctx.seed)


def _iter_cauldron_yesno(
    ctx: BuildContext,
    subset: str,
    use_case: str,
    limit: int,
    *,
    max_turns_per_img: int = 3,
    allow_prefix: bool = False,
) -> list[dict[str, Any]]:
    ds = _load_hf("HuggingFaceM4/the_cauldron", subset, "train", ctx.streaming)
    # Scan extra rows so ~50/50 Yes/No balancing hits the requested limit even on skewed datasets (e.g. hateful_memes)
    raw_cap = int(limit * 2.6) if limit else 0
    prog = _Progress(ctx.source, raw_cap)
    rows: list[dict[str, Any]] = []
    for i, r in enumerate(ds):
        if raw_cap and len(rows) >= raw_cap:
            break
        imgs = r.get("images") or []
        texts = r.get("texts") or []
        if not imgs or not texts:
            continue
        # Quick pre-check before decoding image
        valid_turns = []
        for t_idx, turn in enumerate(texts[:max_turns_per_img]):
            yn = parse_yesno(turn.get("assistant", ""), allow_prefix=allow_prefix)
            if yn is not None:
                q = strip_cauldron_boilerplate(turn.get("user", ""))
                if q:
                    valid_turns.append((t_idx, q, yn))
        if not valid_turns:
            continue
        stored = ctx.store.add_image(imgs[0])
        if stored is None:
            continue
        img_id, rel_path, _ = stored
        for t_idx, q, yn in valid_turns:
            rng = ctx.rng(i, t_idx, q)
            opts, lbl = build_noul(yn, rng)
            it = make_item(
                source=ctx.source,
                task_family=f"{ctx.source}_noul",
                qtype="noul",
                use_case=use_case,
                image_path=rel_path,
                parent_image_id=img_id,
                question_id=f"{i}_{t_idx}",
                instruction=q,
                candidates=opts,
                label=lbl,
                license_name=ctx.license_name,
            )
            if it:
                rows.append(it)
                prog.tick(len(rows), ctx.store, "rows")
    return _balance_yesno_rows(rows, limit, ctx.seed)


def _iter_cauldron_extractive(
    ctx: BuildContext,
    subset: str,
    use_case_fn: Callable[[str, str], str],
    limit: int,
    *,
    max_turns_per_img: int = 4,
    score_prob: float = 0.55,
    only_count_or_yesno: bool = False,
    split_ctx: bool = False,
    only_count: bool = False,
    reverse_shards: bool = False,
    max_count: int = 30,
) -> list[dict[str, Any]]:
    if reverse_shards:
        # Read the subset's last parquet shards first, away from the rows an earlier
        # source over the same subset read from the front (no bytes downloaded to skip).
        ds = _load_hf("HuggingFaceM4/the_cauldron", None, "train", ctx.streaming,
                      data_files=_cauldron_shards(subset, reverse=True))
    else:
        ds = _load_hf("HuggingFaceM4/the_cauldron", subset, "train", ctx.streaming)
    scan_cap = max(int(limit * 1.45), 180) if limit else 0
    prog = _Progress(ctx.source, scan_cap)
    pool = TemplateShapePool()
    buffered: list[tuple[str, str, str, str, str, str]] = []
    image_failures = 0
    for i, r in enumerate(ds):
        if scan_cap and len(buffered) >= scan_cap:
            break
        if image_failures >= 200 and not buffered:
            # e.g. the cauldron's clevr_math stores dead build-machine paths, not bytes;
            # stop before streaming the whole subset for nothing.
            raise RuntimeError(f"{ctx.source}: the first {image_failures} usable records of cauldron "
                               f"'{subset}' had no decodable image")
        imgs = r.get("images") or []
        texts = r.get("texts") or []
        if not imgs or not texts:
            continue

        turns_to_use = []
        for t_idx, turn in enumerate(texts[:max_turns_per_img]):
            ans = clean_answer(turn.get("assistant", ""))
            if not ans or ans.lower() in BAD_ANSWERS or len(ans) > 64:
                continue
            if split_ctx:
                s_ctx, q = split_context_and_question(turn.get("user", ""))
            else:
                s_ctx, q = "", strip_cauldron_boilerplate(turn.get("user", ""))
            if not q:
                continue
            if only_count_or_yesno or only_count:
                yn = parse_yesno(ans)
                val, pfx, sfx = parse_number(ans)
                is_cnt = val is not None and isinstance(val, int) and not pfx and not sfx and 0 <= val <= max_count and bool(_COUNT_Q_RE.search(q))
                if only_count and not is_cnt:
                    continue
                if yn is None and not is_cnt:
                    continue
            turns_to_use.append((t_idx, s_ctx, q, ans))

        if not turns_to_use:
            continue
        stored = ctx.store.add_image(imgs[0])
        if stored is None:
            image_failures += 1
            continue
        img_id, rel_path, _ = stored
        for t_idx, s_ctx, q, ans in turns_to_use:
            pool.add(q, ans)
            buffered.append((img_id, rel_path, f"{i}_{t_idx}", s_ctx, q, ans))
            prog.tick(len(buffered), ctx.store)

    rows: list[dict[str, Any]] = []
    for img_id, rel_path, qid, s_ctx, q, ans in buffered:
        it = _emit_numeric_or_choice(
            ctx,
            img_id=img_id,
            rel_path=rel_path,
            qid=qid,
            question=q,
            answer=ans,
            use_case=use_case_fn(q, ans),
            pool=pool,
            shared_context=s_ctx,
            score_prob=score_prob,
        )
        if it:
            rows.append(it)
    return _balance_yesno_rows(rows, limit, ctx.seed)


def build_ai2d(ctx: BuildContext, limit: int) -> list[dict[str, Any]]:
    return _iter_cauldron_mc(ctx, "ai2d", lambda _q: "rules", limit)


def build_visual7w(ctx: BuildContext, limit: int) -> list[dict[str, Any]]:
    return _iter_cauldron_mc(ctx, "visual7w", lambda _q: "everyday", limit)


def build_iconqa(ctx: BuildContext, limit: int) -> list[dict[str, Any]]:
    return _iter_cauldron_mc(
        ctx,
        "iconqa",
        lambda q: "maths" if _COUNT_Q_RE.search(q) else "games",
        limit,
    )


def build_vsr(ctx: BuildContext, limit: int) -> list[dict[str, Any]]:
    return _iter_cauldron_yesno(ctx, "vsr", "rules", limit, max_turns_per_img=4)


def build_hateful_memes(ctx: BuildContext, limit: int) -> list[dict[str, Any]]:
    return _iter_cauldron_yesno(ctx, "hateful_memes", "safety", limit, max_turns_per_img=2)


def build_figureqa(ctx: BuildContext, limit: int) -> list[dict[str, Any]]:
    return _iter_cauldron_yesno(ctx, "figureqa", "maths", limit, max_turns_per_img=2)


def build_visualmrc(ctx: BuildContext, limit: int) -> list[dict[str, Any]]:
    return _iter_cauldron_yesno(
        ctx, "visualmrc", "support", limit, max_turns_per_img=4, allow_prefix=True
    )


def build_infographic_vqa(ctx: BuildContext, limit: int) -> list[dict[str, Any]]:
    return _iter_cauldron_extractive(
        ctx,
        "infographic_vqa",
        lambda q, _a: "maths" if any(k in q.lower() for k in ("percent", "how many", "year", "total")) else "support",
        limit,
        max_turns_per_img=5,
        score_prob=0.55,
    )


def build_dvqa(ctx: BuildContext, limit: int) -> list[dict[str, Any]]:
    return _iter_cauldron_extractive(
        ctx,
        "dvqa",
        lambda _q, _a: "maths",
        limit,
        max_turns_per_img=3,
        score_prob=0.60,
    )


def build_tat_qa(ctx: BuildContext, limit: int) -> list[dict[str, Any]]:
    return _iter_cauldron_extractive(
        ctx,
        "tat_qa",
        lambda _q, _a: "finance",
        limit,
        max_turns_per_img=4,
        score_prob=0.80,
        split_ctx=True,
    )


def build_finqa(ctx: BuildContext, limit: int) -> list[dict[str, Any]]:
    ds = _load_hf("HuggingFaceM4/the_cauldron", "finqa", "train", ctx.streaming)
    prog = _Progress(ctx.source, limit)
    rows: list[dict[str, Any]] = []
    for i, r in enumerate(ds):
        if limit and len(rows) >= limit:
            break
        imgs = r.get("images") or []
        texts = r.get("texts") or []
        if not imgs or not texts:
            continue
        parsed_turns = []
        for t_idx, turn in enumerate(texts[:3]):
            parsed = parse_finqa_turn(turn.get("user", ""), turn.get("assistant", ""))
            if parsed is not None:
                parsed_turns.append((t_idx, *parsed))
        if not parsed_turns:
            continue
        stored = ctx.store.add_image(imgs[0])
        if stored is None:
            continue
        img_id, rel_path, _ = stored
        for t_idx, s_ctx, q, ans in parsed_turns:
            rng = ctx.rng(i, t_idx, q)
            yn = parse_yesno(ans)
            if yn is not None:
                opts, lbl = build_noul(yn, rng)
                it = make_item(
                    source=ctx.source,
                    task_family="finqa_noul",
                    qtype="noul",
                    use_case="finance",
                    image_path=rel_path,
                    parent_image_id=img_id,
                    question_id=f"{i}_{t_idx}",
                    instruction=q,
                    candidates=opts,
                    label=lbl,
                    license_name=ctx.license_name,
                    shared_context=s_ctx,
                )
            else:
                val, pfx, sfx = parse_number(ans)
                if val is None:
                    continue
                sc = build_ordered_numeric_score(
                    val,
                    rng,
                    prefix=pfx,
                    suffix=sfx,
                    k_choices=(5, 6),
                    allow_negative=(float(val) < 0),
                    use_commas=("," in ans),
                )
                if sc is None:
                    continue
                opts, lbl = sc
                it = make_item(
                    source=ctx.source,
                    task_family="finqa_score",
                    qtype="score",
                    use_case="finance",
                    image_path=rel_path,
                    parent_image_id=img_id,
                    question_id=f"{i}_{t_idx}",
                    instruction=q,
                    candidates=opts,
                    label=lbl,
                    license_name=ctx.license_name,
                    shared_context=s_ctx,
                    extra_meta={"gold_value": ans},
                )
            if it:
                rows.append(it)
                prog.tick(len(rows), ctx.store, "rows")
    return _balance_yesno_rows(rows, limit, ctx.seed)


def build_clevr(ctx: BuildContext, limit: int) -> list[dict[str, Any]]:
    return _iter_cauldron_extractive(
        ctx,
        "clevr",
        lambda q, _a: "maths" if _COUNT_Q_RE.search(q) else "games",
        limit,
        max_turns_per_img=3,
        score_prob=0.55,
    )


def build_vqav2(ctx: BuildContext, limit: int) -> list[dict[str, Any]]:
    """Use VQAv2 specifically for real-photo counting (NOT TallyQA!) and balanced yes/no."""
    return _iter_cauldron_extractive(
        ctx,
        "vqav2",
        lambda q, _a: "maths" if _COUNT_Q_RE.search(q) else "everyday",
        limit,
        max_turns_per_img=4,
        score_prob=0.55,
        only_count_or_yesno=True,
    )


# ---------------------------------------------------------------------------
# 19. Derived 5-point Visual Clarity / Legibility Score (train-only images!)
# ---------------------------------------------------------------------------
LEGIBILITY_PROMPTS = (
    "Rate the visual clarity and legibility of this image on the 5-point ordered scale.",
    "How sharp and readable is this image? Choose the best level on the ordered scale.",
    "Evaluate the overall visual quality and sharpness of this image on the scale below.",
)


def build_legibility_score(
    sources_dir: str,
    dest_dir: str,
    *,
    stage_dir: str | None,
    storage_mode: str,
    limit: int,
    seed: int,
    train_only_check: Callable[[str], bool],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Derive 5-point ordinal legibility score items strictly from train-split images.

    Because `train_only_check(parent_image_id)` is checked BEFORE generating any
    degraded variant, zero calib/lockbox parent images are ever touched.
    """
    rng = random.Random(seed + 7919)
    # Sample diverse clean images across already-built sources
    candidate_images: list[tuple[str, str, str, bytes]] = []  # (src, img_id, tar_or_file, bytes)
    source_names = sorted(
        d
        for d in os.listdir(sources_dir)
        if os.path.isdir(os.path.join(sources_dir, d)) and d not in ("legibility_score", "replay")
    )
    per_source_cap = max(50, (limit // max(1, len(source_names))) + 40)

    for src in source_names:
        sdir = os.path.join(sources_dir, src)
        tars = sorted(f for f in os.listdir(sdir) if f.endswith(".tar"))
        picked_src = 0
        if tars:
            for tf_name in tars:
                if picked_src >= per_source_cap:
                    break
                with tarfile.open(os.path.join(sdir, tf_name), "r") as tf:
                    members = [m for m in tf.getmembers() if m.isfile() and m.name.endswith(".jpg")]
                    rng.shuffle(members)
                    for m in members:
                        if picked_src >= per_source_cap:
                            break
                        img_id = os.path.splitext(os.path.basename(m.name))[0]
                        if not train_only_check(img_id):
                            continue
                        fh = tf.extractfile(m)
                        if fh is None:
                            continue
                        raw_bytes = fh.read()
                        candidate_images.append((src, img_id, m.name, raw_bytes))
                        picked_src += 1
        else:
            img_root = os.path.join(sdir, "images", src)
            if os.path.isdir(img_root):
                files = [f for f in os.listdir(img_root) if f.endswith(".jpg")]
                rng.shuffle(files)
                for fn in files[:per_source_cap]:
                    img_id = os.path.splitext(fn)[0]
                    if not train_only_check(img_id):
                        continue
                    with open(os.path.join(img_root, fn), "rb") as fh:
                        candidate_images.append((src, img_id, f"{src}/{fn}", fh.read()))

    rng.shuffle(candidate_images)
    rows: list[dict[str, Any]] = []
    with SourceImageStore(
        "legibility_score",
        dest_dir,
        stage_dir=stage_dir,
        storage_mode=storage_mode,
    ) as store:
        for idx, (orig_src, parent_img_id, _orig_rel, raw_bytes) in enumerate(candidate_images):
            if limit and len(rows) >= limit:
                break
            # Balance all 5 ordinal levels uniformly (0..4)
            level = idx % 5
            deg_bytes = degrade_for_legibility(raw_bytes, level)
            deg_id = f"legibility_{parent_img_id}_L{level}"
            _, rel_path = store.add_normalized_bytes(deg_bytes, image_id=deg_id)
            prompt = LEGIBILITY_PROMPTS[idx % len(LEGIBILITY_PROMPTS)]
            use_case = "support" if orig_src in ("docvqa", "rico_screenqa", "visualmrc", "cord_v2", "infographic_vqa") else "rules"
            it = make_item(
                source="legibility_score",
                task_family="legibility_ordinal_score",
                qtype="score",
                use_case=use_case,
                image_path=rel_path,
                parent_image_id=parent_img_id,  # preserves true parent image key for isolation!
                question_id=f"{parent_img_id}:L{level}",
                instruction=prompt,
                candidates=list(LEGIBILITY_SCALE),
                label=level,
                license_name=f"Derived legibility tier from {orig_src} training image",
                intervention="none" if level == 4 else f"legibility_L{level}",
                extra_meta={"origin_source": orig_src, "legibility_level": level + 1, "train_only": True},
            )
            if it:
                rows.append(it)
        store.finalize({r["image_path"] for r in rows})
        stats = {
            "source": "legibility_score",
            "rows": len(rows),
            "unique_images": store.unique_images,
            "shards": list(store.shard_files),
            "bytes": store.total_bytes,
        }
    return rows, stats


# ---------------------------------------------------------------------------
# 20. Optional GQA + SNLI-VE Replay Importer (anchor regression guard)
# ---------------------------------------------------------------------------
def import_replay_jsonls(
    jsonl_paths: list[str],
    dest_dir: str,
    *,
    stage_dir: str | None,
    storage_mode: str,
    limit: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Import existing GQA / SNLI-VE train JSONLs into Drive tar shards cleanly."""
    raw_rows: list[dict[str, Any]] = []
    for p in jsonl_paths:
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                meta = row.get("meta") or {}
                if meta.get("split", "train") != "train":
                    continue
                if not row.get("decision_supervised", 1):
                    continue
                assert_source_allowed(row.get("source", ""), row.get("task_family", ""))
                raw_rows.append(row)

    rng = random.Random(seed + 31337)
    rng.shuffle(raw_rows)
    if limit:
        raw_rows = raw_rows[:limit]

    rows: list[dict[str, Any]] = []
    skipped_missing = 0
    with SourceImageStore("replay", dest_dir, stage_dir=stage_dir, storage_mode=storage_mode) as store:
        for i, r in enumerate(raw_rows):
            img_p = r.get("image_path")
            if not img_p or not os.path.isfile(img_p):
                skipped_missing += 1
                continue
            stored = store.add_image(img_p)
            if stored is None:
                skipped_missing += 1
                continue
            img_id, rel_path, _ = stored
            src = str(r.get("source") or "replay")
            qtype = str(r.get("qtype") or "choice")
            use_case = "rules" if qtype == "claim" or "snli" in src else "everyday"
            lic = (r.get("meta") or {}).get("license") or f"{src} dataset terms"
            it = make_item(
                source=src,
                task_family=str(r.get("task_family") or f"{src}_{qtype}"),
                qtype=qtype,
                use_case=use_case,
                image_path=rel_path,
                parent_image_id=str(r.get("parent_image_id") or img_id),
                question_id=str(r.get("question_id") or i),
                instruction=str(r.get("instruction") or ""),
                candidates=r.get("candidates"),
                label=int(r["label"]),
                license_name=str(lic),
                shared_context=str(r.get("shared_context") or ""),
                extra_meta={"replay_anchor": True, "train_only": True},
            )
            if it:
                rows.append(it)
        store.finalize({r["image_path"] for r in rows})
        stats = {
            "source": "replay",
            "rows": len(rows),
            "skipped_missing_images": skipped_missing,
            "unique_images": store.unique_images,
            "shards": list(store.shard_files),
            "bytes": store.total_bytes,
        }
    return rows, stats


# ---------------------------------------------------------------------------
# Master Registry
# ---------------------------------------------------------------------------
SOURCE_REGISTRY: dict[str, SourceSpec] = {
    "scienceqa": SourceSpec(
        name="scienceqa",
        description="ScienceQA image choices and yes/no",
        license_name="ScienceQA dataset terms (CC-BY-NC-SA 4.0)",
        limits={"smoke": 100, "medium": 4000, "full": 6500},
        builder=build_scienceqa,
    ),
    "ai2d": SourceSpec(
        name="ai2d",
        description="AI2D science diagrams (native MC via the_cauldron)",
        license_name="AI2D dataset terms (Apache-2.0 / AI2)",
        limits={"smoke": 100, "medium": 2400, "full": 3000},
        builder=build_ai2d,
    ),
    "chartqa": SourceSpec(
        name="chartqa",
        description="HuggingFaceM4/ChartQA numeric score, categorical choice, and yes/no",
        license_name="ChartQA dataset terms (GPL-3.0)",
        limits={"smoke": 120, "medium": 10000, "full": 24000},
        builder=build_chartqa,
    ),
    "figureqa": SourceSpec(
        name="figureqa",
        description="FigureQA chart property verification yes/no (via the_cauldron)",
        license_name="FigureQA dataset terms (MIT)",
        limits={"smoke": 120, "medium": 7000, "full": 18000},
        builder=build_figureqa,
    ),
    "dvqa": SourceSpec(
        name="dvqa",
        description="DVQA bar chart reading choice/score (via the_cauldron)",
        license_name="DVQA dataset terms",
        limits={"smoke": 100, "medium": 4000, "full": 10000},
        builder=build_dvqa,
    ),
    "docvqa": SourceSpec(
        name="docvqa",
        description="HuggingFaceM4/DocumentVQA scanned documents, forms, and invoices",
        license_name="DocVQA dataset terms",
        limits={"smoke": 120, "medium": 9000, "full": 22000},
        builder=build_docvqa,
    ),
    "infographic_vqa": SourceSpec(
        name="infographic_vqa",
        description="InfographicVQA dense infographics (via the_cauldron)",
        license_name="InfographicVQA dataset terms",
        limits={"smoke": 100, "medium": 3500, "full": 7000},
        builder=build_infographic_vqa,
    ),
    "cord_v2": SourceSpec(
        name="cord_v2",
        description="CORD-v2 structured receipts (in-doc hard distractors, score, noul)",
        license_name="CORD-v2 dataset terms (CC-BY 4.0)",
        limits={"smoke": 100, "medium": 3000, "full": 4500},
        builder=build_cord_v2,
    ),
    "tat_qa": SourceSpec(
        name="tat_qa",
        description="TAT-QA financial tables and reports (via the_cauldron)",
        license_name="TAT-QA dataset terms (MIT)",
        limits={"smoke": 100, "medium": 3000, "full": 6000},
        builder=build_tat_qa,
    ),
    "finqa": SourceSpec(
        name="finqa",
        description="FinQA financial statement numerical & yes/no reasoning (via the_cauldron)",
        license_name="FinQA dataset terms (MIT)",
        limits={"smoke": 100, "medium": 2500, "full": 5000},
        builder=build_finqa,
    ),
    "rico_screenqa": SourceSpec(
        name="rico_screenqa",
        description="RICO-ScreenQA mobile UI screenshot QA",
        license_name="RICO-ScreenQA dataset terms (Apache-2.0)",
        limits={"smoke": 120, "medium": 8000, "full": 18000},
        builder=build_rico_screenqa,
    ),
    "visualmrc": SourceSpec(
        name="visualmrc",
        description="VisualMRC webpage screenshot yes/no verification (via the_cauldron)",
        license_name="VisualMRC dataset terms",
        limits={"smoke": 80, "medium": 2000, "full": 4000},
        builder=build_visualmrc,
    ),
    "aokvqa": SourceSpec(
        name="aokvqa",
        description="A-OKVQA commonsense visual MC (native 4-way human distractors)",
        license_name="A-OKVQA dataset terms (Apache-2.0)",
        limits={"smoke": 100, "medium": 7000, "full": 15000},
        builder=build_aokvqa,
    ),
    "visual7w": SourceSpec(
        name="visual7w",
        description="Visual7W native 4-way visual grounding MC (via the_cauldron)",
        license_name="Visual7W dataset terms (MIT)",
        limits={"smoke": 100, "medium": 7000, "full": 15000},
        builder=build_visual7w,
    ),
    "iconqa": SourceSpec(
        name="iconqa",
        description="IconQA icons, counting, and visual patterns (via the_cauldron)",
        license_name="IconQA dataset terms (CC-BY-NC-SA 4.0)",
        limits={"smoke": 100, "medium": 5000, "full": 12000},
        builder=build_iconqa,
    ),
    "vsr": SourceSpec(
        name="vsr",
        description="Visual Spatial Reasoning true/false spatial negatives (via the_cauldron)",
        license_name="VSR dataset terms (Apache-2.0)",
        limits={"smoke": 100, "medium": 3500, "full": 6500},
        builder=build_vsr,
    ),
    "hateful_memes": SourceSpec(
        name="hateful_memes",
        description="Hateful Memes multimodal safety/moderation noul (via the_cauldron)",
        license_name="Hateful Memes dataset terms",
        limits={"smoke": 100, "medium": 4000, "full": 8000},
        builder=build_hateful_memes,
    ),
    "clevr": SourceSpec(
        name="clevr",
        description="CLEVR compositional counting, spatial, and yes/no (via the_cauldron)",
        license_name="CLEVR dataset terms (CC-BY 4.0)",
        limits={"smoke": 120, "medium": 6000, "full": 15000},
        builder=build_clevr,
    ),
    "vqav2": SourceSpec(
        name="vqav2",
        description="VQAv2 real-photo counting (non-TallyQA) & balanced yes/no (via the_cauldron)",
        license_name="VQAv2 dataset terms (CC-BY 4.0)",
        limits={"smoke": 120, "medium": 7000, "full": 18000},
        builder=build_vqav2,
    ),
}

LEGIBILITY_LIMITS = {"smoke": 100, "medium": 2500, "full": 5000}
REPLAY_LIMITS = {"smoke": 200, "medium": 8000, "full": 15000}
