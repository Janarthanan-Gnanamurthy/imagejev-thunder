"""Write the first broader training slice onto Google Drive.

Colab usage, after the Drive mount:

    python corpus/build_drive_slice.py --drive /content/drive/MyDrive/imagejev-thunder

Rows are the Visual Jev item shape. ScienceQA image questions become choices,
and yes/no ScienceQA questions become noul. Numeric ChartQA answers become
score questions whose other options are nearby values. TextVQA, TallyQA,
JevBench and ImageJevBench are not used.

Nothing here is an evaluation split. meta.split is train.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import random

from datasets import load_dataset
from PIL import Image


def stable_id(*parts: object) -> str:
    raw = "\x1f".join(str(p) for p in parts).encode()
    return hashlib.sha1(raw).hexdigest()[:16]


def item(
    *,
    source: str,
    family: str,
    qtype: str,
    image_rel: str,
    image_id: str,
    question_id: str,
    instruction: str,
    candidates: list[str],
    label: int,
    shared_context: str = "",
    extra: dict | None = None,
) -> dict:
    base = stable_id(source, image_id, question_id, instruction)
    meta = {
        "split": "train",
        "license": extra.get("license") if extra else None,
        "label_source": "dataset_gold",
        "role": "train",
    }
    if extra:
        meta.update(extra)
        meta["split"] = "train"
        meta["label_source"] = "dataset_gold"
        meta["role"] = "train"
    return {
        "item_id": base + ":orig",
        "base_id": base,
        "source": source,
        "task_family": family,
        "qtype": qtype,
        "image_path": image_rel,
        "parent_image_path": image_rel,
        "parent_image_id": image_id,
        "question_id": question_id,
        "shared_context": shared_context,
        "instruction": instruction.strip(),
        "candidates": candidates,
        "label": label,
        "answerable": 1,
        "decision_supervised": 1,
        "intervention": "none",
        "intervention_chain": [],
        "meta": meta,
    }


def save_image(image, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.isfile(path) and os.path.getsize(path) > 0:
        return
    if isinstance(image, (bytes, bytearray)):
        image = Image.open(io.BytesIO(image))
    elif isinstance(image, dict):
        raw = image.get("bytes")
        image = Image.open(io.BytesIO(raw)) if raw else Image.open(image["path"])
    elif not isinstance(image, Image.Image):
        image = Image.open(image)
    image = image.convert("RGB")
    image.save(path, quality=90)


def as_number(text: str):
    cleaned = str(text).strip().replace(",", "").replace("%", "")
    if not cleaned:
        return None
    try:
        value = float(cleaned)
    except ValueError:
        return None
    if abs(value - round(value)) < 1e-6:
        return int(round(value))
    return round(value, 2)


def show_number(value) -> str:
    if isinstance(value, float):
        return f"{value:.2f}".rstrip("0").rstrip(".")
    return str(value)


def score_options(gold) -> list[str] | None:
    if isinstance(gold, float):
        steps = [gold + delta for delta in (-2, -1, -0.5, 0.5, 1, 2)]
    else:
        steps = [gold + delta for delta in (-10, -5, -2, -1, 1, 2, 5, 10)]
    values = []
    for value in [gold, *steps]:
        if isinstance(gold, int):
            value = int(value)
        text = show_number(value)
        if text not in values:
            values.append(text)
    if len(values) < 2 or len(values) > 16:
        return None
    return values


def write_row(fh, row: dict) -> None:
    fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_scienceqa(drive: str, limit: int, fh) -> int:
    ds = load_dataset("derek-thomas/ScienceQA", split="train")
    n = 0
    for i, row in enumerate(ds):
        if limit and n >= limit:
            break
        image = row.get("image")
        choices = [str(c).strip() for c in (row.get("choices") or []) if str(c).strip()]
        answer = row.get("answer")
        question = str(row.get("question") or "").strip()
        if image is None or not question or not isinstance(answer, int):
            continue
        if not 0 <= answer < len(choices) or not 2 <= len(choices) <= 16:
            continue
        lowered = [c.lower() for c in choices]
        qtype = "noul" if lowered == ["yes", "no"] or lowered == ["no", "yes"] else "choice"
        if qtype == "noul" and len(choices) != 2:
            continue
        image_id = f"scienceqa-{i:06d}"
        rel = f"images/scienceqa/{image_id}.jpg"
        save_image(image, os.path.join(drive, rel.replace("/", os.sep)))
        hint = str(row.get("hint") or "").strip()
        write_row(fh, item(
            source="scienceqa",
            family="scienceqa_noul" if qtype == "noul" else "scienceqa_choice",
            qtype=qtype,
            image_rel=rel,
            image_id=image_id,
            question_id=str(i),
            instruction=question,
            candidates=choices,
            label=answer,
            shared_context=hint,
            extra={
                "license": "ScienceQA dataset terms",
                "subject": row.get("subject"),
                "topic": row.get("topic"),
            },
        ))
        n += 1
        if n % 500 == 0:
            fh.flush()
            print(f"scienceqa {n}", flush=True)
    print(f"scienceqa kept {n}", flush=True)
    return n


def chart_fields(row: dict):
    image = row.get("image") or row.get("img")
    question = row.get("query") or row.get("question") or ""
    answer = row.get("label")
    if answer is None:
        answer = row.get("answer")
    return image, str(question).strip(), answer


def build_chartqa(drive: str, limit: int, fh) -> int:
    ds = load_dataset("ahmed-masry/ChartQA", split="train")
    n = 0
    for i, row in enumerate(ds):
        if limit and n >= limit:
            break
        image, question, answer = chart_fields(row)
        if image is None or not question or answer is None:
            continue
        gold = as_number(str(answer))
        if gold is None:
            continue
        options = score_options(gold)
        if options is None:
            continue
        rng = random.Random(stable_id("chartqa", i, question))
        gold_text = show_number(gold)
        rng.shuffle(options)
        if gold_text not in options:
            continue
        image_id = f"chartqa-{i:06d}"
        rel = f"images/chartqa/{image_id}.jpg"
        save_image(image, os.path.join(drive, rel.replace("/", os.sep)))
        write_row(fh, item(
            source="chartqa",
            family="chartqa_score",
            qtype="score",
            image_rel=rel,
            image_id=image_id,
            question_id=str(i),
            instruction=question,
            candidates=options,
            label=options.index(gold_text),
            extra={"license": "ChartQA dataset terms", "gold_value": gold_text},
        ))
        n += 1
        if n % 500 == 0:
            fh.flush()
            print(f"chartqa {n}", flush=True)
    print(f"chartqa kept {n}", flush=True)
    return n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--drive", required=True, help="Google Drive project folder")
    parser.add_argument("--scienceqa-limit", type=int, default=0, help="0 keeps every usable row")
    parser.add_argument("--chartqa-limit", type=int, default=0, help="0 keeps every numeric row")
    args = parser.parse_args()
    os.makedirs(args.drive, exist_ok=True)
    out = os.path.join(args.drive, "work", "slice1_train.jsonl")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    print("writing", out, flush=True)
    with open(out, "w", encoding="utf-8") as fh:
        science = build_scienceqa(args.drive, args.scienceqa_limit, fh)
        charts = build_chartqa(args.drive, args.chartqa_limit, fh)
    summary = {"scienceqa": science, "chartqa_score": charts, "path": out}
    with open(os.path.join(args.drive, "work", "slice1_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
