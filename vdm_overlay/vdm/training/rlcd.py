# Copyright 2026 Visual Jev contributors.
# Licensed under the Apache License, Version 2.0.
"""RLCD stage 1: reinforcement learning for calibrated decisions.

Implements Algorithm 1, stage 1 of OpenJev-RLCD v1 (arXiv 2609.38850):

* For each question x, sample M rationales r_i ~ pi_theta(. | x) at temperature 1.
* Read the option distribution after each rationale, u_i = softmax(option logits | x, r_i),
  with the same LM-head letter readout as the direct prompt ("Answer:" then " A".." P").
* Reward R_i = J(u_i, y), a proper score of the model's own probabilities:
  Brier J = 1 - ||u_i - e_y||^2 (= 2 u_y - ||u||^2), or log J = log u_i[y].
* Stage 1 is pathwise only, L = -(1/M) sum_i R_i, differentiated through u_theta.
  The rationales are sampled on-policy but not reinforced, so there is no
  score-function term, baseline or KL anchor.

Without a rationale this is exactly the Brier (or CE) loss on the readout: the
paper's section 5.4 says a direct scorer "has the same expected gradient as the
Brier loss", which `c_brier` already trains. The sampled rationale is what
makes RLCD different from supervised training.

Not implemented: stage 2 (reinforcing the rationales with c = 0.3 and a KL
anchor). v2 of the paper reports that "a second stage that also reinforced the
rationales gave no detectable improvement".
"""
from __future__ import annotations

import json
import os
import re
import time
from typing import Sequence

import torch
from PIL import Image

from vdm.models.prompts import CLAIM_OPTIONS, prefix_text, suffix_text

ASSISTANT_TURN = "<|im_start|>assistant\n"
_ANSWER = re.compile(r"answer\s*:", re.IGNORECASE)
_THINK_TAGS = ("<think>", "</think>")


def native_opener(processor) -> str:
    """What the chat template puts after the assistant tag with thinking off.

    Empty for Qwen3-VL-Instruct; the empty think block for Qwen3.5, whose
    template lives on the processor rather than the tokenizer. The paper samples
    rationales with the non-thinking template, so the model writes a short
    visible rationale rather than a long hidden thinking trace.
    """
    attempts = (
        (getattr(processor, "tokenizer", None), "x"),
        (processor, "x"),
        (processor, [{"type": "text", "text": "x"}]),
    )
    has_template, last_error = False, None
    for obj, content in attempts:
        if obj is None or not hasattr(obj, "apply_chat_template"):
            continue
        has_template = has_template or bool(getattr(obj, "chat_template", None))
        try:
            txt = obj.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                          add_generation_prompt=True, enable_thinking=False)
        except Exception as exc:          # e.g. an old jinja2; never fall back silently
            last_error = exc
            continue
        if isinstance(txt, list):
            txt = txt[0]
        if isinstance(txt, str) and ASSISTANT_TURN in txt:
            return txt.rsplit(ASSISTANT_TURN, 1)[1]
    if has_template:
        # an empty opener would start a thinking model's rationale in thinking mode
        raise RuntimeError(f"the chat template did not render, so the thinking-off opener is unknown: {last_error}")
    return ""


def options_of(item: dict) -> list[str]:
    if item["qtype"] == "claim" and not item.get("candidates"):
        return list(CLAIM_OPTIONS)
    return list(item["candidates"])


def reason_prompt(item: dict, opener: str) -> str:
    """The prompt a rationale is sampled from: it ends at the opened assistant turn."""
    return (prefix_text(item.get("shared_context") or "", reason=True)
            + suffix_text(item["instruction"], options_of(item), item["qtype"], reason=True, opener=opener))


def cut_rationale(text: str) -> str:
    """Keep what the model wrote before its own "Answer:"; the readout supplies that."""
    for tag in _THINK_TAGS:
        text = text.replace(tag, "")
    hit = _ANSWER.search(text)
    if hit:
        text = text[: hit.start()]
    return text.strip()


def generation_kwargs(do_sample: bool, temperature: float = 1.0) -> dict:
    """Overrides for every sampling knob a checkpoint's generation_config may set."""
    if do_sample:
        return dict(do_sample=True, temperature=float(temperature), top_k=0, top_p=1.0, min_p=None,
                    repetition_penalty=1.0)
    return dict(do_sample=False, temperature=None, top_k=None, top_p=None, min_p=None, repetition_penalty=1.0)


@torch.no_grad()
def sample_rationales(m, items: Sequence[dict], *, n_samples: int = 1, max_new_tokens: int = 256,
                      do_sample: bool = True, temperature: float = 1.0, opener: str = "",
                      batch_size: int = 32) -> list[dict]:
    """Generate `n_samples` rationales per item, item-major.

    Each entry is {"text", "n_tokens", "hit_cap"}. Sampling is from the policy
    itself: temperature 1 and no top-k, top-p or repetition penalty, whatever
    the checkpoint's generation_config asks for (Qwen ships top_k 20, top_p 0.8,
    which would make the rationales off-policy). Rows are left-padded.
    """
    was_training = m.backbone.training
    m.backbone.eval()
    tok = m.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    jobs = [(it, reason_prompt(it, opener)) for it in items for _ in range(n_samples)]
    images: dict[str, Image.Image] = {}
    out: list[dict] = []
    try:
        for s in range(0, len(jobs), batch_size):
            chunk = jobs[s: s + batch_size]
            imgs = []
            for it, _ in chunk:
                path = str(it["image_path"])
                if path not in images:
                    with Image.open(path) as im:
                        images[path] = im.convert("RGB")
                imgs.append(images[path])
            enc = m.processor(text=[t for _, t in chunk], images=imgs, return_tensors="pt",
                              padding=True, padding_side="left")
            enc = {k: (v.to(m.device_str) if torch.is_tensor(v) else v) for k, v in enc.items()}
            enc["pixel_values"] = enc["pixel_values"].to(m.backbone.dtype)
            gen = m.backbone.generate(
                **enc, max_new_tokens=max_new_tokens, stop_strings=["Answer:"], tokenizer=tok,
                pad_token_id=pad_id, **generation_kwargs(do_sample, temperature),
            )
            new = gen[:, enc["input_ids"].shape[1]:]
            for row in new:
                n = int((row != pad_id).sum())
                out.append({"text": cut_rationale(tok.decode(row, skip_special_tokens=True)),
                            "n_tokens": n, "hit_cap": n >= max_new_tokens})
            if len(images) > 256:
                images.clear()
    finally:
        m.backbone.train(was_training)
    return out


def proper_score(option_logits: torch.Tensor, labels: torch.Tensor, n_options: Sequence[int],
                 kind: str = "brier") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reward J(u, y) per row, the row's distribution u, and which rows carry a label.

    Brier: 1 - sum_k (u_k - 1[k=y])^2. Log: log u_y. Rows without a label get 0.
    """
    k_max = option_logits.shape[-1]
    n = torch.as_tensor(list(n_options), device=option_logits.device)
    real = torch.arange(k_max, device=option_logits.device)[None, :] < n[:, None]
    u = torch.softmax(option_logits.float().masked_fill(~real, float("-inf")), dim=-1)
    labels = labels.to(option_logits.device)
    valid = labels >= 0
    y = labels.clamp(min=0)
    if kind == "brier":
        onehot = torch.zeros_like(u).scatter_(1, y[:, None], 1.0)
        r = 1.0 - ((u - onehot) ** 2).sum(-1)
    elif kind == "log":
        r = torch.log(u.gather(1, y[:, None]).squeeze(1).clamp_min(1e-12))
    else:
        raise ValueError(kind)
    return r * valid, u, valid


def stage1_step(m, items: Sequence[dict], collator, *, n_samples: int, max_new_tokens: int,
                score: str, opener: str, gen_batch: int, micro_batch: int) -> dict[str, float]:
    """Sample, score and backpropagate one RLCD stage-1 batch. The caller steps the optimizer.

    The loss is -(1/N) sum R over the N labelled (question, rationale) rows, so
    a batch of B questions with M rationales each weighs like the paper's
    -(1/M) sum_i R_i averaged over questions.
    """
    t0 = time.time()
    samples = sample_rationales(m, items, n_samples=n_samples, max_new_tokens=max_new_tokens,
                                do_sample=True, temperature=1.0, opener=opener, batch_size=gen_batch)
    t_gen = time.time() - t0
    rows = [dict(it, rationale=samples[i * n_samples + j]["text"])
            for i, it in enumerate(items) for j in range(n_samples)]
    n_labelled = sum(1 for it in rows if it.get("decision_supervised") and it.get("label") is not None)
    if n_labelled == 0:
        raise RuntimeError("RLCD batch has no labelled questions")
    reward_sum = correct = conf_sum = 0.0
    for s in range(0, len(rows), micro_batch):
        b = collator(rows[s: s + micro_batch])
        out = m.forward_train(
            pixel_values=b["pixel_values"].to(m.device_str, m.backbone.dtype),
            image_grid_thw=b["image_grid_thw"].to(m.device_str),
            input_ids=b["input_ids"].to(m.device_str),
            position_ids=None,
            attention_mask=b["attention_mask"].to(m.device_str),
            readout_index=b["readout_index"],
            qtypes=b["qtypes"], n_options=b["n_options"],
            attention_mode="causal",
        )
        r, u, valid = proper_score(out["lm_option_logits"], b["labels"], b["n_options"], score)
        (-r.sum() / n_labelled).backward()
        with torch.no_grad():
            reward_sum += float(r.sum())
            top = u.argmax(-1)
            correct += float(((top == b["labels"].to(top.device)) & valid).sum())
            conf_sum += float((u.max(-1).values * valid).sum())
    lens = [s["n_tokens"] for s in samples]
    return {
        "loss": -reward_sum / n_labelled,
        "reward": reward_sum / n_labelled,
        "accuracy": correct / n_labelled,
        "confidence": conf_sum / n_labelled,
        "rationale_tokens": sum(lens) / len(lens),
        "empty_rationale": sum(1 for s in samples if not s["text"]) / len(samples),
        "hit_cap": sum(1 for s in samples if s["hit_cap"]) / len(samples),
        "gen_s": t_gen,
        "train_s": time.time() - t0 - t_gen,
    }


def fill_rationales(m, items: Sequence[dict], cache_path: str, *, tag: str, decode: str = "greedy",
                    max_new_tokens: int = 256, opener: str = "", batch_size: int = 32) -> tuple[dict, dict]:
    """One rationale per item for evaluation, cached in an append-only jsonl.

    Rows record `tag` (the adapter that wrote them); rows from another tag are
    ignored, so a cache never mixes checkpoints. Returns ({item_id: rationale},
    stats for the items generated in this call).
    """
    have: dict[str, dict] = {}
    if os.path.isfile(cache_path):
        with open(cache_path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    if r.get("tag") == tag and r.get("decode") == decode:
                        have[r["item_id"]] = r
    todo = [it for it in items if it["item_id"] not in have]
    # images of a similar size batch together with less padding waste
    todo.sort(key=lambda it: str(it["image_path"]))
    print(f"[RATIONALE] {len(items) - len(todo):,} cached, generating {len(todo):,} ({decode})", flush=True)
    t0 = time.time()
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    n_tok = n_cap = n_empty = 0
    with open(cache_path, "a", encoding="utf-8") as fh:
        for s in range(0, len(todo), batch_size):
            chunk = todo[s: s + batch_size]
            got = sample_rationales(m, chunk, n_samples=1, max_new_tokens=max_new_tokens,
                                    do_sample=decode == "sample", opener=opener, batch_size=batch_size)
            for it, g in zip(chunk, got):
                rec = {"item_id": it["item_id"], "tag": tag, "decode": decode, "rationale": g["text"],
                       "n_tokens": g["n_tokens"], "hit_cap": g["hit_cap"]}
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                have[it["item_id"]] = rec
                n_tok += g["n_tokens"]
                n_cap += int(g["hit_cap"])
                n_empty += int(not g["text"])
            fh.flush()
            done = min(s + batch_size, len(todo))
            if (s // batch_size) % 10 == 0:
                print(f"  [RATIONALE] {done:,}/{len(todo):,} ({time.time() - t0:.0f}s)", flush=True)
    n = max(1, len(todo))
    stats = {
        "generated": len(todo),
        "gen_sec_per_item_batched": round((time.time() - t0) / n, 4) if todo else None,
        "mean_tokens": round(n_tok / n, 1) if todo else None,
        "hit_cap_frac": round(n_cap / n, 4) if todo else None,
        "empty_frac": round(n_empty / n, 4) if todo else None,
    }
    return {k: v["rationale"] for k, v in have.items()}, stats
