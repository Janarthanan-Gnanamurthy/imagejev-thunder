# Modified from Visual Jev (Apache-2.0, Guanxu Yu and Yuhang Yao).
# forward_train accepts an optional two-way mask and residual-stream capture
# used by the lightning routine. The execution paths also return the readout
# residual when `capture_layers` is set; their logits are unchanged.
# The backbone is loaded by its config, so hybrid towers such as Qwen3.5 load
# too; they run through `run_full_batch` (see "Hybrid towers" below).
"""The visual decision model and its four execution paths.

Model
-----
A Qwen3-VL backbone plus three small heads read off the hidden state at the
readout position (the ":" of "Answer:"):

  choice_head  -> K_MAX slot logits, masked to the K options actually present
  claim_head   -> 3 logits (supported / contradicted / not-determined)
  answer_head  -> 1 logit, "is there enough evidence in this observation"

The LM-head readout of the untouched backbone is kept available at the same
position, so the "does a decision head help at all" comparison (B1 vs. B2) does
not confound the readout change with the training change (plan 5.1).

Execution paths
---------------
All four produce the *same* logits by construction; `bench/parity.py` measures
how well that holds numerically.

  independent        image re-encoded and full sequence re-run per question
  vision_cache       image encoded once, full language sequence re-run
  prefix_share       prefix prefilled once, KV forked, suffixes run serially
  prefix_share_batch prefix prefilled once, suffixes run as one padded batch

Qwen3-VL specifics that shape this implementation:
* DeepStack re-injects visual features into *text* layers 0..2, but only at
  image-token positions, which all live in the shared prefix.  The prefix KV
  therefore captures the whole DeepStack contribution and suffix forwards must
  pass `deepstack_visual_embeds=None`.
* M-RoPE position ids are 3-D and image tokens consume a 2-D span, so suffix
  position ids cannot be derived from a token count.  We compute them once for
  the full sequence with `get_rope_index` and slice, which keeps the shared and
  independent paths on identical positions.

Hybrid towers (Qwen3.5: three of every four layers are Gated DeltaNet linear
attention with a recurrent state, no DeepStack):
* A forked KV prefix cannot hold a recurrent state, and the left-padded batch
  paths feed pad columns through that state. Those paths refuse a hybrid
  tower. `run_full_batch` runs each full sequence through the model's own
  forward instead, right-padded, and reads at each row's last real token.
  `run_group` picks the right path for either kind of tower.
* Two-way attention reaches only the full-attention layers (one in four); the
  linear-attention layers read left to right. `forward_train` therefore passes
  one mask per layer type, which is how H2O-Lightning-4B reads and was trained.
  `two_way_takes_effect` checks that the installed transformers honours it.
"""
from __future__ import annotations

import contextlib
import dataclasses
from typing import Sequence

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor
from transformers.cache_utils import DynamicCache

from .prompts import (
    CLAIM_OPTIONS,
    LETTERS,
    option_token_strings,
    prefix_text,
    readout_text,
    split_ids,
    suffix_text,
)

K_MAX = 16
CLAIM_CLASSES = 3
# Gated DeltaNet projections of a hybrid tower that LoRA adapts, next to the
# attention and MLP projections: the q/k/v input, the output gate, the output.
LINEAR_ATTENTION_LORA_TARGETS = ("in_proj_qkv", "in_proj_z", "out_proj")


def is_hybrid_config(config) -> bool:
    """True when the language tower has layers other than full attention (e.g. Qwen3.5)."""
    text = getattr(config, "text_config", None) or config
    return any(t != "full_attention" for t in (getattr(text, "layer_types", None) or ()))


# --------------------------------------------------------------------------- #
# prepared inputs
# --------------------------------------------------------------------------- #
@dataclasses.dataclass
class PreparedGroup:
    """One image + shared context, with N questions hanging off it."""

    prefix_ids: torch.Tensor                 # [P]
    suffix_ids: list[torch.Tensor]           # N x [S_i]
    pixel_values: torch.Tensor
    image_grid_thw: torch.Tensor
    position_ids: list[torch.Tensor]         # N x [3, P+S_i]
    qtypes: list[str]
    n_options: list[int]
    image_token_id: int

    @property
    def n_questions(self) -> int:
        return len(self.suffix_ids)

    @property
    def prefix_len(self) -> int:
        return int(self.prefix_ids.shape[0])


# --------------------------------------------------------------------------- #
# heads
# --------------------------------------------------------------------------- #
class DecisionHeads(nn.Module):
    """Task-typed heads shared across datasets (plan 5.1: one head per *type*,
    never one per dataset)."""

    def __init__(self, hidden: int, k_max: int = K_MAX, dropout: float = 0.0):
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)
        self.choice = nn.Linear(hidden, k_max)
        self.claim = nn.Linear(hidden, CLAIM_CLASSES)
        self.answerable = nn.Linear(hidden, 1)
        for lin in (self.choice, self.claim, self.answerable):
            nn.init.normal_(lin.weight, std=0.01)
            nn.init.zeros_(lin.bias)

    def forward(self, h: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.drop(self.norm(h))
        return {
            "choice": self.choice(h),
            "claim": self.claim(h),
            "answerable": self.answerable(h).squeeze(-1),
        }


# --------------------------------------------------------------------------- #
# model
# --------------------------------------------------------------------------- #
class VDM(nn.Module):
    def __init__(
        self,
        model_path: str,
        dtype: torch.dtype = torch.bfloat16,
        device: str = "cuda",
        attn_implementation: str = "sdpa",
        with_heads: bool = True,
        device_map: str | dict | None = None,
        max_memory: dict | None = None,
    ):
        """`device_map` (e.g. "auto" with `max_memory`) splits the backbone over
        several GPUs for evaluation when one card cannot hold it; `device` must
        then name the card that holds the embeddings, normally "cuda:0"."""
        super().__init__()
        self.model_path = model_path
        self.device_str = device
        self.processor = AutoProcessor.from_pretrained(model_path)
        self.tokenizer = self.processor.tokenizer
        self.config = AutoConfig.from_pretrained(model_path)
        # Qwen3-VL loads as Qwen3VLForConditionalGeneration exactly as before;
        # Qwen3.5 as Qwen3_5ForConditionalGeneration.
        if device_map is None:
            self.backbone = AutoModelForImageTextToText.from_pretrained(
                model_path, dtype=dtype, attn_implementation=attn_implementation
            ).to(device)
        else:
            self.backbone = AutoModelForImageTextToText.from_pretrained(
                model_path, dtype=dtype, attn_implementation=attn_implementation,
                device_map=device_map, max_memory=max_memory,
            )
        self.backbone.eval()
        self.is_hybrid = is_hybrid_config(self.config)
        hidden = self.config.text_config.hidden_size
        self.heads = DecisionHeads(hidden).to(device=device, dtype=torch.float32) if with_heads else None
        self.image_token_id = self.config.image_token_id
        # only the answer-SFT baseline needs the full vocabulary head output
        self.keep_full_lm_logits = False
        self._option_ids = self._build_option_ids()
        # language-tower layer indices whose readout residual the execution
        # paths return as out["residual"] (for the calibrator); None = off
        self.capture_layers: tuple[int, ...] | None = None
        # how run_group reads a prompt: "causal" (one-way) or "bidirectional" (two-way)
        self.read_mode = "causal"

    @property
    def option_token_ids(self) -> torch.Tensor:
        """Vocabulary ids of " A", " B", ... -- the answer-SFT targets."""
        return self._option_ids

    # ------------------------- backbone unwrapping ------------------------- #
    @property
    def vl(self):
        """The ...ForConditionalGeneration model, whether or not PEFT wrapped it.

        `get_peft_model` inserts PeftModel -> LoraModel in front of the model,
        so `self.backbone.model` stops meaning what it meant before LoRA was
        attached.  Everything below goes through here instead.
        """
        b = self.backbone
        get_base = getattr(b, "get_base_model", None)
        return get_base() if callable(get_base) else b

    @property
    def vl_model(self):
        """The inner model (vision tower + language tower, no LM head)."""
        return self.vl.model

    @property
    def lm_head(self):
        return self.vl.lm_head

    @property
    def dtype(self):
        return self.vl.dtype

    # ---------------- option token ids for the LM-head readout -------------- #
    def _build_option_ids(self) -> torch.Tensor:
        """First token id of " A", " B", ... -- verified to be single tokens."""
        ids = []
        for s in option_token_strings(K_MAX):
            t = self.tokenizer(s, add_special_tokens=False)["input_ids"]
            if len(t) != 1:
                raise AssertionError(f"option string {s!r} is not a single token: {t}")
            ids.append(t[0])
        return torch.tensor(ids, device=self.device_str)

    # ------------------------------ preparation ---------------------------- #
    def prepare_group(
        self,
        image,
        questions: Sequence[dict],
        shared_context: str = "",
        reason: bool = False,
        opener: str = "",
    ) -> PreparedGroup:
        """Tokenize one image (or a list of images) with N questions into a
        prefix + N suffixes.

        `questions` entries need `instruction`, `candidates` (or qtype "claim")
        and `qtype`; `list_options=False` leaves the option lines out.
        `reason=True` is the RLCD prompt: each question's `rationale` is written
        into the assistant turn before "Answer:", as the training collator does.
        """
        images = list(image) if isinstance(image, (list, tuple)) else [image]
        pre_txt = prefix_text(shared_context, n_images=len(images), reason=reason)
        # The processor expands <|image_pad|> to the real number of visual
        # tokens; we run it on the prefix text alone so the expansion is shared.
        enc = self.processor(text=[pre_txt], images=images, return_tensors="pt")
        prefix_ids = enc["input_ids"][0]
        pixel_values = enc["pixel_values"]
        image_grid_thw = enc["image_grid_thw"]

        suffix_ids: list[torch.Tensor] = []
        position_ids: list[torch.Tensor] = []
        qtypes: list[str] = []
        n_options: list[int] = []
        for q in questions:
            # a claim item may carry its options reordered (option-permutation
            # robustness); without them it reads the fixed CLAIM_OPTIONS order
            opts = (CLAIM_OPTIONS if q["qtype"] == "claim" and not q.get("candidates")
                    else list(q["candidates"]))
            if len(opts) > K_MAX:
                raise ValueError(f"{len(opts)} options exceeds K_MAX={K_MAX}; reject, do not truncate")
            suf_txt = suffix_text(q["instruction"], opts, q["qtype"], q.get("list_options", True),
                                  reason=reason, opener=opener)
            if reason:
                suf_txt += readout_text(q.get("rationale", ""))
            suf = self.tokenizer(suf_txt, add_special_tokens=False)["input_ids"]
            suffix_ids.append(torch.tensor(suf, dtype=torch.long))
            qtypes.append(q["qtype"])
            n_options.append(len(opts))

            full = torch.cat([prefix_ids, suffix_ids[-1]])[None]           # [1, P+S]
            mm = (full == self.image_token_id).to(torch.int32)
            pos, _ = self.vl_model.get_rope_index(
                full.to(self.device_str),
                mm_token_type_ids=mm.to(self.device_str),
                image_grid_thw=image_grid_thw.to(self.device_str),
            )
            position_ids.append(pos[:, 0])                                  # [3, P+S]

        return PreparedGroup(
            prefix_ids=prefix_ids,
            suffix_ids=suffix_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            position_ids=position_ids,
            qtypes=qtypes,
            n_options=n_options,
            image_token_id=self.image_token_id,
        )

    # ------------------------------ vision --------------------------------- #
    def encode_vision(self, pixel_values: torch.Tensor, image_grid_thw: torch.Tensor):
        out = self.vl_model.get_image_features(
            pixel_values.to(self.device_str, self.dtype),
            image_grid_thw.to(self.device_str),
            return_dict=True,
        )
        image_embeds = torch.cat(out.pooler_output, dim=0)
        # newer transformers return each DeepStack level per image, like pooler_output
        deepstack = out.deepstack_features
        if deepstack:
            deepstack = [torch.cat(d, dim=0) if isinstance(d, (list, tuple)) else d for d in deepstack]
        return image_embeds, deepstack

    def _embed(self, ids: torch.Tensor, image_embeds: torch.Tensor | None):
        """Token embeddings with visual embeddings scattered into image slots."""
        emb = self.vl_model.get_input_embeddings()(ids)
        mask = ids == self.image_token_id
        if image_embeds is not None and mask.any():
            emb = emb.clone()
            emb[mask] = image_embeds.to(emb.dtype)
        return emb, mask

    # ------------------------------ readout -------------------------------- #
    def _readout(self, hidden_last: torch.Tensor, qtypes: Sequence[str], n_options: Sequence[int]):
        """Turn the readout-position hidden state into logits for each output type."""
        out: dict[str, torch.Tensor] = {}
        head = self.lm_head
        option_ids = self._option_ids.to(head.weight.device)   # differs under a split device_map
        # Option logits in float32 from the K_MAX option rows of the LM head: a bf16
        # head rounds a logit of 20 by up to ~0.08, which the calibrator then fits.
        # H2O-Lightning serves its output head in float32 for the same reason.
        rows = head.weight.index_select(0, option_ids).float()
        opt = hidden_last.to(rows.device).float() @ rows.T
        if getattr(head, "bias", None) is not None:
            opt = opt + head.bias.index_select(0, option_ids).float()
        out["lm_option_logits"] = opt
        if self.keep_full_lm_logits:
            # answer-SFT trains the LM head over the whole vocabulary, not over
            # a pre-restricted option set; the restriction belongs at readout.
            out["lm_logits"] = head(hidden_last.to(self.dtype))
        if self.heads is not None:
            h = self.heads(hidden_last.float())
            out.update({k: v.float() for k, v in h.items()})
        # Mask slots that this item does not actually have.
        n = hidden_last.shape[0]
        slot_mask = torch.zeros(n, K_MAX, dtype=torch.bool, device=hidden_last.device)
        for i, k in enumerate(n_options):
            slot_mask[i, :k] = True
        out["slot_mask"] = slot_mask
        out["qtypes"] = list(qtypes)
        return out

    # --------------------------- residual capture -------------------------- #
    @contextlib.contextmanager
    def _capture_last(self):
        """Record the last-column residual after each `capture_layers` layer
        for every language forward run inside the block.

        Every execution path puts the readout in the last column, so the
        captured rows line up with the readout rows. Only the forwards that
        end at the readout go inside the block; a prefix prefill does not.
        Yields None, and does nothing, when `capture_layers` is unset.
        """
        if not self.capture_layers:
            yield None
            return
        layers = self._language_layers()
        store: dict[int, list[torch.Tensor]] = {index: [] for index in self.capture_layers}
        handles = []
        for index in self.capture_layers:
            if index < 0 or index >= len(layers):
                raise ValueError(f"residual layer {index} is outside 0..{len(layers) - 1}")

            def _hook(module, inputs, output, index=index):
                hidden = output[0] if isinstance(output, tuple) else output
                store[index].append(hidden[:, -1].detach().float())

            handles.append(layers[index].register_forward_hook(_hook))
        try:
            yield store
        finally:
            for handle in handles:
                handle.remove()

    def _attach_residual(self, out: dict, store: dict | None) -> dict:
        """Add out["residual"] = [N, len(capture_layers) * hidden], layers in order."""
        if store:
            out["residual"] = torch.cat(
                [torch.cat(store[index], dim=0) for index in self.capture_layers], dim=-1
            )
        return out

    def _full_attention_only(self, path: str) -> None:
        if self.is_hybrid:
            raise NotImplementedError(
                f"{path} forks a KV prefix or left-pads through the language tower, which a hybrid "
                "(linear-attention) tower cannot do exactly; use run_group or run_full_batch"
            )

    # =============================== paths ================================= #
    def run_group(self, g: PreparedGroup) -> dict[str, torch.Tensor]:
        """The fastest exact path for this tower and `read_mode`: what the eval scripts call.

        A two-way read needs the whole prompt in one forward, so it cannot share a
        prefix either (H2O: "does not share a record through the prefix cache").
        """
        if self.is_hybrid or self.read_mode != "causal":
            return self.run_full_batch(g, attention_mode=self.read_mode)
        return self.run_prefix_share_batch(g) if g.n_questions > 1 else self.run_independent(g)

    @torch.no_grad()
    def run_full_batch(self, g: PreparedGroup, chunk: int = 8,
                       attention_mode: str = "causal") -> dict[str, torch.Tensor]:
        """Each question as its own full sequence through the model's own forward,
        `chunk` rows at a time, right-padded and read at each row's last real token.

        The image is re-encoded on every row. Pad columns follow the readout and
        are masked as keys, so neither a causal nor a two-way read sees them; this
        is exact for any tower, including linear-attention layers with a recurrent
        state.
        """
        pad_id = self.tokenizer.pad_token_id or self.tokenizer.eos_token_id
        px = g.pixel_values.to(self.device_str, self.dtype)
        grid = g.image_grid_thw.to(self.device_str)
        parts = []
        for start in range(0, g.n_questions, chunk):
            rows = range(start, min(g.n_questions, start + chunk))
            fulls = [torch.cat([g.prefix_ids, g.suffix_ids[i]]) for i in rows]
            lens = torch.tensor([int(f.shape[0]) for f in fulls])
            ids = torch.full((len(fulls), int(lens.max())), pad_id, dtype=torch.long)
            attn = torch.zeros_like(ids)
            for r, f in enumerate(fulls):
                ids[r, : f.shape[0]] = f
                attn[r, : f.shape[0]] = 1
            n = len(fulls)
            parts.append(self.forward_train(
                pixel_values=px.repeat(n, *([1] * (px.dim() - 1))),
                image_grid_thw=grid.repeat(n, 1),
                input_ids=ids.to(self.device_str),
                position_ids=None,
                attention_mask=attn.to(self.device_str),
                readout_index=lens - 1,
                qtypes=[g.qtypes[i] for i in rows],
                n_options=[g.n_options[i] for i in rows],
                attention_mode=attention_mode,
                capture_layers=self.capture_layers,
            ))
        out: dict = {}
        for key, value in parts[0].items():
            if isinstance(value, torch.Tensor):
                out[key] = torch.cat([p[key] for p in parts], dim=0)
            else:
                out[key] = [v for p in parts for v in p[key]]
        return out

    @torch.no_grad()
    def run_independent(self, g: PreparedGroup) -> dict[str, torch.Tensor]:
        """Full repeat: the image is re-encoded for every question."""
        hs = []
        with self._capture_last() as store:
            for i in range(g.n_questions):
                full = torch.cat([g.prefix_ids, g.suffix_ids[i]])[None].to(self.device_str)
                mm = (full == self.image_token_id).to(torch.int32)
                out = self.vl_model(
                    input_ids=full,
                    pixel_values=g.pixel_values.to(self.device_str, self.dtype),
                    image_grid_thw=g.image_grid_thw.to(self.device_str),
                    mm_token_type_ids=mm,
                    position_ids=g.position_ids[i][:, None].to(self.device_str),
                    use_cache=False,
                )
                hs.append(out.last_hidden_state[0, -1])
        return self._attach_residual(self._readout(torch.stack(hs), g.qtypes, g.n_options), store)

    @torch.no_grad()
    def run_vision_cache(self, g: PreparedGroup) -> dict[str, torch.Tensor]:
        """Vision encoder runs once; the language model still re-reads the prefix."""
        self._full_attention_only("run_vision_cache")
        image_embeds, deepstack = self.encode_vision(g.pixel_values, g.image_grid_thw)
        hs = []
        with self._capture_last() as store:
            for i in range(g.n_questions):
                full = torch.cat([g.prefix_ids, g.suffix_ids[i]]).to(self.device_str)
                emb, vmask = self._embed(full, image_embeds)
                out = self.vl_model.language_model(
                    inputs_embeds=emb[None],
                    position_ids=g.position_ids[i][:, None].to(self.device_str),
                    visual_pos_masks=vmask[None],
                    deepstack_visual_embeds=deepstack,
                    use_cache=False,
                )
                hs.append(out.last_hidden_state[0, -1])
        return self._attach_residual(self._readout(torch.stack(hs), g.qtypes, g.n_options), store)

    def _pad_full(self, g: PreparedGroup):
        """Left-pad the N full sequences so the readout is the last column."""
        n = g.n_questions
        fulls = [torch.cat([g.prefix_ids, s]) for s in g.suffix_ids]
        lens = [int(f.shape[0]) for f in fulls]
        S = max(lens)
        pad_id = self.tokenizer.pad_token_id or self.tokenizer.eos_token_id
        ids = torch.full((n, S), pad_id, dtype=torch.long)
        pos = torch.zeros(3, n, S, dtype=torch.long)
        attn = torch.zeros(n, S, dtype=torch.long)
        for i, L in enumerate(lens):
            ids[i, S - L:] = fulls[i]
            pos[:, i, S - L:] = g.position_ids[i]
            attn[i, S - L:] = 1
        return ids, pos, attn

    @torch.no_grad()
    def run_independent_batch(self, g: PreparedGroup) -> dict[str, torch.Tensor]:
        """No sharing at all, but the N questions run as one batch.

        This is the control that separates the two things the shared path does
        at once. Against `run_independent` it isolates batching; against
        `run_prefix_share_batch`, which batches the same way, what remains is
        the effect of sharing the prefix. The image really is re-encoded N
        times here and the prefix really is recomputed on every row.
        """
        self._full_attention_only("run_independent_batch")
        ids, pos, attn = self._pad_full(g)
        n = g.n_questions
        px = g.pixel_values.to(self.device_str, self.dtype)
        px = px.repeat(n, 1) if px.dim() == 2 else px.repeat(n, *([1] * (px.dim() - 1)))
        grid = g.image_grid_thw.to(self.device_str).repeat(n, 1)
        with self._capture_last() as store:
            out = self.vl_model(
                input_ids=ids.to(self.device_str),
                pixel_values=px,
                image_grid_thw=grid,
                mm_token_type_ids=(ids == self.image_token_id).to(torch.int32).to(self.device_str),
                position_ids=pos.to(self.device_str),
                attention_mask=attn.to(self.device_str),
                use_cache=False,
            )
        return self._attach_residual(self._readout(out.last_hidden_state[:, -1], g.qtypes, g.n_options), store)

    @torch.no_grad()
    def run_vision_cache_batch(self, g: PreparedGroup) -> dict[str, torch.Tensor]:
        """Vision encoded once, language side still recomputed per question but
        batched. Isolates batching given visual reuse, without prefix sharing."""
        self._full_attention_only("run_vision_cache_batch")
        image_embeds, deepstack = self.encode_vision(g.pixel_values, g.image_grid_thw)
        ids, pos, attn = self._pad_full(g)
        ids = ids.to(self.device_str)
        emb = self.vl_model.get_input_embeddings()(ids)
        vmask = ids == self.image_token_id
        n_img = int(vmask[0].sum())
        emb = emb.clone()
        emb[vmask] = image_embeds[:n_img].repeat(g.n_questions, 1).to(emb.dtype)
        ds = [d[:n_img].repeat(g.n_questions, 1) for d in deepstack] if deepstack else None
        with self._capture_last() as store:
            out = self.vl_model.language_model(
                inputs_embeds=emb,
                position_ids=pos.to(self.device_str),
                attention_mask=attn.to(self.device_str),
                visual_pos_masks=vmask,
                deepstack_visual_embeds=ds,
                use_cache=False,
            )
        return self._attach_residual(self._readout(out.last_hidden_state[:, -1], g.qtypes, g.n_options), store)

    @torch.no_grad()
    def _prefill_prefix(self, g: PreparedGroup):
        self._full_attention_only("run_prefix_share")
        image_embeds, deepstack = self.encode_vision(g.pixel_values, g.image_grid_thw)
        ids = g.prefix_ids.to(self.device_str)
        emb, vmask = self._embed(ids, image_embeds)
        cache = DynamicCache()
        pos = g.position_ids[0][:, :g.prefix_len][:, None].to(self.device_str)
        self.vl_model.language_model(
            inputs_embeds=emb[None],
            position_ids=pos,
            past_key_values=cache,
            visual_pos_masks=vmask[None],
            deepstack_visual_embeds=deepstack,
            use_cache=True,
        )
        return cache

    @staticmethod
    def _fork(cache: DynamicCache, batch: int = 1) -> DynamicCache:
        """Copy the prefix KV so a branch can extend it without mutating it.

        The copy is a real cost of the shared path and the benchmark reports it
        separately rather than folding it into the prefill (plan 5.2).
        """
        new = DynamicCache()
        for layer_idx, layer in enumerate(cache.layers):
            k, v = layer.keys, layer.values
            if batch != 1:
                k = k.expand(batch, -1, -1, -1)
                v = v.expand(batch, -1, -1, -1)
            new.update(k.contiguous().clone(), v.contiguous().clone(), layer_idx)
        return new

    @torch.no_grad()
    def run_prefix_share(self, g: PreparedGroup) -> dict[str, torch.Tensor]:
        """Prefill once, fork the KV per question, run suffixes one at a time."""
        base = self._prefill_prefix(g)
        hs = []
        with self._capture_last() as store:
            for i in range(g.n_questions):
                cache = self._fork(base, 1)
                ids = g.suffix_ids[i].to(self.device_str)
                emb, _ = self._embed(ids, None)
                pos = g.position_ids[i][:, g.prefix_len :][:, None].to(self.device_str)
                out = self.vl_model.language_model(
                    inputs_embeds=emb[None],
                    position_ids=pos,
                    past_key_values=cache,
                    use_cache=True,
                )
                hs.append(out.last_hidden_state[0, -1])
        return self._attach_residual(self._readout(torch.stack(hs), g.qtypes, g.n_options), store)

    @torch.no_grad()
    def run_prefix_share_batch(self, g: PreparedGroup) -> dict[str, torch.Tensor]:
        """Prefill once, then all suffixes as a single padded batch.

        Suffixes are *left*-padded so that the readout position is the last
        column for every row, and the pad columns are masked out of attention.
        """
        base = self._prefill_prefix(g)
        n = g.n_questions
        lens = [int(s.shape[0]) for s in g.suffix_ids]
        S = max(lens)
        P = g.prefix_len
        pad_id = self.tokenizer.pad_token_id or self.tokenizer.eos_token_id

        ids = torch.full((n, S), pad_id, dtype=torch.long)
        pos = torch.zeros(3, n, S, dtype=torch.long)
        attn = torch.zeros(n, P + S, dtype=torch.long)
        attn[:, :P] = 1
        for i, L in enumerate(lens):
            ids[i, S - L :] = g.suffix_ids[i]
            pos[:, i, S - L :] = g.position_ids[i][:, P:]
            attn[i, P + S - L :] = 1

        cache = self._fork(base, n)
        emb, _ = self._embed(ids.to(self.device_str), None)
        with self._capture_last() as store:
            out = self.vl_model.language_model(
                inputs_embeds=emb,
                position_ids=pos.to(self.device_str),
                attention_mask=attn.to(self.device_str),
                past_key_values=cache,
                use_cache=True,
            )
        return self._attach_residual(self._readout(out.last_hidden_state[:, -1], g.qtypes, g.n_options), store)

    # ---------------------------- training path ---------------------------- #
    def _language_layers(self):
        lm = self.vl_model.language_model
        for obj in (lm, getattr(lm, "model", None)):
            layers = getattr(obj, "layers", None)
            if layers is not None:
                return layers
        raise AttributeError("language tower has no layers module")

    def forward_train(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        readout_index: torch.Tensor,
        qtypes: Sequence[str],
        n_options: Sequence[int],
        attention_mode: str = "causal",
        capture_layers: Sequence[int] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Independent-sample batching for training (plan 5.2 allows this; the
        sharing is an inference-time property).

        ``attention_mode="bidirectional"`` lets every content token attend to
        the whole prompt, which is the two-way training pattern. Causal remains
        the paper default. ``capture_layers`` records the readout residual at
        those language-tower layers for the calibrator and does not change the
        loss.
        """
        mm_token_type_ids = (input_ids == self.image_token_id).to(torch.int32)
        mask = full = attention_mask
        if attention_mode == "bidirectional" and attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        if attention_mode == "bidirectional":
            # Compute 3-D M-RoPE position_ids from the 2-D padding mask BEFORE
            # expanding attention_mask to a 4-D bidirectional mask, since
            # Qwen3VLModel.get_rope_index indexes attention_mask as [B, S].
            if position_ids is None:
                if hasattr(self.vl_model, "compute_3d_position_ids"):
                    position_ids = self.vl_model.compute_3d_position_ids(
                        input_ids=input_ids,
                        inputs_embeds=None,
                        image_grid_thw=image_grid_thw,
                        attention_mask=attention_mask,
                        mm_token_type_ids=mm_token_type_ids,
                    )
                else:
                    position_ids, _ = self.vl_model.get_rope_index(
                        input_ids,
                        image_grid_thw=image_grid_thw,
                        attention_mask=attention_mask,
                    )
            full = _bidirectional_additive(attention_mask, self.dtype)
            # A hybrid tower takes one mask per layer type: two-way for its full-attention
            # layers, the 2-D padding mask for its linear-attention layers, which read left
            # to right whatever the mask says. This is the H2O-Lightning reading: "its
            # full-attention layers see the whole prompt".
            mask = {"full_attention": full, "linear_attention": attention_mask} if self.is_hybrid else full
        handles = []
        captured: dict[int, torch.Tensor] = {}
        if capture_layers:
            layers = self._language_layers()
            for index in capture_layers:
                if index < 0 or index >= len(layers):
                    raise ValueError(f"residual layer {index} is outside 0..{len(layers) - 1}")

                def _hook(module, inputs, output, index=index):
                    hidden = output[0] if isinstance(output, tuple) else output
                    captured[index] = hidden

                handles.append(layers[index].register_forward_hook(_hook))
        try:
            with _bidirectional_modules(self.vl_model.language_model, full, attention_mode == "bidirectional"):
                out = self.vl_model(
                    input_ids=input_ids,
                    pixel_values=pixel_values,
                    image_grid_thw=image_grid_thw,
                    mm_token_type_ids=mm_token_type_ids,
                    position_ids=position_ids,
                    attention_mask=mask,
                    use_cache=False,
                )
        finally:
            for handle in handles:
                handle.remove()
        h = out.last_hidden_state
        idx = readout_index.to(h.device)
        hidden_last = h[torch.arange(h.shape[0], device=h.device), idx]
        result = self._readout(hidden_last, qtypes, n_options)
        if capture_layers:
            pieces = [captured[index][torch.arange(h.shape[0], device=h.device), idx] for index in capture_layers]
            result["residual"] = torch.cat(pieces, dim=-1)
        return result

    @torch.no_grad()
    def two_way_takes_effect(self, pixel_values, image_grid_thw, input_ids, attention_mask) -> bool:
        """True when a two-way forward changes this batch's readout.

        Guards against a transformers build that silently ignores the mask (the
        run would then train one-way while its config says two-way). Runs in eval
        mode so LoRA dropout cannot fake a difference.
        """
        was = self.backbone.training
        self.backbone.eval()
        try:
            kw = dict(pixel_values=pixel_values, image_grid_thw=image_grid_thw, input_ids=input_ids,
                      position_ids=None, attention_mask=attention_mask,
                      readout_index=attention_mask.sum(-1) - 1,
                      qtypes=["choice"] * input_ids.shape[0], n_options=[K_MAX] * input_ids.shape[0])
            one_way = self.forward_train(**kw, attention_mode="causal")["lm_option_logits"]
            two_way = self.forward_train(**kw, attention_mode="bidirectional")["lm_option_logits"]
        finally:
            self.backbone.train(was)
        return bool((one_way - two_way).abs().max() > 1e-3)

    # --------------------------- misc utilities ---------------------------- #
    @contextlib.contextmanager
    def trainable(self):
        was = self.backbone.training
        self.backbone.train()
        try:
            yield
        finally:
            self.backbone.train(was)


def _bidirectional_additive(attention_mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """4-D additive mask: 0 where content may attend, dtype min on padding."""
    real = attention_mask.to(dtype=torch.bool)
    keep = real[:, None, :] & real[:, :, None]
    neg = torch.finfo(dtype).min
    additive = torch.zeros(real.shape[0], 1, real.shape[1], real.shape[1], dtype=dtype, device=real.device)
    return additive.masked_fill(~keep[:, None], neg)


@contextlib.contextmanager
def _bidirectional_modules(language_model, mask: torch.Tensor, enabled: bool):
    """Prefer an explicit full mask over the tower's causal mask builder.

    Stock Qwen3-VL builds a causal mask inside the language tower. Two-way
    training replaces that builder for the forward when the module exposes one.
    The caller still passes the 4-D mask. Causal training leaves the tower as is.
    """
    if not enabled:
        yield
        return
    saved = []
    for name in ("_update_causal_mask", "create_causal_mask"):
        original = getattr(language_model, name, None)
        if original is None:
            continue

        def _use_full(*args, _mask=mask, **kwargs):
            return _mask

        setattr(language_model, name, _use_full)
        saved.append((name, original))
    config = getattr(language_model, "config", None)
    previous = getattr(config, "is_causal", None) if config is not None else None
    if config is not None and previous is not None:
        config.is_causal = False
    try:
        yield
    finally:
        for name, original in saved:
            setattr(language_model, name, original)
        if config is not None and previous is not None:
            config.is_causal = previous
