# Modified from Visual Jev (Apache-2.0, Guanxu Yu and Yuhang Yao).
# Suffix text now names noul, score and box questions. The Answer: readout
# and the prefix/suffix token check are unchanged. reason=True builds the RLCD
# prompt: the model writes a short rationale before the same Answer: readout.
"""Prompt construction with an explicit, token-verified prefix/suffix split.

Everything downstream -- training, the four execution paths, the parity check --
depends on one invariant:

    tokenize(PREFIX + SUFFIX_i)[: len(tokenize(PREFIX))] == tokenize(PREFIX)

i.e. the shared prefix must be a *token-level* prefix of every full sequence.
BPE merges across the boundary would silently break that, so `split_ids`
asserts it rather than assuming it (plan 9.1, "candidate token boundaries ...
must be verified").
"""
from __future__ import annotations

from typing import Sequence

LETTERS = [chr(ord("A") + i) for i in range(26)]

SYSTEM = (
    "You are a visual decision model. You inspect the image and answer each "
    "question by choosing exactly one of the given options. You never explain."
)

# RLCD (OpenJev-RLCD, arXiv 2609.38850): the model reasons briefly in the
# assistant turn, then the option distribution is read after "Answer:" exactly
# as in the direct prompt.
SYSTEM_REASON = (
    "You are a visual decision model. You inspect the image, reason briefly about "
    "the question, and then choose exactly one of the given options."
)
REASON_INSTRUCTION = (
    "Think it through in a few short sentences, then end with \"Answer:\" "
    "followed by the single letter of the correct option."
)

CLAIM_OPTIONS = [
    "supported by the image",
    "contradicted by the image",
    "not determined by the image",
]


def prefix_text(shared_context: str = "", n_images: int = 1, reason: bool = False) -> str:
    """System turn + user turn opener + the image(s) + any public context.

    The images and the shared context are the only things every question in a
    batch has in common, so the prefix ends immediately after them.  With more
    than one image they appear in order, so a question's "[image 2]" is the
    second one.
    """
    ctx = f"\n{shared_context.strip()}" if shared_context.strip() else ""
    images = "<|vision_start|><|image_pad|><|vision_end|>" * n_images
    return (
        f"<|im_start|>system\n{SYSTEM_REASON if reason else SYSTEM}<|im_end|>\n"
        f"<|im_start|>user\n"
        f"{images}{ctx}"
    )


def suffix_text(instruction: str, options: Sequence[str], qtype: str = "choice",
                list_options: bool = True, reason: bool = False, opener: str = "") -> str:
    """Per-question continuation, ending at the readout position.

    The final token is the colon of "Answer:"; the decision is read from the
    hidden state there, and the LM-head baseline reads the next-token logits of
    " A"/" B"/... at the same position.  Both readouts therefore see exactly the
    same context, which is what makes B1 vs. B2 an isolated comparison.

    `list_options=False` is for questions whose options are printed inside the
    image (MMMU-Pro vision): the letters are still scored, but not restated.

    `reason=True` ends instead at the opened assistant turn (plus `opener`, the
    chat template's thinking-off block if it has one), where the model writes
    its rationale; `readout_text` then closes it with the same "Answer:".
    """
    lines = [f"\n\nQuestion: {instruction.strip()}"]
    if qtype == "claim":
        lines.append("Decide whether the statement above is:")
    elif qtype == "noul":
        lines.append("Decide whether the statement is true. The two options are the two sides.")
    elif qtype == "score":
        lines.append("Choose one level on the ordered scale below.")
    elif qtype == "box":
        lines.append("Choose the region that grounds the request.")
    if list_options:
        lines.append("Options:")
        for i, o in enumerate(options):
            lines.append(f"{LETTERS[i]}. {o}")
    if reason:
        lines.append(REASON_INSTRUCTION)
        return "\n".join(lines) + f"<|im_end|>\n<|im_start|>assistant\n{opener}"
    lines.append("Reply with the single letter of the correct option.")
    body = "\n".join(lines)
    return f"{body}<|im_end|>\n<|im_start|>assistant\nAnswer:"


def readout_text(rationale: str) -> str:
    """What follows a reason-mode suffix: the rationale, then the readout colon.

    An empty rationale reads "Answer:" straight after the opener, the direct form.
    """
    r = (rationale or "").strip()
    return f"{r}\nAnswer:" if r else "Answer:"


def option_token_strings(n: int) -> list[str]:
    """The strings whose first token the LM-head baseline scores."""
    return [f" {LETTERS[i]}" for i in range(n)]


def split_ids(tokenizer, prefix: str, full: str) -> tuple[list[int], list[int]]:
    """Tokenize prefix and full, verify the prefix property, return both halves."""
    pre = tokenizer(prefix, add_special_tokens=False)["input_ids"]
    fl = tokenizer(full, add_special_tokens=False)["input_ids"]
    if fl[: len(pre)] != pre:
        raise AssertionError(
            "prefix is not a token-level prefix of the full sequence; "
            "BPE merged across the boundary"
        )
    return pre, fl[len(pre) :]
