"""Clean parsers for HuggingFaceM4/the_cauldron conversational turns."""
from __future__ import annotations

import re

from corpus.options import clean_answer

_SUFFIX_LINES = (
    "answer yes or no",
    "answer with yes or no",
    "answer with the letter",
    "answer with the option's letter",
    "provide a short and direct response",
    "give a very brief answer",
    "offer a terse response",
    "ensure brevity in your answer",
    "keep it short and to the point",
    "keep it brief",
    "concise answer only",
    "quick response, please",
    "short answer required",
    "your answer should be very brief",
    "answer briefly",
    "be concise",
    "reply briefly",
    "respond concisely",
    "respond briefly",
    "give a concise answer",
    "provide a concise answer",
    "answer the question using a single word or phrase",
    # Two of the_cauldron's eight brevity suffixes were missing, so about a
    # quarter of corpus_v2 short-answer questions still end in one of them.
    "be succinct",
    "write a very short answer",
)

# CLEVR's turns end with one of these on the question's own line ("... sphere?
# Make the answer very short."), about half of them. Measured on the subset's
# last shard; the line-based strip above never saw them.
_INLINE_SUFFIXES = (
    "provide a succinct answer",
    "offer a very short reply",
    "make the answer very short",
    "your answer should be compact",
    "your response must be concise",
)
_INLINE_TAIL_RE = re.compile(r"^(?P<head>.*[?.!])\s+(?P<tail>[^?.!\n]+)[.!]?\s*$", re.DOTALL)

_MC_HEADER_RE = re.compile(
    r"^\s*(?:Question:\s*)?(?P<q>.*?)\n\s*(?:Choices|Options):\s*\n(?P<opts>.*)",
    re.DOTALL | re.IGNORECASE,
)
_CHOICE_LINE_RE = re.compile(r"^\s*([A-P])[\.\):]\s*(.+?)\s*$")
_ANSWER_LETTER_RE = re.compile(r"(?:Answer:\s*)?\b([A-P])\b", re.IGNORECASE)
_FINQA_ANS_RE = re.compile(r"Answer:\s*(.+)$", re.IGNORECASE | re.MULTILINE)


def strip_cauldron_boilerplate(user_text: str) -> str:
    """Remove trailing cauldron brevity/format suffixes so prompts.py stays clean."""
    lines = [ln.strip() for ln in str(user_text or "").strip().splitlines() if ln.strip()]
    while lines:
        low = lines[-1].lower().rstrip(".!? ")
        if any(low == s or low.startswith(s) for s in _SUFFIX_LINES):
            lines.pop()
        else:
            break
    text = "\n".join(lines).strip()
    while True:
        m = _INLINE_TAIL_RE.match(text)
        if not m:
            break
        tail = m.group("tail").strip().lower()
        if not any(tail == s or tail.startswith(s) for s in (*_INLINE_SUFFIXES, *_SUFFIX_LINES)):
            break
        text = m.group("head").strip()
    if text.lower().startswith("question:"):
        text = text[len("question:") :].strip()
    return text


def parse_cauldron_mc(user_text: str, assistant_text: str) -> tuple[str, list[str], int] | None:
    """Parse Cauldron native multiple-choice turns (AI2D, Visual7W, IconQA)."""
    m = _MC_HEADER_RE.match(str(user_text or "").strip())
    if not m:
        return None
    question = " ".join(m.group("q").split()).strip()
    if not question:
        return None

    options: list[str] = []
    letters: list[str] = []
    for raw_line in m.group("opts").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        low = line.lower().rstrip(".!? ")
        if any(low == s or low.startswith(s) for s in _SUFFIX_LINES):
            break
        cm = _CHOICE_LINE_RE.match(line)
        if not cm:
            # Stop if trailing instructions appear
            if options:
                break
            return None
        letters.append(cm.group(1).upper())
        options.append(clean_answer(cm.group(2)))

    if len(options) < 2 or len(options) > 16:
        return None

    ans_str = str(assistant_text or "").strip()
    am = _ANSWER_LETTER_RE.search(ans_str)
    if not am:
        return None
    gold_letter = am.group(1).upper()
    if gold_letter not in letters:
        return None
    label = letters.index(gold_letter)
    return question, options, label


def parse_yesno(text: str, *, allow_prefix: bool = False) -> bool | None:
    """Parse canonical Yes/No answers.

    When allow_prefix=True, accepts 'Yes, ...' / 'No, ...' (used for VisualMRC).
    """
    s = clean_answer(text).lower()
    if s in ("yes", "true"):
        return True
    if s in ("no", "false"):
        return False
    if allow_prefix:
        if s.startswith("yes,") or s.startswith("yes "):
            return True
        if s.startswith("no,") or s.startswith("no "):
            return False
    return None


def parse_finqa_turn(user_text: str, assistant_text: str) -> tuple[str, str, str] | None:
    """Split FinQA user text into (shared_context, question) and extract final answer."""
    am = _FINQA_ANS_RE.search(str(assistant_text or ""))
    if not am:
        return None
    ans = clean_answer(am.group(1))
    if not ans:
        return None
    lines = [ln.strip() for ln in str(user_text or "").strip().splitlines() if ln.strip()]
    if not lines:
        return None
    # Remove trailing boilerplate lines
    while lines:
        low = lines[-1].lower().rstrip(".!? ")
        if any(low == s or low.startswith(s) for s in _SUFFIX_LINES):
            lines.pop()
        else:
            break
    if not lines:
        return None
    question = lines[-1]
    context = "\n".join(lines[:-1]).strip()
    # Keep shared_context concise so prompt fits comfortably within max_len
    if len(context) > 600:
        context = context[-600:]
    return context, question, ans


def split_context_and_question(user_text: str, max_ctx_chars: int = 600) -> tuple[str, str]:
    """Split multi-line context + final question (used for TAT-QA)."""
    cleaned = strip_cauldron_boilerplate(user_text)
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if not lines:
        return "", ""
    # Preserve "Answer scale should be: ..." note if present on the last line
    scale_note = ""
    if len(lines) >= 2 and lines[-1].lower().startswith("answer scale should be:"):
        scale_note = lines.pop()
    question = lines[-1]
    if scale_note:
        question = f"{question} ({scale_note})"
    ctx = "\n".join(lines[:-1]).strip()
    if len(ctx) > max_ctx_chars:
        ctx = ctx[-max_ctx_chars:]
    return ctx, question
