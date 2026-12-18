"""Anti-leakage candidate construction for choice, noul, and score questions.

Design invariants:
1. `score` options are ALWAYS strictly monotonic ascending (never shuffled), matching
   vdm/models/prompts.py ("Choose one level on the ordered scale below.").
2. Gold rank in `score` and counting windows is randomized across [0, K-1] so the
   model cannot cheat by always picking the median option.
3. Extractive `choice` distractors are sampled strictly from same-(question-template,
   answer-shape) pools with semantic compatibility filtering, preventing global-pool
   candidate-set leakage.
4. `noul` options randomize ["Yes", "No"] vs ["No", "Yes"] per item so option letter
   position carries zero signal, while gold text remains canonical "Yes" / "No".
"""
from __future__ import annotations

import collections
import math
import random
import re
from typing import Iterable

_WORD_RE = re.compile(r"[a-z0-9]+")
_YEAR_RE = re.compile(r"^(1[5-9]\d{2}|20[0-3]\d)$")
_DATE_RE = re.compile(
    r"^(\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{1,2}(?:,?\s+\d{2,4})?)$",
    re.IGNORECASE,
)
_NUM_RE = re.compile(
    r"^\s*(?P<prefix>[\$€£])?\s*(?P<num>[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(?P<suffix>%)?\s*$"
)

NUMBER_WORDS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
}

BAD_ANSWERS = frozenset(
    {
        "",
        "none",
        "n/a",
        "na",
        "null",
        "unknown",
        "unanswerable",
        "not applicable",
        "cannot be determined",
        "answering does not require reading text in the image",
    }
)


def clean_answer(text: str) -> str:
    s = " ".join(str(text or "").strip().split())
    # Strip a trailing sentence period. The_cauldron ends every short answer
    # with one ("3.", "Sculpture."). This used to keep it after a digit, so
    # "3." never parsed as a number and corpus_v2 lost VQAv2 counting and the
    # count/score forms of CLEVR, DVQA, InfographicVQA and TAT-QA. A number
    # never ends in ".", so stripping it is always safe.
    if s.endswith(".") and len(s) > 1:
        s = s[:-1].strip()
    return s


def norm_text(text: str) -> str:
    toks = _WORD_RE.findall(str(text or "").lower())
    while toks and toks[0] in ("a", "an", "the"):
        toks = toks[1:]
    return " ".join(toks)


def parse_number(text: str) -> tuple[int | float | None, str, str]:
    """Parse a clean numeric answer into (value, prefix, suffix).

    Rejects dates, IDs with leading zeros, or text with embedded words.
    """
    raw = clean_answer(text)
    if not raw:
        return None, "", ""
    low = raw.lower()
    if low in NUMBER_WORDS:
        return NUMBER_WORDS[low], "", ""
    m = _NUM_RE.match(raw)
    if not m:
        return None, "", ""
    num_str = m.group("num").replace(",", "")
    # Reject zip/ID-like leading-zero strings such as "0042"
    unsigned = num_str.lstrip("+-")
    if len(unsigned) > 1 and unsigned.startswith("0") and not unsigned.startswith("0."):
        return None, "", ""
    try:
        val = float(num_str)
    except ValueError:
        return None, "", ""
    if not math.isfinite(val) or abs(val) > 1e12:
        return None, "", ""
    prefix = m.group("prefix") or ""
    suffix = m.group("suffix") or ""
    if abs(val - round(val)) < 1e-6 and "." not in num_str:
        return int(round(val)), prefix, suffix
    if abs(val - round(val)) < 1e-6:
        return int(round(val)), prefix, suffix
    return round(val, 2), prefix, suffix


def format_number(value: int | float, prefix: str = "", suffix: str = "", use_commas: bool = False) -> str:
    if isinstance(value, int) or abs(value - round(value)) < 1e-6:
        iv = int(round(value))
        core = f"{iv:,}" if (use_commas and abs(iv) >= 1000) else str(iv)
    else:
        core = f"{value:,.2f}" if (use_commas and abs(value) >= 1000) else f"{value:.2f}"
        core = core.rstrip("0").rstrip(".")
    if core.startswith("-") and prefix:
        return f"-{prefix}{core[1:]}{suffix}"
    return f"{prefix}{core}{suffix}"


def classify_shape(answer: str) -> str:
    """Group answers by surface type so distractors always share the same format."""
    s = clean_answer(answer)
    low = s.lower()
    if low in ("yes", "no"):
        return "yesno"
    if _YEAR_RE.match(s):
        return "year"
    if _DATE_RE.match(s):
        return "date"
    val, prefix, suffix = parse_number(s)
    if val is not None:
        if prefix:
            return "currency"
        if suffix == "%":
            return "percent"
        return "integer" if isinstance(val, int) else "float"
    if len(s) <= 40:
        return "short_text"
    return "long_text"


def compatible(a: str, b: str) -> bool:
    """True when two option strings are effectively equivalent or too overlapping."""
    na, nb = norm_text(a), norm_text(b)
    if not na or not nb or na == nb:
        return True
    if na + "s" == nb or nb + "s" == na or na + "es" == nb or nb + "es" == na:
        return True
    va, pa, sa = parse_number(a)
    vb, pb, sb = parse_number(b)
    if va is not None and vb is not None and pa == pb and sa == sb:
        if abs(float(va) - float(vb)) < 1e-6:
            return True
    if len(na) >= 4 and len(nb) >= 4 and (na in nb or nb in na):
        return True
    return False


def build_noul(is_yes: bool, rng: random.Random) -> tuple[list[str], int]:
    """Build a 2-way yes/no candidate list with randomized A/B ordering."""
    if rng.random() < 0.5:
        opts = ["Yes", "No"]
        label = 0 if is_yes else 1
    else:
        opts = ["No", "Yes"]
        label = 1 if is_yes else 0
    return opts, label


def _choose_step(gold: int | float, is_year: bool, rng: random.Random) -> int | float:
    if is_year:
        return rng.choice([1, 2, 5])
    mag = abs(float(gold))
    is_int = isinstance(gold, int)
    if not is_int:
        if mag < 1.0:
            return rng.choice([0.05, 0.1, 0.2, 0.25])
        if mag < 10.0:
            return rng.choice([0.5, 1.0, 1.5, 2.0])
        if mag < 100.0:
            return rng.choice([1.0, 2.5, 5.0, 10.0])
        base = 10 ** max(0, int(math.floor(math.log10(mag))) - 1)
        return round(rng.choice([0.5, 1.0, 2.0, 5.0]) * base, 2)
    # Integer values
    if mag <= 15:
        return rng.choice([1, 2])
    if mag <= 60:
        return rng.choice([2, 3, 5])
    if mag <= 250:
        return rng.choice([5, 10, 15, 20])
    if mag <= 2000:
        return rng.choice([25, 50, 100, 200])
    base = 10 ** max(1, int(math.floor(math.log10(mag))) - 1)
    return int(round(rng.choice([0.5, 1, 2, 5]) * base))


def build_ordered_numeric_score(
    gold: int | float,
    rng: random.Random,
    *,
    prefix: str = "",
    suffix: str = "",
    k_choices: tuple[int, ...] = (5, 6, 7),
    is_year: bool = False,
    allow_negative: bool | None = None,
    use_commas: bool = False,
) -> tuple[list[str], int] | None:
    """Build a strictly ascending numeric scale where gold's rank is randomized.

    Fixes every flaw in the old `score_options`:
    - Options are NEVER shuffled (monotonic ordered scale).
    - Gold sits at a random rank in [0, K-1] rather than always being the median.
    - Non-negative quantities never generate negative distractors.
    - Step size adapts proportionally to |gold|.
    """
    k = rng.choice(k_choices)
    step = _choose_step(gold, is_year, rng)
    if step <= 0:
        return None
    if allow_negative is None:
        allow_negative = float(gold) < 0

    rank = rng.randrange(k)
    low = gold - rank * step
    if not allow_negative and low < 0:
        # Shift up just enough so lowest option is non-negative while gold stays exact
        max_below = int(math.floor(float(gold) / float(step)))
        rank = rng.randint(0, min(k - 1, max_below))
        low = gold - rank * step

    # Percent values shouldn't absurdly exceed 100 if gold <= 100
    if suffix == "%" and 0 <= float(gold) <= 100:
        high = low + (k - 1) * step
        if high > 100:
            max_above = int(math.floor((100.0 - float(gold)) / float(step)))
            min_rank = max(0, (k - 1) - max_above)
            max_below = int(math.floor(float(gold) / float(step)))
            hi_rank = min(k - 1, max_below)
            if min_rank <= hi_rank:
                rank = rng.randint(min_rank, hi_rank)
                low = gold - rank * step

    vals: list[int | float] = []
    for idx in range(k):
        v = low + idx * step
        if isinstance(gold, int) and isinstance(step, int):
            v = int(round(v))
        else:
            v = round(float(v), 2)
        vals.append(v)

    opts = [
        format_number(v, prefix=prefix, suffix=suffix, use_commas=use_commas)
        for v in vals
    ]
    if len(set(opts)) != k:
        return None
    gold_str = format_number(gold, prefix=prefix, suffix=suffix, use_commas=use_commas)
    if opts[rank] != gold_str:
        return None
    return opts, rank


def build_count_bucket_score(gold: int) -> tuple[list[str], int] | None:
    """5-level ordered count scale."""
    if gold < 0:
        return None
    opts = ["0", "1 to 2", "3 to 5", "6 to 10", "11 or more"]
    if gold == 0:
        idx = 0
    elif gold <= 2:
        idx = 1
    elif gold <= 5:
        idx = 2
    elif gold <= 10:
        idx = 3
    else:
        idx = 4
    return opts, idx


def build_percent_bucket_score(gold: float) -> tuple[list[str], int] | None:
    """5-level ordered percentage band scale."""
    if not (0.0 <= gold <= 100.0):
        return None
    opts = ["0% to 20%", "21% to 40%", "41% to 60%", "61% to 80%", "81% to 100%"]
    if gold <= 20:
        idx = 0
    elif gold <= 40:
        idx = 1
    elif gold <= 60:
        idx = 2
    elif gold <= 80:
        idx = 3
    else:
        idx = 4
    return opts, idx


def build_nearby_count_choice(
    gold: int,
    rng: random.Random,
    *,
    k_choices: tuple[int, ...] = (4, 5, 6),
) -> tuple[list[str], int] | None:
    """Nearby non-negative integer options with randomized window, then shuffled for choice."""
    if gold < 0:
        return None
    k = rng.choice(k_choices)
    step = 1 if gold <= 12 else rng.choice([1, 2])
    max_below = gold // step
    rank = rng.randint(0, min(k - 1, max_below))
    low = gold - rank * step
    opts = [str(low + i * step) for i in range(k)]
    gold_str = str(gold)
    rng.shuffle(opts)
    return opts, opts.index(gold_str)


def question_template(question: str, n_tokens: int) -> str:
    toks = _WORD_RE.findall(str(question or "").lower())
    return " ".join(toks[:n_tokens])


class TemplateShapePool:
    """Mine hard distractors from answers sharing question template AND answer shape."""

    def __init__(self) -> None:
        self.by_tmpl_shape: dict[int, dict[tuple[str, str], collections.Counter]] = {
            n: collections.defaultdict(collections.Counter) for n in (4, 3, 2)
        }
        self.by_shape: dict[str, collections.Counter] = collections.defaultdict(
            collections.Counter
        )

    def add(self, question: str, answer: str) -> None:
        ans = clean_answer(answer)
        if not ans or ans.lower() in BAD_ANSWERS or len(ans) > 64:
            return
        shape = classify_shape(ans)
        if shape in ("yesno", "long_text"):
            return
        self.by_shape[shape][ans] += 1
        for n in (4, 3, 2):
            tmpl = question_template(question, n)
            if tmpl:
                self.by_tmpl_shape[n][(tmpl, shape)][ans] += 1

    def sample_choice(
        self,
        question: str,
        gold: str,
        rng: random.Random,
        *,
        k_choices: tuple[int, ...] = (4, 5, 6),
        extra_hard: Iterable[str] = (),
        allow_shape_fallback: bool = False,
    ) -> tuple[list[str], int] | None:
        """Build shuffled choice options for `gold` with anti-leakage filtering."""
        g = clean_answer(gold)
        if not g or g.lower() in BAD_ANSWERS or len(g) > 64:
            return None
        shape = classify_shape(g)
        if shape in ("yesno", "long_text"):
            return None
        k = rng.choice(k_choices)
        need = k - 1

        chosen: list[str] = []

        def _try_add(cand: str) -> None:
            c = clean_answer(cand)
            if not c or c.lower() in BAD_ANSWERS or len(c) > 64:
                return
            if compatible(c, g):
                return
            if any(compatible(c, prev) for prev in chosen):
                return
            chosen.append(c)

        # 1. Prefer in-document / same-image hard distractors if provided
        hard_list = list(extra_hard)
        rng.shuffle(hard_list)
        for h in hard_list:
            if len(chosen) >= need:
                break
            _try_add(h)

        # 2. Same question template + same answer shape (4 -> 3 -> 2 leading tokens)
        if len(chosen) < need:
            for n in (4, 3, 2):
                tmpl = question_template(question, n)
                pool = self.by_tmpl_shape[n].get((tmpl, shape))
                if not pool:
                    continue
                cands = [a for a, _ in pool.most_common(120)]
                rng.shuffle(cands)
                for a in cands:
                    if len(chosen) >= need:
                        break
                    _try_add(a)
                if len(chosen) >= need:
                    break

        # 3. Optional same-shape fallback ONLY for strongly typed shapes (year/date/currency/percent)
        if len(chosen) < need and (
            allow_shape_fallback or shape in ("year", "date", "currency", "percent")
        ):
            pool = self.by_shape.get(shape)
            if pool:
                cands = [a for a, _ in pool.most_common(160)]
                rng.shuffle(cands)
                for a in cands:
                    if len(chosen) >= need:
                        break
                    _try_add(a)

        if len(chosen) < need:
            return None

        opts = [g] + chosen[:need]
        rng.shuffle(opts)
        return opts, opts.index(g)
