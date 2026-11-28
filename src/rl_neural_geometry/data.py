"""Months arithmetic datasets, CoT templates, and leak-free probe prompt builders.

Direct months grid & number-word conversion grounded in:
- Todd et al. (2026, arXiv:2611.26832):
  https://github.com/goodfire-ai/geometric-supervision/blob/main/src/months/data.py
- Engels et al. (2024, arXiv:2405.14860):
  https://github.com/JoshEngels/MultiDimensionalFeatures/blob/main/intervention/months_of_year_task.py
- Feucht et al. (2026, arXiv:2605.01148): plain "{a}+{b}=" addition prompts.
"""
from __future__ import annotations

import re
from typing import Any

import numpy as np

MONTHS: list[str] = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]
MONTH_TO_INDEX: dict[str, int] = {m.lower(): i for i, m in enumerate(MONTHS)}

DIRECT_TEMPLATE = "Q: What month is {offset} months after {input}?\nA:"

COT_TEMPLATE = (
    "Q: What month is {offset} months after {input}?\n"
    "Think step by step in one or two short sentences, then end with 'Answer: <Month>'.\n"
    "Reasoning:"
)

TRAIN_MAX_SUM = 24
EVAL_MAX_SUM = 96

BANDS: dict[str, tuple[int, int]] = {
    "2-24": (2, 24),
    "25-36": (25, 36),
    "37-96": (37, 96),
    "25-48": (25, 48),
    "49-96": (49, 96),
    "25-96": (25, 96),
    "2-96": (2, 96),
}

CARRIERS = ("input-month", "offset", "sum")
OUTPUT_FREE_CARRIERS = ("input-month", "offset")

# 30 neutral, non-arithmetic templates for G1 Period-12 month circular probes.
# Every template ends with the month name so the final token encodes the month cleanly,
# with ZERO arithmetic or offset words (zero leakage with the evaluation task).
NEUTRAL_MONTH_TEMPLATES: list[str] = [
    "The calendar month is {month}",
    "Consider the month of {month}",
    "On the yearly calendar, we look at {month}",
    "A typical weather report for {month}",
    "Historical events recorded in {month}",
    "The seasonal foliage during {month}",
    "Travel plans are set for {month}",
    "The festival takes place in {month}",
    "Gardeners prepare soil in {month}",
    "Daylight hours change across {month}",
    "The archival ledger entry from {month}",
    "The annual conference opens in {month}",
    "Local markets flourish throughout {month}",
    "Rainfall averages measured in {month}",
    "The observatory chart for {month}",
    "School schedules resume in {month}",
    "Coastal tides peak during {month}",
    "The quarterly newsletter of {month}",
    "Migratory birds arrive in {month}",
    "Mountain trails reopen in {month}",
    "The harvest calendar marks {month}",
    "Shipping routes shift during {month}",
    "The museum exhibition runs in {month}",
    "City parks host concerts in {month}",
    "Temperature logs compiled for {month}",
    "The symphony season continues in {month}",
    "Agricultural forecasts for {month}",
    "The almanac chapter titled {month}",
    "Evening constellations visible in {month}",
    "The diary page dated {month}",
]

_ONES = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight",
    "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen",
    "sixteen", "seventeen", "eighteen", "nineteen",
]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def _under_one_hundred(n: int) -> str:
    if n < 20:
        return _ONES[n]
    tens, ones = divmod(n, 10)
    return _TENS[tens] if ones == 0 else f"{_TENS[tens]}-{_ONES[ones]}"


def number_to_words(n: int) -> str:
    """American English number words without 'and' for n in 1..999."""
    if not 1 <= n <= 999:
        raise ValueError(f"number_to_words handles 1..999, got {n}")
    if n < 100:
        return _under_one_hundred(n)
    hundreds, rem = divmod(n, 100)
    words = f"{_ONES[hundreds]} hundred"
    return f"{words} {_under_one_hundred(rem)}" if rem else words


def build_grid(min_sum: int, max_sum: int) -> list[dict[str, Any]]:
    """All (input_month, offset) pairs with min_sum <= input_index + offset <= max_sum."""
    rows: list[dict[str, Any]] = []
    for total in range(min_sum, max_sum + 1):
        for input_index in range(1, 13):
            offset = total - input_index
            if offset < 1:
                continue
            answer_index = (total - 1) % 12
            rows.append(
                {
                    "sum": total,
                    "input_index": input_index,
                    "input_month": MONTHS[input_index - 1],
                    "offset": offset,
                    "offset_words": number_to_words(offset),
                    "answer_index": answer_index,
                    "answer_month": MONTHS[answer_index],
                }
            )
    return rows


def render_prompt(row: dict[str, Any], template: str = DIRECT_TEMPLATE) -> str:
    return template.format(offset=row["offset_words"], input=row["input_month"])


def render_cot_prompt(row: dict[str, Any]) -> str:
    return render_prompt(row, template=COT_TEMPLATE)


def infer_prompt_mode(model_name: str, tokenizer: Any) -> str:
    """Use 'raw' for *-Base pretrained checkpoints and 'chat' for chat-templated models."""
    if model_name.lower().endswith("-base") or not getattr(tokenizer, "chat_template", None):
        return "raw"
    return "chat"


def format_direct_prompts(
    rows: list[dict[str, Any]],
    tokenizer: Any | None = None,
    prompt_mode: str = "raw",
) -> list[str]:
    """Render direct single-token prompts for either raw base models or chat-templated models."""
    if prompt_mode == "raw" or tokenizer is None or not getattr(tokenizer, "chat_template", None):
        return [render_prompt(r) for r in rows]
    prompts = []
    for r in rows:
        user_msg = f"What month is {r['offset_words']} months after {r['input_month']}? Reply with only the month name."
        try:
            p = tokenizer.apply_chat_template(
                [{"role": "user", "content": user_msg}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            p = tokenizer.apply_chat_template(
                [{"role": "user", "content": user_msg}],
                tokenize=False,
                add_generation_prompt=True,
            )
        prompts.append(p)
    return prompts


def format_cot_prompts(
    rows: list[dict[str, Any]],
    tokenizer: Any | None = None,
    prompt_mode: str = "raw",
    enable_thinking: bool = False,
) -> list[str]:
    """Render Track A CoT prompts for either raw base models or chat-templated models."""
    if prompt_mode == "raw" or tokenizer is None or not getattr(tokenizer, "chat_template", None):
        return [render_cot_prompt(r) for r in rows]
    prompts = []
    for r in rows:
        user_msg = (
            f"What month is {r['offset_words']} months after {r['input_month']}? "
            "Reason step by step in one or two short sentences, then end with 'Answer: <Month>'."
        )
        try:
            p = tokenizer.apply_chat_template(
                [{"role": "user", "content": user_msg}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            p = tokenizer.apply_chat_template(
                [{"role": "user", "content": user_msg}],
                tokenize=False,
                add_generation_prompt=True,
            )
        prompts.append(p)
    return prompts


def training_grid(max_sum: int = TRAIN_MAX_SUM) -> tuple[list[dict[str, Any]], list[str]]:
    """Training prompts (sums 2..max_sum). For max_sum=24, exactly 210 prompts."""
    rows = build_grid(2, max_sum)
    if max_sum == TRAIN_MAX_SUM and len(rows) != 210:
        raise RuntimeError(f"Expected 210 training prompts, got {len(rows)}")
    return rows, [render_prompt(r) for r in rows]


def evaluation_grid(max_sum: int = EVAL_MAX_SUM) -> tuple[list[dict[str, Any]], list[str]]:
    """Evaluation prompts (sums 2..max_sum), canonically sorted by prompt text. For max_sum=96, 1074 prompts."""
    rows = build_grid(2, max_sum)
    if max_sum == EVAL_MAX_SUM and len(rows) != 1074:
        raise RuntimeError(f"Expected 1074 eval prompts, got {len(rows)}")
    rows.sort(key=render_prompt)
    return rows, [render_prompt(r) for r in rows]


def carrier_values(
    carrier: str,
    rows: list[dict[str, Any]],
    allow_answer_carrier: bool = False,
) -> np.ndarray:
    """Extract task variable values for each row.

    Anti-leakage guard: requesting 'sum' requires explicit `allow_answer_carrier=True`
    so output-free training loops can never silently leak ground-truth answers.
    """
    if carrier == "input-month":
        return np.asarray([r["input_index"] - 1 for r in rows], dtype=np.int64)
    if carrier == "offset":
        return np.asarray([r["offset"] for r in rows], dtype=np.int64)
    if carrier == "sum":
        if not allow_answer_carrier:
            raise PermissionError(
                "Carrier 'sum' accesses the ground-truth answer and is forbidden in output-free runs. "
                "Pass allow_answer_carrier=True only for explicitly labeled evaluation or answer-circle ablations."
            )
        return np.asarray([r["sum"] for r in rows], dtype=np.int64)
    raise ValueError(f"Unknown carrier {carrier!r}; expected one of {CARRIERS}")


def answers(rows: list[dict[str, Any]]) -> np.ndarray:
    return np.asarray([r["answer_index"] for r in rows], dtype=np.int64)


def sums(rows: list[dict[str, Any]]) -> np.ndarray:
    return np.asarray([r["sum"] for r in rows], dtype=np.int64)


def neutral_month_prompts(
    templates: list[str] | None = None,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Build neutral calendar prompts for G1 period-12 probing.

    Returns (prompts, month_indices [0..11], template_ids [0..T-1]).
    """
    templates = templates or NEUTRAL_MONTH_TEMPLATES
    prompts, month_vals, tmpl_ids = [], [], []
    for t_idx, tmpl in enumerate(templates):
        for m_idx, m_name in enumerate(MONTHS):
            prompts.append(tmpl.format(month=m_name))
            month_vals.append(m_idx)
            tmpl_ids.append(t_idx)
    return prompts, np.asarray(month_vals, dtype=np.int64), np.asarray(tmpl_ids, dtype=np.int64)


def addition_prompts(
    operand_min: int = 1, operand_max: int = 199
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Plain '{a}+{b}=' prompts for G2 Feucht/Todd Fourier probing (zero month overlap)."""
    prompts, first, second = [], [], []
    for a in range(operand_min, operand_max + 1):
        for b in range(operand_min, operand_max + 1):
            prompts.append(f"{a}+{b}=")
            first.append(a)
            second.append(b)
    return prompts, np.asarray(first, dtype=np.int64), np.asarray(second, dtype=np.int64)


def band_summary(
    predictions: np.ndarray,
    correct: np.ndarray,
    sum_values: np.ndarray,
    bands: dict[str, tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Compute per-band and per-sum accuracy tables."""
    bands = bands or BANDS
    hit = predictions == correct
    band_out: dict[str, dict[str, Any]] = {}
    for name, (low, high) in bands.items():
        mask = (sum_values >= low) & (sum_values <= high)
        n = int(mask.sum())
        if n == 0:
            continue
        n_correct = int(hit[mask].sum())
        band_out[name] = {"n": n, "correct": n_correct, "accuracy": n_correct / n}
    per_sum: dict[str, dict[str, int]] = {}
    for val in sorted(set(sum_values.tolist())):
        mask = sum_values == val
        per_sum[str(int(val))] = {"n": int(mask.sum()), "correct": int(hit[mask].sum())}
    return {"bands": band_out, "per_sum": per_sum}


_ANSWER_REGEX = re.compile(
    r"Answer\s*:\s*<?(January|February|March|April|May|June|July|August|September|October|November|December)>?\b",
    re.IGNORECASE,
)
_ANY_MONTH_REGEX = re.compile(
    r"\b(January|February|March|April|May|June|July|August|September|October|November|December)\b",
    re.IGNORECASE,
)


def parse_cot_completion(text: str) -> dict[str, Any]:
    """Parse a Track A CoT completion for strict format compliance and month prediction.

    Returns:
        has_answer_tag: whether 'Answer: <Month>' appeared cleanly
        pre_answer_text: prefix up to and including 'Answer:' (for causal hidden-state capture)
        predicted_index: 0..11 month index (-1 if none parsed)
        strict_predicted_index: 0..11 only if matched via 'Answer: <Month>' (-1 otherwise)
        month_mention_count: total month-name occurrences (reward-hacking diagnostic)
    """
    m = _ANSWER_REGEX.search(text)
    all_months = _ANY_MONTH_REGEX.findall(text)
    if m is not None:
        colon_pos = text.find(":", m.start())
        pre_answer = text[: colon_pos + 1] if colon_pos != -1 else text[: m.start()]
        idx = MONTH_TO_INDEX[m.group(1).lower()]
        return {
            "has_answer_tag": True,
            "pre_answer_text": pre_answer,
            "predicted_index": idx,
            "strict_predicted_index": idx,
            "month_mention_count": len(all_months),
        }
    # Check if 'Answer:' appeared without a valid month right after
    tag_match = re.search(r"Answer\s*:", text, re.IGNORECASE)
    pre_answer = text[: tag_match.end()] if tag_match else text
    fallback_idx = MONTH_TO_INDEX[all_months[-1].lower()] if all_months else -1
    return {
        "has_answer_tag": False,
        "pre_answer_text": pre_answer,
        "predicted_index": fallback_idx,
        "strict_predicted_index": -1,
        "month_mention_count": len(all_months),
    }


def month_token_spec(tokenizer: Any, leading_space: bool = True) -> dict[str, Any]:
    """Check whether month names encode as single tokens (with or without leading space).

    Raw base models completing 'A:' predict ' January'..' December' (leading_space=True);
    chat-templated models completing '<think>\\n\\n</think>\\n\\n' predict 'January'..'December'
    (leading_space=False).
    """
    prefix = " " if leading_space else ""
    sequences: list[list[int]] = []
    for name in MONTHS:
        ids = tokenizer.encode(f"{prefix}{name}", add_special_tokens=False)
        if not ids:
            raise RuntimeError(f"Empty tokenization for '{prefix}{name}'")
        sequences.append([int(i) for i in ids])
    all_single = all(len(s) == 1 for s in sequences)
    first_ids = [s[0] for s in sequences]
    unique_first = len(set(first_ids)) == 12
    return {
        "leading_space": leading_space,
        "all_single_token": all_single,
        "unique_first_token": unique_first,
        "single_token_ids": first_ids if (all_single and unique_first) else None,
        "token_sequences": sequences,
        "lengths": {m: len(s) for m, s in zip(MONTHS, sequences)},
    }
