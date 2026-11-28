"""Unit tests for dataset grids, anti-leakage guards, probe prompt isolation, and CoT parsing."""
from __future__ import annotations

import pytest

from rl_neural_geometry import data


def test_grid_counts_and_bands() -> None:
    tr_rows, tr_prompts = data.training_grid(24)
    ev_rows, ev_prompts = data.evaluation_grid(96)
    assert len(tr_rows) == 210
    assert len(tr_prompts) == 210
    assert len(ev_rows) == 1074
    assert len(ev_prompts) == 1074
    # OOD 25-96 has exactly 1074 - 210 = 864 prompts
    ev_sums = data.sums(ev_rows)
    assert int((ev_sums >= 25).sum()) == 864
    assert int((ev_sums <= 24).sum()) == 210
    # Verify calendar arithmetic ground truth
    for r in tr_rows[:20]:
        if r["input_month"] == "June" and r["offset"] == 4:
            assert r["answer_month"] == "October"
        if r["input_month"] == "November" and r["offset"] == 3:
            assert r["answer_month"] == "February"


def test_strict_anti_leakage_guard_on_sum_carrier() -> None:
    tr_rows, _ = data.training_grid(24)
    # Output-free carriers work by default
    im = data.carrier_values("input-month", tr_rows)
    off = data.carrier_values("offset", tr_rows)
    assert len(im) == 210 and len(off) == 210
    assert int(im.min()) == 0 and int(im.max()) == 11

    # Requesting 'sum' without explicit override MUST raise PermissionError
    with pytest.raises(PermissionError):
        data.carrier_values("sum", tr_rows)

    # Explicit opt-in works for evaluation / explicitly labeled answer-circle ablation
    s = data.carrier_values("sum", tr_rows, allow_answer_carrier=True)
    assert int(s.min()) == 2 and int(s.max()) == 24


def test_zero_overlap_between_probe_prompts_and_eval_prompts() -> None:
    _, ev_prompts = data.evaluation_grid(96)
    ev_set = set(ev_prompts)
    add_prompts, _, _ = data.addition_prompts(1, 30)
    cal_prompts, cal_m, cal_t = data.neutral_month_prompts()
    assert len(cal_prompts) == 30 * 12
    assert set(add_prompts).isdisjoint(ev_set)
    assert set(cal_prompts).isdisjoint(ev_set)
    # Neutral calendar prompts must contain zero arithmetic keywords
    for p in cal_prompts:
        low = p.lower()
        assert "after" not in low
        assert "months" not in low
        assert "+" not in low


def test_cot_parser_extracts_pre_answer_and_detects_malformed() -> None:
    good = " June is month 6. Adding 4 gives month 10.\nAnswer: October"
    p = data.parse_cot_completion(good)
    assert p["has_answer_tag"] is True
    assert p["strict_predicted_index"] == 9
    assert p["pre_answer_text"].endswith("Answer:")
    assert p["month_mention_count"] == 2

    bad = "Maybe June June June June June"
    pb = data.parse_cot_completion(bad)
    assert pb["has_answer_tag"] is False
    assert pb["strict_predicted_index"] == -1
    assert pb["month_mention_count"] == 5


def test_prompt_mode_inference_and_formatting() -> None:
    class _RawTok:
        chat_template = None

    class _ChatTok:
        chat_template = "dummy"

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False):
            tag = "<think>" if enable_thinking else "<think>\n\n</think>\n\n"
            return f"USER:{msgs[0]['content']}|ASS:{tag}"

    assert data.infer_prompt_mode("Qwen/Qwen3.5-2B-Base", _ChatTok()) == "raw"
    assert data.infer_prompt_mode("Qwen/Qwen3.5-2B", _RawTok()) == "raw"
    assert data.infer_prompt_mode("Qwen/Qwen3.5-2B", _ChatTok()) == "chat"

    rows = data.build_grid(2, 4)
    raw_d = data.format_direct_prompts(rows, _ChatTok(), prompt_mode="raw")
    chat_d = data.format_direct_prompts(rows, _ChatTok(), prompt_mode="chat")
    chat_c = data.format_cot_prompts(rows, _ChatTok(), prompt_mode="chat", enable_thinking=False)
    assert raw_d[0].startswith("Q: What month is") and raw_d[0].endswith("\nA:")
    assert chat_d[0].startswith("USER:What month is") and "<think>\n\n</think>" in chat_d[0]
    assert "Answer: <Month>" in chat_c[0]
