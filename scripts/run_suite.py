"""Modular, resumable runner for the preregistered RL-from-Neural-Geometry experiment suite.

Loads the frozen base LLM once per invocation, executes requested phases/configs across seeds,
and refreshes figures + GitHub Pages explorer automatically after each run.
"""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
from typing import Any

import torch

from rl_neural_geometry import data, pipeline, reporting
from rl_neural_geometry.config import CONFIGS_DIR, RESULTS_DIR, configure_hf_cache, make_run_config, save_configs_jsonl
from rl_neural_geometry.model import load_text_backbone, load_tokenizer


def build_suite_configs(
    model_name: str,
    edit_layer: int,
    supervise_layer: int,
    b1_edit_layer: int | None = None,
    track_a_layers: list[int] | None = None,
    alt_edit_layer: int | None = None,
    alt_supervise_layer: int | None = None,
    prompt_mode: str = "chat",
    cot_eval_limit: int = 1074,
) -> dict[str, list[dict[str, Any]]]:
    """Return preregistered configurations grouped by execution phase."""
    common = dict(
        model_name=model_name,
        prompt_mode=prompt_mode,
        edit_layers=[edit_layer],
        supervise_layer=supervise_layer,
        site="resid",
    )
    b1_common = dict(
        model_name=model_name,
        prompt_mode=prompt_mode,
        edit_layers=[b1_edit_layer if b1_edit_layer is not None else edit_layer],
        supervise_layer=supervise_layer,
        site="resid",
    )
    a_common = dict(
        model_name=model_name,
        prompt_mode=prompt_mode,
        edit_layers=list(track_a_layers) if track_a_layers else [edit_layer],
        supervise_layer=supervise_layer,
        site="resid",
    )
    slug = pipeline.model_slug(model_name)

    base = [
        make_run_config("base_direct", "base", "base_direct", **common),
        make_run_config("base_cot", "base", "base_cot", eval_cot_limit=cot_eval_limit, **common),
    ]

    # Stage 1A — Track B1: Latent-Action GRPO (Direct single-token RL, zero backprop through LLM)
    main_b1 = [
        make_run_config(
            "rl_latent_grpo_g12", "main_b1", "latent_action_grpo",
            geometry_set="g12", periods=[2, 5, 10, 12, 20], planes="canonical",
            action_dim=32, bottleneck_dim=16, init_std=0.08, group_size=8,
            steps=200, lr=5e-3, kl_beta=0.01, grpo_epochs=2, **b1_common,
        ),
        make_run_config(
            "rl_latent_grpo_g2", "main_b1", "latent_action_grpo",
            geometry_set="g2", periods=[2, 5, 10, 20], planes="canonical",
            action_dim=32, bottleneck_dim=16, init_std=0.08, group_size=8,
            steps=200, lr=5e-3, kl_beta=0.01, grpo_epochs=2, **b1_common,
        ),
        make_run_config(
            "rl_latent_grpo_g1", "main_b1", "latent_action_grpo",
            geometry_set="g1", periods=[12], planes="g1_cal",
            action_dim=32, bottleneck_dim=16, init_std=0.08, group_size=8,
            steps=200, lr=5e-3, kl_beta=0.01, grpo_epochs=2, **b1_common,
        ),
    ]

    # Stage 1B — Track B2: Antithetic ES / PGPE on rank-1 MLP LoRA
    main_b2 = [
        make_run_config(
            "rl_es_geom_g2", "main_b2", "es",
            geometry_set="g2", periods=[2, 5, 10, 20], planes="canonical",
            reward_mode="neg_geom_loss", rank=1, scaling=2.0,
            es_pairs=14, es_sigma=0.004, steps=180, lr=0.0022, weight_decay=0.03, microbatch=70, **common,
        ),
        make_run_config(
            "rl_es_geom_g12", "main_b2", "es",
            geometry_set="g12", periods=[2, 5, 10, 12, 20], planes="canonical",
            reward_mode="neg_geom_loss", rank=1, scaling=2.0,
            es_pairs=14, es_sigma=0.004, steps=180, lr=0.0022, weight_decay=0.03, microbatch=70, **common,
        ),
        make_run_config(
            "rl_es_procrustes_r2_g2", "main_b2", "es",
            geometry_set="g2", periods=[2, 5, 10, 20], planes="canonical",
            reward_mode="procrustes_r2", rank=1, scaling=2.0,
            es_pairs=14, es_sigma=0.004, steps=180, lr=0.0022, weight_decay=0.03, microbatch=70, **common,
        ),
        make_run_config(
            "rl_es_procrustes_r2", "main_b2", "es",
            geometry_set="g12", periods=[2, 5, 10, 12, 20], planes="canonical",
            reward_mode="procrustes_r2", rank=1, scaling=2.0,
            es_pairs=14, es_sigma=0.004, steps=180, lr=0.0022, weight_decay=0.03, microbatch=70, **common,
        ),
    ]

    # Stage 1C — Track A: Token-Space Geometric RLFR (CISPO on CoT rollouts, frozen pi_base probe)
    main_a = [
        make_run_config(
            "rlfr_token_cispo_g12", "main_a", "token_rlfr",
            geometry_set="g12", periods=[2, 5, 10, 12, 20], planes="canonical_cot",
            reward_type="geometry", probe_activation_source="base", rl_algo="cispo",
            rank=4, scaling=2.0, lr=2e-4, kl_beta=0.02, cispo_clip=4.0,
            steps=60, prompts_per_step=8, group_size=4, max_new_tokens=72,
            eval_cot_limit=cot_eval_limit, **a_common,
        ),
        make_run_config(
            "rlfr_token_cispo_g1", "main_a", "token_rlfr",
            geometry_set="g1", periods=[12], planes="g1_cal_cot",
            reward_type="geometry", probe_activation_source="base", rl_algo="cispo",
            rank=4, scaling=2.0, lr=2e-4, kl_beta=0.02, cispo_clip=4.0,
            steps=60, prompts_per_step=8, group_size=4, max_new_tokens=72,
            eval_cot_limit=cot_eval_limit, **a_common,
        ),
    ]

    # Stage 2 — Falsification Controls (exact mirror of main methods!)
    controls = [
        make_run_config(
            "ctl_b1_shuffled", "controls", "latent_action_grpo",
            geometry_set="g12", periods=[2, 5, 10, 12, 20], planes="canonical",
            shuffled_targets=True, action_dim=32, bottleneck_dim=16, init_std=0.08,
            group_size=8, steps=200, lr=5e-3, kl_beta=0.01, grpo_epochs=2, **b1_common,
        ),
        make_run_config(
            "ctl_b1_randomplanes", "controls", "latent_action_grpo",
            geometry_set="g12", periods=[2, 5, 10, 12, 20], planes="random",
            action_dim=32, bottleneck_dim=16, init_std=0.08,
            group_size=8, steps=200, lr=5e-3, kl_beta=0.01, grpo_epochs=2, **b1_common,
        ),
        make_run_config(
            "ctl_b1_spanplanes", "controls", "latent_action_grpo",
            geometry_set="g12", periods=[2, 5, 10, 12, 20], planes="span",
            action_dim=32, bottleneck_dim=16, init_std=0.08,
            group_size=8, steps=200, lr=5e-3, kl_beta=0.01, grpo_epochs=2, **b1_common,
        ),
        make_run_config(
            "ctl_b1_random_reward", "controls", "latent_action_grpo",
            geometry_set="g12", periods=[2, 5, 10, 12, 20], planes="canonical",
            random_reward_control=True, action_dim=32, bottleneck_dim=16, init_std=0.08,
            group_size=8, steps=200, lr=5e-3, kl_beta=0.01, grpo_epochs=2, **b1_common,
        ),
        make_run_config(
            "ctl_b2_shuffled_g2", "controls", "es",
            geometry_set="g2", periods=[2, 5, 10, 20], planes="canonical",
            shuffled_targets=True, reward_mode="neg_geom_loss", rank=1, scaling=2.0,
            es_pairs=14, es_sigma=0.004, steps=180, lr=0.0022, weight_decay=0.03, microbatch=70, **common,
        ),
        make_run_config(
            "ctl_b2_randomplanes_g2", "controls", "es",
            geometry_set="g2", periods=[2, 5, 10, 20], planes="random",
            reward_mode="neg_geom_loss", rank=1, scaling=2.0,
            es_pairs=14, es_sigma=0.004, steps=180, lr=0.0022, weight_decay=0.03, microbatch=70, **common,
        ),
        make_run_config(
            "ctl_b2_spanplanes_g2", "controls", "es",
            geometry_set="g2", periods=[2, 5, 10, 20], planes="span",
            reward_mode="neg_geom_loss", rank=1, scaling=2.0,
            es_pairs=14, es_sigma=0.004, steps=180, lr=0.0022, weight_decay=0.03, microbatch=70, **common,
        ),
        make_run_config(
            "ctl_b2_random_reward", "controls", "es",
            geometry_set="g2", periods=[2, 5, 10, 20], planes="canonical",
            random_reward_control=True, reward_mode="neg_geom_loss", rank=1, scaling=2.0,
            es_pairs=14, es_sigma=0.004, steps=180, lr=0.0022, weight_decay=0.03, microbatch=70, **common,
        ),
        make_run_config(
            "ctl_b2_shuffled", "controls", "es",
            geometry_set="g12", periods=[2, 5, 10, 12, 20], planes="canonical",
            shuffled_targets=True, reward_mode="neg_geom_loss", rank=1, scaling=2.0,
            es_pairs=14, es_sigma=0.004, steps=180, lr=0.0022, weight_decay=0.03, microbatch=70, **common,
        ),
        make_run_config(
            "ctl_b2_randomplanes", "controls", "es",
            geometry_set="g12", periods=[2, 5, 10, 12, 20], planes="random",
            reward_mode="neg_geom_loss", rank=1, scaling=2.0,
            es_pairs=14, es_sigma=0.004, steps=180, lr=0.0022, weight_decay=0.03, microbatch=70, **common,
        ),
        make_run_config(
            "ctl_a_shuffled", "controls", "token_rlfr",
            geometry_set="g12", periods=[2, 5, 10, 12, 20], planes="canonical_cot",
            shuffled_targets=True, reward_type="geometry", probe_activation_source="base",
            rl_algo="cispo", rank=4, scaling=2.0, lr=2e-4, kl_beta=0.02, cispo_clip=4.0,
            steps=60, prompts_per_step=8, group_size=4, max_new_tokens=72,
            eval_cot_limit=cot_eval_limit, **a_common,
        ),
        make_run_config(
            "ctl_a_format_only", "controls", "token_rlfr",
            geometry_set="g12", periods=[2, 5, 10, 12, 20], planes="canonical_cot",
            reward_type="format_only", probe_activation_source="base",
            rl_algo="cispo", rank=4, scaling=2.0, lr=2e-4, kl_beta=0.02, cispo_clip=4.0,
            steps=60, prompts_per_step=8, group_size=4, max_new_tokens=72,
            eval_cot_limit=cot_eval_limit, **a_common,
        ),
    ]

    # Stage 3 — Differentiable Oracle & Output-Supervised Reference Baselines
    baselines = [
        make_run_config(
            "oracle_diff_geom_g12", "baselines", "diff_geometry",
            geometry_set="g12", periods=[2, 5, 10, 12, 20], planes="canonical",
            rank=1, scaling=2.0, steps=200, lr=2e-3, **common,
        ),
        make_run_config(
            "oracle_diff_geom_g2", "baselines", "diff_geometry",
            geometry_set="g2", periods=[2, 5, 10, 20], planes="canonical",
            rank=1, scaling=2.0, steps=200, lr=2e-3, **common,
        ),
        make_run_config(
            "oracle_diff_geom_g1", "baselines", "diff_geometry",
            geometry_set="g1", periods=[12], planes="g1_cal",
            rank=1, scaling=2.0, steps=200, lr=2e-3, **common,
        ),
        make_run_config(
            "baseline_task_ce_r1", "baselines", "task_ce",
            rank=1, scaling=2.0, steps=200, lr=2e-3, uses_output_labels=True, **common,
        ),
        make_run_config(
            "baseline_task_ce_r8", "baselines", "task_ce",
            rank=8, scaling=2.0, steps=200, lr=2e-3, uses_output_labels=True, **common,
        ),
        make_run_config(
            "baseline_rlvr_cot", "baselines", "token_rlfr",
            planes="canonical_cot", reward_type="rlvr_acc", probe_activation_source="base",
            rl_algo="cispo", rank=4, scaling=2.0, lr=2e-4, kl_beta=0.02, cispo_clip=4.0,
            steps=60, prompts_per_step=8, group_size=4, max_new_tokens=72,
            uses_output_labels=True, eval_cot_limit=cot_eval_limit, **a_common,
        ),
    ]

    # Stage 4 — Ablations (H2 live probe, H4 spread collapse, H5 dynamic frame, answer circle, hybrid layers)
    ablations = [
        make_run_config(
            "abl_b1_no_spread", "ablations", "latent_action_grpo",
            geometry_set="g12", periods=[2, 5, 10, 12, 20], planes="canonical",
            spread_weight=0.0, action_dim=32, bottleneck_dim=16, init_std=0.08,
            group_size=8, steps=200, lr=5e-3, kl_beta=0.01, grpo_epochs=2, **b1_common,
        ),
        make_run_config(
            "abl_b2_no_spread_g2", "ablations", "es",
            geometry_set="g2", periods=[2, 5, 10, 20], planes="canonical",
            spread_weight=0.0, reward_mode="neg_geom_loss", rank=1, scaling=2.0,
            es_pairs=14, es_sigma=0.004, steps=180, lr=0.0022, weight_decay=0.03, microbatch=70, **common,
        ),
        make_run_config(
            "abl_b2_dynamic_frame_g2", "ablations", "es",
            geometry_set="g2", periods=[2, 5, 10, 20], planes="canonical",
            target_frame="dynamic", reward_mode="neg_geom_loss", rank=1, scaling=2.0,
            es_pairs=14, es_sigma=0.004, steps=180, lr=0.0022, weight_decay=0.03, microbatch=70, **common,
        ),
        make_run_config(
            "abl_b2_no_spread", "ablations", "es",
            geometry_set="g12", periods=[2, 5, 10, 12, 20], planes="canonical",
            spread_weight=0.0, reward_mode="neg_geom_loss", rank=1, scaling=2.0,
            es_pairs=14, es_sigma=0.004, steps=180, lr=0.0022, weight_decay=0.03, microbatch=70, **common,
        ),
        make_run_config(
            "abl_b2_dynamic_frame", "ablations", "es",
            geometry_set="g12", periods=[2, 5, 10, 12, 20], planes="canonical",
            target_frame="dynamic", reward_mode="neg_geom_loss", rank=1, scaling=2.0,
            es_pairs=14, es_sigma=0.004, steps=180, lr=0.0022, weight_decay=0.03, microbatch=70, **common,
        ),
        make_run_config(
            "abl_a_live_student_probe", "ablations", "token_rlfr",
            geometry_set="g12", periods=[2, 5, 10, 12, 20], planes="canonical_cot",
            reward_type="geometry", probe_activation_source="student", rl_algo="cispo",
            rank=4, scaling=2.0, lr=2e-4, kl_beta=0.02, cispo_clip=4.0,
            steps=60, prompts_per_step=8, group_size=4, max_new_tokens=72,
            eval_cot_limit=cot_eval_limit, **a_common,
        ),
        make_run_config(
            "abl_a_answer_circle_g1", "ablations", "token_rlfr",
            geometry_set="ans_p12", carriers=["sum"], periods=[12], planes="canonical_cot",
            allow_answer_carrier=True, uses_output_labels=True,
            reward_type="geometry", probe_activation_source="base", rl_algo="cispo",
            rank=4, scaling=2.0, lr=2e-4, kl_beta=0.02, cispo_clip=4.0,
            steps=60, prompts_per_step=8, group_size=4, max_new_tokens=72,
            eval_cot_limit=cot_eval_limit, **a_common,
        ),
        make_run_config(
            "abl_answer_circle_b2", "ablations", "es",
            geometry_set="ans_p12", carriers=["sum"], periods=[12], planes="canonical",
            allow_answer_carrier=True, uses_output_labels=True,
            reward_mode="neg_geom_loss", rank=1, scaling=2.0,
            es_pairs=14, es_sigma=0.004, steps=180, lr=0.0022, weight_decay=0.03, microbatch=70, **common,
        ),
        make_run_config(
            "abl_answer_circle_b1", "ablations", "latent_action_grpo",
            geometry_set="ans_p12", carriers=["sum"], periods=[12], planes="canonical",
            allow_answer_carrier=True, uses_output_labels=True,
            action_dim=32, bottleneck_dim=16, init_std=0.08,
            group_size=8, steps=200, lr=5e-3, kl_beta=0.01, grpo_epochs=2, **b1_common,
        ),
    ]
    if alt_edit_layer is not None:
        ablations.append(
            make_run_config(
                f"abl_b2_editL{alt_edit_layer}", "ablations", "es",
                geometry_set="g12", periods=[2, 5, 10, 12, 20], planes="canonical",
                reward_mode="neg_geom_loss", rank=1, scaling=2.0,
                es_pairs=14, es_sigma=0.004, steps=180, lr=0.0022, weight_decay=0.03, microbatch=70,
                model_name=model_name, prompt_mode=prompt_mode,
                edit_layers=[alt_edit_layer], supervise_layer=supervise_layer, site="resid",
            )
        )
        ablations.append(
            make_run_config(
                f"abl_oracle_editL{alt_edit_layer}", "ablations", "diff_geometry",
                geometry_set="g12", periods=[2, 5, 10, 12, 20], planes="canonical",
                rank=1, scaling=2.0, steps=200, lr=2e-3,
                model_name=model_name, prompt_mode=prompt_mode,
                edit_layers=[alt_edit_layer], supervise_layer=supervise_layer, site="resid",
            )
        )
    if alt_supervise_layer is not None:
        ablations.append(
            make_run_config(
                f"abl_b2_supL{alt_supervise_layer}", "ablations", "es",
                geometry_set="g12", periods=[2, 5, 10, 12, 20], planes="canonical",
                reward_mode="neg_geom_loss", rank=1, scaling=2.0,
                es_pairs=14, es_sigma=0.004, steps=180, lr=0.0022, weight_decay=0.03, microbatch=70,
                model_name=model_name, prompt_mode=prompt_mode,
                edit_layers=[edit_layer], supervise_layer=alt_supervise_layer, site="resid",
            )
        )

    # Stage 5 — Hyperparameter Sensitivity Sweeps (KL beta, radius_scale, LoRA rank)
    sweeps = []
    for beta in (0.0, 0.005, 0.05):
        sweeps.append(
            make_run_config(
                f"sweep_b1_kl_{str(beta).replace('.', 'p')}", "sweeps", "latent_action_grpo",
                geometry_set="g12", periods=[2, 5, 10, 12, 20], planes="canonical",
                action_dim=32, bottleneck_dim=16, init_std=0.08,
                group_size=8, steps=200, lr=5e-3, kl_beta=beta, grpo_epochs=2, **b1_common,
            )
        )
    for alpha_r in (1.0, 1.25, 1.8):
        sweeps.append(
            make_run_config(
                f"sweep_b2_alpha_{str(alpha_r).replace('.', 'p')}", "sweeps", "es",
                geometry_set="g12", periods=[2, 5, 10, 12, 20], planes="canonical",
                radius_scale=alpha_r, reward_mode="neg_geom_loss", rank=1, scaling=2.0,
                es_pairs=14, es_sigma=0.004, steps=180, lr=0.0022, weight_decay=0.03, microbatch=70, **common,
            )
        )
    for rank in (2, 4):
        sweeps.append(
            make_run_config(
                f"sweep_b2_rank_{rank}", "sweeps", "es",
                geometry_set="g12", periods=[2, 5, 10, 12, 20], planes="canonical",
                reward_mode="neg_geom_loss", rank=rank, scaling=2.0,
                es_pairs=14, es_sigma=0.004, steps=180, lr=0.0022, weight_decay=0.03, microbatch=70, **common,
            )
        )
    # Matched G2 hyperparameter & budget sensitivity sweeps around the primary Track B2 winner (rl_es_geom_g2)
    for alpha_r in (1.0, 1.8):
        sweeps.append(
            make_run_config(
                f"sweep_b2_alpha_{str(alpha_r).replace('.', 'p')}_g2", "sweeps", "es",
                geometry_set="g2", periods=[2, 5, 10, 20], planes="canonical",
                radius_scale=alpha_r, reward_mode="neg_geom_loss", rank=1, scaling=2.0,
                es_pairs=14, es_sigma=0.004, steps=180, lr=0.0022, weight_decay=0.03, microbatch=70, **common,
            )
        )
    sweeps.append(
        make_run_config(
            "sweep_b2_rank_2_g2", "sweeps", "es",
            geometry_set="g2", periods=[2, 5, 10, 20], planes="canonical",
            reward_mode="neg_geom_loss", rank=2, scaling=2.0,
            es_pairs=14, es_sigma=0.004, steps=180, lr=0.0022, weight_decay=0.03, microbatch=70, **common,
        )
    )
    for sigma in (0.002, 0.008):
        sweeps.append(
            make_run_config(
                f"sweep_b2_sigma_{str(sigma).replace('.', 'p')}_g2", "sweeps", "es",
                geometry_set="g2", periods=[2, 5, 10, 20], planes="canonical",
                reward_mode="neg_geom_loss", rank=1, scaling=2.0,
                es_pairs=14, es_sigma=sigma, steps=180, lr=0.0022, weight_decay=0.03, microbatch=70, **common,
            )
        )
    sweeps.append(
        make_run_config(
            "sweep_b2_steps_360_g2", "sweeps", "es",
            geometry_set="g2", periods=[2, 5, 10, 20], planes="canonical",
            reward_mode="neg_geom_loss", rank=1, scaling=2.0,
            es_pairs=14, es_sigma=0.004, steps=360, lr=0.0022, weight_decay=0.03, microbatch=70, **common,
        )
    )

    all_cfgs = base + main_b1 + main_b2 + main_a + controls + baselines + ablations + sweeps
    save_configs_jsonl(CONFIGS_DIR / f"{slug}_suite.jsonl", all_cfgs)

    return {
        "base": base,
        "main_b1": main_b1,
        "main_b2": main_b2,
        "main_a": main_a,
        "controls": controls,
        "baselines": baselines,
        "ablations": ablations,
        "sweeps": sweeps,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute preregistered RL-from-Neural-Geometry suite")
    parser.add_argument("--model", required=True)
    parser.add_argument("--edit-layer", type=int, required=True)
    parser.add_argument("--b1-edit-layer", type=int, default=None)
    parser.add_argument("--track-a-layers", type=int, nargs="+", default=None)
    parser.add_argument("--supervise-layer", type=int, required=True)
    parser.add_argument("--alt-edit-layer", type=int, default=None)
    parser.add_argument("--alt-supervise-layer", type=int, default=None)
    parser.add_argument("--prompt-mode", choices=["auto", "raw", "chat"], default="auto")
    parser.add_argument(
        "--phases",
        nargs="+",
        required=True,
        choices=["base", "main_b1", "main_b2", "main_a", "controls", "baselines", "ablations", "sweeps"],
    )
    parser.add_argument("--only", nargs="*", default=None, help="Optional subset of config_ids to run")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--cot-eval-limit", type=int, default=1074)
    parser.add_argument("--no-ppl", action="store_true")
    args = parser.parse_args()

    configure_hf_cache()
    tok = load_tokenizer(args.model)
    pmode = data.infer_prompt_mode(args.model, tok) if args.prompt_mode == "auto" else args.prompt_mode
    month_spec = data.month_token_spec(tok, leading_space=(pmode == "raw"))

    groups = build_suite_configs(
        model_name=args.model,
        edit_layer=args.edit_layer,
        supervise_layer=args.supervise_layer,
        b1_edit_layer=args.b1_edit_layer,
        track_a_layers=args.track_a_layers,
        alt_edit_layer=args.alt_edit_layer,
        alt_supervise_layer=args.alt_supervise_layer,
        prompt_mode=pmode,
        cot_eval_limit=args.cot_eval_limit,
    )
    slug = pipeline.model_slug(args.model)
    model = load_text_backbone(args.model, device="cuda", dtype=torch.bfloat16)

    try:
        for phase in args.phases:
            for cfg in groups[phase]:
                if args.only and cfg["config_id"] not in args.only:
                    continue
                seeds_for_cfg = [0] if cfg["method"] in ("base_direct", "base_cot") else args.seeds
                for seed in seeds_for_cfg:
                    run_dir = RESULTS_DIR / slug / cfg["config_id"] / f"seed_{seed}"
                    print(f"\n>>> [{phase}] {cfg['config_id']} (seed={seed}, mode={pmode})", flush=True)
                    pipeline.run_single_experiment(
                        cfg, seed, model, tok, month_spec, run_dir, eval_ppl=not args.no_ppl
                    )
                    reporting.regenerate_figures_and_site(model_filter=args.model)
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
