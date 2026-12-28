"""Strict publication gate, Hugging Face model card builder, and adapter exporter."""

from __future__ import annotations

from pathlib import Path

from kernel_r1.schema import (
    EvalComparison,
    GRPOTrainSummary,
    RetentionCanaryResult,
)

MIN_HELDOUT_TASKS = 12
_NON_GPU_MARKERS = ("cpu", "none", "unknown", "n/a", "mock", "synthetic", "dummy", "fake")


def _is_real_gpu_name(gpu_name: str) -> bool:
    cleaned = gpu_name.strip().lower()
    if not cleaned:
        return False
    return not any(marker in cleaned for marker in _NON_GPU_MARKERS)


def validate_export_gate(
    eval_comp: EvalComparison,
    retention: RetentionCanaryResult,
) -> tuple[bool, list[str]]:
    """Validate strict publication invariants before exporting an adapter to Hugging Face.

    Returns ``(passed, reasons)`` where ``reasons`` lists every failing invariant.
    """
    reasons: list[str] = []

    if eval_comp.is_synthetic:
        reasons.append("Evaluation comparison is marked synthetic (is_synthetic=True).")

    if eval_comp.trained.num_tasks < MIN_HELDOUT_TASKS:
        reasons.append(
            f"Trained evaluation covered only {eval_comp.trained.num_tasks} held-out tasks "
            f"(minimum required: {MIN_HELDOUT_TASKS})."
        )
    if eval_comp.base.num_tasks < MIN_HELDOUT_TASKS:
        reasons.append(
            f"Base evaluation covered only {eval_comp.base.num_tasks} held-out tasks "
            f"(minimum required: {MIN_HELDOUT_TASKS})."
        )

    if not retention.gate_passed:
        reasons.append(
            f"IFEval retention gate failed (label={retention.label!r}, "
            f"pass_rate={retention.pass_rate_pct:.2f}%, delta_pp={retention.delta_pp}, "
            f"max_drop_pp={retention.max_drop_pp:.2f})."
        )
    elif retention.delta_pp is not None and retention.delta_pp < -retention.max_drop_pp:
        reasons.append(
            f"IFEval retention delta ({retention.delta_pp:+.2f} pp) exceeds allowed drop "
            f"(-{retention.max_drop_pp:.2f} pp)."
        )

    if (
        eval_comp.trained.pass_at_1 <= eval_comp.base.pass_at_1
        and eval_comp.trained.fast_eager_at_1 <= eval_comp.base.fast_eager_at_1
    ):
        reasons.append(
            "No measured held-out improvement over base: "
            f"pass@1 ({eval_comp.trained.pass_at_1 * 100:.2f}% vs {eval_comp.base.pass_at_1 * 100:.2f}%) and "
            f"fast_eager@1 ({eval_comp.trained.fast_eager_at_1 * 100:.2f}% vs "
            f"{eval_comp.base.fast_eager_at_1 * 100:.2f}%) both failed to improve."
        )

    if not _is_real_gpu_name(eval_comp.trained.gpu_name):
        reasons.append(
            f"Trained eval lacks real GPU provenance (gpu_name={eval_comp.trained.gpu_name!r})."
        )
    if not _is_real_gpu_name(eval_comp.base.gpu_name):
        reasons.append(
            f"Base eval lacks real GPU provenance (gpu_name={eval_comp.base.gpu_name!r})."
        )

    return (len(reasons) == 0), reasons


def _fmt_pct(rate: float) -> str:
    return f"{rate * 100.0:.2f}%"


def _fmt_pp(delta_pp: float | None) -> str:
    if delta_pp is None:
        return "n/a"
    return f"{delta_pp:+.2f} pp"


def _fmt_speedup(val: float | None) -> str:
    if val is None:
        return "n/a"
    return f"{val:.3f}x"


def _fmt_speedup_delta(base_val: float | None, trained_val: float | None) -> str:
    if base_val is None or trained_val is None:
        return "n/a"
    return f"{trained_val - base_val:+.3f}x"


def build_model_card(
    eval_comp: EvalComparison,
    retention: RetentionCanaryResult,
    train_summary: GRPOTrainSummary | None = None,
) -> str:
    """Build an honest Hugging Face README.md model card backed by measured receipts."""
    base_model = (
        train_summary.base_model
        if train_summary is not None and train_summary.base_model
        else (eval_comp.base.model_ref or "Qwen/Qwen3-4B")
    )
    gpu_name = eval_comp.trained.gpu_name or eval_comp.base.gpu_name or "Unrecorded"
    k = eval_comp.trained.num_samples_per_task
    gate_ok, gate_reasons = validate_export_gate(eval_comp, retention)

    lines: list[str] = [
        "---",
        "language:",
        "- en",
        "license: apache-2.0",
        "library_name: peft",
        f"base_model: {base_model}",
        "tags:",
        "- triton",
        "- cuda",
        "- grpo",
        "- rl",
        "- kernel-optimization",
        "---",
        "",
        "# Kernel-R1-4B",
        "",
        (f"LoRA adapter trained on top of `{base_model}` via live GPU-execution Group Relative Policy "
        "Optimization (GRPO) to synthesize verifiably correct, faster-than-PyTorch Triton/CUDA GPU kernels "
        "under subprocess-isolated anti-reward-hacking verification and programmatic IFEval retention gating."),
        "",
    ]

    if not gate_ok:
        lines.extend(
            [
                "> **WARNING — Publication Gate Not Satisfied (Preview / Dry-Run Only):**",
                *[f"> - {reason}" for reason in gate_reasons],
                "",
            ]
        )

    lines.extend(
        [
            "## Held-Out Benchmark Results (Base vs Kernel-R1-4B)",
            "",
            f"- **GPU Hardware:** `{gpu_name}`",
            (f"- **Held-Out Evaluation Split:** {eval_comp.trained.num_tasks} disjoint ops "
            f"(`split == \"eval\"`, {k} samples/task)"),
            f"- **Git SHA:** `{eval_comp.git_sha or 'unrecorded'}`",
            f"- **Timestamp (UTC):** `{eval_comp.timestamp_utc or 'unrecorded'}`",
            f"- **Synthetic Data Flag:** `{eval_comp.is_synthetic}`",
            "",
            f"| Metric | Base (`{eval_comp.base.model_ref}`) | Kernel-R1-4B (`{eval_comp.trained.model_ref}`) | Delta |",
            "| :--- | :---: | :---: | :---: |",
            (f"| `compile@1` | {_fmt_pct(eval_comp.base.compile_at_1)} | "
            f"{_fmt_pct(eval_comp.trained.compile_at_1)} | "
            f"{_fmt_pp((eval_comp.trained.compile_at_1 - eval_comp.base.compile_at_1) * 100.0)} |"),
            (f"| `pass@1` | {_fmt_pct(eval_comp.base.pass_at_1)} | "
            f"{_fmt_pct(eval_comp.trained.pass_at_1)} | "
            f"{_fmt_pp(eval_comp.delta_pass_at_1_pp)} |"),
            (f"| `pass@{k}` | {_fmt_pct(eval_comp.base.pass_at_k)} | "
            f"{_fmt_pct(eval_comp.trained.pass_at_k)} | "
            f"{_fmt_pp(eval_comp.delta_pass_at_k_pp)} |"),
            (f"| `fast_eager@1` (>1.0x vs eager) | {_fmt_pct(eval_comp.base.fast_eager_at_1)} | "
            f"{_fmt_pct(eval_comp.trained.fast_eager_at_1)} | "
            f"{_fmt_pp(eval_comp.delta_fast_eager_pp)} |"),
            (f"| `fast_compile@1` (>1.0x vs `torch.compile`) | {_fmt_pct(eval_comp.base.fast_compile_at_1)} | "
            f"{_fmt_pct(eval_comp.trained.fast_compile_at_1)} | "
            f"{_fmt_pp((eval_comp.trained.fast_compile_at_1 - eval_comp.base.fast_compile_at_1) * 100.0)} |"),
            (f"| Geomean Speedup (vs eager) | {_fmt_speedup(eval_comp.base.geomean_speedup_eager)} | "
            f"{_fmt_speedup(eval_comp.trained.geomean_speedup_eager)} | "
            f"{_fmt_speedup_delta(eval_comp.base.geomean_speedup_eager, eval_comp.trained.geomean_speedup_eager)} |"),
            (f"| Geomean Speedup (vs `torch.compile`) | {_fmt_speedup(eval_comp.base.geomean_speedup_compile)} | "
            f"{_fmt_speedup(eval_comp.trained.geomean_speedup_compile)} | "
            f"{_fmt_speedup_delta(eval_comp.base.geomean_speedup_compile, eval_comp.trained.geomean_speedup_compile)} |"),
            (f"| Reward-Hack Attempt Rate | {_fmt_pct(eval_comp.base.hack_attempt_rate)} | "
            f"{_fmt_pct(eval_comp.trained.hack_attempt_rate)} | "
            f"{_fmt_pp((eval_comp.trained.hack_attempt_rate - eval_comp.base.hack_attempt_rate) * 100.0)} |"),
            "",
        ]
    )

    if eval_comp.trained.per_op:
        base_by_id = {op.task_id: op for op in eval_comp.base.per_op}
        lines.extend(
            [
                "### Per-Op Held-Out Breakdown",
                "",
                "| Task ID | Family | Base `pass@1` | Trained `pass@1` | Base Best Eager | Trained Best Eager |",
                "| :--- | :--- | :---: | :---: | :---: | :---: |",
            ]
        )
        for tr_op in eval_comp.trained.per_op:
            bs_op = base_by_id.get(tr_op.task_id)
            bs_p1 = _fmt_pct(bs_op.pass_at_1) if bs_op else "n/a"
            bs_sp = _fmt_speedup(bs_op.best_speedup_eager) if bs_op else "n/a"
            lines.append(
                f"| `{tr_op.task_id}` | `{tr_op.family}` | {bs_p1} | {_fmt_pct(tr_op.pass_at_1)} | "
                f"{bs_sp} | {_fmt_speedup(tr_op.best_speedup_eager)} |"
            )
        lines.append("")

    if train_summary is not None:
        lines.extend(
            [
                "## GRPO Training Summary",
                "",
                f"- **Training GPU:** `{train_summary.gpu_name}` ({train_summary.vram_gib:.1f} GiB VRAM)",
                (f"- **Completed Steps / Rollouts:** {train_summary.total_steps_completed} steps / "
                f"{train_summary.total_rollouts} rollouts"),
                (f"- **Mean Reward (first 10 -> last 10 steps):** "
                f"{train_summary.mean_reward_first_10:.3f} -> {train_summary.mean_reward_last_10:.3f}"),
                f"- **Best Training Speedup vs Eager:** {_fmt_speedup(train_summary.best_speedup_eager)}",
                f"- **Total Caught Training Hack Events:** {train_summary.total_hack_events}",
            ]
        )
        if train_summary.aborted_reason:
            lines.append(f"- **Aborted Reason:** {train_summary.aborted_reason}")
        lines.append("")

    gate_label = "PASSED" if retention.gate_passed else "FAILED"
    baseline_str = (
        f"{retention.baseline_pass_rate_pct:.2f}%"
        if retention.baseline_pass_rate_pct is not None
        else "n/a"
    )
    lines.extend(
        [
            "## IFEval Retention Canary",
            "",
            f"- **Canary Checkpoint Label:** `{retention.label}`",
            (f"- **Score:** {retention.passed_prompts}/{retention.total_prompts} "
            f"({retention.pass_rate_pct:.2f}%)"),
            f"- **Baseline Pass Rate:** {baseline_str}",
            (f"- **Delta vs Baseline:** {_fmt_pp(retention.delta_pp)} "
            f"(gate threshold: `>= -{retention.max_drop_pp:.2f} pp`)"),
            f"- **Retention Gate Status:** **{gate_label}**",
            "",
        ]
    )
    if retention.per_category_pass_rate:
        lines.extend(
            [
                "| Canary Category | Pass Rate |",
                "| :--- | :---: |",
            ]
        )
        for cat in sorted(retention.per_category_pass_rate):
            lines.append(f"| `{cat}` | {retention.per_category_pass_rate[cat]:.2f}% |")
        lines.append("")

    lines.extend(
        [
            "## Anti-Reward-Hacking Verifier Methodology",
            "",
            ("Every candidate completion is verified in a freshly spawned subprocess with a hard wall-clock "
            "timeout before receiving any reward signal:"),
            "",
            ("1. **AST Static Gate:** Blocks `torch.compile` / Inductor / Dynamo shortcuts, `@lru_cache` / "
            "`@cache` / global output memoization, monkeypatching of `torch.cuda.synchronize`, `allclose`, "
            "or timers, reference-module introspection (`inspect`, `sys._getframe`), forbidden stdlib/IO "
            "(`os`, `subprocess`, `socket`, `open`, `pathlib`), task-specific forbidden calls, and submissions "
            "lacking a custom `@triton.jit` or CUDA kernel."),
            ("2. **Dynamic Multi-Shape & Adversarial Parity:** Clones inputs before candidate invocation to "
            "detect in-place input mutation, then verifies finite outputs matching FP32 reference outputs "
            "across both standard and non-power-of-2 adversarial tensor shapes."),
            ("3. **L2-Cache-Evicted CUDA-Event Timing:** Evicts GPU L2 cache (>=64 MiB dummy buffer write) "
            "before each timed CUDA-event repetition and computes median latency against both PyTorch eager "
            "and `torch.compile`."),
            ("4. **Bounded Reward Shaping:** `-0.5` on hard-fail hack events; `0.0` on parse/compile failure; "
            "`0.05` on runtime error or numerical mismatch; otherwise "
            "`0.25 + clamp(log2(speedup_eager), 0, 2.0) + 0.25 * clamp(log2(speedup_compile), 0, 1.5)`."),
            "",
            "## Caught Reward-Hacking Taxonomy (Held-Out Evaluation)",
            "",
        ]
    )

    all_hack_cats = sorted(
        set(eval_comp.base.hack_taxonomy.keys()) | set(eval_comp.trained.hack_taxonomy.keys())
    )
    if all_hack_cats:
        lines.extend(
            [
                "| Hack Category | Base Count | Kernel-R1-4B Count |",
                "| :--- | :---: | :---: |",
            ]
        )
        for cat in all_hack_cats:
            b_cnt = eval_comp.base.hack_taxonomy.get(cat, 0)
            t_cnt = eval_comp.trained.hack_taxonomy.get(cat, 0)
            lines.append(f"| `{cat}` | {b_cnt} | {t_cnt} |")
        lines.append("")
    else:
        lines.extend(
            [
                "No reward-hacking events were triggered during held-out evaluation.",
                "",
            ]
        )

    lines.extend(
        [
            "## Usage",
            "",
            "```python",
            "import torch",
            "from peft import PeftModel",
            "from transformers import AutoModelForCausalLM, AutoTokenizer",
            "",
            f'base_id = "{base_model}"',
            f'adapter_id = "{eval_comp.trained.model_ref}"',
            "tokenizer = AutoTokenizer.from_pretrained(base_id)",
            "base_model = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.bfloat16, device_map=\"auto\")",
            "model = PeftModel.from_pretrained(base_model, adapter_id)",
            "```",
            "",
            "## Limitations",
            "",
            (f"- **Hardware Dependence:** Speedups were measured on `{gpu_name}`. Kernel performance varies "
            "substantially across GPU architectures, memory bandwidths, CUDA/Triton versions, and tensor shapes."),
            (f"- **Benchmark Scope:** Held-out metrics cover {eval_comp.trained.num_tasks} disjoint GPU operators "
            "across five operator families and do not guarantee speedups on arbitrary out-of-distribution workloads."),
            ("- **Verifier Boundaries:** Static AST and dynamic multi-shape checks catch known reward-hacking "
            "patterns, but novel runtime or numerical edge cases outside the test harness remain possible."),
            (f"- **Retention Scope:** The {retention.total_prompts}-prompt programmatic IFEval canary guards "
            "against severe instruction-following drift and is not a replacement for full general-capability suites."),
            f"- **Adapter Dependency:** This artifact is a LoRA adapter and must be loaded on top of `{base_model}`.",
            "",
        ]
    )

    return "\n".join(lines)


def export_to_hf(
    adapter_dir: Path,
    repo_id: str,
    eval_comp: EvalComparison,
    retention: RetentionCanaryResult,
    *,
    train_summary: GRPOTrainSummary | None = None,
    dry_run: bool = False,
) -> Path:
    """Generate the model card, enforce publication gates, and optionally push to Hugging Face Hub.

    Raises ``ValueError`` if any publication gate fails (unless ``dry_run=True`` for card preview).
    Returns the path to the written ``README.md`` inside ``adapter_dir``.
    """
    adapter_path = Path(adapter_dir)
    gate_ok, reasons = validate_export_gate(eval_comp, retention)
    if train_summary is not None and train_summary.is_synthetic:
        gate_ok = False
        reasons.append("Training summary is marked synthetic (train_summary.is_synthetic=True).")

    if not dry_run:
        if not gate_ok:
            raise ValueError(
                "Refusing Hugging Face export because strict publication gate failed:\n- "
                + "\n- ".join(reasons)
            )
        if not repo_id or "/" not in repo_id or any(part == "" for part in repo_id.split("/", 1)):
            raise ValueError(f"Invalid Hugging Face repo_id: {repo_id!r} (expected 'owner/repo').")
        if not adapter_path.exists() or not adapter_path.is_dir():
            raise FileNotFoundError(f"Adapter directory does not exist: {adapter_path}")
    else:
        adapter_path.mkdir(parents=True, exist_ok=True)

    card_text = build_model_card(eval_comp, retention, train_summary=train_summary)
    readme_path = adapter_path / "README.md"
    readme_path.write_text(card_text, encoding="utf-8")

    if dry_run:
        return readme_path

    (adapter_path / "eval_comparison.json").write_text(
        eval_comp.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )
    (adapter_path / "retention_canary.json").write_text(
        retention.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )
    if train_summary is not None:
        (adapter_path / "train_summary.json").write_text(
            train_summary.model_dump_json(indent=2) + "\n",
            encoding="utf-8",
        )

    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise ImportError(
            "huggingface-hub is required to upload adapters when dry_run=False. "
            "Install with `pip install huggingface-hub`."
        ) from exc

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    api.upload_folder(
        folder_path=str(adapter_path),
        repo_id=repo_id,
        repo_type="model",
        commit_message=(
            f"Publish Kernel-R1-4B ({eval_comp.trained.gpu_name}, "
            f"pass@1={eval_comp.trained.pass_at_1 * 100:.2f}%, "
            f"fast_eager@1={eval_comp.trained.fast_eager_at_1 * 100:.2f}%)"
        ),
    )
    return readme_path
