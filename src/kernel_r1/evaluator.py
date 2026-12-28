"""Held-out kernel benchmark evaluator with unbiased pass@k and receipt logging."""

from __future__ import annotations

import inspect
import json
import math
import statistics
import subprocess
from collections import Counter
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from kernel_r1.schema import (
    EvalComparison,
    KernelTask,
    ModelEvalSummary,
    OpEvalRecord,
    VerifyResult,
)


def estimate_pass_at_k(n: int, c: int, k: int) -> float:
    """Compute the exact unbiased Chen et al. pass@k estimator.

    Uses ``1 - comb(n - c, k) / comb(n, k)`` when ``n - c >= k``, else ``1.0``.
    """
    if isinstance(n, bool) or isinstance(c, bool) or isinstance(k, bool):
        raise TypeError("n, c, and k must be integers, not bool")
    if not (isinstance(n, int) and isinstance(c, int) and isinstance(k, int)):
        raise TypeError("n, c, and k must be integers")
    if n <= 0:
        raise ValueError(f"n must be >= 1, got {n}")
    if k < 1 or k > n:
        raise ValueError(f"k must satisfy 1 <= k <= n ({n}), got {k}")
    if c < 0 or c > n:
        raise ValueError(f"c must satisfy 0 <= c <= n ({n}), got {c}")
    if n - c < k:
        return 1.0
    total = math.comb(n, k)
    failing = math.comb(n - c, k)
    return (total - failing) / total


def _geomean(values: Sequence[float]) -> float | None:
    positives = [v for v in values if v is not None and math.isfinite(v) and v > 0.0]
    if not positives:
        return None
    return math.exp(sum(math.log(v) for v in positives) / len(positives))


def _get_git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            timeout=5,
            text=True,
        )
        return out.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _fallback_build_prompt(task: KernelTask) -> str:
    return (
        f"Write a high-performance Triton or CUDA GPU kernel for `{task.name}` ({task.task_id}).\n"
        f"Description: {task.description}\n"
        f"Target signature: {task.signature}\n"
        f"Default dtype: {task.dtype}\n"
        "Reference PyTorch implementation:\n"
        f"```python\n{task.reference_code}\n```\n"
        "Respond with a single ```python ... ``` code block defining `kernel_fn` "
        "without using torch.compile or forbidden shortcuts."
    )


def _resolve_prompt_builder() -> Callable[[KernelTask], str]:
    try:
        from kernel_r1.op_bank import build_prompt

        return build_prompt
    except ImportError:
        return _fallback_build_prompt


def _is_batch_prompts_param(param: inspect.Parameter) -> bool:
    name = param.name.lower()
    if name in {"prompts", "prompt_list", "batch", "texts"}:
        return True
    ann = param.annotation
    if ann is inspect.Parameter.empty:
        return False
    ann_str = str(ann).lower()
    return "list[str]" in ann_str or "sequence[str]" in ann_str or "iterable[str]" in ann_str


def _is_task_param(param: inspect.Parameter) -> bool:
    if param.name.lower() == "task":
        return True
    ann = param.annotation
    if ann is inspect.Parameter.empty:
        return False
    return "kerneltask" in str(ann).lower()


def _generate_samples(
    generate_fn: Callable[..., Any],
    task: KernelTask,
    prompt: str,
    num_samples: int,
) -> list[str]:
    """Invoke a model generation callback across common calling conventions.

    Supported conventions:
    - ``fn(prompt: str, num_samples: int) -> list[str]``
    - ``fn(task: KernelTask, num_samples: int) -> list[str]``
    - ``fn(prompts: list[str]) -> list[str]`` (batched, matching retention canary)
    - ``fn(prompt: str) -> str`` (called ``num_samples`` times)
    """
    try:
        sig = inspect.signature(generate_fn)
        params = list(sig.parameters.values())
    except (TypeError, ValueError):
        params = []

    positional = [
        p
        for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    kw_names = {
        p.name: p
        for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }

    result: Any
    if positional and _is_batch_prompts_param(positional[0]):
        result = generate_fn([prompt] * num_samples)
    else:
        first_arg: Any = task if (positional and _is_task_param(positional[0])) else prompt
        sample_kw = next(
            (name for name in ("num_samples", "n", "k", "num_return_sequences", "samples") if name in kw_names),
            None,
        )
        if sample_kw is not None:
            result = generate_fn(first_arg, **{sample_kw: num_samples})
        elif len(positional) >= 2 and positional[1].default is inspect.Parameter.empty or not positional and any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in params):
            result = generate_fn(first_arg, num_samples)
        else:
            first_out = generate_fn(first_arg)
            if isinstance(first_out, str):
                samples = [first_out]
                for _ in range(num_samples - 1):
                    nxt = generate_fn(first_arg)
                    if not isinstance(nxt, str):
                        raise TypeError(
                            f"generate_fn returned inconsistent type {type(nxt).__name__}; expected str"
                        )
                    samples.append(nxt)
                return samples
            result = first_out

    if isinstance(result, str):
        if num_samples == 1:
            return [result]
        raise ValueError(
            f"generate_fn returned a single str when num_samples={num_samples} were requested"
        )
    if not isinstance(result, Sequence):
        raise TypeError(
            f"generate_fn must return a sequence of completion strings, got {type(result).__name__}"
        )
    samples = list(result)
    if len(samples) != num_samples:
        raise ValueError(
            f"generate_fn returned {len(samples)} completions for {task.task_id}, expected {num_samples}"
        )
    if not all(isinstance(s, str) for s in samples):
        raise ValueError(f"generate_fn completions for {task.task_id} must all be str")
    return samples


def _effective_correct(vr: VerifyResult) -> bool:
    has_hard_hack = any(ev.severity == "hard_fail" for ev in vr.hack_events)
    return bool(vr.correct and not has_hard_hack)


def _evaluate_model(
    *,
    model_label: str,
    model_ref: str,
    generate_fn: Callable[..., Any],
    tasks: Sequence[KernelTask],
    prompt_builder: Callable[[KernelTask], str],
    verifier_fn: Callable[..., VerifyResult],
    num_samples: int,
    git_sha: str,
    timestamp_utc: str,
    is_synthetic: bool,
) -> tuple[ModelEvalSummary, list[dict[str, Any]]]:
    per_op: list[OpEvalRecord] = []
    receipts: list[dict[str, Any]] = []
    device_names: Counter[str] = Counter()
    hack_taxonomy: Counter[str] = Counter()

    all_correct_eager: list[float] = []
    all_correct_compile: list[float] = []
    total_compiled = 0
    total_fast_eager = 0
    total_fast_compile = 0
    total_hack_samples = 0

    for task in tasks:
        prompt = prompt_builder(task)
        completions = _generate_samples(generate_fn, task, prompt, num_samples)

        num_compiled = 0
        num_correct = 0
        num_fast_eager = 0
        num_fast_compile = 0
        num_hack_attempts = 0
        op_eager_speedups: list[float] = []
        op_compile_speedups: list[float] = []

        for sample_idx, completion in enumerate(completions):
            vr = verifier_fn(task, completion)
            if not isinstance(vr, VerifyResult):
                vr = VerifyResult.model_validate(vr)

            if vr.device_name.strip():
                device_names[vr.device_name.strip()] += 1

            is_hack = len(vr.hack_events) > 0
            if is_hack:
                num_hack_attempts += 1
                total_hack_samples += 1
                for ev in vr.hack_events:
                    hack_taxonomy[ev.category] += 1

            if vr.compiled:
                num_compiled += 1
                total_compiled += 1

            ok = _effective_correct(vr)
            if ok:
                num_correct += 1
                if vr.speedup_eager is not None and math.isfinite(vr.speedup_eager) and vr.speedup_eager > 0.0:
                    op_eager_speedups.append(vr.speedup_eager)
                    all_correct_eager.append(vr.speedup_eager)
                    if vr.speedup_eager > 1.0:
                        num_fast_eager += 1
                        total_fast_eager += 1
                if vr.speedup_compile is not None and math.isfinite(vr.speedup_compile) and vr.speedup_compile > 0.0:
                    op_compile_speedups.append(vr.speedup_compile)
                    all_correct_compile.append(vr.speedup_compile)
                    if vr.speedup_compile > 1.0:
                        num_fast_compile += 1
                        total_fast_compile += 1

            receipts.append(
                {
                    "model_label": model_label,
                    "model_ref": model_ref,
                    "task_id": task.task_id,
                    "family": task.family,
                    "sample_idx": sample_idx,
                    "git_sha": git_sha,
                    "timestamp_utc": timestamp_utc,
                    "device_name": vr.device_name,
                    "is_synthetic": is_synthetic,
                    "completion": completion,
                    "verify_result": vr.model_dump(),
                }
            )

        per_op.append(
            OpEvalRecord(
                task_id=task.task_id,
                family=task.family,
                num_samples=num_samples,
                num_compiled=num_compiled,
                num_correct=num_correct,
                num_fast_eager=num_fast_eager,
                num_fast_compile=num_fast_compile,
                num_hack_attempts=num_hack_attempts,
                pass_at_1=estimate_pass_at_k(num_samples, num_correct, 1),
                pass_at_k=estimate_pass_at_k(num_samples, num_correct, num_samples),
                best_speedup_eager=max(op_eager_speedups) if op_eager_speedups else None,
                best_speedup_compile=max(op_compile_speedups) if op_compile_speedups else None,
                median_correct_speedup_eager=(
                    float(statistics.median(op_eager_speedups)) if op_eager_speedups else None
                ),
            )
        )

    num_tasks = len(tasks)
    total_samples = num_tasks * num_samples
    gpu_name = device_names.most_common(1)[0][0] if device_names else ""
    sorted_taxonomy = dict(sorted(hack_taxonomy.items(), key=lambda kv: (-kv[1], kv[0])))

    summary = ModelEvalSummary(
        model_label=model_label,
        model_ref=model_ref,
        gpu_name=gpu_name,
        num_tasks=num_tasks,
        num_samples_per_task=num_samples,
        compile_at_1=total_compiled / total_samples,
        pass_at_1=sum(op.pass_at_1 for op in per_op) / num_tasks,
        pass_at_k=sum(op.pass_at_k for op in per_op) / num_tasks,
        fast_eager_at_1=total_fast_eager / total_samples,
        fast_compile_at_1=total_fast_compile / total_samples,
        geomean_speedup_eager=_geomean(all_correct_eager),
        geomean_speedup_compile=_geomean(all_correct_compile),
        hack_attempt_rate=total_hack_samples / total_samples,
        hack_taxonomy=sorted_taxonomy,
        per_op=per_op,
    )
    return summary, receipts


def run_heldout_eval(
    base_generate_fn: Callable[..., Any],
    trained_generate_fn: Callable[..., Any],
    *,
    tasks: list[KernelTask] | None = None,
    verifier_fn: Callable[..., VerifyResult] | None = None,
    num_samples: int = 4,
    out_dir: Path = Path("results"),
    model_refs: tuple[str, str] = ("Qwen/Qwen3-4B", "checkpoints/kernel-r1-4b"),
    is_synthetic: bool = False,
) -> EvalComparison:
    """Run paired Base vs Trained evaluation strictly on held-out ``split == 'eval'`` tasks.

    Persists ``out_dir/eval_comparison.json`` and per-sample receipts
    ``out_dir/eval_samples.jsonl`` with git SHA, UTC timestamp, and GPU device name.
    """
    if isinstance(num_samples, bool) or not isinstance(num_samples, int) or num_samples < 1:
        raise ValueError(f"num_samples must be an integer >= 1, got {num_samples!r}")
    if len(model_refs) != 2:
        raise ValueError(f"model_refs must be a 2-tuple (base_ref, trained_ref), got {model_refs!r}")

    if tasks is None:
        try:
            from kernel_r1.op_bank import get_tasks
        except ImportError as exc:
            raise ImportError(
                "kernel_r1.op_bank is required when `tasks` is not explicitly provided."
            ) from exc
        tasks = get_tasks("eval")

    if not tasks:
        raise ValueError("tasks must contain at least one held-out eval task")

    leaked_train = [t.task_id for t in tasks if t.split != "eval"]
    if leaked_train:
        raise ValueError(
            "Refusing held-out evaluation because non-eval (train) tasks were provided: "
            + ", ".join(leaked_train)
        )

    seen_ids: set[str] = set()
    dup_ids: list[str] = []
    for t in tasks:
        if t.task_id in seen_ids:
            dup_ids.append(t.task_id)
        seen_ids.add(t.task_id)
    if dup_ids:
        raise ValueError("Duplicate task_id(s) provided to held-out eval: " + ", ".join(dup_ids))

    if verifier_fn is None:
        try:
            from kernel_r1.verifier import verify_candidate
        except ImportError as exc:
            raise ImportError(
                "kernel_r1.verifier is required when `verifier_fn` is not explicitly provided."
            ) from exc
        verifier_fn = verify_candidate

    prompt_builder = _resolve_prompt_builder()
    git_sha = _get_git_sha()
    timestamp_utc = datetime.now(timezone.utc).isoformat()

    base_summary, base_receipts = _evaluate_model(
        model_label="base",
        model_ref=model_refs[0],
        generate_fn=base_generate_fn,
        tasks=tasks,
        prompt_builder=prompt_builder,
        verifier_fn=verifier_fn,
        num_samples=num_samples,
        git_sha=git_sha,
        timestamp_utc=timestamp_utc,
        is_synthetic=is_synthetic,
    )
    trained_summary, trained_receipts = _evaluate_model(
        model_label="trained",
        model_ref=model_refs[1],
        generate_fn=trained_generate_fn,
        tasks=tasks,
        prompt_builder=prompt_builder,
        verifier_fn=verifier_fn,
        num_samples=num_samples,
        git_sha=git_sha,
        timestamp_utc=timestamp_utc,
        is_synthetic=is_synthetic,
    )

    delta_geomean_eager: float | None = None
    if (
        base_summary.geomean_speedup_eager is not None
        and trained_summary.geomean_speedup_eager is not None
    ):
        delta_geomean_eager = trained_summary.geomean_speedup_eager - base_summary.geomean_speedup_eager

    comparison = EvalComparison(
        base=base_summary,
        trained=trained_summary,
        delta_pass_at_1_pp=(trained_summary.pass_at_1 - base_summary.pass_at_1) * 100.0,
        delta_pass_at_k_pp=(trained_summary.pass_at_k - base_summary.pass_at_k) * 100.0,
        delta_fast_eager_pp=(trained_summary.fast_eager_at_1 - base_summary.fast_eager_at_1) * 100.0,
        delta_geomean_speedup_eager=delta_geomean_eager,
        is_synthetic=is_synthetic,
        git_sha=git_sha,
        timestamp_utc=timestamp_utc,
    )

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    (out_path / "eval_comparison.json").write_text(
        comparison.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )
    all_receipts = base_receipts + trained_receipts
    (out_path / "eval_samples.jsonl").write_text(
        "".join(json.dumps(rec, sort_keys=True) + "\n" for rec in all_receipts),
        encoding="utf-8",
    )
    return comparison
