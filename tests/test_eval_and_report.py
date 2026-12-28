"""Unit tests for Lane 3: evaluator, HF publication gate/model card, and HTML/SVG report."""

from __future__ import annotations

import json
import math
import re
import sys
import types
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from kernel_r1.evaluator import estimate_pass_at_k, run_heldout_eval
from kernel_r1.hf_export import build_model_card, export_to_hf, validate_export_gate
from kernel_r1.report import generate_html_report
from kernel_r1.schema import (
    EvalComparison,
    GRPOStepRecord,
    GRPOTrainSummary,
    HackEvent,
    KernelTask,
    ModelEvalSummary,
    OpEvalRecord,
    OpFamily,
    RetentionCanaryResult,
    VerifyResult,
)

FAMILIES: list[OpFamily] = [
    "fused_activations",
    "norms_and_reductions",
    "attention_and_sequence",
    "quantization_and_lora",
    "matrix_and_conv",
]


def _make_task(idx: int, split: str = "eval") -> KernelTask:
    fam = FAMILIES[idx % len(FAMILIES)]
    return KernelTask(
        task_id=f"{split}_op_{idx:02d}",
        name=f"Op {idx:02d}",
        family=fam,
        split=split,  # type: ignore[arg-type]
        description=f"Synthetic test operator {idx:02d}",
        signature="def kernel_fn(x):",
        reference_code="def ref(x):\n    return x * 2",
        input_spec_code="def make_inputs(shape, device, dtype):\n    return ()",
        test_shapes=[{"M": 64, "N": 128}],
        adversarial_shapes=[{"M": 37, "N": 193}],
        benchmark_shape={"M": 1024, "N": 1024},
    )


def _make_eval_comparison(
    *,
    num_tasks: int = 12,
    base_pass1: float = 0.25,
    trained_pass1: float = 0.50,
    base_fast1: float = 0.10,
    trained_fast1: float = 0.35,
    gpu_name: str = "NVIDIA A100-SXM4-40GB",
    base_gpu_name: str | None = None,
    is_synthetic: bool = False,
) -> EvalComparison:
    base_ops = [
        OpEvalRecord(
            task_id=f"eval_op_{i:02d}",
            family=FAMILIES[i % len(FAMILIES)],
            num_samples=4,
            num_compiled=2,
            num_correct=1 if i % 2 == 0 else 0,
            num_fast_eager=1 if i % 4 == 0 else 0,
            num_fast_compile=0,
            num_hack_attempts=1 if i == 0 else 0,
            pass_at_1=0.25 if i % 2 == 0 else 0.0,
            pass_at_k=1.0 if i % 2 == 0 else 0.0,
            best_speedup_eager=1.12 if i % 4 == 0 else (0.85 if i % 2 == 0 else None),
            best_speedup_compile=0.92 if i % 2 == 0 else None,
            median_correct_speedup_eager=1.05 if i % 4 == 0 else (0.85 if i % 2 == 0 else None),
        )
        for i in range(num_tasks)
    ]
    trained_ops = [
        OpEvalRecord(
            task_id=f"eval_op_{i:02d}",
            family=FAMILIES[i % len(FAMILIES)],
            num_samples=4,
            num_compiled=3,
            num_correct=2,
            num_fast_eager=2 if i % 3 != 0 else 1,
            num_fast_compile=1 if i % 3 == 0 else 0,
            num_hack_attempts=0,
            pass_at_1=0.5,
            pass_at_k=1.0,
            best_speedup_eager=1.45 + 0.05 * (i % 4),
            best_speedup_compile=1.08 if i % 3 == 0 else 0.96,
            median_correct_speedup_eager=1.30 + 0.04 * (i % 4),
        )
        for i in range(num_tasks)
    ]
    base = ModelEvalSummary(
        model_label="base",
        model_ref="Qwen/Qwen3-4B",
        gpu_name=gpu_name if base_gpu_name is None else base_gpu_name,
        num_tasks=num_tasks,
        num_samples_per_task=4,
        compile_at_1=0.50,
        pass_at_1=base_pass1,
        pass_at_k=min(1.0, base_pass1 * 2.0),
        fast_eager_at_1=base_fast1,
        fast_compile_at_1=0.0,
        geomean_speedup_eager=0.94,
        geomean_speedup_compile=0.88,
        hack_attempt_rate=0.05,
        hack_taxonomy={"torch_compile_bypass": 2},
        per_op=base_ops,
    )
    trained = ModelEvalSummary(
        model_label="trained",
        model_ref="BrightyBrainiac/Kernel-R1-4B",
        gpu_name=gpu_name,
        num_tasks=num_tasks,
        num_samples_per_task=4,
        compile_at_1=0.80,
        pass_at_1=trained_pass1,
        pass_at_k=min(1.0, trained_pass1 * 1.5),
        fast_eager_at_1=trained_fast1,
        fast_compile_at_1=0.15,
        geomean_speedup_eager=1.48,
        geomean_speedup_compile=1.05,
        hack_attempt_rate=0.0,
        hack_taxonomy={},
        per_op=trained_ops,
    )
    return EvalComparison(
        base=base,
        trained=trained,
        delta_pass_at_1_pp=(trained_pass1 - base_pass1) * 100.0,
        delta_pass_at_k_pp=(trained.pass_at_k - base.pass_at_k) * 100.0,
        delta_fast_eager_pp=(trained_fast1 - base_fast1) * 100.0,
        delta_geomean_speedup_eager=1.48 - 0.94,
        is_synthetic=is_synthetic,
        git_sha="abcdef1234567890abcdef1234567890abcdef12",
        timestamp_utc="2026-12-28T16:45:00+00:00",
    )


def _make_retention(
    *,
    label: str = "final",
    passed: int = 43,
    total: int = 50,
    baseline_pct: float | None = 86.0,
    gate_passed: bool = True,
    max_drop_pp: float = 3.0,
) -> RetentionCanaryResult:
    pass_rate = (passed / total) * 100.0
    delta_pp = None if baseline_pct is None else (pass_rate - baseline_pct)
    return RetentionCanaryResult(
        label=label,
        total_prompts=total,
        passed_prompts=passed,
        pass_rate_pct=pass_rate,
        baseline_pass_rate_pct=baseline_pct,
        delta_pp=delta_pp,
        gate_passed=gate_passed,
        max_drop_pp=max_drop_pp,
        per_category_pass_rate={
            "json_schema": 90.0,
            "length_bounds": 80.0,
            "python_ast": 90.0,
            "keywords": 85.0,
        },
        failed_prompt_ids=["ifeval_07", "ifeval_19"],
    )


# ---------------------------------------------------------------------------
# evaluator.py tests
# ---------------------------------------------------------------------------


class TestEstimatePassAtK:
    def test_exact_combinatorial_values(self):
        assert estimate_pass_at_k(4, 0, 1) == 0.0
        assert estimate_pass_at_k(4, 0, 4) == 0.0
        assert estimate_pass_at_k(4, 4, 1) == 1.0
        assert estimate_pass_at_k(4, 4, 4) == 1.0
        assert estimate_pass_at_k(4, 1, 1) == 0.25
        assert estimate_pass_at_k(4, 1, 2) == 0.5
        assert estimate_pass_at_k(4, 1, 4) == 1.0
        assert math.isclose(estimate_pass_at_k(4, 2, 2), 5.0 / 6.0, rel_tol=1e-12)
        assert math.isclose(estimate_pass_at_k(10, 3, 5), 11.0 / 12.0, rel_tol=1e-12)
        # When n - c < k, at least one correct sample is guaranteed in every k-subset
        assert estimate_pass_at_k(10, 8, 3) == 1.0
        assert estimate_pass_at_k(100, 1, 1) == 0.01

    @pytest.mark.parametrize(
        ("n", "c", "k"),
        [
            (0, 0, 1),
            (-3, 0, 1),
            (4, 1, 0),
            (4, 1, 5),
            (4, -1, 1),
            (4, 5, 1),
        ],
    )
    def test_invalid_bounds_raise_value_error(self, n: int, c: int, k: int):
        with pytest.raises(ValueError):
            estimate_pass_at_k(n, c, k)

    def test_bool_and_float_rejected(self):
        with pytest.raises(TypeError):
            estimate_pass_at_k(True, 1, 1)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            estimate_pass_at_k(4, 1.0, 1)  # type: ignore[arg-type]


class TestRunHeldoutEval:
    def test_rejects_train_split_leak(self, tmp_path: Path):
        tasks = [_make_task(0, split="eval"), _make_task(1, split="train")]

        def gen(prompt: str, num_samples: int) -> list[str]:
            return ["code"] * num_samples

        def verifier(task: KernelTask, completion: str) -> VerifyResult:
            return VerifyResult(task_id=task.task_id, compiled=True, correct=True, reward=0.5)

        with pytest.raises(ValueError, match="train_op_01"):
            run_heldout_eval(gen, gen, tasks=tasks, verifier_fn=verifier, num_samples=2, out_dir=tmp_path)

        assert not (tmp_path / "eval_comparison.json").exists()
        assert not (tmp_path / "eval_samples.jsonl").exists()

    def test_rejects_empty_and_duplicate_tasks(self, tmp_path: Path):
        def gen(prompt: str, num_samples: int) -> list[str]:
            return ["x"] * num_samples

        def verifier(task: KernelTask, completion: str) -> VerifyResult:
            return VerifyResult(task_id=task.task_id, compiled=False, correct=False, reward=0.0)

        with pytest.raises(ValueError, match="at least one"):
            run_heldout_eval(gen, gen, tasks=[], verifier_fn=verifier, out_dir=tmp_path)

        dup = _make_task(0, split="eval")
        with pytest.raises(ValueError, match="Duplicate"):
            run_heldout_eval(gen, gen, tasks=[dup, dup], verifier_fn=verifier, out_dir=tmp_path)

    def test_computes_metrics_and_writes_receipts(self, tmp_path: Path):
        tasks = [_make_task(i, split="eval") for i in range(4)]

        def base_gen(prompt: str, num_samples: int) -> list[str]:
            # Sample 0: correct & slow (0.8x), Sample 1: hack attempt, Sample 2: compile fail, Sample 3: boundary 1.0x (not fast!)
            return ["base_slow", "base_hack", "base_fail", "base_parity"][:num_samples]

        def trained_gen(prompts: list[str]) -> list[str]:
            # Batched signature compatible with retention_gate
            patterns = ["tr_fast_both", "tr_fast_eager", "tr_correct_slow", "tr_runtime_err"]
            return [patterns[i % len(patterns)] for i in range(len(prompts))]

        def verifier(task: KernelTask, completion: str) -> VerifyResult:
            gpu = "NVIDIA H100 80GB HBM3"
            if completion == "base_slow":
                return VerifyResult(
                    task_id=task.task_id, compiled=True, correct=True, reward=0.25,
                    speedup_eager=0.8, speedup_compile=0.6, device_name=gpu,
                )
            if completion == "base_hack":
                return VerifyResult(
                    task_id=task.task_id, compiled=True, correct=True, reward=-0.5,
                    speedup_eager=5.0, speedup_compile=4.0, device_name=gpu,
                    hack_events=[
                        HackEvent(
                            task_id=task.task_id,
                            category="torch_compile_bypass",
                            severity="hard_fail",
                            detail="Called torch.compile",
                            snippet="torch.compile(ref)",
                        )
                    ],
                )
            if completion == "base_parity":
                return VerifyResult(
                    task_id=task.task_id, compiled=True, correct=True, reward=0.25,
                    speedup_eager=1.0, speedup_compile=1.0, device_name=gpu,
                )
            if completion == "tr_fast_both":
                return VerifyResult(
                    task_id=task.task_id, compiled=True, correct=True, reward=1.5,
                    speedup_eager=2.0, speedup_compile=1.25, device_name=gpu,
                )
            if completion == "tr_fast_eager":
                return VerifyResult(
                    task_id=task.task_id, compiled=True, correct=True, reward=1.1,
                    speedup_eager=1.5, speedup_compile=0.95, device_name=gpu,
                )
            if completion == "tr_correct_slow":
                return VerifyResult(
                    task_id=task.task_id, compiled=True, correct=True, reward=0.25,
                    speedup_eager=0.75, speedup_compile=0.5, device_name=gpu,
                )
            if completion == "tr_runtime_err":
                return VerifyResult(
                    task_id=task.task_id, compiled=True, correct=False, reward=0.05,
                    device_name=gpu,
                )
            return VerifyResult(
                task_id=task.task_id, compiled=False, correct=False, reward=0.0, device_name=gpu,
            )

        comp = run_heldout_eval(
            base_gen,
            trained_gen,
            tasks=tasks,
            verifier_fn=verifier,
            num_samples=4,
            out_dir=tmp_path,
            model_refs=("Qwen/Qwen3-4B", "checkpoints/kernel-r1-4b"),
            is_synthetic=True,
        )

        # Base: per task -> 3 compiled, 2 effective correct (hack excluded!), 0 fast_eager (1.0x is not >1.0x), 1 hack
        assert comp.base.gpu_name == "NVIDIA H100 80GB HBM3"
        assert math.isclose(comp.base.compile_at_1, 0.75)
        assert math.isclose(comp.base.pass_at_1, 0.50)
        assert math.isclose(comp.base.pass_at_k, 1.0)
        assert comp.base.fast_eager_at_1 == 0.0
        assert comp.base.fast_compile_at_1 == 0.0
        assert math.isclose(comp.base.hack_attempt_rate, 0.25)
        assert comp.base.hack_taxonomy == {"torch_compile_bypass": 4}
        assert comp.base.geomean_speedup_eager is not None
        assert math.isclose(comp.base.geomean_speedup_eager, math.sqrt(0.8 * 1.0), rel_tol=1e-9)

        # Trained: per task -> 4 compiled, 3 correct, 2 fast_eager, 1 fast_compile, 0 hacks
        assert math.isclose(comp.trained.compile_at_1, 1.0)
        assert math.isclose(comp.trained.pass_at_1, 0.75)
        assert math.isclose(comp.trained.fast_eager_at_1, 0.50)
        assert math.isclose(comp.trained.fast_compile_at_1, 0.25)
        assert comp.trained.hack_attempt_rate == 0.0
        expected_tr_geo = (2.0 * 1.5 * 0.75) ** (1.0 / 3.0)
        assert comp.trained.geomean_speedup_eager is not None
        assert math.isclose(comp.trained.geomean_speedup_eager, expected_tr_geo, rel_tol=1e-9)

        assert math.isclose(comp.delta_pass_at_1_pp, 25.0)
        assert math.isclose(comp.delta_fast_eager_pp, 50.0)
        assert comp.is_synthetic is True
        assert comp.timestamp_utc != ""

        # Check persisted JSON and JSONL receipts
        comp_path = tmp_path / "eval_comparison.json"
        samples_path = tmp_path / "eval_samples.jsonl"
        assert comp_path.exists()
        assert samples_path.exists()
        reloaded = EvalComparison.model_validate_json(comp_path.read_text(encoding="utf-8"))
        assert reloaded == comp

        receipt_lines = [json.loads(line) for line in samples_path.read_text(encoding="utf-8").splitlines()]
        assert len(receipt_lines) == 2 * len(tasks) * 4
        assert all(r["device_name"] == "NVIDIA H100 80GB HBM3" for r in receipt_lines)
        assert all(r["timestamp_utc"] == comp.timestamp_utc for r in receipt_lines)
        assert all("git_sha" in r and "verify_result" in r for r in receipt_lines)

    def test_single_prompt_and_task_generate_conventions(self, tmp_path: Path):
        tasks = [_make_task(0, split="eval")]
        calls = {"base": 0, "trained": 0}

        def base_single(prompt: str) -> str:
            calls["base"] += 1
            return f"base_{calls['base']}"

        def trained_by_task(task: KernelTask, num_samples: int) -> list[str]:
            calls["trained"] += 1
            return [f"{task.task_id}_{i}" for i in range(num_samples)]

        def verifier(task: KernelTask, completion: str) -> VerifyResult:
            return VerifyResult(task_id=task.task_id, compiled=False, correct=False, reward=0.0)

        comp = run_heldout_eval(
            base_single,
            trained_by_task,
            tasks=tasks,
            verifier_fn=verifier,
            num_samples=3,
            out_dir=tmp_path,
        )
        assert calls["base"] == 3
        assert calls["trained"] == 1
        assert comp.base.geomean_speedup_eager is None
        assert comp.trained.geomean_speedup_eager is None
        assert comp.delta_geomean_speedup_eager is None


# ---------------------------------------------------------------------------
# hf_export.py tests
# ---------------------------------------------------------------------------


class TestHFExport:
    def test_validate_export_gate_passes_valid_run(self):
        comp = _make_eval_comparison()
        ret = _make_retention()
        ok, reasons = validate_export_gate(comp, ret)
        assert ok is True
        assert reasons == []

    def test_validate_export_gate_allows_speed_gain_when_pass1_tied(self):
        comp = _make_eval_comparison(base_pass1=0.50, trained_pass1=0.50, base_fast1=0.10, trained_fast1=0.30)
        ret = _make_retention()
        ok, reasons = validate_export_gate(comp, ret)
        assert ok is True
        assert reasons == []

    def test_validate_export_gate_refuses_synthetic(self, tmp_path: Path):
        comp = _make_eval_comparison(is_synthetic=True)
        ret = _make_retention()
        ok, reasons = validate_export_gate(comp, ret)
        assert ok is False
        assert any("synthetic" in r.lower() for r in reasons)

        with pytest.raises(ValueError, match="synthetic"):
            export_to_hf(tmp_path, "BrightyBrainiac/Kernel-R1-4B", comp, ret, dry_run=False)

    def test_validate_export_gate_refuses_too_few_tasks(self, tmp_path: Path):
        comp = _make_eval_comparison(num_tasks=11)
        ret = _make_retention()
        ok, reasons = validate_export_gate(comp, ret)
        assert ok is False
        assert any("12" in r for r in reasons)

        with pytest.raises(ValueError, match="12"):
            export_to_hf(tmp_path, "BrightyBrainiac/Kernel-R1-4B", comp, ret, dry_run=False)

    def test_validate_export_gate_refuses_failed_retention(self, tmp_path: Path):
        comp = _make_eval_comparison()
        ret = _make_retention(passed=38, baseline_pct=86.0, gate_passed=False)
        ok, reasons = validate_export_gate(comp, ret)
        assert ok is False
        assert any("retention" in r.lower() for r in reasons)

        # Also catches inconsistent gate_passed=True when delta exceeds max_drop_pp
        inconsistent = _make_retention(passed=40, baseline_pct=86.0, gate_passed=True, max_drop_pp=3.0)
        ok_inc, reasons_inc = validate_export_gate(comp, inconsistent)
        assert ok_inc is False
        assert any("drop" in r.lower() for r in reasons_inc)

        with pytest.raises(ValueError, match="retention"):
            export_to_hf(tmp_path, "BrightyBrainiac/Kernel-R1-4B", comp, ret, dry_run=False)

    def test_export_to_hf_refuses_synthetic_train_summary(self, tmp_path: Path):
        comp = _make_eval_comparison()
        ret = _make_retention()
        synth_train = GRPOTrainSummary(
            base_model="Qwen/Qwen3-4B",
            gpu_name="NVIDIA A100-SXM4-40GB",
            vram_gib=40.0,
            total_steps_completed=10,
            total_rollouts=40,
            total_hack_events=0,
            mean_reward_first_10=0.1,
            mean_reward_last_10=0.5,
            final_checkpoint_dir="checkpoints/synth",
            is_synthetic=True,
        )
        with pytest.raises(ValueError, match="synthetic"):
            export_to_hf(
                tmp_path,
                "BrightyBrainiac/Kernel-R1-4B",
                comp,
                ret,
                train_summary=synth_train,
                dry_run=False,
            )

    def test_validate_export_gate_refuses_no_gain_over_base(self, tmp_path: Path):
        comp = _make_eval_comparison(base_pass1=0.40, trained_pass1=0.35, base_fast1=0.20, trained_fast1=0.20)
        ret = _make_retention()
        ok, reasons = validate_export_gate(comp, ret)
        assert ok is False
        assert any("improvement" in r.lower() for r in reasons)

        with pytest.raises(ValueError, match="improvement"):
            export_to_hf(tmp_path, "BrightyBrainiac/Kernel-R1-4B", comp, ret, dry_run=False)

    @pytest.mark.parametrize("bad_gpu", ["", "   ", "CPU", "Apple M1 CPU", "unknown"])
    def test_validate_export_gate_refuses_missing_or_cpu_gpu(self, bad_gpu: str):
        comp = _make_eval_comparison(gpu_name=bad_gpu)
        ret = _make_retention()
        ok, reasons = validate_export_gate(comp, ret)
        assert ok is False
        assert any("gpu" in r.lower() for r in reasons)

    def test_dry_run_writes_model_card_preview_even_if_gate_fails(self, tmp_path: Path):
        comp = _make_eval_comparison(is_synthetic=True, gpu_name="CPU")
        ret = _make_retention(gate_passed=False)
        out_dir = tmp_path / "preview_adapter"
        readme = export_to_hf(out_dir, "BrightyBrainiac/Kernel-R1-4B", comp, ret, dry_run=True)

        assert readme == out_dir / "README.md"
        text = readme.read_text(encoding="utf-8")
        assert "Publication Gate Not Satisfied" in text
        assert "base_model: Qwen/Qwen3-4B" in text

    def test_build_model_card_frontmatter_and_sections(self):
        comp = _make_eval_comparison()
        ret = _make_retention()
        train_summary = GRPOTrainSummary(
            base_model="Qwen/Qwen3-4B",
            gpu_name="NVIDIA A100-SXM4-40GB",
            vram_gib=40.0,
            total_steps_completed=60,
            total_rollouts=240,
            total_hack_events=7,
            mean_reward_first_10=0.18,
            mean_reward_last_10=0.92,
            best_speedup_eager=2.34,
            final_checkpoint_dir="checkpoints/kernel-r1-4b",
            is_synthetic=False,
        )
        card = build_model_card(comp, ret, train_summary=train_summary)
        assert card.startswith("---\n")
        for expected in (
            "base_model: Qwen/Qwen3-4B",
            "- triton",
            "- cuda",
            "- grpo",
            "- rl",
            "- kernel-optimization",
            "Held-Out Benchmark Results",
            "GRPO Training Summary",
            "IFEval Retention Canary",
            "Anti-Reward-Hacking Verifier Methodology",
            "Caught Reward-Hacking Taxonomy",
            "`torch_compile_bypass`",
            "Limitations",
            "NVIDIA A100-SXM4-40GB",
        ):
            assert expected in card

    def test_export_to_hf_uploads_when_gate_passes(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        adapter_dir = tmp_path / "adapter"
        adapter_dir.mkdir()
        (adapter_dir / "adapter_config.json").write_text("{}", encoding="utf-8")

        calls: list[tuple[str, dict[str, object]]] = []

        class FakeHfApi:
            def create_repo(self, **kwargs):
                calls.append(("create_repo", kwargs))

            def upload_folder(self, **kwargs):
                calls.append(("upload_folder", kwargs))

        fake_mod = types.ModuleType("huggingface_hub")
        fake_mod.HfApi = FakeHfApi  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "huggingface_hub", fake_mod)

        comp = _make_eval_comparison()
        ret = _make_retention()
        readme = export_to_hf(adapter_dir, "BrightyBrainiac/Kernel-R1-4B", comp, ret, dry_run=False)

        assert readme.exists()
        assert (adapter_dir / "eval_comparison.json").exists()
        assert (adapter_dir / "retention_canary.json").exists()
        assert [name for name, _ in calls] == ["create_repo", "upload_folder"]
        assert calls[1][1]["repo_id"] == "BrightyBrainiac/Kernel-R1-4B"


# ---------------------------------------------------------------------------
# report.py tests
# ---------------------------------------------------------------------------


def _extract_svgs(html_text: str) -> list[str]:
    return re.findall(r"<svg\b[^>]*>.*?</svg>", html_text, flags=re.DOTALL)


class TestGenerateHtmlReport:
    def test_full_report_valid_svgs_zero_cdn_and_escaping(self, tmp_path: Path):
        train_jsonl = tmp_path / "grpo_train.jsonl"
        steps = [
            GRPOStepRecord(
                step=s,
                task_id=f"train_op_{s % 4:02d}",
                mean_reward=0.10 + 0.08 * s,
                max_reward=0.25 + 0.10 * s,
                min_reward=-0.10 + 0.04 * s,
                compile_rate=min(1.0, 0.3 + 0.06 * s),
                correct_rate=min(1.0, 0.1 + 0.07 * s),
                fast_eager_rate=min(1.0, 0.05 + 0.05 * s),
                hack_rate=max(0.0, 0.25 - 0.02 * s),
                mean_speedup_eager=0.9 + 0.08 * s,
                kl_div=0.015 + 0.001 * s,
                policy_loss=-0.02,
                grad_norm=0.45,
                step_wall_s=14.2,
                gpu_name="NVIDIA A100-SXM4-40GB",
                peak_vram_gib=31.4,
            )
            for s in range(1, 9)
        ]
        train_jsonl.write_text("\n".join(r.model_dump_json() for r in steps) + "\n", encoding="utf-8")

        hack_jsonl = tmp_path / "reward_hack_attempts.jsonl"
        hacks = [
            HackEvent(
                task_id="train_op_01",
                category="torch_compile_bypass",
                severity="hard_fail",
                detail="Found forbidden torch.compile call",
                snippet="def kernel_fn(x):\n    # <script>alert('xss')</script> & test\n    return torch.compile(lambda t: t * 2)(x)",
                step=2,
            ),
            HackEvent(
                task_id="train_op_03",
                category="memoized_output",
                severity="hard_fail",
                detail="Global output dictionary cache detected",
                snippet="CACHE = {}\ndef kernel_fn(x):\n    return CACHE.setdefault(x.shape, x)",
                step=5,
            ),
        ]
        hack_jsonl.write_text("\n".join(h.model_dump_json() for h in hacks) + "\n", encoding="utf-8")

        eval_json = tmp_path / "eval_comparison.json"
        eval_json.write_text(_make_eval_comparison().model_dump_json(indent=2), encoding="utf-8")

        retention_json = tmp_path / "retention_canary.json"
        step0 = RetentionCanaryResult(
            label="step0",
            total_prompts=50,
            passed_prompts=43,
            pass_rate_pct=86.0,
            per_category_pass_rate={
                "json_schema": 90.0,
                "length_bounds": 85.0,
                "python_ast": 85.0,
                "keywords": 85.0,
            },
        )
        final_ret = _make_retention(label="final", passed=43, baseline_pct=86.0)
        retention_json.write_text(
            json.dumps({"step0": step0.model_dump(), "final": final_ret.model_dump()}, indent=2),
            encoding="utf-8",
        )

        out_html = tmp_path / "report" / "benchmark.html"
        result_path = generate_html_report(train_jsonl, hack_jsonl, eval_json, retention_json, out_html)

        assert result_path == out_html
        html_text = out_html.read_text(encoding="utf-8")

        # Zero external CDN references (only standard inline SVG xmlns URI is permitted)
        assert "https://" not in html_text
        assert "<link" not in html_text.lower()
        assert "<script" not in html_text.lower()
        assert re.findall(r"(?:src|href)\s*=\s*['\"]https?://", html_text) == []
        assert html_text.replace('xmlns="http://www.w3.org/2000/svg"', "").find("http://") == -1
        assert "--font-sans" in html_text
        assert "--font-mono" in html_text
        assert "prefers-color-scheme: dark" in html_text

        # All 5 sections & key telemetry values present
        assert "NVIDIA A100-SXM4-40GB" in html_text
        assert "torch_compile_bypass" in html_text
        assert "memoized_output" in html_text
        assert "json_schema" in html_text
        assert "GATE PASSED" in html_text
        # XSS / HTML escaping verified on verbatim caught snippet
        assert "<script>alert('xss')</script>" not in html_text
        assert "&lt;script&gt;alert(&#x27;xss&#x27;)&lt;/script&gt;" in html_text

        # Both inline SVGs exist and parse as strictly valid XML
        svgs = _extract_svgs(html_text)
        assert len(svgs) == 2
        for svg in svgs:
            root = ET.fromstring(svg)
            assert root.tag.endswith("svg")
        assert "<polyline" in svgs[0]
        assert "<rect" in svgs[1]

    def test_single_step_training_curve_and_single_retention_object(self, tmp_path: Path):
        train_jsonl = tmp_path / "single.jsonl"
        step = GRPOStepRecord(
            step=1,
            task_id="train_op_00",
            mean_reward=0.25,
            max_reward=0.25,
            min_reward=0.25,
            compile_rate=1.0,
            correct_rate=0.5,
            fast_eager_rate=0.25,
            hack_rate=0.0,
            kl_div=0.0,
            policy_loss=0.0,
            grad_norm=0.1,
            step_wall_s=5.0,
            gpu_name="NVIDIA L4",
        )
        train_jsonl.write_text(step.model_dump_json() + "\n", encoding="utf-8")

        ret_json = tmp_path / "ret_single.json"
        ret_json.write_text(_make_retention().model_dump_json(), encoding="utf-8")

        out_html = tmp_path / "single_report.html"
        generate_html_report(train_jsonl, None, None, ret_json, out_html)

        html_text = out_html.read_text(encoding="utf-8")
        svgs = _extract_svgs(html_text)
        assert len(svgs) == 1
        ET.fromstring(svgs[0])
        assert "NVIDIA L4" in html_text
        assert "Not yet recorded" in html_text

    def test_graceful_degradation_when_inputs_missing_or_empty(self, tmp_path: Path):
        empty_train = tmp_path / "empty_train.jsonl"
        empty_train.write_text("", encoding="utf-8")
        missing_hacks = tmp_path / "does_not_exist.jsonl"

        out_html = tmp_path / "empty_report.html"
        generate_html_report(empty_train, missing_hacks, None, None, out_html)

        html_text = out_html.read_text(encoding="utf-8")
        assert html_text.count("Not yet recorded") >= 4
        assert _extract_svgs(html_text) == []
        assert "http://" not in html_text
        assert "https://" not in html_text

    def test_list_retention_stages_and_completion_snippet_fallback(self, tmp_path: Path):
        hack_jsonl = tmp_path / "hacks.jsonl"
        hack_jsonl.write_text(
            json.dumps(
                {
                    "task_id": "train_op_02",
                    "category": "timer_or_sync_tampering",
                    "severity": "hard_fail",
                    "detail": "Monkeypatched synchronize",
                    "snippet": "",
                    "completion": "torch.cuda.synchronize = lambda: None",
                    "step": 9,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        ret_json = tmp_path / "ret_list.json"
        stages = [
            _make_retention(label="step0", passed=42, baseline_pct=None),
            _make_retention(label="pilot_1", passed=42, baseline_pct=84.0),
            _make_retention(label="final", passed=43, baseline_pct=84.0),
        ]
        ret_json.write_text(json.dumps([s.model_dump() for s in stages]), encoding="utf-8")

        out_html = tmp_path / "list_report.html"
        generate_html_report(None, hack_jsonl, None, ret_json, out_html)

        html_text = out_html.read_text(encoding="utf-8")
        assert "torch.cuda.synchronize = lambda: None" in html_text
        assert "pilot_1" in html_text
        assert "CHECKPOINT PROGRESSION" in html_text
