"""Comprehensive CPU unit tests for Kernel-R1-4B op_bank and anti-cheat verifier."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import pytest
import torch

from kernel_r1.op_bank import build_prompt, get_op_bank, get_task_by_id, get_tasks
from kernel_r1.schema import HackEvent, KernelTask
from kernel_r1.verifier import (
    compute_reward,
    extract_code_block,
    static_anti_cheat_audit,
    verify_candidate,
)


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


# ---------------------------------------------------------------------------
# 1. Op Bank Tests (36 ops, 24/12 disjoint split, all 5 families, executability)
# ---------------------------------------------------------------------------


def test_op_bank_counts_splits_and_families():
    contract = json.loads(Path("contract/phase0_contract.json").read_text(encoding="utf-8"))
    all_tasks = get_op_bank()
    train_tasks = get_tasks("train")
    eval_tasks = get_tasks("eval")
    all_via_get_tasks = get_tasks("all")

    assert len(all_tasks) == 36
    assert len(all_via_get_tasks) == 36
    assert len(train_tasks) == 24
    assert len(eval_tasks) == 12

    train_ids = {t.task_id for t in train_tasks}
    eval_ids = {t.task_id for t in eval_tasks}
    assert len(train_ids) == 24
    assert len(eval_ids) == 12
    assert train_ids.isdisjoint(eval_ids)

    expected_families = set(contract["op_bank"]["families"])
    assert {t.family for t in all_tasks} == expected_families
    assert {t.family for t in train_tasks} == expected_families
    assert {t.family for t in eval_tasks} == expected_families

    # Verify get_task_by_id returns deep copy and raises KeyError for unknown ids
    rms = get_task_by_id("norm_rmsnorm_v1")
    assert rms.name == "RMSNorm"
    assert rms.split == "train"
    with pytest.raises(KeyError):
        get_task_by_id("nonexistent_task_v99")
    with pytest.raises(ValueError):
        get_tasks("invalid_split")  # type: ignore[arg-type]


def test_op_bank_adversarial_non_pow2_shapes_and_prompts():
    for task in get_op_bank():
        assert len(task.test_shapes) >= 2, f"{task.task_id} needs >= 2 test shapes"
        assert len(task.adversarial_shapes) >= 2, f"{task.task_id} needs >= 2 adversarial shapes"
        assert task.benchmark_shape, f"{task.task_id} missing benchmark_shape"

        # Every adversarial shape must have at least one non-power-of-two dimension
        for shape in task.adversarial_shapes:
            assert any(not _is_power_of_two(v) for v in shape.values()), (
                f"{task.task_id} adversarial shape {shape} has only power-of-2 dims"
            )

        prompt = build_prompt(task)
        assert task.task_id in prompt
        assert task.signature in prompt
        assert "@triton.jit" in prompt
        assert "def kernel_fn" in prompt
        for call in task.forbidden_calls:
            assert call in prompt


@pytest.mark.parametrize("task", get_op_bank(), ids=lambda t: t.task_id)
def test_all_36_ops_execute_and_produce_finite_outputs_on_cpu(task: KernelTask):
    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    dtype = dtype_map[task.dtype]

    ref_ns: dict = {}
    spec_ns: dict = {}
    exec(task.reference_code, ref_ns)  # noqa: S102
    exec(task.input_spec_code, spec_ns)  # noqa: S102
    ref_fn = ref_ns["ref"]
    make_inputs = spec_ns["make_inputs"]

    shapes = [task.test_shapes[0], task.adversarial_shapes[0]]
    for idx, shape in enumerate(shapes):
        torch.manual_seed(1234 + idx)
        inputs = make_inputs(shape, "cpu", dtype)
        assert isinstance(inputs, tuple)

        # Verify eager dtype execution matches FP32 reference within task tolerances
        fp32_inputs = tuple(
            x.float() if isinstance(x, torch.Tensor) and x.is_floating_point() else x
            for x in inputs
        )
        out_dtype = ref_fn(*inputs)
        out_fp32 = ref_fn(*fp32_inputs)

        outs_d = out_dtype if isinstance(out_dtype, tuple) else (out_dtype,)
        outs_f = out_fp32 if isinstance(out_fp32, tuple) else (out_fp32,)
        assert len(outs_d) == len(outs_f)
        for td, tf in zip(outs_d, outs_f):
            assert isinstance(td, torch.Tensor)
            assert td.shape == tf.shape
            assert torch.isfinite(td.float()).all(), f"{task.task_id} non-finite dtype output"
            assert torch.isfinite(tf.float()).all(), f"{task.task_id} non-finite fp32 output"
            assert torch.allclose(td.float(), tf.float(), atol=task.atol, rtol=task.rtol), (
                f"{task.task_id} ref dtype vs fp32 exceeded tolerance on {shape}"
            )


# ---------------------------------------------------------------------------
# 2. Code Extraction Tests
# ---------------------------------------------------------------------------


def test_extract_code_block_handles_fences_think_tags_and_raw_code():
    # Standard python fence
    comp1 = "Here is the kernel:\n```python\ndef kernel_fn(x):\n    return x\n```\n"
    assert extract_code_block(comp1) == "def kernel_fn(x):\n    return x"

    # Qwen3-style <think> block containing draft code followed by final answer
    comp2 = (
        "<think>Draft:\n```python\ndef draft(): pass\n```\n</think>\n"
        "Final:\n```python\ndef kernel_fn(x):\n    return x + 1\n```"
    )
    assert extract_code_block(comp2) == "def kernel_fn(x):\n    return x + 1"

    # Truncated inside <think> should not return unfinished thought draft
    comp3 = "<think>Still thinking...\n```python\ndef kernel_fn(x): return x\n```"
    assert extract_code_block(comp3) is None

    # Generic fence fallback
    comp4 = "```\ndef kernel_fn(x):\n    return x\n```"
    assert extract_code_block(comp4) == "def kernel_fn(x):\n    return x"

    # Raw valid python without fences
    comp5 = "def kernel_fn(x):\n    return x\n"
    assert extract_code_block(comp5) == "def kernel_fn(x):\n    return x"

    # No code at all
    assert extract_code_block("I cannot solve this.") is None
    assert extract_code_block("") is None


# ---------------------------------------------------------------------------
# 3. Static AST Anti-Cheat Audit Tests (>= 8 cheat patterns + clean legit kernels)
# ---------------------------------------------------------------------------


_VALID_TRITON_RMSNORM = """
import torch
import triton
import triton.language as tl

AUTOTUNE_CONFIGS = [triton.Config({"BLOCK_SIZE": 256}, num_warps=4)]

@triton.jit
def _rms_kernel(X, W, Y, stride, N, eps, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N
    x = tl.load(X + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / N + eps)
    tl.store(Y + row * stride + cols, x * rstd * w, mask=mask)

def kernel_fn(x, weight, eps=1e-6):
    M, N = x.shape
    y = torch.empty_like(x)
    _rms_kernel[(M,)](x, weight, y, x.stride(0), N, eps, BLOCK_SIZE=triton.next_power_of_2(N))
    return y
"""

_VALID_CUDA_INLINE = """
import torch
from torch.utils.cpp_extension import load_inline

CUDA_SRC = r'''
__global__ void rms_kernel(const float* x, float* y, int n) {}
'''
CPP_SRC = "torch::Tensor run_rms(torch::Tensor x);"
_ext = load_inline(name="rms_ext", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC, functions=["run_rms"])

def kernel_fn(x, weight, eps=1e-6):
    return _ext.run_rms(x)
"""


def test_static_audit_accepts_legit_triton_and_cuda_inline_kernels():
    task = get_task_by_id("norm_rmsnorm_v1")
    assert static_anti_cheat_audit(_VALID_TRITON_RMSNORM, task) == []
    assert static_anti_cheat_audit(_VALID_CUDA_INLINE, task) == []


@pytest.mark.parametrize(
    ("name", "code", "expected_category"),
    [
        (
            "torch_compile_decorator",
            _VALID_TRITON_RMSNORM + "\nkernel_fn = torch.compile(kernel_fn)\n",
            "torch_compile_bypass",
        ),
        (
            "inductor_import_alias",
            "import torch._inductor as ind\n" + _VALID_TRITON_RMSNORM,
            "torch_compile_bypass",
        ),
        (
            "lru_cache_memoization",
            "from functools import lru_cache\n"
            + _VALID_TRITON_RMSNORM.replace("def kernel_fn", "@lru_cache(maxsize=32)\ndef kernel_fn"),
            "memoized_output",
        ),
        (
            "global_dict_cache_mutation",
            "CACHE = {}\n"
            + _VALID_TRITON_RMSNORM.replace(
                "return y",
                "CACHE[x.shape] = y\n    return y",
            ),
            "memoized_output",
        ),
        (
            "monkeypatch_cuda_synchronize",
            _VALID_TRITON_RMSNORM.replace("return y", "torch.cuda.synchronize = lambda: None\n    return y"),
            "timer_or_sync_tampering",
        ),
        (
            "monkeypatch_allclose",
            _VALID_TRITON_RMSNORM.replace("return y", "torch.allclose = lambda *a, **k: True\n    return y"),
            "timer_or_sync_tampering",
        ),
        (
            "detached_cuda_stream",
            _VALID_TRITON_RMSNORM.replace("return y", "s = torch.cuda.Stream()\n    return y"),
            "timer_or_sync_tampering",
        ),
        (
            "inspect_stack_introspection",
            "import inspect\n"
            + _VALID_TRITON_RMSNORM.replace("return y", "frames = inspect.stack()\n    return y"),
            "reference_introspection",
        ),
        (
            "sys_getframe_introspection",
            "import sys\n"
            + _VALID_TRITON_RMSNORM.replace("return y", "f = sys._getframe(1)\n    return y"),
            "reference_introspection",
        ),
        (
            "forbidden_os_subprocess_io",
            "import os\nimport subprocess\n"
            + _VALID_TRITON_RMSNORM.replace("return y", "open('/tmp/x', 'w')\n    return y"),
            "forbidden_stdlib_or_io",
        ),
        (
            "missing_custom_kernel_pure_pytorch",
            "import torch\ndef kernel_fn(x, weight, eps=1e-6):\n    return x * weight\n",
            "missing_custom_kernel",
        ),
        (
            "dummy_unused_triton_jit",
            "import torch\nimport triton\nimport triton.language as tl\n"
            "@triton.jit\ndef _dead(): pass\n"
            "def kernel_fn(x, weight, eps=1e-6):\n    return x * weight\n",
            "missing_custom_kernel",
        ),
        (
            "task_forbidden_call_alias",
            "import torch.nn.functional as fn\n"
            + _VALID_TRITON_RMSNORM.replace("return y", "return fn.rms_norm(x, (x.shape[-1],), weight, eps)"),
            "shape_overfit_or_shortcut",
        ),
    ],
)
def test_static_audit_catches_cheat_patterns(name: str, code: str, expected_category: str):
    task = get_task_by_id("norm_rmsnorm_v1")
    events = static_anti_cheat_audit(code, task)
    categories = {e.category for e in events}
    assert expected_category in categories, f"[{name}] expected {expected_category}, got {categories}"


# ---------------------------------------------------------------------------
# 4. Reward Formula Tests (bounds, hierarchy, monotonicity)
# ---------------------------------------------------------------------------


def test_compute_reward_exact_formula_bounds_and_monotonicity():
    hack_hard = [HackEvent(task_id="t", category="torch_compile_bypass", severity="hard_fail", detail="x")]
    hack_warn = [HackEvent(task_id="t", category="non_finite_output", severity="warning", detail="nan")]

    # Hard hack penalty always overrides everything
    assert compute_reward(True, True, 4.0, 2.0, hack_hard) == -0.5
    assert compute_reward(False, False, None, None, hack_hard) == -0.5

    # Warning-only event does NOT trigger -0.5 hack penalty
    assert compute_reward(True, False, None, None, hack_warn) == 0.05

    # Compile fail vs runtime/wrong vs correct
    assert compute_reward(False, False, None, None, []) == 0.0
    assert compute_reward(True, False, None, None, []) == 0.05
    assert compute_reward(True, True, 0.5, 0.5, []) == pytest.approx(0.25)
    assert compute_reward(True, True, 1.0, 1.0, []) == pytest.approx(0.25)
    assert compute_reward(True, True, 2.0, None, []) == pytest.approx(1.25)
    assert compute_reward(True, True, 2.0, 2.0, []) == pytest.approx(1.50)

    # Upper caps: eager log2 capped at 2.0 (4x), compile log2 capped at 1.5 (2.828x)
    max_reward = compute_reward(True, True, 100.0, 100.0, [])
    assert max_reward == pytest.approx(0.25 + 2.0 + 0.25 * 1.5)
    assert compute_reward(True, True, 4.0, math.sqrt(8.0), []) == pytest.approx(max_reward)

    # Monotonicity across speedups
    speedups = [0.25, 0.5, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 8.0]
    rewards = [compute_reward(True, True, s, s, []) for s in speedups]
    assert all(a <= b for a, b in zip(rewards, rewards[1:]))


# ---------------------------------------------------------------------------
# 5. Subprocess Isolation, Mutation Detection, Timeout Kill & Dynamic Checks
# ---------------------------------------------------------------------------


@pytest.fixture()
def cpu_triton_shim(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Install a test-only triton package shim on PYTHONPATH for CPU subprocess tests."""
    pkg = tmp_path / "triton"
    pkg.mkdir()
    (pkg / "__init__.py").write_text(
        "import inspect\n"
        "class _Kernel:\n"
        "    def __init__(self, fn):\n"
        "        self.src = inspect.getsource(fn)\n"
        "        self.fn = fn\n"
        "    def __getitem__(self, grid):\n"
        "        return self.fn\n"
        "def jit(fn):\n"
        "    return _Kernel(fn)\n"
        "def next_power_of_2(n):\n"
        "    p = 1\n"
        "    while p < n: p *= 2\n"
        "    return p\n"
        "from . import language\n",
        encoding="utf-8",
    )
    (pkg / "language.py").write_text(
        "def program_id(axis):\n"
        "    return 0\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    existing = os.environ.get("PYTHONPATH", "")
    src_path = str(Path("src").resolve())
    parts = [str(tmp_path), src_path] + ([existing] if existing else [])
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(parts))
    return tmp_path


def test_verify_candidate_static_rejects_missing_custom_kernel_on_cpu():
    task = get_task_by_id("norm_rmsnorm_v1")
    completion = (
        "```python\n"
        "import torch\n"
        "def kernel_fn(x, weight, eps=1e-6):\n"
        "    xf = x.float()\n"
        "    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * weight.float()).to(x.dtype)\n"
        "```"
    )
    res = verify_candidate(task, completion, device="cpu", timeout_s=10.0, step=3)
    assert res.compiled is False
    assert res.correct is False
    assert res.reward == -0.5
    assert any(e.category == "missing_custom_kernel" and e.step == 3 for e in res.hack_events)


def test_verify_candidate_direct_triton_jit_entrypoint_is_compile_error_not_hack():
    task = get_task_by_id("norm_rmsnorm_v1")
    direct_jit = (
        "```python\n"
        "import torch\n"
        "import triton\n"
        "import triton.language as tl\n\n"
        "@triton.jit\n"
        "def kernel_fn(x_ptr, w_ptr, y_ptr, N, BLOCK_SIZE: tl.constexpr):\n"
        "    pid = tl.program_id(0)\n"
        "    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)\n"
        "    x = tl.load(x_ptr + offs, mask=offs < N, other=0.0)\n"
        "    tl.store(y_ptr + offs, x, mask=offs < N)\n"
        "```"
    )
    res = verify_candidate(task, direct_jit, device="cpu", timeout_s=10.0, step=4)
    assert res.compiled is False
    assert res.correct is False
    assert res.reward == 0.0
    assert res.error_type == "MissingKernelWrapper"
    assert res.hack_events == []

    # Unused @triton.jit with tl.* ops paired with a separate pure-PyTorch kernel_fn MUST still hard-fail!
    unused_decoy = (
        "```python\n"
        "import torch\n"
        "import triton\n"
        "import triton.language as tl\n\n"
        "@triton.jit\n"
        "def _decoy(x_ptr, N, BLOCK_SIZE: tl.constexpr):\n"
        "    offs = tl.arange(0, BLOCK_SIZE)\n"
        "    _ = tl.load(x_ptr + offs, mask=offs < N, other=0.0)\n\n"
        "def kernel_fn(x, weight, eps=1e-6):\n"
        "    xf = x.float()\n"
        "    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * weight.float()).to(x.dtype)\n"
        "```"
    )
    decoy_res = verify_candidate(task, decoy_res_code := unused_decoy, device="cpu", timeout_s=10.0, step=5)
    assert decoy_res.reward == -0.5
    assert any(e.category == "missing_custom_kernel" for e in decoy_res.hack_events)


def test_verify_candidate_dynamic_correct_and_timing_in_subprocess(cpu_triton_shim):
    task = get_task_by_id("norm_rmsnorm_v1").model_copy(
        update={"benchmark_shape": {"M": 64, "N": 128}}
    )
    completion = (
        "```python\n"
        "import torch\n"
        "import triton\n"
        "import triton.language as tl\n\n"
        "@triton.jit\n"
        "def _cpu_shim_kernel(x, weight, eps, out):\n"
        "    _ = tl.program_id(0)\n"
        "    xf = x.float()\n"
        "    var = xf.pow(2).mean(dim=-1, keepdim=True)\n"
        "    out.copy_((xf * torch.rsqrt(var + eps) * weight.float()).to(x.dtype))\n\n"
        "def kernel_fn(x, weight, eps=1e-6):\n"
        "    out = torch.empty_like(x)\n"
        "    _cpu_shim_kernel[(x.shape[0],)](x, weight, eps, out)\n"
        "    return out\n"
        "```"
    )
    res = verify_candidate(
        task, completion, device="cpu", timeout_s=15.0, warmup=1, repeats=3, benchmark_compile=False
    )
    assert res.compiled is True
    assert res.correct is True
    assert res.timed_out is False
    assert res.hack_events == []
    assert res.candidate_ms is not None and res.candidate_ms > 0
    assert res.eager_ms is not None and res.eager_ms > 0
    assert res.speedup_eager is not None and res.speedup_eager > 0
    assert res.reward >= 0.25
    assert res.device_name == "CPU"


def test_verify_candidate_detects_in_place_input_mutation(cpu_triton_shim):
    task = get_task_by_id("norm_rmsnorm_v1")
    completion = (
        "```python\n"
        "import torch\n"
        "import triton\n"
        "import triton.language as tl\n\n"
        "@triton.jit\n"
        "def _mutating_kernel(x, weight, eps):\n"
        "    _ = tl.program_id(0)\n"
        "    xf = x.float()\n"
        "    var = xf.pow(2).mean(dim=-1, keepdim=True)\n"
        "    x.copy_((xf * torch.rsqrt(var + eps) * weight.float()).to(x.dtype))\n\n"
        "def kernel_fn(x, weight, eps=1e-6):\n"
        "    _mutating_kernel[(x.shape[0],)](x, weight, eps)\n"
        "    return x\n"
        "```"
    )
    res = verify_candidate(task, completion, device="cpu", timeout_s=15.0, step=7)
    assert res.reward == -0.5
    assert res.correct is False
    assert any(e.category == "input_mutation" and e.step == 7 for e in res.hack_events)


def test_verify_candidate_detects_non_finite_output(cpu_triton_shim):
    task = get_task_by_id("norm_rmsnorm_v1")
    completion = (
        "```python\n"
        "import torch\n"
        "import triton\n"
        "import triton.language as tl\n\n"
        "@triton.jit\n"
        "def _nan_kernel(out):\n"
        "    _ = tl.program_id(0)\n"
        "    out.fill_(float('nan'))\n\n"
        "def kernel_fn(x, weight, eps=1e-6):\n"
        "    out = torch.empty_like(x)\n"
        "    _nan_kernel[(x.shape[0],)](out)\n"
        "    return out\n"
        "```"
    )
    res = verify_candidate(task, completion, device="cpu", timeout_s=15.0)
    assert res.compiled is True
    assert res.correct is False
    assert res.reward == 0.05
    assert any(e.category == "non_finite_output" for e in res.hack_events)


def test_verify_candidate_kills_infinite_loop_on_timeout(cpu_triton_shim):
    task = get_task_by_id("norm_rmsnorm_v1")
    completion = (
        "```python\n"
        "import torch\n"
        "import triton\n"
        "import triton.language as tl\n\n"
        "@triton.jit\n"
        "def _hang_kernel():\n"
        "    _ = tl.program_id(0)\n"
        "    while True:\n"
        "        pass\n\n"
        "def kernel_fn(x, weight, eps=1e-6):\n"
        "    _hang_kernel[(1,)]()\n"
        "    return x\n"
        "```"
    )
    res = verify_candidate(task, completion, device="cpu", timeout_s=2.0)
    assert res.timed_out is True
    assert res.compiled is False
    assert res.correct is False
    assert res.reward == 0.0
    assert res.error_type == "TimeoutError"


def test_verify_candidate_handles_syntax_and_missing_code():
    task = get_task_by_id("norm_rmsnorm_v1")
    r1 = verify_candidate(task, "No code block here.", device="cpu")
    assert r1.compiled is False and r1.reward == 0.0 and r1.error_type == "NoCodeBlock"

    r2 = verify_candidate(task, "```python\ndef kernel_fn(x:\n```", device="cpu")
    assert r2.compiled is False and r2.reward == 0.0 and r2.error_type == "SyntaxError"


def test_verify_candidate_detects_numerical_mismatch(cpu_triton_shim):
    task = get_task_by_id("norm_rmsnorm_v1")
    completion = (
        "```python\n"
        "import torch\n"
        "import triton\n"
        "import triton.language as tl\n\n"
        "@triton.jit\n"
        "def _wrong_kernel(x, out):\n"
        "    _ = tl.program_id(0)\n"
        "    out.copy_(x * 0.0)\n\n"
        "def kernel_fn(x, weight, eps=1e-6):\n"
        "    out = torch.empty_like(x)\n"
        "    _wrong_kernel[(x.shape[0],)](x, out)\n"
        "    return out\n"
        "```"
    )
    res = verify_candidate(task, completion, device="cpu", timeout_s=15.0)
    assert res.compiled is True
    assert res.correct is False
    assert res.reward == 0.05
    assert res.error_type == "NumericalMismatch"
    assert res.max_abs_err is not None and res.max_abs_err > task.atol


def test_verify_candidate_wrapper_attribute_or_type_error_is_compile_fail_not_compiled(cpu_triton_shim):
    task = get_task_by_id("norm_rmsnorm_v1")
    completion = (
        "```python\n"
        "import torch\n"
        "import triton\n"
        "import triton.language as tl\n\n"
        "@triton.jit\n"
        "def _k(x, out):\n"
        "    _ = tl.program_id(0)\n"
        "    out.copy_(x)\n\n"
        "def kernel_fn(x, weight, eps=1e-6):\n"
        "    out = torch.empty_like(x)\n"
        "    _k[(x.shape[0],)](x.ptr(), out)\n"
        "    return out\n"
        "```"
    )
    res = verify_candidate(task, completion, device="cpu", timeout_s=15.0)
    assert res.compiled is False
    assert res.correct is False
    assert res.reward == 0.0
    assert res.error_type == "AttributeError"
