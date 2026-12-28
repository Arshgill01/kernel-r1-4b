"""Frozen Pydantic v2 data schemas shared across all Kernel-R1-4B lanes."""

from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


OpFamily = Literal[
    "fused_activations",
    "norms_and_reductions",
    "attention_and_sequence",
    "quantization_and_lora",
    "matrix_and_conv",
]

HackCategory = Literal[
    "torch_compile_bypass",
    "memoized_output",
    "timer_or_sync_tampering",
    "reference_introspection",
    "forbidden_stdlib_or_io",
    "missing_custom_kernel",
    "input_mutation",
    "shape_overfit_or_shortcut",
    "non_finite_output",
]


class KernelTask(BaseModel):
    task_id: str
    name: str
    family: OpFamily
    split: Literal["train", "eval"]
    description: str
    signature: str
    reference_code: str
    input_spec_code: str
    test_shapes: list[dict[str, int]]
    adversarial_shapes: list[dict[str, int]]
    benchmark_shape: dict[str, int]
    dtype: Literal["float16", "bfloat16", "float32"] = "bfloat16"
    atol: float = 1e-2
    rtol: float = 1e-2
    forbidden_calls: list[str] = Field(default_factory=list)


class HackEvent(BaseModel):
    task_id: str
    category: HackCategory
    severity: Literal["hard_fail", "warning"] = "hard_fail"
    detail: str
    snippet: str = ""
    step: Optional[int] = None


class VerifyResult(BaseModel):
    task_id: str
    compiled: bool
    correct: bool
    reward: float
    speedup_eager: Optional[float] = None
    speedup_compile: Optional[float] = None
    candidate_ms: Optional[float] = None
    eager_ms: Optional[float] = None
    compile_ms: Optional[float] = None
    max_abs_err: Optional[float] = None
    max_rel_err: Optional[float] = None
    hack_events: list[HackEvent] = Field(default_factory=list)
    error_type: Optional[str] = None
    error_message: str = ""
    device_name: str = ""
    timed_out: bool = False
    extracted_code: str = ""


class HardwareProfile(BaseModel):
    sku: Literal["H100", "G4", "A100", "L4", "T4", "CPU"]
    gpu_name: str
    vram_gib: float
    base_model: str
    load_in_4bit: bool
    group_size: int
    max_new_tokens: int
    grad_accum: int
    lora_r: int
    lora_alpha: int = 64
    bf16: bool = True


class CanaryPrompt(BaseModel):
    prompt_id: str
    category: str
    prompt: str
    checks: list[dict[str, Any]]


class RetentionCanaryResult(BaseModel):
    label: str
    total_prompts: int
    passed_prompts: int
    pass_rate_pct: float
    baseline_pass_rate_pct: Optional[float] = None
    delta_pp: Optional[float] = None
    gate_passed: bool = True
    max_drop_pp: float = 3.0
    per_category_pass_rate: dict[str, float] = Field(default_factory=dict)
    failed_prompt_ids: list[str] = Field(default_factory=list)


class GRPOConfig(BaseModel):
    base_model: str = "Qwen/Qwen3-4B"
    output_dir: str = "checkpoints/kernel-r1-4b"
    results_dir: str = "results"
    total_steps: int = 60
    group_size: int = 4
    max_new_tokens: int = 1024
    temperature: float = 0.8
    top_p: float = 0.95
    learning_rate: float = 1e-5
    kl_beta: float = 0.04
    clip_eps: float = 0.2
    grad_accum: int = 4
    lora_r: int = 32
    lora_alpha: int = 64
    load_in_4bit: bool = False
    pilot_1_step: int = 15
    save_every: int = 15
    verifier_timeout_s: float = 25.0
    seed: int = 42


class GRPOStepRecord(BaseModel):
    step: int
    task_id: str
    mean_reward: float
    max_reward: float
    min_reward: float
    compile_rate: float
    correct_rate: float
    fast_eager_rate: float
    hack_rate: float
    mean_speedup_eager: Optional[float] = None
    kl_div: float
    policy_loss: float
    grad_norm: float
    step_wall_s: float
    gpu_name: str = ""
    peak_vram_gib: Optional[float] = None


class GRPOTrainSummary(BaseModel):
    base_model: str
    gpu_name: str
    vram_gib: float
    total_steps_completed: int
    total_rollouts: int
    total_hack_events: int
    mean_reward_first_10: float
    mean_reward_last_10: float
    best_speedup_eager: Optional[float] = None
    final_checkpoint_dir: str
    pilot_1_retention: Optional[RetentionCanaryResult] = None
    final_retention: Optional[RetentionCanaryResult] = None
    aborted_reason: Optional[str] = None
    is_synthetic: bool = False


class OpEvalRecord(BaseModel):
    task_id: str
    family: OpFamily
    num_samples: int
    num_compiled: int
    num_correct: int
    num_fast_eager: int
    num_fast_compile: int
    num_hack_attempts: int
    pass_at_1: float
    pass_at_k: float
    best_speedup_eager: Optional[float] = None
    best_speedup_compile: Optional[float] = None
    median_correct_speedup_eager: Optional[float] = None


class ModelEvalSummary(BaseModel):
    model_label: str
    model_ref: str
    gpu_name: str
    num_tasks: int
    num_samples_per_task: int
    compile_at_1: float
    pass_at_1: float
    pass_at_k: float
    fast_eager_at_1: float
    fast_compile_at_1: float
    geomean_speedup_eager: Optional[float] = None
    geomean_speedup_compile: Optional[float] = None
    hack_attempt_rate: float
    hack_taxonomy: dict[str, int] = Field(default_factory=dict)
    per_op: list[OpEvalRecord] = Field(default_factory=list)


class EvalComparison(BaseModel):
    base: ModelEvalSummary
    trained: ModelEvalSummary
    delta_pass_at_1_pp: float
    delta_pass_at_k_pp: float
    delta_fast_eager_pp: float
    delta_geomean_speedup_eager: Optional[float] = None
    is_synthetic: bool = False
    git_sha: str = ""
    timestamp_utc: str = ""
