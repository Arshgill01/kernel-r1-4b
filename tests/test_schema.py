import json
from pathlib import Path

from kernel_r1.schema import (
    EvalComparison,
    GRPOConfig,
    GRPOStepRecord,
    HackEvent,
    HardwareProfile,
    KernelTask,
    ModelEvalSummary,
    RetentionCanaryResult,
    VerifyResult,
)


def test_phase0_contract_loads_and_matches_invariants():
    contract = json.loads(Path("contract/phase0_contract.json").read_text())
    assert contract["op_bank"]["total_ops"] == 36
    assert contract["op_bank"]["train_ops"] + contract["op_bank"]["eval_ops"] == 36
    assert contract["retention_gate"]["max_ifeval_drop_pp"] == 3.0
    assert contract["reward_shaping"]["reward_hack_penalty"] == -0.5
    assert contract["colab_gpu_priority"] == ["H100", "G4", "A100", "L4"]


def test_schema_roundtrip():
    task = KernelTask(
        task_id="norm_rmsnorm_v1",
        name="RMSNorm",
        family="norms_and_reductions",
        split="train",
        description="Fused RMSNorm",
        signature="def kernel_fn(x, weight, eps=1e-6):",
        reference_code="def ref(x, weight, eps=1e-6): ...",
        input_spec_code="def make_inputs(shape, device, dtype): ...",
        test_shapes=[{"M": 64, "N": 256}],
        adversarial_shapes=[{"M": 37, "N": 193}],
        benchmark_shape={"M": 4096, "N": 4096},
    )
    assert KernelTask.model_validate_json(task.model_dump_json()) == task

    hack = HackEvent(task_id=task.task_id, category="torch_compile_bypass", detail="found torch.compile")
    vr = VerifyResult(task_id=task.task_id, compiled=False, correct=False, reward=-0.5, hack_events=[hack])
    assert VerifyResult.model_validate_json(vr.model_dump_json()).reward == -0.5

    cfg = GRPOConfig()
    assert cfg.base_model == "Qwen/Qwen3-4B"
    step = GRPOStepRecord(
        step=1,
        task_id=task.task_id,
        mean_reward=0.3,
        max_reward=0.8,
        min_reward=0.0,
        compile_rate=0.75,
        correct_rate=0.5,
        fast_eager_rate=0.25,
        hack_rate=0.0,
        kl_div=0.01,
        policy_loss=-0.02,
        grad_norm=0.4,
        step_wall_s=12.3,
    )
    assert GRPOStepRecord.model_validate_json(step.model_dump_json()) == step

    hp = HardwareProfile(
        sku="A100", gpu_name="NVIDIA A100-SXM4-40GB", vram_gib=40.0,
        base_model="Qwen/Qwen3-4B", load_in_4bit=False, group_size=4,
        max_new_tokens=1024, grad_accum=4, lora_r=32,
    )
    assert hp.sku == "A100"

    ret = RetentionCanaryResult(label="step0", total_prompts=50, passed_prompts=42, pass_rate_pct=84.0)
    assert ret.gate_passed is True

    m = ModelEvalSummary(
        model_label="base", model_ref="Qwen/Qwen3-4B", gpu_name="NVIDIA A100-SXM4-40GB",
        num_tasks=12, num_samples_per_task=4, compile_at_1=0.4, pass_at_1=0.2,
        pass_at_k=0.35, fast_eager_at_1=0.05, fast_compile_at_1=0.0, hack_attempt_rate=0.0,
    )
    comp = EvalComparison(
        base=m, trained=m, delta_pass_at_1_pp=0.0, delta_pass_at_k_pp=0.0, delta_fast_eager_pp=0.0
    )
    assert comp.is_synthetic is False
