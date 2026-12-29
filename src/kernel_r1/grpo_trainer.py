"""Live GPU-execution GRPO trainer with zero-duplicate-VRAM adapter KL and retention gating."""

from __future__ import annotations

import contextlib
import inspect
import json
import math
import random
import re
import time
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

from kernel_r1.hw_profile import detect_hw_profile
from kernel_r1.retention_gate import evaluate_retention_canary
from kernel_r1.schema import (
    GRPOConfig,
    GRPOStepRecord,
    GRPOTrainSummary,
    HackEvent,
    HardwareProfile,
    KernelTask,
    RetentionCanaryResult,
    VerifyResult,
)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_LORA_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def compute_group_advantages(rewards: list[float], eps: float = 1e-6) -> list[float]:
    """Compute group-relative normalized advantages ``(r_i - mean) / (std + eps)``.

    Returns all zeros when ``rewards`` has <= 1 element or zero spread so constant
    reward groups never produce NaN/Inf or floating-point drift.
    """
    n = len(rewards)
    if n == 0:
        return []
    if n == 1:
        return [0.0]
    if max(rewards) - min(rewards) <= 1e-12:
        return [0.0] * n

    mean = sum(rewards) / n
    var = sum((r - mean) ** 2 for r in rewards) / n
    std = math.sqrt(var)
    if std <= 1e-12:
        return [0.0] * n
    denom = std + eps
    return [(r - mean) / denom for r in rewards]


def strip_thinking_tags(text: str) -> str:
    """Remove Qwen3-style ``<think>...</think>`` scratchpad blocks if present."""
    if "<think>" not in text.lower():
        return text
    cleaned = _THINK_BLOCK_RE.sub("", text)
    # Also handle an unclosed leading <think> block if truncated.
    if "<think>" in cleaned.lower():
        cleaned = re.sub(r"<think>.*$", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    return cleaned.strip()


def format_prompt_for_model(
    tokenizer: Any,
    prompt: str,
    *,
    system_prompt: Optional[str] = None,
    enable_thinking: bool = False,
) -> str:
    """Apply chat template when supported (disabling thinking mode for Qwen3)."""
    apply_fn = getattr(tokenizer, "apply_chat_template", None)
    has_template = bool(getattr(tokenizer, "chat_template", None))
    if callable(apply_fn) and has_template:
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        try:
            return str(
                apply_fn(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                )
            )
        except TypeError:
            return str(
                apply_fn(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
    if system_prompt:
        return f"{system_prompt}\n\n{prompt}"
    return prompt


def _load_max_ifeval_drop_pp() -> float:
    contract_path = Path(__file__).resolve().parents[2] / "contract" / "phase0_contract.json"
    if contract_path.is_file():
        try:
            data = json.loads(contract_path.read_text(encoding="utf-8"))
            return float(data.get("retention_gate", {}).get("max_ifeval_drop_pp", 3.0))
        except (OSError, json.JSONDecodeError, ValueError, TypeError):
            pass
    return 3.0


@contextlib.contextmanager
def _disable_adapter_context(model: Any) -> Iterator[None]:
    """Temporarily disable PEFT LoRA adapters to evaluate the exact reference policy."""
    disable_fn = getattr(model, "disable_adapter", None)
    if not callable(disable_fn):
        raise RuntimeError(
            "Model does not provide disable_adapter(); cannot compute zero-duplicate-VRAM reference KL."
        )
    ctx = disable_fn()
    with ctx:
        yield


def compute_completion_logprobs(
    model: Any,
    input_ids: Any,
    attention_mask: Any,
    prompt_len: int,
) -> Any:
    """Compute exact per-token log-probabilities for completion tokens ``input_ids[:, prompt_len:]``.

    Uses fused ``-F.cross_entropy`` in float32 to avoid materializing full ``(T, V)``
    softmax probability tensors on large-vocabulary models like Qwen3-4B.
    """
    import torch.nn.functional as F

    if prompt_len < 1:
        raise ValueError(f"prompt_len must be >= 1, got {prompt_len}")
    seq_len = int(input_ids.shape[1])
    if seq_len <= prompt_len:
        raise ValueError(f"Sequence length {seq_len} must exceed prompt_len {prompt_len}")

    outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]

    # Logit at position t-1 predicts token at position t.
    shift_logits = logits[:, prompt_len - 1 : -1, :].float()
    targets = input_ids[:, prompt_len:]
    batch_size, comp_len, vocab_size = shift_logits.shape
    neg_logprobs = F.cross_entropy(
        shift_logits.reshape(-1, vocab_size),
        targets.reshape(-1),
        reduction="none",
    )
    return (-neg_logprobs).view(batch_size, comp_len)


def compute_grpo_loss(
    policy_logprobs: Any,
    old_logprobs: Any,
    ref_logprobs: Any,
    advantages: Any,
    mask: Any,
    *,
    kl_beta: float = 0.04,
    clip_eps: float = 0.2,
) -> tuple[Any, Any, Any]:
    """Compute clipped GRPO surrogate loss plus non-negative Schulman k3 reference KL.

    Returns ``(total_loss, policy_loss, kl_div)`` as scalar tensors.
    """
    import torch

    mask_f = mask.float()
    denom = mask_f.sum(dim=-1).clamp(min=1.0)

    log_ratio = (policy_logprobs - old_logprobs).clamp(min=-20.0, max=20.0)
    ratio = torch.exp(log_ratio)

    adv = advantages.float()
    if adv.ndim == 1:
        adv = adv.unsqueeze(-1)

    surr1 = ratio * adv
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
    per_tok_policy = -torch.minimum(surr1, surr2)

    # Unbiased, strictly non-negative per-token KL(pi_theta || pi_ref).
    ref_log_ratio = (ref_logprobs - policy_logprobs).clamp(min=-20.0, max=20.0)
    per_tok_kl = torch.exp(ref_log_ratio) - ref_log_ratio - 1.0

    seq_policy_loss = (per_tok_policy * mask_f).sum(dim=-1) / denom
    seq_kl = (per_tok_kl * mask_f).sum(dim=-1) / denom

    policy_loss = seq_policy_loss.mean()
    kl_div = seq_kl.mean()
    total_loss = policy_loss + float(kl_beta) * kl_div
    return total_loss, policy_loss, kl_div


def _load_lora_model_and_tokenizer(
    config: GRPOConfig,
    hw_profile: HardwareProfile,
) -> tuple[Any, Any]:
    """Load base causal LM + LoRA adapter sized for ``hw_profile``."""
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(config.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    use_cuda = torch.cuda.is_available() and hw_profile.sku != "CPU"
    if use_cuda:
        use_bf16 = hw_profile.bf16 and torch.cuda.is_bf16_supported()
        compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    else:
        compute_dtype = torch.float32

    model_kwargs: dict[str, Any] = {}
    if config.load_in_4bit and use_cuda:
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        model_kwargs["device_map"] = {"": 0}
    else:
        model_kwargs["torch_dtype"] = compute_dtype
        if use_cuda:
            model_kwargs["device_map"] = {"": 0}

    base_model = AutoModelForCausalLM.from_pretrained(config.base_model, **model_kwargs)
    base_model.config.use_cache = False

    if config.load_in_4bit and use_cuda:
        base_model = prepare_model_for_kbit_training(
            base_model,
            use_gradient_checkpointing=True,
        )
    else:
        if hasattr(base_model, "gradient_checkpointing_enable"):
            try:
                base_model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            except TypeError:
                base_model.gradient_checkpointing_enable()
        if hasattr(base_model, "enable_input_require_grads"):
            base_model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=_LORA_TARGET_MODULES,
    )
    model = get_peft_model(base_model, lora_cfg)
    if not use_cuda:
        model.to("cpu")
    return model, tokenizer


def _model_device(model: Any) -> Any:
    import torch

    dev = getattr(model, "device", None)
    if dev is not None:
        return dev
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _trim_completion_ids(comp_ids: Any, eos_token_id: Optional[int], pad_token_id: Optional[int]) -> Any:
    """Keep tokens up to and including the first EOS token, stripping trailing PAD."""
    tokens = comp_ids.tolist()
    if eos_token_id is not None:
        for idx, tok in enumerate(tokens):
            if tok == eos_token_id:
                return comp_ids[: idx + 1]
    if pad_token_id is not None:
        end = len(tokens)
        while end > 0 and tokens[end - 1] == pad_token_id:
            end -= 1
        return comp_ids[:end]
    return comp_ids


def _generate_rollouts(
    model: Any,
    tokenizer: Any,
    formatted_prompt: str,
    *,
    group_size: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> list[tuple[Any, int, str]]:
    """Sample ``group_size`` completions for a single prompt."""
    import torch

    device = _model_device(model)
    encoded = tokenizer(formatted_prompt, return_tensors="pt")
    prompt_ids = encoded["input_ids"].to(device)
    prompt_mask = encoded.get("attention_mask")
    if prompt_mask is None:
        prompt_mask = torch.ones_like(prompt_ids)
    else:
        prompt_mask = prompt_mask.to(device)

    prompt_len = int(prompt_ids.shape[1])
    pad_id = getattr(tokenizer, "pad_token_id", None)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if pad_id is None:
        pad_id = eos_id if eos_id is not None else 0

    was_training = bool(getattr(model, "training", False))
    prev_use_cache = getattr(getattr(model, "config", None), "use_cache", False)
    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = True

    try:
        with torch.no_grad():
            try:
                sequences = model.generate(
                    input_ids=prompt_ids,
                    attention_mask=prompt_mask,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=temperature,
                    top_p=top_p,
                    num_return_sequences=group_size,
                    pad_token_id=pad_id,
                    eos_token_id=eos_id,
                    use_cache=True,
                )
                seq_list = [sequences[i] for i in range(int(sequences.shape[0]))]
            except RuntimeError as exc:
                if "out of memory" not in str(exc).lower() or group_size <= 1:
                    raise
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                seq_list = []
                for _ in range(group_size):
                    one = model.generate(
                        input_ids=prompt_ids,
                        attention_mask=prompt_mask,
                        max_new_tokens=max_new_tokens,
                        do_sample=True,
                        temperature=temperature,
                        top_p=top_p,
                        num_return_sequences=1,
                        pad_token_id=pad_id,
                        eos_token_id=eos_id,
                        use_cache=True,
                    )
                    seq_list.append(one[0])
    finally:
        if hasattr(model, "config"):
            model.config.use_cache = prev_use_cache
        if was_training:
            model.train()

    rollouts: list[tuple[Any, int, str]] = []
    prompt_1d = prompt_ids[0].detach().cpu()
    for seq_1d in seq_list:
        comp_ids = _trim_completion_ids(seq_1d[prompt_len:].detach().cpu(), eos_id, pad_id)
        full_ids = torch.cat([prompt_1d, comp_ids], dim=0)
        text = str(tokenizer.decode(comp_ids, skip_special_tokens=True))
        rollouts.append((full_ids, prompt_len, text))
    return rollouts


def _make_canary_generate_fn(
    model: Any,
    tokenizer: Any,
    *,
    max_new_tokens: int = 512,
    batch_size: int = 8,
) -> Callable[[list[str]], list[str]]:
    """Create a deterministic greedy generator for the 50-prompt IFEval canary."""
    import torch

    def _generate(prompts: list[str]) -> list[str]:
        device = _model_device(model)
        pad_id = getattr(tokenizer, "pad_token_id", None)
        eos_id = getattr(tokenizer, "eos_token_id", None)
        if pad_id is None:
            pad_id = eos_id if eos_id is not None else 0

        prev_padding_side = getattr(tokenizer, "padding_side", "left")
        if hasattr(tokenizer, "padding_side"):
            tokenizer.padding_side = "left"

        was_training = bool(getattr(model, "training", False))
        prev_use_cache = getattr(getattr(model, "config", None), "use_cache", False)
        model.eval()
        if hasattr(model, "config"):
            model.config.use_cache = True

        outputs: list[str] = []
        try:
            with torch.no_grad():
                for start in range(0, len(prompts), batch_size):
                    batch = prompts[start : start + batch_size]
                    formatted = [
                        format_prompt_for_model(tokenizer, p, enable_thinking=False) for p in batch
                    ]
                    enc = tokenizer(formatted, return_tensors="pt", padding=True)
                    input_ids = enc["input_ids"].to(device)
                    attention_mask = enc.get("attention_mask")
                    if attention_mask is None:
                        attention_mask = torch.ones_like(input_ids)
                    else:
                        attention_mask = attention_mask.to(device)
                    in_len = int(input_ids.shape[1])

                    gen = model.generate(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        pad_token_id=pad_id,
                        eos_token_id=eos_id,
                        use_cache=True,
                    )
                    for row in range(int(gen.shape[0])):
                        comp = _trim_completion_ids(gen[row, in_len:], eos_id, pad_id)
                        raw_text = str(tokenizer.decode(comp, skip_special_tokens=True))
                        outputs.append(strip_thinking_tags(raw_text).strip())
        finally:
            if hasattr(tokenizer, "padding_side"):
                tokenizer.padding_side = prev_padding_side
            if hasattr(model, "config"):
                model.config.use_cache = prev_use_cache
            if was_training:
                model.train()

        return outputs

    return _generate


def _call_verifier(
    verifier_fn: Callable[..., VerifyResult],
    task: KernelTask,
    completion: str,
    *,
    device: str,
    timeout_s: float,
    step: int,
) -> VerifyResult:
    """Invoke ``verifier_fn`` forwarding only the keyword arguments it accepts."""
    sig = inspect.signature(verifier_fn)
    params = sig.parameters
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    candidate_kwargs = {
        "device": device,
        "timeout_s": timeout_s,
        "step": step,
    }
    if accepts_var_kw:
        kwargs = candidate_kwargs
    else:
        kwargs = {k: v for k, v in candidate_kwargs.items() if k in params}
    return verifier_fn(task, completion, **kwargs)


def _save_checkpoint(model: Any, tokenizer: Any, ckpt_dir: Path) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if hasattr(model, "save_pretrained"):
        model.save_pretrained(ckpt_dir)
    else:
        import torch

        torch.save(model.state_dict(), ckpt_dir / "model_state.pt")
    if hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(ckpt_dir)


def _write_retention_artifacts(
    results_dir: Path,
    latest: RetentionCanaryResult,
    history: dict[str, dict[str, Any]],
) -> None:
    (results_dir / "retention_canary.json").write_text(
        latest.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )
    (results_dir / "retention_canary_history.json").write_text(
        json.dumps(history, indent=2) + "\n",
        encoding="utf-8",
    )


def _compute_grad_norm(params: list[Any]) -> float:
    sq_sum = 0.0
    for p in params:
        if p.grad is not None:
            sq_sum += float(p.grad.detach().float().pow(2).sum().item())
    return math.sqrt(sq_sum)


def _default_prompt_builder(task: KernelTask) -> str:
    return (
        f"Write a Triton/CUDA GPU kernel for {task.name} ({task.task_id}).\n"
        f"{task.description}\n\n"
        f"Signature: `{task.signature}`\n"
        f"Reference implementation:\n```python\n{task.reference_code}\n```\n"
        "Return a single ```python ... ``` block defining `def kernel_fn(...)`."
    )


def run_grpo_training(
    config: GRPOConfig,
    *,
    verifier_fn: Optional[Callable[..., VerifyResult]] = None,
    tasks: Optional[list[KernelTask]] = None,
    prompt_builder: Optional[Callable[[KernelTask], str]] = None,
    model: Optional[Any] = None,
    tokenizer: Optional[Any] = None,
    hw_profile: Optional[HardwareProfile] = None,
    canary_generate_fn: Optional[Callable[[list[str]], list[str]]] = None,
    is_synthetic: bool = False,
    cold_start_epochs: int = 0,
    cold_start_lr: float = 1e-4,
    cold_start_verify: bool = True,
) -> GRPOTrainSummary:
    """Execute live GPU-verification GRPO training with Pilot-1 IFEval retention gating."""
    import torch

    random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)

    profile = hw_profile if hw_profile is not None else detect_hw_profile()
    max_drop_pp = _load_max_ifeval_drop_pp()

    # Lazy import Lane 1 op bank & verifier unless injected for tests/custom runs.
    if tasks is None:
        from kernel_r1.op_bank import build_prompt as op_build_prompt
        from kernel_r1.op_bank import get_tasks

        train_tasks = get_tasks("train")
        if prompt_builder is None:
            prompt_builder = op_build_prompt
    else:
        train_tasks = list(tasks)
        if prompt_builder is None:
            try:
                from kernel_r1.op_bank import build_prompt as op_build_prompt

                prompt_builder = op_build_prompt
            except ImportError:
                prompt_builder = _default_prompt_builder

    if not train_tasks:
        raise ValueError("No training tasks provided to run_grpo_training")

    if verifier_fn is None:
        from kernel_r1.verifier import verify_candidate

        verifier_fn = verify_candidate

    if model is None or tokenizer is None:
        model, tokenizer = _load_lora_model_and_tokenizer(config, profile)

    device = _model_device(model)
    use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    verifier_device = "cuda" if use_cuda else "cpu"

    results_dir = Path(config.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_jsonl_path = results_dir / "grpo_train.jsonl"
    hack_jsonl_path = results_dir / "reward_hack_attempts.jsonl"
    train_jsonl_path.write_text("", encoding="utf-8")
    hack_jsonl_path.write_text("", encoding="utf-8")

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise RuntimeError("No trainable parameters found in model for GRPO training")

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=config.learning_rate,
        weight_decay=0.01,
    )
    optimizer.zero_grad(set_to_none=True)

    canary_gen = (
        canary_generate_fn
        if canary_generate_fn is not None
        else _make_canary_generate_fn(model, tokenizer, max_new_tokens=512)
    )

    # Step 0 baseline IFEval retention canary (before any gradient update).
    retention_history: dict[str, dict[str, Any]] = {}
    step0_retention = evaluate_retention_canary(
        canary_gen,
        label="step0",
        baseline_pass_rate=None,
        max_drop_pp=max_drop_pp,
    )
    retention_history["step0"] = step0_retention.model_dump()
    _write_retention_artifacts(results_dir, step0_retention, retention_history)
    print(
        f"[grpo] retention step0: {step0_retention.passed_prompts}/{step0_retention.total_prompts} "
        f"({step0_retention.pass_rate_pct:.1f}%)",
        flush=True,
    )

    # Optional Stage-1 Cold-Start SFT strictly on verified split=="train" ops (DeepSeek-R1 recipe).
    if cold_start_epochs > 0:
        from kernel_r1.cold_start import run_cold_start_sft

        cs_summary = run_cold_start_sft(
            model,
            tokenizer,
            train_tasks=train_tasks,
            results_dir=results_dir,
            prompt_builder=prompt_builder,
            verifier_fn=verifier_fn,
            epochs=cold_start_epochs,
            learning_rate=cold_start_lr,
            grad_accum=4,
            seed=config.seed,
            verify_before_sft=cold_start_verify,
            verifier_timeout_s=config.verifier_timeout_s,
        )
        cs_retention = evaluate_retention_canary(
            canary_gen,
            label="cold_start",
            baseline_pass_rate=step0_retention.pass_rate_pct,
            max_drop_pp=max_drop_pp,
        )
        retention_history["cold_start"] = cs_retention.model_dump()
        _write_retention_artifacts(results_dir, cs_retention, retention_history)
        print(
            f"[grpo] retention cold_start (verified={cs_summary['num_verified']}/{cs_summary['num_candidates']}): "
            f"{cs_retention.passed_prompts}/{cs_retention.total_prompts} "
            f"({cs_retention.pass_rate_pct:.1f}%, delta={cs_retention.delta_pp:+.2f} pp, "
            f"gate={'PASS' if cs_retention.gate_passed else 'FAIL'})",
            flush=True,
        )

    # Epoch 1 runs easy-to-hard curriculum across kernel families so GRPO gets dense
    # compile/correct/speedup reward variance early; Epoch 2+ shuffles across all train ops.
    family_curriculum_rank = {
        "fused_activations": 0,
        "norms_and_reductions": 1,
        "matrix_and_conv": 2,
        "quantization_and_lora": 3,
        "attention_and_sequence": 4,
    }
    rng = random.Random(config.seed)
    task_pool = sorted(
        train_tasks,
        key=lambda t: (family_curriculum_rank.get(t.family, 99), t.task_id),
    )

    step_records: list[GRPOStepRecord] = []
    total_rollouts = 0
    total_hack_events = 0
    best_speedup_eager: Optional[float] = None
    pilot_1_retention: Optional[RetentionCanaryResult] = None
    final_retention: Optional[RetentionCanaryResult] = None
    aborted_reason: Optional[str] = None
    accum_counter = 0

    def _flush_optimizer() -> float:
        nonlocal accum_counter
        if accum_counter <= 0:
            return 0.0
        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0))
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        accum_counter = 0
        return grad_norm

    for step in range(1, config.total_steps + 1):
        t0 = time.perf_counter()
        if use_cuda:
            torch.cuda.reset_peak_memory_stats()

        # Cycle deterministically through shuffled train tasks.
        task_idx = (step - 1) % len(task_pool)
        if step > 1 and task_idx == 0:
            rng.shuffle(task_pool)
        task = task_pool[task_idx]

        raw_prompt = prompt_builder(task)
        formatted_prompt = format_prompt_for_model(tokenizer, raw_prompt, enable_thinking=False)

        # 1. Sample G rollouts from current policy.
        rollouts = _generate_rollouts(
            model,
            tokenizer,
            formatted_prompt,
            group_size=config.group_size,
            max_new_tokens=config.max_new_tokens,
            temperature=config.temperature,
            top_p=config.top_p,
        )
        total_rollouts += len(rollouts)

        # Release cached allocator blocks so verifier subprocesses have GPU VRAM headroom.
        if use_cuda:
            torch.cuda.empty_cache()

        # 2. Verify all G rollouts live.
        verify_results: list[VerifyResult] = []
        for _, _, completion_text in rollouts:
            vr = _call_verifier(
                verifier_fn,
                task,
                completion_text,
                device=verifier_device,
                timeout_s=config.verifier_timeout_s,
                step=step,
            )
            verify_results.append(vr)

            if vr.hack_events:
                snippet = (vr.extracted_code or completion_text)[:2000]
                with hack_jsonl_path.open("a", encoding="utf-8") as hf:
                    for he in vr.hack_events:
                        enriched = he.model_copy(
                            update={
                                "step": he.step if he.step is not None else step,
                                "snippet": he.snippet if he.snippet else snippet,
                            }
                        )
                        hf.write(enriched.model_dump_json() + "\n")
                        total_hack_events += 1

        rewards = [float(vr.reward) for vr in verify_results]
        advantages = compute_group_advantages(rewards)

        # 3. Compute old/reference logprobs & accumulate GRPO policy+KL gradients.
        valid_indices = [
            idx
            for idx, (full_ids, prompt_len, _) in enumerate(rollouts)
            if int(full_ids.shape[0]) > prompt_len
        ]

        policy_losses: list[float] = []
        kl_divs: list[float] = []
        has_grad_update = False

        if valid_indices:
            old_lps: dict[int, Any] = {}
            ref_lps: dict[int, Any] = {}

            model.eval()
            with torch.no_grad():
                for idx in valid_indices:
                    full_ids, prompt_len, _ = rollouts[idx]
                    ids_2d = full_ids.unsqueeze(0).to(device)
                    attn_2d = torch.ones_like(ids_2d)
                    old_lps[idx] = compute_completion_logprobs(model, ids_2d, attn_2d, prompt_len)

                with _disable_adapter_context(model):
                    for idx in valid_indices:
                        full_ids, prompt_len, _ = rollouts[idx]
                        ids_2d = full_ids.unsqueeze(0).to(device)
                        attn_2d = torch.ones_like(ids_2d)
                        ref_lps[idx] = compute_completion_logprobs(
                            model, ids_2d, attn_2d, prompt_len
                        )

            model.train()
            scale_denom = float(len(valid_indices) * max(1, config.grad_accum))
            for idx in valid_indices:
                full_ids, prompt_len, _ = rollouts[idx]
                ids_2d = full_ids.unsqueeze(0).to(device)
                attn_2d = torch.ones_like(ids_2d)
                comp_mask = torch.ones(
                    (1, int(full_ids.shape[0]) - prompt_len),
                    dtype=torch.float32,
                    device=device,
                )
                adv_tensor = torch.tensor([advantages[idx]], dtype=torch.float32, device=device)

                policy_lp = compute_completion_logprobs(model, ids_2d, attn_2d, prompt_len)
                total_loss, p_loss, kl_val = compute_grpo_loss(
                    policy_lp,
                    old_lps[idx],
                    ref_lps[idx],
                    adv_tensor,
                    comp_mask,
                    kl_beta=config.kl_beta,
                    clip_eps=config.clip_eps,
                )
                (total_loss / scale_denom).backward()
                policy_losses.append(float(p_loss.detach().item()))
                kl_divs.append(float(kl_val.detach().item()))
                has_grad_update = True

        if has_grad_update:
            accum_counter += 1

        # Step optimizer every grad_accum steps, or flush before Pilot-1 / checkpoint / end.
        should_flush = (
            accum_counter >= max(1, config.grad_accum)
            or step == config.total_steps
            or (config.pilot_1_step > 0 and step == config.pilot_1_step)
            or (config.save_every > 0 and step % config.save_every == 0)
        )
        if should_flush and accum_counter > 0:
            grad_norm = _flush_optimizer()
        else:
            grad_norm = _compute_grad_norm(trainable_params)

        n_group = max(1, len(verify_results))
        compile_rate = sum(1 for vr in verify_results if vr.compiled) / n_group
        correct_rate = sum(1 for vr in verify_results if vr.correct) / n_group
        fast_eager_rate = (
            sum(
                1
                for vr in verify_results
                if vr.correct and vr.speedup_eager is not None and vr.speedup_eager > 1.0
            )
            / n_group
        )
        hack_rate = sum(1 for vr in verify_results if len(vr.hack_events) > 0) / n_group
        correct_speedups = [
            float(vr.speedup_eager)
            for vr in verify_results
            if vr.correct and vr.speedup_eager is not None
        ]
        mean_speedup_eager = (
            sum(correct_speedups) / len(correct_speedups) if correct_speedups else None
        )
        for sp in correct_speedups:
            if best_speedup_eager is None or sp > best_speedup_eager:
                best_speedup_eager = sp

        peak_vram_gib = (
            round(float(torch.cuda.max_memory_allocated()) / float(1024**3), 3)
            if use_cuda
            else None
        )

        record = GRPOStepRecord(
            step=step,
            task_id=task.task_id,
            mean_reward=sum(rewards) / n_group,
            max_reward=max(rewards) if rewards else 0.0,
            min_reward=min(rewards) if rewards else 0.0,
            compile_rate=compile_rate,
            correct_rate=correct_rate,
            fast_eager_rate=fast_eager_rate,
            hack_rate=hack_rate,
            mean_speedup_eager=mean_speedup_eager,
            kl_div=sum(kl_divs) / len(kl_divs) if kl_divs else 0.0,
            policy_loss=sum(policy_losses) / len(policy_losses) if policy_losses else 0.0,
            grad_norm=grad_norm,
            step_wall_s=round(time.perf_counter() - t0, 4),
            gpu_name=profile.gpu_name,
            peak_vram_gib=peak_vram_gib,
        )
        step_records.append(record)
        with train_jsonl_path.open("a", encoding="utf-8") as tf:
            tf.write(record.model_dump_json() + "\n")
            tf.flush()

        sp_str = f"{mean_speedup_eager:.2f}x" if mean_speedup_eager is not None else "n/a"
        print(
            f"[grpo] step={step:2d}/{config.total_steps} task={task.task_id} "
            f"rew={record.mean_reward:+.3f} (max={record.max_reward:+.2f}) "
            f"comp={compile_rate:.2f} corr={correct_rate:.2f} fast={fast_eager_rate:.2f} "
            f"hack={hack_rate:.2f} sp={sp_str} kl={record.kl_div:.4f} t={record.step_wall_s:.1f}s",
            flush=True,
        )

        # Periodic LoRA checkpointing.
        if config.save_every > 0 and step % config.save_every == 0:
            _save_checkpoint(model, tokenizer, output_dir / f"step-{step:04d}")

        # Pilot-1 retention canary check.
        if config.pilot_1_step > 0 and step == config.pilot_1_step:
            pilot_1_retention = evaluate_retention_canary(
                canary_gen,
                label=f"pilot_1_step_{step}",
                baseline_pass_rate=step0_retention.pass_rate_pct,
                max_drop_pp=max_drop_pp,
            )
            retention_history["pilot_1"] = pilot_1_retention.model_dump()
            _write_retention_artifacts(results_dir, pilot_1_retention, retention_history)
            print(
                f"[grpo] retention pilot_1 (step {step}): "
                f"{pilot_1_retention.passed_prompts}/{pilot_1_retention.total_prompts} "
                f"({pilot_1_retention.pass_rate_pct:.1f}%, delta={pilot_1_retention.delta_pp:+.2f} pp, "
                f"gate={'PASS' if pilot_1_retention.gate_passed else 'FAIL'})",
                flush=True,
            )

            if not pilot_1_retention.gate_passed:
                aborted_reason = (
                    f"Pilot-1 retention gate failed at step {step}: "
                    f"delta_pp={pilot_1_retention.delta_pp:.2f} < -{max_drop_pp:.2f} pp "
                    f"(pass_rate={pilot_1_retention.pass_rate_pct:.2f}% vs "
                    f"baseline={step0_retention.pass_rate_pct:.2f}%)"
                )
                break

    # Flush any residual accumulated gradients and persist the final LoRA adapter.
    _flush_optimizer()
    _save_checkpoint(model, tokenizer, output_dir)

    # Final retention canary (reuses Pilot-1 result only if training aborted or ended on that exact step).
    if aborted_reason is not None:
        final_retention = pilot_1_retention
    elif (
        pilot_1_retention is not None
        and len(step_records) == config.pilot_1_step
    ):
        final_retention = pilot_1_retention.model_copy(update={"label": "final"})
        retention_history["final"] = final_retention.model_dump()
        _write_retention_artifacts(results_dir, final_retention, retention_history)
    else:
        final_retention = evaluate_retention_canary(
            canary_gen,
            label="final",
            baseline_pass_rate=step0_retention.pass_rate_pct,
            max_drop_pp=max_drop_pp,
        )
        retention_history["final"] = final_retention.model_dump()
        _write_retention_artifacts(results_dir, final_retention, retention_history)

    first_10 = [r.mean_reward for r in step_records[:10]]
    last_10 = [r.mean_reward for r in step_records[-10:]]

    summary = GRPOTrainSummary(
        base_model=config.base_model,
        gpu_name=profile.gpu_name,
        vram_gib=profile.vram_gib,
        total_steps_completed=len(step_records),
        total_rollouts=total_rollouts,
        total_hack_events=total_hack_events,
        mean_reward_first_10=round(sum(first_10) / len(first_10), 6) if first_10 else 0.0,
        mean_reward_last_10=round(sum(last_10) / len(last_10), 6) if last_10 else 0.0,
        best_speedup_eager=best_speedup_eager,
        final_checkpoint_dir=str(output_dir),
        pilot_1_retention=pilot_1_retention,
        final_retention=final_retention,
        aborted_reason=aborted_reason,
        is_synthetic=is_synthetic,
    )
    (results_dir / "grpo_train_summary.json").write_text(
        summary.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )
    return summary
