#!/usr/bin/env python3
"""Remote Colab GPU VM entrypoint for Kernel-R1-4B GRPO training, eval, and export."""

from __future__ import annotations

import argparse
import gc
import importlib.metadata
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional


def _configure_cache_env(cache_dir: Path) -> None:
    """Point Hugging Face, Triton, and Inductor caches at persistent VM storage."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    hf_dir = cache_dir / "hf"
    triton_dir = cache_dir / "triton"
    inductor_dir = cache_dir / "inductor"
    for d in (hf_dir, triton_dir, inductor_dir):
        d.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("HF_HOME", str(hf_dir))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(hf_dir / "hub"))
    os.environ.setdefault("TRITON_CACHE_DIR", str(triton_dir))
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(inductor_dir))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def _ensure_repo_on_syspath(repo_root: Path) -> None:
    src_dir = repo_root / "src"
    if src_dir.is_dir() and str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))


def _version_tuple(version_str: str) -> tuple[int, ...]:
    nums = [int(m) for m in re.findall(r"\d+", version_str)]
    return tuple(nums[:3]) if nums else (0,)


def _needs_install(import_name: str, dist_name: str, min_version: Optional[tuple[int, ...]]) -> bool:
    if importlib.util.find_spec(import_name) is None:
        return True
    if min_version is None:
        return False
    try:
        installed = importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return True
    return _version_tuple(installed) < min_version


def _install_missing_deps(include_bitsandbytes: bool = True) -> None:
    """Install only missing/outdated GPU runtime packages without touching preinstalled torch."""
    # Map (import_name, dist_name, min_version, pip_spec)
    required: list[tuple[str, str, Optional[tuple[int, ...]], str]] = [
        ("pydantic", "pydantic", (2, 7, 0), "pydantic>=2.7"),
        ("transformers", "transformers", (4, 51, 0), "transformers>=4.51.0"),
        ("peft", "peft", (0, 14, 0), "peft>=0.14"),
        ("accelerate", "accelerate", (1, 0, 0), "accelerate>=1.0"),
        ("huggingface_hub", "huggingface-hub", (0, 26, 0), "huggingface-hub>=0.26"),
        ("triton", "triton", (3, 0, 0), "triton>=3.0"),
    ]
    if include_bitsandbytes:
        required.append(("bitsandbytes", "bitsandbytes", (0, 44, 0), "bitsandbytes>=0.44"))

    missing = [
        spec
        for mod, dist, min_ver, spec in required
        if _needs_install(mod, dist, min_ver)
    ]
    if not missing:
        print("[kr1-runner] All required Python dependencies already installed.", flush=True)
        return

    print(f"[kr1-runner] Installing/upgrading packages: {', '.join(missing)}", flush=True)
    uv_bin = shutil.which("uv")
    if uv_bin:
        cmd = [uv_bin, "pip", "install", "--system", *missing]
    else:
        cmd = [sys.executable, "-m", "pip", "install", "-q", "-U", *missing]
    subprocess.run(cmd, check=True)


def _load_default_hf_repo(repo_root: Path) -> str:
    contract_path = repo_root / "contract" / "phase0_contract.json"
    if contract_path.is_file():
        try:
            data = json.loads(contract_path.read_text(encoding="utf-8"))
            repo = data.get("hf_target_repo")
            if isinstance(repo, str) and repo.strip():
                return repo.strip()
        except (OSError, json.JSONDecodeError):
            pass
    return "BrightyBrainiac/Kernel-R1-4B"


def build_arg_parser(default_hf_repo: str = "BrightyBrainiac/Kernel-R1-4B") -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Kernel-R1-4B Colab GPU GRPO trainer + optional held-out eval & HF export."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Path to the kernel-r1-4b repository root.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("/content/kr1_cache"),
        help="Cache directory for Hugging Face, Triton, and TorchInductor.",
    )
    parser.add_argument("--no-install", action="store_true", help="Skip dependency check/install.")
    parser.add_argument("--base-model", type=str, default=None, help="Override base HF model.")
    parser.add_argument("--output-dir", type=str, default="checkpoints/kernel-r1-4b")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--steps", type=int, default=60, help="Total GRPO training steps.")
    parser.add_argument("--group-size", type=int, default=None, help="Override group size G.")
    parser.add_argument("--max-new-tokens", type=int, default=None, help="Override max_new_tokens.")
    parser.add_argument("--grad-accum", type=int, default=None, help="Override grad_accum.")
    parser.add_argument("--lora-r", type=int, default=None, help="Override LoRA rank r.")
    parser.add_argument("--lora-alpha", type=int, default=None, help="Override LoRA alpha.")
    parser.add_argument("--load-in-4bit", dest="load_in_4bit", action="store_true", default=None)
    parser.add_argument("--no-4bit", dest="load_in_4bit", action="store_false")
    parser.add_argument("--lr", type=float, default=1e-5, help="AdamW learning rate.")
    parser.add_argument("--kl-beta", type=float, default=0.04, help="Reference KL weight.")
    parser.add_argument("--clip-eps", type=float, default=0.2, help="GRPO clip epsilon.")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--pilot-1-step", type=int, default=15)
    parser.add_argument("--save-every", type=int, default=15)
    parser.add_argument("--verifier-timeout", type=float, default=45.0)
    parser.add_argument("--cold-start-epochs", type=int, default=0, help="Stage-1 train-only Cold-Start SFT epochs before GRPO.")
    parser.add_argument("--cold-start-lr", type=float, default=1e-4, help="Stage-1 Cold-Start SFT learning rate.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval", action="store_true", help="Run held-out eval after training.")
    parser.add_argument("--eval-samples", type=int, default=4, help="Samples per op in eval.")
    parser.add_argument("--report", action="store_true", help="Generate HTML report after run.")
    parser.add_argument("--push-hf", action="store_true", help="Run gated HF Hub export.")
    parser.add_argument("--dry-run-hf", action="store_true", help="Dry-run HF card/export only.")
    parser.add_argument("--hf-repo", type=str, default=default_hf_repo)
    return parser


def _make_eval_generate_fn(
    model: Any,
    tokenizer: Any,
    *,
    adapter_enabled: bool,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> Any:
    """Create a flexible eval generator compatible with single-prompt, (prompt, k), and batch calls."""
    import torch

    from kernel_r1.grpo_trainer import (
        _disable_adapter_context,
        _model_device,
        _trim_completion_ids,
        format_prompt_for_model,
    )
    from kernel_r1.schema import KernelTask

    def _to_prompt_text(item: Any) -> str:
        if isinstance(item, KernelTask):
            from kernel_r1.op_bank import build_prompt

            return build_prompt(item)
        return str(item)

    def _sample_one(prompt_text: str, k: int) -> list[str]:
        device = _model_device(model)
        formatted = format_prompt_for_model(tokenizer, prompt_text, enable_thinking=False)
        enc = tokenizer(formatted, return_tensors="pt")
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc.get("attention_mask")
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        else:
            attention_mask = attention_mask.to(device)
        in_len = int(input_ids.shape[1])

        pad_id = getattr(tokenizer, "pad_token_id", None)
        eos_id = getattr(tokenizer, "eos_token_id", None)
        if pad_id is None:
            pad_id = eos_id if eos_id is not None else 0

        model.eval()
        if hasattr(model, "config"):
            model.config.use_cache = True

        def _run_gen() -> list[str]:
            with torch.no_grad():
                seq = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=temperature,
                    top_p=top_p,
                    num_return_sequences=k,
                    pad_token_id=pad_id,
                    eos_token_id=eos_id,
                    use_cache=True,
                )
            out: list[str] = []
            for row in range(int(seq.shape[0])):
                comp = _trim_completion_ids(seq[row, in_len:], eos_id, pad_id)
                out.append(str(tokenizer.decode(comp, skip_special_tokens=True)))
            return out

        if adapter_enabled:
            return _run_gen()
        with _disable_adapter_context(model):
            return _run_gen()

    def _generate(prompt_or_prompts: Any, num_samples: Optional[int] = None, **kwargs: Any) -> Any:
        n = num_samples if num_samples is not None else kwargs.get("n")
        if isinstance(prompt_or_prompts, list):
            k = int(n) if n is not None else 1
            results: list[str] = []
            for item in prompt_or_prompts:
                results.extend(_sample_one(_to_prompt_text(item), k))
            return results
        prompt_text = _to_prompt_text(prompt_or_prompts)
        if n is not None:
            return _sample_one(prompt_text, int(n))
        return _sample_one(prompt_text, 1)[0]

    return _generate


def _run_optional_eval_and_export(
    args: argparse.Namespace,
    config: Any,
    profile: Any,
    summary: Any,
) -> None:
    """Optionally run Lane 3 held-out evaluator, HTML report, and gated HF export."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    results_dir = Path(config.results_dir)
    eval_comp = None

    if args.eval:
        from kernel_r1.evaluator import run_heldout_eval

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        print("[kr1-runner] Loading base + trained LoRA adapter for held-out eval...", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(config.base_model)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"

        use_cuda = torch.cuda.is_available() and profile.sku != "CPU"
        use_bf16 = use_cuda and profile.bf16 and torch.cuda.is_bf16_supported()
        dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_cuda else torch.float32)

        model_kwargs: dict[str, Any] = {}
        if config.load_in_4bit and use_cuda:
            from transformers import BitsAndBytesConfig

            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            )
            model_kwargs["device_map"] = {"": 0}
        else:
            model_kwargs["torch_dtype"] = dtype
            if use_cuda:
                model_kwargs["device_map"] = {"": 0}

        base_model = AutoModelForCausalLM.from_pretrained(config.base_model, **model_kwargs)
        peft_model = PeftModel.from_pretrained(base_model, summary.final_checkpoint_dir)

        base_gen = _make_eval_generate_fn(
            peft_model,
            tokenizer,
            adapter_enabled=False,
            max_new_tokens=config.max_new_tokens,
            temperature=config.temperature,
            top_p=config.top_p,
        )
        trained_gen = _make_eval_generate_fn(
            peft_model,
            tokenizer,
            adapter_enabled=True,
            max_new_tokens=config.max_new_tokens,
            temperature=config.temperature,
            top_p=config.top_p,
        )

        eval_comp = run_heldout_eval(
            base_gen,
            trained_gen,
            num_samples=args.eval_samples,
            out_dir=results_dir,
            model_refs=(config.base_model, summary.final_checkpoint_dir),
        )
        print(
            f"[kr1-runner] Held-out eval complete: "
            f"base pass@1={eval_comp.base.pass_at_1:.3f} -> "
            f"trained pass@1={eval_comp.trained.pass_at_1:.3f} "
            f"(delta={eval_comp.delta_pass_at_1_pp:+.2f} pp)",
            flush=True,
        )

    if args.report or args.eval:
        try:
            from kernel_r1.report import generate_html_report

            out_html = results_dir / "kernel_r1_report.html"
            generate_html_report(
                results_dir / "grpo_train.jsonl",
                results_dir / "reward_hack_attempts.jsonl",
                results_dir / "eval_comparison.json" if (results_dir / "eval_comparison.json").is_file() else None,
                results_dir / "retention_canary.json" if (results_dir / "retention_canary.json").is_file() else None,
                out_html,
            )
            print(f"[kr1-runner] Generated HTML report at {out_html}", flush=True)
        except ImportError as exc:
            print(f"[kr1-runner] Skipping HTML report (Lane 3 module unavailable): {exc}", flush=True)

    if args.push_hf or args.dry_run_hf:
        from kernel_r1.hf_export import export_to_hf
        from kernel_r1.schema import EvalComparison

        if eval_comp is None:
            eval_path = results_dir / "eval_comparison.json"
            if not eval_path.is_file():
                raise RuntimeError(
                    "--push-hf requires held-out evaluation results (pass --eval or provide results/eval_comparison.json)."
                )
            eval_comp = EvalComparison.model_validate_json(eval_path.read_text(encoding="utf-8"))

        if summary.final_retention is None:
            raise RuntimeError("Missing final retention canary result; refusing HF export.")

        export_path = export_to_hf(
            Path(summary.final_checkpoint_dir),
            args.hf_repo,
            eval_comp,
            summary.final_retention,
            train_summary=summary,
            dry_run=bool(args.dry_run_hf),
        )
        print(f"[kr1-runner] HF export complete: {export_path}", flush=True)


def main(argv: Optional[list[str]] = None) -> int:
    pre_repo = Path(__file__).resolve().parents[1]
    parser = build_arg_parser(default_hf_repo=_load_default_hf_repo(pre_repo))
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    os.chdir(repo_root)
    _ensure_repo_on_syspath(repo_root)
    _configure_cache_env(args.cache_dir)

    if not args.no_install:
        _install_missing_deps(include_bitsandbytes=(args.load_in_4bit is not False))

    from kernel_r1.grpo_trainer import run_grpo_training
    from kernel_r1.hw_profile import apply_hw_profile_to_config, detect_hw_profile
    from kernel_r1.schema import GRPOConfig

    profile = detect_hw_profile()
    base_cfg = apply_hw_profile_to_config(GRPOConfig(), profile, override_base_model=True)

    overrides: dict[str, Any] = {
        "output_dir": args.output_dir,
        "results_dir": args.results_dir,
        "total_steps": args.steps,
        "learning_rate": args.lr,
        "kl_beta": args.kl_beta,
        "clip_eps": args.clip_eps,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "pilot_1_step": args.pilot_1_step,
        "save_every": args.save_every,
        "verifier_timeout_s": args.verifier_timeout,
        "seed": args.seed,
    }
    if args.base_model is not None:
        overrides["base_model"] = args.base_model
    if args.group_size is not None:
        overrides["group_size"] = args.group_size
    if args.max_new_tokens is not None:
        overrides["max_new_tokens"] = args.max_new_tokens
    if args.grad_accum is not None:
        overrides["grad_accum"] = args.grad_accum
    if args.lora_r is not None:
        overrides["lora_r"] = args.lora_r
        if args.lora_alpha is None:
            overrides["lora_alpha"] = args.lora_r * 2
    if args.lora_alpha is not None:
        overrides["lora_alpha"] = args.lora_alpha
    if args.load_in_4bit is not None:
        overrides["load_in_4bit"] = args.load_in_4bit

    config = base_cfg.model_copy(update=overrides)

    print(
        f"[kr1-runner] HardwareProfile: sku={profile.sku} gpu={profile.gpu_name!r} "
        f"vram={profile.vram_gib:.1f} GiB bf16={profile.bf16}",
        flush=True,
    )
    print(
        f"[kr1-runner] GRPOConfig: model={config.base_model} steps={config.total_steps} "
        f"G={config.group_size} max_new_tokens={config.max_new_tokens} "
        f"grad_accum={config.grad_accum} lora_r={config.lora_r} "
        f"4bit={config.load_in_4bit} kl_beta={config.kl_beta} "
        f"pilot_1_step={config.pilot_1_step}",
        flush=True,
    )

    summary = run_grpo_training(
        config,
        hw_profile=profile,
        cold_start_epochs=args.cold_start_epochs,
        cold_start_lr=args.cold_start_lr,
    )
    print("[kr1-runner] GRPOTrainSummary:", flush=True)
    print(summary.model_dump_json(indent=2), flush=True)

    if summary.aborted_reason is not None:
        print(f"[kr1-runner] ABORTED: {summary.aborted_reason}", file=sys.stderr, flush=True)
        return 2

    if args.eval or args.report or args.push_hf or args.dry_run_hf:
        _run_optional_eval_and_export(args, config, profile, summary)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
