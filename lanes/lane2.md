# Lane 2 Brief — Live Colab GPU GRPO Trainer, HW Auto-Profiler & Retention Gate (`lane/grpo-colab-trainer`)

Read `AGENTS.md`, `contract/phase0_contract.json`, and `src/kernel_r1/schema.py` first.

## Owned Files (do NOT edit files outside this list)
- `src/kernel_r1/hw_profile.py`
- `src/kernel_r1/retention_gate.py`
- `src/kernel_r1/grpo_trainer.py`
- `scripts/colab_train_runner.py`
- `scripts/launch_colab_grpo.sh`
- `tests/test_grpo_and_retention.py`

## Requirements
1. **`src/kernel_r1/hw_profile.py`:**
   - Export `detect_hw_profile(gpu_name=None, vram_gib=None) -> HardwareProfile` matching `contract/phase0_contract.json`'s `hw_profiles` for `H100`, `G4` (RTX PRO 6000 Blackwell 96GB), `A100`, `L4`, `T4`, plus safe `CPU` fallback for local tests. Auto-detects `torch.cuda.get_device_name(0)` & VRAM when arguments are omitted.

2. **`src/kernel_r1/retention_gate.py`:**
   - Export `get_ifeval_canary_prompts() -> list[CanaryPrompt]`, `score_canary_response(prompt, response)`, and `evaluate_retention_canary(generate_fn, *, label, baseline_pass_rate=None, max_drop_pp=3.0) -> RetentionCanaryResult`.
   - Build **50 diverse, deterministic programmatically verifiable prompts** (exact word/sentence bounds, strict JSON keys & types, exact bullet count, forbidden words, required keywords, uppercase/lowercase section headers, valid Python AST syntax + signature constraints) — zero external judge API needed!
   - Compute `delta_pp` vs `baseline_pass_rate` and set `gate_passed = (delta_pp >= -max_drop_pp)`.

3. **`src/kernel_r1/grpo_trainer.py`:**
   - Export `compute_group_advantages(rewards, eps=1e-6)` and `run_grpo_training(config, *, verifier_fn=None) -> GRPOTrainSummary`.
   - Implement clean, real **GRPO** with `transformers` + `peft` (LoRA on attention+MLP, gradient checkpointing, bf16 or 4-bit NF4 base per `HardwareProfile`), **exact per-token reference KL via `model.disable_adapter()`** (zero duplicate base model VRAM!), clipped surrogate loss (`clip_eps`), group-relative advantages, and optional lazy import of `kernel_r1.op_bank` / `kernel_r1.verifier` (falling back to injected `verifier_fn` in unit tests so Lane 2 is testable independently before merge!).
   - Persist EVERY training step to `results/grpo_train.jsonl`, EVERY caught `HackEvent` (with full candidate completion snippet) to `results/reward_hack_attempts.jsonl`, retention results to `results/retention_canary.json`, and LoRA checkpoints every `save_every` steps.
   - Run Step-0 baseline retention canary, Pilot-1 retention canary at `pilot_1_step` (aborting cleanly with `aborted_reason` if `delta_pp < -3.0 pp`!), and Final retention canary.

4. **`scripts/colab_train_runner.py` & `scripts/launch_colab_grpo.sh`:**
   - `colab_train_runner.py`: Remote entrypoint executed inside a persistent Colab GPU VM (installs missing GPU deps via `uv pip install --system` / `pip`, configures `/content/kr1_cache`, auto-detects `HardwareProfile`, runs `run_grpo_training`, and optionally calls `evaluator` + `hf_export` if `--eval` / `--push-hf` passed).
   - `launch_colab_grpo.sh`: Host driver using our patched `~/.local/bin/colab` CLI (`colab new -s kernel-r1 --gpu H100,G4,A100,L4`, `colab ssh` / `colab upload`, `colab exec -s kernel-r1 --timeout 0`, periodic checkpoint/results download to `results/` + `checkpoints/`, and a clean `trap` warning/stop option so no VM leaks!). Do NOT spin up a long training run in Lane 2 yet — Wave 2 will launch the real GPU training run right after Lanes 1–3 merge onto `main`!

5. **Verification:**
   - Write comprehensive CPU tests in `tests/test_grpo_and_retention.py` covering `detect_hw_profile` (all SKUs), all 50 IFEval canary verifiers (both passing and failing responses), `compute_group_advantages` (including constant-reward zero-std edge case), and a tiny-dummy-model GRPO loss/KL step test + `launch_colab_grpo.sh` syntax (`bash -n`).
   - Run `pytest -q` locally and commit cleanly on `lane/grpo-colab-trainer`.
