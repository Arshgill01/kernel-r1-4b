# Kernel-R1-4B

**Live GPU-Execution GRPO for Triton/CUDA Kernel Synthesis with Anti-Reward-Hacking Verification & IFEval Retention Gating.**

Instead of static microbenchmarking or off-policy teacher SFT (which collapses general instruction-following capability), **Kernel-R1-4B** trains a compact open 4B coding model (`Qwen/Qwen3-4B`, LoRA `r=32`) via **Group Relative Policy Optimization (GRPO)** where every rollout is compiled and timed live on a Colab Ultra GPU (`H100` / `G4 Blackwell` / `A100` / `L4`) inside a subprocess-isolated anti-cheat verifier.

## Core Design Pillars

1. **Disjoint 36-Op GPU Benchmark Bank (`24` Train / `12` Strictly Held-Out Eval):**
   Fused activations, reductions/norms, attention/RoPE/linear-recurrence, FP8/INT4 quantization & LoRA, and matrix/conv kernels with randomized + non-power-of-2 adversarial shapes.
2. **Subprocess-Isolated Anti-Reward-Hacking Verifier:**
   - AST static gate blocking `torch.compile`, Inductor, memoized/global output caching, monkeypatching `torch.cuda.synchronize`/`allclose`/`time`, and reference-module introspection.
   - Multi-shape dynamic checks (cloning inputs to catch in-place mutation) against FP32 reference outputs.
   - L2-cache-evicted CUDA-event median timing against both PyTorch eager and `torch.compile`.
   - Every caught shortcut is logged verbatim to `results/reward_hack_attempts.jsonl`.
3. **Zero-Duplicate-VRAM GRPO + Pilot-1 IFEval Retention Gate:**
   - Exact reference-policy KL penalty computed via PEFT `disable_adapter()` (no second model copy in VRAM).
   - Auto-adapts batch size, group size `G`, and optional 4-bit base quantization to the allocated Colab GPU (`H100 80GB`, `G4 96GB`, `A100 40GB`, `L4 23GB`).
   - Programmatic 50-prompt IFEval retention canary checked at Step 0, Pilot-1, and Final (`delta >= -3.0 pp` gate).
4. **Honest Gated Hugging Face Release (`BrightyBrainiac/Kernel-R1-4B`):**
   - Refuses to export synthetic/placeholder evaluations; only publishes adapters backed by real held-out GPU eval receipts (`Base` vs `Kernel-R1-4B`) and a passing retention canary.

## Quickstart

```bash
# Run local CPU test suite
PYTHONPATH=src pytest -q

# Launch persistent Colab GPU GRPO run (Public API + automatic GPU fallback)
bash scripts/launch_colab_grpo.sh --gpus H100,G4,A100,L4 --steps 60
```
