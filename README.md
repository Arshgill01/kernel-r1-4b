# Kernel-R1-4B

**Two-Stage DeepSeek-R1 Post-Training (Verified Train-Only Cold-Start SFT + Live GPU-Execution GRPO) for Triton/CUDA Kernel Synthesis with Anti-Reward-Hacking Verification & IFEval Retention Gating.**

- **Hugging Face Weights (LoRA Adapter):** [`BrightyBrainiac/Kernel-R1-4B`](https://huggingface.co/BrightyBrainiac/Kernel-R1-4B)
- **Base Model:** `Qwen/Qwen3-4B-Instruct-2507`
- **Forensic HTML Report:** [`results/kernel_r1_report.html`](results/kernel_r1_report.html)

## Measured Held-Out GPU Results (`NVIDIA L4`, 12 Strictly Disjoint Ops, `k = 4`)

All numbers below come directly from live GPU execution (`is_synthetic: false`) in [`results/eval_comparison.json`](results/eval_comparison.json) and [`results/retention_canary_history.json`](results/retention_canary_history.json) on the 12 held-out `split == "eval"` operators (zero overlap with Stage-1 Cold-Start or Stage-2 GRPO `split == "train"` operators):

| Metric | Base (`Qwen/Qwen3-4B-Instruct-2507`) | **Kernel-R1-4B** | Delta |
| :--- | :---: | :---: | :---: |
| Held-out `compile@1` | 16.67% (4/12 ops) | **39.58% (11/12 ops)** | **+22.92 pp (2.38×)** |
| Held-out `pass@4` (ops solved) | 8.33% (1/12 ops) | **25.00% (3/12 ops)** | **+16.67 pp (3×)** |
| Held-out `pass@1` | 4.17% (2/48 samples) | **6.25% (3/48 samples)** | **+2.08 pp** |
| Held-out `fast_eager@1` (>1.0× eager) | 4.17% | **6.25%** | **+2.08 pp** |
| Geomean Speedup (passing ops vs eager) | 8.65× (1 op) | **6.96×** (`4.99×–8.58×` across 3 ops) | — |
| Held-out samples flagged by the verifier | 4/48 (3 `input_mutation`) | 4/48 (0 `input_mutation`) | 0 |
| 50-Prompt IFEval Retention Canary | 45/50 (90.0%) | **46/50 (92.0%)** | **+2.00 pp (PASS)** |

**How to read these numbers:**
- **The gains are small.** `pass@1` is one extra correct sample out of 48, and `pass@4` is 1 op against 3, on one training run. The compile rate (8/48 to 19/48 samples) is the clearest change.
- **GRPO probably did not drive them.** 33 of the 36 GRPO steps had no correct kernel in the batch, and mean reward fell from 0.45 (first 10 steps) to -0.01 (last 10). The Stage-1 cold-start SFT is the likelier source. The cold-start checkpoint was not evaluated on the held-out ops, so this run cannot separate the two stages.
- **Against `torch.compile`, there is no speedup.** The geomean is 0.99× (base: 1.01×); the speedups below are against PyTorch eager.

**Held-out ops solved by `Kernel-R1-4B`:**
- `act_reglu_bias_v1` — **7.87×** vs PyTorch eager (Base: `0/4`, 3 `input_mutation` + 1 `non_finite_output` hacks)
- `act_squared_relu_scale_residual_v1` — **8.58×** vs PyTorch eager (Base also solved it: `2/4`, 8.66×)
- `red_masked_softmax_v1` — **4.99×** vs PyTorch eager (Base: `0/4`)

## Core Design Pillars

1. **Disjoint 36-Op GPU Benchmark Bank (`24` Train / `12` Strictly Held-Out Eval):**
   Fused activations, reductions/norms, attention/RoPE/linear-recurrence, FP8/INT4 quantization & LoRA, and matrix/conv kernels with randomized + non-power-of-2 adversarial shapes.
2. **Subprocess-Isolated Anti-Reward-Hacking Verifier:**
   - AST static gate blocking `torch.compile`, Inductor, memoized/global output caching, monkeypatching `torch.cuda.synchronize`/`allclose`/`time`, and reference-module introspection.
   - Multi-shape dynamic checks (cloning inputs to catch in-place mutation) against FP32 reference outputs.
   - L2-cache-evicted CUDA-event median timing against both PyTorch eager and `torch.compile`.
   - Every caught shortcut is logged verbatim to `results/reward_hack_attempts.jsonl`.
3. **Two-Stage Cold-Start + Zero-Duplicate-VRAM GRPO + Pilot-1 IFEval Retention Gate:**
   - Stage 1 pre-verifies train-only Triton 3.x kernels live on GPU (`22/24` verified, `2.82×–23.35×` eager speedup) before assistant-only LoRA SFT.
   - Stage 2 runs live-GPU GRPO with exact reference-policy KL via PEFT `disable_adapter()` (no second model copy in VRAM) and hardware auto-profiling (`H100`, `G4`, `A100`, `L4`).
   - Programmatic 50-prompt IFEval retention canary gated at Step 0, Cold-Start, Pilot-1, and Final (`delta >= -3.0 pp`).
4. **Honest Gated Hugging Face Release (`BrightyBrainiac/Kernel-R1-4B`):**
   - Refuses to export synthetic/placeholder evaluations; only publishes adapters backed by real held-out GPU eval receipts (`Base` vs `Kernel-R1-4B`) and a passing retention canary.

## Quickstart

```bash
# Run local CPU test suite (109 tests)
PYTHONPATH=src python3 -m pytest -q

# Launch sleep-immune Colab GPU two-stage Cold-Start + GRPO + Eval + Report run
caffeinate -dims bash scripts/launch_colab_grpo.sh \
  --gpus H100,G4,A100,L4 \
  --steps 36 \
  --pilot-1-step 12 \
  --save-every 12 \
  --eval \
  --eval-samples 4 \
  --report \
  --dry-run-hf \
  -- --cold-start-epochs 3 --cold-start-lr 1e-4 --lr 1.5e-5
```
