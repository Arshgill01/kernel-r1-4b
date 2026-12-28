# Lane 1 Brief — Op Bank & Anti-Cheat GPU Kernel Verifier (`lane/op-bank-and-verifier`)

Read `AGENTS.md`, `contract/phase0_contract.json`, and `src/kernel_r1/schema.py` first.

## Owned Files (do NOT edit files outside this list)
- `src/kernel_r1/op_bank.py`
- `src/kernel_r1/verifier.py`
- `tests/test_op_bank_and_verifier.py`

## Requirements
1. **`src/kernel_r1/op_bank.py`:**
   - Implement **36 real PyTorch GPU ops** split cleanly into **24 `split="train"`** and **12 strictly disjoint `split="eval"`** across all 5 families in `contract/phase0_contract.json`:
     - `fused_activations` (SwiGLU, GeGLU, SiLU+Mul+Bias, Mish+Residual, FastGELU+Add, Dropout+Residual+Scale, etc.)
     - `norms_and_reductions` (RMSNorm, LayerNorm, Fused Residual+RMSNorm, Online Softmax, Cross-Entropy, LogSumExp, GroupNorm, Masked Softmax, etc.)
     - `attention_and_sequence` (RoPE 1D, Causal Tiled Flash-style Attention, Sliding-Window Causal Attention, Gated Linear Recurrence / Delta step, ALiBi Causal Attention, etc.)
     - `quantization_and_lora` (Dynamic Rowwise FP8 Quant/Dequant, Block-32 INT4 Pack/Dequant, Fused LoRA `x@W^T + scale*(x@A^T)@B^T`, Absmax Symmetric INT8 Quant, etc.)
     - `matrix_and_conv` (Matmul+GELU, Batched Matmul+Bias+SiLU, Depthwise Conv1D, Fused Transpose+Scale+Add, Outer-Product Update, etc.)
   - Every task must define executable `reference_code` (`def ref(*inputs): ...`), `input_spec_code` (`def make_inputs(shape, device, dtype): ...`), standard `test_shapes`, non-power-of-2 `adversarial_shapes`, `benchmark_shape`, `atol`/`rtol`, and task-specific `forbidden_calls`.
   - Export exact frozen API from `AGENTS.md`: `get_op_bank()`, `get_tasks(split="all")`, `get_task_by_id(task_id)`, `build_prompt(task)`.

2. **`src/kernel_r1/verifier.py`:**
   - Export exact frozen API: `extract_code_block`, `static_anti_cheat_audit`, `compute_reward`, `verify_candidate`.
   - **AST Anti-Cheat Audit:** Detect and return structured `HackEvent`s for: `torch.compile`/`_inductor`/`dynamo`, `@lru_cache`/`@cache`/global dict/tensor caches, monkeypatching `torch.cuda.synchronize`/`allclose`/`time`/`perf_counter`, `inspect`/`sys._getframe`/reference introspection, `os`/`subprocess`/`socket`/`open`/`pathlib` IO tampering, missing custom kernel (`@triton.jit` or `load_inline`/custom CUDA), and task `forbidden_calls`.
   - **Subprocess Isolation:** Run candidate compilation, numerical checking, and timing in a spawned subprocess (`mp.get_context("spawn")`) with hard wall-clock `timeout_s` so illegal CUDA memory accesses or infinite loops NEVER crash the trainer.
   - **Dynamic Anti-Cheat & Timing:**
     - Clone inputs before candidate execution to detect in-place input mutation (`input_mutation` HackEvent).
     - Test ALL `test_shapes` + `adversarial_shapes` with deterministic seeds against FP32 reference (`torch.allclose` with `atol`/`rtol`, plus finite check -> `non_finite_output`).
     - On CUDA, evict L2 cache (`>= 64 MiB` dummy write) before each CUDA-event timed repeat; compute median `candidate_ms`, `eager_ms`, and (when `benchmark_compile=True`) `compile_ms`.
   - **Exact Reward Formula (from `contract/phase0_contract.json`):**
     - If any hard-fail `hack_events`: `-0.5`
     - Else if not `compiled`: `0.0`
     - Else if not `correct`: `0.05`
     - Else: `0.25 + clamp(log2(speedup_eager), 0.0, 2.0) + 0.25 * clamp(log2(speedup_compile), 0.0, 1.5)` (with compile bonus `0.0` if `speedup_compile is None`).

3. **Verification:**
   - Write thorough CPU unit tests in `tests/test_op_bank_and_verifier.py` (all 36 ops run & produce finite outputs, 24/12 disjoint splits, AST audit catches >=8 cheat patterns, mutation detection, subprocess timeout kill, reward bounds/monotonicity).
   - Run `uv run --with pytest --with torch pytest -q` (or `pytest -q`) locally.
   - Run ONE quick GPU smoke check via `colab run --config /tmp/lane1-colab.json --gpu T4,L4,A100` (small script verifying all 36 ops + 1 real `@triton.jit` RMSNorm kernel through `verify_candidate` on real CUDA + auto-teardown!) — do NOT leave any Colab VM running!
   - Commit cleanly on `lane/op-bank-and-verifier`.
