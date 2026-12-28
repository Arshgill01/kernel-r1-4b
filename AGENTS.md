# AGENTS.md — Kernel-R1-4B Multi-Lane Engineering Contract

## Hard Invariants (All Lanes)
1. **No synthetic results dressed as real GPU/model data.** Unit tests may use tiny deterministic fixtures/dummy models inside `tests/`, but `results/*.jsonl` / `results/*.json` must ONLY hold real measured outputs from live GPU execution (`is_synthetic: false`), and `hf_export.py` MUST refuse to push any run lacking real GPU provenance.
2. **Strict file ownership (zero merge conflicts across lanes):**
   - **Shared immutable base (do NOT modify in Wave-1 lanes unless strictly required):**
     - `contract/phase0_contract.json`
     - `src/kernel_r1/schema.py`
     - `src/kernel_r1/__init__.py`
     - `pyproject.toml`, `README.md`, `AGENTS.md`
   - **Lane 1 (`lane/op-bank-and-verifier`):**
     - Owns: `src/kernel_r1/op_bank.py`, `src/kernel_r1/verifier.py`, `tests/test_op_bank_and_verifier.py`
   - **Lane 2 (`lane/grpo-colab-trainer`):**
     - Owns: `src/kernel_r1/hw_profile.py`, `src/kernel_r1/retention_gate.py`, `src/kernel_r1/grpo_trainer.py`, `scripts/colab_train_runner.py`, `scripts/launch_colab_grpo.sh`, `tests/test_grpo_and_retention.py`
   - **Lane 3 (`lane/eval-benchmark-and-report`):**
     - Owns: `src/kernel_r1/evaluator.py`, `src/kernel_r1/hf_export.py`, `src/kernel_r1/report.py`, `tests/test_eval_and_report.py`
3. **Local machine constraint:** This Mac is an **8 GB M1 Air** with limited disk space. Do NOT download 4B checkpoints or run heavy torch training locally on macOS. Keep local unit tests fast, CPU-only, and lightweight. All real GPU verification and training run on Colab Ultra via `colab` CLI.
4. **Colab CLI protocol (already configured & verified on this Mac):**
   - `~/.local/bin/colab` is patched with Public API (`colaboratory.googleapis.com` async LRO, `use_public_api: true`, `quota_project: gen-lang-client-0978689970`) and `--gpu H100,G4,A100,L4` priority fallback.
   - **NEVER** touch `gcloud` configs or run `gcloud auth application-default login` (default `oauth2` keyring for `arshgill6120@gmail.com` already works).
   - **NEVER** rapidly allocate/teardown scarce GPUs in a loop (Google enforces a ~5–15 min cooldown after tearing down a paid GPU). Always reuse ONE named session (`colab new -s <name> --gpu H100,G4,A100,L4`), pass `--timeout 0` for long runs, and **always** `colab stop -s <name>` when finished so 0 VMs leak.
   - Use `--config /tmp/<lane>-colab.json` if running an isolated Colab session so parallel lanes never overwrite each other's `sessions.json`.

## Cross-Lane Frozen Python Interfaces

All lanes MUST adhere to these exact function signatures and data models in `src/kernel_r1/schema.py`:

### Lane 1 exports (`kernel_r1.op_bank` & `kernel_r1.verifier`)
- `kernel_r1.op_bank`:
  - `get_op_bank() -> list[KernelTask]` (returns all 36 tasks: 24 `split="train"`, 12 `split="eval"`)
  - `get_tasks(split: Literal["train", "eval", "all"] = "all") -> list[KernelTask]`
  - `get_task_by_id(task_id: str) -> KernelTask`
  - `build_prompt(task: KernelTask) -> str` (canonical prompt instructing the model to emit a single ```python ... ``` block defining `def kernel_fn(*inputs): ...` using `@triton.jit` or custom CUDA/PyTorch kernel without forbidden shortcuts)
- `kernel_r1.verifier`:
  - `extract_code_block(completion: str) -> Optional[str]`
  - `static_anti_cheat_audit(code: str, task: KernelTask) -> list[HackEvent]`
  - `compute_reward(compiled: bool, correct: bool, speedup_eager: Optional[float], speedup_compile: Optional[float], hack_events: list[HackEvent]) -> float`
  - `verify_candidate(task: KernelTask, completion: str, *, device: str = "cuda", timeout_s: float = 25.0, warmup: int = 5, repeats: int = 20, benchmark_compile: bool = True, step: Optional[int] = None) -> VerifyResult`
    (MUST isolate candidate execution in a spawned subprocess with hard wall-clock timeout and L2 cache eviction before timing on CUDA.)

### Lane 2 exports (`kernel_r1.hw_profile`, `kernel_r1.retention_gate`, `kernel_r1.grpo_trainer`)
- `kernel_r1.hw_profile`:
  - `detect_hw_profile(gpu_name: Optional[str] = None, vram_gib: Optional[float] = None) -> HardwareProfile`
- `kernel_r1.retention_gate`:
  - `get_ifeval_canary_prompts() -> list[CanaryPrompt]` (50 deterministic programmatically verifiable prompts)
  - `score_canary_response(prompt: CanaryPrompt, response: str) -> tuple[bool, list[str]]`
  - `evaluate_retention_canary(generate_fn: Callable[[list[str]], list[str]], *, label: str, baseline_pass_rate: Optional[float] = None, max_drop_pp: float = 3.0) -> RetentionCanaryResult`
- `kernel_r1.grpo_trainer`:
  - `compute_group_advantages(rewards: list[float], eps: float = 1e-6) -> list[float]`
  - `run_grpo_training(config: GRPOConfig, *, verifier_fn: Optional[Callable[..., VerifyResult]] = None) -> GRPOTrainSummary`

### Lane 3 exports (`kernel_r1.evaluator`, `kernel_r1.hf_export`, `kernel_r1.report`)
- `kernel_r1.evaluator`:
  - `estimate_pass_at_k(n: int, c: int, k: int) -> float` (exact unbiased Chen et al. formula)
  - `run_heldout_eval(base_generate_fn, trained_generate_fn, *, tasks: Optional[list[KernelTask]] = None, verifier_fn=None, num_samples: int = 4, out_dir: Path = Path("results")) -> EvalComparison`
- `kernel_r1.hf_export`:
  - `validate_export_gate(eval_comp: EvalComparison, retention: RetentionCanaryResult) -> tuple[bool, list[str]]`
  - `build_model_card(eval_comp: EvalComparison, retention: RetentionCanaryResult, train_summary: Optional[GRPOTrainSummary] = None) -> str`
  - `export_to_hf(adapter_dir: Path, repo_id: str, eval_comp: EvalComparison, retention: RetentionCanaryResult, *, train_summary: Optional[GRPOTrainSummary] = None, dry_run: bool = False) -> Path`
- `kernel_r1.report`:
  - `generate_html_report(train_jsonl: Optional[Path], hack_jsonl: Optional[Path], eval_json: Optional[Path], retention_json: Optional[Path], out_html: Path) -> Path`
