# Lane 3 Brief — Held-Out Evaluator, Reward-Hack Forensics, HF Exporter & Report (`lane/eval-benchmark-and-report`)

Read `AGENTS.md`, `contract/phase0_contract.json`, and `src/kernel_r1/schema.py` first.

## Owned Files (do NOT edit files outside this list)
- `src/kernel_r1/evaluator.py`
- `src/kernel_r1/hf_export.py`
- `src/kernel_r1/report.py`
- `tests/test_eval_and_report.py`

## Requirements
1. **`src/kernel_r1/evaluator.py`:**
   - Export `estimate_pass_at_k(n, c, k) -> float` (exact unbiased Chen et al. combinatorial estimator: `1.0 - comb(n - c, k) / comb(n, k)` when `n - c >= k` else `1.0`, validating `1 <= k <= n`).
   - Export `run_heldout_eval(base_generate_fn, trained_generate_fn, *, tasks=None, verifier_fn=None, num_samples=4, out_dir=Path("results"), model_refs=("Qwen/Qwen3-4B", "checkpoints/kernel-r1-4b"), is_synthetic=False) -> EvalComparison`.
   - Evaluate strictly on `split == "eval"` tasks (refuse if any `split == "train"` task is passed!).
   - Compute `compile@1`, `pass@1`, `pass@k`, `fast_eager@1` (`speedup_eager > 1.0`), `fast_compile@1` (`speedup_compile > 1.0`), geometric-mean speedup over correct kernels, `hack_attempt_rate`, and per-category `hack_taxonomy`.
   - Write `out_dir/eval_comparison.json` and per-sample receipts `out_dir/eval_samples.jsonl` (with exact git SHA + UTC timestamp + GPU device name).

2. **`src/kernel_r1/hf_export.py`:**
   - Export `validate_export_gate(eval_comp, retention) -> tuple[bool, list[str]]`, `build_model_card(eval_comp, retention, train_summary=None) -> str`, and `export_to_hf(adapter_dir, repo_id, eval_comp, retention, *, train_summary=None, dry_run=False) -> Path`.
   - **Strict Publication Gate:** `validate_export_gate` MUST return `(False, reasons)` and `export_to_hf` MUST raise `ValueError` (unless `dry_run=True` for card preview) if ANY of the following fail:
     - `eval_comp.is_synthetic` is `True`
     - `eval_comp.trained.num_tasks < 12`
     - `retention.gate_passed` is `False`
     - `eval_comp.trained.pass_at_1 <= eval_comp.base.pass_at_1` AND `eval_comp.trained.fast_eager_at_1 <= eval_comp.base.fast_eager_at_1` (no measured gain over base)
     - Missing `gpu_name` or `"CPU"`-only eval.
   - `build_model_card` generates a sharp, honest Hugging Face `README.md` with YAML frontmatter (`base_model`, `tags: [triton, cuda, grpo, rl, kernel-optimization]`), real Base vs Trained table, retention canary delta, anti-cheat verifier methodology, caught reward-hacking taxonomy, and explicit limitations.

3. **`src/kernel_r1/report.py`:**
   - Export `generate_html_report(train_jsonl, hack_jsonl, eval_json, retention_json, out_html) -> Path`.
   - Produce a self-contained, zero-CDN, Swiss-editorial HTML + inline SVG report (`--font-sans`/`--font-mono`, crisp dark/light adaptive palette, zero AI slop) containing:
     1. Executive telemetry strip (GPU SKU, Base vs Kernel-R1-4B `pass@1` & `fast_eager@1`, geomean speedup, IFEval delta, caught hack count).
     2. Inline SVG GRPO training curves (`mean_reward`, `compile_rate`, `correct_rate`, `hack_rate` vs step).
     3. Inline SVG Held-Out per-op speedup bar comparison (`Base` vs `Kernel-R1-4B`).
     4. Reward-Hacking Forensic Autopsy section (category breakdown + verbatim caught code snippets from `hack_jsonl`).
     5. IFEval Retention Canary table (per-category pass rate before vs after).
   - Must degrade gracefully if `train_jsonl` or `hack_jsonl` is empty/missing (showing explicit `"Not yet recorded"` callouts, NEVER fabricating numbers!).

4. **Verification:**
   - Write comprehensive tests in `tests/test_eval_and_report.py` covering `estimate_pass_at_k` edge cases, train-leak rejection in `run_heldout_eval`, `validate_export_gate` refusing synthetic/regressed/failed-retention runs, model card generation, and HTML report generation with valid SVG elements.
   - Run `pytest -q` locally and commit cleanly on `lane/eval-benchmark-and-report`.
