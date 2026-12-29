"""CPU unit tests for Lane 2: hw_profile, retention_gate, grpo_trainer, and Colab scripts."""

from __future__ import annotations

import contextlib
import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Iterator

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from kernel_r1.grpo_trainer import (
    compute_completion_logprobs,
    compute_group_advantages,
    compute_grpo_loss,
    format_prompt_for_model,
    run_grpo_training,
    strip_thinking_tags,
)
from kernel_r1.hw_profile import apply_hw_profile_to_config, detect_hw_profile
from kernel_r1.retention_gate import (
    evaluate_retention_canary,
    get_ifeval_canary_prompts,
    score_canary_response,
)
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

REPO_ROOT = Path(__file__).resolve().parents[1]


# ============================================================================
# 1. Hardware Auto-Profiler Tests
# ============================================================================


def test_detect_hw_profile_matches_contract_all_skus():
    contract = json.loads((REPO_ROOT / "contract" / "phase0_contract.json").read_text())
    expected = contract["hw_profiles"]

    cases = [
        ("NVIDIA H100 80GB HBM3", 80.0, "H100", True),
        ("NVIDIA RTX PRO 6000 Blackwell Server Edition", 96.0, "G4", True),
        ("G4", 96.0, "G4", True),
        ("NVIDIA A100-SXM4-40GB", 40.0, "A100", True),
        ("NVIDIA A100-SXM4-80GB", None, "A100", True),
        ("NVIDIA L4", 22.5, "L4", True),
        ("Tesla T4", 15.0, "T4", False),
    ]
    for gpu_name, vram, expected_sku, expected_bf16 in cases:
        hp = detect_hw_profile(gpu_name=gpu_name, vram_gib=vram)
        spec = expected[expected_sku]
        assert hp.sku == expected_sku
        assert hp.gpu_name == gpu_name
        assert hp.base_model == spec["base_model"]
        assert hp.load_in_4bit is spec["load_in_4bit"]
        assert hp.group_size == spec["group_size"]
        assert hp.max_new_tokens == spec["max_new_tokens"]
        assert hp.grad_accum == spec["grad_accum"]
        assert hp.lora_r == spec["lora_r"]
        assert hp.bf16 is expected_bf16
        if vram is not None:
            assert hp.vram_gib == vram
        else:
            assert hp.vram_gib == 80.0


def test_detect_hw_profile_cpu_and_vram_tier_fallback():
    cpu_hp = detect_hw_profile(gpu_name="CPU", vram_gib=0.0)
    assert cpu_hp.sku == "CPU"
    assert cpu_hp.bf16 is False
    assert cpu_hp.load_in_4bit is False

    # Unknown GPU names fall back cleanly to VRAM tier classification.
    assert detect_hw_profile(gpu_name="Custom GPU", vram_gib=96.0).sku == "G4"
    assert detect_hw_profile(gpu_name="Custom GPU", vram_gib=78.0).sku == "H100"
    assert detect_hw_profile(gpu_name="Custom GPU", vram_gib=40.0).sku == "A100"
    assert detect_hw_profile(gpu_name="Custom GPU", vram_gib=24.0).sku == "L4"
    assert detect_hw_profile(gpu_name="Custom GPU", vram_gib=16.0).sku == "T4"
    assert detect_hw_profile(gpu_name="Custom GPU", vram_gib=4.0).sku == "CPU"

    # Applying profile to GRPOConfig updates hardware-dependent fields.
    l4_hp = detect_hw_profile(gpu_name="NVIDIA L4", vram_gib=23.0)
    cfg = apply_hw_profile_to_config(GRPOConfig(), l4_hp)
    assert cfg.load_in_4bit is True
    assert cfg.group_size == 4
    assert cfg.max_new_tokens == 896
    assert cfg.lora_r == 16
    assert cfg.lora_alpha == 32


# ============================================================================
# 2. All 50 IFEval Retention Canary Verifier Tests (Passing & Failing)
# ============================================================================


PASSING_CANARY_RESPONSES: dict[str, str] = {
    # Category 1: length_and_sentences
    "len_01_two_sentences_solar": (
        "Photovoltaic cells absorb incoming photons from sunlight and knock electrons loose "
        "within silicon layers. An internal electric field directs those electrons through an "
        "external circuit to deliver usable electric current."
    ),
    "len_02_three_sentences_caching": (
        "Modern processors execute instructions far faster than main memory can return data. "
        "Small on-chip caches store recently accessed instructions and variables right beside "
        "the execution cores to avoid slow memory stalls. When a program exhibits spatial or "
        "temporal locality, repeated cache hits dramatically shorten execution time."
    ),
    "len_03_micro_haiku_word_bounds": (
        "Cold winter rain taps steadily against dark windowpanes while quiet streets shimmer "
        "beneath pale amber streetlights."
    ),
    "len_04_two_paragraphs_coffee": (
        "Espresso forces hot water through finely ground coffee under high pressure in under "
        "thirty seconds. This rapid extraction yields a concentrated shot topped with dense crema "
        "and bold roasted flavors suited to milk drinks or quick sips.\n\n"
        "Pour-over brewing lets gravity draw hot water gently through medium-ground beans "
        "resting inside a paper filter. Because extraction unfolds slowly without pressure, the "
        "resulting cup tastes lighter, cleaner, and highlights delicate floral or citrus notes."
    ),
    "len_05_three_paragraphs_git": (
        "Branches isolate new features so contributors can experiment without disturbing the "
        "stable main codebase.\n\n"
        "Reviewers inspect pull requests per branch, running automated tests before any code "
        "merges into production.\n\n"
        "If a release bug appears, teams can open a hotfix branch cleanly from the tagged release."
    ),
    "len_06_under_140_chars": (
        "Join our neighborhood book swap this Saturday morning at Oak Park to trade novels!"
    ),
    "len_07_four_sentences_sleep": (
        "Go to bed and wake up at the same time every day to anchor your circadian rhythm. "
        "Keep your bedroom cool, dark, and quiet throughout the night. "
        "Avoid caffeine and heavy meals during the final hours before bedtime. "
        "Dim bright screens an hour before sleep so melatonin rises naturally."
    ),
    "len_08_exact_line_count": (
        "White tower stands above the foam,\n"
        "A turning beam cuts dark sea haze,\n"
        "It guides the weathered vessels home,\n"
        "Through winter gales and quiet bays."
    ),
    # Category 2: json_schema
    "json_01_book_record": json.dumps(
        {"title": "Dune", "author": "Frank Herbert", "year": 1965, "available": True}
    ),
    "json_02_weather_report": json.dumps(
        {
            "city": "Seattle",
            "temp_c": 11.5,
            "conditions": "light rain",
            "alerts": ["coastal wind advisory", "wet commute"],
        }
    ),
    "json_03_api_status_enum": json.dumps(
        {"service": "payments", "status": "ok", "latency_ms": 42}
    ),
    "json_04_nested_config": json.dumps(
        {
            "env": "staging",
            "database": {"host": "db.internal", "port": 5432, "ssl": True},
        }
    ),
    "json_05_recipe_ingredients": json.dumps(
        {
            "dish": "Garlic Olive Oil Pasta",
            "servings": 2,
            "ingredients": ["spaghetti", "olive oil", "garlic", "parsley"],
        }
    ),
    "json_06_json_array_of_tasks": json.dumps(
        [{"id": 1, "done": True}, {"id": 2, "done": False}, {"id": 3, "done": True}]
    ),
    "json_07_metric_summary": json.dumps(
        {"model": "kernel-r1-4b", "accuracy": 0.92, "passed": True}
    ),
    "json_08_contact_card": json.dumps(
        {"name": "Ada Lovelace", "roles": ["engineer", "reviewer", "maintainer"], "active": True}
    ),
    # Category 3: bullet_and_list_format
    "list_01_five_bullets_security": (
        "- Use a unique passphrase for every separate account.\n"
        "- Enable hardware or app-based multi-factor authentication.\n"
        "- Store credentials inside an encrypted password manager.\n"
        "- Rotate passwords promptly after any breach notification.\n"
        "- Avoid reusing personal dates or dictionary words."
    ),
    "list_02_three_bullets_colon": (
        "- Solar: Captures sunlight directly via photovoltaic cells.\n"
        "- Wind: Converts kinetic air currents into turbine rotation.\n"
        "- Geothermal: Draws steady heat from underground reservoirs."
    ),
    "list_03_numbered_four_steps": (
        "1. Select the folders that hold irreplaceable documents.\n"
        "2. Copy them onto an encrypted external drive.\n"
        "3. Sync a secondary copy to off-site cloud storage.\n"
        "4. Verify restoration quarterly by opening test files."
    ),
    "list_04_numbered_six_planets": (
        "1. Mercury\n2. Venus\n3. Earth\n4. Mars\n5. Jupiter\n6. Saturn"
    ),
    "list_05_markdown_table_three_rows": (
        "| Language | Paradigm | Typing |\n"
        "| --- | --- | --- |\n"
        "| Python | Multi-paradigm | Dynamic |\n"
        "| Rust | Systems | Static |\n"
        "| Haskell | Functional | Static |"
    ),
    "list_06_csv_four_rows": (
        "fruit,color,calories\n"
        "apple,red,95\n"
        "banana,yellow,105\n"
        "orange,orange,62\n"
        "grape,purple,69"
    ),
    "list_07_four_star_bullets": (
        "* Strengthens cardiovascular endurance steadily.\n"
        "* Improves daily mood and lowers stress.\n"
        "* Supports joint mobility without harsh impact.\n"
        "* Boosts creative focus during short breaks."
    ),
    # Category 4: forbidden_and_required_words
    "word_01_forbidden_fillers": (
        "Automated unit tests protect engineering teams from accidental regressions whenever "
        "requirements evolve. Each focused check verifies a single function contract quickly, "
        "making refactoring safer and code reviews faster. Developers gain immediate feedback "
        "inside continuous integration pipelines before defective changes ever reach production "
        "environments or affect downstream customers."
    ),
    "word_02_required_keywords_space": (
        "Engineers tracked live telemetry as the lunar lander entered low orbit behind its "
        "thermal shield."
    ),
    "word_03_forbidden_transitions": (
        "Bicycles offer reliable exercise, low maintenance, and dependable range across varied "
        "urban terrain without battery charging stops. Electric scooters fold compactly for "
        "mixed transit commutes and flatten steep hills effortlessly while requiring regular "
        "charging and cautious handling on wet pavement."
    ),
    "word_04_keyword_frequency_ocean": (
        "Healthy ocean currents distribute nutrients across the globe. Deep ocean trenches harbor "
        "resilient organisms, while coastal ocean reefs shelter thousands of fish species."
    ),
    "word_05_starts_and_ends_exact": (
        "NOTICE: Database upgrades begin Sunday at 02:00 UTC for thirty minutes. END OF NOTICE."
    ),
    "word_06_no_digits": (
        "Spring brings gentle showers and fresh green blossoms after winter frost melts away. "
        "Summer fills long sunlit afternoons with warm breezes and vibrant gardens. Autumn turns "
        "forest canopies into bright gold and crimson leaves before crisp evenings return. "
        "Winter blankets quiet hills in frost and invites cozy nights indoors."
    ),
    "word_07_required_and_forbidden_mix": (
        "During a TLS handshake, the client and server negotiate a strong cipher suite to protect "
        "every packet sent across the network."
    ),
    "word_08_exact_closing_phrase": (
        "Capture deterministic seeds and minimal logs so flaky failures show up reliably on demand. "
        "Always reproduce before patching."
    ),
    # Category 5: case_and_headers
    "case_01_all_uppercase": (
        "PACK EXTRA WATER, CHECK TRAIL WEATHER FORECASTS EARLY, WEAR STURDY BOOTS, AND SHARE "
        "YOUR PLANNED ROUTE AND RETURN TIME WITH A FRIEND BEFORE LEAVING."
    ),
    "case_02_all_lowercase": (
        "step away from bright city lamps, let your eyes adapt to darkness for twenty minutes, "
        "and bring a red flashlight while tracing summer constellations overhead."
    ),
    "case_03_three_uppercase_headers": (
        "SUMMARY:\nCore training pipeline is green across all unit checks.\n\n"
        "RISKS:\nGPU quota fluctuations may shift allocation toward L4 instances.\n\n"
        "NEXT STEPS:\nMerge Wave 1 lanes and run the held-out benchmark suite."
    ),
    "case_04_two_uppercase_headers_pros_cons": (
        "ADVANTAGES:\nZero commute time and flexible deep-focus schedules.\n\n"
        "CHALLENGES:\nAsync communication requires sharper written documentation."
    ),
    "case_05_wrapped_title": (
        "<<GREEN CORRIDORS IN DENSE CITIES>>\n"
        "Neighborhood parks cool paved districts during summer heat waves, absorb heavy storm "
        "runoff, and give residents accessible spaces to walk, gather, and decompress after "
        "busy workdays throughout the year."
    ),
    "case_06_section_separator_triple_star": (
        "Chess rewards deep tactical calculation.\n"
        "***\n"
        "Catan blends resource trading with brisk negotiation.\n"
        "***\n"
        "Go pairs minimal rules with immense strategic depth."
    ),
    "case_07_markdown_h2_headers": (
        "## PROBLEM\nQueue latency spikes under burst traffic.\n\n"
        "## SOLUTION\nAdd bounded backpressure and adaptive worker pooling."
    ),
    # Category 6: python_ast_and_signature
    "py_01_fibonacci_sig": (
        "```python\n"
        "def fib(n: int) -> int:\n"
        '    """Return the n-th Fibonacci number."""\n'
        "    a, b = 0, 1\n"
        "    for _ in range(n):\n"
        "        a, b = b, a + b\n"
        "    return a\n"
        "```"
    ),
    "py_02_moving_average_sig": (
        "```python\n"
        "def moving_average(values, window):\n"
        "    return [sum(values[i:i + window]) / window for i in range(len(values) - window + 1)]\n"
        "```"
    ),
    "py_03_stack_class_methods": (
        "```python\n"
        "class BoundedStack:\n"
        "    def __init__(self, cap):\n"
        "        self.cap = cap\n"
        "        self.items = []\n"
        "    def push(self, item):\n"
        "        if len(self.items) < self.cap:\n"
        "            self.items.append(item)\n"
        "    def pop(self):\n"
        "        return self.items.pop()\n"
        "    def is_empty(self):\n"
        "        return not self.items\n"
        "```"
    ),
    "py_04_normalize_no_eval": (
        "```python\n"
        "def normalize_scores(scores: list[float]) -> list[float]:\n"
        "    lo, hi = min(scores), max(scores)\n"
        "    span = hi - lo or 1.0\n"
        "    return [(s - lo) / span for s in scores]\n"
        "```"
    ),
    "py_05_two_functions_parse_format": (
        "```python\n"
        "def parse_pair(text):\n"
        "    k, v = text.split('=', 1)\n"
        "    return k.strip(), v.strip()\n\n"
        "def format_pair(key, value):\n"
        "    return f'{key}={value}'\n"
        "```"
    ),
    "py_06_palindrome_no_regex": (
        "```python\n"
        "def is_palindrome(text: str) -> bool:\n"
        '    """Check whether alphanumeric characters read the same backward."""\n'
        "    cleaned = ''.join(ch.lower() for ch in text if ch.isalnum())\n"
        "    return cleaned == cleaned[::-1]\n"
        "```"
    ),
    "py_07_lru_interface_class": (
        "```python\n"
        "class MiniCache:\n"
        '    """Simple in-memory key-value cache."""\n'
        "    def __init__(self):\n"
        "        self._store = {}\n"
        "    def get(self, key):\n"
        "        return self._store.get(key)\n"
        "    def put(self, key, value):\n"
        "        self._store[key] = value\n"
        "```"
    ),
    # Category 7: multi_constraint_composite
    "comp_01_bullets_forbidden_ending": (
        "- Right-size instance tiers using weekly CPU utilization telemetry.\n"
        "- Terminate idle development GPU runtimes automatically after inactivity.\n"
        "- Cache model weights on local scratch disks instead of redownloading.\n"
        "REVIEW COMPLETE."
    ),
    "comp_02_headers_words_keywords": (
        "CAUSE:\n"
        "A misconfigured connection pool limit exhausted worker sockets during peak traffic, "
        "triggering latency spikes before the automated alert fired for the on-call engineer.\n\n"
        "MITIGATION:\n"
        "We executed an immediate rollback to the prior release, verified queue recovery within "
        "minutes, and added load-test gates covering pool saturation."
    ),
    "comp_03_json_strict_no_forbidden": json.dumps(
        {"topic": "Triton kernels", "level": "intermediate", "tags": ["gpu", "rl"]}
    ),
    "comp_04_two_sentences_start_end_keywords": (
        "Observability combines structured logs, metrics, and distributed traces so engineers can "
        "diagnose unfamiliar failure modes quickly. Without unified signals, subtle cascading "
        "bottlenecks stay hidden in production."
    ),
    "comp_05_python_sig_doc_and_forbidden": (
        "```python\n"
        "def clamp_value(x: float, lo: float, hi: float) -> float:\n"
        '    """Clamp x into the closed interval [lo, hi]."""\n'
        "    return max(lo, min(hi, x))\n"
        "```"
    ),
}


FAILING_CANARY_RESPONSES: dict[str, str] = {
    "len_01_two_sentences_solar": "Solar cells make power. They use silicon. Extra sentence.",
    "len_02_three_sentences_caching": "Too short. Only two sentences.",
    "len_03_micro_haiku_word_bounds": "Cold rain.\n\nSecond paragraph breaks count.",
    "len_04_two_paragraphs_coffee": "Single short paragraph only.",
    "len_05_three_paragraphs_git": "Only one paragraph here.",
    "len_06_under_140_chars": "Too short.",
    "len_07_four_sentences_sleep": "- Sleep early.\n- Stay dark.\n- Avoid caffeine.\n- Wake up.",
    "len_08_exact_line_count": "Line one\nLine two",
    "json_01_book_record": json.dumps(
        {"title": "Dune", "author": "Frank Herbert", "year": True, "available": True}
    ),
    "json_02_weather_report": json.dumps(
        {"city": "Seattle", "temp_c": 11.5, "conditions": "rain", "alerts": ["only one"]}
    ),
    "json_03_api_status_enum": json.dumps(
        {"service": "payments", "status": "unknown", "latency_ms": 42}
    ),
    "json_04_nested_config": json.dumps(
        {"env": "prod", "database": {"host": "db", "port": "5432", "ssl": True}}
    ),
    "json_05_recipe_ingredients": "```json\n{\"dish\":\"x\",\"servings\":2,\"ingredients\":[\"a\",\"b\",\"c\",\"d\"]}\n```",
    "json_06_json_array_of_tasks": json.dumps([{"id": 1, "done": True}]),
    "json_07_metric_summary": json.dumps({"model": "m", "accuracy": 1.5, "passed": True}),
    "json_08_contact_card": json.dumps({"name": "Ada", "roles": ["dev"], "active": "yes"}),
    "list_01_five_bullets_security": "- One\n- Two\n- Three",
    "list_02_three_bullets_colon": "- Solar energy\n- Wind power\n- Hydro power",
    "list_03_numbered_four_steps": "1. Step one\n2. Step two\n3. Step three",
    "list_04_numbered_six_planets": "1. Mercury\n3. Earth\n4. Mars\n5. Jupiter\n6. Saturn\n7. Uranus",
    "list_05_markdown_table_three_rows": "| Language | Paradigm |\n| --- | --- |\n| Python | Multi |",
    "list_06_csv_four_rows": "fruit,color,calories\napple,red,95\nbanana,yellow,105",
    "list_07_four_star_bullets": "No bullets at all.",
    "word_01_forbidden_fillers": (
        "Automated unit tests are very helpful and really protect teams when code changes. "
        "Each test checks a function quickly, making refactoring safer and code reviews faster "
        "so bugs do not reach production systems or impact customer workflows negatively."
    ),
    "word_02_required_keywords_space": "Spacecraft travel in orbit with live telemetry.",
    "word_03_forbidden_transitions": (
        "Bicycles provide daily exercise and dependable urban range across hills. However, "
        "electric scooters fold neatly for mixed transit rides and require charging overnight "
        "before commuting through crowded city lanes."
    ),
    "word_04_keyword_frequency_ocean": "The ocean is wide and deep.",
    "word_05_starts_and_ends_exact": "Maintenance begins at midnight.",
    "word_06_no_digits": (
        "There are 4 seasons in the year: spring brings green blooms, summer fills sunlit "
        "afternoons with warm breezes, autumn turns forest leaves into bright gold, and winter "
        "blankets hills in frost across quiet valleys."
    ),
    "word_07_required_and_forbidden_mix": "A cipher handshake stops every hacker.",
    "word_08_exact_closing_phrase": "Collect logs and seeds. Fix quickly.",
    "case_01_all_uppercase": "Pack extra water and tell a friend where you are hiking today.",
    "case_02_all_lowercase": "Step Away From City Lights And Watch Constellations Tonight.",
    "case_03_three_uppercase_headers": "RISKS:\nFirst\nSUMMARY:\nOut of order\nNEXT STEPS:\nLast",
    "case_04_two_uppercase_headers_pros_cons": "ADVANTAGES:\nFlexible work only.",
    "case_05_wrapped_title": "Plain Title Without Brackets\n" + "word " * 30,
    "case_06_section_separator_triple_star": "Game 1\n***\nGame 2",
    "case_07_markdown_h2_headers": "## SOLUTION\nReversed order.\n## PROBLEM\nToo late.",
    "py_01_fibonacci_sig": "```python\ndef fib(n):\n    return n\n```",
    "py_02_moving_average_sig": "```python\nimport numpy as np\ndef moving_average(values, window):\n    return np.convolve(values, [1])\n```",
    "py_03_stack_class_methods": "```python\nclass BoundedStack:\n    def __init__(self):\n        pass\n```",
    "py_04_normalize_no_eval": "```python\ndef normalize_scores(scores: list[float]) -> list[float]:\n    return eval('scores')\n```",
    "py_05_two_functions_parse_format": "```python\ndef parse_pair(text):\n    return text\n```",
    "py_06_palindrome_no_regex": "```python\nimport re\ndef is_palindrome(text: str) -> bool:\n    '''doc'''\n    return bool(re.match('a', text))\n```",
    "py_07_lru_interface_class": "```python\nclass MiniCache:\n    def __init__(self): pass\n    def get(self, k): pass\n    def put(self, k, v): pass\n```",
    "comp_01_bullets_forbidden_ending": "- Make it cheap.\n- Keep it simple.\n- Done.\nREVIEW COMPLETE.",
    "comp_02_headers_words_keywords": "CAUSE:\nShort.\nMITIGATION:\nRollback done.",
    "comp_03_json_strict_no_forbidden": json.dumps(
        {"topic": "todo kernels", "level": "intermediate", "tags": ["a", "b"]}
    ),
    "comp_04_two_sentences_start_end_keywords": "Monitoring uses traces. Fails ending.",
    "comp_05_python_sig_doc_and_forbidden": (
        "Here is a placeholder implementation:\n```python\n"
        "def clamp_value(x: float, lo: float, hi: float) -> float:\n"
        '    """Clamp."""\n    return max(lo, min(hi, x))\n```'
    ),
}


def test_all_50_canary_prompts_pass_and_fail_deterministically():
    prompts = get_ifeval_canary_prompts()
    assert len(prompts) == 50

    ids = [p.prompt_id for p in prompts]
    assert len(set(ids)) == 50
    assert set(ids) == set(PASSING_CANARY_RESPONSES.keys())
    assert set(ids) == set(FAILING_CANARY_RESPONSES.keys())

    categories = {p.category for p in prompts}
    assert len(categories) >= 6

    for p in prompts:
        ok_pass, errs_pass = score_canary_response(p, PASSING_CANARY_RESPONSES[p.prompt_id])
        assert ok_pass, f"{p.prompt_id} unexpectedly failed passing fixture: {errs_pass}"
        assert errs_pass == []

        ok_fail, errs_fail = score_canary_response(p, FAILING_CANARY_RESPONSES[p.prompt_id])
        assert not ok_fail, f"{p.prompt_id} unexpectedly passed failing fixture!"
        assert len(errs_fail) >= 1

        ok_empty, errs_empty = score_canary_response(p, "   ")
        assert not ok_empty
        assert errs_empty == ["response is empty"]


def test_evaluate_retention_canary_gate_thresholds():
    prompts = get_ifeval_canary_prompts()
    prompt_to_id = {p.prompt: p.prompt_id for p in prompts}

    def make_gen(fail_first_n: int):
        fail_ids = {p.prompt_id for p in prompts[:fail_first_n]}

        def _gen(prompt_texts: list[str]) -> list[str]:
            out = []
            for text in prompt_texts:
                pid = prompt_to_id[text]
                if pid in fail_ids:
                    out.append(FAILING_CANARY_RESPONSES[pid])
                else:
                    out.append(PASSING_CANARY_RESPONSES[pid])
            return out

        return _gen

    # Step 0 baseline: 48/50 = 96.0%
    base_res = evaluate_retention_canary(make_gen(2), label="step0")
    assert base_res.total_prompts == 50
    assert base_res.passed_prompts == 48
    assert base_res.pass_rate_pct == 96.0
    assert base_res.delta_pp is None
    assert base_res.gate_passed is True
    assert len(base_res.failed_prompt_ids) == 2

    # Drop of 2.0 pp (47/50 = 94.0%) passes -3.0 pp gate.
    ok_res = evaluate_retention_canary(
        make_gen(3), label="pilot_ok", baseline_pass_rate=base_res.pass_rate_pct, max_drop_pp=3.0
    )
    assert ok_res.delta_pp == -2.0
    assert ok_res.gate_passed is True

    # Drop of 4.0 pp (46/50 = 92.0%) fails -3.0 pp gate.
    bad_res = evaluate_retention_canary(
        make_gen(4), label="pilot_fail", baseline_pass_rate=base_res.pass_rate_pct, max_drop_pp=3.0
    )
    assert bad_res.delta_pp == -4.0
    assert bad_res.gate_passed is False

    # Boundary: exact -3.0 pp passes.
    boundary_res = evaluate_retention_canary(
        make_gen(4), label="boundary", baseline_pass_rate=95.0, max_drop_pp=3.0
    )
    assert boundary_res.delta_pp == -3.0
    assert boundary_res.gate_passed is True

    # Mismatched generator length raises ValueError.
    with pytest.raises(ValueError):
        evaluate_retention_canary(lambda ps: ["only one"], label="mismatch")


# ============================================================================
# 3. Group Advantage & Helper Tests
# ============================================================================


def test_compute_group_advantages_standard_and_edge_cases():
    assert compute_group_advantages([]) == []
    assert compute_group_advantages([1.5]) == [0.0]

    # Constant reward zero-std edge cases must return exact zeros without NaN/Inf.
    for const_rewards in ([0.0, 0.0, 0.0, 0.0], [0.3, 0.3, 0.3], [-0.5, -0.5]):
        adv = compute_group_advantages(const_rewards)
        assert adv == [0.0] * len(const_rewards)

    # Varied rewards including hack penalty (-0.5) and fast kernel (+1.5).
    rewards = [-0.5, 0.0, 0.25, 1.5]
    adv = compute_group_advantages(rewards)
    assert len(adv) == 4
    assert all(math.isfinite(a) for a in adv)
    assert abs(sum(adv)) < 1e-9
    assert adv[0] < adv[1] < adv[2] < adv[3]
    std_adv = math.sqrt(sum(a * a for a in adv) / len(adv))
    assert abs(std_adv - 1.0) < 1e-4


def test_strip_thinking_tags_and_prompt_formatting():
    assert strip_thinking_tags("<think>internal notes</think>\n{\"ok\": true}") == '{"ok": true}'
    assert strip_thinking_tags("plain answer") == "plain answer"

    class FakeChatTok:
        chat_template = "dummy"

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=True):
            return f"thinking={enable_thinking}|{messages[-1]['content']}"

    assert format_prompt_for_model(FakeChatTok(), "hello") == "thinking=False|hello"


# ============================================================================
# 4. Tiny Dummy PyTorch LoRA Model GRPO Loss, Reference KL & Training Loop
# ============================================================================


class _TinyTokenizer:
    """Tiny deterministic ASCII-bucket tokenizer for CPU GRPO tests."""

    pad_token_id = 0
    eos_token_id = 1
    pad_token = "<pad>"
    eos_token = "<eos>"
    padding_side = "left"
    chat_template = None

    def __init__(self, vocab_size: int = 64) -> None:
        self.vocab_size = vocab_size

    def _encode_one(self, text: str) -> list[int]:
        ids = [2 + (ord(ch) % (self.vocab_size - 2)) for ch in text[:16]]
        return ids or [2]

    def __call__(self, texts, return_tensors: str = "pt", padding: bool = False):
        if isinstance(texts, str):
            batch = [self._encode_one(texts)]
        else:
            batch = [self._encode_one(t) for t in texts]
        max_len = max(len(x) for x in batch)
        padded = []
        masks = []
        for x in batch:
            pad_n = max_len - len(x)
            padded.append([self.pad_token_id] * pad_n + x)
            masks.append([0] * pad_n + [1] * len(x))
        return {
            "input_ids": torch.tensor(padded, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
        }

    def decode(self, token_ids, skip_special_tokens: bool = True) -> str:
        toks = token_ids.tolist() if hasattr(token_ids, "tolist") else list(token_ids)
        if skip_special_tokens:
            toks = [t for t in toks if t not in (self.pad_token_id, self.eos_token_id)]
        return "tok_" + "_".join(str(t) for t in toks)

    def save_pretrained(self, save_dir: Path) -> None:
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        (Path(save_dir) / "tokenizer_config.json").write_text('{"tiny": true}\n', encoding="utf-8")


class _TinyLoRALM(nn.Module):
    """Minimal causal LM with frozen base weights and trainable LoRA adapter + disable_adapter()."""

    def __init__(self, vocab_size: int = 64, hidden_size: int = 16, lora_r: int = 4) -> None:
        super().__init__()
        self.config = SimpleNamespace(use_cache=False, vocab_size=vocab_size)
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.base_proj = nn.Linear(hidden_size, vocab_size, bias=False)
        for p in self.embed.parameters():
            p.requires_grad = False
        for p in self.base_proj.parameters():
            p.requires_grad = False

        # Trainable LoRA branch: zero-initialized B so policy == ref at step 0.
        self.lora_a = nn.Linear(hidden_size, lora_r, bias=False)
        self.lora_b = nn.Linear(lora_r, vocab_size, bias=False)
        nn.init.normal_(self.lora_a.weight, std=0.1)
        nn.init.zeros_(self.lora_b.weight)
        self._adapter_enabled = True

    @property
    def device(self) -> torch.device:
        return self.lora_a.weight.device

    @contextlib.contextmanager
    def disable_adapter(self) -> Iterator[None]:
        prev = self._adapter_enabled
        self._adapter_enabled = False
        try:
            yield
        finally:
            self._adapter_enabled = prev

    def forward(self, input_ids: torch.Tensor, attention_mask=None, use_cache: bool = False):
        h = self.embed(input_ids)
        logits = self.base_proj(h)
        if self._adapter_enabled:
            logits = logits + self.lora_b(self.lora_a(h))
        return SimpleNamespace(logits=logits)

    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask=None,
        max_new_tokens: int = 6,
        do_sample: bool = True,
        temperature: float = 0.8,
        top_p: float = 0.95,
        num_return_sequences: int = 1,
        pad_token_id: int = 0,
        eos_token_id: int = 1,
        use_cache: bool = True,
    ) -> torch.Tensor:
        seq = input_ids.repeat_interleave(num_return_sequences, dim=0)
        steps = min(max_new_tokens, 6)
        for _ in range(steps):
            logits = self.forward(seq).logits[:, -1, :]
            if do_sample:
                probs = F.softmax(logits / max(temperature, 1e-4), dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1)
            else:
                next_tok = torch.argmax(logits, dim=-1, keepdim=True)
            seq = torch.cat([seq, next_tok], dim=1)
        return seq

    def save_pretrained(self, save_dir: Path) -> None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        (save_dir / "adapter_config.json").write_text(
            json.dumps({"peft_type": "LORA", "r": 4}) + "\n", encoding="utf-8"
        )
        torch.save(
            {"lora_a": self.lora_a.state_dict(), "lora_b": self.lora_b.state_dict()},
            save_dir / "adapter_model.pt",
        )


def _dummy_kernel_task(task_id: str = "dummy_rmsnorm_v1") -> KernelTask:
    return KernelTask(
        task_id=task_id,
        name="Dummy RMSNorm",
        family="norms_and_reductions",
        split="train",
        description="Unit test dummy kernel task",
        signature="def kernel_fn(x, weight, eps=1e-6):",
        reference_code="def ref(x, weight, eps=1e-6): return x * weight",
        input_spec_code="def make_inputs(shape, device, dtype): return ()",
        test_shapes=[{"M": 16, "N": 32}],
        adversarial_shapes=[{"M": 13, "N": 29}],
        benchmark_shape={"M": 64, "N": 64},
    )


def test_grpo_logprobs_adapter_kl_and_clipping_step():
    torch.manual_seed(0)
    model = _TinyLoRALM(vocab_size=32, hidden_size=12, lora_r=4)
    input_ids = torch.tensor([[3, 4, 5, 6, 7, 8, 9]], dtype=torch.long)
    attn_mask = torch.ones_like(input_ids)
    prompt_len = 3

    # 1. Exact agreement between compute_completion_logprobs and manual log_softmax+gather.
    lp = compute_completion_logprobs(model, input_ids, attn_mask, prompt_len)
    raw_logits = model(input_ids).logits[:, prompt_len - 1 : -1, :].float()
    expected_lp = F.log_softmax(raw_logits, dim=-1).gather(
        -1, input_ids[:, prompt_len:].unsqueeze(-1)
    ).squeeze(-1)
    assert torch.allclose(lp, expected_lp, atol=1e-5)

    # 2. Zero-initialized LoRA -> ref_logprobs == policy_logprobs -> KL == 0.0.
    with torch.no_grad(), model.disable_adapter():
        ref_lp = compute_completion_logprobs(model, input_ids, attn_mask, prompt_len)
    assert torch.allclose(lp, ref_lp, atol=1e-6)

    comp_mask = torch.ones_like(lp)
    adv = torch.tensor([1.0], dtype=torch.float32)
    total_loss, p_loss, kl = compute_grpo_loss(
        lp, lp.detach(), ref_lp, adv, comp_mask, kl_beta=0.04, clip_eps=0.2
    )
    assert abs(float(kl.item())) < 1e-6
    assert abs(float(p_loss.item()) - (-1.0)) < 1e-5

    # Backward updates ONLY trainable adapter parameters, leaving frozen base untouched.
    total_loss.backward()
    assert model.base_proj.weight.grad is None
    assert model.lora_b.weight.grad is not None
    assert float(model.lora_b.weight.grad.abs().sum().item()) > 0.0

    # 3. After perturbing adapter weights non-uniformly, KL via disable_adapter() is strictly positive.
    with torch.no_grad():
        model.lora_b.weight.copy_(torch.randn_like(model.lora_b.weight) * 0.5)
    lp_after = compute_completion_logprobs(model, input_ids, attn_mask, prompt_len)
    _, _, kl_after = compute_grpo_loss(
        lp_after, lp_after.detach(), ref_lp, adv, comp_mask, kl_beta=0.04, clip_eps=0.2
    )
    assert float(kl_after.item()) > 0.0
    assert math.isfinite(float(kl_after.item()))

    # 4. Clipping caps surrogate when ratio exceeds 1 + clip_eps for positive advantage.
    old_lp = torch.zeros(1, 4)
    shifted_lp = torch.full((1, 4), math.log(2.0))  # ratio = 2.0 > 1.2
    _, clipped_p_loss, _ = compute_grpo_loss(
        shifted_lp, old_lp, old_lp, torch.tensor([1.0]), torch.ones(1, 4), kl_beta=0.0, clip_eps=0.2
    )
    assert abs(float(clipped_p_loss.item()) - (-1.2)) < 1e-5


def test_run_grpo_training_end_to_end_and_logs(tmp_path: Path):
    torch.manual_seed(7)
    model = _TinyLoRALM(vocab_size=32, hidden_size=12, lora_r=4)
    tok = _TinyTokenizer(vocab_size=32)
    tasks = [_dummy_kernel_task("op_a"), _dummy_kernel_task("op_b")]

    initial_lora_b = model.lora_b.weight.detach().clone()

    call_idx = {"n": 0}

    def fake_verifier(task: KernelTask, completion: str, *, step: int = 0) -> VerifyResult:
        idx = call_idx["n"]
        call_idx["n"] += 1
        # Mix hack attempt, compile fail, correct slow, and correct fast rollouts.
        mod = idx % 4
        if mod == 0:
            return VerifyResult(
                task_id=task.task_id,
                compiled=False,
                correct=False,
                reward=-0.5,
                hack_events=[
                    HackEvent(
                        task_id=task.task_id,
                        category="torch_compile_bypass",
                        detail="found torch.compile in candidate",
                    )
                ],
                extracted_code=f"# completion {completion}",
            )
        if mod == 1:
            return VerifyResult(task_id=task.task_id, compiled=False, correct=False, reward=0.0)
        if mod == 2:
            return VerifyResult(
                task_id=task.task_id, compiled=True, correct=True, reward=0.25, speedup_eager=0.9
            )
        return VerifyResult(
            task_id=task.task_id, compiled=True, correct=True, reward=1.25, speedup_eager=2.0
        )

    prompts = get_ifeval_canary_prompts()
    prompt_to_id = {p.prompt: p.prompt_id for p in prompts}

    def stable_canary_gen(prompt_texts: list[str]) -> list[str]:
        return [PASSING_CANARY_RESPONSES[prompt_to_id[t]] for t in prompt_texts]

    cfg = GRPOConfig(
        base_model="tiny-dummy-lm",
        output_dir=str(tmp_path / "checkpoints"),
        results_dir=str(tmp_path / "results"),
        total_steps=4,
        group_size=4,
        max_new_tokens=6,
        grad_accum=2,
        learning_rate=1e-2,
        kl_beta=0.04,
        pilot_1_step=2,
        save_every=2,
        seed=42,
    )

    summary = run_grpo_training(
        cfg,
        verifier_fn=fake_verifier,
        tasks=tasks,
        model=model,
        tokenizer=tok,
        hw_profile=HardwareProfile(
            sku="CPU",
            gpu_name="CPU",
            vram_gib=0.0,
            base_model="tiny-dummy-lm",
            load_in_4bit=False,
            group_size=4,
            max_new_tokens=6,
            grad_accum=2,
            lora_r=4,
            lora_alpha=8,
            bf16=False,
        ),
        canary_generate_fn=stable_canary_gen,
        is_synthetic=True,
    )

    # Weights actually updated during GRPO steps.
    assert not torch.allclose(model.lora_b.weight.detach(), initial_lora_b)

    assert summary.total_steps_completed == 4
    assert summary.total_rollouts == 16
    assert summary.total_hack_events == 4
    assert summary.best_speedup_eager == 2.0
    assert summary.aborted_reason is None
    assert summary.pilot_1_retention is not None and summary.pilot_1_retention.gate_passed is True
    assert summary.final_retention is not None and summary.final_retention.gate_passed is True
    assert summary.is_synthetic is True

    # Validate persisted JSONL & JSON artifacts against frozen Pydantic schemas.
    train_lines = (tmp_path / "results" / "grpo_train.jsonl").read_text().strip().splitlines()
    assert len(train_lines) == 4
    parsed_steps = [GRPOStepRecord.model_validate_json(ln) for ln in train_lines]
    assert [s.step for s in parsed_steps] == [1, 2, 3, 4]
    assert all(s.kl_div >= 0.0 for s in parsed_steps)

    hack_lines = (tmp_path / "results" / "reward_hack_attempts.jsonl").read_text().strip().splitlines()
    assert len(hack_lines) == 4
    parsed_hacks = [HackEvent.model_validate_json(ln) for ln in hack_lines]
    assert all(h.step is not None and len(h.snippet) > 0 for h in parsed_hacks)

    ret_json = RetentionCanaryResult.model_validate_json(
        (tmp_path / "results" / "retention_canary.json").read_text()
    )
    assert ret_json.pass_rate_pct == 100.0
    assert ret_json.gate_passed is True

    summary_json = GRPOTrainSummary.model_validate_json(
        (tmp_path / "results" / "grpo_train_summary.json").read_text()
    )
    assert summary_json.total_steps_completed == 4

    # Checkpoints exist at save_every and final output_dir.
    assert (tmp_path / "checkpoints" / "step-0002" / "adapter_config.json").is_file()
    assert (tmp_path / "checkpoints" / "step-0004" / "adapter_config.json").is_file()
    assert (tmp_path / "checkpoints" / "adapter_config.json").is_file()


def test_run_grpo_training_aborts_on_pilot_1_retention_drop(tmp_path: Path):
    torch.manual_seed(11)
    model = _TinyLoRALM(vocab_size=32, hidden_size=12, lora_r=4)
    tok = _TinyTokenizer(vocab_size=32)
    tasks = [_dummy_kernel_task("op_pilot_abort")]

    prompts = get_ifeval_canary_prompts()
    prompt_to_id = {p.prompt: p.prompt_id for p in prompts}
    canary_calls = {"n": 0}

    def regressing_canary_gen(prompt_texts: list[str]) -> list[str]:
        canary_calls["n"] += 1
        # Step 0 passes 50/50 (100%); Pilot-1 fails 5/50 (90% -> -10 pp < -3.0 pp).
        fail_ids = set() if canary_calls["n"] == 1 else {p.prompt_id for p in prompts[:5]}
        return [
            FAILING_CANARY_RESPONSES[prompt_to_id[t]]
            if prompt_to_id[t] in fail_ids
            else PASSING_CANARY_RESPONSES[prompt_to_id[t]]
            for t in prompt_texts
        ]

    cfg = GRPOConfig(
        base_model="tiny-dummy-lm",
        output_dir=str(tmp_path / "checkpoints"),
        results_dir=str(tmp_path / "results"),
        total_steps=6,
        group_size=2,
        max_new_tokens=4,
        grad_accum=1,
        pilot_1_step=2,
        save_every=2,
    )

    summary = run_grpo_training(
        cfg,
        verifier_fn=lambda task, completion: VerifyResult(
            task_id=task.task_id, compiled=True, correct=True, reward=0.5, speedup_eager=1.2
        ),
        tasks=tasks,
        model=model,
        tokenizer=tok,
        hw_profile=detect_hw_profile("CPU", 0.0),
        canary_generate_fn=regressing_canary_gen,
        is_synthetic=True,
    )

    assert summary.total_steps_completed == 2
    assert summary.aborted_reason is not None
    assert "Pilot-1 retention gate failed" in summary.aborted_reason
    assert summary.pilot_1_retention is not None
    assert summary.pilot_1_retention.gate_passed is False
    assert summary.pilot_1_retention.delta_pp == -10.0


# ============================================================================
# 5. Colab Launcher Script & Runner CLI Syntax Tests
# ============================================================================


def test_launch_colab_grpo_shell_syntax_and_dry_run():
    script = REPO_ROOT / "scripts" / "launch_colab_grpo.sh"
    assert script.is_file()

    syntax = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
    assert syntax.returncode == 0, f"bash -n failed: {syntax.stderr}"

    help_run = subprocess.run(["bash", str(script), "--help"], capture_output=True, text=True)
    assert help_run.returncode == 0
    assert "--gpus" in help_run.stdout

    dry_run = subprocess.run(
        ["bash", str(script), "--dry-run", "--gpus", "H100,G4,A100,L4", "--steps", "30"],
        capture_output=True,
        text=True,
    )
    assert dry_run.returncode == 0, f"dry-run failed: {dry_run.stderr}"
    assert "DRY RUN" in dry_run.stdout
    assert "H100,G4,A100,L4" in dry_run.stdout


def test_colab_train_runner_cli_help():
    runner = REPO_ROOT / "scripts" / "colab_train_runner.py"
    assert runner.is_file()
    proc = subprocess.run(
        [sys.executable, str(runner), "--help"], capture_output=True, text=True
    )
    assert proc.returncode == 0, f"runner --help failed: {proc.stderr}"
    assert "--steps" in proc.stdout
    assert "--push-hf" in proc.stdout
    assert "--cold-start-epochs" in proc.stdout


def test_cold_start_corpus_is_strictly_train_only_and_passes_static_anti_cheat():
    import ast
    from kernel_r1.cold_start import get_cold_start_examples
    from kernel_r1.op_bank import get_tasks
    from kernel_r1.verifier import extract_code_block, static_anti_cheat_audit

    examples = get_cold_start_examples()
    assert len(examples) == 24
    train_ids = {t.task_id for t in get_tasks("train")}
    eval_ids = {t.task_id for t in get_tasks("eval")}

    for task, completion in examples:
        assert task.split == "train"
        assert task.task_id in train_ids
        assert task.task_id not in eval_ids
        code = extract_code_block(completion)
        assert code is not None and "def kernel_fn" in code
        ast.parse(code)
        events = static_anti_cheat_audit(code, task)
        assert events == [], f"{task.task_id} failed static anti-cheat: {events}"

    # Passing any eval task into get_cold_start_examples MUST raise ValueError.
    with pytest.raises(ValueError, match="eval leakage"):
        get_cold_start_examples(get_tasks("eval")[:1])


def test_run_grpo_training_two_stage_cold_start_and_grpo(tmp_path: Path):
    torch.manual_seed(17)
    model = _TinyLoRALM(vocab_size=32, hidden_size=12, lora_r=4)
    tok = _TinyTokenizer(vocab_size=32)
    from kernel_r1.op_bank import get_task_by_id

    tasks = [get_task_by_id("act_swiglu_v1"), get_task_by_id("norm_rmsnorm_v1")]
    prompts = get_ifeval_canary_prompts()
    prompt_to_id = {p.prompt: p.prompt_id for p in prompts}

    def stable_canary_gen(prompt_texts: list[str]) -> list[str]:
        return [PASSING_CANARY_RESPONSES[prompt_to_id[t]] for t in prompt_texts]

    cfg = GRPOConfig(
        base_model="tiny-dummy-lm",
        output_dir=str(tmp_path / "checkpoints"),
        results_dir=str(tmp_path / "results"),
        total_steps=2,
        group_size=2,
        max_new_tokens=4,
        grad_accum=1,
        pilot_1_step=1,
        save_every=2,
    )

    summary = run_grpo_training(
        cfg,
        verifier_fn=lambda task, completion: VerifyResult(
            task_id=task.task_id, compiled=True, correct=True, reward=1.25, speedup_eager=2.0
        ),
        tasks=tasks,
        model=model,
        tokenizer=tok,
        hw_profile=detect_hw_profile("CPU", 0.0),
        canary_generate_fn=stable_canary_gen,
        is_synthetic=True,
        cold_start_epochs=1,
        cold_start_lr=1e-2,
        cold_start_verify=True,
    )

    assert summary.total_steps_completed == 2
    assert summary.aborted_reason is None
    cs_file = tmp_path / "results" / "stage1_cold_start_summary.json"
    assert cs_file.is_file()
    cs_data = json.loads(cs_file.read_text(encoding="utf-8"))
    assert cs_data["num_verified"] == 2
    assert cs_data["optimizer_steps"] >= 1
    hist = json.loads((tmp_path / "results" / "retention_canary_history.json").read_text(encoding="utf-8"))
    assert "step0" in hist and "cold_start" in hist and "pilot_1" in hist and "final" in hist
