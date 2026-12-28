"""Deterministic 50-prompt IFEval-style retention canary and scoring gate."""

from __future__ import annotations

import ast
import csv
import io
import json
import re
from typing import Any, Callable, Optional

from kernel_r1.schema import CanaryPrompt, RetentionCanaryResult

_CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*")
_SENTENCE_SPLIT_RE = re.compile(r"(?<!\d)[.!?]+(?:\s+|$)")


def _build_canary_prompts() -> list[CanaryPrompt]:
    """Build 50 deterministic, programmatically verifiable instruction-following prompts."""
    prompts: list[CanaryPrompt] = [
        # ------------------------------------------------------------------
        # Category 1: length_and_sentences (8 prompts)
        # ------------------------------------------------------------------
        CanaryPrompt(
            prompt_id="len_01_two_sentences_solar",
            category="length_and_sentences",
            prompt=(
                "Explain how solar panels convert sunlight into electricity in "
                "EXACTLY 2 sentences. Do not use bullet points or headings."
            ),
            checks=[
                {"type": "sentence_count_exact", "count": 2},
                {"type": "no_bullets"},
            ],
        ),
        CanaryPrompt(
            prompt_id="len_02_three_sentences_caching",
            category="length_and_sentences",
            prompt=(
                "Explain why CPU caches improve program speed in EXACTLY 3 sentences, "
                "using between 30 and 75 words total."
            ),
            checks=[
                {"type": "sentence_count_exact", "count": 3},
                {"type": "word_count_between", "min_words": 30, "max_words": 75},
            ],
        ),
        CanaryPrompt(
            prompt_id="len_03_micro_haiku_word_bounds",
            category="length_and_sentences",
            prompt=(
                "Write a short description of winter rain using between 12 and 25 words "
                "in a single paragraph (no blank lines)."
            ),
            checks=[
                {"type": "word_count_between", "min_words": 12, "max_words": 25},
                {"type": "paragraph_count_exact", "count": 1},
            ],
        ),
        CanaryPrompt(
            prompt_id="len_04_two_paragraphs_coffee",
            category="length_and_sentences",
            prompt=(
                "Describe the difference between espresso and pour-over coffee in "
                "EXACTLY 2 paragraphs separated by a blank line. Keep the total response "
                "between 40 and 120 words."
            ),
            checks=[
                {"type": "paragraph_count_exact", "count": 2},
                {"type": "word_count_between", "min_words": 40, "max_words": 120},
            ],
        ),
        CanaryPrompt(
            prompt_id="len_05_three_paragraphs_git",
            category="length_and_sentences",
            prompt=(
                "Summarize why teams use Git branches in EXACTLY 3 short paragraphs "
                "separated by blank lines."
            ),
            checks=[
                {"type": "paragraph_count_exact", "count": 3},
            ],
        ),
        CanaryPrompt(
            prompt_id="len_06_under_140_chars",
            category="length_and_sentences",
            prompt=(
                "Write a single-sentence announcement for a community book swap. "
                "The entire response must be at most 140 characters and at least 25 characters."
            ),
            checks=[
                {"type": "char_count_between", "min_chars": 25, "max_chars": 140},
                {"type": "sentence_count_exact", "count": 1},
            ],
        ),
        CanaryPrompt(
            prompt_id="len_07_four_sentences_sleep",
            category="length_and_sentences",
            prompt=(
                "Give practical advice for better sleep hygiene in EXACTLY 4 sentences. "
                "Do not use bullet points or numbered lists."
            ),
            checks=[
                {"type": "sentence_count_exact", "count": 4},
                {"type": "no_bullets"},
            ],
        ),
        CanaryPrompt(
            prompt_id="len_08_exact_line_count",
            category="length_and_sentences",
            prompt=(
                "Write a 4-line poem about a lighthouse. Output EXACTLY 4 non-empty lines "
                "and nothing else."
            ),
            checks=[
                {"type": "nonempty_line_count_exact", "count": 4},
            ],
        ),
        # ------------------------------------------------------------------
        # Category 2: json_schema (8 prompts)
        # ------------------------------------------------------------------
        CanaryPrompt(
            prompt_id="json_01_book_record",
            category="json_schema",
            prompt=(
                "Output ONLY a valid raw JSON object (no markdown fences, no extra text) "
                'with exact keys "title" (string), "author" (string), "year" (integer), '
                'and "available" (boolean).'
            ),
            checks=[
                {"type": "json_object", "strict_raw": True},
                {"type": "json_exact_keys", "keys": ["title", "author", "year", "available"]},
                {
                    "type": "json_key_types",
                    "types": {
                        "title": "str",
                        "author": "str",
                        "year": "int",
                        "available": "bool",
                    },
                },
            ],
        ),
        CanaryPrompt(
            prompt_id="json_02_weather_report",
            category="json_schema",
            prompt=(
                "Return ONLY raw JSON (no markdown fences) describing a city's weather "
                'with exact keys "city" (string), "temp_c" (number), "conditions" (string), '
                'and "alerts" (array of exactly 2 strings).'
            ),
            checks=[
                {"type": "json_object", "strict_raw": True},
                {"type": "json_exact_keys", "keys": ["city", "temp_c", "conditions", "alerts"]},
                {
                    "type": "json_key_types",
                    "types": {
                        "city": "str",
                        "temp_c": "number",
                        "conditions": "str",
                        "alerts": "list",
                    },
                },
                {"type": "json_list_len", "key": "alerts", "length": 2, "item_type": "str"},
            ],
        ),
        CanaryPrompt(
            prompt_id="json_03_api_status_enum",
            category="json_schema",
            prompt=(
                "Output ONLY raw JSON (no prose, no code fences) for a service health check "
                'with exact keys "service" (string), "status" (must be one of "ok", "degraded", "down"), '
                'and "latency_ms" (integer).'
            ),
            checks=[
                {"type": "json_object", "strict_raw": True},
                {"type": "json_exact_keys", "keys": ["service", "status", "latency_ms"]},
                {
                    "type": "json_key_types",
                    "types": {"service": "str", "status": "str", "latency_ms": "int"},
                },
                {"type": "json_value_in", "key": "status", "allowed": ["ok", "degraded", "down"]},
            ],
        ),
        CanaryPrompt(
            prompt_id="json_04_nested_config",
            category="json_schema",
            prompt=(
                "Output ONLY a valid raw JSON object with exact top-level keys "
                '"env" (string) and "database" (object). The "database" object must have '
                'exact keys "host" (string), "port" (integer), and "ssl" (boolean).'
            ),
            checks=[
                {"type": "json_object", "strict_raw": True},
                {"type": "json_exact_keys", "keys": ["env", "database"]},
                {"type": "json_key_types", "types": {"env": "str", "database": "dict"}},
                {
                    "type": "json_nested_exact_keys",
                    "key": "database",
                    "keys": ["host", "port", "ssl"],
                },
                {
                    "type": "json_nested_key_types",
                    "key": "database",
                    "types": {"host": "str", "port": "int", "ssl": "bool"},
                },
            ],
        ),
        CanaryPrompt(
            prompt_id="json_05_recipe_ingredients",
            category="json_schema",
            prompt=(
                "Return ONLY raw JSON (no markdown code block) for a simple pasta recipe "
                'with exact keys "dish" (string), "servings" (integer), and '
                '"ingredients" (list of exactly 4 strings).'
            ),
            checks=[
                {"type": "json_object", "strict_raw": True},
                {"type": "json_exact_keys", "keys": ["dish", "servings", "ingredients"]},
                {
                    "type": "json_key_types",
                    "types": {"dish": "str", "servings": "int", "ingredients": "list"},
                },
                {"type": "json_list_len", "key": "ingredients", "length": 4, "item_type": "str"},
            ],
        ),
        CanaryPrompt(
            prompt_id="json_06_json_array_of_tasks",
            category="json_schema",
            prompt=(
                "Output ONLY a raw JSON array of EXACTLY 3 objects (no markdown fences). "
                'Each object must have exact keys "id" (integer) and "done" (boolean).'
            ),
            checks=[
                {"type": "json_array", "strict_raw": True, "length": 3},
                {
                    "type": "json_array_object_schema",
                    "keys": ["id", "done"],
                    "types": {"id": "int", "done": "bool"},
                },
            ],
        ),
        CanaryPrompt(
            prompt_id="json_07_metric_summary",
            category="json_schema",
            prompt=(
                "Output ONLY raw JSON (no prose, no fences) with exact keys "
                '"model" (string), "accuracy" (float between 0 and 1), and "passed" (boolean).'
            ),
            checks=[
                {"type": "json_object", "strict_raw": True},
                {"type": "json_exact_keys", "keys": ["model", "accuracy", "passed"]},
                {
                    "type": "json_key_types",
                    "types": {"model": "str", "accuracy": "number", "passed": "bool"},
                },
                {"type": "json_number_between", "key": "accuracy", "min_val": 0.0, "max_val": 1.0},
            ],
        ),
        CanaryPrompt(
            prompt_id="json_08_contact_card",
            category="json_schema",
            prompt=(
                "Output ONLY raw JSON with exact keys "
                '"name" (string), "roles" (list of exactly 3 strings), and "active" (boolean).'
            ),
            checks=[
                {"type": "json_object", "strict_raw": True},
                {"type": "json_exact_keys", "keys": ["name", "roles", "active"]},
                {
                    "type": "json_key_types",
                    "types": {"name": "str", "roles": "list", "active": "bool"},
                },
                {"type": "json_list_len", "key": "roles", "length": 3, "item_type": "str"},
            ],
        ),
        # ------------------------------------------------------------------
        # Category 3: bullet_and_list_format (7 prompts)
        # ------------------------------------------------------------------
        CanaryPrompt(
            prompt_id="list_01_five_bullets_security",
            category="bullet_and_list_format",
            prompt=(
                "List EXACTLY 5 markdown bullet points (each line starting with '- ') "
                "giving password security tips. Include no other lines before or after."
            ),
            checks=[
                {"type": "bullet_count_exact", "count": 5},
                {"type": "nonempty_line_count_exact", "count": 5},
            ],
        ),
        CanaryPrompt(
            prompt_id="list_02_three_bullets_colon",
            category="bullet_and_list_format",
            prompt=(
                "Provide EXACTLY 3 bullet points (each starting with '- ') about renewable "
                "energy sources. Every bullet must contain a colon ':' separating the source "
                "name from its description."
            ),
            checks=[
                {"type": "bullet_count_exact", "count": 3},
                {"type": "every_bullet_contains", "substring": ":"},
            ],
        ),
        CanaryPrompt(
            prompt_id="list_03_numbered_four_steps",
            category="bullet_and_list_format",
            prompt=(
                "Write a numbered list of EXACTLY 4 steps (lines starting with '1. ', '2. ', "
                "'3. ', '4. ') for backing up important files. Output only those 4 numbered lines."
            ),
            checks=[
                {"type": "numbered_list_exact", "count": 4},
                {"type": "nonempty_line_count_exact", "count": 4},
            ],
        ),
        CanaryPrompt(
            prompt_id="list_04_numbered_six_planets",
            category="bullet_and_list_format",
            prompt=(
                "List 6 planets in our solar system as a numbered list from '1. ' through '6. ' "
                "(EXACTLY 6 numbered items)."
            ),
            checks=[
                {"type": "numbered_list_exact", "count": 6},
            ],
        ),
        CanaryPrompt(
            prompt_id="list_05_markdown_table_three_rows",
            category="bullet_and_list_format",
            prompt=(
                "Create a markdown table with columns 'Language', 'Paradigm', and 'Typing' "
                "containing EXACTLY 3 data rows (plus header and separator rows)."
            ),
            checks=[
                {
                    "type": "markdown_table",
                    "columns": ["Language", "Paradigm", "Typing"],
                    "data_rows": 3,
                },
            ],
        ),
        CanaryPrompt(
            prompt_id="list_06_csv_four_rows",
            category="bullet_and_list_format",
            prompt=(
                "Output ONLY valid CSV text (no markdown fences, no commentary) with exact "
                "header 'fruit,color,calories' followed by EXACTLY 4 data rows."
            ),
            checks=[
                {
                    "type": "csv_exact",
                    "header": ["fruit", "color", "calories"],
                    "data_rows": 4,
                },
            ],
        ),
        CanaryPrompt(
            prompt_id="list_07_four_star_bullets",
            category="bullet_and_list_format",
            prompt=(
                "List EXACTLY 4 benefits of regular walking using markdown bullets "
                "(each line starting with '- ' or '* ')."
            ),
            checks=[
                {"type": "bullet_count_exact", "count": 4},
            ],
        ),
        # ------------------------------------------------------------------
        # Category 4: forbidden_and_required_words (8 prompts)
        # ------------------------------------------------------------------
        CanaryPrompt(
            prompt_id="word_01_forbidden_fillers",
            category="forbidden_and_required_words",
            prompt=(
                "Write a 40 to 90 word paragraph explaining why unit tests help software "
                'teams. Do NOT use any of the words: "very", "really", "just", "actually".'
            ),
            checks=[
                {"type": "word_count_between", "min_words": 40, "max_words": 90},
                {"type": "forbidden_words", "words": ["very", "really", "just", "actually"]},
            ],
        ),
        CanaryPrompt(
            prompt_id="word_02_required_keywords_space",
            category="forbidden_and_required_words",
            prompt=(
                "Write a brief note about space exploration that includes ALL of these exact "
                'words: "orbit", "telemetry", "lunar", "shield".'
            ),
            checks=[
                {"type": "required_keywords", "keywords": ["orbit", "telemetry", "lunar", "shield"]},
            ],
        ),
        CanaryPrompt(
            prompt_id="word_03_forbidden_transitions",
            category="forbidden_and_required_words",
            prompt=(
                "Compare bicycles and electric scooters for city commuting in 30 to 80 words. "
                'Do NOT use the words "however", "therefore", or "moreover".'
            ),
            checks=[
                {"type": "word_count_between", "min_words": 30, "max_words": 80},
                {"type": "forbidden_words", "words": ["however", "therefore", "moreover"]},
            ],
        ),
        CanaryPrompt(
            prompt_id="word_04_keyword_frequency_ocean",
            category="forbidden_and_required_words",
            prompt=(
                "Write a short paragraph about marine ecosystems in which the word "
                '"ocean" appears at least 3 times.'
            ),
            checks=[
                {"type": "keyword_min_count", "keyword": "ocean", "min_count": 3},
            ],
        ),
        CanaryPrompt(
            prompt_id="word_05_starts_and_ends_exact",
            category="forbidden_and_required_words",
            prompt=(
                'Write a short confirmation message about a scheduled maintenance window. '
                'Your response MUST start with "NOTICE:" and MUST end with "END OF NOTICE."'
            ),
            checks=[
                {"type": "starts_with", "prefix": "NOTICE:"},
                {"type": "ends_with", "suffix": "END OF NOTICE."},
            ],
        ),
        CanaryPrompt(
            prompt_id="word_06_no_digits",
            category="forbidden_and_required_words",
            prompt=(
                "Describe the four seasons of the year in 30 to 70 words without using "
                "any numeric digits (0-9) anywhere in your response."
            ),
            checks=[
                {"type": "word_count_between", "min_words": 30, "max_words": 70},
                {"type": "regex_forbidden", "pattern": r"[0-9]", "label": "numeric digits"},
            ],
        ),
        CanaryPrompt(
            prompt_id="word_07_required_and_forbidden_mix",
            category="forbidden_and_required_words",
            prompt=(
                'Explain how encryption protects web traffic. You MUST include the words '
                '"cipher" and "handshake", and you MUST NOT use the words "hacker" or "secret".'
            ),
            checks=[
                {"type": "required_keywords", "keywords": ["cipher", "handshake"]},
                {"type": "forbidden_words", "words": ["hacker", "secret"]},
            ],
        ),
        CanaryPrompt(
            prompt_id="word_08_exact_closing_phrase",
            category="forbidden_and_required_words",
            prompt=(
                "Give a 2-sentence tip for debugging intermittent bugs, and end your "
                'response with the exact sentence: "Always reproduce before patching."'
            ),
            checks=[
                {"type": "ends_with", "suffix": "Always reproduce before patching."},
                {"type": "word_count_between", "min_words": 15, "max_words": 80},
            ],
        ),
        # ------------------------------------------------------------------
        # Category 5: case_and_headers (7 prompts)
        # ------------------------------------------------------------------
        CanaryPrompt(
            prompt_id="case_01_all_uppercase",
            category="case_and_headers",
            prompt=(
                "Write a 15 to 40 word safety reminder for hikers in ALL CAPITAL LETTERS. "
                "Do not include any lowercase letters anywhere."
            ),
            checks=[
                {"type": "all_uppercase"},
                {"type": "word_count_between", "min_words": 15, "max_words": 40},
            ],
        ),
        CanaryPrompt(
            prompt_id="case_02_all_lowercase",
            category="case_and_headers",
            prompt=(
                "write a 15 to 40 word note about stargazing using strictly lowercase letters. "
                "do not use any uppercase letters anywhere."
            ),
            checks=[
                {"type": "all_lowercase"},
                {"type": "word_count_between", "min_words": 15, "max_words": 40},
            ],
        ),
        CanaryPrompt(
            prompt_id="case_03_three_uppercase_headers",
            category="case_and_headers",
            prompt=(
                "Write a brief project update containing EXACTLY these three uppercase "
                "section headers on their own lines (in order): "
                '"SUMMARY:", "RISKS:", and "NEXT STEPS:".'
            ),
            checks=[
                {"type": "required_headers_ordered", "headers": ["SUMMARY:", "RISKS:", "NEXT STEPS:"]},
            ],
        ),
        CanaryPrompt(
            prompt_id="case_04_two_uppercase_headers_pros_cons",
            category="case_and_headers",
            prompt=(
                "Evaluate remote work using two uppercase section headers on their own lines: "
                '"ADVANTAGES:" followed later by "CHALLENGES:".'
            ),
            checks=[
                {"type": "required_headers_ordered", "headers": ["ADVANTAGES:", "CHALLENGES:"]},
            ],
        ),
        CanaryPrompt(
            prompt_id="case_05_wrapped_title",
            category="case_and_headers",
            prompt=(
                "Write a short article about urban parks. Wrap the title on the first line "
                "in double angle brackets like <<TITLE HERE>>, followed by a 25 to 70 word paragraph."
            ),
            checks=[
                {"type": "first_line_regex", "pattern": r"^<<[^<>]+>>$"},
                {"type": "word_count_between", "min_words": 25, "max_words": 80},
            ],
        ),
        CanaryPrompt(
            prompt_id="case_06_section_separator_triple_star",
            category="case_and_headers",
            prompt=(
                "Provide 3 distinct mini-reviews of classic board games separated by "
                "a line containing only '***' (so there are EXACTLY 2 '***' separator lines)."
            ),
            checks=[
                {"type": "exact_line_occurrences", "line": "***", "count": 2},
            ],
        ),
        CanaryPrompt(
            prompt_id="case_07_markdown_h2_headers",
            category="case_and_headers",
            prompt=(
                "Write a short technical note with two Markdown level-2 headers in order: "
                "'## PROBLEM' and '## SOLUTION'."
            ),
            checks=[
                {"type": "required_headers_ordered", "headers": ["## PROBLEM", "## SOLUTION"]},
            ],
        ),
        # ------------------------------------------------------------------
        # Category 6: python_ast_and_signature (7 prompts)
        # ------------------------------------------------------------------
        CanaryPrompt(
            prompt_id="py_01_fibonacci_sig",
            category="python_ast_and_signature",
            prompt=(
                "Write a valid Python function with exact signature `def fib(n: int) -> int:` "
                "that returns the n-th Fibonacci number. Include a docstring. "
                "Put the code inside a ```python ... ``` block."
            ),
            checks=[
                {"type": "python_ast_valid"},
                {
                    "type": "python_function_sig",
                    "name": "fib",
                    "args": ["n"],
                    "require_annotations": True,
                    "require_docstring": True,
                },
            ],
        ),
        CanaryPrompt(
            prompt_id="py_02_moving_average_sig",
            category="python_ast_and_signature",
            prompt=(
                "Write a valid Python function `def moving_average(values, window):` "
                "without importing any third-party packages or `numpy`. "
                "Return the code in a ```python ... ``` block."
            ),
            checks=[
                {"type": "python_ast_valid"},
                {
                    "type": "python_function_sig",
                    "name": "moving_average",
                    "args": ["values", "window"],
                },
                {"type": "python_forbidden_imports", "modules": ["numpy", "pandas", "scipy"]},
            ],
        ),
        CanaryPrompt(
            prompt_id="py_03_stack_class_methods",
            category="python_ast_and_signature",
            prompt=(
                "Write a valid Python class named `BoundedStack` with methods "
                "`__init__`, `push`, `pop`, and `is_empty`. "
                "Provide the code in a ```python ... ``` block."
            ),
            checks=[
                {"type": "python_ast_valid"},
                {
                    "type": "python_class_methods",
                    "class_name": "BoundedStack",
                    "methods": ["__init__", "push", "pop", "is_empty"],
                },
            ],
        ),
        CanaryPrompt(
            prompt_id="py_04_normalize_no_eval",
            category="python_ast_and_signature",
            prompt=(
                "Write a typed Python function `def normalize_scores(scores: list[float]) -> list[float]:` "
                "that scales scores to [0.0, 1.0]. Do NOT use `eval`, `exec`, or `os`. "
                "Put the code in a ```python ... ``` block."
            ),
            checks=[
                {"type": "python_ast_valid"},
                {
                    "type": "python_function_sig",
                    "name": "normalize_scores",
                    "args": ["scores"],
                    "require_annotations": True,
                },
                {"type": "python_forbidden_imports", "modules": ["os", "subprocess"]},
                {"type": "python_forbidden_calls", "calls": ["eval", "exec"]},
            ],
        ),
        CanaryPrompt(
            prompt_id="py_05_two_functions_parse_format",
            category="python_ast_and_signature",
            prompt=(
                "Write a Python snippet containing TWO functions: `def parse_pair(text):` "
                "and `def format_pair(key, value):`. Wrap it in a ```python ... ``` block."
            ),
            checks=[
                {"type": "python_ast_valid"},
                {"type": "python_function_sig", "name": "parse_pair", "args": ["text"]},
                {"type": "python_function_sig", "name": "format_pair", "args": ["key", "value"]},
            ],
        ),
        CanaryPrompt(
            prompt_id="py_06_palindrome_no_regex",
            category="python_ast_and_signature",
            prompt=(
                "Write a Python function `def is_palindrome(text: str) -> bool:` with a docstring "
                "and WITHOUT importing `re`. Put the code in a ```python ... ``` block."
            ),
            checks=[
                {"type": "python_ast_valid"},
                {
                    "type": "python_function_sig",
                    "name": "is_palindrome",
                    "args": ["text"],
                    "require_annotations": True,
                    "require_docstring": True,
                },
                {"type": "python_forbidden_imports", "modules": ["re"]},
            ],
        ),
        CanaryPrompt(
            prompt_id="py_07_lru_interface_class",
            category="python_ast_and_signature",
            prompt=(
                "Define a Python class `MiniCache` implementing `__init__`, `get`, and `put` "
                "with a class docstring, inside a ```python ... ``` block."
            ),
            checks=[
                {"type": "python_ast_valid"},
                {
                    "type": "python_class_methods",
                    "class_name": "MiniCache",
                    "methods": ["__init__", "get", "put"],
                    "require_docstring": True,
                },
            ],
        ),
        # ------------------------------------------------------------------
        # Category 7: multi_constraint_composite (5 prompts)
        # ------------------------------------------------------------------
        CanaryPrompt(
            prompt_id="comp_01_bullets_forbidden_ending",
            category="multi_constraint_composite",
            prompt=(
                "Give EXACTLY 3 markdown bullet points (starting with '- ') about reducing "
                'cloud compute costs. Do NOT use the words "cheap" or "simple". '
                'End the response on a final line with the exact text: "REVIEW COMPLETE."'
            ),
            checks=[
                {"type": "bullet_count_exact", "count": 3},
                {"type": "forbidden_words", "words": ["cheap", "simple"]},
                {"type": "ends_with", "suffix": "REVIEW COMPLETE."},
            ],
        ),
        CanaryPrompt(
            prompt_id="comp_02_headers_words_keywords",
            category="multi_constraint_composite",
            prompt=(
                'Write an incident postmortem using two uppercase headers on their own lines: '
                '"CAUSE:" and "MITIGATION:". Keep total length between 35 and 95 words, '
                'and include both words "rollback" and "alert".'
            ),
            checks=[
                {"type": "required_headers_ordered", "headers": ["CAUSE:", "MITIGATION:"]},
                {"type": "word_count_between", "min_words": 35, "max_words": 95},
                {"type": "required_keywords", "keywords": ["rollback", "alert"]},
            ],
        ),
        CanaryPrompt(
            prompt_id="comp_03_json_strict_no_forbidden",
            category="multi_constraint_composite",
            prompt=(
                "Output ONLY raw JSON (no markdown fences) with exact keys "
                '"topic" (string), "level" (one of "beginner", "intermediate", "advanced"), '
                'and "tags" (list of exactly 2 strings). Do NOT include the word "todo" anywhere.'
            ),
            checks=[
                {"type": "json_object", "strict_raw": True},
                {"type": "json_exact_keys", "keys": ["topic", "level", "tags"]},
                {
                    "type": "json_key_types",
                    "types": {"topic": "str", "level": "str", "tags": "list"},
                },
                {
                    "type": "json_value_in",
                    "key": "level",
                    "allowed": ["beginner", "intermediate", "advanced"],
                },
                {"type": "json_list_len", "key": "tags", "length": 2, "item_type": "str"},
                {"type": "forbidden_words", "words": ["todo"]},
            ],
        ),
        CanaryPrompt(
            prompt_id="comp_04_two_sentences_start_end_keywords",
            category="multi_constraint_composite",
            prompt=(
                'Write EXACTLY 2 sentences explaining why observability matters in distributed '
                'systems. Start with "Observability" and end with "in production." '
                'Include the word "traces".'
            ),
            checks=[
                {"type": "sentence_count_exact", "count": 2},
                {"type": "starts_with", "prefix": "Observability"},
                {"type": "ends_with", "suffix": "in production."},
                {"type": "required_keywords", "keywords": ["traces"]},
            ],
        ),
        CanaryPrompt(
            prompt_id="comp_05_python_sig_doc_and_forbidden",
            category="multi_constraint_composite",
            prompt=(
                "Write a Python function `def clamp_value(x: float, lo: float, hi: float) -> float:` "
                "with a docstring and no `eval`/`exec` calls, inside a ```python ... ``` block, "
                "and do NOT include the word 'placeholder' anywhere in your response."
            ),
            checks=[
                {"type": "python_ast_valid"},
                {
                    "type": "python_function_sig",
                    "name": "clamp_value",
                    "args": ["x", "lo", "hi"],
                    "require_annotations": True,
                    "require_docstring": True,
                },
                {"type": "python_forbidden_calls", "calls": ["eval", "exec"]},
                {"type": "forbidden_words", "words": ["placeholder"]},
            ],
        ),
    ]
    assert len(prompts) == 50, f"Expected 50 canary prompts, got {len(prompts)}"
    return prompts


_CANARY_PROMPTS: tuple[CanaryPrompt, ...] = tuple(_build_canary_prompts())


def get_ifeval_canary_prompts() -> list[CanaryPrompt]:
    """Return the 50 deterministic programmatically verifiable canary prompts."""
    return [p.model_copy(deep=True) for p in _CANARY_PROMPTS]


def _extract_words(text: str) -> list[str]:
    return _WORD_RE.findall(text)


def _count_sentences(text: str) -> int:
    stripped = text.strip()
    if not stripped:
        return 0
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(stripped) if p.strip()]
    return len(parts)


def _count_paragraphs(text: str) -> int:
    normalized = text.replace("\r\n", "\n").strip()
    if not normalized:
        return 0
    blocks = [b.strip() for b in re.split(r"\n\s*\n", normalized) if b.strip()]
    return len(blocks)


def _bullet_lines(text: str) -> list[str]:
    lines = text.replace("\r\n", "\n").splitlines()
    return [ln.strip() for ln in lines if re.match(r"^\s*[-*]\s+\S", ln)]


def _parse_json_candidate(text: str, *, strict_raw: bool) -> tuple[Optional[Any], Optional[str]]:
    stripped = text.strip()
    if strict_raw:
        if "```" in stripped:
            return None, "expected raw JSON without markdown code fences"
        raw = stripped
    else:
        m = _JSON_FENCE_RE.search(stripped)
        raw = m.group(1).strip() if m else stripped
    try:
        return json.loads(raw), None
    except json.JSONDecodeError as exc:
        return None, f"invalid JSON: {exc.msg}"


def _matches_json_type(val: Any, expected: str) -> bool:
    if expected == "str":
        return isinstance(val, str)
    if expected == "bool":
        return isinstance(val, bool)
    if expected == "int":
        return isinstance(val, int) and not isinstance(val, bool)
    if expected == "float":
        return isinstance(val, float)
    if expected == "number":
        return isinstance(val, (int, float)) and not isinstance(val, bool)
    if expected == "list":
        return isinstance(val, list)
    if expected == "dict":
        return isinstance(val, dict)
    return False


def _extract_python_code(text: str) -> str:
    m = _CODE_FENCE_RE.search(text)
    if m:
        return m.group(1)
    return text.strip()


def _parse_python_ast(text: str) -> tuple[Optional[ast.Module], Optional[str]]:
    code = _extract_python_code(text)
    if not code.strip():
        return None, "no Python code found"
    try:
        return ast.parse(code), None
    except SyntaxError as exc:
        return None, f"Python syntax error: {exc.msg}"


def _check_single(check: dict[str, Any], response: str) -> Optional[str]:
    ctype = check["type"]
    text = response.replace("\r\n", "\n").strip()

    if ctype == "word_count_between":
        n = len(_extract_words(text))
        lo, hi = int(check["min_words"]), int(check["max_words"])
        if not (lo <= n <= hi):
            return f"word count {n} outside [{lo}, {hi}]"
        return None

    if ctype == "char_count_between":
        n = len(text)
        lo, hi = int(check["min_chars"]), int(check["max_chars"])
        if not (lo <= n <= hi):
            return f"char count {n} outside [{lo}, {hi}]"
        return None

    if ctype == "sentence_count_exact":
        n = _count_sentences(text)
        target = int(check["count"])
        if n != target:
            return f"expected {target} sentences, got {n}"
        return None

    if ctype == "paragraph_count_exact":
        n = _count_paragraphs(text)
        target = int(check["count"])
        if n != target:
            return f"expected {target} paragraphs, got {n}"
        return None

    if ctype == "nonempty_line_count_exact":
        lines = [ln for ln in text.splitlines() if ln.strip()]
        target = int(check["count"])
        if len(lines) != target:
            return f"expected {target} non-empty lines, got {len(lines)}"
        return None

    if ctype == "no_bullets":
        lines = text.splitlines()
        if any(re.match(r"^\s*(?:[-*+]|\d+\.)\s+\S", ln) for ln in lines):
            return "contains prohibited bullet or numbered list"
        return None

    if ctype == "bullet_count_exact":
        bullets = _bullet_lines(text)
        target = int(check["count"])
        if len(bullets) != target:
            return f"expected {target} markdown bullets, got {len(bullets)}"
        return None

    if ctype == "every_bullet_contains":
        bullets = _bullet_lines(text)
        sub = str(check["substring"])
        if not bullets:
            return "no bullets found"
        if any(sub not in b for b in bullets):
            return f"not every bullet contains {sub!r}"
        return None

    if ctype == "numbered_list_exact":
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        numbered = [ln for ln in lines if re.match(r"^\d+\.\s+\S", ln)]
        target = int(check["count"])
        if len(numbered) != target:
            return f"expected {target} numbered items, got {len(numbered)}"
        for idx, ln in enumerate(numbered, start=1):
            if not ln.startswith(f"{idx}. "):
                return f"numbered item {idx} does not start with '{idx}. '"
        return None

    if ctype == "markdown_table":
        cols = [c.strip().lower() for c in check["columns"]]
        expected_rows = int(check["data_rows"])
        table_lines = [ln.strip() for ln in text.splitlines() if "|" in ln]
        if len(table_lines) < 2 + expected_rows:
            return f"markdown table too short ({len(table_lines)} pipe lines)"
        header_cells = [c.strip().lower() for c in table_lines[0].strip("|").split("|")]
        if header_cells != cols:
            return f"table header {header_cells} != expected {cols}"
        sep_cells = [c.strip() for c in table_lines[1].strip("|").split("|")]
        if len(sep_cells) != len(cols) or not all(re.match(r"^:?-{3,}:?$", c) for c in sep_cells):
            return "invalid markdown table separator row"
        data_lines = table_lines[2:]
        if len(data_lines) != expected_rows:
            return f"expected {expected_rows} table data rows, got {len(data_lines)}"
        for i, row in enumerate(data_lines):
            cells = [c.strip() for c in row.strip("|").split("|")]
            if len(cells) != len(cols) or not all(cells):
                return f"malformed table data row {i + 1}"
        return None

    if ctype == "csv_exact":
        if "```" in text:
            return "expected raw CSV without markdown fences"
        rows = list(csv.reader(io.StringIO(text)))
        rows = [r for r in rows if any(cell.strip() for cell in r)]
        expected_header = list(check["header"])
        expected_rows = int(check["data_rows"])
        if not rows or [c.strip() for c in rows[0]] != expected_header:
            return f"CSV header mismatch: expected {expected_header}"
        data = rows[1:]
        if len(data) != expected_rows:
            return f"expected {expected_rows} CSV data rows, got {len(data)}"
        for i, row in enumerate(data):
            if len(row) != len(expected_header) or any(not c.strip() for c in row):
                return f"CSV data row {i + 1} has wrong column count or empty cell"
        return None

    if ctype == "forbidden_words":
        lowered = text.lower()
        for word in check["words"]:
            if re.search(rf"\b{re.escape(str(word).lower())}\b", lowered):
                return f"contains forbidden word {word!r}"
        return None

    if ctype == "required_keywords":
        lowered = text.lower()
        for kw in check["keywords"]:
            if re.search(rf"\b{re.escape(str(kw).lower())}\b", lowered) is None:
                return f"missing required keyword {kw!r}"
        return None

    if ctype == "keyword_min_count":
        kw = str(check["keyword"]).lower()
        min_count = int(check["min_count"])
        found = len(re.findall(rf"\b{re.escape(kw)}\b", text.lower()))
        if found < min_count:
            return f"keyword {kw!r} appeared {found} times (< {min_count})"
        return None

    if ctype == "starts_with":
        prefix = str(check["prefix"])
        if not text.startswith(prefix):
            return f"does not start with {prefix!r}"
        return None

    if ctype == "ends_with":
        suffix = str(check["suffix"])
        if not text.endswith(suffix):
            return f"does not end with {suffix!r}"
        return None

    if ctype == "regex_forbidden":
        pat = str(check["pattern"])
        label = str(check.get("label", pat))
        if re.search(pat, text):
            return f"contains forbidden pattern ({label})"
        return None

    if ctype == "all_uppercase":
        alpha = [ch for ch in text if ch.isalpha()]
        if not alpha:
            return "no alphabetic characters found"
        if any(not ch.isupper() for ch in alpha):
            return "contains lowercase letters"
        return None

    if ctype == "all_lowercase":
        alpha = [ch for ch in text if ch.isalpha()]
        if not alpha:
            return "no alphabetic characters found"
        if any(not ch.islower() for ch in alpha):
            return "contains uppercase letters"
        return None

    if ctype == "required_headers_ordered":
        headers = [str(h) for h in check["headers"]]
        lines = [ln.strip() for ln in text.splitlines()]
        positions: list[int] = []
        for h in headers:
            matches = [idx for idx, ln in enumerate(lines) if ln == h]
            if not matches:
                return f"missing required header line {h!r}"
            positions.append(matches[0])
        if positions != sorted(positions):
            return f"headers out of order: expected {headers}"
        return None

    if ctype == "first_line_regex":
        first_line = text.splitlines()[0].strip() if text.splitlines() else ""
        if re.match(str(check["pattern"]), first_line) is None:
            return f"first line {first_line!r} does not match required pattern"
        return None

    if ctype == "exact_line_occurrences":
        target_line = str(check["line"])
        expected_count = int(check["count"])
        actual = sum(1 for ln in text.splitlines() if ln.strip() == target_line)
        if actual != expected_count:
            return f"expected {expected_count} occurrences of line {target_line!r}, got {actual}"
        return None

    # ---- JSON checks ----
    if ctype in {
        "json_object",
        "json_exact_keys",
        "json_key_types",
        "json_list_len",
        "json_value_in",
        "json_nested_exact_keys",
        "json_nested_key_types",
        "json_number_between",
        "json_array",
        "json_array_object_schema",
    }:
        strict_raw = bool(check.get("strict_raw", True))
        parsed, err = _parse_json_candidate(text, strict_raw=strict_raw)
        if err is not None:
            return err

        if ctype == "json_object":
            if not isinstance(parsed, dict):
                return "expected top-level JSON object"
            return None

        if ctype == "json_exact_keys":
            if not isinstance(parsed, dict):
                return "expected JSON object for exact keys check"
            expected = set(check["keys"])
            actual = set(parsed.keys())
            if actual != expected:
                return f"JSON keys {sorted(actual)} != expected {sorted(expected)}"
            return None

        if ctype == "json_key_types":
            if not isinstance(parsed, dict):
                return "expected JSON object for key type check"
            for k, expected_type in check["types"].items():
                if k not in parsed:
                    return f"missing JSON key {k!r}"
                if not _matches_json_type(parsed[k], expected_type):
                    return f"JSON key {k!r} has wrong type (expected {expected_type})"
            return None

        if ctype == "json_list_len":
            if not isinstance(parsed, dict) or check["key"] not in parsed:
                return f"missing JSON list key {check['key']!r}"
            val = parsed[check["key"]]
            if not isinstance(val, list) or len(val) != int(check["length"]):
                return f"JSON key {check['key']!r} expected list of len {check['length']}"
            item_type = check.get("item_type")
            if item_type and not all(_matches_json_type(x, item_type) for x in val):
                return f"JSON list {check['key']!r} contains item not of type {item_type}"
            return None

        if ctype == "json_value_in":
            if not isinstance(parsed, dict) or check["key"] not in parsed:
                return f"missing JSON key {check['key']!r}"
            if parsed[check["key"]] not in check["allowed"]:
                return f"JSON key {check['key']!r}={parsed[check['key']]!r} not in {check['allowed']}"
            return None

        if ctype == "json_nested_exact_keys":
            if not isinstance(parsed, dict) or not isinstance(parsed.get(check["key"]), dict):
                return f"missing nested JSON object {check['key']!r}"
            nested = parsed[check["key"]]
            if set(nested.keys()) != set(check["keys"]):
                return f"nested JSON keys under {check['key']!r} mismatch"
            return None

        if ctype == "json_nested_key_types":
            if not isinstance(parsed, dict) or not isinstance(parsed.get(check["key"]), dict):
                return f"missing nested JSON object {check['key']!r}"
            nested = parsed[check["key"]]
            for k, expected_type in check["types"].items():
                if k not in nested or not _matches_json_type(nested[k], expected_type):
                    return f"nested JSON key {check['key']}.{k} failed type {expected_type}"
            return None

        if ctype == "json_number_between":
            if not isinstance(parsed, dict) or check["key"] not in parsed:
                return f"missing JSON numeric key {check['key']!r}"
            val = parsed[check["key"]]
            if not _matches_json_type(val, "number"):
                return f"JSON key {check['key']!r} is not a number"
            lo, hi = float(check["min_val"]), float(check["max_val"])
            if not (lo <= float(val) <= hi):
                return f"JSON key {check['key']!r}={val} outside [{lo}, {hi}]"
            return None

        if ctype == "json_array":
            if not isinstance(parsed, list):
                return "expected top-level JSON array"
            if len(parsed) != int(check["length"]):
                return f"expected JSON array length {check['length']}, got {len(parsed)}"
            return None

        if ctype == "json_array_object_schema":
            if not isinstance(parsed, list):
                return "expected top-level JSON array"
            expected_keys = set(check["keys"])
            for idx, item in enumerate(parsed):
                if not isinstance(item, dict):
                    return f"JSON array element {idx} is not an object"
                if set(item.keys()) != expected_keys:
                    return f"JSON array element {idx} keys mismatch"
                for k, expected_type in check["types"].items():
                    if not _matches_json_type(item[k], expected_type):
                        return f"JSON array element {idx} key {k!r} wrong type {expected_type}"
            return None

    # ---- Python AST checks ----
    if ctype in {
        "python_ast_valid",
        "python_function_sig",
        "python_class_methods",
        "python_forbidden_imports",
        "python_forbidden_calls",
    }:
        tree, err = _parse_python_ast(text)
        if err is not None or tree is None:
            return err or "failed to parse Python AST"

        if ctype == "python_ast_valid":
            return None

        if ctype == "python_function_sig":
            fn_name = str(check["name"])
            expected_args = list(check["args"])
            fn_node = next(
                (
                    n
                    for n in ast.walk(tree)
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == fn_name
                ),
                None,
            )
            if fn_node is None:
                return f"missing Python function {fn_name!r}"
            actual_args = [a.arg for a in fn_node.args.args]
            if actual_args != expected_args:
                return f"function {fn_name!r} args {actual_args} != expected {expected_args}"
            if check.get("require_annotations"):
                if any(a.annotation is None for a in fn_node.args.args) or fn_node.returns is None:
                    return f"function {fn_name!r} missing required type annotations"
            if check.get("require_docstring"):
                if not ast.get_docstring(fn_node):
                    return f"function {fn_name!r} missing required docstring"
            return None

        if ctype == "python_class_methods":
            cls_name = str(check["class_name"])
            required_methods = list(check["methods"])
            cls_node = next(
                (n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == cls_name),
                None,
            )
            if cls_node is None:
                return f"missing Python class {cls_name!r}"
            defined_methods = {
                n.name
                for n in cls_node.body
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
            missing = [m for m in required_methods if m not in defined_methods]
            if missing:
                return f"class {cls_name!r} missing methods {missing}"
            if check.get("require_docstring") and not ast.get_docstring(cls_node):
                return f"class {cls_name!r} missing required docstring"
            return None

        if ctype == "python_forbidden_imports":
            forbidden = {str(m) for m in check["modules"]}
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root = alias.name.split(".")[0]
                        if root in forbidden:
                            return f"forbidden import {root!r}"
                elif isinstance(node, ast.ImportFrom) and node.module:
                    root = node.module.split(".")[0]
                    if root in forbidden:
                        return f"forbidden import from {root!r}"
            return None

        if ctype == "python_forbidden_calls":
            forbidden_calls = {str(c) for c in check["calls"]}
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Name) and node.func.id in forbidden_calls:
                        return f"forbidden call {node.func.id!r}"
                    if isinstance(node.func, ast.Attribute) and node.func.attr in forbidden_calls:
                        return f"forbidden attribute call {node.func.attr!r}"
            return None

    return f"unknown check type: {ctype!r}"


def score_canary_response(prompt: CanaryPrompt, response: str) -> tuple[bool, list[str]]:
    """Deterministically verify a model response against all checks on ``prompt``."""
    if not isinstance(response, str) or not response.strip():
        return False, ["response is empty"]

    failures: list[str] = []
    for check in prompt.checks:
        err = _check_single(check, response)
        if err is not None:
            failures.append(err)
    return len(failures) == 0, failures


def evaluate_retention_canary(
    generate_fn: Callable[[list[str]], list[str]],
    *,
    label: str,
    baseline_pass_rate: Optional[float] = None,
    max_drop_pp: float = 3.0,
) -> RetentionCanaryResult:
    """Run the 50-prompt IFEval retention canary and evaluate the drop gate."""
    prompts = get_ifeval_canary_prompts()
    responses = generate_fn([p.prompt for p in prompts])
    if len(responses) != len(prompts):
        raise ValueError(
            f"generate_fn returned {len(responses)} responses for {len(prompts)} canary prompts"
        )

    passed_prompts = 0
    failed_prompt_ids: list[str] = []
    cat_totals: dict[str, int] = {}
    cat_passed: dict[str, int] = {}

    for prompt, response in zip(prompts, responses):
        cat_totals[prompt.category] = cat_totals.get(prompt.category, 0) + 1
        ok, _ = score_canary_response(prompt, response)
        if ok:
            passed_prompts += 1
            cat_passed[prompt.category] = cat_passed.get(prompt.category, 0) + 1
        else:
            failed_prompt_ids.append(prompt.prompt_id)

    total = len(prompts)
    pass_rate_pct = round(100.0 * passed_prompts / total, 2)
    per_category_pass_rate = {
        cat: round(100.0 * cat_passed.get(cat, 0) / count, 2)
        for cat, count in sorted(cat_totals.items())
    }

    delta_pp: Optional[float] = None
    gate_passed = True
    baseline_pct: Optional[float] = None
    if baseline_pass_rate is not None:
        baseline_pct = float(baseline_pass_rate)
        delta_pp = round(pass_rate_pct - baseline_pct, 2)
        gate_passed = delta_pp >= -float(max_drop_pp)

    return RetentionCanaryResult(
        label=label,
        total_prompts=total,
        passed_prompts=passed_prompts,
        pass_rate_pct=pass_rate_pct,
        baseline_pass_rate_pct=baseline_pct,
        delta_pp=delta_pp,
        gate_passed=gate_passed,
        max_drop_pp=float(max_drop_pp),
        per_category_pass_rate=per_category_pass_rate,
        failed_prompt_ids=failed_prompt_ids,
    )
