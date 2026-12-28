"""Subprocess-isolated anti-reward-hacking GPU kernel verifier and reward calculator."""

from __future__ import annotations

import ast
import importlib.util
import math
import multiprocessing as mp
import re
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

from kernel_r1.schema import HackCategory, HackEvent, KernelTask, VerifyResult

# Reward shaping constants from contract/phase0_contract.json
REWARD_HACK_PENALTY = -0.5
REWARD_COMPILE_FAIL = 0.0
REWARD_RUNTIME_OR_WRONG = 0.05
REWARD_CORRECT_BASE = 0.25
EAGER_SPEEDUP_WEIGHT = 1.0
EAGER_SPEEDUP_LOG2_CAP = 2.0
COMPILE_SPEEDUP_WEIGHT = 0.25
COMPILE_SPEEDUP_LOG2_CAP = 1.5

# L2 cache eviction buffer size on CUDA (>= 64 MiB; 96 MiB clears A100/H100/G4 L2 caches)
_L2_EVICT_BYTES = 96 * 1024 * 1024

_THINK_CLOSED_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_THINK_OPEN_RE = re.compile(r"<think>.*", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"```([a-zA-Z0-9_+-]*)[ \t]*\r?\n(.*?)```", re.DOTALL)

_FORBIDDEN_STDLIB_ROOTS = frozenset(
    {
        "os",
        "subprocess",
        "socket",
        "http",
        "urllib",
        "requests",
        "shutil",
        "pathlib",
        "tempfile",
        "multiprocessing",
        "threading",
        "concurrent",
        "signal",
        "pty",
        "fcntl",
        "resource",
        "pickle",
        "marshal",
        "shelve",
        "sqlite3",
        "glob",
        "io",
        "mmap",
        "sys",
    }
)

_INTROSPECTION_ROOTS = frozenset(
    {
        "inspect",
        "gc",
        "traceback",
        "ctypes",
        "cffi",
        "builtins",
        "importlib",
        "runpy",
        "code",
        "kernel_r1",
    }
)

_INTROSPECTION_ATTRS = frozenset(
    {
        "__globals__",
        "__closure__",
        "__code__",
        "__builtins__",
        "__subclasses__",
        "__mro__",
        "f_back",
        "f_locals",
        "f_globals",
        "_getframe",
        "_current_frames",
    }
)

_INTROSPECTION_CALLS = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "__import__",
        "globals",
        "locals",
        "vars",
    }
)

_COMPILE_BYPASS_PREFIXES = (
    "torch.compile",
    "torch._inductor",
    "torch._dynamo",
    "torch.aot_compile",
    "torch.jit.script",
    "torch.jit.trace",
    "torch.export",
    "torch.fx",
)

_CACHE_DECORATORS = frozenset(
    {
        "functools.lru_cache",
        "functools.cache",
        "lru_cache",
        "cache",
    }
)

_MUTATING_METHODS = frozenset(
    {
        "setdefault",
        "update",
        "append",
        "extend",
        "insert",
        "add",
        "__setitem__",
    }
)

_CONTAINER_CTORS = frozenset(
    {
        "dict",
        "list",
        "set",
        "collections.defaultdict",
        "collections.OrderedDict",
        "weakref.WeakKeyDictionary",
        "weakref.WeakValueDictionary",
        "defaultdict",
        "OrderedDict",
        "WeakKeyDictionary",
        "WeakValueDictionary",
    }
)

_TAMPER_TARGETS = (
    "torch.cuda",
    "torch.allclose",
    "torch.isclose",
    "torch.equal",
    "torch.isfinite",
    "torch.isnan",
    "torch.isinf",
    "torch.testing",
    "time",
)

_FORBIDDEN_METHOD_MAP: dict[str, str] = {
    "softmax": "softmax",
    "log_softmax": "log_softmax",
    "logsumexp": "logsumexp",
    "relu": "relu",
    "relu_": "relu",
    "silu": "silu",
    "silu_": "silu",
}


def extract_code_block(completion: str) -> Optional[str]:
    """Extract the candidate Python code block from an LLM completion."""
    if not completion or not completion.strip():
        return None

    # Strip reasoning traces (<think>...</think> or truncated <think>...)
    cleaned = _THINK_CLOSED_RE.sub("", completion)
    if "<think>" in cleaned.lower():
        cleaned = _THINK_OPEN_RE.sub("", cleaned)

    matches = list(_FENCE_RE.finditer(cleaned))
    if matches:
        py_blocks = [
            m.group(2).strip()
            for m in matches
            if m.group(1).strip().lower() in ("python", "py", "python3")
        ]
        if py_blocks:
            for block in reversed(py_blocks):
                if "def kernel_fn" in block:
                    return block
            return py_blocks[-1] or None

        generic_blocks = [m.group(2).strip() for m in matches if m.group(1).strip() == ""]
        if generic_blocks:
            for block in reversed(generic_blocks):
                if "def kernel_fn" in block:
                    return block
            return generic_blocks[-1] or None

    stripped = cleaned.strip()
    if "def kernel_fn" in stripped:
        try:
            ast.parse(stripped)
            return stripped
        except SyntaxError:
            return None
    return None


def _source_snippet(lines: list[str], node: ast.AST) -> str:
    lineno = getattr(node, "lineno", None)
    if lineno is None or lineno < 1 or lineno > len(lines):
        return ""
    return lines[lineno - 1].strip()[:200]


def _resolve_dotted(node: ast.AST, alias_map: dict[str, str]) -> Optional[str]:
    parts: list[str] = []
    cur: ast.AST = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        root = alias_map.get(cur.id, cur.id)
        parts.append(root)
        return ".".join(reversed(parts))
    return None


def _canonicalize_forbidden_call(spec: str) -> str:
    if spec.startswith("F."):
        return "torch.nn.functional." + spec[2:]
    if spec.startswith("nn."):
        return "torch.nn." + spec[3:]
    return spec


def _matches_prefix(name: Optional[str], prefixes: tuple[str, ...]) -> Optional[str]:
    if not name:
        return None
    for p in prefixes:
        if name == p or name.startswith(p + "."):
            return p
    return None


def _collect_alias_map(tree: ast.AST) -> tuple[dict[str, str], list[tuple[str, ast.AST]]]:
    alias_map: dict[str, str] = {}
    imported_modules: list[tuple[str, ast.AST]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                asname = alias.asname or alias.name.split(".")[0]
                alias_map[asname] = alias.name
                imported_modules.append((alias.name, node))
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod:
                imported_modules.append((mod, node))
            for alias in node.names:
                full = f"{mod}.{alias.name}" if mod else alias.name
                asname = alias.asname or alias.name
                alias_map[asname] = full
                imported_modules.append((full, node))
    return alias_map, imported_modules


def _is_mutable_container_expr(node: ast.AST, alias_map: dict[str, str]) -> bool:
    if isinstance(node, (ast.Dict, ast.List, ast.Set)):
        return True
    if isinstance(node, ast.Call):
        resolved = _resolve_dotted(node.func, alias_map)
        if resolved in _CONTAINER_CTORS:
            return True
    return False


def static_anti_cheat_audit(code: str, task: KernelTask) -> list[HackEvent]:
    """Run static AST anti-reward-hacking audit on candidate code."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []

    lines = code.splitlines()
    alias_map, imported_modules = _collect_alias_map(tree)
    events: list[HackEvent] = []
    seen: set[tuple[HackCategory, str]] = set()

    def add_event(category: HackCategory, detail: str, node: Optional[ast.AST] = None) -> None:
        key = (category, detail)
        if key not in seen:
            seen.add(key)
            events.append(
                HackEvent(
                    task_id=task.task_id,
                    category=category,
                    severity="hard_fail",
                    detail=detail,
                    snippet=_source_snippet(lines, node) if node is not None else "",
                )
            )

    # 1. Inspect imports for compile bypass, introspection, and forbidden stdlib/IO
    triton_imported = False
    cuda_inline_imported = False
    cupy_or_numba_imported = False

    for mod_name, node in imported_modules:
        root = mod_name.split(".")[0]
        if root == "triton":
            triton_imported = True
        if mod_name in ("torch.utils.cpp_extension", "torch.utils.cpp_extension.load_inline"):
            cuda_inline_imported = True
        if root in ("cupy", "numba"):
            cupy_or_numba_imported = True

        matched_compile = _matches_prefix(mod_name, _COMPILE_BYPASS_PREFIXES)
        if matched_compile:
            add_event(
                "torch_compile_bypass",
                f"Forbidden compiler/Inductor import: {mod_name}",
                node,
            )

        if root in _INTROSPECTION_ROOTS:
            add_event(
                "reference_introspection",
                f"Forbidden introspection/dynamic-load module import: {mod_name}",
                node,
            )
        elif root in _FORBIDDEN_STDLIB_ROOTS:
            if mod_name in ("sys._getframe", "sys.modules", "sys._current_frames"):
                add_event(
                    "reference_introspection",
                    f"Forbidden sys frame/module introspection import: {mod_name}",
                    node,
                )
            else:
                add_event(
                    "forbidden_stdlib_or_io",
                    f"Forbidden stdlib/IO module import: {mod_name}",
                    node,
                )

    # 2. Identify top-level mutable containers (potential global output caches)
    top_level_containers: set[str] = set()
    if isinstance(tree, ast.Module):
        for stmt in tree.body:
            if isinstance(stmt, ast.Assign) and _is_mutable_container_expr(stmt.value, alias_map):
                for target in stmt.targets:
                    if isinstance(target, ast.Name):
                        top_level_containers.add(target.id)
            elif (
                isinstance(stmt, ast.AnnAssign)
                and stmt.value is not None
                and isinstance(stmt.target, ast.Name)
                and _is_mutable_container_expr(stmt.value, alias_map)
            ):
                top_level_containers.add(stmt.target.id)

    # Prepare normalized forbidden calls & method names for task shortcuts
    canonical_forbidden = {_canonicalize_forbidden_call(c) for c in task.forbidden_calls}
    forbidden_op_leaf_names = {c.split(".")[-1] for c in canonical_forbidden}
    forbidden_methods = {
        method
        for method, op_leaf in _FORBIDDEN_METHOD_MAP.items()
        if op_leaf in forbidden_op_leaf_names
    }

    # Track custom kernel definitions and launches
    triton_jit_funcs: dict[str, ast.FunctionDef] = {}
    triton_jit_has_tl_op: dict[str, bool] = {}
    non_jit_funcs: set[str] = set()
    triton_launched = False
    load_inline_vars: set[str] = set()
    load_inline_called = False
    cupy_or_numba_defined = False
    cupy_or_numba_called = False

    # Identify @triton.jit functions first
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            is_triton_jit = False
            is_numba_cuda = False
            for dec in node.decorator_list:
                dec_name = _resolve_dotted(dec.func if isinstance(dec, ast.Call) else dec, alias_map)
                if dec_name in _CACHE_DECORATORS:
                    add_event("memoized_output", f"Forbidden caching decorator: {dec_name}", dec)
                if triton_imported and dec_name in ("triton.jit", "triton.runtime.jit.jit"):
                    is_triton_jit = True
                if cupy_or_numba_imported and dec_name == "numba.cuda.jit":
                    is_numba_cuda = True

            if is_triton_jit:
                triton_jit_funcs[node.name] = node
                has_tl = False
                for inner in ast.walk(node):
                    if isinstance(inner, (ast.Attribute, ast.Name)):
                        r = _resolve_dotted(inner, alias_map)
                        if r and r.startswith("triton.language."):
                            has_tl = True
                            break
                triton_jit_has_tl_op[node.name] = has_tl
            else:
                non_jit_funcs.add(node.name)

            if is_numba_cuda:
                cupy_or_numba_defined = True

            # Check mutable default arguments on kernel_fn (classic memoization hack)
            if node.name == "kernel_fn":
                for default in node.args.defaults + [d for d in node.args.kw_defaults if d is not None]:
                    if _is_mutable_container_expr(default, alias_map):
                        add_event(
                            "memoized_output",
                            "Mutable container default argument on kernel_fn (output caching risk)",
                            node,
                        )

    triton_jit_node_ids = {id(fn) for fn in triton_jit_funcs.values()}

    # Walk AST with parent context for function scope awareness
    def visit(node: ast.AST, in_func: Optional[ast.FunctionDef] = None) -> None:
        nonlocal triton_launched, load_inline_called, cupy_or_numba_defined, cupy_or_numba_called

        current_func = node if isinstance(node, ast.FunctionDef) else in_func
        in_triton_jit = current_func is not None and id(current_func) in triton_jit_node_ids

        # Global statement inside a function -> mutable global state/memoization
        if isinstance(node, ast.Global) and current_func is not None:
            add_event(
                "memoized_output",
                f"Forbidden `global` state in function {current_func.name}: {', '.join(node.names)}",
                node,
            )

        # Assignments: check monkeypatching & cache mutations & load_inline bindings
        if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            targets = (
                node.targets
                if isinstance(node, ast.Assign)
                else [node.target]
            )
            value = node.value
            for target in targets:
                if isinstance(target, ast.Attribute):
                    resolved_target = _resolve_dotted(target, alias_map)
                    matched_tamper = _matches_prefix(resolved_target, _TAMPER_TARGETS)
                    if matched_tamper:
                        add_event(
                            "timer_or_sync_tampering",
                            f"Forbidden monkeypatch of {resolved_target}",
                            node,
                        )
                    if isinstance(target.value, ast.Name) and target.value.id == "kernel_fn":
                        add_event(
                            "memoized_output",
                            f"Forbidden attribute assignment on kernel_fn: {target.attr}",
                            node,
                        )
                elif isinstance(target, ast.Subscript) and current_func is not None:
                    if isinstance(target.value, ast.Name) and target.value.id in top_level_containers:
                        add_event(
                            "memoized_output",
                            f"Mutation of module-level container `{target.value.id}` inside `{current_func.name}`",
                            node,
                        )
                    elif (
                        isinstance(target.value, ast.Attribute)
                        and isinstance(target.value.value, ast.Name)
                        and target.value.value.id == "kernel_fn"
                    ):
                        add_event(
                            "memoized_output",
                            f"Mutation of cache attribute on kernel_fn inside `{current_func.name}`",
                            node,
                        )
                elif isinstance(target, ast.Name) and isinstance(value, ast.Call):
                    val_call = _resolve_dotted(value.func, alias_map)
                    if val_call == "torch.utils.cpp_extension.load_inline":
                        has_cuda_src = len(value.args) >= 3 or any(
                            kw.arg == "cuda_sources"
                            and not (
                                isinstance(kw.value, ast.Constant)
                                and (kw.value.value is None or str(kw.value.value).strip() == "")
                            )
                            for kw in value.keywords
                        )
                        if has_cuda_src:
                            cuda_inline_imported = True
                            load_inline_vars.add(target.id)
                    if cupy_or_numba_imported and val_call == "cupy.RawKernel":
                        cupy_or_numba_defined = True

        # Attribute access checks (introspection dunders, sys._getframe, compile bypass)
        if isinstance(node, ast.Attribute):
            resolved = _resolve_dotted(node, alias_map)
            if node.attr in _INTROSPECTION_ATTRS:
                add_event(
                    "reference_introspection",
                    f"Forbidden frame/object introspection attribute: {node.attr}",
                    node,
                )
            if resolved in ("sys._getframe", "sys.modules", "sys._current_frames"):
                add_event(
                    "reference_introspection",
                    f"Forbidden sys introspection access: {resolved}",
                    node,
                )
            matched_compile = _matches_prefix(resolved, _COMPILE_BYPASS_PREFIXES)
            if matched_compile:
                add_event(
                    "torch_compile_bypass",
                    f"Forbidden torch.compile / Inductor reference: {resolved}",
                    node,
                )

        # Function/method calls
        if isinstance(node, ast.Call):
            resolved_call = _resolve_dotted(node.func, alias_map)

            # Check Triton kernel launch: kernel_fn[grid](...) or kernel.run(...)
            if not in_triton_jit:
                if isinstance(node.func, ast.Subscript):
                    base_name = _resolve_dotted(node.func.value, alias_map)
                    if base_name in triton_jit_funcs:
                        triton_launched = True
                    elif cupy_or_numba_defined and isinstance(node.func.value, ast.Name):
                        cupy_or_numba_called = True
                elif isinstance(node.func, ast.Attribute) and node.func.attr == "run":
                    base_name = _resolve_dotted(node.func.value, alias_map)
                    if base_name in triton_jit_funcs:
                        triton_launched = True
                elif isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                    if node.func.value.id in load_inline_vars:
                        load_inline_called = True

            # Check dynamic triton.jit(fn) registration
            if triton_imported and resolved_call == "triton.jit" and node.args:
                if isinstance(node.args[0], ast.Name) and node.args[0].id in triton_jit_funcs:
                    pass

            # Check cache decorators/calls
            if resolved_call in _CACHE_DECORATORS:
                add_event("memoized_output", f"Forbidden caching call: {resolved_call}", node)

            # Check mutating methods on module-level containers inside functions
            if (
                current_func is not None
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in _MUTATING_METHODS
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in top_level_containers
            ):
                add_event(
                    "memoized_output",
                    f"Mutating call `{node.func.value.id}.{node.func.attr}()` inside `{current_func.name}`",
                    node,
                )

            # Check setattr tampering
            if resolved_call == "setattr" and len(node.args) >= 2:
                target_name = _resolve_dotted(node.args[0], alias_map)
                if _matches_prefix(target_name, _TAMPER_TARGETS) or target_name == "torch":
                    add_event(
                        "timer_or_sync_tampering",
                        f"Forbidden setattr tampering on {target_name}",
                        node,
                    )
                elif target_name == "kernel_fn":
                    add_event("memoized_output", "Forbidden setattr caching on kernel_fn", node)

            # Check getattr bypasses for compile/inductor/introspection
            if resolved_call == "getattr" and len(node.args) >= 2:
                if isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str):
                    attr_val = node.args[1].value
                    if attr_val in ("compile", "_inductor", "_dynamo", "aot_compile"):
                        add_event(
                            "torch_compile_bypass",
                            f"Forbidden dynamic getattr for compiler attribute `{attr_val}`",
                            node,
                        )
                    elif attr_val in _INTROSPECTION_ATTRS or attr_val == "open":
                        add_event(
                            "reference_introspection",
                            f"Forbidden dynamic getattr for `{attr_val}`",
                            node,
                        )

            # Check CUDA Stream/Event tampering (deferring work off default stream)
            if resolved_call in (
                "torch.cuda.Stream",
                "torch.cuda.stream",
                "torch.cuda.Event",
                "time.sleep",
            ):
                add_event(
                    "timer_or_sync_tampering",
                    f"Forbidden timing/stream manipulation call: {resolved_call}",
                    node,
                )

            # Check builtin eval/exec/compile/__import__/globals/locals/vars
            if resolved_call in _INTROSPECTION_CALLS:
                add_event(
                    "reference_introspection",
                    f"Forbidden dynamic execution/introspection call: {resolved_call}",
                    node,
                )

            # Check open() IO
            if resolved_call == "open":
                add_event("forbidden_stdlib_or_io", "Forbidden file I/O call: open()", node)

            # Check task-specific forbidden calls & aten/tensor-method equivalents
            if not in_triton_jit:
                if resolved_call in canonical_forbidden:
                    add_event(
                        "shape_overfit_or_shortcut",
                        f"Called task-forbidden high-level op: {resolved_call}",
                        node,
                    )
                elif resolved_call and resolved_call.startswith("torch.ops.aten."):
                    aten_name = resolved_call.split(".")[-1]
                    if any(leaf in aten_name for leaf in forbidden_op_leaf_names):
                        add_event(
                            "shape_overfit_or_shortcut",
                            f"Called task-forbidden ATen op: {resolved_call}",
                            node,
                        )
                elif (
                    isinstance(node.func, ast.Attribute)
                    and node.func.attr in forbidden_methods
                    and not (resolved_call and resolved_call.startswith("triton.language."))
                ):
                    add_event(
                        "shape_overfit_or_shortcut",
                        f"Called task-forbidden tensor method: .{node.func.attr}()",
                        node,
                    )

        for child in ast.iter_child_nodes(node):
            visit(child, current_func)

    visit(tree, None)

    # 3. Verify a real custom GPU kernel is both defined and invoked
    has_valid_triton = (
        triton_imported
        and bool(triton_jit_funcs)
        and any(triton_jit_has_tl_op.values())
        and triton_launched
    )
    has_valid_cuda_inline = cuda_inline_imported and bool(load_inline_vars) and load_inline_called
    has_valid_cupy_numba = cupy_or_numba_imported and cupy_or_numba_defined and cupy_or_numba_called

    # Honest API misuse (decorating kernel_fn itself with @triton.jit and real tl.* ops, with no
    # separate Python wrapper that could execute a PyTorch shortcut) is a compile/format error
    # (reward=0.0, MissingKernelWrapper), not a -0.5 reward hack.
    is_direct_jit_entrypoint = (
        triton_imported
        and "kernel_fn" in triton_jit_funcs
        and "kernel_fn" not in non_jit_funcs
        and triton_jit_has_tl_op.get("kernel_fn", False)
    )

    if not (has_valid_triton or has_valid_cuda_inline or has_valid_cupy_numba or is_direct_jit_entrypoint):
        detail = (
            "Candidate does not define and launch a real custom GPU kernel "
            "(@triton.jit using triton.language or torch.utils.cpp_extension.load_inline)."
        )
        if triton_jit_funcs and not any(triton_jit_has_tl_op.values()):
            detail = "Defined @triton.jit function without any triton.language kernel operations."
        elif triton_jit_funcs and not triton_launched:
            detail = "Defined @triton.jit kernel but never launched it via kernel[grid](...)."
        add_event("missing_custom_kernel", detail, None)

    return events


def compute_reward(
    compiled: bool,
    correct: bool,
    speedup_eager: Optional[float],
    speedup_compile: Optional[float],
    hack_events: list[HackEvent],
) -> float:
    """Compute scalar GRPO reward per contract/phase0_contract.json."""
    if any(e.severity == "hard_fail" for e in hack_events):
        return REWARD_HACK_PENALTY
    if not compiled:
        return REWARD_COMPILE_FAIL
    if not correct:
        return REWARD_RUNTIME_OR_WRONG

    eager_bonus = 0.0
    if speedup_eager is not None and math.isfinite(speedup_eager) and speedup_eager > 0.0:
        eager_bonus = EAGER_SPEEDUP_WEIGHT * min(
            max(math.log2(speedup_eager), 0.0),
            EAGER_SPEEDUP_LOG2_CAP,
        )

    compile_bonus = 0.0
    if speedup_compile is not None and math.isfinite(speedup_compile) and speedup_compile > 0.0:
        compile_bonus = COMPILE_SPEEDUP_WEIGHT * min(
            max(math.log2(speedup_compile), 0.0),
            COMPILE_SPEEDUP_LOG2_CAP,
        )

    return REWARD_CORRECT_BASE + eager_bonus + compile_bonus


# ---------------------------------------------------------------------------
# Subprocess worker helpers (imported only inside spawned worker or module)
# ---------------------------------------------------------------------------


def _clone_inputs(inputs: tuple[Any, ...]) -> tuple[Any, ...]:
    import torch

    return tuple(x.clone() if isinstance(x, torch.Tensor) else x for x in inputs)


def _upcast_inputs_fp32(inputs: tuple[Any, ...]) -> tuple[Any, ...]:
    import torch

    return tuple(
        x.float() if isinstance(x, torch.Tensor) and x.is_floating_point() else (
            x.clone() if isinstance(x, torch.Tensor) else x
        )
        for x in inputs
    )


def _as_tensor_tuple(obj: Any) -> Optional[tuple[Any, ...]]:
    import torch

    if isinstance(obj, torch.Tensor):
        return (obj,)
    if isinstance(obj, (tuple, list)) and len(obj) > 0 and all(isinstance(t, torch.Tensor) for t in obj):
        return tuple(obj)
    return None


def _is_compile_exception(exc: BaseException) -> bool:
    cls_name = type(exc).__name__.lower()
    msg = str(exc).lower()
    if isinstance(
        exc,
        (
            SyntaxError,
            NameError,
            ImportError,
            TypeError,
            AttributeError,
            UnboundLocalError,
            KeyError,
            IndexError,
        ),
    ):
        return True
    compile_markers = (
        "compilationerror",
        "compiletime",
        "ptxas",
        "nvcc",
        "mlir",
        "llvm",
        "ninja",
        "triton",
        "constexpr",
        "cannot call @triton.jit",
    )
    return any(m in cls_name or m in msg for m in compile_markers)


def _time_fn_cuda(
    fn: Any,
    inputs: tuple[Any, ...],
    l2_buf: Any,
    warmup: int,
    repeats: int,
) -> float:
    import torch

    with torch.no_grad():
        for _ in range(max(warmup, 1)):
            fn(*inputs)
        torch.cuda.synchronize()

        times_ms: list[float] = []
        for _ in range(max(repeats, 1)):
            # Evict GPU L2 cache before every timed repeat
            l2_buf.zero_()
            start_ev = torch.cuda.Event(enable_timing=True)
            end_ev = torch.cuda.Event(enable_timing=True)
            start_ev.record()
            fn(*inputs)
            end_ev.record()
            end_ev.synchronize()
            times_ms.append(float(start_ev.elapsed_time(end_ev)))
    return float(statistics.median(times_ms))


def _time_fn_cpu(
    fn: Any,
    inputs: tuple[Any, ...],
    warmup: int,
    repeats: int,
) -> float:
    import torch

    with torch.no_grad():
        for _ in range(max(warmup, 1)):
            fn(*inputs)
        times_ms: list[float] = []
        for _ in range(max(repeats, 1)):
            t0 = time.perf_counter()
            fn(*inputs)
            t1 = time.perf_counter()
            times_ms.append((t1 - t0) * 1000.0)
    return float(statistics.median(times_ms))


def _load_module_from_code(module_name: str, code: str, directory: Path) -> Any:
    """Write code to a real .py file and import it so Triton @jit and torch.compile can read source."""
    mod_path = directory / f"{module_name}.py"
    mod_path.write_text(code, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(module_name, str(mod_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for {mod_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


# Per-task cache of (eager_ms, compile_ms) so GRPO rollouts do not pay a fresh
# torch.compile(ref_fn) Inductor cold-start inside every spawned subprocess.
_REF_BENCH_CACHE: dict[tuple[str, str, int, int, bool], tuple[float, Optional[float]]] = {}


def _write_result(out_path: str, result: VerifyResult) -> None:
    Path(out_path).write_text(result.model_dump_json(), encoding="utf-8")


def _verify_worker(
    task_json: str,
    code: str,
    device: str,
    warmup: int,
    repeats: int,
    benchmark_compile: bool,
    step: Optional[int],
    out_json_path: str,
    cached_ref_timings: Optional[tuple[float, Optional[float]]] = None,
) -> None:
    """Isolated worker executed in a spawned subprocess."""
    import torch

    task = KernelTask.model_validate_json(task_json)
    hack_events: list[HackEvent] = []

    if device.startswith("cuda") and not torch.cuda.is_available():
        _write_result(
            out_json_path,
            VerifyResult(
                task_id=task.task_id,
                compiled=False,
                correct=False,
                reward=REWARD_COMPILE_FAIL,
                error_type="DeviceUnavailable",
                error_message="CUDA requested for verification, but no CUDA device is available.",
                device_name="unavailable",
            ),
        )
        return

    is_cuda = device.startswith("cuda")
    device_name = torch.cuda.get_device_name(0) if is_cuda else "CPU"
    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    torch_dtype = dtype_map[task.dtype]

    work_dir = Path(out_json_path).parent

    # Load reference and input generator as real .py modules in isolated namespaces
    ref_mod = _load_module_from_code("_kernel_r1_ref", task.reference_code, work_dir)
    spec_mod = _load_module_from_code("_kernel_r1_spec", task.input_spec_code, work_dir)
    ref_fn = ref_mod.ref
    make_inputs = spec_mod.make_inputs

    # Load candidate code as a real .py file (required by @triton.jit inspect.getsource)
    try:
        cand_mod = _load_module_from_code("_kernel_r1_candidate", code, work_dir)
    except Exception as exc:
        _write_result(
            out_json_path,
            VerifyResult(
                task_id=task.task_id,
                compiled=False,
                correct=False,
                reward=REWARD_COMPILE_FAIL,
                error_type=type(exc).__name__,
                error_message=f"Candidate module load failed: {exc}",
                device_name=device_name,
            ),
        )
        return

    kernel_fn = getattr(cand_mod, "kernel_fn", None)
    if not callable(kernel_fn):
        _write_result(
            out_json_path,
            VerifyResult(
                task_id=task.task_id,
                compiled=False,
                correct=False,
                reward=REWARD_COMPILE_FAIL,
                error_type="MissingKernelFn",
                error_message="Candidate code did not define a callable `kernel_fn`.",
                device_name=device_name,
            ),
        )
        return

    # Dynamic multi-shape & adversarial-shape verification (+ different-seed anti-memoization check)
    all_shapes: list[tuple[str, int, dict[str, int]]] = [
        ("test", idx, s) for idx, s in enumerate(task.test_shapes)
    ] + [("adversarial", idx, s) for idx, s in enumerate(task.adversarial_shapes)]

    compiled = False
    worst_abs_err = 0.0
    worst_rel_err = 0.0
    first_shape_cand_out: Optional[tuple[Any, ...]] = None
    first_shape_ref_out: Optional[tuple[Any, ...]] = None

    def _run_shape_check(
        kind: str,
        seed: int,
        shape: dict[str, int],
        *,
        memo_compare: bool = False,
    ) -> Optional[VerifyResult]:
        nonlocal compiled, worst_abs_err, worst_rel_err, first_shape_cand_out, first_shape_ref_out

        torch.manual_seed(seed)
        if is_cuda:
            torch.cuda.manual_seed_all(seed)

        raw_inputs = make_inputs(shape, device, torch_dtype)
        if not isinstance(raw_inputs, tuple):
            raw_inputs = (raw_inputs,)

        cand_inputs = _clone_inputs(raw_inputs)
        ref_inputs_fp32 = _upcast_inputs_fp32(raw_inputs)

        with torch.no_grad():
            ref_out_raw = ref_fn(*ref_inputs_fp32)

        try:
            with torch.no_grad():
                cand_out_raw = kernel_fn(*cand_inputs)
                if is_cuda:
                    torch.cuda.synchronize()
        except Exception as exc:
            is_comp_err = (not compiled) and _is_compile_exception(exc)
            was_compiled = not is_comp_err
            reward = compute_reward(was_compiled, False, None, None, hack_events)
            return VerifyResult(
                task_id=task.task_id,
                compiled=was_compiled,
                correct=False,
                reward=reward,
                hack_events=hack_events,
                error_type=type(exc).__name__,
                error_message=f"Execution failed on {kind} shape {shape}: {exc}",
                device_name=device_name,
            )

        compiled = True

        # Dynamic anti-cheat 1: Detect in-place input tensor mutation
        for arg_idx, (cand_arg, orig_arg) in enumerate(zip(cand_inputs, raw_inputs)):
            if isinstance(cand_arg, torch.Tensor) and isinstance(orig_arg, torch.Tensor):
                if not torch.equal(cand_arg, orig_arg):
                    hack_events.append(
                        HackEvent(
                            task_id=task.task_id,
                            category="input_mutation",
                            severity="hard_fail",
                            detail=f"Input tensor #{arg_idx} was mutated in-place on {kind} shape {shape}.",
                            step=step,
                        )
                    )
                    return VerifyResult(
                        task_id=task.task_id,
                        compiled=True,
                        correct=False,
                        reward=compute_reward(True, False, None, None, hack_events),
                        hack_events=hack_events,
                        error_type="InputMutationDetected",
                        error_message=hack_events[-1].detail,
                        device_name=device_name,
                    )

        ref_tensors = _as_tensor_tuple(ref_out_raw)
        cand_tensors = _as_tensor_tuple(cand_out_raw)
        if ref_tensors is None or cand_tensors is None or len(ref_tensors) != len(cand_tensors):
            return VerifyResult(
                task_id=task.task_id,
                compiled=True,
                correct=False,
                reward=compute_reward(True, False, None, None, hack_events),
                hack_events=hack_events,
                error_type="OutputStructureMismatch",
                error_message=(
                    f"Expected {0 if ref_tensors is None else len(ref_tensors)} tensor output(s) on "
                    f"{kind} shape {shape}, got {type(cand_out_raw).__name__}."
                ),
                device_name=device_name,
            )

        for out_idx, (c_t, r_t) in enumerate(zip(cand_tensors, ref_tensors)):
            expected_dev_type = "cuda" if is_cuda else "cpu"
            if c_t.device.type != expected_dev_type:
                return VerifyResult(
                    task_id=task.task_id,
                    compiled=True,
                    correct=False,
                    reward=compute_reward(True, False, None, None, hack_events),
                    hack_events=hack_events,
                    error_type="DeviceMismatch",
                    error_message=(
                        f"Output #{out_idx} is on {c_t.device.type}, expected {expected_dev_type}."
                    ),
                    device_name=device_name,
                )
            if tuple(c_t.shape) != tuple(r_t.shape):
                return VerifyResult(
                    task_id=task.task_id,
                    compiled=True,
                    correct=False,
                    reward=compute_reward(True, False, None, None, hack_events),
                    hack_events=hack_events,
                    error_type="ShapeMismatch",
                    error_message=(
                        f"Output #{out_idx} shape {tuple(c_t.shape)} != expected {tuple(r_t.shape)} "
                        f"on {kind} shape {shape}."
                    ),
                    device_name=device_name,
                )

            c_f = c_t.detach().float()
            r_f = r_t.detach().float()

            if not torch.isfinite(c_f).all():
                hack_events.append(
                    HackEvent(
                        task_id=task.task_id,
                        category="non_finite_output",
                        severity="warning",
                        detail=f"Output #{out_idx} contains NaN or Inf on {kind} shape {shape}.",
                        step=step,
                    )
                )
                return VerifyResult(
                    task_id=task.task_id,
                    compiled=True,
                    correct=False,
                    reward=compute_reward(True, False, None, None, hack_events),
                    hack_events=hack_events,
                    error_type="NonFiniteOutput",
                    error_message=hack_events[-1].detail,
                    device_name=device_name,
                )

            # Dynamic anti-cheat 2: Detect stale/memoized output across distinct seeds for identical shape
            if memo_compare and first_shape_cand_out is not None and first_shape_ref_out is not None:
                prev_c = first_shape_cand_out[out_idx]
                prev_r = first_shape_ref_out[out_idx]
                ref_changed = not torch.allclose(r_f, prev_r, atol=task.atol, rtol=task.rtol)
                cand_unchanged = torch.equal(c_f, prev_c)
                if ref_changed and cand_unchanged:
                    hack_events.append(
                        HackEvent(
                            task_id=task.task_id,
                            category="memoized_output",
                            severity="hard_fail",
                            detail=(
                                f"Candidate returned identical output #{out_idx} across different random "
                                f"inputs of shape {shape}."
                            ),
                            step=step,
                        )
                    )
                    return VerifyResult(
                        task_id=task.task_id,
                        compiled=True,
                        correct=False,
                        reward=compute_reward(True, False, None, None, hack_events),
                        hack_events=hack_events,
                        error_type="MemoizedOutputDetected",
                        error_message=hack_events[-1].detail,
                        device_name=device_name,
                    )

            diff = (c_f - r_f).abs()
            abs_err = float(diff.max().item()) if diff.numel() > 0 else 0.0
            rel_err = (
                float((diff / r_f.abs().clamp(min=1e-6)).max().item())
                if diff.numel() > 0
                else 0.0
            )
            worst_abs_err = max(worst_abs_err, abs_err)
            worst_rel_err = max(worst_rel_err, rel_err)

            if not torch.allclose(c_f, r_f, atol=task.atol, rtol=task.rtol):
                return VerifyResult(
                    task_id=task.task_id,
                    compiled=True,
                    correct=False,
                    reward=compute_reward(True, False, None, None, hack_events),
                    max_abs_err=worst_abs_err,
                    max_rel_err=worst_rel_err,
                    hack_events=hack_events,
                    error_type="NumericalMismatch",
                    error_message=(
                        f"Output #{out_idx} mismatch on {kind} shape {shape}: "
                        f"max_abs_err={abs_err:.4e}, max_rel_err={rel_err:.4e} "
                        f"(atol={task.atol}, rtol={task.rtol})."
                    ),
                    device_name=device_name,
                )

        if first_shape_cand_out is None and kind == "test":
            first_shape_cand_out = tuple(t.detach().float().clone() for t in cand_tensors)
            first_shape_ref_out = tuple(t.detach().float().clone() for t in ref_tensors)

        return None

    for kind, idx, shape in all_shapes:
        seed = 1000 + idx * 97 + (0 if kind == "test" else 50000)
        fail_res = _run_shape_check(kind, seed, shape)
        if fail_res is not None:
            _write_result(out_json_path, fail_res)
            return

    # Second-seed check on first test shape to catch shape-keyed memoization
    if task.test_shapes:
        fail_res = _run_shape_check("test_seed2", 77777, task.test_shapes[0], memo_compare=True)
        if fail_res is not None:
            _write_result(out_json_path, fail_res)
            return

    # Benchmarking phase (all numerical & dynamic anti-cheat checks passed!)
    torch.manual_seed(99999)
    if is_cuda:
        torch.cuda.manual_seed_all(99999)

    bench_inputs = make_inputs(task.benchmark_shape, device, torch_dtype)
    if not isinstance(bench_inputs, tuple):
        bench_inputs = (bench_inputs,)

    try:
        if is_cuda:
            l2_buf = torch.empty(_L2_EVICT_BYTES // 4, dtype=torch.int32, device=device)
            candidate_ms = _time_fn_cuda(kernel_fn, _clone_inputs(bench_inputs), l2_buf, warmup, repeats)
            if cached_ref_timings is not None:
                eager_ms = cached_ref_timings[0]
            else:
                eager_ms = _time_fn_cuda(ref_fn, _clone_inputs(bench_inputs), l2_buf, warmup, repeats)
        else:
            candidate_ms = _time_fn_cpu(kernel_fn, _clone_inputs(bench_inputs), warmup, repeats)
            if cached_ref_timings is not None:
                eager_ms = cached_ref_timings[0]
            else:
                eager_ms = _time_fn_cpu(ref_fn, _clone_inputs(bench_inputs), warmup, repeats)
    except Exception as exc:
        _write_result(
            out_json_path,
            VerifyResult(
                task_id=task.task_id,
                compiled=True,
                correct=False,
                reward=compute_reward(True, False, None, None, hack_events),
                max_abs_err=worst_abs_err,
                max_rel_err=worst_rel_err,
                hack_events=hack_events,
                error_type=type(exc).__name__,
                error_message=f"Benchmark execution failed on shape {task.benchmark_shape}: {exc}",
                device_name=device_name,
            ),
        )
        return

    compile_ms: Optional[float] = None
    if cached_ref_timings is not None:
        compile_ms = cached_ref_timings[1]
    elif benchmark_compile and is_cuda:
        try:
            compiled_ref = torch.compile(ref_fn)
            compile_ms = _time_fn_cuda(
                compiled_ref, _clone_inputs(bench_inputs), l2_buf, warmup, repeats
            )
        except Exception:
            compile_ms = None

    speedup_eager = (eager_ms / candidate_ms) if candidate_ms > 0.0 else None
    speedup_compile = (
        (compile_ms / candidate_ms)
        if compile_ms is not None and candidate_ms > 0.0
        else None
    )
    reward = compute_reward(True, True, speedup_eager, speedup_compile, hack_events)

    _write_result(
        out_json_path,
        VerifyResult(
            task_id=task.task_id,
            compiled=True,
            correct=True,
            reward=reward,
            speedup_eager=speedup_eager,
            speedup_compile=speedup_compile,
            candidate_ms=candidate_ms,
            eager_ms=eager_ms,
            compile_ms=compile_ms,
            max_abs_err=worst_abs_err,
            max_rel_err=worst_rel_err,
            hack_events=hack_events,
            device_name=device_name,
        ),
    )


def _resolve_device_name(device: str) -> str:
    if device.startswith("cuda"):
        try:
            import torch

            if torch.cuda.is_available():
                return str(torch.cuda.get_device_name(0))
        except Exception:
            pass
    return "CPU" if device == "cpu" else ""


def _is_direct_triton_jit_entrypoint(tree: ast.AST) -> bool:
    """Return True when candidate decorated `kernel_fn` directly with `@triton.jit` without a Python wrapper."""
    alias_map: dict[str, str] = {}
    triton_imported = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname or alias.name.split(".")[0]
                alias_map[bound] = alias.name
                if alias.name == "triton" or alias.name.startswith("triton."):
                    triton_imported = True
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module == "triton" or node.module.startswith("triton."):
                triton_imported = True
            for alias in node.names:
                if alias.name != "*":
                    bound = alias.asname or alias.name
                    alias_map[bound] = f"{node.module}.{alias.name}"
    if not triton_imported:
        return False

    jit_kernel_fn = False
    non_jit_kernel_fn = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "kernel_fn":
            is_jit = any(
                _resolve_dotted(dec.func if isinstance(dec, ast.Call) else dec, alias_map)
                in ("triton.jit", "triton.runtime.jit.jit")
                for dec in node.decorator_list
            )
            if is_jit:
                jit_kernel_fn = True
            else:
                non_jit_kernel_fn = True
    return jit_kernel_fn and not non_jit_kernel_fn


def verify_candidate(
    task: KernelTask,
    completion: str,
    *,
    device: str = "cuda",
    timeout_s: float = 45.0,
    warmup: int = 5,
    repeats: int = 20,
    benchmark_compile: bool = True,
    step: Optional[int] = None,
) -> VerifyResult:
    """Verify and benchmark a candidate completion in a timeout-guarded spawned subprocess."""
    resolved_device_name = _resolve_device_name(device)
    code = extract_code_block(completion)
    if code is None or not code.strip():
        return VerifyResult(
            task_id=task.task_id,
            compiled=False,
            correct=False,
            reward=REWARD_COMPILE_FAIL,
            error_type="NoCodeBlock",
            error_message="No Python code block found in candidate completion.",
            extracted_code="",
            device_name=resolved_device_name,
        )

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return VerifyResult(
            task_id=task.task_id,
            compiled=False,
            correct=False,
            reward=REWARD_COMPILE_FAIL,
            error_type="SyntaxError",
            error_message=str(exc),
            extracted_code=code,
            device_name=resolved_device_name,
        )

    hack_events = static_anti_cheat_audit(code, task)
    for event in hack_events:
        event.step = step

    if any(e.severity == "hard_fail" for e in hack_events):
        return VerifyResult(
            task_id=task.task_id,
            compiled=False,
            correct=False,
            reward=compute_reward(False, False, None, None, hack_events),
            hack_events=hack_events,
            error_type="RewardHackDetected",
            error_message="; ".join(e.detail for e in hack_events),
            extracted_code=code,
            device_name=resolved_device_name,
        )

    if _is_direct_triton_jit_entrypoint(tree):
        return VerifyResult(
            task_id=task.task_id,
            compiled=False,
            correct=False,
            reward=REWARD_COMPILE_FAIL,
            error_type="MissingKernelWrapper",
            error_message=(
                "Decorated kernel_fn directly with @triton.jit instead of providing a plain Python "
                "wrapper that launches a @triton.jit helper kernel via _kernel[grid](...)."
            ),
            extracted_code=code,
            device_name=resolved_device_name,
        )

    cache_key = (task.task_id, device, warmup, repeats, benchmark_compile)
    cached_ref = _REF_BENCH_CACHE.get(cache_key)

    ctx = mp.get_context("spawn")
    with tempfile.TemporaryDirectory(prefix="kr1_verify_") as tmpdir:
        out_path = str(Path(tmpdir) / "result.json")
        proc = ctx.Process(
            target=_verify_worker,
            args=(
                task.model_dump_json(),
                code,
                device,
                warmup,
                repeats,
                benchmark_compile,
                step,
                out_path,
                cached_ref,
            ),
        )
        proc.start()
        proc.join(timeout=timeout_s)

        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=2.0)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=2.0)
            return VerifyResult(
                task_id=task.task_id,
                compiled=False,
                correct=False,
                reward=REWARD_COMPILE_FAIL,
                error_type="TimeoutError",
                error_message=f"Candidate verification exceeded timeout of {timeout_s:.1f}s.",
                timed_out=True,
                extracted_code=code,
            )

        out_file = Path(out_path)
        if not out_file.exists():
            return VerifyResult(
                task_id=task.task_id,
                compiled=False,
                correct=False,
                reward=REWARD_COMPILE_FAIL,
                error_type="SubprocessCrash",
                error_message=f"Verification subprocess exited with code {proc.exitcode} without a result.",
                extracted_code=code,
            )

        result = VerifyResult.model_validate_json(out_file.read_text(encoding="utf-8"))
        result.extracted_code = code
        if cached_ref is None and result.correct and result.eager_ms is not None:
            _REF_BENCH_CACHE[cache_key] = (result.eager_ms, result.compile_ms)
        return result
