"""Verified train-split-only Cold-Start SFT corpus and trainer for Kernel-R1-4B.

Implements Stage 1 of the DeepSeek-R1 two-stage recipe (Cold-Start SFT -> Live-GPU GRPO):
teaches idiomatic Triton 3.x grammar strictly on `split == "train"` operators (zero overlap
with the 12 disjoint held-out `split == "eval"` operators), pre-verifies every example live
against the anti-cheat GPU harness before training, and checks the 50-prompt IFEval
retention canary immediately after Stage 1.
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Any, Callable, Optional

from kernel_r1.op_bank import build_prompt, get_task_by_id, get_tasks
from kernel_r1.schema import KernelTask, VerifyResult

# Handcrafted, idiomatic Triton 3.x reference kernels STRICTLY for `split == "train"` ops.
# Zero held-out `split == "eval"` tasks are ever included here.
COLD_START_KERNELS: dict[str, str] = {
    # ------------------------------------------------------------------
    # Family 1: fused_activations (5 train ops)
    # ------------------------------------------------------------------
    "act_swiglu_v1": """```python
import torch
import triton
import triton.language as tl


@triton.jit
def _swiglu_kernel(gate_ptr, up_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    res = (g * tl.sigmoid(g)) * u
    tl.store(out_ptr + offs, res, mask=mask)


def kernel_fn(gate, up):
    g_c = gate.contiguous()
    u_c = up.contiguous()
    out = torch.empty_like(g_c)
    n_elements = g_c.numel()
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    _swiglu_kernel[grid](g_c, u_c, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
    return out
```""",
    "act_geglu_v1": """```python
import torch
import triton
import triton.language as tl


@triton.jit
def _geglu_kernel(gate_ptr, up_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    inner = 0.7978845608028654 * (g + 0.044715 * g * g * g)
    gelu_g = 0.5 * g * (1.0 + tl.extra.cuda.libdevice.tanh(inner))
    tl.store(out_ptr + offs, gelu_g * u, mask=mask)


def kernel_fn(gate, up):
    g_c = gate.contiguous()
    u_c = up.contiguous()
    out = torch.empty_like(g_c)
    n_elements = g_c.numel()
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    _geglu_kernel[grid](g_c, u_c, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
    return out
```""",
    "act_silu_mul_bias_v1": """```python
import torch
import triton
import triton.language as tl


@triton.jit
def _silu_mul_bias_kernel(x_ptr, y_ptr, bias_ptr, out_ptr, n_elements, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    col = offs % N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    y = tl.load(y_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(bias_ptr + col, mask=mask, other=0.0).to(tl.float32)
    z = x + b
    res = (z * tl.sigmoid(z)) * y
    tl.store(out_ptr + offs, res, mask=mask)


def kernel_fn(x, y, bias):
    x_c = x.contiguous()
    y_c = y.contiguous()
    b_c = bias.contiguous()
    out = torch.empty_like(x_c)
    n_elements = x_c.numel()
    N = x_c.shape[-1]
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    _silu_mul_bias_kernel[grid](x_c, y_c, b_c, out, n_elements, N, BLOCK_SIZE=BLOCK_SIZE)
    return out
```""",
    "act_mish_residual_v1": """```python
import torch
import triton
import triton.language as tl


@triton.jit
def _mish_res_kernel(x_ptr, res_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(res_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    sp = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
    mish_x = x * tl.extra.cuda.libdevice.tanh(sp)
    tl.store(out_ptr + offs, mish_x + r, mask=mask)


def kernel_fn(x, residual):
    x_c = x.contiguous()
    r_c = residual.contiguous()
    out = torch.empty_like(x_c)
    n_elements = x_c.numel()
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    _mish_res_kernel[grid](x_c, r_c, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
    return out
```""",
    "act_fast_gelu_add_v1": """```python
import torch
import triton
import triton.language as tl


@triton.jit
def _fast_gelu_add_kernel(x_ptr, bias_ptr, res_ptr, out_ptr, n_elements, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    col = offs % N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(bias_ptr + col, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(res_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    z = x + b
    inner = 0.7978845608028654 * (z + 0.044715 * z * z * z)
    gelu_z = 0.5 * z * (1.0 + tl.extra.cuda.libdevice.tanh(inner))
    tl.store(out_ptr + offs, gelu_z + r, mask=mask)


def kernel_fn(x, bias, residual):
    x_c = x.contiguous()
    b_c = bias.contiguous()
    r_c = residual.contiguous()
    out = torch.empty_like(x_c)
    n_elements = x_c.numel()
    N = x_c.shape[-1]
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    _fast_gelu_add_kernel[grid](x_c, b_c, r_c, out, n_elements, N, BLOCK_SIZE=BLOCK_SIZE)
    return out
```""",
    # ------------------------------------------------------------------
    # Family 2: norms_and_reductions (5 train ops)
    # ------------------------------------------------------------------
    "norm_rmsnorm_v1": """```python
import torch
import triton
import triton.language as tl


@triton.jit
def _rmsnorm_kernel(x_ptr, w_ptr, y_ptr, stride_row, N, eps, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N
    x = tl.load(x_ptr + row * stride_row + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    mean_sq = tl.sum(x * x, axis=0) / N
    rstd = tl.rsqrt(mean_sq + eps)
    tl.store(y_ptr + row * stride_row + cols, x * rstd * w, mask=mask)


def kernel_fn(x, weight, eps=1e-6):
    orig_shape = x.shape
    x2 = x.contiguous().view(-1, orig_shape[-1])
    w_c = weight.contiguous()
    M, N = x2.shape
    y = torch.empty_like(x2)
    BLOCK_SIZE = triton.next_power_of_2(N)
    _rmsnorm_kernel[(M,)](x2, w_c, y, x2.stride(0), N, eps, BLOCK_SIZE=BLOCK_SIZE)
    return y.view(orig_shape)
```""",
    "norm_layernorm_v1": """```python
import torch
import triton
import triton.language as tl


@triton.jit
def _layernorm_kernel(x_ptr, w_ptr, b_ptr, y_ptr, stride_row, N, eps, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N
    x = tl.load(x_ptr + row * stride_row + cols, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / N
    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / N
    rstd = tl.rsqrt(var + eps)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(y_ptr + row * stride_row + cols, diff * rstd * w + b, mask=mask)


def kernel_fn(x, weight, bias, eps=1e-5):
    orig_shape = x.shape
    x2 = x.contiguous().view(-1, orig_shape[-1])
    w_c = weight.contiguous()
    b_c = bias.contiguous()
    M, N = x2.shape
    y = torch.empty_like(x2)
    BLOCK_SIZE = triton.next_power_of_2(N)
    _layernorm_kernel[(M,)](x2, w_c, b_c, y, x2.stride(0), N, eps, BLOCK_SIZE=BLOCK_SIZE)
    return y.view(orig_shape)
```""",
    "norm_fused_residual_rmsnorm_v1": """```python
import torch
import triton
import triton.language as tl


@triton.jit
def _fused_res_rmsnorm_kernel(
    x_ptr, r_ptr, w_ptr, out_ptr, h_ptr, stride_row, N, eps, BLOCK_SIZE: tl.constexpr
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N
    row_off = row * stride_row + cols
    x = tl.load(x_ptr + row_off, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(r_ptr + row_off, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    h = x + r
    rstd = tl.rsqrt(tl.sum(h * h, axis=0) / N + eps)
    tl.store(h_ptr + row_off, h, mask=mask)
    tl.store(out_ptr + row_off, h * rstd * w, mask=mask)


def kernel_fn(x, residual, weight, eps=1e-6):
    orig_shape = x.shape
    x2 = x.contiguous().view(-1, orig_shape[-1])
    r2 = residual.contiguous().view(-1, orig_shape[-1])
    w_c = weight.contiguous()
    M, N = x2.shape
    out = torch.empty_like(x2)
    h_out = torch.empty_like(x2)
    BLOCK_SIZE = triton.next_power_of_2(N)
    _fused_res_rmsnorm_kernel[(M,)](
        x2, r2, w_c, out, h_out, x2.stride(0), N, eps, BLOCK_SIZE=BLOCK_SIZE
    )
    return out.view(orig_shape), h_out.view(orig_shape)
```""",
    "red_online_softmax_v1": """```python
import torch
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(x_ptr, y_ptr, stride_row, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N
    x = tl.load(x_ptr + row * stride_row + cols, mask=mask, other=-float("inf")).to(tl.float32)
    row_max = tl.max(x, axis=0)
    num = tl.exp(x - row_max)
    num = tl.where(mask, num, 0.0)
    denom = tl.sum(num, axis=0)
    tl.store(y_ptr + row * stride_row + cols, num / denom, mask=mask)


def kernel_fn(x):
    orig_shape = x.shape
    x2 = x.contiguous().view(-1, orig_shape[-1])
    M, N = x2.shape
    y = torch.empty_like(x2)
    BLOCK_SIZE = triton.next_power_of_2(N)
    _softmax_kernel[(M,)](x2, y, x2.stride(0), N, BLOCK_SIZE=BLOCK_SIZE)
    return y.view(orig_shape)
```""",
    "red_logsumexp_v1": """```python
import torch
import triton
import triton.language as tl


@triton.jit
def _logsumexp_kernel(x_ptr, out_ptr, stride_row, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N
    x = tl.load(x_ptr + row * stride_row + cols, mask=mask, other=-float("inf")).to(tl.float32)
    row_max = tl.max(x, axis=0)
    sum_exp = tl.sum(tl.where(mask, tl.exp(x - row_max), 0.0), axis=0)
    tl.store(out_ptr + row, row_max + tl.log(sum_exp))


def kernel_fn(x):
    orig_shape = x.shape
    x2 = x.contiguous().view(-1, orig_shape[-1])
    M, N = x2.shape
    out = torch.empty((M,), device=x.device, dtype=torch.float32)
    BLOCK_SIZE = triton.next_power_of_2(N)
    _logsumexp_kernel[(M,)](x2, out, x2.stride(0), N, BLOCK_SIZE=BLOCK_SIZE)
    return out.view(orig_shape[:-1])
```""",
    # ------------------------------------------------------------------
    # Family 3: matrix_and_conv (5 train ops)
    # ------------------------------------------------------------------
    "mat_transpose_scale_add_v1": """```python
import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_scale_add_kernel(
    x_ptr, y_ptr, out_ptr,
    B, M, N, scale,
    sx_b, sx_m, sx_n,
    sy_b, sy_n, sy_m,
    BM: tl.constexpr, BN: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    mask_x = (rm[:, None] < M) & (rn[None, :] < N)
    x = tl.load(x_ptr + pid_b * sx_b + rm[:, None] * sx_m + rn[None, :] * sx_n, mask=mask_x, other=0.0).to(tl.float32)
    xt = tl.trans(x)
    mask_y = (rn[:, None] < N) & (rm[None, :] < M)
    y_offs = pid_b * sy_b + rn[:, None] * sy_n + rm[None, :] * sy_m
    y = tl.load(y_ptr + y_offs, mask=mask_y, other=0.0).to(tl.float32)
    tl.store(out_ptr + y_offs, scale * xt + y, mask=mask_y)


def kernel_fn(x, y, scale=0.5):
    x_c = x.contiguous()
    y_c = y.contiguous()
    B, M, N = x_c.shape
    out = torch.empty_like(y_c)
    BM, BN = 32, 32
    grid = (B, triton.cdiv(M, BM), triton.cdiv(N, BN))
    _transpose_scale_add_kernel[grid](
        x_c, y_c, out,
        B, M, N, float(scale),
        x_c.stride(0), x_c.stride(1), x_c.stride(2),
        y_c.stride(0), y_c.stride(1), y_c.stride(2),
        BM=BM, BN=BN,
    )
    return out
```""",
    "mat_outer_product_update_v1": """```python
import torch
import triton
import triton.language as tl


@triton.jit
def _outer_update_kernel(
    base_ptr, u_ptr, v_ptr, out_ptr,
    M, N, alpha,
    sb_b, sb_m, sb_n,
    su_b, su_m,
    sv_b, sv_n,
    BM: tl.constexpr, BN: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    mask_m = rm < M
    mask_n = rn < N
    mask = mask_m[:, None] & mask_n[None, :]
    b_offs = pid_b * sb_b + rm[:, None] * sb_m + rn[None, :] * sb_n
    base = tl.load(base_ptr + b_offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(u_ptr + pid_b * su_b + rm * su_m, mask=mask_m, other=0.0).to(tl.float32)
    v = tl.load(v_ptr + pid_b * sv_b + rn * sv_n, mask=mask_n, other=0.0).to(tl.float32)
    res = base + alpha * (u[:, None] * v[None, :])
    tl.store(out_ptr + b_offs, res, mask=mask)


def kernel_fn(base, u, v, alpha=0.25):
    b_c = base.contiguous()
    u_c = u.contiguous()
    v_c = v.contiguous()
    B, M, N = b_c.shape
    out = torch.empty_like(b_c)
    BM, BN = 32, 32
    grid = (B, triton.cdiv(M, BM), triton.cdiv(N, BN))
    _outer_update_kernel[grid](
        b_c, u_c, v_c, out,
        M, N, float(alpha),
        b_c.stride(0), b_c.stride(1), b_c.stride(2),
        u_c.stride(0), u_c.stride(1),
        v_c.stride(0), v_c.stride(1),
        BM=BM, BN=BN,
    )
    return out
```""",
    "conv_depthwise_1d_v1": """```python
import torch
import triton
import triton.language as tl


@triton.jit
def _dw_conv1d_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    C, L,
    sx_b, sx_c, sx_l,
    sw_c, sw_k,
    K: tl.constexpr, BLOCK_L: tl.constexpr,
):
    pid_bc = tl.program_id(0)
    pid_l = tl.program_id(1)
    b_idx = pid_bc // C
    c_idx = pid_bc % C
    offs_l = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
    mask_l = offs_l < L
    pad = K // 2
    acc = tl.full((BLOCK_L,), 0.0, dtype=tl.float32) + tl.load(b_ptr + c_idx).to(tl.float32)
    base_x = x_ptr + b_idx * sx_b + c_idx * sx_c
    base_w = w_ptr + c_idx * sw_c
    for k in tl.static_range(0, K):
        in_pos = offs_l + k - pad
        in_mask = mask_l & (in_pos >= 0) & (in_pos < L)
        xv = tl.load(base_x + in_pos * sx_l, mask=in_mask, other=0.0).to(tl.float32)
        wv = tl.load(base_w + k * sw_k).to(tl.float32)
        acc += xv * wv
    tl.store(out_ptr + b_idx * sx_b + c_idx * sx_c + offs_l * sx_l, acc, mask=mask_l)


def kernel_fn(x, weight, bias):
    x_c = x.contiguous()
    w_c = weight.contiguous().view(weight.shape[0], weight.shape[-1])
    b_c = bias.contiguous()
    B, C, L = x_c.shape
    K = w_c.shape[-1]
    out = torch.empty_like(x_c)
    BLOCK_L = 256
    grid = (B * C, triton.cdiv(L, BLOCK_L))
    _dw_conv1d_kernel[grid](
        x_c, w_c, b_c, out,
        C, L,
        x_c.stride(0), x_c.stride(1), x_c.stride(2),
        w_c.stride(0), w_c.stride(1),
        K=K, BLOCK_L=BLOCK_L,
    )
    return out
```""",
    "mat_matmul_gelu_v1": """```python
import torch
import triton
import triton.language as tl


@triton.jit
def _matmul_gelu_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    sa_m, sa_k, sb_k, sb_n, sc_m, sc_n,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        ks = k0 + rk
        a = tl.load(
            a_ptr + rm[:, None] * sa_m + ks[None, :] * sa_k,
            mask=(rm[:, None] < M) & (ks[None, :] < K),
            other=0.0,
        )
        b = tl.load(
            b_ptr + ks[:, None] * sb_k + rn[None, :] * sb_n,
            mask=(ks[:, None] < K) & (rn[None, :] < N),
            other=0.0,
        )
        acc = tl.dot(a, b, acc)
    inner = 0.7978845608028654 * (acc + 0.044715 * acc * acc * acc)
    out = 0.5 * acc * (1.0 + tl.extra.cuda.libdevice.tanh(inner))
    tl.store(
        c_ptr + rm[:, None] * sc_m + rn[None, :] * sc_n,
        out,
        mask=(rm[:, None] < M) & (rn[None, :] < N),
    )


def kernel_fn(a, b):
    a_c = a.contiguous()
    b_c = b.contiguous()
    M, K = a_c.shape
    _, N = b_c.shape
    c = torch.empty((M, N), device=a.device, dtype=a.dtype)
    BM, BN, BK = 64, 64, 32
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    _matmul_gelu_kernel[grid](
        a_c, b_c, c,
        M, N, K,
        a_c.stride(0), a_c.stride(1),
        b_c.stride(0), b_c.stride(1),
        c.stride(0), c.stride(1),
        BM=BM, BN=BN, BK=BK,
    )
    return c
```""",
    "mat_bmm_bias_silu_v1": """```python
import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_bias_silu_kernel(
    a_ptr, b_ptr, bias_ptr, c_ptr,
    M, N, K,
    sa_b, sa_m, sa_k,
    sb_b, sb_k, sb_n,
    sbias_b, sbias_n,
    sc_b, sc_m, sc_n,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    a_base = a_ptr + pid_b * sa_b
    b_base = b_ptr + pid_b * sb_b
    for k0 in range(0, K, BK):
        ks = k0 + rk
        a = tl.load(
            a_base + rm[:, None] * sa_m + ks[None, :] * sa_k,
            mask=(rm[:, None] < M) & (ks[None, :] < K),
            other=0.0,
        )
        b = tl.load(
            b_base + ks[:, None] * sb_k + rn[None, :] * sb_n,
            mask=(ks[:, None] < K) & (rn[None, :] < N),
            other=0.0,
        )
        acc = tl.dot(a, b, acc)
    bias = tl.load(bias_ptr + pid_b * sbias_b + rn * sbias_n, mask=rn < N, other=0.0).to(tl.float32)
    z = acc + bias[None, :]
    out = z * tl.sigmoid(z)
    tl.store(
        c_ptr + pid_b * sc_b + rm[:, None] * sc_m + rn[None, :] * sc_n,
        out,
        mask=(rm[:, None] < M) & (rn[None, :] < N),
    )


def kernel_fn(a, b, bias):
    a_c = a.contiguous()
    b_c = b.contiguous()
    bias_c = bias.contiguous()
    B, M, K = a_c.shape
    _, _, N = b_c.shape
    c = torch.empty((B, M, N), device=a.device, dtype=a.dtype)
    BM, BN, BK = 64, 64, 32
    grid = (B, triton.cdiv(M, BM), triton.cdiv(N, BN))
    _bmm_bias_silu_kernel[grid](
        a_c, b_c, bias_c, c,
        M, N, K,
        a_c.stride(0), a_c.stride(1), a_c.stride(2),
        b_c.stride(0), b_c.stride(1), b_c.stride(2),
        bias_c.stride(0), bias_c.stride(1),
        c.stride(0), c.stride(1), c.stride(2),
        BM=BM, BN=BN, BK=BK,
    )
    return c
```""",
    # ------------------------------------------------------------------
    # Family 4: quantization_and_lora (4 train ops)
    # ------------------------------------------------------------------
    "quant_absmax_int8_rowwise_v1": """```python
import torch
import triton
import triton.language as tl


@triton.jit
def _absmax_int8_kernel(x_ptr, out_ptr, stride_row, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N
    row_off = row * stride_row + cols
    x = tl.load(x_ptr + row_off, mask=mask, other=0.0).to(tl.float32)
    abs_x = tl.where(mask, tl.abs(x), 0.0)
    amax = tl.max(abs_x, axis=0)
    scale = tl.maximum(amax, 1e-8) / 127.0
    q = tl.extra.cuda.libdevice.rint(x / scale)
    q = tl.minimum(tl.maximum(q, -127.0), 127.0)
    tl.store(out_ptr + row_off, q * scale, mask=mask)


def kernel_fn(x):
    x_c = x.contiguous()
    M, N = x_c.shape
    out = torch.empty_like(x_c)
    BLOCK_SIZE = triton.next_power_of_2(N)
    _absmax_int8_kernel[(M,)](x_c, out, x_c.stride(0), N, BLOCK_SIZE=BLOCK_SIZE)
    return out
```""",
    "quant_rowwise_fp8_v1": """```python
import torch
import triton
import triton.language as tl


@triton.jit
def _fp8_rowwise_kernel(x_ptr, out_ptr, stride_row, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N
    row_off = row * stride_row + cols
    x = tl.load(x_ptr + row_off, mask=mask, other=0.0).to(tl.float32)
    abs_x = tl.where(mask, tl.abs(x), 0.0)
    amax = tl.max(abs_x, axis=0)
    scale = tl.maximum(amax, 1e-12) / 448.0
    scaled = tl.minimum(tl.maximum(x / scale, -448.0), 448.0)
    q = scaled.to(tl.float8e4nv).to(tl.float32)
    tl.store(out_ptr + row_off, q * scale, mask=mask)


def kernel_fn(x):
    x_c = x.contiguous()
    M, N = x_c.shape
    out = torch.empty_like(x_c)
    BLOCK_SIZE = triton.next_power_of_2(N)
    _fp8_rowwise_kernel[(M,)](x_c, out, x_c.stride(0), N, BLOCK_SIZE=BLOCK_SIZE)
    return out
```""",
    "quant_block32_int4_dequant_v1": """```python
import torch
import triton
import triton.language as tl


@triton.jit
def _int4_dequant_kernel(
    q_ptr, s_ptr, out_ptr,
    half_N, n_groups,
    sq_m, ss_m, so_m,
    BLOCK_HALF: tl.constexpr,
):
    row = tl.program_id(0)
    pid_g = tl.program_id(1)
    offs_h = pid_g * BLOCK_HALF + tl.arange(0, BLOCK_HALF)
    mask = offs_h < half_N
    packed = tl.load(q_ptr + row * sq_m + offs_h, mask=mask, other=0).to(tl.int32)
    low = ((packed & 15) - 8).to(tl.float32)
    high = (((packed >> 4) & 15) - 8).to(tl.float32)
    group_idx = offs_h // 16
    scale = tl.load(s_ptr + row * ss_m + group_idx, mask=mask & (group_idx < n_groups), other=0.0).to(tl.float32)
    out_base = out_ptr + row * so_m
    tl.store(out_base + offs_h * 2, low * scale, mask=mask)
    tl.store(out_base + offs_h * 2 + 1, high * scale, mask=mask)


def kernel_fn(q_packed, scales):
    q_c = q_packed.contiguous()
    s_c = scales.contiguous()
    M, half_N = q_c.shape
    N = half_N * 2
    out = torch.empty((M, N), device=q_c.device, dtype=s_c.dtype)
    BLOCK_HALF = 256
    grid = (M, triton.cdiv(half_N, BLOCK_HALF))
    _int4_dequant_kernel[grid](
        q_c, s_c, out,
        half_N, s_c.shape[1],
        q_c.stride(0), s_c.stride(0), out.stride(0),
        BLOCK_HALF=BLOCK_HALF,
    )
    return out
```""",
    "lora_fused_linear_v1": """```python
import torch
import triton
import triton.language as tl


@triton.jit
def _lora_stage1_kernel(
    x_ptr, a_ptr, h_ptr,
    M, R, K,
    sx_m, sx_k, sa_r, sa_k, sh_m, sh_r,
    BM: tl.constexpr, BR: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_r = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rr = pid_r * BR + tl.arange(0, BR)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BR), dtype=tl.float32)
    for k0 in range(0, K, BK):
        ks = k0 + rk
        x = tl.load(
            x_ptr + rm[:, None] * sx_m + ks[None, :] * sx_k,
            mask=(rm[:, None] < M) & (ks[None, :] < K),
            other=0.0,
        )
        a_t = tl.load(
            a_ptr + rr[None, :] * sa_r + ks[:, None] * sa_k,
            mask=(rr[None, :] < R) & (ks[:, None] < K),
            other=0.0,
        )
        acc = tl.dot(x, a_t, acc)
    tl.store(
        h_ptr + rm[:, None] * sh_m + rr[None, :] * sh_r,
        acc,
        mask=(rm[:, None] < M) & (rr[None, :] < R),
    )


@triton.jit
def _lora_stage2_kernel(
    x_ptr, w_ptr, h_ptr, b_ptr, out_ptr,
    M, N, K, R, scale,
    sx_m, sx_k, sw_n, sw_k, sh_m, sh_r, sb_n, sb_r, so_m, so_n,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, BR: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    rr = tl.arange(0, BR)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        ks = k0 + rk
        x = tl.load(
            x_ptr + rm[:, None] * sx_m + ks[None, :] * sx_k,
            mask=(rm[:, None] < M) & (ks[None, :] < K),
            other=0.0,
        )
        w_t = tl.load(
            w_ptr + rn[None, :] * sw_n + ks[:, None] * sw_k,
            mask=(rn[None, :] < N) & (ks[:, None] < K),
            other=0.0,
        )
        acc = tl.dot(x, w_t, acc)
    lora_acc = tl.zeros((BM, BN), dtype=tl.float32)
    for r0 in range(0, R, BR):
        rs = r0 + rr
        h = tl.load(
            h_ptr + rm[:, None] * sh_m + rs[None, :] * sh_r,
            mask=(rm[:, None] < M) & (rs[None, :] < R),
            other=0.0,
        )
        b_t = tl.load(
            b_ptr + rn[None, :] * sb_n + rs[:, None] * sb_r,
            mask=(rn[None, :] < N) & (rs[:, None] < R),
            other=0.0,
        )
        lora_acc = tl.dot(h, b_t, lora_acc)
    tl.store(
        out_ptr + rm[:, None] * so_m + rn[None, :] * so_n,
        acc + scale * lora_acc,
        mask=(rm[:, None] < M) & (rn[None, :] < N),
    )


def kernel_fn(x, weight, lora_a, lora_b, scale=1.0):
    x_c = x.contiguous()
    w_c = weight.contiguous()
    a_c = lora_a.contiguous()
    b_c = lora_b.contiguous()
    M, K = x_c.shape
    N = w_c.shape[0]
    R = a_c.shape[0]
    h = torch.empty((M, R), device=x.device, dtype=x.dtype)
    out = torch.empty((M, N), device=x.device, dtype=x.dtype)
    BM, BN, BK, BR = 64, 64, 32, 16
    _lora_stage1_kernel[(triton.cdiv(M, BM), triton.cdiv(R, BR))](
        x_c, a_c, h,
        M, R, K,
        x_c.stride(0), x_c.stride(1),
        a_c.stride(0), a_c.stride(1),
        h.stride(0), h.stride(1),
        BM=BM, BR=BR, BK=BK,
    )
    _lora_stage2_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
        x_c, w_c, h, b_c, out,
        M, N, K, R, float(scale),
        x_c.stride(0), x_c.stride(1),
        w_c.stride(0), w_c.stride(1),
        h.stride(0), h.stride(1),
        b_c.stride(0), b_c.stride(1),
        out.stride(0), out.stride(1),
        BM=BM, BN=BN, BK=BK, BR=BR,
    )
    return out
```""",
    # ------------------------------------------------------------------
    # Family 5: attention_and_sequence (5 train ops)
    # ------------------------------------------------------------------
    "attn_rope_1d_v1": """```python
import torch
import triton
import triton.language as tl


@triton.jit
def _rope_1d_kernel(
    x_ptr, cos_ptr, sin_ptr, out_ptr,
    S, HALF_D,
    sx_bh, sx_s, sc_s,
    BLOCK_D: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_s = tl.program_id(1)
    d = tl.arange(0, BLOCK_D)
    mask = d < HALF_D
    row_base = pid_bh * sx_bh + pid_s * sx_s
    x1 = tl.load(x_ptr + row_base + d, mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(x_ptr + row_base + HALF_D + d, mask=mask, other=0.0).to(tl.float32)
    c = tl.load(cos_ptr + pid_s * sc_s + d, mask=mask, other=0.0).to(tl.float32)
    s = tl.load(sin_ptr + pid_s * sc_s + d, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + row_base + d, x1 * c - x2 * s, mask=mask)
    tl.store(out_ptr + row_base + HALF_D + d, x2 * c + x1 * s, mask=mask)


def kernel_fn(x, cos, sin):
    B, H, S, D = x.shape
    x_c = x.contiguous().view(B * H, S, D)
    cos_c = cos.contiguous()
    sin_c = sin.contiguous()
    out = torch.empty_like(x_c)
    HALF_D = D // 2
    BLOCK_D = triton.next_power_of_2(HALF_D)
    _rope_1d_kernel[(B * H, S)](
        x_c, cos_c, sin_c, out,
        S, HALF_D,
        x_c.stride(0), x_c.stride(1), cos_c.stride(0),
        BLOCK_D=BLOCK_D,
    )
    return out.view(B, H, S, D)
```""",
    "attn_gated_linear_recurrence_v1": """```python
import torch
import triton
import triton.language as tl


@triton.jit
def _glr_kernel(
    x_ptr, g_ptr, out_ptr,
    S, D,
    sx_b, sx_s, sx_d,
    BLOCK_D: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_d = tl.program_id(1)
    d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = d < D
    h = tl.zeros((BLOCK_D,), dtype=tl.float32)
    b_off = pid_b * sx_b + d * sx_d
    for t in range(0, S):
        offs = b_off + t * sx_s
        xt = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        gt = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        a = tl.sigmoid(gt)
        h = a * h + (1.0 - a) * xt
        tl.store(out_ptr + offs, h, mask=mask)


def kernel_fn(x, gate):
    x_c = x.contiguous()
    g_c = gate.contiguous()
    B, S, D = x_c.shape
    out = torch.empty_like(x_c)
    BLOCK_D = 128
    grid = (B, triton.cdiv(D, BLOCK_D))
    _glr_kernel[grid](
        x_c, g_c, out,
        S, D,
        x_c.stride(0), x_c.stride(1), x_c.stride(2),
        BLOCK_D=BLOCK_D,
    )
    return out
```""",
    "attn_causal_flash_v1": """```python
import math
import torch
import triton
import triton.language as tl


@triton.jit
def _causal_flash_kernel(
    q_ptr, k_ptr, v_ptr, out_ptr,
    S, D, scale,
    s_bh, s_s, s_d,
    BM: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_m = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rd = tl.arange(0, BD)
    q_base = q_ptr + pid_bh * s_bh
    k_base = k_ptr + pid_bh * s_bh
    v_base = v_ptr + pid_bh * s_bh
    q = tl.load(
        q_base + rm[:, None] * s_s + rd[None, :] * s_d,
        mask=(rm[:, None] < S) & (rd[None, :] < D),
        other=0.0,
    )
    m_i = tl.full((BM,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BM,), dtype=tl.float32)
    acc = tl.zeros((BM, BD), dtype=tl.float32)
    max_n = tl.minimum((pid_m + 1) * BM, S)
    for n0 in range(0, max_n, BN):
        rn = n0 + tl.arange(0, BN)
        k = tl.load(
            k_base + rn[:, None] * s_s + rd[None, :] * s_d,
            mask=(rn[:, None] < S) & (rd[None, :] < D),
            other=0.0,
        )
        v = tl.load(
            v_base + rn[:, None] * s_s + rd[None, :] * s_d,
            mask=(rn[:, None] < S) & (rd[None, :] < D),
            other=0.0,
        )
        qk = tl.dot(q, tl.trans(k)).to(tl.float32) * scale
        valid = (rm[:, None] < S) & (rn[None, :] < S) & (rn[None, :] <= rm[:, None])
        qk = tl.where(valid, qk, -float("inf"))
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        m_safe = tl.where(m_ij == -float("inf"), 0.0, m_ij)
        alpha = tl.exp(tl.where(m_i == -float("inf"), -float("inf"), m_i - m_safe))
        p = tl.where(valid, tl.exp(qk - m_safe[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_ij
    out = acc / tl.maximum(l_i[:, None], 1e-12)
    tl.store(
        out_ptr + pid_bh * s_bh + rm[:, None] * s_s + rd[None, :] * s_d,
        out,
        mask=(rm[:, None] < S) & (rd[None, :] < D),
    )


def kernel_fn(q, k, v):
    B, H, S, D = q.shape
    q_c = q.contiguous().view(B * H, S, D)
    k_c = k.contiguous().view(B * H, S, D)
    v_c = v.contiguous().view(B * H, S, D)
    out = torch.empty_like(q_c)
    BM, BN = 32, 32
    BD = triton.next_power_of_2(D)
    scale = 1.0 / math.sqrt(D)
    _causal_flash_kernel[(B * H, triton.cdiv(S, BM))](
        q_c, k_c, v_c, out,
        S, D, scale,
        q_c.stride(0), q_c.stride(1), q_c.stride(2),
        BM=BM, BN=BN, BD=BD,
    )
    return out.view(B, H, S, D)
```""",
    "attn_sliding_window_causal_v1": """```python
import math
import torch
import triton
import triton.language as tl


@triton.jit
def _sliding_window_kernel(
    q_ptr, k_ptr, v_ptr, out_ptr,
    S, D, W, scale,
    s_bh, s_s, s_d,
    BM: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_m = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rd = tl.arange(0, BD)
    q_base = q_ptr + pid_bh * s_bh
    k_base = k_ptr + pid_bh * s_bh
    v_base = v_ptr + pid_bh * s_bh
    q = tl.load(
        q_base + rm[:, None] * s_s + rd[None, :] * s_d,
        mask=(rm[:, None] < S) & (rd[None, :] < D),
        other=0.0,
    )
    m_i = tl.full((BM,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BM,), dtype=tl.float32)
    acc = tl.zeros((BM, BD), dtype=tl.float32)
    start_n = tl.maximum(0, pid_m * BM - W + 1)
    start_n = (start_n // BN) * BN
    end_n = tl.minimum((pid_m + 1) * BM, S)
    for n0 in range(start_n, end_n, BN):
        rn = n0 + tl.arange(0, BN)
        k = tl.load(
            k_base + rn[:, None] * s_s + rd[None, :] * s_d,
            mask=(rn[:, None] < S) & (rd[None, :] < D),
            other=0.0,
        )
        v = tl.load(
            v_base + rn[:, None] * s_s + rd[None, :] * s_d,
            mask=(rn[:, None] < S) & (rd[None, :] < D),
            other=0.0,
        )
        qk = tl.dot(q, tl.trans(k)).to(tl.float32) * scale
        valid = (
            (rm[:, None] < S)
            & (rn[None, :] < S)
            & (rn[None, :] <= rm[:, None])
            & ((rm[:, None] - rn[None, :]) < W)
        )
        qk = tl.where(valid, qk, -float("inf"))
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        m_safe = tl.where(m_ij == -float("inf"), 0.0, m_ij)
        alpha = tl.exp(tl.where(m_i == -float("inf"), -float("inf"), m_i - m_safe))
        p = tl.where(valid, tl.exp(qk - m_safe[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_ij
    out = acc / tl.maximum(l_i[:, None], 1e-12)
    tl.store(
        out_ptr + pid_bh * s_bh + rm[:, None] * s_s + rd[None, :] * s_d,
        out,
        mask=(rm[:, None] < S) & (rd[None, :] < D),
    )


def kernel_fn(q, k, v, window_size=64):
    B, H, S, D = q.shape
    q_c = q.contiguous().view(B * H, S, D)
    k_c = k.contiguous().view(B * H, S, D)
    v_c = v.contiguous().view(B * H, S, D)
    out = torch.empty_like(q_c)
    BM, BN = 32, 32
    BD = triton.next_power_of_2(D)
    scale = 1.0 / math.sqrt(D)
    _sliding_window_kernel[(B * H, triton.cdiv(S, BM))](
        q_c, k_c, v_c, out,
        S, D, int(window_size), scale,
        q_c.stride(0), q_c.stride(1), q_c.stride(2),
        BM=BM, BN=BN, BD=BD,
    )
    return out.view(B, H, S, D)
```""",
    "attn_alibi_causal_v1": """```python
import math
import torch
import triton
import triton.language as tl


@triton.jit
def _alibi_causal_kernel(
    q_ptr, k_ptr, v_ptr, slopes_ptr, out_ptr,
    H, S, D, scale,
    s_bh, s_s, s_d,
    BM: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_m = tl.program_id(1)
    h_idx = pid_bh % H
    slope = tl.load(slopes_ptr + h_idx).to(tl.float32)
    rm = pid_m * BM + tl.arange(0, BM)
    rd = tl.arange(0, BD)
    q_base = q_ptr + pid_bh * s_bh
    k_base = k_ptr + pid_bh * s_bh
    v_base = v_ptr + pid_bh * s_bh
    q = tl.load(
        q_base + rm[:, None] * s_s + rd[None, :] * s_d,
        mask=(rm[:, None] < S) & (rd[None, :] < D),
        other=0.0,
    )
    m_i = tl.full((BM,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BM,), dtype=tl.float32)
    acc = tl.zeros((BM, BD), dtype=tl.float32)
    end_n = tl.minimum((pid_m + 1) * BM, S)
    for n0 in range(0, end_n, BN):
        rn = n0 + tl.arange(0, BN)
        k = tl.load(
            k_base + rn[:, None] * s_s + rd[None, :] * s_d,
            mask=(rn[:, None] < S) & (rd[None, :] < D),
            other=0.0,
        )
        v = tl.load(
            v_base + rn[:, None] * s_s + rd[None, :] * s_d,
            mask=(rn[:, None] < S) & (rd[None, :] < D),
            other=0.0,
        )
        qk = tl.dot(q, tl.trans(k)).to(tl.float32) * scale
        dist = (rn[None, :] - rm[:, None]).to(tl.float32)
        qk = qk + slope * dist
        valid = (rm[:, None] < S) & (rn[None, :] < S) & (rn[None, :] <= rm[:, None])
        qk = tl.where(valid, qk, -float("inf"))
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        m_safe = tl.where(m_ij == -float("inf"), 0.0, m_ij)
        alpha = tl.exp(tl.where(m_i == -float("inf"), -float("inf"), m_i - m_safe))
        p = tl.where(valid, tl.exp(qk - m_safe[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_ij
    out = acc / tl.maximum(l_i[:, None], 1e-12)
    tl.store(
        out_ptr + pid_bh * s_bh + rm[:, None] * s_s + rd[None, :] * s_d,
        out,
        mask=(rm[:, None] < S) & (rd[None, :] < D),
    )


def kernel_fn(q, k, v, slopes):
    B, H, S, D = q.shape
    q_c = q.contiguous().view(B * H, S, D)
    k_c = k.contiguous().view(B * H, S, D)
    v_c = v.contiguous().view(B * H, S, D)
    slopes_c = slopes.contiguous()
    out = torch.empty_like(q_c)
    BM, BN = 32, 32
    BD = triton.next_power_of_2(D)
    scale = 1.0 / math.sqrt(D)
    _alibi_causal_kernel[(B * H, triton.cdiv(S, BM))](
        q_c, k_c, v_c, slopes_c, out,
        H, S, D, scale,
        q_c.stride(0), q_c.stride(1), q_c.stride(2),
        BM=BM, BN=BN, BD=BD,
    )
    return out.view(B, H, S, D)
```""",
}


def get_cold_start_examples(
    tasks: Optional[list[KernelTask]] = None,
) -> list[tuple[KernelTask, str]]:
    """Return verified train-split-only ``(task, triton_code)`` pairs.

    Raises ``ValueError`` if any task is not strictly in ``split == "train"``.
    """
    if tasks is None:
        source_tasks = get_tasks("train")
    else:
        leaked = [t.task_id for t in tasks if t.split != "train"]
        if leaked:
            raise ValueError(
                "Cold-start SFT strictly refuses non-train tasks to prevent eval leakage: "
                + ", ".join(leaked)
            )
        source_tasks = tasks

    examples: list[tuple[KernelTask, str]] = []
    for task in source_tasks:
        code = COLD_START_KERNELS.get(task.task_id)
        if code is not None:
            # Double-check canonical split from op_bank if known.
            try:
                canonical = get_task_by_id(task.task_id)
                if canonical.split != "train":
                    raise ValueError(f"Refusing non-train cold-start op {task.task_id!r}")
            except KeyError:
                pass
            examples.append((task, code))
    return examples


def run_cold_start_sft(
    model: Any,
    tokenizer: Any,
    *,
    train_tasks: list[KernelTask],
    results_dir: Path,
    prompt_builder: Callable[[KernelTask], str] = build_prompt,
    verifier_fn: Optional[Callable[..., VerifyResult]] = None,
    epochs: int = 3,
    learning_rate: float = 1e-4,
    grad_accum: int = 4,
    seed: int = 42,
    verify_before_sft: bool = True,
    verifier_timeout_s: float = 45.0,
) -> dict[str, Any]:
    """Run Stage-1 assistant-only LoRA Cold-Start SFT strictly on verified train-split kernels."""
    import torch
    import torch.nn.functional as F

    from kernel_r1.grpo_trainer import (
        _call_verifier,
        _model_device,
        format_prompt_for_model,
    )

    t_start = time.perf_counter()
    device = _model_device(model)
    use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    verifier_device = "cuda" if use_cuda else "cpu"

    candidates = get_cold_start_examples(train_tasks)
    if not candidates:
        return {
            "enabled": True,
            "epochs": epochs,
            "num_candidates": 0,
            "num_verified": 0,
            "verified_task_ids": [],
            "failed_task_ids": [],
            "optimizer_steps": 0,
            "final_loss": None,
            "wall_s": 0.0,
        }

    verified_examples: list[tuple[KernelTask, str, Optional[float]]] = []
    failed_details: list[dict[str, str]] = []

    if verify_before_sft:
        if verifier_fn is None:
            from kernel_r1.verifier import verify_candidate

            verifier_fn = verify_candidate
        if use_cuda:
            torch.cuda.empty_cache()
        for task, code in candidates:
            vr = _call_verifier(
                verifier_fn,
                task,
                code,
                device=verifier_device,
                timeout_s=verifier_timeout_s,
                step=0,
            )
            if vr.correct and not any(e.severity == "hard_fail" for e in vr.hack_events):
                verified_examples.append((task, code, vr.speedup_eager))
                sp = f"{vr.speedup_eager:.2f}x" if vr.speedup_eager is not None else "n/a"
                print(f"[cold-start] VERIFIED {task.task_id:32s} speedup_eager={sp}", flush=True)
            else:
                failed_details.append(
                    {
                        "task_id": task.task_id,
                        "error_type": str(vr.error_type or "Unknown"),
                        "error_message": str(vr.error_message or "")[:240],
                    }
                )
                print(
                    f"[cold-start] SKIPPED  {task.task_id:32s} {vr.error_type}: "
                    f"{str(vr.error_message or '')[:140]}",
                    flush=True,
                )
    else:
        verified_examples = [(t, c, None) for t, c in candidates]

    if not verified_examples:
        raise RuntimeError(
            "Stage-1 Cold-Start SFT found 0 verified train kernels; refusing to train on unverified code."
        )

    eos_str = getattr(tokenizer, "eos_token", None) or ""
    encoded_samples: list[tuple[Any, int]] = []
    for task, code, _ in verified_examples:
        formatted_prompt = format_prompt_for_model(
            tokenizer, prompt_builder(task), enable_thinking=False
        )
        prompt_ids = tokenizer(formatted_prompt, return_tensors="pt")["input_ids"][0]
        comp_text = code.strip() + ("\n" + eos_str if eos_str else "")
        try:
            comp_ids = tokenizer(comp_text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
        except TypeError:
            comp_ids = tokenizer(comp_text, return_tensors="pt")["input_ids"][0]
        prompt_len = int(prompt_ids.shape[0])
        if prompt_len >= 1 and int(comp_ids.shape[0]) >= 1:
            full_ids = torch.cat([prompt_ids, comp_ids], dim=0)
            encoded_samples.append((full_ids, prompt_len))

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=learning_rate, weight_decay=0.01)
    optimizer.zero_grad(set_to_none=True)

    total_micro = max(1, epochs * len(encoded_samples))
    total_opt_steps = max(1, math.ceil(total_micro / max(1, grad_accum)))
    rng = random.Random(seed)

    model.train()
    if hasattr(model, "config"):
        model.config.use_cache = False

    opt_step = 0
    accum = 0
    epoch_losses: list[float] = []

    for epoch in range(1, max(1, epochs) + 1):
        order = list(range(len(encoded_samples)))
        rng.shuffle(order)
        losses: list[float] = []

        for idx in order:
            full_ids, prompt_len = encoded_samples[idx]
            ids_2d = full_ids.unsqueeze(0).to(device)
            attn_2d = torch.ones_like(ids_2d)

            outputs = model(input_ids=ids_2d, attention_mask=attn_2d, use_cache=False)
            logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]

            shift_logits = logits[:, prompt_len - 1 : -1, :].float()
            targets = ids_2d[:, prompt_len:]
            loss = F.cross_entropy(
                shift_logits.reshape(-1, shift_logits.shape[-1]),
                targets.reshape(-1),
            )
            (loss / float(max(1, grad_accum))).backward()
            losses.append(float(loss.detach().item()))
            accum += 1

            if accum >= max(1, grad_accum):
                # Cosine LR schedule down to 20% of peak LR.
                progress = opt_step / max(1, total_opt_steps)
                lr_mult = 0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * progress))
                for pg in optimizer.param_groups:
                    pg["lr"] = learning_rate * lr_mult
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                accum = 0

        if accum > 0:
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            opt_step += 1
            accum = 0

        mean_loss = sum(losses) / max(1, len(losses))
        epoch_losses.append(round(mean_loss, 5))
        print(
            f"[cold-start] epoch={epoch}/{epochs} samples={len(losses)} "
            f"mean_sft_loss={mean_loss:.4f} opt_steps={opt_step}",
            flush=True,
        )

    summary = {
        "enabled": True,
        "epochs": epochs,
        "learning_rate": learning_rate,
        "num_candidates": len(candidates),
        "num_verified": len(verified_examples),
        "verified_task_ids": [t.task_id for t, _, _ in verified_examples],
        "verified_speedups_eager": {
            t.task_id: round(sp, 3) for t, _, sp in verified_examples if sp is not None
        },
        "failed_tasks": failed_details,
        "optimizer_steps": opt_step,
        "epoch_losses": epoch_losses,
        "final_loss": epoch_losses[-1] if epoch_losses else None,
        "wall_s": round(time.perf_counter() - t_start, 2),
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "stage1_cold_start_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary
