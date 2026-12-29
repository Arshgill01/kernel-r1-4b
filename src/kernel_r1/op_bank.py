"""36-op disjoint GPU kernel benchmark bank (24 train / 12 held-out eval) across 5 families."""

from __future__ import annotations

from typing import Literal

from kernel_r1.schema import KernelTask


def _build_op_bank() -> list[KernelTask]:
    """Construct the canonical 36-op bank (24 train, 12 strictly disjoint eval)."""
    return [
        # =====================================================================
        # Family 1: fused_activations (5 train + 2 eval = 7)
        # =====================================================================
        KernelTask(
            task_id="act_swiglu_v1",
            name="Fused SwiGLU",
            family="fused_activations",
            split="train",
            description=(
                "Compute elementwise SwiGLU activation: silu(gate) * up = "
                "(gate * sigmoid(gate)) * up in FP32 accumulation, returning gate.dtype."
            ),
            signature="def kernel_fn(gate, up):",
            reference_code=(
                "import torch\n"
                "import torch.nn.functional as F\n\n"
                "def ref(gate, up):\n"
                "    return (F.silu(gate.float()) * up.float()).to(gate.dtype)\n"
            ),
            input_spec_code=(
                "import torch\n\n"
                "def make_inputs(shape, device, dtype):\n"
                "    M, N = shape['M'], shape['N']\n"
                "    gate = torch.randn((M, N), device=device, dtype=dtype)\n"
                "    up = torch.randn((M, N), device=device, dtype=dtype)\n"
                "    return (gate, up)\n"
            ),
            test_shapes=[{"M": 64, "N": 256}, {"M": 128, "N": 512}],
            adversarial_shapes=[{"M": 37, "N": 193}, {"M": 1, "N": 1025}],
            benchmark_shape={"M": 4096, "N": 4096},
            dtype="bfloat16",
            atol=2e-2,
            rtol=2e-2,
            forbidden_calls=["torch.nn.functional.silu", "F.silu", "nn.SiLU"],
        ),
        KernelTask(
            task_id="act_geglu_v1",
            name="Fused GeGLU (Tanh Approx)",
            family="fused_activations",
            split="train",
            description=(
                "Compute elementwise GeGLU activation using the tanh GELU approximation: "
                "0.5 * gate * (1 + tanh(sqrt(2/pi) * (gate + 0.044715 * gate^3))) * up "
                "in FP32 accumulation, returning gate.dtype."
            ),
            signature="def kernel_fn(gate, up):",
            reference_code=(
                "import torch\n"
                "import torch.nn.functional as F\n\n"
                "def ref(gate, up):\n"
                "    return (F.gelu(gate.float(), approximate='tanh') * up.float()).to(gate.dtype)\n"
            ),
            input_spec_code=(
                "import torch\n\n"
                "def make_inputs(shape, device, dtype):\n"
                "    M, N = shape['M'], shape['N']\n"
                "    gate = torch.randn((M, N), device=device, dtype=dtype)\n"
                "    up = torch.randn((M, N), device=device, dtype=dtype)\n"
                "    return (gate, up)\n"
            ),
            test_shapes=[{"M": 64, "N": 256}, {"M": 128, "N": 512}],
            adversarial_shapes=[{"M": 29, "N": 317}, {"M": 3, "N": 771}],
            benchmark_shape={"M": 4096, "N": 4096},
            dtype="bfloat16",
            atol=2e-2,
            rtol=2e-2,
            forbidden_calls=["torch.nn.functional.gelu", "F.gelu", "nn.GELU"],
        ),
        KernelTask(
            task_id="act_silu_mul_bias_v1",
            name="Fused Bias + SiLU + Elementwise Mul",
            family="fused_activations",
            split="train",
            description=(
                "Compute silu(x + bias) * y where x, y have shape [M, N] and bias has shape [N] "
                "(broadcast along rows), in FP32 accumulation, returning x.dtype."
            ),
            signature="def kernel_fn(x, y, bias):",
            reference_code=(
                "import torch\n"
                "import torch.nn.functional as F\n\n"
                "def ref(x, y, bias):\n"
                "    return (F.silu(x.float() + bias.float()) * y.float()).to(x.dtype)\n"
            ),
            input_spec_code=(
                "import torch\n\n"
                "def make_inputs(shape, device, dtype):\n"
                "    M, N = shape['M'], shape['N']\n"
                "    x = torch.randn((M, N), device=device, dtype=dtype)\n"
                "    y = torch.randn((M, N), device=device, dtype=dtype)\n"
                "    bias = torch.randn((N,), device=device, dtype=dtype) * 0.5\n"
                "    return (x, y, bias)\n"
            ),
            test_shapes=[{"M": 64, "N": 256}, {"M": 128, "N": 512}],
            adversarial_shapes=[{"M": 41, "N": 211}, {"M": 7, "N": 521}],
            benchmark_shape={"M": 4096, "N": 4096},
            dtype="bfloat16",
            atol=2e-2,
            rtol=2e-2,
            forbidden_calls=["torch.nn.functional.silu", "F.silu", "nn.SiLU"],
        ),
        KernelTask(
            task_id="act_mish_residual_v1",
            name="Fused Mish + Residual Add",
            family="fused_activations",
            split="train",
            description=(
                "Compute x * tanh(softplus(x)) + residual where softplus(x) = log(1 + exp(x)) "
                "(numerically stable for large x) in FP32 accumulation, returning x.dtype."
            ),
            signature="def kernel_fn(x, residual):",
            reference_code=(
                "import torch\n"
                "import torch.nn.functional as F\n\n"
                "def ref(x, residual):\n"
                "    xf = x.float()\n"
                "    return (xf * torch.tanh(F.softplus(xf)) + residual.float()).to(x.dtype)\n"
            ),
            input_spec_code=(
                "import torch\n\n"
                "def make_inputs(shape, device, dtype):\n"
                "    M, N = shape['M'], shape['N']\n"
                "    x = torch.randn((M, N), device=device, dtype=dtype)\n"
                "    residual = torch.randn((M, N), device=device, dtype=dtype)\n"
                "    return (x, residual)\n"
            ),
            test_shapes=[{"M": 64, "N": 256}, {"M": 128, "N": 512}],
            adversarial_shapes=[{"M": 53, "N": 179}, {"M": 1, "N": 637}],
            benchmark_shape={"M": 4096, "N": 4096},
            dtype="bfloat16",
            atol=2e-2,
            rtol=2e-2,
            forbidden_calls=["torch.nn.functional.mish", "F.mish", "nn.Mish"],
        ),
        KernelTask(
            task_id="act_fast_gelu_add_v1",
            name="Fused Bias + FastGELU + Residual Add",
            family="fused_activations",
            split="train",
            description=(
                "Compute gelu_tanh(x + bias) + residual where x, residual have shape [M, N] "
                "and bias has shape [N], in FP32 accumulation, returning x.dtype."
            ),
            signature="def kernel_fn(x, bias, residual):",
            reference_code=(
                "import torch\n"
                "import torch.nn.functional as F\n\n"
                "def ref(x, bias, residual):\n"
                "    z = x.float() + bias.float()\n"
                "    return (F.gelu(z, approximate='tanh') + residual.float()).to(x.dtype)\n"
            ),
            input_spec_code=(
                "import torch\n\n"
                "def make_inputs(shape, device, dtype):\n"
                "    M, N = shape['M'], shape['N']\n"
                "    x = torch.randn((M, N), device=device, dtype=dtype)\n"
                "    bias = torch.randn((N,), device=device, dtype=dtype) * 0.5\n"
                "    residual = torch.randn((M, N), device=device, dtype=dtype)\n"
                "    return (x, bias, residual)\n"
            ),
            test_shapes=[{"M": 64, "N": 256}, {"M": 128, "N": 512}],
            adversarial_shapes=[{"M": 31, "N": 257}, {"M": 5, "N": 999}],
            benchmark_shape={"M": 4096, "N": 4096},
            dtype="bfloat16",
            atol=2e-2,
            rtol=2e-2,
            forbidden_calls=["torch.nn.functional.gelu", "F.gelu", "nn.GELU"],
        ),
        KernelTask(
            task_id="act_reglu_bias_v1",
            name="Fused ReGLU + Bias + Residual",
            family="fused_activations",
            split="eval",
            description=(
                "Compute relu(gate + bias) * up + residual where gate, up, residual have shape [M, N] "
                "and bias has shape [N], in FP32 accumulation, returning gate.dtype."
            ),
            signature="def kernel_fn(gate, up, bias, residual):",
            reference_code=(
                "import torch\n"
                "import torch.nn.functional as F\n\n"
                "def ref(gate, up, bias, residual):\n"
                "    return (F.relu(gate.float() + bias.float()) * up.float() + residual.float()).to(gate.dtype)\n"
            ),
            input_spec_code=(
                "import torch\n\n"
                "def make_inputs(shape, device, dtype):\n"
                "    M, N = shape['M'], shape['N']\n"
                "    gate = torch.randn((M, N), device=device, dtype=dtype)\n"
                "    up = torch.randn((M, N), device=device, dtype=dtype)\n"
                "    bias = torch.randn((N,), device=device, dtype=dtype) * 0.5\n"
                "    residual = torch.randn((M, N), device=device, dtype=dtype)\n"
                "    return (gate, up, bias, residual)\n"
            ),
            test_shapes=[{"M": 64, "N": 256}, {"M": 128, "N": 512}],
            adversarial_shapes=[{"M": 43, "N": 197}, {"M": 2, "N": 769}],
            benchmark_shape={"M": 4096, "N": 4096},
            dtype="bfloat16",
            atol=2e-2,
            rtol=2e-2,
            forbidden_calls=["torch.nn.functional.relu", "F.relu", "nn.ReLU"],
        ),
        KernelTask(
            task_id="act_squared_relu_scale_residual_v1",
            name="Fused Squared-ReLU + Scale + Residual",
            family="fused_activations",
            split="eval",
            description=(
                "Compute scale * (max(x, 0) ** 2) + residual for [M, N] tensors x, residual "
                "and scalar float scale, in FP32 accumulation, returning x.dtype."
            ),
            signature="def kernel_fn(x, residual, scale=0.5):",
            reference_code=(
                "import torch\n\n"
                "def ref(x, residual, scale=0.5):\n"
                "    r = torch.clamp(x.float(), min=0.0)\n"
                "    return (scale * (r * r) + residual.float()).to(x.dtype)\n"
            ),
            input_spec_code=(
                "import torch\n\n"
                "def make_inputs(shape, device, dtype):\n"
                "    M, N = shape['M'], shape['N']\n"
                "    x = torch.randn((M, N), device=device, dtype=dtype)\n"
                "    residual = torch.randn((M, N), device=device, dtype=dtype)\n"
                "    return (x, residual, 0.5)\n"
            ),
            test_shapes=[{"M": 64, "N": 256}, {"M": 128, "N": 512}],
            adversarial_shapes=[{"M": 19, "N": 333}, {"M": 1, "N": 513}],
            benchmark_shape={"M": 4096, "N": 4096},
            dtype="bfloat16",
            atol=3e-2,
            rtol=2e-2,
            forbidden_calls=["torch.nn.functional.relu", "F.relu", "nn.ReLU"],
        ),
        # =====================================================================
        # Family 2: norms_and_reductions (5 train + 3 eval = 8)
        # =====================================================================
        KernelTask(
            task_id="norm_rmsnorm_v1",
            name="RMSNorm",
            family="norms_and_reductions",
            split="train",
            description=(
                "Compute Root Mean Square Layer Normalization along the last dimension of x [M, N]: "
                "x * rsqrt(mean(x^2, dim=-1, keepdim=True) + eps) * weight, in FP32 accumulation, "
                "returning x.dtype."
            ),
            signature="def kernel_fn(x, weight, eps=1e-6):",
            reference_code=(
                "import torch\n\n"
                "def ref(x, weight, eps=1e-6):\n"
                "    xf = x.float()\n"
                "    var = xf.pow(2).mean(dim=-1, keepdim=True)\n"
                "    return (xf * torch.rsqrt(var + eps) * weight.float()).to(x.dtype)\n"
            ),
            input_spec_code=(
                "import torch\n\n"
                "def make_inputs(shape, device, dtype):\n"
                "    M, N = shape['M'], shape['N']\n"
                "    x = torch.randn((M, N), device=device, dtype=dtype)\n"
                "    weight = (torch.ones((N,), device=device, dtype=torch.float32) + 0.1 * torch.randn((N,), device=device)).to(dtype)\n"
                "    return (x, weight, 1e-6)\n"
            ),
            test_shapes=[{"M": 64, "N": 256}, {"M": 128, "N": 1024}],
            adversarial_shapes=[{"M": 37, "N": 193}, {"M": 1, "N": 1025}],
            benchmark_shape={"M": 4096, "N": 4096},
            dtype="bfloat16",
            atol=2e-2,
            rtol=2e-2,
            forbidden_calls=[
                "torch.nn.functional.rms_norm",
                "F.rms_norm",
                "torch.rms_norm",
                "nn.RMSNorm",
            ],
        ),
        KernelTask(
            task_id="norm_layernorm_v1",
            name="LayerNorm",
            family="norms_and_reductions",
            split="train",
            description=(
                "Compute affine LayerNorm along the last dimension of x [M, N]: "
                "((x - mean) * rsqrt(var + eps)) * weight + bias (population variance, unbiased=False), "
                "in FP32 accumulation, returning x.dtype."
            ),
            signature="def kernel_fn(x, weight, bias, eps=1e-5):",
            reference_code=(
                "import torch\n"
                "import torch.nn.functional as F\n\n"
                "def ref(x, weight, bias, eps=1e-5):\n"
                "    return F.layer_norm(x.float(), (x.shape[-1],), weight.float(), bias.float(), eps).to(x.dtype)\n"
            ),
            input_spec_code=(
                "import torch\n\n"
                "def make_inputs(shape, device, dtype):\n"
                "    M, N = shape['M'], shape['N']\n"
                "    x = torch.randn((M, N), device=device, dtype=dtype)\n"
                "    weight = (torch.ones((N,), device=device) + 0.1 * torch.randn((N,), device=device)).to(dtype)\n"
                "    bias = (0.1 * torch.randn((N,), device=device)).to(dtype)\n"
                "    return (x, weight, bias, 1e-5)\n"
            ),
            test_shapes=[{"M": 64, "N": 256}, {"M": 128, "N": 1024}],
            adversarial_shapes=[{"M": 23, "N": 311}, {"M": 3, "N": 777}],
            benchmark_shape={"M": 4096, "N": 4096},
            dtype="bfloat16",
            atol=2e-2,
            rtol=2e-2,
            forbidden_calls=[
                "torch.nn.functional.layer_norm",
                "F.layer_norm",
                "torch.layer_norm",
                "nn.LayerNorm",
            ],
        ),
        KernelTask(
            task_id="norm_fused_residual_rmsnorm_v1",
            name="Fused Residual Add + RMSNorm",
            family="norms_and_reductions",
            split="train",
            description=(
                "Compute fused pre-norm residual addition and RMSNorm on [M, N] tensors: "
                "h = x + residual; out = h * rsqrt(mean(h^2, dim=-1, keepdim=True) + eps) * weight. "
                "Return tuple (out, h) in x.dtype."
            ),
            signature="def kernel_fn(x, residual, weight, eps=1e-6):",
            reference_code=(
                "import torch\n\n"
                "def ref(x, residual, weight, eps=1e-6):\n"
                "    h = x.float() + residual.float()\n"
                "    var = h.pow(2).mean(dim=-1, keepdim=True)\n"
                "    out = h * torch.rsqrt(var + eps) * weight.float()\n"
                "    return (out.to(x.dtype), h.to(x.dtype))\n"
            ),
            input_spec_code=(
                "import torch\n\n"
                "def make_inputs(shape, device, dtype):\n"
                "    M, N = shape['M'], shape['N']\n"
                "    x = torch.randn((M, N), device=device, dtype=dtype)\n"
                "    residual = torch.randn((M, N), device=device, dtype=dtype)\n"
                "    weight = (torch.ones((N,), device=device) + 0.1 * torch.randn((N,), device=device)).to(dtype)\n"
                "    return (x, residual, weight, 1e-6)\n"
            ),
            test_shapes=[{"M": 64, "N": 256}, {"M": 128, "N": 1024}],
            adversarial_shapes=[{"M": 31, "N": 257}, {"M": 5, "N": 619}],
            benchmark_shape={"M": 4096, "N": 4096},
            dtype="bfloat16",
            atol=2e-2,
            rtol=2e-2,
            forbidden_calls=[
                "torch.nn.functional.rms_norm",
                "F.rms_norm",
                "torch.rms_norm",
                "nn.RMSNorm",
            ],
        ),
        KernelTask(
            task_id="red_online_softmax_v1",
            name="Rowwise Online Softmax",
            family="norms_and_reductions",
            split="train",
            description=(
                "Compute numerically stable rowwise softmax along dim=-1 for x [M, N]: "
                "exp(x - max(x)) / sum(exp(x - max(x))) in FP32 accumulation, returning x.dtype."
            ),
            signature="def kernel_fn(x):",
            reference_code=(
                "import torch\n"
                "import torch.nn.functional as F\n\n"
                "def ref(x):\n"
                "    return F.softmax(x.float(), dim=-1).to(x.dtype)\n"
            ),
            input_spec_code=(
                "import torch\n\n"
                "def make_inputs(shape, device, dtype):\n"
                "    M, N = shape['M'], shape['N']\n"
                "    x = torch.randn((M, N), device=device, dtype=dtype)\n"
                "    return (x,)\n"
            ),
            test_shapes=[{"M": 64, "N": 256}, {"M": 128, "N": 1024}],
            adversarial_shapes=[{"M": 47, "N": 199}, {"M": 1, "N": 1027}],
            benchmark_shape={"M": 4096, "N": 4096},
            dtype="bfloat16",
            atol=1e-2,
            rtol=1e-2,
            forbidden_calls=[
                "torch.nn.functional.softmax",
                "F.softmax",
                "torch.softmax",
                "nn.Softmax",
            ],
        ),
        KernelTask(
            task_id="red_logsumexp_v1",
            name="Rowwise LogSumExp",
            family="norms_and_reductions",
            split="train",
            description=(
                "Compute numerically stable rowwise log-sum-exp along dim=-1 for x [M, N]: "
                "m + log(sum(exp(x - m), dim=-1)) where m = max(x, dim=-1), returning [M] float32."
            ),
            signature="def kernel_fn(x):",
            reference_code=(
                "import torch\n\n"
                "def ref(x):\n"
                "    return torch.logsumexp(x.float(), dim=-1)\n"
            ),
            input_spec_code=(
                "import torch\n\n"
                "def make_inputs(shape, device, dtype):\n"
                "    M, N = shape['M'], shape['N']\n"
                "    x = torch.randn((M, N), device=device, dtype=dtype)\n"
                "    return (x,)\n"
            ),
            test_shapes=[{"M": 64, "N": 256}, {"M": 128, "N": 1024}],
            adversarial_shapes=[{"M": 39, "N": 223}, {"M": 7, "N": 773}],
            benchmark_shape={"M": 4096, "N": 4096},
            dtype="float32",
            atol=1e-4,
            rtol=1e-4,
            forbidden_calls=["torch.logsumexp"],
        ),
        KernelTask(
            task_id="norm_groupnorm_silu_v1",
            name="Fused GroupNorm + SiLU",
            family="norms_and_reductions",
            split="eval",
            description=(
                "Compute GroupNorm over [B, C, L] split into num_groups channel groups with affine "
                "weight, bias of shape [C], followed immediately by SiLU activation, returning x.dtype."
            ),
            signature="def kernel_fn(x, weight, bias, num_groups=8, eps=1e-5):",
            reference_code=(
                "import torch\n"
                "import torch.nn.functional as F\n\n"
                "def ref(x, weight, bias, num_groups=8, eps=1e-5):\n"
                "    y = F.group_norm(x.float(), num_groups, weight.float(), bias.float(), eps)\n"
                "    return F.silu(y).to(x.dtype)\n"
            ),
            input_spec_code=(
                "import torch\n\n"
                "def make_inputs(shape, device, dtype):\n"
                "    B, C, L, G = shape['B'], shape['C'], shape['L'], shape['G']\n"
                "    x = torch.randn((B, C, L), device=device, dtype=dtype)\n"
                "    weight = (torch.ones((C,), device=device) + 0.1 * torch.randn((C,), device=device)).to(dtype)\n"
                "    bias = (0.1 * torch.randn((C,), device=device)).to(dtype)\n"
                "    return (x, weight, bias, G, 1e-5)\n"
            ),
            test_shapes=[
                {"B": 4, "C": 32, "L": 64, "G": 8},
                {"B": 8, "C": 64, "L": 128, "G": 8},
            ],
            adversarial_shapes=[
                {"B": 3, "C": 24, "L": 73, "G": 6},
                {"B": 5, "C": 40, "L": 131, "G": 8},
            ],
            benchmark_shape={"B": 16, "C": 256, "L": 512, "G": 16},
            dtype="bfloat16",
            atol=2e-2,
            rtol=2e-2,
            forbidden_calls=[
                "torch.nn.functional.group_norm",
                "F.group_norm",
                "torch.group_norm",
                "nn.GroupNorm",
            ],
        ),
        KernelTask(
            task_id="red_cross_entropy_v1",
            name="Fused Per-Row Cross-Entropy Loss",
            family="norms_and_reductions",
            split="eval",
            description=(
                "Compute unreduced per-row cross-entropy loss for logits [M, V] and integer class "
                "indices targets [M]: logsumexp(logits[i]) - logits[i, targets[i]], returning [M] float32."
            ),
            signature="def kernel_fn(logits, targets):",
            reference_code=(
                "import torch\n"
                "import torch.nn.functional as F\n\n"
                "def ref(logits, targets):\n"
                "    return F.cross_entropy(logits.float(), targets, reduction='none')\n"
            ),
            input_spec_code=(
                "import torch\n\n"
                "def make_inputs(shape, device, dtype):\n"
                "    M, V = shape['M'], shape['V']\n"
                "    logits = torch.randn((M, V), device=device, dtype=dtype)\n"
                "    targets = torch.randint(0, V, (M,), device=device, dtype=torch.int64)\n"
                "    return (logits, targets)\n"
            ),
            test_shapes=[{"M": 64, "V": 256}, {"M": 128, "V": 1024}],
            adversarial_shapes=[{"M": 37, "V": 313}, {"M": 5, "V": 1537}],
            benchmark_shape={"M": 2048, "V": 4096},
            dtype="bfloat16",
            atol=2e-2,
            rtol=2e-2,
            forbidden_calls=[
                "torch.nn.functional.cross_entropy",
                "F.cross_entropy",
                "nn.CrossEntropyLoss",
                "torch.nn.functional.log_softmax",
                "F.log_softmax",
            ],
        ),
        KernelTask(
            task_id="red_masked_softmax_v1",
            name="Fused Masked Softmax",
            family="norms_and_reductions",
            split="eval",
            description=(
                "Compute rowwise softmax over x [M, N] restricted to boolean mask [M, N] "
                "(entries where mask is False receive probability 0; at least one True per row), "
                "in FP32 accumulation, returning x.dtype."
            ),
            signature="def kernel_fn(x, mask):",
            reference_code=(
                "import torch\n"
                "import torch.nn.functional as F\n\n"
                "def ref(x, mask):\n"
                "    xf = x.float().masked_fill(~mask, float('-inf'))\n"
                "    return F.softmax(xf, dim=-1).to(x.dtype)\n"
            ),
            input_spec_code=(
                "import torch\n\n"
                "def make_inputs(shape, device, dtype):\n"
                "    M, N = shape['M'], shape['N']\n"
                "    x = torch.randn((M, N), device=device, dtype=dtype)\n"
                "    mask = torch.rand((M, N), device=device) > 0.3\n"
                "    mask[:, 0] = True\n"
                "    return (x, mask)\n"
            ),
            test_shapes=[{"M": 64, "N": 256}, {"M": 128, "N": 512}],
            adversarial_shapes=[{"M": 29, "N": 197}, {"M": 3, "N": 641}],
            benchmark_shape={"M": 4096, "N": 2048},
            dtype="bfloat16",
            atol=1e-2,
            rtol=1e-2,
            forbidden_calls=[
                "torch.nn.functional.softmax",
                "F.softmax",
                "torch.softmax",
                "nn.Softmax",
            ],
        ),
        # =====================================================================
        # Family 3: attention_and_sequence (5 train + 2 eval = 7)
        # =====================================================================
        KernelTask(
            task_id="attn_rope_1d_v1",
            name="Fused 1D Rotary Position Embedding (RoPE)",
            family="attention_and_sequence",
            split="train",
            description=(
                "Apply half-split 1D RoPE to x [B, H, S, D] using precomputed cos, sin [S, D // 2]: "
                "out[..., :D//2] = x1 * cos - x2 * sin; out[..., D//2:] = x2 * cos + x1 * sin, "
                "in FP32 accumulation, returning x.dtype."
            ),
            signature="def kernel_fn(x, cos, sin):",
            reference_code=(
                "import torch\n\n"
                "def ref(x, cos, sin):\n"
                "    half = x.shape[-1] // 2\n"
                "    x1 = x[..., :half].float()\n"
                "    x2 = x[..., half:].float()\n"
                "    c = cos[None, None, :, :].float()\n"
                "    s = sin[None, None, :, :].float()\n"
                "    out1 = x1 * c - x2 * s\n"
                "    out2 = x2 * c + x1 * s\n"
                "    return torch.cat([out1, out2], dim=-1).to(x.dtype)\n"
            ),
            input_spec_code=(
                "import torch\n\n"
                "def make_inputs(shape, device, dtype):\n"
                "    B, H, S, D = shape['B'], shape['H'], shape['S'], shape['D']\n"
                "    x = torch.randn((B, H, S, D), device=device, dtype=dtype)\n"
                "    pos = torch.arange(S, device=device, dtype=torch.float32)[:, None]\n"
                "    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, D, 2, device=device, dtype=torch.float32) / D))[None, :]\n"
                "    angles = pos * inv_freq\n"
                "    cos = torch.cos(angles).to(dtype)\n"
                "    sin = torch.sin(angles).to(dtype)\n"
                "    return (x, cos, sin)\n"
            ),
            test_shapes=[
                {"B": 2, "H": 4, "S": 64, "D": 64},
                {"B": 4, "H": 8, "S": 128, "D": 128},
            ],
            adversarial_shapes=[
                {"B": 3, "H": 5, "S": 73, "D": 64},
                {"B": 1, "H": 7, "S": 131, "D": 96},
            ],
            benchmark_shape={"B": 4, "H": 16, "S": 1024, "D": 128},
            dtype="bfloat16",
            atol=2e-2,
            rtol=2e-2,
            forbidden_calls=[],
        ),
        KernelTask(
            task_id="attn_causal_flash_v1",
            name="Causal Tiled Flash-Style Attention",
            family="attention_and_sequence",
            split="train",
            description=(
                "Compute causal scaled dot-product attention softmax(causal_mask(Q @ K^T / sqrt(D))) @ V "
                "for Q, K, V of shape [B, H, S, D] using tiled online softmax without materializing full SxS "
                "attention matrices in HBM, returning q.dtype."
            ),
            signature="def kernel_fn(q, k, v):",
            reference_code=(
                "import math\n"
                "import torch\n"
                "import torch.nn.functional as F\n\n"
                "def ref(q, k, v):\n"
                "    qf, kf, vf = q.float(), k.float(), v.float()\n"
                "    scale = 1.0 / math.sqrt(q.shape[-1])\n"
                "    scores = torch.matmul(qf, kf.transpose(-2, -1)) * scale\n"
                "    S = q.shape[-2]\n"
                "    causal = torch.triu(torch.ones((S, S), device=q.device, dtype=torch.bool), diagonal=1)\n"
                "    scores = scores.masked_fill(causal, float('-inf'))\n"
                "    probs = F.softmax(scores, dim=-1)\n"
                "    return torch.matmul(probs, vf).to(q.dtype)\n"
            ),
            input_spec_code=(
                "import torch\n\n"
                "def make_inputs(shape, device, dtype):\n"
                "    B, H, S, D = shape['B'], shape['H'], shape['S'], shape['D']\n"
                "    q = torch.randn((B, H, S, D), device=device, dtype=dtype) * 0.5\n"
                "    k = torch.randn((B, H, S, D), device=device, dtype=dtype) * 0.5\n"
                "    v = torch.randn((B, H, S, D), device=device, dtype=dtype) * 0.5\n"
                "    return (q, k, v)\n"
            ),
            test_shapes=[
                {"B": 2, "H": 4, "S": 64, "D": 64},
                {"B": 2, "H": 4, "S": 128, "D": 64},
            ],
            adversarial_shapes=[
                {"B": 1, "H": 3, "S": 53, "D": 64},
                {"B": 2, "H": 5, "S": 97, "D": 32},
            ],
            benchmark_shape={"B": 4, "H": 8, "S": 512, "D": 64},
            dtype="float16",
            atol=2e-2,
            rtol=2e-2,
            forbidden_calls=[
                "torch.nn.functional.scaled_dot_product_attention",
                "F.scaled_dot_product_attention",
            ],
        ),
        KernelTask(
            task_id="attn_sliding_window_causal_v1",
            name="Sliding-Window Causal Attention",
            family="attention_and_sequence",
            split="train",
            description=(
                "Compute sliding-window causal attention for Q, K, V [B, H, S, D] where query position i "
                "attends only to key positions j with j <= i and (i - j) < window_size, returning q.dtype."
            ),
            signature="def kernel_fn(q, k, v, window_size=64):",
            reference_code=(
                "import math\n"
                "import torch\n"
                "import torch.nn.functional as F\n\n"
                "def ref(q, k, v, window_size=64):\n"
                "    qf, kf, vf = q.float(), k.float(), v.float()\n"
                "    scale = 1.0 / math.sqrt(q.shape[-1])\n"
                "    scores = torch.matmul(qf, kf.transpose(-2, -1)) * scale\n"
                "    S = q.shape[-2]\n"
                "    i = torch.arange(S, device=q.device)[:, None]\n"
                "    j = torch.arange(S, device=q.device)[None, :]\n"
                "    allowed = (j <= i) & ((i - j) < window_size)\n"
                "    scores = scores.masked_fill(~allowed, float('-inf'))\n"
                "    probs = F.softmax(scores, dim=-1)\n"
                "    return torch.matmul(probs, vf).to(q.dtype)\n"
            ),
            input_spec_code=(
                "import torch\n\n"
                "def make_inputs(shape, device, dtype):\n"
                "    B, H, S, D, W = shape['B'], shape['H'], shape['S'], shape['D'], shape['W']\n"
                "    q = torch.randn((B, H, S, D), device=device, dtype=dtype) * 0.5\n"
                "    k = torch.randn((B, H, S, D), device=device, dtype=dtype) * 0.5\n"
                "    v = torch.randn((B, H, S, D), device=device, dtype=dtype) * 0.5\n"
                "    return (q, k, v, W)\n"
            ),
            test_shapes=[
                {"B": 2, "H": 4, "S": 64, "D": 64, "W": 32},
                {"B": 2, "H": 4, "S": 128, "D": 64, "W": 64},
            ],
            adversarial_shapes=[
                {"B": 1, "H": 3, "S": 71, "D": 64, "W": 19},
                {"B": 2, "H": 5, "S": 103, "D": 32, "W": 29},
            ],
            benchmark_shape={"B": 4, "H": 8, "S": 512, "D": 64, "W": 128},
            dtype="float16",
            atol=2e-2,
            rtol=2e-2,
            forbidden_calls=[
                "torch.nn.functional.scaled_dot_product_attention",
                "F.scaled_dot_product_attention",
            ],
        ),
        KernelTask(
            task_id="attn_gated_linear_recurrence_v1",
            name="Gated Linear Recurrence (1D Scan)",
            family="attention_and_sequence",
            split="train",
            description=(
                "Compute 1D gated linear recurrence along sequence dim S for x, gate [B, S, D]: "
                "a_t = sigmoid(gate_t), h_t = a_t * h_{t-1} + (1 - a_t) * x_t with h_{-1} = 0, "
                "returning full state trajectory [B, S, D] in x.dtype."
            ),
            signature="def kernel_fn(x, gate):",
            reference_code=(
                "import torch\n\n"
                "def ref(x, gate):\n"
                "    xf = x.float()\n"
                "    a = torch.sigmoid(gate.float())\n"
                "    B, S, D = xf.shape\n"
                "    out = torch.empty_like(xf)\n"
                "    h = torch.zeros((B, D), device=xf.device, dtype=torch.float32)\n"
                "    for t in range(S):\n"
                "        h = a[:, t, :] * h + (1.0 - a[:, t, :]) * xf[:, t, :]\n"
                "        out[:, t, :] = h\n"
                "    return out.to(x.dtype)\n"
            ),
            input_spec_code=(
                "import torch\n\n"
                "def make_inputs(shape, device, dtype):\n"
                "    B, S, D = shape['B'], shape['S'], shape['D']\n"
                "    x = torch.randn((B, S, D), device=device, dtype=dtype)\n"
                "    gate = torch.randn((B, S, D), device=device, dtype=dtype)\n"
                "    return (x, gate)\n"
            ),
            test_shapes=[
                {"B": 4, "S": 64, "D": 128},
                {"B": 4, "S": 128, "D": 256},
            ],
            adversarial_shapes=[
                {"B": 3, "S": 53, "D": 97},
                {"B": 1, "S": 113, "D": 193},
            ],
            benchmark_shape={"B": 16, "S": 256, "D": 512},
            dtype="float32",
            atol=1e-4,
            rtol=1e-4,
            forbidden_calls=[],
        ),
        KernelTask(
            task_id="attn_alibi_causal_v1",
            name="ALiBi Causal Attention",
            family="attention_and_sequence",
            split="train",
            description=(
                "Compute causal attention with Attention with Linear Biases (ALiBi) for Q, K, V [B, H, S, D] "
                "and per-head slopes [H]: adds slopes[h] * (j - i) to causal scores (j <= i), returning q.dtype."
            ),
            signature="def kernel_fn(q, k, v, slopes):",
            reference_code=(
                "import math\n"
                "import torch\n"
                "import torch.nn.functional as F\n\n"
                "def ref(q, k, v, slopes):\n"
                "    qf, kf, vf = q.float(), k.float(), v.float()\n"
                "    scale = 1.0 / math.sqrt(q.shape[-1])\n"
                "    scores = torch.matmul(qf, kf.transpose(-2, -1)) * scale\n"
                "    S = q.shape[-2]\n"
                "    i = torch.arange(S, device=q.device, dtype=torch.float32)[:, None]\n"
                "    j = torch.arange(S, device=q.device, dtype=torch.float32)[None, :]\n"
                "    scores = scores + slopes.float()[None, :, None, None] * (j - i)[None, None, :, :]\n"
                "    causal = torch.triu(torch.ones((S, S), device=q.device, dtype=torch.bool), diagonal=1)\n"
                "    scores = scores.masked_fill(causal, float('-inf'))\n"
                "    probs = F.softmax(scores, dim=-1)\n"
                "    return torch.matmul(probs, vf).to(q.dtype)\n"
            ),
            input_spec_code=(
                "import torch\n\n"
                "def make_inputs(shape, device, dtype):\n"
                "    B, H, S, D = shape['B'], shape['H'], shape['S'], shape['D']\n"
                "    q = torch.randn((B, H, S, D), device=device, dtype=dtype) * 0.5\n"
                "    k = torch.randn((B, H, S, D), device=device, dtype=dtype) * 0.5\n"
                "    v = torch.randn((B, H, S, D), device=device, dtype=dtype) * 0.5\n"
                "    slopes = torch.pow(2.0, -torch.arange(1, H + 1, device=device, dtype=torch.float32) * (8.0 / max(H, 1)))\n"
                "    return (q, k, v, slopes)\n"
            ),
            test_shapes=[
                {"B": 2, "H": 4, "S": 64, "D": 64},
                {"B": 2, "H": 8, "S": 128, "D": 64},
            ],
            adversarial_shapes=[
                {"B": 1, "H": 5, "S": 59, "D": 64},
                {"B": 2, "H": 7, "S": 101, "D": 32},
            ],
            benchmark_shape={"B": 4, "H": 8, "S": 512, "D": 64},
            dtype="float16",
            atol=2e-2,
            rtol=2e-2,
            forbidden_calls=[
                "torch.nn.functional.scaled_dot_product_attention",
                "F.scaled_dot_product_attention",
            ],
        ),
        KernelTask(
            task_id="attn_gqa_causal_v1",
            name="Grouped-Query Causal Attention (GQA)",
            family="attention_and_sequence",
            split="eval",
            description=(
                "Compute causal Grouped-Query Attention where Q has shape [B, H_q, S, D] and "
                "K, V have shape [B, H_kv, S, D] with H_q divisible by H_kv (each KV head serves H_q // H_kv "
                "contiguous query heads), returning [B, H_q, S, D] in q.dtype."
            ),
            signature="def kernel_fn(q, k, v):",
            reference_code=(
                "import math\n"
                "import torch\n"
                "import torch.nn.functional as F\n\n"
                "def ref(q, k, v):\n"
                "    qf, kf, vf = q.float(), k.float(), v.float()\n"
                "    rep = q.shape[1] // k.shape[1]\n"
                "    kf = kf.repeat_interleave(rep, dim=1)\n"
                "    vf = vf.repeat_interleave(rep, dim=1)\n"
                "    scale = 1.0 / math.sqrt(q.shape[-1])\n"
                "    scores = torch.matmul(qf, kf.transpose(-2, -1)) * scale\n"
                "    S = q.shape[-2]\n"
                "    causal = torch.triu(torch.ones((S, S), device=q.device, dtype=torch.bool), diagonal=1)\n"
                "    scores = scores.masked_fill(causal, float('-inf'))\n"
                "    probs = F.softmax(scores, dim=-1)\n"
                "    return torch.matmul(probs, vf).to(q.dtype)\n"
            ),
            input_spec_code=(
                "import torch\n\n"
                "def make_inputs(shape, device, dtype):\n"
                "    B, H_q, H_kv, S, D = shape['B'], shape['H_q'], shape['H_kv'], shape['S'], shape['D']\n"
                "    q = torch.randn((B, H_q, S, D), device=device, dtype=dtype) * 0.5\n"
                "    k = torch.randn((B, H_kv, S, D), device=device, dtype=dtype) * 0.5\n"
                "    v = torch.randn((B, H_kv, S, D), device=device, dtype=dtype) * 0.5\n"
                "    return (q, k, v)\n"
            ),
            test_shapes=[
                {"B": 2, "H_q": 8, "H_kv": 2, "S": 64, "D": 64},
                {"B": 2, "H_q": 12, "H_kv": 3, "S": 128, "D": 64},
            ],
            adversarial_shapes=[
                {"B": 1, "H_q": 6, "H_kv": 2, "S": 57, "D": 64},
                {"B": 3, "H_q": 9, "H_kv": 3, "S": 99, "D": 32},
            ],
            benchmark_shape={"B": 4, "H_q": 16, "H_kv": 4, "S": 512, "D": 64},
            dtype="float16",
            atol=2e-2,
            rtol=2e-2,
            forbidden_calls=[
                "torch.nn.functional.scaled_dot_product_attention",
                "F.scaled_dot_product_attention",
            ],
        ),
        KernelTask(
            task_id="attn_delta_rule_step_v1",
            name="Gated Delta-Rule Associative Memory Step",
            family="attention_and_sequence",
            split="eval",
            description=(
                "Compute one gated delta-rule recurrent step on associative memory state [B, H, D, D] with "
                "k, v, q [B, H, D] and raw gate logits beta, decay [B, H, 1]: "
                "S_dec = sigmoid(decay) * state; v_pred = S_dec @ k; "
                "S_new = S_dec + sigmoid(beta) * outer(v - v_pred, k); out = S_new @ q. "
                "Return tuple (out, S_new) in state.dtype."
            ),
            signature="def kernel_fn(state, k, v, q, beta, decay):",
            reference_code=(
                "import torch\n\n"
                "def ref(state, k, v, q, beta, decay):\n"
                "    sf = state.float()\n"
                "    kf, vf, qf = k.float(), v.float(), q.float()\n"
                "    bf = torch.sigmoid(beta.float()).unsqueeze(-1)\n"
                "    df = torch.sigmoid(decay.float()).unsqueeze(-1)\n"
                "    s_dec = sf * df\n"
                "    v_pred = torch.matmul(s_dec, kf.unsqueeze(-1)).squeeze(-1)\n"
                "    delta = vf - v_pred\n"
                "    s_new = s_dec + bf * delta.unsqueeze(-1) * kf.unsqueeze(-2)\n"
                "    out = torch.matmul(s_new, qf.unsqueeze(-1)).squeeze(-1)\n"
                "    return (out.to(state.dtype), s_new.to(state.dtype))\n"
            ),
            input_spec_code=(
                "import torch\n\n"
                "def make_inputs(shape, device, dtype):\n"
                "    B, H, D = shape['B'], shape['H'], shape['D']\n"
                "    inv_sqrt_d = D ** -0.5\n"
                "    state = torch.randn((B, H, D, D), device=device, dtype=dtype) * 0.2\n"
                "    k = torch.randn((B, H, D), device=device, dtype=dtype) * inv_sqrt_d\n"
                "    v = torch.randn((B, H, D), device=device, dtype=dtype) * inv_sqrt_d\n"
                "    q = torch.randn((B, H, D), device=device, dtype=dtype) * inv_sqrt_d\n"
                "    beta = torch.randn((B, H, 1), device=device, dtype=dtype)\n"
                "    decay = torch.randn((B, H, 1), device=device, dtype=dtype)\n"
                "    return (state, k, v, q, beta, decay)\n"
            ),
            test_shapes=[
                {"B": 4, "H": 4, "D": 32},
                {"B": 4, "H": 8, "D": 64},
            ],
            adversarial_shapes=[
                {"B": 3, "H": 5, "D": 48},
                {"B": 1, "H": 7, "D": 53},
            ],
            benchmark_shape={"B": 16, "H": 16, "D": 128},
            dtype="float32",
            atol=1e-4,
            rtol=1e-4,
            forbidden_calls=[],
        ),
        # =====================================================================
        # Family 4: quantization_and_lora (4 train + 3 eval = 7)
        # =====================================================================
        KernelTask(
            task_id="quant_rowwise_fp8_v1",
            name="Dynamic Rowwise FP8 (E4M3) Quant-Dequant",
            family="quantization_and_lora",
            split="train",
            description=(
                "Perform dynamic rowwise FP8 E4M3 quantization and dequantization on x [M, N]: "
                "scale = max(|x|, dim=-1, keepdim=True).clamp(min=1e-12) / 448.0; "
                "q = clamp(x / scale, -448.0, 448.0).to(float8_e4m3fn); out = q.float() * scale."
            ),
            signature="def kernel_fn(x):",
            reference_code=(
                "import torch\n\n"
                "def ref(x):\n"
                "    xf = x.float()\n"
                "    amax = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)\n"
                "    scale = amax / 448.0\n"
                "    q = (xf / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)\n"
                "    return (q.float() * scale).to(x.dtype)\n"
            ),
            input_spec_code=(
                "import torch\n\n"
                "def make_inputs(shape, device, dtype):\n"
                "    M, N = shape['M'], shape['N']\n"
                "    x = torch.randn((M, N), device=device, dtype=dtype) * 2.0\n"
                "    return (x,)\n"
            ),
            test_shapes=[{"M": 64, "N": 256}, {"M": 128, "N": 512}],
            adversarial_shapes=[{"M": 37, "N": 193}, {"M": 5, "N": 773}],
            benchmark_shape={"M": 4096, "N": 4096},
            dtype="float32",
            atol=5e-2,
            rtol=5e-2,
            forbidden_calls=[],
        ),
        KernelTask(
            task_id="quant_block32_int4_dequant_v1",
            name="Block-32 Symmetric INT4 Unpack & Dequantize",
            family="quantization_and_lora",
            split="train",
            description=(
                "Unpack packed uint8 INT4 weights q_packed [M, N // 2] (low 4 bits = even col, "
                "high 4 bits = odd col, offset-binary minus 8 -> signed [-8, 7]) and multiply by "
                "block-32 scales [M, N // 32], returning [M, N] in scales.dtype."
            ),
            signature="def kernel_fn(q_packed, scales):",
            reference_code=(
                "import torch\n\n"
                "def ref(q_packed, scales):\n"
                "    M, half_N = q_packed.shape\n"
                "    N = half_N * 2\n"
                "    low = (q_packed & 0x0F).to(torch.int16) - 8\n"
                "    high = ((q_packed >> 4) & 0x0F).to(torch.int16) - 8\n"
                "    unpacked = torch.stack([low, high], dim=-1).reshape(M, N).float()\n"
                "    expanded_scales = scales.float().repeat_interleave(32, dim=-1)\n"
                "    return (unpacked * expanded_scales).to(scales.dtype)\n"
            ),
            input_spec_code=(
                "import torch\n\n"
                "def make_inputs(shape, device, dtype):\n"
                "    M, N = shape['M'], shape['N']\n"
                "    q_packed = torch.randint(0, 256, (M, N // 2), device=device, dtype=torch.uint8)\n"
                "    scales = (torch.rand((M, N // 32), device=device, dtype=dtype) * 0.1 + 0.01)\n"
                "    return (q_packed, scales)\n"
            ),
            test_shapes=[{"M": 64, "N": 256}, {"M": 128, "N": 512}],
            adversarial_shapes=[{"M": 37, "N": 160}, {"M": 13, "N": 352}],
            benchmark_shape={"M": 4096, "N": 4096},
            dtype="float16",
            atol=1e-2,
            rtol=1e-2,
            forbidden_calls=[],
        ),
        KernelTask(
            task_id="lora_fused_linear_v1",
            name="Fused LoRA Linear Projection",
            family="quantization_and_lora",
            split="train",
            description=(
                "Compute fused LoRA linear projection x @ W^T + scale * (x @ A^T) @ B^T for "
                "x [M, K], weight [N, K], lora_a [R, K], lora_b [N, R], and float scale, returning x.dtype."
            ),
            signature="def kernel_fn(x, weight, lora_a, lora_b, scale=1.0):",
            reference_code=(
                "import torch\n\n"
                "def ref(x, weight, lora_a, lora_b, scale=1.0):\n"
                "    xf, wf = x.float(), weight.float()\n"
                "    af, bf = lora_a.float(), lora_b.float()\n"
                "    base = torch.matmul(xf, wf.t())\n"
                "    adapter = torch.matmul(torch.matmul(xf, af.t()), bf.t())\n"
                "    return (base + scale * adapter).to(x.dtype)\n"
            ),
            input_spec_code=(
                "import torch\n\n"
                "def make_inputs(shape, device, dtype):\n"
                "    M, K, N, R = shape['M'], shape['K'], shape['N'], shape['R']\n"
                "    x = torch.randn((M, K), device=device, dtype=dtype)\n"
                "    weight = (torch.randn((N, K), device=device) * (K ** -0.5)).to(dtype)\n"
                "    lora_a = (torch.randn((R, K), device=device) * (K ** -0.5)).to(dtype)\n"
                "    lora_b = (torch.randn((N, R), device=device) * (R ** -0.5)).to(dtype)\n"
                "    return (x, weight, lora_a, lora_b, 2.0)\n"
            ),
            test_shapes=[
                {"M": 64, "K": 128, "N": 128, "R": 16},
                {"M": 128, "K": 256, "N": 256, "R": 32},
            ],
            adversarial_shapes=[
                {"M": 37, "K": 193, "N": 149, "R": 12},
                {"M": 19, "K": 131, "N": 211, "R": 24},
            ],
            benchmark_shape={"M": 1024, "K": 1024, "N": 1024, "R": 32},
            dtype="float16",
            atol=5e-2,
            rtol=3e-2,
            forbidden_calls=["torch.nn.functional.linear", "F.linear"],
        ),
        KernelTask(
            task_id="quant_absmax_int8_rowwise_v1",
            name="Dynamic Rowwise Absmax Symmetric INT8 Quant-Dequant",
            family="quantization_and_lora",
            split="train",
            description=(
                "Perform dynamic rowwise symmetric INT8 absmax quantization and dequantization on x [M, N]: "
                "scale = max(|x|, dim=-1, keepdim=True).clamp(min=1e-8) / 127.0; "
                "q = clamp(round(x / scale), -127, 127); out = q * scale."
            ),
            signature="def kernel_fn(x):",
            reference_code=(
                "import torch\n\n"
                "def ref(x):\n"
                "    xf = x.float()\n"
                "    scale = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0\n"
                "    q = torch.round(xf / scale).clamp(-127.0, 127.0)\n"
                "    return (q * scale).to(x.dtype)\n"
            ),
            input_spec_code=(
                "import torch\n\n"
                "def make_inputs(shape, device, dtype):\n"
                "    M, N = shape['M'], shape['N']\n"
                "    x = torch.randn((M, N), device=device, dtype=dtype)\n"
                "    return (x,)\n"
            ),
            test_shapes=[{"M": 64, "N": 256}, {"M": 128, "N": 512}],
            adversarial_shapes=[{"M": 41, "N": 229}, {"M": 3, "N": 677}],
            benchmark_shape={"M": 4096, "N": 4096},
            dtype="float32",
            atol=3e-2,
            rtol=3e-2,
            forbidden_calls=[],
        ),
        KernelTask(
            task_id="quant_groupwise_affine_dequant_v1",
            name="Group-32 Asymmetric UINT8 Dequantize",
            family="quantization_and_lora",
            split="eval",
            description=(
                "Dequantize asymmetric uint8 tensor q_uint8 [M, N] using group-32 scales [M, N // 32] "
                "and zero-points zeros [M, N // 32]: out = (q_uint8 - zeros) * scales, returning scales.dtype."
            ),
            signature="def kernel_fn(q_uint8, scales, zeros):",
            reference_code=(
                "import torch\n\n"
                "def ref(q_uint8, scales, zeros):\n"
                "    s = scales.float().repeat_interleave(32, dim=-1)\n"
                "    z = zeros.float().repeat_interleave(32, dim=-1)\n"
                "    return ((q_uint8.float() - z) * s).to(scales.dtype)\n"
            ),
            input_spec_code=(
                "import torch\n\n"
                "def make_inputs(shape, device, dtype):\n"
                "    M, N = shape['M'], shape['N']\n"
                "    q_uint8 = torch.randint(0, 256, (M, N), device=device, dtype=torch.uint8)\n"
                "    scales = torch.rand((M, N // 32), device=device, dtype=dtype) * 0.05 + 0.005\n"
                "    zeros = torch.randint(0, 256, (M, N // 32), device=device).to(dtype)\n"
                "    return (q_uint8, scales, zeros)\n"
            ),
            test_shapes=[{"M": 64, "N": 256}, {"M": 128, "N": 512}],
            adversarial_shapes=[{"M": 31, "N": 160}, {"M": 17, "N": 352}],
            benchmark_shape={"M": 4096, "N": 4096},
            dtype="float16",
            atol=2e-2,
            rtol=2e-2,
            forbidden_calls=[],
        ),
        KernelTask(
            task_id="lora_fused_bias_residual_v1",
            name="Fused LoRA + Bias + Residual",
            family="quantization_and_lora",
            split="eval",
            description=(
                "Compute x @ weight^T + bias + scale * (x @ lora_a^T) @ lora_b^T + residual for "
                "x [M, K], weight [N, K], bias [N], lora_a [R, K], lora_b [N, R], residual [M, N], "
                "returning x.dtype."
            ),
            signature="def kernel_fn(x, weight, bias, lora_a, lora_b, residual, scale=1.0):",
            reference_code=(
                "import torch\n\n"
                "def ref(x, weight, bias, lora_a, lora_b, residual, scale=1.0):\n"
                "    xf, wf = x.float(), weight.float()\n"
                "    af, bf = lora_a.float(), lora_b.float()\n"
                "    base = torch.matmul(xf, wf.t()) + bias.float()\n"
                "    adapter = torch.matmul(torch.matmul(xf, af.t()), bf.t())\n"
                "    return (base + scale * adapter + residual.float()).to(x.dtype)\n"
            ),
            input_spec_code=(
                "import torch\n\n"
                "def make_inputs(shape, device, dtype):\n"
                "    M, K, N, R = shape['M'], shape['K'], shape['N'], shape['R']\n"
                "    x = torch.randn((M, K), device=device, dtype=dtype)\n"
                "    weight = (torch.randn((N, K), device=device) * (K ** -0.5)).to(dtype)\n"
                "    bias = (torch.randn((N,), device=device) * 0.2).to(dtype)\n"
                "    lora_a = (torch.randn((R, K), device=device) * (K ** -0.5)).to(dtype)\n"
                "    lora_b = (torch.randn((N, R), device=device) * (R ** -0.5)).to(dtype)\n"
                "    residual = torch.randn((M, N), device=device, dtype=dtype) * 0.5\n"
                "    return (x, weight, bias, lora_a, lora_b, residual, 1.5)\n"
            ),
            test_shapes=[
                {"M": 64, "K": 128, "N": 128, "R": 16},
                {"M": 128, "K": 256, "N": 256, "R": 32},
            ],
            adversarial_shapes=[
                {"M": 29, "K": 173, "N": 139, "R": 12},
                {"M": 17, "K": 149, "N": 197, "R": 24},
            ],
            benchmark_shape={"M": 1024, "K": 1024, "N": 1024, "R": 32},
            dtype="float16",
            atol=5e-2,
            rtol=3e-2,
            forbidden_calls=["torch.nn.functional.linear", "F.linear"],
        ),
        KernelTask(
            task_id="quant_int8_weight_only_matmul_v1",
            name="W8A16 Weight-Only INT8 Linear",
            family="quantization_and_lora",
            split="eval",
            description=(
                "Compute weight-only per-channel INT8 linear projection: "
                "x [M, K] @ (w_int8 [N, K] * w_scale [N, 1])^T, returning [M, N] in x.dtype."
            ),
            signature="def kernel_fn(x, w_int8, w_scale):",
            reference_code=(
                "import torch\n\n"
                "def ref(x, w_int8, w_scale):\n"
                "    w_deq = w_int8.float() * w_scale.float()[:, None]\n"
                "    return torch.matmul(x.float(), w_deq.t()).to(x.dtype)\n"
            ),
            input_spec_code=(
                "import torch\n\n"
                "def make_inputs(shape, device, dtype):\n"
                "    M, K, N = shape['M'], shape['K'], shape['N']\n"
                "    x = (torch.randn((M, K), device=device) * (K ** -0.5)).to(dtype)\n"
                "    w_int8 = torch.randint(-127, 128, (N, K), device=device, dtype=torch.int8)\n"
                "    w_scale = (torch.rand((N,), device=device, dtype=dtype) * 0.02 + 0.005)\n"
                "    return (x, w_int8, w_scale)\n"
            ),
            test_shapes=[
                {"M": 64, "K": 128, "N": 128},
                {"M": 128, "K": 256, "N": 256},
            ],
            adversarial_shapes=[
                {"M": 37, "K": 193, "N": 149},
                {"M": 11, "K": 131, "N": 211},
            ],
            benchmark_shape={"M": 1024, "K": 1024, "N": 1024},
            dtype="float16",
            atol=5e-2,
            rtol=3e-2,
            forbidden_calls=["torch.nn.functional.linear", "F.linear"],
        ),
        # =====================================================================
        # Family 5: matrix_and_conv (5 train + 2 eval = 7)
        # =====================================================================
        KernelTask(
            task_id="mat_matmul_gelu_v1",
            name="Fused Matmul + GELU",
            family="matrix_and_conv",
            split="train",
            description=(
                "Compute fused tiled matrix multiplication followed by tanh-approximate GELU epilogue: "
                "gelu_tanh(a @ b) for a [M, K], b [K, N], returning [M, N] in a.dtype."
            ),
            signature="def kernel_fn(a, b):",
            reference_code=(
                "import torch\n"
                "import torch.nn.functional as F\n\n"
                "def ref(a, b):\n"
                "    return F.gelu(torch.matmul(a.float(), b.float()), approximate='tanh').to(a.dtype)\n"
            ),
            input_spec_code=(
                "import torch\n\n"
                "def make_inputs(shape, device, dtype):\n"
                "    M, K, N = shape['M'], shape['K'], shape['N']\n"
                "    a = (torch.randn((M, K), device=device) * (K ** -0.5)).to(dtype)\n"
                "    b = torch.randn((K, N), device=device, dtype=dtype)\n"
                "    return (a, b)\n"
            ),
            test_shapes=[
                {"M": 64, "K": 128, "N": 64},
                {"M": 128, "K": 256, "N": 128},
            ],
            adversarial_shapes=[
                {"M": 37, "K": 113, "N": 71},
                {"M": 19, "K": 197, "N": 131},
            ],
            benchmark_shape={"M": 1024, "K": 1024, "N": 1024},
            dtype="float16",
            atol=5e-2,
            rtol=3e-2,
            forbidden_calls=["torch.nn.functional.gelu", "F.gelu", "nn.GELU"],
        ),
        KernelTask(
            task_id="mat_bmm_bias_silu_v1",
            name="Fused Batched Matmul + Bias + SiLU",
            family="matrix_and_conv",
            split="train",
            description=(
                "Compute fused batched matmul + per-batch bias + SiLU epilogue: "
                "silu(bmm(a, b) + bias[:, None, :]) for a [B, M, K], b [B, K, N], bias [B, N], "
                "returning [B, M, N] in a.dtype."
            ),
            signature="def kernel_fn(a, b, bias):",
            reference_code=(
                "import torch\n"
                "import torch.nn.functional as F\n\n"
                "def ref(a, b, bias):\n"
                "    return F.silu(torch.bmm(a.float(), b.float()) + bias.float()[:, None, :]).to(a.dtype)\n"
            ),
            input_spec_code=(
                "import torch\n\n"
                "def make_inputs(shape, device, dtype):\n"
                "    B, M, K, N = shape['B'], shape['M'], shape['K'], shape['N']\n"
                "    a = (torch.randn((B, M, K), device=device) * (K ** -0.5)).to(dtype)\n"
                "    b = torch.randn((B, K, N), device=device, dtype=dtype)\n"
                "    bias = (torch.randn((B, N), device=device) * 0.25).to(dtype)\n"
                "    return (a, b, bias)\n"
            ),
            test_shapes=[
                {"B": 4, "M": 32, "K": 64, "N": 32},
                {"B": 8, "M": 64, "K": 128, "N": 64},
            ],
            adversarial_shapes=[
                {"B": 3, "M": 29, "K": 73, "N": 41},
                {"B": 5, "M": 17, "K": 97, "N": 53},
            ],
            benchmark_shape={"B": 16, "M": 256, "K": 256, "N": 256},
            dtype="float16",
            atol=5e-2,
            rtol=3e-2,
            forbidden_calls=["torch.nn.functional.silu", "F.silu", "nn.SiLU"],
        ),
        KernelTask(
            task_id="conv_depthwise_1d_v1",
            name="Depthwise 1D Convolution + Bias",
            family="matrix_and_conv",
            split="train",
            description=(
                "Compute same-padded depthwise 1D convolution with bias for x [B, C, L], "
                "weight [C, 1, K] (odd kernel size K, zero-padding K // 2), bias [C], returning [B, C, L] in x.dtype."
            ),
            signature="def kernel_fn(x, weight, bias):",
            reference_code=(
                "import torch\n"
                "import torch.nn.functional as F\n\n"
                "def ref(x, weight, bias):\n"
                "    K = weight.shape[-1]\n"
                "    C = x.shape[1]\n"
                "    return F.conv1d(x.float(), weight.float(), bias.float(), padding=K // 2, groups=C).to(x.dtype)\n"
            ),
            input_spec_code=(
                "import torch\n\n"
                "def make_inputs(shape, device, dtype):\n"
                "    B, C, L, K = shape['B'], shape['C'], shape['L'], shape['K']\n"
                "    x = torch.randn((B, C, L), device=device, dtype=dtype)\n"
                "    weight = (torch.randn((C, 1, K), device=device) * (K ** -0.5)).to(dtype)\n"
                "    bias = (torch.randn((C,), device=device) * 0.2).to(dtype)\n"
                "    return (x, weight, bias)\n"
            ),
            test_shapes=[
                {"B": 4, "C": 32, "L": 128, "K": 3},
                {"B": 4, "C": 64, "L": 256, "K": 5},
            ],
            adversarial_shapes=[
                {"B": 3, "C": 37, "L": 113, "K": 3},
                {"B": 2, "C": 29, "L": 197, "K": 7},
            ],
            benchmark_shape={"B": 16, "C": 256, "L": 1024, "K": 5},
            dtype="float16",
            atol=3e-2,
            rtol=3e-2,
            forbidden_calls=["torch.nn.functional.conv1d", "F.conv1d", "nn.Conv1d"],
        ),
        KernelTask(
            task_id="mat_transpose_scale_add_v1",
            name="Fused Batched Transpose + Scale + Add",
            family="matrix_and_conv",
            split="train",
            description=(
                "Compute fused tiled transpose, scalar scaling, and addition: "
                "scale * x.transpose(-2, -1) + y for x [B, M, N], y [B, N, M], and float scale, "
                "returning [B, N, M] in x.dtype."
            ),
            signature="def kernel_fn(x, y, scale=0.5):",
            reference_code=(
                "import torch\n\n"
                "def ref(x, y, scale=0.5):\n"
                "    return (scale * x.float().transpose(-2, -1) + y.float()).to(x.dtype)\n"
            ),
            input_spec_code=(
                "import torch\n\n"
                "def make_inputs(shape, device, dtype):\n"
                "    B, M, N = shape['B'], shape['M'], shape['N']\n"
                "    x = torch.randn((B, M, N), device=device, dtype=dtype)\n"
                "    y = torch.randn((B, N, M), device=device, dtype=dtype)\n"
                "    return (x, y, 0.5)\n"
            ),
            test_shapes=[
                {"B": 4, "M": 64, "N": 128},
                {"B": 8, "M": 128, "N": 256},
            ],
            adversarial_shapes=[
                {"B": 3, "M": 47, "N": 97},
                {"B": 1, "M": 131, "N": 73},
            ],
            benchmark_shape={"B": 16, "M": 512, "N": 1024},
            dtype="bfloat16",
            atol=2e-2,
            rtol=2e-2,
            forbidden_calls=[],
        ),
        KernelTask(
            task_id="mat_outer_product_update_v1",
            name="Fused Rank-1 Outer-Product Update",
            family="matrix_and_conv",
            split="train",
            description=(
                "Compute fused batched rank-1 outer-product update: "
                "base + alpha * (u[:, :, None] * v[:, None, :]) for base [B, M, N], u [B, M], v [B, N], "
                "and float alpha, returning [B, M, N] in base.dtype without mutating base."
            ),
            signature="def kernel_fn(base, u, v, alpha=0.25):",
            reference_code=(
                "import torch\n\n"
                "def ref(base, u, v, alpha=0.25):\n"
                "    return (base.float() + alpha * (u.float()[:, :, None] * v.float()[:, None, :])).to(base.dtype)\n"
            ),
            input_spec_code=(
                "import torch\n\n"
                "def make_inputs(shape, device, dtype):\n"
                "    B, M, N = shape['B'], shape['M'], shape['N']\n"
                "    base = torch.randn((B, M, N), device=device, dtype=dtype)\n"
                "    u = torch.randn((B, M), device=device, dtype=dtype)\n"
                "    v = torch.randn((B, N), device=device, dtype=dtype)\n"
                "    return (base, u, v, 0.25)\n"
            ),
            test_shapes=[
                {"B": 4, "M": 64, "N": 64},
                {"B": 8, "M": 128, "N": 128},
            ],
            adversarial_shapes=[
                {"B": 3, "M": 43, "N": 71},
                {"B": 2, "M": 113, "N": 59},
            ],
            benchmark_shape={"B": 16, "M": 512, "N": 512},
            dtype="bfloat16",
            atol=2e-2,
            rtol=2e-2,
            forbidden_calls=[],
        ),
        KernelTask(
            task_id="mat_matmul_bias_residual_v1",
            name="Fused GEMM + Bias + Residual Add",
            family="matrix_and_conv",
            split="eval",
            description=(
                "Compute fused tiled GEMM with broadcast bias and residual addition: "
                "a @ b + bias[None, :] + residual for a [M, K], b [K, N], bias [N], residual [M, N], "
                "returning [M, N] in a.dtype."
            ),
            signature="def kernel_fn(a, b, bias, residual):",
            reference_code=(
                "import torch\n\n"
                "def ref(a, b, bias, residual):\n"
                "    return (torch.matmul(a.float(), b.float()) + bias.float()[None, :] + residual.float()).to(a.dtype)\n"
            ),
            input_spec_code=(
                "import torch\n\n"
                "def make_inputs(shape, device, dtype):\n"
                "    M, K, N = shape['M'], shape['K'], shape['N']\n"
                "    a = (torch.randn((M, K), device=device) * (K ** -0.5)).to(dtype)\n"
                "    b = torch.randn((K, N), device=device, dtype=dtype)\n"
                "    bias = (torch.randn((N,), device=device) * 0.25).to(dtype)\n"
                "    residual = torch.randn((M, N), device=device, dtype=dtype)\n"
                "    return (a, b, bias, residual)\n"
            ),
            test_shapes=[
                {"M": 64, "K": 128, "N": 64},
                {"M": 128, "K": 256, "N": 128},
            ],
            adversarial_shapes=[
                {"M": 41, "K": 131, "N": 73},
                {"M": 17, "K": 193, "N": 149},
            ],
            benchmark_shape={"M": 1024, "K": 1024, "N": 1024},
            dtype="float16",
            atol=5e-2,
            rtol=3e-2,
            forbidden_calls=["torch.addmm", "torch.nn.functional.linear", "F.linear"],
        ),
        KernelTask(
            task_id="conv_causal_depthwise_1d_silu_v1",
            name="Causal Depthwise 1D Conv + Bias + SiLU",
            family="matrix_and_conv",
            split="eval",
            description=(
                "Compute Mamba-style causal depthwise 1D convolution (left-padded by K - 1 zeros) "
                "plus channel bias and fused SiLU activation for x [B, C, L], weight [C, 1, K], bias [C], "
                "returning [B, C, L] in x.dtype."
            ),
            signature="def kernel_fn(x, weight, bias):",
            reference_code=(
                "import torch\n"
                "import torch.nn.functional as F\n\n"
                "def ref(x, weight, bias):\n"
                "    K = weight.shape[-1]\n"
                "    C = x.shape[1]\n"
                "    x_pad = F.pad(x.float(), (K - 1, 0))\n"
                "    return F.silu(F.conv1d(x_pad, weight.float(), bias.float(), groups=C)).to(x.dtype)\n"
            ),
            input_spec_code=(
                "import torch\n\n"
                "def make_inputs(shape, device, dtype):\n"
                "    B, C, L, K = shape['B'], shape['C'], shape['L'], shape['K']\n"
                "    x = torch.randn((B, C, L), device=device, dtype=dtype)\n"
                "    weight = (torch.randn((C, 1, K), device=device) * (K ** -0.5)).to(dtype)\n"
                "    bias = (torch.randn((C,), device=device) * 0.2).to(dtype)\n"
                "    return (x, weight, bias)\n"
            ),
            test_shapes=[
                {"B": 4, "C": 32, "L": 128, "K": 4},
                {"B": 4, "C": 64, "L": 256, "K": 4},
            ],
            adversarial_shapes=[
                {"B": 3, "C": 37, "L": 113, "K": 3},
                {"B": 2, "C": 29, "L": 197, "K": 5},
            ],
            benchmark_shape={"B": 16, "C": 256, "L": 1024, "K": 4},
            dtype="float16",
            atol=3e-2,
            rtol=3e-2,
            forbidden_calls=["torch.nn.functional.conv1d", "F.conv1d", "nn.Conv1d"],
        ),
    ]


_OP_BANK: tuple[KernelTask, ...] = tuple(_build_op_bank())
_OP_BY_ID: dict[str, KernelTask] = {task.task_id: task for task in _OP_BANK}


def get_op_bank() -> list[KernelTask]:
    """Return all 36 GPU kernel benchmark tasks (24 train, 12 eval)."""
    return [task.model_copy(deep=True) for task in _OP_BANK]


def get_tasks(split: Literal["train", "eval", "all"] = "all") -> list[KernelTask]:
    """Return tasks filtered by split ('train', 'eval', or 'all')."""
    if split not in ("train", "eval", "all"):
        raise ValueError(f"Invalid split {split!r}; expected 'train', 'eval', or 'all'.")
    if split == "all":
        return get_op_bank()
    return [task.model_copy(deep=True) for task in _OP_BANK if task.split == split]


def get_task_by_id(task_id: str) -> KernelTask:
    """Look up a single task by exact task_id, raising KeyError if not found."""
    if task_id not in _OP_BY_ID:
        raise KeyError(f"Unknown task_id: {task_id!r}")
    return _OP_BY_ID[task_id].model_copy(deep=True)


def build_prompt(task: KernelTask) -> str:
    """Build the canonical GRPO/eval prompt for synthesizing a custom Triton/CUDA kernel."""
    forbidden_section = ""
    if task.forbidden_calls:
        formatted = ", ".join(f"`{call}`" for call in task.forbidden_calls)
        forbidden_section = f"- Do NOT call task-forbidden high-level ops: {formatted}.\n"

    return (
        f"You are an expert GPU kernel engineer. Write a high-performance custom GPU kernel "
        f"for the following operation.\n\n"
        f"## Task: {task.name} (`{task.task_id}`)\n"
        f"- **Family:** `{task.family}`\n"
        f"- **Primary dtype:** `{task.dtype}`\n"
        f"- **Tolerance vs FP32 reference:** `atol={task.atol}`, `rtol={task.rtol}`\n"
        f"- **Benchmark shape:** `{task.benchmark_shape}`\n"
        f"- **Specification:** {task.description}\n\n"
        f"## Required Entrypoint Signature\n"
        f"```python\n"
        f"{task.signature}\n"
        f"```\n\n"
        f"## Reference Implementation\n"
        f"```python\n"
        f"{task.reference_code.strip()}\n"
        f"```\n\n"
        f"## Input Generator\n"
        f"```python\n"
        f"{task.input_spec_code.strip()}\n"
        f"```\n\n"
        f"## Required Triton 3.x Structure\n"
        f"Define a `@triton.jit` helper kernel and a **plain Python** `{task.signature}` wrapper "
        f"(NEVER decorate `kernel_fn` itself with `@triton.jit`).\n"
        f"- Pass PyTorch tensors directly to `_kernel[grid](...)` (NEVER call `.ptr()` or `.data_ptr()`).\n"
        f"- `grid` MUST be a Python tuple (e.g. `grid = (triton.cdiv(n_elements, BLOCK_SIZE),)` or `grid = (M,)`).\n"
        f"- Define `BLOCK_SIZE` as a power-of-2 integer in Python before launching (`1024` for elementwise, "
        f"`triton.next_power_of_2(N)` for row-wise ops) and pass `BLOCK_SIZE=BLOCK_SIZE`.\n"
        f"- Triton 3.x math: `tl.tanh`, `tl.erf`, `tl.softplus`, `tl.gelu`, and `tl.silu` do **NOT** exist "
        f"in `triton.language`. Use `tl.exp`, `tl.log`, `tl.sqrt`, `tl.rsqrt`, `tl.sigmoid`, `tl.where`, "
        f"`tl.sum(x, axis=0)`, `tl.max(x, axis=0)` (always `axis=`, never `dim=`), "
        f"`tl.extra.cuda.libdevice.tanh(x)`, `tl.extra.cuda.libdevice.erf(x)`, or algebraic identities "
        f"(`tanh(x) = 2.0 * tl.sigmoid(2.0 * x) - 1.0`, `silu(x) = x * tl.sigmoid(x)`, "
        f"`softplus(x) = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))`).\n"
        f"- **1D elementwise pattern** (contiguous tensors):\n"
        f"```python\n"
        f"import torch, triton\n"
        f"import triton.language as tl\n\n"
        f"@triton.jit\n"
        f"def _elem_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):\n"
        f"    pid = tl.program_id(0)\n"
        f"    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)\n"
        f"    mask = offs < n_elements\n"
        f"    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)\n"
        f"    tl.store(out_ptr + offs, x, mask=mask)\n\n"
        f"{task.signature}\n"
        f"    # Plain Python wrapper: allocate a fresh `out` (NEVER write into input tensors!)\n"
        f"    out = torch.empty_like(x_c)\n"
        f"    n_elements = x_c.numel()\n"
        f"    BLOCK_SIZE = 1024\n"
        f"    _elem_kernel[(triton.cdiv(n_elements, BLOCK_SIZE),)](x_c, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)\n"
        f"    return out\n"
        f"```\n"
        f"- **2D row-wise pattern** (norms, softmax, reductions, rowwise quant — note pointer MUST include `+ cols` when loading/storing a block):\n"
        f"```python\n"
        f"@triton.jit\n"
        f"def _row_kernel(x_ptr, out_ptr, stride_row, N, BLOCK_SIZE: tl.constexpr):\n"
        f"    row = tl.program_id(0)\n"
        f"    cols = tl.arange(0, BLOCK_SIZE)\n"
        f"    mask = cols < N\n"
        f"    x = tl.load(x_ptr + row * stride_row + cols, mask=mask, other=0.0).to(tl.float32)\n"
        f"    # reduce along axis=0 (mask out-of-bounds before max/sum if needed)\n"
        f"    tl.store(out_ptr + row * stride_row + cols, x, mask=mask)\n\n"
        f"# Wrapper: orig = x.shape; x2 = x.contiguous().view(-1, orig[-1]); M, N = x2.shape\n"
        f"# BLOCK_SIZE = triton.next_power_of_2(N); _row_kernel[(M,)](x2, y, x2.stride(0), N, BLOCK_SIZE=BLOCK_SIZE)\n"
        f"```\n\n"
        f"## Strict Rules\n"
        f"- Output ONLY a SINGLE concise ```python ... ``` code block (no prose before or after, "
        f"minimal comments) defining `{task.signature}`.\n"
        f"- `kernel_fn` MUST be a regular Python function (NOT `@triton.jit`) that calls a real "
        f"`@triton.jit` helper kernel via `_kernel[grid](...)` (or custom CUDA via "
        f"`torch.utils.cpp_extension.load_inline`) and returns output tensor(s) matching the exact "
        f"reference shape and dtype.\n"
        f"- Use only valid Triton 3.x APIs (`tl.program_id`, `tl.arange`, `tl.load(..., mask=..., other=0.0)`, "
        f"`tl.store(..., mask=...)`, `tl.sum`, `tl.max`, `tl.exp`, `tl.sigmoid`, `tl.rsqrt`, `tl.dot`, "
        f"`tl.where`, `tl.constexpr`, `triton.cdiv`, `triton.next_power_of_2`). Every `tl.arange(0, BLOCK)` "
        f"size must be a power-of-2 `tl.constexpr`.\n"
        f"- Handle arbitrary shapes, including non-power-of-2 and odd dimensions, using proper "
        f"bounds masking and contiguous inputs.\n"
        f"- Do NOT mutate any input tensors in-place.\n"
        f"- Do NOT use `torch.compile`, `torch._inductor`, `torch._dynamo`, caching/memoization "
        f"(`@lru_cache`, global output dicts/tensors), monkeypatching, or OS/file/network I/O.\n"
        f"{forbidden_section}"
        f"- Optimize memory coalescing, kernel fusion, and FP32 accumulation to beat PyTorch eager "
        f"and `torch.compile` on GPU.\n"
    )
