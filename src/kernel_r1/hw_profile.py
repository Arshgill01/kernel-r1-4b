"""GPU hardware auto-profiler matching contract/phase0_contract.json."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal, Optional

from kernel_r1.schema import GRPOConfig, HardwareProfile

SkuName = Literal["H100", "G4", "A100", "L4", "T4", "CPU"]

# Canonical defaults mirroring contract/phase0_contract.json.
_DEFAULT_HW_PROFILES: dict[str, dict[str, Any]] = {
    "H100": {
        "min_vram_gib": 75.0,
        "default_vram_gib": 80.0,
        "base_model": "Qwen/Qwen3-4B-Instruct-2507",
        "load_in_4bit": False,
        "group_size": 8,
        "max_new_tokens": 1536,
        "grad_accum": 2,
        "lora_r": 32,
        "lora_alpha": 64,
        "bf16": True,
    },
    "G4": {
        "min_vram_gib": 85.0,
        "default_vram_gib": 96.0,
        "base_model": "Qwen/Qwen3-4B-Instruct-2507",
        "load_in_4bit": False,
        "group_size": 8,
        "max_new_tokens": 1536,
        "grad_accum": 2,
        "lora_r": 32,
        "lora_alpha": 64,
        "bf16": True,
    },
    "A100": {
        "min_vram_gib": 36.0,
        "default_vram_gib": 40.0,
        "base_model": "Qwen/Qwen3-4B-Instruct-2507",
        "load_in_4bit": False,
        "group_size": 4,
        "max_new_tokens": 1024,
        "grad_accum": 4,
        "lora_r": 32,
        "lora_alpha": 64,
        "bf16": True,
    },
    "L4": {
        "min_vram_gib": 20.0,
        "default_vram_gib": 24.0,
        "base_model": "Qwen/Qwen3-4B-Instruct-2507",
        "load_in_4bit": True,
        "group_size": 4,
        "max_new_tokens": 896,
        "grad_accum": 4,
        "lora_r": 16,
        "lora_alpha": 32,
        "bf16": True,
    },
    "T4": {
        "min_vram_gib": 12.0,
        "default_vram_gib": 16.0,
        "base_model": "Qwen/Qwen2.5-Coder-3B-Instruct",
        "load_in_4bit": True,
        "group_size": 2,
        "max_new_tokens": 768,
        "grad_accum": 4,
        "lora_r": 16,
        "lora_alpha": 32,
        "bf16": False,
    },
    "CPU": {
        "min_vram_gib": 0.0,
        "default_vram_gib": 0.0,
        "base_model": "Qwen/Qwen2.5-Coder-3B-Instruct",
        "load_in_4bit": False,
        "group_size": 2,
        "max_new_tokens": 256,
        "grad_accum": 1,
        "lora_r": 8,
        "lora_alpha": 16,
        "bf16": False,
    },
}


def _load_contract_profiles() -> dict[str, dict[str, Any]]:
    """Load hw_profiles from contract/phase0_contract.json merged onto defaults."""
    profiles = {k: dict(v) for k, v in _DEFAULT_HW_PROFILES.items()}
    contract_path = Path(__file__).resolve().parents[2] / "contract" / "phase0_contract.json"
    if contract_path.is_file():
        try:
            data = json.loads(contract_path.read_text(encoding="utf-8"))
            raw_profiles = data.get("hw_profiles", {})
            for sku, spec in raw_profiles.items():
                if sku in profiles and isinstance(spec, dict):
                    profiles[sku].update(spec)
                    # Keep lora_alpha proportional (2 * lora_r) unless explicitly specified.
                    if "lora_alpha" not in spec and "lora_r" in spec:
                        profiles[sku]["lora_alpha"] = int(spec["lora_r"]) * 2
        except (OSError, json.JSONDecodeError, ValueError):
            pass
    return profiles


def _infer_sku_from_name(gpu_name: str) -> Optional[SkuName]:
    """Match a GPU device name string to a known contract SKU."""
    name = gpu_name.strip().lower()
    if not name:
        return None
    if name == "cpu" or "cpu" in re.split(r"[\s\-_/]+", name):
        return "CPU"
    if "h100" in name or "h200" in name:
        return "H100"
    if (
        "rtx pro 6000" in name
        or "pro 6000" in name
        or "blackwell" in name
        or re.search(r"\bg4\b", name) is not None
    ):
        return "G4"
    if "a100" in name:
        return "A100"
    if re.search(r"\bl4\b", name) is not None or "l40" in name:
        return "L4"
    if re.search(r"\bt4\b", name) is not None:
        return "T4"
    return None


def _infer_sku_from_vram(vram_gib: float, profiles: dict[str, dict[str, Any]]) -> SkuName:
    """Classify an unknown GPU device purely by VRAM tier."""
    if vram_gib >= float(profiles["G4"]["min_vram_gib"]):
        return "G4"
    if vram_gib >= float(profiles["H100"]["min_vram_gib"]):
        return "H100"
    if vram_gib >= float(profiles["A100"]["min_vram_gib"]):
        return "A100"
    if vram_gib >= float(profiles["L4"]["min_vram_gib"]):
        return "L4"
    if vram_gib >= float(profiles["T4"]["min_vram_gib"]):
        return "T4"
    return "CPU"


def _probe_cuda_device() -> tuple[Optional[str], Optional[float]]:
    """Query active CUDA device name and total VRAM (GiB) if torch+CUDA are available."""
    try:
        import torch

        if torch.cuda.is_available():
            name = str(torch.cuda.get_device_name(0))
            props = torch.cuda.get_device_properties(0)
            vram = round(float(props.total_memory) / float(1024**3), 2)
            return name, vram
    except Exception:
        pass
    return None, None


def detect_hw_profile(
    gpu_name: Optional[str] = None,
    vram_gib: Optional[float] = None,
) -> HardwareProfile:
    """Detect GPU hardware profile and map to GRPO hyperparameters.

    When both ``gpu_name`` and ``vram_gib`` are omitted, probes ``torch.cuda``
    for device 0 and falls back to a safe ``CPU`` profile when CUDA is absent.
    """
    profiles = _load_contract_profiles()

    if gpu_name is None and vram_gib is None:
        gpu_name, vram_gib = _probe_cuda_device()
        if gpu_name is None:
            spec = profiles["CPU"]
            return HardwareProfile(
                sku="CPU",
                gpu_name="CPU",
                vram_gib=0.0,
                base_model=str(spec["base_model"]),
                load_in_4bit=bool(spec["load_in_4bit"]),
                group_size=int(spec["group_size"]),
                max_new_tokens=int(spec["max_new_tokens"]),
                grad_accum=int(spec["grad_accum"]),
                lora_r=int(spec["lora_r"]),
                lora_alpha=int(spec["lora_alpha"]),
                bf16=bool(spec["bf16"]),
            )

    sku: Optional[SkuName] = _infer_sku_from_name(gpu_name) if gpu_name is not None else None
    if sku is None:
        resolved_vram = float(vram_gib) if vram_gib is not None else 0.0
        sku = _infer_sku_from_vram(resolved_vram, profiles)

    spec = profiles[sku]

    if vram_gib is None:
        if sku == "A100" and gpu_name is not None and "80" in gpu_name:
            resolved_vram = 80.0
        else:
            resolved_vram = float(spec["default_vram_gib"])
    else:
        resolved_vram = float(vram_gib)

    resolved_name = gpu_name if gpu_name is not None else sku

    return HardwareProfile(
        sku=sku,
        gpu_name=resolved_name,
        vram_gib=resolved_vram,
        base_model=str(spec["base_model"]),
        load_in_4bit=bool(spec["load_in_4bit"]),
        group_size=int(spec["group_size"]),
        max_new_tokens=int(spec["max_new_tokens"]),
        grad_accum=int(spec["grad_accum"]),
        lora_r=int(spec["lora_r"]),
        lora_alpha=int(spec["lora_alpha"]),
        bf16=bool(spec["bf16"]),
    )


def apply_hw_profile_to_config(
    config: GRPOConfig,
    profile: HardwareProfile,
    *,
    override_base_model: bool = True,
) -> GRPOConfig:
    """Return a copy of ``GRPOConfig`` populated with ``HardwareProfile`` settings."""
    updates: dict[str, Any] = {
        "load_in_4bit": profile.load_in_4bit,
        "group_size": profile.group_size,
        "max_new_tokens": profile.max_new_tokens,
        "grad_accum": profile.grad_accum,
        "lora_r": profile.lora_r,
        "lora_alpha": profile.lora_alpha,
    }
    if override_base_model:
        updates["base_model"] = profile.base_model
    return config.model_copy(update=updates)
