"""Documented v1 estimator constants."""

from __future__ import annotations

from typing import Dict

MIB = 1024 ** 2
GIB = 1024 ** 3

CONSTANTS: Dict[str, object] = {
    "ram_reserve_fraction": 0.15,
    "vram_reserve_fraction": 0.10,
    "weight_overhead": 1.04,
    "kv_overhead": 1.05,
    "minimum_cpu_workspace_bytes": 256 * MIB,
    "minimum_gpu_workspace_bytes": 128 * MIB,
    "cpu_workspace_fraction": 0.06,
    "gpu_workspace_fraction": 0.03,
    "cpu_batch_workspace_bytes": 2 * MIB,
    "gpu_batch_workspace_bytes": 1 * MIB,
    "cpu_efficiency": 0.15,
    "gpu_efficiency": 0.45,
    "full_gpu_minimum_ram_bytes": 512 * MIB,
    "speed_low_multiplier": 0.50,
    "speed_high_multiplier": 1.50,
}

KV_WIDTHS = {"f16": 2.0, "bf16": 2.0, "q8_0": 1.0, "q4_0": 0.5}
