"""Deterministic memory placement and rough speed calculations."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from .constants import CONSTANTS, GIB, KV_WIDTHS
from .errors import ValidationError
from .sizes import MAX_COUNT, MAX_CONTEXT, finite_float, nonnegative_int, parse_size, positive_int


def ceil_mul(value: float, factor: float) -> int:
    return int(math.ceil(value * factor))


def floor_mul(value: int, factor: float) -> int:
    return int(math.floor(value * factor))


@dataclass
class EstimateInput:
    model: str
    ram: int
    vram: int
    cpu_threads: int
    context: int
    quant: str = "auto"
    cpu_cores: Optional[int] = None
    cpu_model: Optional[str] = None
    cpu_perf_index: float = 1.0
    cpu_bandwidth: Optional[float] = None
    gpu_bandwidth: Optional[float] = None
    gpu_perf_index: float = 1.0
    kv_type: str = "f16"
    batch: int = 1
    mode: str = "auto"


def _workspace(device: str, weights: int, batch: int) -> int:
    if device == "cpu":
        return max(int(CONSTANTS["minimum_cpu_workspace_bytes"]), ceil_mul(weights, float(CONSTANTS["cpu_workspace_fraction"]))) + batch * int(CONSTANTS["cpu_batch_workspace_bytes"])
    return max(int(CONSTANTS["minimum_gpu_workspace_bytes"]), ceil_mul(weights, float(CONSTANTS["gpu_workspace_fraction"]))) + batch * int(CONSTANTS["gpu_batch_workspace_bytes"])


def _kv_per_token(model: Dict[str, Any], kv_type: str) -> int:
    if "kv_cache_bytes_per_token" in model:
        return int(model["kv_cache_bytes_per_token"])
    width = KV_WIDTHS[kv_type]
    return int(math.ceil(2 * model["layers"] * model["kv_heads"] * model["head_dim"] * width * float(CONSTANTS["kv_overhead"])))


def _memory_for(model: Dict[str, Any], variant: Dict[str, Any], context: int, ram: int, vram: int, batch: int, kv_type: str, offload_layers: int, kv_location: str) -> Dict[str, Any]:
    weights = ceil_mul(variant["size_bytes"], float(CONSTANTS["weight_overhead"]))
    kv = _kv_per_token(model, kv_type) * context
    gpu_weights = ceil_mul(weights * offload_layers, 1.0 / model["layers"]) if offload_layers else 0
    cpu_weights = weights - gpu_weights
    cpu_ws = _workspace("cpu", cpu_weights, batch) if cpu_weights else 0
    gpu_ws = _workspace("gpu", gpu_weights, batch) if gpu_weights else 0
    cpu_kv = kv if kv_location == "ram" else 0
    gpu_kv = kv if kv_location == "vram" else 0
    ram_total = cpu_weights + cpu_kv + cpu_ws
    gpu_total = gpu_weights + gpu_kv + gpu_ws
    usable_ram = floor_mul(ram, 1.0 - float(CONSTANTS["ram_reserve_fraction"]))
    usable_vram = floor_mul(vram, 1.0 - float(CONSTANTS["vram_reserve_fraction"]))
    return {
        "weights_bytes": weights,
        "kv_cache_bytes": kv,
        "kv_bytes_per_token": _kv_per_token(model, kv_type),
        "cpu_weights_bytes": cpu_weights,
        "gpu_weights_bytes": gpu_weights,
        "cpu_kv_bytes": cpu_kv,
        "gpu_kv_bytes": gpu_kv,
        "cpu_workspace_bytes": cpu_ws,
        "gpu_workspace_bytes": gpu_ws,
        "cpu_total_bytes": ram_total,
        "gpu_total_bytes": gpu_total,
        "ram_total_bytes": ram_total,
        "ram_capacity_bytes": ram,
        "vram_capacity_bytes": vram,
        "usable_ram_bytes": usable_ram,
        "usable_vram_bytes": usable_vram,
        "ram_headroom_bytes": usable_ram - ram_total,
        "vram_headroom_bytes": usable_vram - gpu_total,
    }


def _candidate(model: Dict[str, Any], variant: Dict[str, Any], inputs: EstimateInput, offload_layers: int, kv_location: str, mode: str) -> Dict[str, Any]:
    memory = _memory_for(model, variant, inputs.context, inputs.ram, inputs.vram, inputs.batch, inputs.kv_type, offload_layers, kv_location)
    cpu_ok = memory["ram_total_bytes"] <= memory["usable_ram_bytes"]
    gpu_ok = memory["gpu_total_bytes"] <= memory["usable_vram_bytes"]
    if mode == "cpu":
        fits = cpu_ok and offload_layers == 0
        status = "fits_cpu" if fits else "does_not_fit"
    elif mode == "gpu":
        fits = gpu_ok and inputs.ram >= int(CONSTANTS["full_gpu_minimum_ram_bytes"]) and offload_layers == model["layers"]
        status = "fits_gpu" if fits else "does_not_fit"
    elif mode == "hybrid":
        fits = cpu_ok and gpu_ok and 0 < offload_layers < model["layers"]
        status = "fits_hybrid" if fits else "does_not_fit"
    else:
        fits = False
        status = "does_not_fit"
    return {"fits": fits, "fit_status": status, "memory": memory, "offload_layers": offload_layers, "kv_location": kv_location, "mode": mode}


def _find_placement(model: Dict[str, Any], variant: Dict[str, Any], inputs: EstimateInput) -> Dict[str, Any]:
    layers = model["layers"]
    full_gpu = _candidate(model, variant, inputs, layers, "vram", "gpu")
    cpu = _candidate(model, variant, inputs, 0, "ram", "cpu")
    hybrid: Optional[Dict[str, Any]] = None
    if inputs.vram > 0:
        for offload in range(layers - 1, 0, -1):
            trial = _candidate(model, variant, inputs, offload, "ram", "hybrid")
            if trial["fits"]:
                hybrid = trial
                break
    if inputs.mode == "gpu":
        return full_gpu
    if inputs.mode == "cpu":
        return cpu
    if inputs.mode == "hybrid":
        return hybrid or _candidate(model, variant, inputs, max(1, layers - 1), "ram", "hybrid")
    if full_gpu["fits"]:
        return full_gpu
    if hybrid:
        return hybrid
    return cpu


def _placement_fits_at_context(model: Dict[str, Any], variant: Dict[str, Any], inputs: EstimateInput, placement: Dict[str, Any], context: int) -> bool:
    trial_inputs = EstimateInput(**{**inputs.__dict__, "context": context})
    candidate = _candidate(model, variant, trial_inputs, placement["offload_layers"], placement["kv_location"], placement["mode"])
    return bool(candidate["fits"])


def _maximum_context(model: Dict[str, Any], variant: Dict[str, Any], inputs: EstimateInput, placement: Dict[str, Any]) -> Tuple[int, int]:
    upper = min(variant["max_context_tokens"], MAX_CONTEXT)
    if not _placement_fits_at_context(model, variant, inputs, placement, 1):
        return 0, 0
    low, high = 1, upper
    while low < high:
        mid = (low + high + 1) // 2
        if _placement_fits_at_context(model, variant, inputs, placement, mid):
            low = mid
        else:
            high = mid - 1
    return low, (low // 256) * 256


def _speed(inputs: EstimateInput, placement: Dict[str, Any], memory: Dict[str, Any]) -> Dict[str, Any]:
    cpu_bw = inputs.cpu_bandwidth if inputs.cpu_bandwidth is not None else min(80.0, 12.0 * math.sqrt(inputs.cpu_threads)) * inputs.cpu_perf_index
    gpu_default = 250.0 if inputs.vram >= 8 * 1024 ** 3 else 150.0
    gpu_bw = inputs.gpu_bandwidth if inputs.gpu_bandwidth is not None else gpu_default * inputs.gpu_perf_index
    cpu_denominator = memory["cpu_weights_bytes"] + memory["cpu_kv_bytes"]
    gpu_denominator = memory["gpu_weights_bytes"] + memory["gpu_kv_bytes"]
    stages = []
    if cpu_denominator:
        stages.append(float(CONSTANTS["cpu_efficiency"]) * cpu_bw * GIB / cpu_denominator)
    if gpu_denominator:
        stages.append(float(CONSTANTS["gpu_efficiency"]) * gpu_bw * GIB / gpu_denominator)
    if not stages:
        estimate = 0.0
    elif len(stages) == 1:
        estimate = stages[0]
    else:
        estimate = 1.0 / sum(1.0 / stage for stage in stages)
    estimate = max(0.0, estimate)
    low = math.floor(estimate * float(CONSTANTS["speed_low_multiplier"] ) * 100) / 100
    high = math.ceil(estimate * float(CONSTANTS["speed_high_multiplier"]) * 100) / 100
    return {
        "unit": "decode_tokens_per_second",
        "estimate": round(estimate, 2),
        "low": round(low, 2),
        "high": round(high, 2),
        "basis": "bandwidth_bound_heuristic",
        "cpu_bandwidth_gib_s": cpu_bw,
        "gpu_bandwidth_gib_s": gpu_bw,
        "cpu_bandwidth_source": "user" if inputs.cpu_bandwidth is not None else "derived",
        "gpu_bandwidth_source": "user" if inputs.gpu_bandwidth is not None else "default_by_vram_capacity",
        "efficiency": {"cpu": CONSTANTS["cpu_efficiency"], "gpu": CONSTANTS["gpu_efficiency"]},
    }


def _variant_fits(model: Dict[str, Any], variant: Dict[str, Any], inputs: EstimateInput) -> bool:
    if inputs.context > variant["max_context_tokens"]:
        return False
    placement = _find_placement(model, variant, inputs)
    return bool(placement["fits"])


def _select_variant(model: Dict[str, Any], inputs: EstimateInput) -> Dict[str, Any]:
    variants = list(model["variants"])
    if inputs.quant != "auto":
        for variant in variants:
            if variant["quantization"] == inputs.quant:
                if inputs.context > variant["max_context_tokens"]:
                    raise ValidationError(f"context {inputs.context} exceeds {inputs.quant} max_context_tokens {variant['max_context_tokens']}")
                return variant
        raise ValidationError(f"model {inputs.model!r} has no quantization {inputs.quant!r}")
    compatible = [v for v in variants if inputs.context <= v["max_context_tokens"]]
    if not compatible:
        max_context = max(v["max_context_tokens"] for v in variants)
        raise ValidationError(f"context {inputs.context} exceeds every variant's maximum context ({max_context})")
    for variant in sorted(compatible, key=lambda v: v["quality_rank"], reverse=True):
        if _variant_fits(model, variant, inputs):
            return variant
    return min(compatible, key=lambda v: v["size_bytes"])


def estimate(table: Dict[str, Any], inputs: EstimateInput) -> Dict[str, Any]:
    """Estimate one model variant and return JSON-serializable details."""
    model = next((m for m in table["models"] if m["id"] == inputs.model), None)
    if model is None:
        raise ValidationError(f"model not found: {inputs.model}")
    variant = _select_variant(model, inputs)
    placement = _find_placement(model, variant, inputs)
    memory = placement["memory"]
    maximum_exact, maximum_display = _maximum_context(model, variant, inputs, placement)
    warnings = [
        "This is a bandwidth-bound heuristic, not a hardware-specific benchmark.",
        "Actual results vary with GPU architecture, backend, kernels, prompt length, batch size, thermal limits, and concurrent processes.",
    ]
    if inputs.context not in model["context_lengths"]:
        warnings.append("Requested context is not an advertised table context length; the estimate is interpolated.")
    if inputs.gpu_bandwidth is None:
        warnings.append("GPU bandwidth is a generic default selected from VRAM capacity; VRAM capacity is not a GPU performance specification.")
    if inputs.cpu_bandwidth is not None or inputs.cpu_perf_index != 1.0 or inputs.gpu_perf_index != 1.0:
        warnings.append("User-supplied bandwidth/performance indices are calibration inputs, not discovered hardware telemetry.")
    if placement["mode"] == "gpu" and inputs.ram < int(CONSTANTS["full_gpu_minimum_ram_bytes"]):
        warnings.append("Full GPU placement requires at least 512 MiB RAM for host/runtime bookkeeping.")
    assumptions = [
        "GGUF file size is multiplied by the documented weight overhead; no parameter-count estimate is used.",
        f"KV cache uses {inputs.kv_type} and {memory['kv_bytes_per_token']} bytes per token, including KV overhead.",
        "Reserves are applied to total RAM and VRAM before placement checks.",
    ]
    fit_status = placement["fit_status"]
    result = {
        "schema_version": 1,
        "model_id": model["id"],
        "quantization": variant["quantization"],
        "requested_context_tokens": inputs.context,
        "fit_status": fit_status,
        "table": {"table_id": table["table_id"], "updated_at": table["updated_at"], "source_sha256": table.get("source", {}).get("sha256")},
        "placement": {
            "mode": placement["mode"],
            "gpu_offload_layers": placement["offload_layers"],
            "total_layers": model["layers"],
            "gpu_offload_fraction": placement["offload_layers"] / model["layers"],
            "kv_location": placement["kv_location"],
        },
        "memory": memory,
        "speed": _speed(inputs, placement, memory),
        "maximum_context": {"exact_tokens": maximum_exact, "recommended_tokens": maximum_display},
        "assumptions": assumptions,
        "warnings": warnings,
        "raw_inputs": {
            "model": inputs.model, "quant": inputs.quant, "ram_bytes": inputs.ram, "vram_bytes": inputs.vram,
            "cpu_threads": inputs.cpu_threads, "cpu_cores": inputs.cpu_cores, "cpu_model": inputs.cpu_model,
            "context_tokens": inputs.context, "cpu_perf_index": inputs.cpu_perf_index, "cpu_bandwidth_gib_s": inputs.cpu_bandwidth,
            "gpu_bandwidth_gib_s": inputs.gpu_bandwidth, "gpu_perf_index": inputs.gpu_perf_index,
            "kv_type": inputs.kv_type, "batch": inputs.batch, "mode": inputs.mode,
        },
        "constants": CONSTANTS,
    }
    if placement["mode"] == "gpu" and not placement["fits"]:
        result["fit_status"] = "does_not_fit"
    return result


def build_inputs(**kwargs: Any) -> EstimateInput:
    """Parse CLI-like values into the typed estimator input."""
    ram = parse_size(kwargs["ram"])
    vram = parse_size(kwargs["vram"], allow_zero=True)
    threads = positive_int(kwargs["cpu_threads"], "cpu-threads")
    context = positive_int(kwargs["context"], "context", maximum=MAX_CONTEXT)
    cores = None if kwargs.get("cpu_cores") is None else positive_int(kwargs["cpu_cores"], "cpu-cores")
    if cores is not None and cores > threads:
        raise ValidationError("cpu-cores cannot exceed cpu-threads")
    cpu_perf = finite_float(kwargs.get("cpu_perf_index", 1.0), "cpu-perf-index", low=0.5, high=2.0)
    gpu_perf = finite_float(kwargs.get("gpu_perf_index", 1.0), "gpu-perf-index", low=0.5, high=2.0)
    cpu_bw = None if kwargs.get("cpu_bandwidth") is None else finite_float(kwargs["cpu_bandwidth"], "cpu-bandwidth", low=0.000001)
    gpu_bw = None if kwargs.get("gpu_bandwidth") is None else finite_float(kwargs["gpu_bandwidth"], "gpu-bandwidth", low=0.000001)
    kv_type = kwargs.get("kv_type", "f16")
    if kv_type not in KV_WIDTHS:
        raise ValidationError("kv-type must be one of f16, bf16, q8_0, q4_0")
    batch = positive_int(kwargs.get("batch", 1), "batch")
    mode = kwargs.get("mode", "auto")
    if mode not in ("auto", "cpu", "gpu", "hybrid"):
        raise ValidationError("mode must be auto, cpu, gpu, or hybrid")
    return EstimateInput(
        model=kwargs["model"], quant=kwargs.get("quant", "auto"), ram=ram, vram=vram,
        cpu_threads=threads, cpu_cores=cores, cpu_model=kwargs.get("cpu_model"), context=context,
        cpu_perf_index=cpu_perf, cpu_bandwidth=cpu_bw, gpu_bandwidth=gpu_bw, gpu_perf_index=gpu_perf,
        kv_type=kv_type, batch=batch, mode=mode,
    )
