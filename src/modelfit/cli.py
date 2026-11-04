"""Command-line interface for modelfit."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Iterable, List, Optional

from . import __version__
from .errors import ModelFitError, UpdateError, ValidationError
from .estimator import build_inputs, estimate
from .sizes import finite_float
from .table import load_table, packaged_table_path, update_table


def _bandwidth(value: str) -> float:
    match = re.fullmatch(r"\s*([0-9]+(?:\.[0-9]+)?)\s*(?:gib/s|gb/s|gib|gb)?\s*", value, re.I)
    if not match:
        raise argparse.ArgumentTypeError("bandwidth must be a positive number optionally followed by GiB/s")
    try:
        number = float(match.group(1))
    except ValueError:
        raise argparse.ArgumentTypeError("bandwidth must be finite") from None
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("bandwidth must be a positive finite number")
    return number


def _positive(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("must be a positive integer") from None
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def _estimate_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", required=True)
    parser.add_argument("--quant", default="auto")
    parser.add_argument("--table", type=Path, default=packaged_table_path())
    parser.add_argument("--ram", required=True)
    parser.add_argument("--vram", required=True)
    parser.add_argument("--cpu-cores")
    parser.add_argument("--cpu-threads", required=True)
    parser.add_argument("--cpu-model")
    parser.add_argument("--cpu-perf-index", default="1.0")
    parser.add_argument("--cpu-bandwidth", type=_bandwidth)
    parser.add_argument("--gpu-bandwidth", type=_bandwidth)
    parser.add_argument("--gpu-perf-index", default="1.0")
    parser.add_argument("--context", required=True)
    parser.add_argument("--kv-type", choices=("f16", "bf16", "q8_0", "q4_0"), default="f16")
    parser.add_argument("--batch", default="1")
    parser.add_argument("--mode", choices=("auto", "cpu", "gpu", "hybrid"), default="auto")
    parser.add_argument("--output", choices=("text", "json"), default="text")
    parser.add_argument("--require-fit", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="modelfit", description="Offline GGUF memory-fit and rough decode-speed estimator")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    estimate_parser = commands.add_parser("estimate", help="estimate placement and decode speed")
    _estimate_parser(estimate_parser)
    table = commands.add_parser("table", help="inspect or safely update a local model table")
    table_commands = table.add_subparsers(dest="table_command", required=True)
    listing = table_commands.add_parser("list", help="list table models and variants")
    listing.add_argument("--table", type=Path, default=packaged_table_path())
    listing.add_argument("--model")
    listing.add_argument("--output", choices=("text", "json"), default="text")
    validating = table_commands.add_parser("validate", help="validate a local table")
    validating.add_argument("path", type=Path)
    updating = table_commands.add_parser("update", help="verify and atomically replace a table")
    updating.add_argument("--source", required=True)
    updating.add_argument("--output", type=Path, required=True)
    updating.add_argument("--sha256")
    updating.add_argument("--allow-unpinned", action="store_true")
    updating.add_argument("--dry-run", action="store_true")
    return parser


def _format_bytes(value: int) -> str:
    units = ((1024 ** 4, "TiB"), (1024 ** 3, "GiB"), (1024 ** 2, "MiB"), (1024, "KiB"))
    for size, label in units:
        if value >= size:
            return f"{value / size:.2f} {label} ({value} bytes)"
    return f"{value} bytes"


def _text_result(result: dict[str, Any]) -> str:
    placement = result["placement"]
    memory = result["memory"]
    speed = result["speed"]
    lines = [
        f"Selected variant: {result['model_id']} / {result['quantization']}",
        f"Requested context: {result['requested_context_tokens']} tokens",
        f"Fit status: {result['fit_status']}",
        "Memory breakdown:",
        f"  weights: {_format_bytes(memory['weights_bytes'])}",
        f"  KV cache: {_format_bytes(memory['kv_cache_bytes'])} ({memory['kv_bytes_per_token']} bytes/token)",
        f"  CPU weights/KV/workspace/total: {_format_bytes(memory['cpu_weights_bytes'])} / {_format_bytes(memory['cpu_kv_bytes'])} / {_format_bytes(memory['cpu_workspace_bytes'])} / {_format_bytes(memory['cpu_total_bytes'])}",
        f"  GPU weights/KV/workspace/total: {_format_bytes(memory['gpu_weights_bytes'])} / {_format_bytes(memory['gpu_kv_bytes'])} / {_format_bytes(memory['gpu_workspace_bytes'])} / {_format_bytes(memory['gpu_total_bytes'])}",
        f"  RAM capacity/usable/headroom: {_format_bytes(memory['ram_capacity_bytes'])} / {_format_bytes(memory['usable_ram_bytes'])} / {_format_bytes(memory['ram_headroom_bytes'])}",
        f"  VRAM capacity/usable/headroom: {_format_bytes(memory['vram_capacity_bytes'])} / {_format_bytes(memory['usable_vram_bytes'])} / {_format_bytes(memory['vram_headroom_bytes'])}",
        f"Placement/offload: {placement['mode']}, {placement['gpu_offload_layers']}/{placement['total_layers']} layers ({placement['gpu_offload_fraction']:.3f}), KV in {placement['kv_location']}",
        f"Maximum context: exact {result['maximum_context']['exact_tokens']} tokens; recommended {result['maximum_context']['recommended_tokens']} tokens",
        f"Speed range: {speed['low']:.2f}-{speed['high']:.2f} decode tokens/s (estimate {speed['estimate']:.2f}; {speed['basis']})",
        f"Speed inputs: CPU {speed['cpu_bandwidth_gib_s']:.2f} GiB/s ({speed['cpu_bandwidth_source']}), GPU {speed['gpu_bandwidth_gib_s']:.2f} GiB/s ({speed['gpu_bandwidth_source']})",
        "Warnings:",
    ]
    lines.extend(f"  - {warning}" for warning in result["warnings"])
    lines.append("Assumptions:")
    lines.extend(f"  - {assumption}" for assumption in result["assumptions"])
    return "\n".join(lines)


def _run_estimate(args: argparse.Namespace) -> int:
    table = load_table(args.table)
    inputs = build_inputs(
        model=args.model, quant=args.quant, ram=args.ram, vram=args.vram,
        cpu_cores=args.cpu_cores, cpu_threads=args.cpu_threads, cpu_model=args.cpu_model,
        cpu_perf_index=args.cpu_perf_index, cpu_bandwidth=args.cpu_bandwidth,
        gpu_bandwidth=args.gpu_bandwidth, gpu_perf_index=args.gpu_perf_index,
        context=args.context, kv_type=args.kv_type, batch=args.batch, mode=args.mode,
    )
    result = estimate(table, inputs)
    print(json.dumps(result, indent=2, sort_keys=False) if args.output == "json" else _text_result(result))
    return 2 if args.require_fit and result["fit_status"] == "does_not_fit" else 0


def _run_list(args: argparse.Namespace) -> int:
    table = load_table(args.table)
    models = table["models"]
    if args.model:
        models = [model for model in models if model["id"] == args.model]
        if not models:
            raise ValidationError(f"model not found: {args.model}")
    if args.output == "json":
        rows = []
        for model in models:
            for variant in model["variants"]:
                rows.append({"model_id": model["id"], "quantization": variant["quantization"], "size_bytes": variant["size_bytes"], "max_context_tokens": variant["max_context_tokens"], "context_lengths": model["context_lengths"]})
        print(json.dumps(rows, indent=2))
    else:
        for model in models:
            for variant in model["variants"]:
                print(f"{model['id']}\t{variant['quantization']}\t{variant['size_bytes']} bytes\tcontexts={','.join(map(str, model['context_lengths']))}")
    return 0


def _run_validate(args: argparse.Namespace) -> int:
    table = load_table(args.path)
    print(f"valid: {args.path} ({len(table['models'])} models)")
    return 0


def _run_update(args: argparse.Namespace) -> int:
    result = update_table(args.source, args.output, sha256=args.sha256, allow_unpinned=args.allow_unpinned, dry_run=args.dry_run)
    prefix = "dry-run valid" if args.dry_run else "updated"
    print(f"{prefix}: sha256={result['sha256']} rows={result['rows']} output={result['output']}")
    if args.allow_unpinned and args.sha256 is None:
        print("warning: remote source was accepted without a supplied pin; computed hash was recorded", file=sys.stderr)
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    try:
        try:
            args = parser.parse_args(argv)
        except SystemExit as exc:
            # The specification reserves exit code 1 for invalid CLI input;
            # argparse uses 2 for parse failures by default.
            if exc.code == 0:
                raise
            return 1
        if args.command == "estimate":
            return _run_estimate(args)
        if args.table_command == "list":
            return _run_list(args)
        if args.table_command == "validate":
            return _run_validate(args)
        if args.table_command == "update":
            return _run_update(args)
        parser.error("a command is required")
    except UpdateError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3
    except ModelFitError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 4


if __name__ == "__main__":
    raise SystemExit(main())
