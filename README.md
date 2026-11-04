# modelfit

**Status: early development (0.1.0).**

`modelfit` is an offline-first Python command-line tool for estimating whether a
GGUF model variant fits in a given RAM/VRAM configuration. It explains the
memory calculation, chooses CPU, GPU, or layer-aligned hybrid placement, and
reports a broad decode-speed estimate.

The estimate is deliberately not a benchmark. `modelfit` does not run an
inference backend, inspect a GGUF file, download a model, or claim
hardware-specific accuracy. See [`docs/SPEC.md`](docs/SPEC.md) for the
normative behavior and formulas.

## Install

Requirements:

* Python 3.9 or newer
* No runtime dependencies

From a checkout, installation can be performed without contacting a package
index:

```console
$ python3 -m venv .venv
$ . .venv/bin/activate
$ python -m pip install --no-index --no-deps --no-build-isolation .
$ modelfit --help
```

`--no-build-isolation` and `--no-index` make the offline installation explicit.
The project includes a small standard-library-only build backend, so no build
dependency needs to be downloaded. To install a locally built wheel instead:

```console
$ python -m pip install --no-index --no-deps modelfit-0.1.0-py3-none-any.whl
```

## Quick start

The source tree stores the packaged table at `src/modelfit/data/models.json`;
an installation bundles that same table with the package. It contains small
synthetic fixture entries (`tiny-1b`, `mid-7b`, and `large-70b`) for development
and examples; it is not a current model catalog.

List the available local entries:

```console
$ modelfit table list
tiny-1b	Q4_K_M	1100000000 bytes	contexts=2048,4096,8192,32768
tiny-1b	Q8_0	2000000000 bytes	contexts=2048,4096,8192,32768
mid-7b	Q4_K_M	4800000000 bytes	contexts=4096,8192,16384,32768
mid-7b	Q8_0	8600000000 bytes	contexts=4096,8192,16384,32768
large-70b	Q4_K_M	40000000000 bytes	contexts=2048,4096,8192
```

Estimate a hybrid deployment using explicit hardware inputs:

```console
$ modelfit estimate \
    --model mid-7b --quant Q4_K_M \
    --ram 16GiB --vram 4GiB \
    --cpu-cores 8 --cpu-threads 16 --context 8192
```

Sizes accept decimal units (`GB`) and binary units (`GiB`); binary units are
recommended for RAM and VRAM. Use `--vram 0 --mode cpu` for a CPU-only estimate.
Use `--quant auto` to select the highest-ranked variant that fits, and
`--require-fit` to return exit code 2 when the requested configuration does not
fit.

## Using a model table

The estimator reads metadata from a local UTF-8 JSON table. A table entry
records the actual GGUF file size, not an inferred parameter-count size:

```json
{
  "schema_version": 1,
  "table_id": "my-local-catalog",
  "updated_at": "2026-01-01T00:00:00Z",
  "models": [
    {
      "id": "my-7b-instruct",
      "family": "my-family",
      "parameters_b": 7.0,
      "architecture": "llama",
      "native_context_tokens": 32768,
      "context_lengths": [4096, 8192, 16384, 32768],
      "layers": 32,
      "kv_heads": 8,
      "head_dim": 128,
      "variants": [
        {
          "quantization": "Q4_K_M",
          "size_bytes": 4800000000,
          "max_context_tokens": 32768,
          "quality_rank": 80,
          "filename": "my-7b-instruct.Q4_K_M.gguf"
        }
      ]
    }
  ]
}
```

Validate and use the table without network access:

```console
$ modelfit table validate data/models.json
valid: data/models.json (1 models)
$ modelfit table list --table data/models.json --model my-7b-instruct
$ modelfit estimate --table data/models.json \
    --model my-7b-instruct --quant Q4_K_M \
    --ram 32GiB --vram 12GiB --cpu-threads 16 --context 8192
```

`table update` is the only command that may access a remote URL, and it must be
requested explicitly. Pinned updates can be checked before writing:

```console
$ modelfit table update \
    --source https://example.invalid/models.json \
    --sha256 SHA256_HEX --output data/models.json --dry-run
```

## Output examples

Text output is ordered to make the decision easy to scan. This is an abridged
representative run against `tests/fixtures/models.json`:

```text
Selected variant: mid-7b / Q4_K_M
Requested context: 8192 tokens
Fit status: fits_hybrid
Memory breakdown:
  weights: 4.65 GiB (4992000000 bytes)
  KV cache: 1.05 GiB (1127432192 bytes) (137626 bytes/token)
  CPU weights/KV/workspace/total: 1.31 GiB (1404000000 bytes) / 1.05 GiB (1127432192 bytes) / 258.00 MiB (270532608 bytes) / 2.61 GiB (2801964800 bytes)
  GPU weights/KV/workspace/total: 3.34 GiB (3588000000 bytes) / 0 bytes / 129.00 MiB (135266304 bytes) / 3.47 GiB (3723266304 bytes)
  RAM capacity/usable/headroom: 16.00 GiB (17179869184 bytes) / 13.60 GiB (14602888806 bytes) / 10.99 GiB (11800924006 bytes)
  VRAM capacity/usable/headroom: 4.00 GiB (4294967296 bytes) / 3.60 GiB (3865470566 bytes) / 135.62 MiB (142204262 bytes)
Placement/offload: hybrid, 23/32 layers (0.719), KV in ram
Maximum context: exact 32768 tokens; recommended 32768 tokens
Speed range: 1.32-3.98 decode tokens/s (estimate 2.65; bandwidth_bound_heuristic)
Warnings:
  - This is a bandwidth-bound heuristic, not a hardware-specific benchmark.
  - Actual results vary with GPU architecture, backend, kernels, prompt length, batch size, thermal limits, and concurrent processes.
  - GPU bandwidth is a generic default selected from VRAM capacity; VRAM capacity is not a GPU performance specification.
Assumptions:
  - GGUF file size is multiplied by the documented weight overhead; no parameter-count estimate is used.
  - KV cache uses f16 and 137626 bytes per token, including KV overhead.
  - Reserves are applied to total RAM and VRAM before placement checks.
```

With `--output json`, the result is machine-readable and includes raw inputs,
resolved constants, memory totals, placement, assumptions, and warnings. The
following is an abbreviated valid JSON example; the actual command includes
additional memory and provenance fields:

```json
{
  "schema_version": 1,
  "model_id": "mid-7b",
  "quantization": "Q4_K_M",
  "requested_context_tokens": 8192,
  "fit_status": "fits_hybrid",
  "placement": {
    "mode": "hybrid",
    "gpu_offload_layers": 23,
    "total_layers": 32,
    "gpu_offload_fraction": 0.71875,
    "kv_location": "ram"
  },
  "memory": {
    "weights_bytes": 4992000000,
    "kv_cache_bytes": 1127432192,
    "ram_total_bytes": 2801964800,
    "gpu_total_bytes": 3723266304
  },
  "speed": {
    "unit": "decode_tokens_per_second",
    "estimate": 2.65,
    "low": 1.32,
    "high": 3.98,
    "basis": "bandwidth_bound_heuristic"
  },
  "warnings": [
    "This is a bandwidth-bound heuristic, not a hardware-specific benchmark."
  ]
}
```

## What the estimate means

The calculation uses the table's GGUF file size plus documented weight
overhead, a model-shape-based KV-cache estimate, conservative RAM/VRAM
reserves, and workspace allowances. In `auto` mode it tries full GPU, then
layer-aligned hybrid placement, then CPU-only placement. The result reports the
intermediate byte totals and headroom so the decision can be inspected.

The decode-speed number is an order-of-magnitude bandwidth heuristic. It is not
a promise and should not be used as a benchmark or capacity guarantee. In
particular:

* GPU bandwidth defaults are chosen only from VRAM capacity; VRAM capacity does
  not identify GPU architecture or performance.
* CPU and GPU bandwidth, performance indices, efficiency factors, and reserves
  are simplified inputs and assumptions. User-supplied values are calibration
  inputs, not discovered telemetry.
* Results do not model a particular inference backend, kernel implementation,
  scheduler, operating-system usage, thermal throttling, or concurrent
  processes. The conservative reserves cannot know the memory currently free.
* Decode speed excludes prompt ingestion, tokenization, sampling, disk speed,
  and first-token latency. Actual speed also varies with prompt length and
  batch size.
* The KV formula assumes the table's layer and KV-head metadata describes the
  architecture. A table can provide an explicit per-token override when it
  does not.
* A mathematical `fits_*` result means the documented model fits the supplied
  inputs; it does not prove that a particular runtime will load every file.

Treat table provenance and file sizes as user responsibilities. Check the
table's `updated_at` and source hash where provided, and validate any table
before using it.

## Offline and privacy behavior

Normal `estimate`, `table list`, and `table validate` commands operate on the
packaged table or an explicitly supplied local path. They do not open sockets,
resolve DNS, read environment credentials, send telemetry, or download GGUF
models. There is no cloud service involved, and hardware labels are not sent
anywhere.

Network access is limited to an explicit `table update --source HTTPS_URL`
request. A local source path can also be used for an update. Updates validate a
complete candidate table and support SHA-256 pinning, dry runs, and atomic
replacement; they never happen implicitly during estimation.

## Development

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for the local test workflow and
contribution guidance. The specification is maintained in
[`docs/SPEC.md`](docs/SPEC.md).

## License

MIT; see [`LICENSE`](LICENSE).
