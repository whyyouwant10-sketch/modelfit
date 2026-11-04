# `modelfit` specification

Status: draft v1

`modelfit` is an offline-first Python command-line tool that answers:

> Given a GGUF model variant, requested context, RAM, VRAM, and CPU details,
> will it fit, where will its memory go, and what rough decode speed should I
> expect?

The answer is deliberately an estimate. The tool must show the inputs,
intermediate memory totals, placement decision, and assumptions instead of
presenting a benchmark-like number without explanation.

## 1. Scope and terminology

* A **model** is a logical model family/variant, identified by a stable `id`.
* A **GGUF variant** is one quantization of that model, such as `Q4_K_M`.
  `size_bytes` is the actual GGUF file size, not a parameter-count estimate.
* **Context** is the maximum number of prompt plus generated tokens whose KV
  cache is retained.
* **RAM** and **VRAM** are total installed capacities supplied by the user.
  The estimator applies conservative reserves because free memory is not
  reliably knowable from these values alone.
* **Decode speed** means generated-token throughput after prompt ingestion.
  Prompt ingestion, disk speed, tokenization, sampling, and first-token
  latency are out of scope for v1.

The first implementation must not download models, inspect GGUF files, invoke
an inference runtime, or claim hardware-specific benchmark accuracy. It only
reads a local metadata table and applies the documented heuristics.

## 2. Command-line interface

The installed executable is `modelfit`. All commands are offline unless the
explicit `table update` command is used.

### 2.1 Estimate

```text
modelfit estimate \
  --model llama-3.1-8b-instruct --quant Q4_K_M \
  --table data/models.json \
  --ram 16GiB --vram 8GiB \
  --cpu-cores 8 --cpu-threads 16 \
  --context 8192
```

Required options:

* `--model ID`
* `--ram SIZE`, where `SIZE` accepts an integer or decimal followed by `B`,
  `KB`, `MB`, `GB`, `TB`, `KiB`, `MiB`, `GiB`, or `TiB`. Binary units are
  recommended for hardware capacities.
* `--vram SIZE`; use `0` for CPU-only hardware.
* `--cpu-threads N`, a positive integer. This is the number of threads the
  inference process may use.
* `--context N`, a positive integer token count.

Optional options:

* `--quant NAME`; default `auto`. `auto` evaluates variants in descending
  `quality_rank` and selects the highest-ranked variant that fits. If none
  fits, it selects the smallest variant so the failure is still explained.
* `--table PATH`; default is the packaged table at `data/models.json`.
* `--cpu-cores N`, for reporting and validation (`N <= --cpu-threads`). If
  omitted, the thread count is used as the core count for the estimate.
* `--cpu-model TEXT`, an informational label. A model name alone never
  changes a speed estimate.
* `--cpu-perf-index X`, range `0.5..2.0`, default `1.0`. This is the user's
  optional calibration multiplier for CPU throughput.
* `--cpu-bandwidth XGiB/s`, default derived by the formula in section 5.
* `--gpu-bandwidth XGiB/s`, default `250GiB/s` for a generic discrete GPU or
  `150GiB/s` when VRAM is below 8 GiB. VRAM capacity alone cannot identify GPU
  bandwidth, so the default must be called out in the output.
* `--gpu-perf-index X`, range `0.5..2.0`, default `1.0`.
* `--kv-type f16|bf16|q8_0|q4_0`, default `f16`.
* `--batch N`, positive integer, default `1`; used only for workspace.
* `--mode auto|cpu|gpu|hybrid`, default `auto`.
* `--output text|json`, default `text`.
* `--require-fit`, return exit code 2 when the requested configuration does not
  fit. Without it, a valid estimate that says `does_not_fit` exits 0.

`--mode auto` chooses full GPU, then hybrid, then CPU-only, in that order.
`--mode gpu` and `--mode cpu` are strict and do not silently fall back.
`--mode hybrid` requires at least one layer offloaded to GPU and puts the KV
  cache in RAM in v1. The output includes the chosen offload layer count.

Examples:

```text
# Compare every quantization and emit machine-readable output.
modelfit estimate --model llama-3.1-8b-instruct --ram 32GiB --vram 12GiB \
  --cpu-threads 16 --context 16384 --output json

# Check only whether a full-GPU deployment is possible.
modelfit estimate --model qwen2-7b --quant Q8_0 --ram 32GiB --vram 8GiB \
  --cpu-threads 12 --context 8192 --mode gpu --require-fit
```

### 2.2 Table commands

```text
modelfit table list --table data/models.json [--model ID] [--output json]
modelfit table validate PATH
modelfit table update --source URL_OR_PATH --output PATH [options]
```

`table list` is a read-only local operation. It shows model IDs, quantization,
file sizes, and supported context lengths.

`table validate` performs schema and semantic validation without network access
and never changes the input file.

`table update` is the only command allowed to access a remote URL. Its safety
requirements are defined in section 8. A typical pinned update is:

```text
modelfit table update \
  --source https://example.invalid/modelfit/models.json \
  --sha256 SHA256_HEX \
  --output data/models.json --dry-run
```

`--dry-run` validates and reports the proposed replacement but writes nothing.
Without `--dry-run`, a successful update atomically replaces the output table.
There is no implicit update when running `estimate`.

### 2.3 Output and exit codes

Text output must include, in this order: selected variant, requested context,
fit status, memory breakdown, placement/offload, speed range, and warnings.
JSON output must contain at least:

```json
{
  "schema_version": 1,
  "model_id": "llama-3.1-8b-instruct",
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
    "kv_cache_bytes": 1124108288,
    "gpu_total_bytes": 0,
    "ram_total_bytes": 0,
    "usable_gpu_bytes": 0,
    "usable_ram_bytes": 0
  },
  "speed": {
    "unit": "decode_tokens_per_second",
    "estimate": 0.0,
    "low": 0.0,
    "high": 0.0,
    "basis": "bandwidth_bound_heuristic"
  },
  "assumptions": [],
  "warnings": []
}
```

The numeric zeros above are placeholders showing the shape only; an
implementation must calculate them. All byte values in JSON are integer bytes.
JSON output must also include `raw_inputs` and the resolved constants so a
result can be reproduced.

Exit codes:

* `0`: command completed and the input/table were valid.
* `1`: invalid CLI input, missing model/variant, or invalid table.
* `2`: valid estimate does not fit and `--require-fit` was supplied.
* `3`: update could not fetch, verify, validate, or atomically install a table.
* `4`: unexpected internal error.

## 3. Model table schema

The table is UTF-8 JSON. Unknown top-level fields are preserved when possible
but do not affect estimation. Unknown fields inside a model or variant are
allowed for forward compatibility; required fields and types remain strict.

Top-level shape:

```json
{
  "schema_version": 1,
  "table_id": "gguf-catalog",
  "updated_at": "2026-01-01T00:00:00Z",
  "source": {
    "url": "https://example.invalid/catalog.json",
    "sha256": "64 lowercase hexadecimal characters",
    "fetched_at": "2026-01-01T00:00:00Z"
  },
  "models": []
}
```

`source` is optional for a hand-authored table and required to contain a URL,
hash, and fetch time when produced by `table update`.

Each entry in `models` has this shape:

```json
{
  "id": "llama-3.1-8b-instruct",
  "family": "llama",
  "parameters_b": 8.03,
  "architecture": "llama",
  "native_context_tokens": 131072,
  "context_lengths": [4096, 8192, 16384, 32768, 131072],
  "layers": 32,
  "kv_heads": 8,
  "head_dim": 128,
  "variants": [
    {
      "quantization": "Q4_K_M",
      "size_bytes": 4920000000,
      "max_context_tokens": 131072,
      "quality_rank": 80,
      "filename": "llama-3.1-8b-instruct.Q4_K_M.gguf"
    }
  ]
}
```

Required model fields:

* `id`: non-empty stable identifier, matching `[a-z0-9][a-z0-9._-]*`.
* `family`, `architecture`: non-empty strings.
* `parameters_b`: finite number greater than zero, informational only.
* `native_context_tokens`: positive integer.
* `context_lengths`: non-empty sorted array of unique positive integers, each
  no greater than `native_context_tokens`.
* `layers`, `kv_heads`, `head_dim`: positive integers used by the KV formula.
* `variants`: non-empty array.

Required variant fields:

* `quantization`: non-empty canonical label, unique within a model.
* `size_bytes`: positive integer representing the GGUF file size.
* `max_context_tokens`: positive integer no greater than the model's native
  context and no less than the largest advertised `context_lengths` unless a
  deliberate variant-specific limit is documented in `notes`.
* `quality_rank`: integer from 0 through 100; higher means preferred by
  `--quant auto`. It is a selection hint, not a quality benchmark.

Optional model field `kv_cache_bytes_per_token` is a positive integer. When it
is present, it is the final effective bytes/token for `f16` KV and overrides
the formula in section 5; the table source must document why in `notes`.
Optional variant fields include `filename`, `source_url`, and `notes`.

The table must not contain executable content, shell commands, credentials,
model download URLs that the estimator follows, or arbitrary code. A filename
is display metadata only.

## 4. Hardware input and validation

Parsing must be deterministic and locale-independent:

* Bare sizes are bytes. `KB`, `MB`, `GB`, and `TB` multiply by powers of 1000;
  `KiB`, `MiB`, `GiB`, and `TiB` multiply by powers of 1024.
* Case-insensitive unit suffixes are accepted, but the normalized value is an
  integer number of bytes. Values that round down to zero are invalid.
* `ram`, `vram`, thread/core counts, context, batch, and bandwidth must be
  finite, positive values except that VRAM may be exactly zero.
* `cpu-cores` cannot exceed `cpu-threads`. `cpu-perf-index` and
  `gpu-perf-index` must be within `0.5..2.0`.
* Context must be no greater than the selected variant's
  `max_context_tokens`. If it is not one of the table's `context_lengths`, the
  estimate is still allowed but emits a warning that the value is interpolated.
* A missing model, duplicate model ID, duplicate quantization, malformed JSON,
  non-finite number, negative number, or integer outside the implementation's
  safe range is an error, not a best-effort estimate.
* The implementation should reject sizes above 1 PiB, contexts above 16
  million tokens, and counts above 1 million with a clear validation error.
  These bounds prevent accidental overflow and nonsensical input; they are
  not claims about model capabilities.

Table validation must also check that all IDs are unique, variant sizes are
positive, context arrays are sorted/unique, model and variant limits are
consistent, hashes are lowercase hex when present, and timestamps are valid
RFC 3339 strings.

## 5. Memory and fit formulae

All calculations use integer bytes internally and round up at allocation
boundaries. Constants are exposed in JSON output.

Default constants:

```text
RAM reserve fraction       r_ram = 0.15
VRAM reserve fraction      r_vram = 0.10
weight overhead            o_w = 1.04
KV overhead                o_kv = 1.05
minimum CPU workspace      min_cpu_ws = 256 MiB
minimum GPU workspace      min_gpu_ws = 128 MiB
CPU workspace fraction     w_cpu = 0.06
GPU workspace fraction     w_gpu = 0.03
CPU batch workspace         b_cpu = 2 MiB per batch item
GPU batch workspace         b_gpu = 1 MiB per batch item
```

The input table's `size_bytes` is the starting point:

```text
W = ceil(size_bytes * o_w)
```

For KV type byte widths, use `f16=2`, `bf16=2`, `q8_0=1`, and `q4_0=0.5`.
For a model without the explicit `kv_cache_bytes_per_token` override:

```text
KV_per_token = ceil(
    2 * layers * kv_heads * head_dim * bytes_per_kv_element * o_kv
)
K = KV_per_token * requested_context_tokens
```

The leading `2` accounts for key and value tensors. This formula assumes
grouped-query attention is represented by `kv_heads`, and assumes the same KV
shape across layers. A table override is required for architectures that do
not meet those assumptions.

For a placement with `X` bytes of weights assigned to a device:

```text
CPU_workspace(X) = max(min_cpu_ws, ceil(X * w_cpu)) + batch * b_cpu
GPU_workspace(X) = max(min_gpu_ws, ceil(X * w_gpu)) + batch * b_gpu
usable_ram  = floor(ram_bytes  * (1 - r_ram))
usable_vram = floor(vram_bytes * (1 - r_vram))
```

### 5.1 Placement decisions

* **CPU-only**: `X_cpu=W`, `X_gpu=0`, `K` is in RAM. It fits when
  `W + K + CPU_workspace(W) <= usable_ram`.
* **Full GPU**: `X_gpu=W`, `X_cpu=0`, `K` is in VRAM. It fits when
  `W + K + GPU_workspace(W) <= usable_vram` and RAM is at least 512 MiB for
  host/runtime bookkeeping.
* **Hybrid**: `K` is in RAM. Try every layer-aligned offload fraction
  `f = n / layers`, from `n=layers` down to `n=1`, where
  `X_gpu=ceil(W*f)` and `X_cpu=W-X_gpu`. The first fraction satisfying both
  `X_gpu + GPU_workspace(X_gpu) <= usable_vram` and
  `X_cpu + K + CPU_workspace(X_cpu) <= usable_ram` is selected. This is
  intentionally conservative: some runtimes can put part of the KV cache in
  VRAM, but v1 does not assume that behavior.

In `auto`, try full GPU, then hybrid, then CPU-only. A strict mode reports
`does_not_fit` if its own condition fails. `auto` reports:

* `fits_gpu` for full GPU;
* `fits_hybrid` for one or more offloaded layers;
* `fits_cpu` for CPU-only;
* `does_not_fit` when no placement satisfies the requested context.

The result must include all four totals (`W`, `K`, workspace, and total) for
each memory pool, plus the unused headroom. It must never report a rounded
"fits" result when the unrounded inequality fails.

### 5.2 Maximum context

For a selected placement, compute the largest context that satisfies the same
memory inequalities, capped at `max_context_tokens`. Use an integer binary
search and round the displayed recommendation down to the nearest 256 tokens;
also report the exact internal maximum. If the requested context is larger,
the command is an input error rather than an estimate at a smaller context.

## 6. Speed heuristic

Speed is an order-of-magnitude decode estimate, not a promise. The output must
label it `bandwidth_bound_heuristic` and include the chosen/default bandwidths
and efficiency constants.

When the user does not provide CPU bandwidth, derive it as:

```text
CPU_BW = min(80 GiB/s, 12 GiB/s * sqrt(cpu_threads)) * cpu_perf_index
```

GPU bandwidth defaults to 250 GiB/s at 8 GiB or more of VRAM and 150 GiB/s
below 8 GiB, then is multiplied by `gpu_perf_index`. These are intentionally
generic placeholders; the output must warn that VRAM capacity is not a GPU
performance specification.

Use efficiency factors `e_cpu=0.15` and `e_gpu=0.45`:

```text
cpu_tps = e_cpu * CPU_BW / (X_cpu + K_if_in_ram)
gpu_tps = e_gpu * GPU_BW / (X_gpu + K_if_in_vram)
```

For CPU-only or full GPU, the non-used side is omitted. For hybrid, both
stages are on the critical path:

```text
estimate_tps = 1 / (1 / cpu_tps + 1 / gpu_tps)
```

Zero-weight stages are omitted rather than divided by zero. `K` represents the
current context's attention working set; this intentionally makes longer
contexts reduce the estimate. Report a broad range:

```text
low  = floor(estimate_tps * 0.50, 2 decimal places)
high = ceil (estimate_tps * 1.50, 2 decimal places)
```

The estimate is rounded only for display, and must never be negative or NaN.
Warnings must mention that actual results vary with GPU architecture,
backend, kernels, prompt length, batch size, thermal limits, and concurrent
processes. A user-supplied bandwidth or performance index is shown as a
calibration input, not presented as discovered hardware telemetry.

## 7. Offline behavior

`estimate`, `table list`, and `table validate` must not open sockets, resolve
DNS, read environment credentials, or send telemetry. They work with the
packaged table or an explicitly supplied local path and produce a clear error
if that table is absent or invalid.

The packaged table is a versioned data file, not a cache that is silently
refreshed. A failed or unavailable remote source therefore cannot make an
otherwise valid offline estimate fail when the existing local table is still
usable. The output includes the table's `updated_at` and source hash.

No command may download a GGUF model as part of estimation. A table may contain
display-only source URLs, but `modelfit` never follows them except for the
explicit `table update --source` URL.

## 8. Safe table updates

The update operation replaces a complete table; v1 does not merge untrusted
rows into a local table. It must follow this sequence:

1. Accept only `https://` URLs or an explicit local file path. Reject HTTP,
   redirects to HTTP, embedded credentials, and unsupported schemes.
2. Use a bounded request timeout (10 seconds connect, 30 seconds total), a
   maximum response size of 10 MiB, and at most three redirects. Do not send
   cookies, authorization headers, or user environment secrets.
3. Stream bytes to a sibling temporary file, compute SHA-256, and compare it
   with required lowercase `--sha256` for remote sources. An explicit
   `--allow-unpinned` may skip the requirement only with a visible warning and
   a recorded computed hash.
4. Parse the temporary file as JSON and run the complete schema/semantic
   validator before touching the destination. Reject duplicate IDs, malformed
   timestamps, absurd bounds, and any invalid row.
5. Verify `source.sha256` matches the downloaded bytes if present, and write
   provenance (`url`, hash, and UTC fetch time) into the candidate document.
6. Acquire an output lock, flush and `fsync` the temporary destination, then
   atomically rename it over the destination. Preserve the prior file if any
   step fails. Clean up temporary and lock files on failure.

`--dry-run` stops after validation and prints the candidate hash and row count.
The command must not execute JSON fields, follow model URLs, or use shell
interpolation. It should create the parent directory only when the user
explicitly requested that output path; otherwise a missing parent is an error.

## 9. Normative fixtures

The implementation's test suite should materialize the following table as
`tests/fixtures/models.json` (the specification itself remains usable without
that file). Values are intentionally synthetic and are not benchmark claims.

```json
{
  "schema_version": 1,
  "table_id": "fixture",
  "updated_at": "2026-01-01T00:00:00Z",
  "models": [
    {
      "id": "tiny-1b",
      "family": "fixture",
      "parameters_b": 1.1,
      "architecture": "fixture-transformer",
      "native_context_tokens": 32768,
      "context_lengths": [2048, 4096, 8192, 32768],
      "layers": 16,
      "kv_heads": 4,
      "head_dim": 64,
      "variants": [
        {"quantization":"Q4_K_M","size_bytes":1100000000,"max_context_tokens":32768,"quality_rank":70},
        {"quantization":"Q8_0","size_bytes":2000000000,"max_context_tokens":32768,"quality_rank":90}
      ]
    },
    {
      "id": "mid-7b",
      "family": "fixture",
      "parameters_b": 7.0,
      "architecture": "fixture-transformer",
      "native_context_tokens": 32768,
      "context_lengths": [4096, 8192, 16384, 32768],
      "layers": 32,
      "kv_heads": 8,
      "head_dim": 128,
      "variants": [
        {"quantization":"Q4_K_M","size_bytes":4800000000,"max_context_tokens":32768,"quality_rank":80},
        {"quantization":"Q8_0","size_bytes":8600000000,"max_context_tokens":32768,"quality_rank":95}
      ]
    },
    {
      "id": "large-70b",
      "family": "fixture",
      "parameters_b": 70.0,
      "architecture": "fixture-transformer",
      "native_context_tokens": 8192,
      "context_lengths": [2048, 4096, 8192],
      "layers": 80,
      "kv_heads": 8,
      "head_dim": 128,
      "variants": [
        {"quantization":"Q4_K_M","size_bytes":40000000000,"max_context_tokens":8192,"quality_rank":80}
      ]
    }
  ]
}
```

Required fixture assertions:

1. `tiny-1b/Q4_K_M`, 16 GiB RAM, 8 GiB VRAM, 16 threads, and context 4096
   in `auto` is `fits_gpu`.
2. `mid-7b/Q4_K_M`, 16 GiB RAM, 4 GiB VRAM, 16 threads, and context 8192
   in `auto` is `fits_hybrid`, with a positive offload count less than 32.
3. `large-70b/Q4_K_M`, 8 GiB RAM, 4 GiB VRAM, 8 threads, and context 8192
   is `does_not_fit`; `--require-fit` returns exit code 2.
4. Context 32769 for `tiny-1b/Q4_K_M` is rejected with exit code 1.
5. Omitting `--quant` for `tiny-1b` selects `Q8_0` when it fits, because its
   `quality_rank` is higher.
6. A table with a duplicate model ID, duplicate quantization, unsorted context
   lengths, or negative `size_bytes` is rejected without estimation.
7. A failed update (bad hash, invalid JSON, timeout, or schema error) leaves
   the destination file byte-for-byte unchanged.
8. Running estimate/list/validate with network access disabled produces the
   same result as with networking available and makes no network request.

Fixtures should assert inequalities and statuses rather than exact speed
values. Exact speed output is allowed to change when a documented heuristic
constant changes; the constants and assumptions in the output must change with
it.

## 10. Acceptance criteria

The v1 implementation is complete when all of the following are true:

* A fresh Python environment can install and invoke `modelfit --help` and the
  commands in section 2 without network access.
* The fixture table validates, lists all three models, and supports both text
  and JSON estimates.
* Every estimate reports selected quantization, context, raw capacities,
  reserves, weights, KV cache, workspace, placement, headroom, speed range,
  and warnings/assumptions.
* CPU-only, full-GPU, hybrid, strict modes, `--quant auto`, zero VRAM, and
  `--require-fit` behave as specified.
* Memory decisions use the documented formulas, layer-aligned hybrid
  placement, and no hidden fudge factors. A boundary test that adds one byte
  past a usable pool changes `fits_*` to `does_not_fit`.
* Invalid units, malformed tables, unsupported contexts, duplicate IDs, and
  non-finite values fail with actionable messages and exit code 1.
* Normal commands perform no network or telemetry activity.
* Pinned remote updates verify the hash, validate before replacement, use an
  atomic write, and leave the old table unchanged on every failure path.
* The fixture assertions in section 9 pass, and the user-facing documentation
  links the output's assumptions to this specification.
