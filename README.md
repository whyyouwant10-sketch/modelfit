# modelfit

`modelfit` is an offline-first estimator for GGUF model placement. It reads a
versioned local JSON model table, applies the documented conservative memory
formulae, and reports a broad, bandwidth-bound decode speed range. It never
downloads a model or performs network activity for normal commands.

```console
$ modelfit estimate --model mid-7b --quant Q4_K_M --table tests/fixtures/models.json \
    --ram 16GiB --vram 4GiB --cpu-threads 16 --context 8192
```

The estimate is deliberately not a benchmark. Its output includes the raw
inputs, constants, intermediate totals, placement, assumptions, and warnings.
See [`docs/SPEC.md`](docs/SPEC.md) for the normative formulas and behavior.
