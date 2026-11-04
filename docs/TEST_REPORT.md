# Test report

The regression suite covers size parsing, CPU/GPU/hybrid placement, KV and
workspace calculations, headroom and warnings, table validation, malformed
entries, JSON and text output, exit codes, dry-run updates, atomic failure
preservation, offline operation, and empty or edge hardware.

## Checks

All commands were run from `/home/_a_h/projects_git/modelfit` on 2026-11-04.

### Fresh offline install

```text
rm -rf /tmp/opencode/modelfit-venv
python3 -m venv /tmp/opencode/modelfit-venv
/tmp/opencode/modelfit-venv/bin/python -m pip install --no-index --no-deps --no-build-isolation .
```

Result: PASS. Built and installed `modelfit-0.1.0` without an index or build
isolation.

### Unit tests

```text
/tmp/opencode/modelfit-venv/bin/python -m unittest discover -s tests -p 'test*.py' -v
```

Result: PASS. `Ran 29 tests` and `OK`.

### Compilation

```text
/tmp/opencode/modelfit-venv/bin/python -m compileall -q src tests
```

Result: PASS. No compilation errors.

### CLI smoke checks

```text
/tmp/opencode/modelfit-venv/bin/modelfit --help
```

Result: PASS. Printed command help and exited 0.

```text
/tmp/opencode/modelfit-venv/bin/modelfit table list --table tests/fixtures/models.json --output json
```

Result: PASS. Printed all five fixture variants as JSON and exited 0.

```text
/tmp/opencode/modelfit-venv/bin/modelfit estimate --model mid-7b --table tests/fixtures/models.json --ram 16GiB --vram 4GiB --cpu-threads 16 --context 8192 --output json
```

Result: PASS. Printed valid JSON with `fit_status: "fits_hybrid"` and exited
0.

```text
/tmp/opencode/modelfit-venv/bin/modelfit estimate --model large-70b --quant Q4_K_M --table tests/fixtures/models.json --ram 8GiB --vram 4GiB --cpu-threads 8 --context 8192 --require-fit
```

Result: PASS. Printed `Fit status: does_not_fit` and exited 2.

```text
/tmp/opencode/modelfit-venv/bin/modelfit table update --source tests/fixtures/models.json --sha256 52b69c328085ca722be5d13a75c18741760f25740eb83bdc4c3ebf3de94bea3e --output /tmp/opencode/modelfit-dry-run.json --dry-run
```

Result: PASS. Reported `dry-run valid` and did not create the destination.

The supplied SHA-256 is the digest of `tests/fixtures/models.json`; no network
access was used by these checks.
