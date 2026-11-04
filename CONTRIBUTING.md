# Contributing to modelfit

Thanks for helping improve `modelfit`. The project is in early development, so
small, focused changes and clear explanations of estimation assumptions are
especially useful.

## Local setup

`modelfit` supports Python 3.9 and newer and has no runtime dependencies. From
the repository root:

```console
$ python3 -m venv .venv
$ . .venv/bin/activate
$ python -m pip install --no-index --no-deps --no-build-isolation .
```

The installation command is intentionally offline. Do not add a dependency
just for local development without documenting why it is needed.

## Checks before a pull request

Run the standard-library test suite and the table smoke checks:

```console
$ python -m unittest discover -s tests -v
$ python -m modelfit.cli table validate src/modelfit/data/models.json
$ python -m modelfit.cli table list --table src/modelfit/data/models.json
$ python -m modelfit.cli --help
```

When changing packaging or release files, also verify that a wheel can be built
without an index:

```console
$ python -m pip wheel --no-index --no-deps --no-build-isolation . --wheel-dir /tmp/modelfit-wheel
```

The GitHub Actions workflow runs the same offline checks on the supported
Python versions.

## Guidelines

* Keep behavior aligned with [`docs/SPEC.md`](docs/SPEC.md), and update the
  specification when a deliberate behavior change is required.
* Preserve the offline behavior of normal commands. Network access belongs only
  behind the explicit `table update` command.
* Do not present estimates as hardware-specific benchmarks. Include relevant
  inputs, assumptions, warnings, and provenance in user-visible output.
* Keep table metadata honest: `size_bytes` is the actual GGUF file size, and
  source hashes should describe the bytes that were validated.
* Add or update a focused test for behavior changes. Prefer assertions about
  statuses, inequalities, and safety properties over brittle exact speed
  values.
* Keep commits focused and use a clear imperative subject, such as
  `fix: preserve table on failed update` or `docs: clarify speed limitations`.

## Pull requests

Describe the user-visible result, the files changed, and the checks you ran.
For estimator changes, explain any new constants or formula assumptions and
include representative text or JSON output when it helps reviewers. Avoid
committing generated build directories, virtual environments, credentials, or
local model files.

## Reporting problems

Please include the Python version, command, table shape or a minimized table,
and the complete error output. Do not include private model paths, credentials,
or proprietary metadata.
