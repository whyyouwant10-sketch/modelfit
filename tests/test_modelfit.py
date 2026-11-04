import hashlib
import json
import math
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest import mock

from modelfit import table as table_module
from modelfit.errors import UpdateError, ValidationError
from modelfit.estimator import build_inputs, estimate
from modelfit.sizes import parse_size
from modelfit.table import load_table, update_table, validate_table


ROOT = Path(__file__).parent
FIXTURE = ROOT / "fixtures" / "models.json"


class EstimateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = load_table(FIXTURE)

    def inputs(self, **overrides):
        values = dict(model="tiny-1b", quant="Q4_K_M", ram="16GiB", vram="8GiB", cpu_threads="16", context="4096")
        values.update(overrides)
        return build_inputs(**values)

    def test_tiny_full_gpu(self):
        result = estimate(self.table, self.inputs())
        self.assertEqual(result["fit_status"], "fits_gpu")
        self.assertEqual(result["placement"]["gpu_offload_layers"], 16)
        self.assertEqual(result["placement"]["kv_location"], "vram")
        self.assertGreater(result["speed"]["high"], result["speed"]["low"])

    def test_mid_hybrid(self):
        result = estimate(self.table, self.inputs(model="mid-7b", vram="4GiB", context="8192"))
        self.assertEqual(result["fit_status"], "fits_hybrid")
        self.assertGreater(result["placement"]["gpu_offload_layers"], 0)
        self.assertLess(result["placement"]["gpu_offload_layers"], 32)

    def test_large_does_not_fit(self):
        result = estimate(self.table, self.inputs(model="large-70b", vram="4GiB", ram="8GiB", cpu_threads="8", context="8192"))
        self.assertEqual(result["fit_status"], "does_not_fit")

    def test_auto_prefers_quality_that_fits(self):
        result = estimate(self.table, self.inputs(quant="auto"))
        self.assertEqual(result["quantization"], "Q8_0")

    def test_context_bounds_and_units(self):
        with self.assertRaises(ValidationError):
            estimate(self.table, self.inputs(context="32769"))
        self.assertEqual(build_inputs(ram="1GB", vram="0", cpu_threads="1", context="1", model="tiny-1b").ram, 1_000_000_000)
        self.assertEqual(build_inputs(ram="1GiB", vram="0", cpu_threads="1", context="1", model="tiny-1b").ram, 1024 ** 3)

    def test_cpu_strict_zero_vram(self):
        result = estimate(self.table, self.inputs(vram="0", mode="cpu"))
        self.assertEqual(result["fit_status"], "fits_cpu")
        self.assertEqual(result["placement"]["gpu_offload_layers"], 0)
        self.assertEqual(result["placement"]["kv_location"], "ram")

    def test_strict_gpu_and_hybrid_modes(self):
        gpu = estimate(self.table, self.inputs(mode="gpu"))
        self.assertEqual(gpu["fit_status"], "fits_gpu")
        self.assertEqual(gpu["placement"]["gpu_offload_layers"], 16)

        no_gpu = estimate(self.table, self.inputs(mode="gpu", vram="0"))
        self.assertEqual(no_gpu["fit_status"], "does_not_fit")
        self.assertEqual(no_gpu["placement"]["mode"], "gpu")

        hybrid = estimate(self.table, self.inputs(model="mid-7b", vram="4GiB", context="8192", mode="hybrid"))
        self.assertEqual(hybrid["fit_status"], "fits_hybrid")
        self.assertGreater(hybrid["placement"]["gpu_offload_layers"], 0)
        self.assertLess(hybrid["placement"]["gpu_offload_layers"], hybrid["placement"]["total_layers"])
        self.assertEqual(hybrid["placement"]["kv_location"], "ram")

    def test_kv_and_workspace_formulas(self):
        result = estimate(self.table, self.inputs(batch="3", kv_type="f16"))
        memory = result["memory"]
        expected_weights = math.ceil(1_100_000_000 * 1.04)
        expected_kv_per_token = math.ceil(2 * 16 * 4 * 64 * 2 * 1.05)
        expected_kv = expected_kv_per_token * 4096
        expected_gpu_workspace = max(128 * 1024 ** 2, math.ceil(expected_weights * 0.03)) + 3 * 1024 ** 2

        self.assertEqual(memory["weights_bytes"], expected_weights)
        self.assertEqual(memory["kv_bytes_per_token"], expected_kv_per_token)
        self.assertEqual(memory["kv_cache_bytes"], expected_kv)
        self.assertEqual(memory["gpu_workspace_bytes"], expected_gpu_workspace)
        self.assertEqual(memory["gpu_total_bytes"], expected_weights + expected_kv + expected_gpu_workspace)

        cpu = estimate(self.table, self.inputs(vram="0", mode="cpu", batch="3"))
        cpu_memory = cpu["memory"]
        expected_cpu_workspace = max(256 * 1024 ** 2, math.ceil(expected_weights * 0.06)) + 3 * 2 * 1024 ** 2
        self.assertEqual(cpu_memory["cpu_workspace_bytes"], expected_cpu_workspace)
        self.assertEqual(cpu_memory["cpu_total_bytes"], expected_weights + expected_kv + expected_cpu_workspace)

    def test_kv_widths_and_table_override(self):
        expected = {"f16": 17204, "bf16": 17204, "q8_0": 8602, "q4_0": 4301}
        for kv_type, bytes_per_token in expected.items():
            with self.subTest(kv_type=kv_type):
                result = estimate(self.table, self.inputs(kv_type=kv_type))
                self.assertEqual(result["memory"]["kv_bytes_per_token"], bytes_per_token)

        overridden = deepcopy(self.table)
        override_model = deepcopy(overridden["models"][0])
        override_model["id"] = "override-1b"
        override_model["kv_cache_bytes_per_token"] = 123
        overridden["models"].append(override_model)
        validate_table(overridden)
        result = estimate(overridden, self.inputs(model="override-1b", vram="0", mode="cpu"))
        self.assertEqual(result["memory"]["kv_bytes_per_token"], 123)
        self.assertEqual(result["memory"]["kv_cache_bytes"], 123 * 4096)

    def test_headroom_and_warnings(self):
        result = estimate(self.table, self.inputs(context="5000", cpu_perf_index="1.5", gpu_perf_index="0.5"))
        memory = result["memory"]
        self.assertEqual(memory["ram_headroom_bytes"], memory["usable_ram_bytes"] - memory["ram_total_bytes"])
        self.assertEqual(memory["vram_headroom_bytes"], memory["usable_vram_bytes"] - memory["gpu_total_bytes"])
        self.assertTrue(any("interpolated" in warning for warning in result["warnings"]))
        self.assertTrue(any("VRAM capacity is not a GPU performance specification" in warning for warning in result["warnings"]))
        self.assertTrue(any("calibration inputs" in warning for warning in result["warnings"]))

    def test_empty_and_edge_hardware(self):
        result = estimate(self.table, self.inputs(ram="1B", vram="0", mode="cpu"))
        self.assertEqual(result["fit_status"], "does_not_fit")
        self.assertLess(result["memory"]["ram_headroom_bytes"], 0)
        self.assertEqual(result["maximum_context"]["exact_tokens"], 0)
        self.assertGreaterEqual(result["speed"]["estimate"], 0)
        self.assertTrue(math.isfinite(result["speed"]["estimate"]))

        with self.assertRaises(ValidationError):
            build_inputs(model="tiny-1b", ram="0", vram="0", cpu_threads="1", context="1")

    def test_boundary_one_byte_changes_fit(self):
        base = self.inputs(model="tiny-1b", vram="0", mode="cpu")
        baseline = estimate(self.table, base)
        needed = baseline["memory"]["cpu_total_bytes"]
        usable = baseline["memory"]["usable_ram_bytes"]
        # Choose capacities on either side of the exact usable-pool inequality.
        fit_ram = (needed * 100 + 84) // 85
        while fit_ram * 85 // 100 < needed:
            fit_ram += 1
        fail_ram = fit_ram - 1
        fit = estimate(self.table, build_inputs(model="tiny-1b", quant="Q4_K_M", ram=str(fit_ram), vram="0", cpu_threads="1", context="4096", mode="cpu"))
        fail = estimate(self.table, build_inputs(model="tiny-1b", quant="Q4_K_M", ram=str(fail_ram), vram="0", cpu_threads="1", context="4096", mode="cpu"))
        self.assertEqual(fit["fit_status"], "fits_cpu")
        self.assertEqual(fail["fit_status"], "does_not_fit")


class TableTests(unittest.TestCase):
    def test_bad_table_shapes_rejected(self):
        table = load_table(FIXTURE)
        duplicate = json.loads(json.dumps(table))
        duplicate["models"].append(duplicate["models"][0])
        with self.assertRaises(ValidationError):
            validate_table(duplicate)
        bad = json.loads(json.dumps(table))
        bad["models"][0]["variants"][0]["size_bytes"] = -1
        with self.assertRaises(ValidationError):
            validate_table(bad)

    def test_malformed_entries_and_metadata_rejected(self):
        cases = []

        bad_model_id = load_table(FIXTURE)
        bad_model_id["models"][0]["id"] = "Tiny"
        cases.append(bad_model_id)

        duplicate_quant = load_table(FIXTURE)
        duplicate_quant["models"][0]["variants"].append(deepcopy(duplicate_quant["models"][0]["variants"][0]))
        cases.append(duplicate_quant)

        unsorted_context = load_table(FIXTURE)
        unsorted_context["models"][0]["context_lengths"] = [2048, 8192, 4096]
        cases.append(unsorted_context)

        bad_limit = load_table(FIXTURE)
        bad_limit["models"][0]["variants"][0]["max_context_tokens"] = 65536
        cases.append(bad_limit)

        bad_number = load_table(FIXTURE)
        bad_number["models"][0]["parameters_b"] = float("nan")
        cases.append(bad_number)

        bad_source = load_table(FIXTURE)
        bad_source["source"] = {"url": "https://example.invalid/table.json", "sha256": "A" * 64, "fetched_at": "yesterday"}
        cases.append(bad_source)

        for document in cases:
            with self.subTest(document=document):
                with self.assertRaises(ValidationError):
                    validate_table(document)

    def test_unknown_fields_are_preserved(self):
        table = load_table(FIXTURE)
        table["future_field"] = {"version": 2}
        table["models"][0]["future_model_field"] = "kept"
        table["models"][0]["variants"][0]["future_variant_field"] = [1, 2, 3]
        validated = validate_table(table)
        self.assertEqual(validated["future_field"], {"version": 2})
        self.assertEqual(validated["models"][0]["future_model_field"], "kept")
        self.assertEqual(validated["models"][0]["variants"][0]["future_variant_field"], [1, 2, 3])

    def test_local_update_rewrites_atomically_and_records_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "models.json"
            destination.write_bytes(b"old table bytes\n")
            digest = hashlib.sha256(FIXTURE.read_bytes()).hexdigest()
            result = update_table(str(FIXTURE), destination, sha256=digest)
            self.assertFalse(result["dry_run"])
            installed = load_table(destination)
            self.assertEqual(installed["source"]["sha256"], digest)
            self.assertEqual(installed["source"]["url"], str(FIXTURE))
            self.assertFalse(destination.with_name(destination.name + ".lock").exists())

    def test_failed_update_preserves_destination(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "models.json"
            original = b"old table bytes\n"
            destination.write_bytes(original)
            with self.assertRaises(UpdateError):
                update_table(str(FIXTURE), destination, sha256="0" * 64)
            self.assertEqual(destination.read_bytes(), original)

    def test_atomic_install_failure_preserves_destination_and_cleans_lock(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "models.json"
            original = b"old table bytes\n"
            destination.write_bytes(original)
            digest = hashlib.sha256(FIXTURE.read_bytes()).hexdigest()
            with mock.patch.object(table_module.os, "replace", side_effect=OSError("simulated rename failure")):
                with self.assertRaises(UpdateError):
                    update_table(str(FIXTURE), destination, sha256=digest)
            self.assertEqual(destination.read_bytes(), original)
            self.assertFalse(destination.with_name(destination.name + ".lock").exists())
            self.assertEqual(list(Path(directory).glob("models.json.*.tmp")), [])

    def test_dry_run_does_not_write(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "models.json"
            result = update_table(str(FIXTURE), destination, sha256=hashlib.sha256(FIXTURE.read_bytes()).hexdigest(), dry_run=True)
            self.assertTrue(result["dry_run"])
            self.assertFalse(destination.exists())

    def test_dry_run_validation_failure_does_not_write(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "models.json"
            destination.write_bytes(b"keep me")
            bad_source = Path(directory) / "bad.json"
            bad_source.write_text(json.dumps({"schema_version": 1}), encoding="utf-8")
            with self.assertRaises(UpdateError):
                update_table(str(bad_source), destination, dry_run=True)
            self.assertEqual(destination.read_bytes(), b"keep me")

    def test_offline_table_operations_do_not_open_network(self):
        with mock.patch.object(table_module.urllib.request, "build_opener", side_effect=AssertionError("network access")):
            self.assertEqual(len(load_table(FIXTURE)["models"]), 3)
            validate_table(load_table(FIXTURE))

    def test_invalid_update_and_existing_lock_preserve_destination(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "models.json"
            destination.write_bytes(b"keep me")
            bad_source = Path(directory) / "bad.json"
            bad_source.write_text("{not json", encoding="utf-8")
            with self.assertRaises(UpdateError):
                update_table(str(bad_source), destination)
            self.assertEqual(destination.read_bytes(), b"keep me")
            lock = destination.with_name(destination.name + ".lock")
            lock.write_text("held", encoding="utf-8")
            with self.assertRaises(UpdateError):
                update_table(str(FIXTURE), destination, sha256=hashlib.sha256(FIXTURE.read_bytes()).hexdigest())
            self.assertEqual(lock.read_text(encoding="utf-8"), "held")


class CLITests(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run([sys.executable, "-m", "modelfit.cli", *args], cwd=Path(__file__).parents[1], text=True, capture_output=True)

    def test_json_and_require_fit_exit(self):
        result = self.run_cli("estimate", "--model", "tiny-1b", "--quant", "Q4_K_M", "--table", str(FIXTURE), "--ram", "16GiB", "--vram", "8GiB", "--cpu-threads", "16", "--context", "4096", "--output", "json")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["fit_status"], "fits_gpu")
        result = self.run_cli("estimate", "--model", "large-70b", "--quant", "Q4_K_M", "--table", str(FIXTURE), "--ram", "8GiB", "--vram", "4GiB", "--cpu-threads", "8", "--context", "8192", "--require-fit")
        self.assertEqual(result.returncode, 2, result.stderr)

    def test_text_output_contains_required_sections_in_order(self):
        result = self.run_cli(
            "estimate", "--model", "tiny-1b", "--quant", "Q4_K_M", "--table", str(FIXTURE),
            "--ram", "16GiB", "--vram", "8GiB", "--cpu-threads", "16", "--context", "4096",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        output = result.stdout
        sections = ["Selected variant:", "Requested context:", "Fit status:", "Memory breakdown:", "Placement/offload:", "Speed range:", "Warnings:"]
        self.assertEqual([output.index(section) for section in sections], sorted(output.index(section) for section in sections))
        self.assertIn("headroom", output)

    def test_json_output_has_reproducibility_shape_and_invalid_exit(self):
        result = self.run_cli(
            "estimate", "--model", "mid-7b", "--table", str(FIXTURE), "--ram", "16GiB", "--vram", "4GiB",
            "--cpu-threads", "16", "--context", "8192", "--output", "json",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        for key in ("schema_version", "raw_inputs", "constants", "memory", "placement", "warnings", "assumptions"):
            self.assertIn(key, payload)
        self.assertEqual(payload["placement"]["mode"], "hybrid")

        invalid = self.run_cli("estimate", "--model", "missing", "--table", str(FIXTURE), "--ram", "16GiB", "--vram", "0", "--cpu-threads", "1", "--context", "1")
        self.assertEqual(invalid.returncode, 1)
        self.assertIn("model not found", invalid.stderr)

    def test_table_update_dry_run_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "new.json"
            digest = hashlib.sha256(FIXTURE.read_bytes()).hexdigest()
            result = self.run_cli("table", "update", "--source", str(FIXTURE), "--sha256", digest, "--output", str(output), "--dry-run")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("dry-run valid:", result.stdout)
            self.assertFalse(output.exists())

    def test_list_validate_help(self):
        listed = self.run_cli("table", "list", "--table", str(FIXTURE))
        self.assertEqual(listed.returncode, 0, listed.stderr)
        self.assertEqual(len(listed.stdout.strip().splitlines()), 5)
        validated = self.run_cli("table", "validate", str(FIXTURE))
        self.assertEqual(validated.returncode, 0, validated.stderr)
        self.assertIn("valid:", validated.stdout)

    def test_cli_parse_and_table_errors_use_documented_exit_codes(self):
        missing = self.run_cli("estimate", "--model", "tiny-1b")
        self.assertEqual(missing.returncode, 1)

        with tempfile.TemporaryDirectory() as directory:
            bad_table = Path(directory) / "bad.json"
            bad_table.write_text("{not json", encoding="utf-8")
            invalid = self.run_cli("table", "validate", str(bad_table))
            self.assertEqual(invalid.returncode, 1)
            self.assertIn("invalid UTF-8 JSON table", invalid.stderr)


class SizeTests(unittest.TestCase):
    def test_ram_vram_units_case_insensitive_and_fractional_rounding(self):
        self.assertEqual(parse_size("1KB"), 1000)
        self.assertEqual(parse_size("1kb"), 1000)
        self.assertEqual(parse_size("1KiB"), 1024)
        self.assertEqual(parse_size("1kib"), 1024)
        self.assertEqual(parse_size("1.9B"), 1)
        self.assertEqual(parse_size("0", allow_zero=True), 0)
        self.assertEqual(build_inputs(ram="1GiB", vram="1GB", cpu_threads="1", context="1", model="tiny-1b").vram, 1_000_000_000)
        with self.assertRaises(ValidationError):
            parse_size("0.9B")
        with self.assertRaises(ValidationError):
            parse_size("0.9B", allow_zero=True)
        with self.assertRaises(ValidationError):
            parse_size("1 PB")


if __name__ == "__main__":
    unittest.main()
