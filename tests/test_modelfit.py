import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from modelfit.errors import UpdateError, ValidationError
from modelfit.estimator import build_inputs, estimate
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

    def test_failed_update_preserves_destination(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "models.json"
            original = b"old table bytes\n"
            destination.write_bytes(original)
            with self.assertRaises(UpdateError):
                update_table(str(FIXTURE), destination, sha256="0" * 64)
            self.assertEqual(destination.read_bytes(), original)

    def test_dry_run_does_not_write(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "models.json"
            result = update_table(str(FIXTURE), destination, sha256=hashlib.sha256(FIXTURE.read_bytes()).hexdigest(), dry_run=True)
            self.assertTrue(result["dry_run"])
            self.assertFalse(destination.exists())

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

    def test_list_validate_help(self):
        listed = self.run_cli("table", "list", "--table", str(FIXTURE))
        self.assertEqual(listed.returncode, 0, listed.stderr)
        self.assertEqual(len(listed.stdout.strip().splitlines()), 5)
        validated = self.run_cli("table", "validate", str(FIXTURE))
        self.assertEqual(validated.returncode, 0, validated.stderr)
        self.assertIn("valid:", validated.stdout)


if __name__ == "__main__":
    unittest.main()
