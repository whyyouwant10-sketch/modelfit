"""Tiny dependency-free PEP 517 backend for offline installation.

The project intentionally has no runtime dependencies. Keeping this backend
stdlib-only means a fresh environment can install the CLI without fetching a
build frontend dependency such as wheel.
"""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import os
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

NAME = "modelfit"
VERSION = "0.1.0"
DIST_INFO = f"{NAME}-{VERSION}.dist-info"


def _metadata() -> str:
    return (
        "Metadata-Version: 2.1\n"
        f"Name: {NAME}\n"
        f"Version: {VERSION}\n"
        "Summary: Offline GGUF model memory-fit and rough decode-speed estimator\n"
        "Requires-Python: >=3.9\n"
    )


def _files() -> list[tuple[str, bytes]]:
    root = Path(__file__).parent
    files: list[tuple[str, bytes]] = []
    for path in sorted((root / "src" / NAME).rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            files.append((str(Path(NAME) / path.relative_to(root / "src" / NAME)), path.read_bytes()))
    files.extend(
        [
            (f"{DIST_INFO}/METADATA", _metadata().encode()),
            (f"{DIST_INFO}/WHEEL", b"Wheel-Version: 1.0\nGenerator: modelfit-build-backend\nRoot-Is-Purelib: true\nTag: py3-none-any\n"),
            (f"{DIST_INFO}/entry_points.txt", b"[console_scripts]\nmodelfit = modelfit.cli:main\n"),
        ]
    )
    return files


def get_requires_for_build_wheel(config_settings=None):
    return []


def get_requires_for_build_editable(config_settings=None):
    return []


def prepare_metadata_for_build_wheel(metadata_directory, config_settings=None):
    target = Path(metadata_directory) / DIST_INFO
    target.mkdir(parents=True, exist_ok=True)
    (target / "METADATA").write_text(_metadata(), encoding="utf-8")
    (target / "WHEEL").write_text("Wheel-Version: 1.0\nGenerator: modelfit-build-backend\nRoot-Is-Purelib: true\nTag: py3-none-any\n", encoding="utf-8")
    return DIST_INFO


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    wheel_name = f"{NAME}-{VERSION}-py3-none-any.whl"
    target = Path(wheel_directory) / wheel_name
    entries = _files()
    digest_rows = []
    with ZipFile(target, "w", ZIP_DEFLATED) as archive:
        for filename, content in entries:
            archive.writestr(filename, content)
            digest = base64.urlsafe_b64encode(hashlib.sha256(content).digest()).rstrip(b"=").decode("ascii")
            digest_rows.append((filename, f"sha256={digest}", str(len(content))))
        record = io.StringIO()
        writer = csv.writer(record, lineterminator="\n")
        for row in digest_rows:
            writer.writerow(row)
        writer.writerow((f"{DIST_INFO}/RECORD", "", ""))
        archive.writestr(f"{DIST_INFO}/RECORD", record.getvalue())
    return wheel_name
