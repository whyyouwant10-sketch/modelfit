"""Model table loading, semantic validation, and safe replacement."""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import re
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple, Union

from .errors import UpdateError, ValidationError
from .sizes import MAX_CONTEXT, MAX_COUNT, MAX_SIZE

ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
SHA_RE = re.compile(r"^[0-9a-f]{64}$")
MAX_DOCUMENT = 10 * 1024 * 1024


def _error(path: str, message: str) -> ValidationError:
    return ValidationError(f"{path}: {message}")


def _string(obj: Any, path: str, *, nonempty: bool = True) -> str:
    if not isinstance(obj, str) or (nonempty and not obj.strip()):
        raise _error(path, "must be a non-empty string")
    return obj


def _integer(obj: Any, path: str, *, positive: bool = False, nonnegative: bool = False) -> int:
    if isinstance(obj, bool) or not isinstance(obj, int):
        raise _error(path, "must be an integer")
    if positive and obj <= 0:
        raise _error(path, "must be positive")
    if nonnegative and obj < 0:
        raise _error(path, "must be non-negative")
    if abs(obj) > MAX_SIZE:
        raise _error(path, "is outside the safe integer range")
    return obj


def _number(obj: Any, path: str) -> float:
    if isinstance(obj, bool) or not isinstance(obj, (int, float)):
        raise _error(path, "must be a number")
    if not isinstance(obj, int) and not __import__("math").isfinite(obj):
        raise _error(path, "must be finite")
    if obj <= 0:
        raise _error(path, "must be greater than zero")
    return float(obj)


def _timestamp(value: Any, path: str) -> str:
    text = _string(value, path)
    if "T" not in text and "t" not in text:
        raise _error(path, "must be an RFC 3339 timestamp")
    try:
        _dt.datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        raise _error(path, "must be an RFC 3339 timestamp") from None
    return text


def validate_table(document: Any) -> Dict[str, Any]:
    """Validate and return a JSON model table without mutating it."""
    if not isinstance(document, dict):
        raise ValidationError("table: top level must be an object")
    if document.get("schema_version") != 1:
        raise ValidationError("schema_version: must be 1")
    _string(document.get("table_id"), "table_id")
    _timestamp(document.get("updated_at"), "updated_at")
    source = document.get("source")
    if source is not None:
        if not isinstance(source, dict):
            raise ValidationError("source: must be an object")
        _string(source.get("url"), "source.url")
        sha = _string(source.get("sha256"), "source.sha256")
        if not SHA_RE.fullmatch(sha):
            raise ValidationError("source.sha256: must be 64 lowercase hexadecimal characters")
        _timestamp(source.get("fetched_at"), "source.fetched_at")
    models = document.get("models")
    if not isinstance(models, list) or not models:
        raise ValidationError("models: must be a non-empty array")
    model_ids = set()
    for index, model in enumerate(models):
        path = f"models[{index}]"
        if not isinstance(model, dict):
            raise _error(path, "must be an object")
        model_id = _string(model.get("id"), f"{path}.id")
        if not ID_RE.fullmatch(model_id):
            raise _error(f"{path}.id", "must match [a-z0-9][a-z0-9._-]*")
        if model_id in model_ids:
            raise _error(f"{path}.id", "duplicate model ID")
        model_ids.add(model_id)
        _string(model.get("family"), f"{path}.family")
        _number(model.get("parameters_b"), f"{path}.parameters_b")
        _string(model.get("architecture"), f"{path}.architecture")
        native = _integer(model.get("native_context_tokens"), f"{path}.native_context_tokens", positive=True)
        if native > MAX_CONTEXT:
            raise _error(f"{path}.native_context_tokens", f"must not exceed {MAX_CONTEXT}")
        contexts = model.get("context_lengths")
        if not isinstance(contexts, list) or not contexts:
            raise _error(f"{path}.context_lengths", "must be a non-empty array")
        parsed_contexts = [_integer(value, f"{path}.context_lengths[{i}]", positive=True) for i, value in enumerate(contexts)]
        if parsed_contexts != sorted(set(parsed_contexts)):
            raise _error(f"{path}.context_lengths", "must be sorted and unique")
        if any(value > native for value in parsed_contexts):
            raise _error(f"{path}.context_lengths", "values cannot exceed native_context_tokens")
        layers = _integer(model.get("layers"), f"{path}.layers", positive=True)
        kv_heads = _integer(model.get("kv_heads"), f"{path}.kv_heads", positive=True)
        head_dim = _integer(model.get("head_dim"), f"{path}.head_dim", positive=True)
        for label, value in (("layers", layers), ("kv_heads", kv_heads), ("head_dim", head_dim)):
            if value > MAX_COUNT:
                raise _error(f"{path}.{label}", f"must not exceed {MAX_COUNT}")
        if "kv_cache_bytes_per_token" in model:
            override = _integer(model["kv_cache_bytes_per_token"], f"{path}.kv_cache_bytes_per_token", positive=True)
            if override > MAX_SIZE:
                raise _error(f"{path}.kv_cache_bytes_per_token", "is too large")
        variants = model.get("variants")
        if not isinstance(variants, list) or not variants:
            raise _error(f"{path}.variants", "must be a non-empty array")
        quants = set()
        largest_context = parsed_contexts[-1]
        for vindex, variant in enumerate(variants):
            vpath = f"{path}.variants[{vindex}]"
            if not isinstance(variant, dict):
                raise _error(vpath, "must be an object")
            quant = _string(variant.get("quantization"), f"{vpath}.quantization")
            if quant in quants:
                raise _error(f"{vpath}.quantization", "duplicate quantization")
            quants.add(quant)
            size = _integer(variant.get("size_bytes"), f"{vpath}.size_bytes", positive=True)
            if size > MAX_SIZE:
                raise _error(f"{vpath}.size_bytes", "is too large")
            max_context = _integer(variant.get("max_context_tokens"), f"{vpath}.max_context_tokens", positive=True)
            if max_context > native or max_context > MAX_CONTEXT:
                raise _error(f"{vpath}.max_context_tokens", "exceeds the model context bound")
            if max_context < largest_context and not str(variant.get("notes", "")).strip():
                raise _error(f"{vpath}.max_context_tokens", "below advertised context requires notes")
            quality = _integer(variant.get("quality_rank"), f"{vpath}.quality_rank", nonnegative=True)
            if quality > 100:
                raise _error(f"{vpath}.quality_rank", "must be from 0 through 100")
            for optional in ("filename", "source_url", "notes"):
                if optional in variant and not isinstance(variant[optional], str):
                    raise _error(f"{vpath}.{optional}", "must be a string")
    return document


def parse_table_bytes(raw: bytes) -> Dict[str, Any]:
    try:
        document = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValidationError(f"invalid UTF-8 JSON table: {exc}") from None
    return validate_table(document)


def load_table(path: Union[Path, str]) -> Dict[str, Any]:
    path = Path(path)
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ValidationError(f"cannot read table {path}: {exc}") from None
    if len(raw) > MAX_DOCUMENT:
        raise ValidationError("table exceeds the 10 MiB maximum")
    return parse_table_bytes(raw)


def packaged_table_path() -> Path:
    return Path(__file__).with_name("data") / "models.json"


def _safe_remote_url(source: str) -> urllib.parse.ParseResult:
    parsed = urllib.parse.urlparse(source)
    if parsed.scheme != "https" or parsed.username or parsed.password or not parsed.netloc:
        raise UpdateError("remote table source must be an https:// URL without credentials")
    return parsed


class _BoundedRedirect(urllib.request.HTTPRedirectHandler):
    def __init__(self) -> None:
        self.count = 0

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        self.count += 1
        if self.count > 3:
            raise UpdateError("remote table exceeded the 3 redirect limit")
        _safe_remote_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _read_source(source: str) -> Tuple[bytes, Optional[str]]:
    path = Path(source)
    if path.exists() or urllib.parse.urlparse(source).scheme == "":
        try:
            raw = path.read_bytes()
        except OSError as exc:
            raise UpdateError(f"cannot read update source {source}: {exc}") from None
        if len(raw) > MAX_DOCUMENT:
            raise UpdateError("update source exceeds the 10 MiB maximum")
        return raw, None
    _safe_remote_url(source)
    handler = _BoundedRedirect()
    opener = urllib.request.build_opener(handler)
    request = urllib.request.Request(source, headers={"User-Agent": "modelfit/0.1"})
    started = time.monotonic()
    try:
        with opener.open(request, timeout=10) as response:
            chunks = []
            total = 0
            while True:
                if time.monotonic() - started > 30:
                    raise UpdateError("remote table request exceeded the 30 second limit")
                chunk = response.read(min(64 * 1024, MAX_DOCUMENT + 1 - total))
                if not chunk:
                    break
                chunks.append(chunk)
                total += len(chunk)
                if total > MAX_DOCUMENT:
                    raise UpdateError("remote table exceeds the 10 MiB maximum")
    except UpdateError:
        raise
    except (OSError, urllib.error.URLError) as exc:
        raise UpdateError(f"could not fetch update source: {exc}") from None
    final_url = response.geturl()
    _safe_remote_url(final_url)
    return b"".join(chunks), final_url


def update_table(source: str, output: Union[Path, str], *, sha256: Optional[str] = None, allow_unpinned: bool = False, dry_run: bool = False) -> Dict[str, Any]:
    """Fetch/read, verify, validate, and optionally atomically install a table."""
    if sha256 is not None and not SHA_RE.fullmatch(sha256):
        raise UpdateError("--sha256 must be 64 lowercase hexadecimal characters")
    is_remote = urllib.parse.urlparse(source).scheme != "" and not Path(source).exists()
    if is_remote and sha256 is None and not allow_unpinned:
        raise UpdateError("remote updates require --sha256, or explicitly use --allow-unpinned")
    raw, final_url = _read_source(source)
    digest = hashlib.sha256(raw).hexdigest()
    if sha256 is not None and digest != sha256:
        raise UpdateError(f"sha256 mismatch: expected {sha256}, got {digest}")
    try:
        document = parse_table_bytes(raw)
    except ValidationError as exc:
        raise UpdateError(f"candidate table is invalid: {exc}") from None
    declared_source = document.get("source")
    if isinstance(declared_source, dict) and declared_source.get("sha256") != digest:
        raise UpdateError("table source.sha256 does not match the candidate bytes")
    document = dict(document)
    document["source"] = {"url": final_url or source, "sha256": digest, "fetched_at": _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")}
    validate_table(document)
    result = {"sha256": digest, "rows": len(document["models"]), "output": str(output), "dry_run": dry_run}
    if dry_run:
        return result
    destination = Path(output)
    if not destination.parent.exists():
        raise UpdateError("output parent directory does not exist; create it explicitly before updating")
    lock_path = destination.with_name(destination.name + ".lock")
    temp_path: Optional[Path] = None
    lock_acquired = False
    try:
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            os.close(fd)
            lock_acquired = True
        except FileExistsError:
            raise UpdateError(f"output is locked: {lock_path}") from None
        fd, name = tempfile.mkstemp(prefix=destination.name + ".", suffix=".tmp", dir=str(destination.parent))
        temp_path = Path(name)
        payload = json.dumps(document, indent=2, sort_keys=False) + "\n"
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, destination)
        temp_path = None
    except UpdateError:
        raise
    except OSError as exc:
        raise UpdateError(f"could not install updated table: {exc}") from None
    finally:
        if temp_path is not None:
            try:
                temp_path.unlink()
            except OSError:
                pass
        if lock_acquired:
            try:
                lock_path.unlink()
            except OSError:
                pass
    return result
