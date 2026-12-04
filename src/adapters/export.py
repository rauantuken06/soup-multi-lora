"""Atomic packaging of adapter artifacts into an uncompressed tar.

The archive contains exactly two regular files at the root:
``adapter_config.json`` and ``adapter_model.safetensors``.

Publication protocol (``package_adapter``):

1. **Validate the staging directory**: exactly the two files, both regular;
   the config is a PEFT LoRA config; the safetensors file is *structurally
   complete*: its header parses, every tensor's byte range matches its dtype
   and shape, the ranges tile the data region exactly, and the file size equals
   ``8 + header + data`` (a truncated or partially written file is rejected).
   LoRA A/B pairs and their ranks must agree with the config.
2. **Preflight storage**: refuse early (``ArtifactStorageError``, reason
   ``InsufficientStorage``) if the destination filesystem cannot hold the
   archive plus a configurable reserve, instead of writing a partial file.
3. **Write a temporary tar** next to the destination, flush and fsync it.
4. **Verify the temporary tar** before publication: exactly the two members,
   each the size of its source, and the embedded safetensors header intact.
5. ``os.replace`` it into place (atomic on POSIX and Windows) and fsync the
   directory (POSIX), so a reader never observes a partial archive and a
   published archive survives a crash.

Any failure removes the temporary file. Filesystem errors are wrapped in
``ArtifactStorageError`` with a short reason (``InsufficientStorage``,
``StorageIOError``) so job failures carry an actionable cause without paths
or job data.

Validation runs once, before publication. Downloads serve the immutable file
without re-validating it.
"""

from __future__ import annotations

import errno
import json
import math
import os
import secrets
import shutil
import stat
import struct
import tarfile
import time
from pathlib import Path
from typing import BinaryIO, Optional

from src.engine.interfaces import ADAPTER_CONFIG_NAME, ADAPTER_FILE_NAMES, ADAPTER_WEIGHTS_NAME

# Upper bound on a safetensors JSON header we are willing to parse.
_MAX_SAFETENSORS_HEADER = 100 * 1024 * 1024
# Bytes per element of every safetensors dtype.
_DTYPE_BYTES = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E5M2": 1, "F8_E4M3": 1,
    "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
    "I32": 4, "U32": 4, "F32": 4,
    "I64": 8, "U64": 8, "F64": 8,
}
# Tar overhead: 512-byte header per member, padding to 512, two zero blocks, record padding.
_TAR_OVERHEAD_BYTES = 64 * 1024
_STORAGE_ERRNOS = {errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC), errno.EFBIG}
TMP_SUFFIX = ".tmp"


class ArtifactError(ValueError):
    """The adapter files or archive are invalid (never published)."""


class ArtifactStorageError(ArtifactError):
    """The filesystem could not store the archive (e.g. it is full)."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


def storage_reason(exc: BaseException) -> Optional[str]:
    """Short, non-sensitive cause for a filesystem error, or None if it is not one."""
    if isinstance(exc, ArtifactStorageError):
        return exc.reason
    if isinstance(exc, OSError):
        if exc.errno in _STORAGE_ERRNOS:
            return "InsufficientStorage"
        return "StorageIOError"
    return None


def failure_reason(exc: BaseException) -> str:
    """Job failure reason for an export/packaging exception (no paths, no job data)."""
    reason = storage_reason(exc)
    if reason is not None:
        return reason
    if isinstance(exc, ArtifactError):
        return "ArtifactInvalid"
    return type(exc).__name__


# ----------------------------------------------------------------- config
def _validate_config_bytes(data: bytes) -> dict:
    try:
        cfg = json.loads(data)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ArtifactError(f"{ADAPTER_CONFIG_NAME} is not valid JSON") from exc
    if not isinstance(cfg, dict):
        raise ArtifactError(f"{ADAPTER_CONFIG_NAME} must be a JSON object")
    if cfg.get("peft_type") != "LORA":
        raise ArtifactError(f"{ADAPTER_CONFIG_NAME}: peft_type must be LORA")
    r = cfg.get("r")
    if not isinstance(r, int) or isinstance(r, bool) or r < 1:
        raise ArtifactError(f"{ADAPTER_CONFIG_NAME}: r must be a positive integer")
    alpha = cfg.get("lora_alpha")
    if not isinstance(alpha, (int, float)) or isinstance(alpha, bool) or not math.isfinite(alpha) or alpha <= 0:
        raise ArtifactError(f"{ADAPTER_CONFIG_NAME}: lora_alpha must be a positive number")
    targets = cfg.get("target_modules")
    if not isinstance(targets, list) or not targets or not all(isinstance(t, str) and t for t in targets):
        raise ArtifactError(f"{ADAPTER_CONFIG_NAME}: target_modules must be a non-empty list of names")
    return cfg


# ----------------------------------------------------------------- safetensors
def _read_safetensors_header(fh: BinaryIO, size: int) -> tuple[dict, int]:
    raw = fh.read(8)
    if len(raw) != 8:
        raise ArtifactError("safetensors file too short")
    (header_len,) = struct.unpack("<Q", raw)
    if header_len < 2 or header_len > _MAX_SAFETENSORS_HEADER or 8 + header_len > size:
        raise ArtifactError("invalid safetensors header length")
    blob = fh.read(header_len)
    if len(blob) != header_len:
        raise ArtifactError("truncated safetensors header")
    try:
        header = json.loads(blob)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ArtifactError("invalid safetensors header") from exc
    if not isinstance(header, dict):
        raise ArtifactError("invalid safetensors header")
    return header, header_len


def _check_safetensors_layout(header: dict, data_len: int) -> dict[str, list[int]]:
    """Every tensor's byte range must match dtype x shape and the ranges must tile the data."""
    meta = header.get("__metadata__")
    if meta is not None and not (isinstance(meta, dict) and all(isinstance(v, str) for v in meta.values())):
        raise ArtifactError("invalid safetensors metadata")
    spans: list[tuple[int, int]] = []
    shapes: dict[str, list[int]] = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(info, dict):
            raise ArtifactError("invalid safetensors tensor entry")
        dtype, shape, offsets = info.get("dtype"), info.get("shape"), info.get("data_offsets")
        if dtype not in _DTYPE_BYTES:
            raise ArtifactError("unknown safetensors dtype")
        if not isinstance(shape, list) or not all(isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in shape):
            raise ArtifactError("invalid safetensors shape")
        if (not isinstance(offsets, list) or len(offsets) != 2
                or not all(isinstance(o, int) and not isinstance(o, bool) for o in offsets)):
            raise ArtifactError("invalid safetensors data offsets")
        begin, end = offsets
        if not 0 <= begin <= end <= data_len or end - begin != math.prod(shape) * _DTYPE_BYTES[dtype]:
            raise ArtifactError("safetensors tensor range does not match its dtype and shape")
        spans.append((begin, end))
        shapes[name] = shape
    if not shapes:
        raise ArtifactError("safetensors file has no tensors")
    pos = 0
    for begin, end in sorted(spans):
        if begin != pos:
            raise ArtifactError("safetensors tensor ranges overlap or leave gaps")
        pos = end
    if pos != data_len:
        raise ArtifactError("safetensors data region not fully covered (truncated or padded file)")
    return shapes


def validate_safetensors(path: Path) -> dict[str, list[int]]:
    """Structural check of a complete safetensors file; returns tensor shapes by name."""
    size = Path(path).stat().st_size
    with open(path, "rb") as fh:
        header, header_len = _read_safetensors_header(fh, size)
    return _check_safetensors_layout(header, size - 8 - header_len)


def _check_lora_pairs(shapes: dict[str, list[int]], r: int) -> None:
    """Every ``lora_A`` has its ``lora_B``, with rank ``r`` on the shared dimension."""
    a = {k[: -len(".lora_A.weight")]: v for k, v in shapes.items() if k.endswith(".lora_A.weight")}
    b = {k[: -len(".lora_B.weight")]: v for k, v in shapes.items() if k.endswith(".lora_B.weight")}
    if not a or set(a) != set(b) or len(a) + len(b) != len(shapes):
        raise ArtifactError("safetensors must hold matching lora_A/lora_B pairs only")
    for mod, sa in a.items():
        sb = b[mod]
        if len(sa) != 2 or len(sb) != 2 or sa[0] != r or sb[1] != r:
            raise ArtifactError("LoRA tensor shapes disagree with the configured rank")


def validate_adapter_dir(src_dir: Path) -> None:
    src_dir = Path(src_dir)
    names = sorted(os.listdir(src_dir))
    if names != sorted(ADAPTER_FILE_NAMES):
        raise ArtifactError(f"adapter dir must contain exactly {ADAPTER_FILE_NAMES}, found {names}")
    for name in names:
        st = os.lstat(src_dir / name)
        if not stat.S_ISREG(st.st_mode):
            raise ArtifactError(f"{name} is not a regular file")
    cfg = _validate_config_bytes((src_dir / ADAPTER_CONFIG_NAME).read_bytes())
    shapes = validate_safetensors(src_dir / ADAPTER_WEIGHTS_NAME)
    _check_lora_pairs(shapes, cfg["r"])


# ----------------------------------------------------------------- packaging
def _fsync_dir(path: Path) -> None:
    """Persist a rename (POSIX). Windows cannot open directories; there it is a no-op."""
    if os.name != "posix":
        return
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def required_bytes(src_dir: Path) -> int:
    return sum((Path(src_dir) / n).stat().st_size for n in ADAPTER_FILE_NAMES) + _TAR_OVERHEAD_BYTES


def check_free_space(directory: Path, needed: int, reserve: int = 0) -> None:
    free = shutil.disk_usage(directory).free
    if free < needed + reserve:
        raise ArtifactStorageError(
            "InsufficientStorage",
            f"not enough free space for an adapter archive ({free} bytes free, {needed + reserve} needed)",
        )


def _verify_tar(path: Path, sizes: dict[str, int]) -> None:
    """The written archive holds exactly the sources, byte-count for byte-count."""
    with tarfile.open(path, mode="r:") as tar:
        members = tar.getmembers()
        if sorted(m.name for m in members) != sorted(ADAPTER_FILE_NAMES) or len(members) != 2:
            raise ArtifactError("archive verification failed: unexpected members")
        for m in members:
            if not m.isreg() or m.size != sizes[m.name]:
                raise ArtifactError("archive verification failed: member size mismatch")
        fh = tar.extractfile(ADAPTER_WEIGHTS_NAME)
        if fh is None:
            raise ArtifactError("archive verification failed: weights unreadable")
        header, header_len = _read_safetensors_header(fh, sizes[ADAPTER_WEIGHTS_NAME])
        _check_safetensors_layout(header, sizes[ADAPTER_WEIGHTS_NAME] - 8 - header_len)


def package_adapter(src_dir: Path, dest_path: Path, reserve_bytes: int = 0) -> Path:
    """Validate ``src_dir`` and atomically publish the tar at ``dest_path``."""
    src_dir, dest_path = Path(src_dir), Path(dest_path)
    validate_adapter_dir(src_dir)
    sizes = {n: (src_dir / n).stat().st_size for n in ADAPTER_FILE_NAMES}
    tmp = dest_path.with_name(f".{dest_path.name}.{secrets.token_hex(8)}{TMP_SUFFIX}")
    mtime = int(time.time())
    try:
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        check_free_space(dest_path.parent, required_bytes(src_dir), reserve_bytes)
        with open(tmp, "wb") as raw:
            with tarfile.open(fileobj=raw, mode="w", format=tarfile.USTAR_FORMAT) as tar:
                for name in ADAPTER_FILE_NAMES:
                    path = src_dir / name
                    info = tarfile.TarInfo(name=name)
                    info.size = sizes[name]
                    info.mode = 0o644
                    info.mtime = mtime
                    info.type = tarfile.REGTYPE
                    info.uid = info.gid = 0
                    info.uname = info.gname = ""
                    with path.open("rb") as fh:
                        tar.addfile(info, fh)
            raw.flush()
            os.fsync(raw.fileno())
        _verify_tar(tmp, sizes)
        os.replace(tmp, dest_path)
        _fsync_dir(dest_path.parent)
    except ArtifactError:
        tmp.unlink(missing_ok=True)
        raise
    except OSError as exc:
        tmp.unlink(missing_ok=True)
        raise ArtifactStorageError(storage_reason(exc) or "StorageIOError", f"cannot write archive: {exc.strerror}") from exc
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return dest_path


def validate_adapter_tar(path: Path) -> None:
    """Check archive layout: exactly the two expected regular root files."""
    with tarfile.open(path, mode="r:") as tar:  # "r:" = uncompressed only
        members = tar.getmembers()
        names = [m.name for m in members]
        if sorted(names) != sorted(ADAPTER_FILE_NAMES) or len(names) != 2:
            raise ArtifactError(f"unexpected archive members: {names}")
        for m in members:
            if not m.isreg() or "/" in m.name or m.name.startswith("."):
                raise ArtifactError(f"invalid member: {m.name}")


def remove_stale_temporaries(directory: Path) -> int:
    """Delete leftover ``.<name>.<hex>.tmp`` archives (from a crash) in ``directory`` only."""
    directory = Path(directory)
    if not directory.is_dir():
        return 0
    removed = 0
    for entry in directory.iterdir():
        name = entry.name
        if name.startswith(".") and name.endswith(TMP_SUFFIX) and entry.is_file() and not entry.is_symlink():
            try:
                entry.unlink()
                removed += 1
            except OSError:
                pass
    return removed
