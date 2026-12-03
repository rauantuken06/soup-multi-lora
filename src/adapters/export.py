"""Atomic packaging of adapter artifacts into an uncompressed tar.

The archive contains exactly two regular files at the root:
``adapter_config.json`` and ``adapter_model.safetensors``. It is written to a
temporary file in the destination directory, fsynced, and atomically renamed
into place, so a reader never observes a partial archive.
"""

from __future__ import annotations

import json
import os
import secrets
import stat
import struct
import tarfile
import time
from pathlib import Path

from src.engine.interfaces import ADAPTER_CONFIG_NAME, ADAPTER_FILE_NAMES, ADAPTER_WEIGHTS_NAME

# Upper bound on a safetensors JSON header we are willing to parse.
_MAX_SAFETENSORS_HEADER = 100 * 1024 * 1024


class ArtifactError(ValueError):
    pass


def _validate_config_bytes(data: bytes) -> None:
    try:
        cfg = json.loads(data)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ArtifactError(f"{ADAPTER_CONFIG_NAME} is not valid JSON") from exc
    if not isinstance(cfg, dict):
        raise ArtifactError(f"{ADAPTER_CONFIG_NAME} must be a JSON object")


def _validate_safetensors_header(path: Path) -> None:
    size = path.stat().st_size
    with path.open("rb") as fh:
        raw = fh.read(8)
        if len(raw) != 8:
            raise ArtifactError("safetensors file too short")
        (header_len,) = struct.unpack("<Q", raw)
        if header_len == 0 or header_len > _MAX_SAFETENSORS_HEADER or 8 + header_len > size:
            raise ArtifactError("invalid safetensors header length")
        try:
            header = json.loads(fh.read(header_len))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ArtifactError("invalid safetensors header") from exc
    if not isinstance(header, dict):
        raise ArtifactError("invalid safetensors header")


def validate_adapter_dir(src_dir: Path) -> None:
    src_dir = Path(src_dir)
    names = sorted(os.listdir(src_dir))
    if names != sorted(ADAPTER_FILE_NAMES):
        raise ArtifactError(f"adapter dir must contain exactly {ADAPTER_FILE_NAMES}, found {names}")
    for name in names:
        st = os.lstat(src_dir / name)
        if not stat.S_ISREG(st.st_mode):
            raise ArtifactError(f"{name} is not a regular file")
    _validate_config_bytes((src_dir / ADAPTER_CONFIG_NAME).read_bytes())
    _validate_safetensors_header(src_dir / ADAPTER_WEIGHTS_NAME)


def package_adapter(src_dir: Path, dest_path: Path) -> Path:
    """Validate ``src_dir`` and atomically write the tar to ``dest_path``."""
    src_dir, dest_path = Path(src_dir), Path(dest_path)
    validate_adapter_dir(src_dir)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest_path.with_name(f".{dest_path.name}.{secrets.token_hex(8)}.tmp")
    mtime = int(time.time())
    try:
        with open(tmp, "wb") as raw:
            with tarfile.open(fileobj=raw, mode="w", format=tarfile.USTAR_FORMAT) as tar:
                for name in ADAPTER_FILE_NAMES:
                    path = src_dir / name
                    info = tarfile.TarInfo(name=name)
                    info.size = path.stat().st_size
                    info.mode = 0o644
                    info.mtime = mtime
                    info.type = tarfile.REGTYPE
                    info.uid = info.gid = 0
                    info.uname = info.gname = ""
                    with path.open("rb") as fh:
                        tar.addfile(info, fh)
            raw.flush()
            os.fsync(raw.fileno())
        os.replace(tmp, dest_path)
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
