"""Deterministic IO, SHA256 and atomic-write helpers."""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np


def utcnow() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_bytes(data: bytes | bytearray | np.ndarray) -> str:
    if isinstance(data, np.ndarray):
        data = np.ascontiguousarray(data).tobytes(order="C")
    return hashlib.sha256(bytes(data)).hexdigest()


def sha256_file(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_array(a: np.ndarray) -> str:
    return sha256_bytes(np.asarray(a))


def file_record(path: str | os.PathLike) -> dict:
    p = Path(path)
    return {
        "path": str(p),
        "exists": p.is_file(),
        "size_bytes": int(p.stat().st_size) if p.is_file() else 0,
        "sha256": sha256_file(p) if p.is_file() else None,
    }


def jsonable(value):
    """Recursively convert numpy / Path and similar objects to JSON-serializable types."""
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path: str | os.PathLike, payload: dict) -> dict:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    text = json.dumps(jsonable(payload), ensure_ascii=False, indent=2, sort_keys=True)
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, p)
    return file_record(p)


def read_json(path: str | os.PathLike) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_npz(path: str | os.PathLike, **arrays: np.ndarray) -> dict:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, p)
    return file_record(p)


def check_sha256(path: str | os.PathLike, expected: str) -> bool:
    return sha256_file(path) == str(expected)
