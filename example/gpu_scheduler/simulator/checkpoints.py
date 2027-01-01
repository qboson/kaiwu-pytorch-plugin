# SPDX-License-Identifier: Apache-2.0
"""Single-writer checkpoints and durable decision logs for trusted local runs."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import pickle
import random
import time

import numpy as np

from .driver import plain


def digest(path, length=None):
    """Hash a file or exactly the requested durable prefix, in bounded memory."""
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while length is None or length > 0:
            size = 1024 * 1024
            chunk = stream.read(size if length is None else min(length, size))
            if not chunk:
                if length is not None:
                    raise ValueError("Decision log shorter than durable checkpoint")
                break
            value.update(chunk)
            if length is not None:
                length -= len(chunk)
    return value.hexdigest()


def atomic_json(path, value):
    """Replace one complete UTF-8 report atomically."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(plain(value), stream, ensure_ascii=False, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def source_identity():
    """Bind the scheduler and all simulator and example modules to a run."""
    example = Path(__file__).resolve().parents[1]
    # Fingerprint the loaded scheduler, including its own CIM backend.
    from kaiwu.torch_plugin import gpu_scheduler
    package = Path(gpu_scheduler.__file__).resolve().parent
    sources = {f"scheduler/{p.relative_to(package).as_posix()}": digest(p)
               for p in sorted(package.rglob("*.py"))}
    sources.update({f"example/{p.relative_to(example).as_posix()}": digest(p)
                    for p in sorted(example.rglob("*.py"))})
    return sources


def save_checkpoint(out, state, log, planner):
    """Flush the log before publishing a checkpoint. Never serialize the live solver."""
    log.flush()
    os.fsync(log.fileno())
    payload = dict(
        state,
        log_offset=log.tell(),
        random_state=random.getstate(),
        numpy_state=np.random.get_state(),
        policy_state=planner.export_state(),
    )
    name = f"checkpoint-{state['engine'].at}-{time.time_ns()}.pkl"
    path = out / name
    temporary = path.with_suffix(".pkl.tmp")
    with temporary.open("wb") as stream:
        pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    atomic_json(out / "checkpoint.json", {
        "file": name,
        "sha256": digest(path),
        "log_sha256": digest(out / "decisions.jsonl", log.tell()),
        "at": state["engine"].at,
        "log_offset": log.tell(),
    })


def verified_pointer(out):
    """Use one checkpoint generation for the entire replay or resume."""
    pointer = json.loads((out / "checkpoint.json").read_bytes())
    if digest(out / "decisions.jsonl", pointer["log_offset"]) != pointer["log_sha256"]:
        raise ValueError("Decision log durable prefix hash mismatch")
    return pointer


def read_checkpoint(out, pointer):
    """Only load pickles from a trusted experiment directory."""
    path = out / pointer["file"]
    if digest(path) != pointer["sha256"]:
        raise ValueError("Checkpoint hash mismatch")
    state = pickle.loads(path.read_bytes())
    if state["log_offset"] != pointer["log_offset"] or state["engine"].at != pointer["at"]:
        raise ValueError("Checkpoint pointer mismatch")
    return state


def resume_checkpoint(out, identity):
    """Validate the plan and preserve any uncommitted log suffix before truncation."""
    if json.loads((out / "plan.json").read_bytes()) != identity:
        raise ValueError("Resume identity mismatch: inputs/config/window/source/backend")
    pointer = verified_pointer(out)
    state = read_checkpoint(out, pointer)
    if state["identity"] != identity:
        raise ValueError("Checkpoint identity mismatch")
    with (out / "decisions.jsonl").open("r+b") as log:
        log.seek(state["log_offset"])
        tail = log.read()
        if tail:
            (out / f"decisions.crash-tail-{time.time_ns()}.jsonl").write_bytes(tail)
            log.truncate(state["log_offset"])
    random.setstate(state.pop("random_state"))
    np.random.set_state(state.pop("numpy_state"))
    return state


@contextmanager
def run_lock(output):
    """OS-held single-writer lock, released automatically after a process crash."""
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    with (out/'.run.lock').open('a+b') as stream:
        if stream.tell() == 0:
            stream.write(b'0')
            stream.flush()
        stream.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError('Another process owns this experiment output') from error
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == 'nt':
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)
