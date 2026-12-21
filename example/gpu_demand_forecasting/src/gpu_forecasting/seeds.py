"""Frozen random seed namespaces and derivation rules.

The prediction-side namespace is ``C5DD``; the SA training namespace is
``P2_C5_D_B_SA_TRAINING_IMPLEMENTATION_AND_FIRST_BENCHMARK``:

* SA training per-call seed is ``sha256(parts)[:16] & 0xFFFFFFFF``;
* SA prediction call seed is ``sha256(parts)[:4] % (2^31-1)``;
* Gibbs call seed uses the ``CHAIN_BLOCK`` suffix;
* Exact-IID call seed takes the first 16 bytes of SHA256 and interprets them as
  big-endian;
* ``seed_u64`` takes the first 8 bytes of SHA256 as big-endian.

Seed derivation only determines random streams, not the statistical model or
result definitions. All functions are pure: they read no environment and write
no files.
"""
from __future__ import annotations

import hashlib

C5DD_SEED_NAMESPACE = "C5DD"
SA_TRAINING_SEED_NAMESPACE = (
    "P2_C5_D_B_SA_TRAINING_IMPLEMENTATION_AND_FIRST_BENCHMARK"
)


class SeedError(RuntimeError):
    """Invalid seed namespace or parameter."""


def _text(parts) -> str:
    return "|".join(str(x) for x in parts)


def sha256_int(text: str) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest(), 16)


def sa_training_seed(
    gpu: str,
    strategy: str,
    training_seed: int,
    step: int,
    condition_index: int,
) -> int:
    """Frozen 32-bit seed for a single SA training call.

    Matches the frozen SA training derivation:
    ``sha256(namespace|gpu|strategy|T|step|i|SA256_N32)[:16] & 0xFFFFFFFF``.
    """
    text = _text(
        (
            SA_TRAINING_SEED_NAMESPACE,
            gpu,
            strategy,
            int(training_seed),
            int(step),
            int(condition_index),
            "SA256_N32",
        )
    )
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16) & 0xFFFFFFFF


def sdk_seed(
    gpu: str,
    training_seed: int,
    inference_seed: int,
    origin: int,
    call_index: int,
) -> int:
    """Frozen SA prediction call seed: ``C5DD|SDK|SA|gpu|T..|I..|O..|C..``."""
    text = (
        f"{C5DD_SEED_NAMESPACE}|SDK|SA|{gpu}|T{int(training_seed)}|"
        f"I{int(inference_seed)}|O{int(origin)}|C{int(call_index)}"
    )
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:4], "big") % (2**31 - 1)


def gibbs_seed(
    gpu: str,
    training_seed: int,
    inference_seed: int,
    origin: int,
) -> int:
    """Frozen Gibbs prediction chain seed: ``C5DD|GIBBS|gpu|...|CHAIN_BLOCK``."""
    text = (
        f"{C5DD_SEED_NAMESPACE}|GIBBS|{gpu}|T{int(training_seed)}|"
        f"I{int(inference_seed)}|O{int(origin)}|CHAIN_BLOCK"
    )
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:4], "big") % (2**31 - 1)


def exact_iid_seed(gpu: str, training_seed: int, origin: int, repeat: int) -> int:
    """Frozen Exact-IID seed: first 16 bytes of ``C5DD|EXACT_IID|gpu|T..|O..|R..``."""
    text = (
        f"{C5DD_SEED_NAMESPACE}|EXACT_IID|{gpu}|T{int(training_seed)}|"
        f"O{int(origin)}|R{int(repeat)}"
    )
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:16], "big")


def seed_u64(domain: str, *parts) -> int:
    """Frozen generic 64-bit domain seed ``C5DD|domain|parts``."""
    text = "|".join([C5DD_SEED_NAMESPACE, str(domain)] + [str(x) for x in parts])
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")


def make_rng(domain: str, *parts) -> "object":
    """Convenience entry point: return a ``numpy.random.Generator`` (lazy numpy import)."""
    import numpy as np

    return np.random.default_rng(seed_u64(domain, *parts))
