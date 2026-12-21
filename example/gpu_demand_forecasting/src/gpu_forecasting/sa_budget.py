"""Explicit SA budget configuration loading, validation, and identity digest.

Customer full training/full prediction uses ``--sa-budget-config`` to supply a
budget contract; when omitted, the CLI continues to use the conservative default
budget. The configuration must be explicit and auditable, and an existing
ledger's budget must not be changed silently on recovery.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

BUDGET_CONFIG_SCHEMA = "GPU_FORECASTING_SA_BUDGET_CONFIG_V1"
CATEGORIES = ("prediction", "training", "research_comparison", "diagnostic_recovery")

_REQUIRED = {
    "schema", "contract_id", "description", "category_caps",
    "primary_cap", "hard_cap",
}
_OPTIONAL = {"contract", "history"}
_ALLOWED = _REQUIRED | _OPTIONAL
_HEX64 = re.compile(r"^[0-9a-fA-F]{64}$")


class BudgetConfigError(ValueError):
    """Budget configuration format, identity, or range error."""


def _require_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise BudgetConfigError(f"{name} must be an integer")
    if value < 0:
        raise BudgetConfigError(f"{name} cannot be negative")
    return int(value)


def _resolve_path(value: str, base: Path, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise BudgetConfigError(f"{name} must be a non-empty path string")
    p = Path(value).expanduser()
    if not p.is_absolute():
        p = (base / p).resolve()
    return str(p)


def canonical_budget_config(config: dict) -> dict:
    """Return the canonical budget configuration view used for SHA256."""
    return {
        "schema": config["schema"],
        "contract_id": config["contract_id"],
        "description": config["description"],
        "category_caps": {k: int(config["category_caps"][k]) for k in CATEGORIES},
        "primary_cap": int(config["primary_cap"]),
        "hard_cap": int(config["hard_cap"]),
        "contract": (
            {
                "cap": int(config["contract"]["cap"]),
                "registry_path": str(config["contract"]["registry_path"]),
            }
            if config.get("contract") is not None else None
        ),
        "history": (
            {
                "ledger_path": str(config["history"]["ledger_path"]),
                "attempts": int(config["history"]["attempts"]),
                "sha256": str(config["history"]["sha256"]),
            }
            if config.get("history") is not None else None
        ),
    }


def budget_config_sha256(config: dict) -> str:
    payload = json.dumps(
        canonical_budget_config(config), sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_budget_config(path) -> dict:
    """Read and strictly validate the explicit budget configuration; returns a view that can directly construct an SALedger."""
    p = Path(path).expanduser()
    if not p.is_file():
        raise BudgetConfigError(f"Budget configuration does not exist: {p}")
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001 - normalize to BudgetConfigError
        raise BudgetConfigError(f"Failed to parse budget configuration JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise BudgetConfigError("Budget configuration top level must be a JSON object")

    unknown = sorted(set(raw) - _ALLOWED)
    missing = sorted(_REQUIRED - set(raw))
    if unknown:
        raise BudgetConfigError(f"Budget configuration contains unknown fields: {unknown}")
    if missing:
        raise BudgetConfigError(f"Budget configuration is missing fields: {missing}")
    if raw.get("schema") != BUDGET_CONFIG_SCHEMA:
        raise BudgetConfigError(
            f"Budget configuration schema must be {BUDGET_CONFIG_SCHEMA}"
        )
    contract_id = raw.get("contract_id")
    if not isinstance(contract_id, str) or not contract_id.strip():
        raise BudgetConfigError("contract_id must be a non-empty string")
    if len(contract_id) > 160:
        raise BudgetConfigError("contract_id length must not exceed 160")
    description = raw.get("description")
    if not isinstance(description, str) or not description.strip():
        raise BudgetConfigError("description must be a non-empty string")

    caps = raw.get("category_caps")
    if not isinstance(caps, dict):
        raise BudgetConfigError("category_caps must be an object")
    if sorted(caps) != sorted(CATEGORIES):
        raise BudgetConfigError(
            f"category_caps must contain exactly {list(CATEGORIES)}"
        )
    category_caps = {k: _require_int(caps[k], f"category_caps.{k}") for k in CATEGORIES}
    primary_cap = _require_int(raw.get("primary_cap"), "primary_cap")
    hard_cap = _require_int(raw.get("hard_cap"), "hard_cap")
    if sum(category_caps.values()) > hard_cap:
        raise BudgetConfigError("Sum of category_caps exceeds hard_cap")
    if primary_cap > hard_cap:
        raise BudgetConfigError("primary_cap exceeds hard_cap")

    contract = raw.get("contract")
    normalised_contract = None
    if contract is not None:
        if not isinstance(contract, dict):
            raise BudgetConfigError("contract must be an object or null")
        if sorted(contract) != ["cap", "registry_path"]:
            raise BudgetConfigError(
                "contract must contain exactly cap and registry_path"
            )
        contract_cap = _require_int(contract.get("cap"), "contract.cap")
        if contract_cap < hard_cap:
            raise BudgetConfigError("contract.cap must not be less than this ledger's hard_cap")
        registry_path = _resolve_path(
            contract.get("registry_path"), p.parent, "contract.registry_path"
        )
        normalised_contract = {"cap": contract_cap, "registry_path": registry_path}

    history = raw.get("history")
    normalised_history = None
    if history is not None:
        if not isinstance(history, dict):
            raise BudgetConfigError("history must be an object or null")
        if sorted(history) != ["attempts", "ledger_path", "sha256"]:
            raise BudgetConfigError(
                "history must contain exactly ledger_path, attempts, and sha256"
            )
        attempts = _require_int(history.get("attempts"), "history.attempts")
        if attempts <= 0:
            raise BudgetConfigError("history.attempts must be positive")
        digest = history.get("sha256")
        if not isinstance(digest, str) or not _HEX64.match(digest):
            raise BudgetConfigError("history.sha256 must be a 64-character hexadecimal string")
        ledger_path = _resolve_path(
            history.get("ledger_path"), p.parent, "history.ledger_path"
        )
        normalised_history = {
            "ledger_path": ledger_path,
            "attempts": attempts,
            "sha256": digest.lower(),
        }

    loaded = {
        "schema": BUDGET_CONFIG_SCHEMA,
        "contract_id": contract_id.strip(),
        "description": description.strip(),
        "category_caps": category_caps,
        "primary_cap": primary_cap,
        "hard_cap": hard_cap,
        "contract": normalised_contract,
        "history": normalised_history,
    }
    loaded["config_path"] = str(p.resolve())
    loaded["config_sha256"] = budget_config_sha256(loaded)
    return loaded


def ledger_kwargs(config: dict, *, software_version: str | None = None) -> dict:
    """Convert a budget configuration into SALedger keyword arguments."""
    history = config.get("history") or {}
    kwargs = {
        "category_caps": dict(config["category_caps"]),
        "primary_cap": int(config["primary_cap"]),
        "hard_cap": int(config["hard_cap"]),
        "contract_id": str(config["contract_id"]),
        "budget_config_sha256": str(config["config_sha256"]),
        "contract": config.get("contract"),
        "software_version": software_version,
    }
    if history:
        kwargs.update({
            "history_ledger_path": history["ledger_path"],
            "history_ledger_attempts": int(history["attempts"]),
            "history_ledger_sha256": history["sha256"],
        })
    return kwargs
