"""Per-call persistent ledger for real customer-side SA calls, budget contracts, and the hard budget gate.

The ledger keeps pre-call registration, no refund on failure, and file locking.

Attempt state machine: RUN (planned calls) -> INTENT (budget reserved before
the call) -> RESULT (``OK`` / ``FAILED`` / ``UNKNOWN_CONSERVATIVE``; failures
and invalid outputs are still charged). Interruption-consistency guarantees:

* ``reserve`` persists in the order INTENT -> state -> registry: INTENT is the
  durable proof that budget has been consumed; state is only a counter view
  that can be rebuilt from INTENT;
* Any state that cannot be explained -- state ahead of INTENT, registry ahead
  of state, duplicate or orphan RESULT rows, invalid RESULT rows, truncated
  JSONL, or unfinished INTENT rows without a valid resolution -- makes
  ``verify`` fail;
* Opening the ledger performs a full reconciliation. Only state/registry lag
  that a valid INTENT can uniquely prove is repaired forward, with recovery
  evidence written to ``SA_LEDGER_RECOVERY.jsonl``;
* An unfinished INTENT is closed as ``UNKNOWN_CONSERVATIVE`` only after
  confirming the original executor is no longer running; budget is not
  refunded. When this cannot be confirmed, the code holds and refuses further
  calls;
* After opening any ledger, the CLI must pass ``assert_usable``; when an
  unexplained inconsistency exists, it refuses to issue further SDK calls.

The ledger JSONL schema and event types are unchanged; owner fields and the
separate recovery file do not alter historical records. Historical ledgers,
raw records, and their SHA256 values are not modified.

This module does not change any SA algorithm, Ising embedding, seed, or
statistical definition.
"""
from __future__ import annotations

import json
import os
import socket
import uuid
from collections import Counter
from pathlib import Path

from .ledger_audit import (
    EVENT_INTENT,
    EVENT_RESULT,
    EVENT_RUN,
    ROW_SCHEMA,
    VALID_EVENTS,
    VALID_RESULT_STATUS,
    analyze_rows,
    as_int,
)
from .ledger_io import (
    _AtomicFileLock,
    _atomic_write_text,
    _fsync_dir,
    _jsonable,
    _process_start_ticks,
    sha256_file,
    utcnow,
)


STATE_SCHEMA = "GPU_FORECASTING_SA_LEDGER_STATE_V2"
SUMMARY_SCHEMA = "GPU_FORECASTING_SA_LEDGER_SUMMARY_V2"
VERIFICATION_SCHEMA = "GPU_FORECASTING_SA_LEDGER_VERIFICATION_V2"
REGISTRY_SCHEMA = "GPU_FORECASTING_SA_BUDGET_REGISTRY_V1"
RECOVERY_SCHEMA = "GPU_FORECASTING_SA_LEDGER_RECOVERY_V1"
DEFAULT_CONTRACT_ID = "GPU_FORECASTING_CLIENT_SA_LEDGER"

CATEGORY_CAPS = {
    "prediction": 2560,
    "training": 384,
    "research_comparison": 2944,
    "diagnostic_recovery": 256,
}
PRIMARY_CAP = 2944
HARD_CAP = 6144

# Used only for verification when a historical ledger path is explicitly provided; customer software does not depend on these assets.
HISTORICAL_LEDGER_ATTEMPTS = 429312
HISTORICAL_LEDGER_SHA256 = (
    "265899ba3e2115bcc3cf2be0937306ab15508b8b345184e9747060cd2f71d355"
)

LEDGER_FILE = "SA_OPERATION_LEDGER.jsonl"
STATE_FILE = "SA_LEDGER_STATE.json"
LOCK_FILE = "SA_LEDGER.lock"
SUMMARY_FILE = "SA_LEDGER_SUMMARY.json"
RECOVERY_FILE = "SA_LEDGER_RECOVERY.jsonl"
# Legacy ledger file; if detected, explicitly require a new ledger directory to avoid silently changing the budget.
LEGACY_STATE_FILE = "R2_SA_LEDGER_STATE.json"


class LedgerError(RuntimeError):
    """Ledger format, identity, counter, or incomplete-state error."""


class BudgetExceeded(LedgerError):
    """Insufficient budget; must be rejected before the SDK call."""


class SALedger:
    """Independent persistent ledger for one budget contract or single ledger.

    Directory layout (specified by the caller)::

        <ledger_dir>/SA_OPERATION_LEDGER.jsonl   # append-only attempt rows
        <ledger_dir>/SA_LEDGER_STATE.json        # atomic counters
        <ledger_dir>/SA_LEDGER.lock              # fcntl lock
        <ledger_dir>/SA_LEDGER_SUMMARY.json      # written by write_summary()
        <ledger_dir>/SA_LEDGER_RECOVERY.jsonl    # traceable recovery events

    ``run_id`` is required for every attempt and registers a planned limit in
    ``begin_run``. ``contract`` is an optional dict containing the contract ID,
    contract total cap, and registry path; multiple ledgers under the same
    registry share the contract total budget.
    """

    def __init__(
        self,
        ledger_dir,
        *,
        category_caps: dict | None = None,
        primary_cap: int = PRIMARY_CAP,
        hard_cap: int = HARD_CAP,
        history_ledger_path=None,
        history_ledger_attempts: int = HISTORICAL_LEDGER_ATTEMPTS,
        history_ledger_sha256: str | None = HISTORICAL_LEDGER_SHA256,
        contract_id: str = DEFAULT_CONTRACT_ID,
        budget_config_sha256: str | None = None,
        contract: dict | None = None,
        software_version: str | None = None,
    ):
        self.dir = Path(ledger_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.ledger_path = self.dir / LEDGER_FILE
        self.state_path = self.dir / STATE_FILE
        self.lock_path = self.dir / LOCK_FILE
        self.recovery_path = self.dir / RECOVERY_FILE
        self.categories = dict(CATEGORY_CAPS if category_caps is None else category_caps)
        self.primary_cap = int(primary_cap)
        self.hard_cap = int(hard_cap)
        self.history_ledger_path = Path(history_ledger_path) if history_ledger_path else None
        self.history_ledger_attempts = int(history_ledger_attempts)
        self.history_ledger_sha256 = history_ledger_sha256
        self.contract_id = str(contract_id or DEFAULT_CONTRACT_ID)
        self.budget_config_sha256 = budget_config_sha256
        self.contract = self._normalise_contract(contract)
        self.software_version = software_version
        self.session_token = uuid.uuid4().hex
        self._verify_category_caps()
        self._init_state()

    # -- contract -----------------------------------------------------------
    def _normalise_contract(self, contract: dict | None) -> dict | None:
        if contract is None:
            return None
        cap = int(contract.get("cap", -1))
        registry = contract.get("registry_path")
        if not registry:
            raise LedgerError("Budget contract registry_path cannot be empty")
        if cap < self.hard_cap:
            raise LedgerError("Contract total cap is less than this ledger's hard cap")
        return {"cap": cap, "registry_path": str(Path(registry).expanduser().resolve())}

    def _registry_path(self) -> Path | None:
        return Path(self.contract["registry_path"]) if self.contract else None

    def _registry_lock(self):
        return _AtomicFileLock(self._registry_path().with_name(
            self._registry_path().name + ".lock"))

    def _read_registry(self) -> dict:
        path = self._registry_path()
        if path is None or not path.is_file():
            return {"schema": REGISTRY_SCHEMA, "created_utc": utcnow(),
                    "updated_utc": utcnow(), "contracts": {}}
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("schema") != REGISTRY_SCHEMA:
            raise LedgerError("Budget contract registry schema mismatch")
        if not isinstance(data.get("contracts"), dict):
            raise LedgerError("Budget contract registry contracts field is invalid")
        return data

    def _write_registry(self, registry: dict) -> None:
        path = self._registry_path()
        registry["schema"] = REGISTRY_SCHEMA
        registry["updated_utc"] = utcnow()
        _atomic_write_text(
            path,
            json.dumps(_jsonable(registry), sort_keys=True, indent=2) + "\n",
        )

    def _contract_entry(self, registry: dict, *, create: bool) -> dict | None:
        contracts = registry["contracts"]
        entry = contracts.get(self.contract_id)
        if entry is None:
            if not create:
                return None
            entry = {
                "cap": int(self.contract["cap"]),
                "config_sha256": self.budget_config_sha256,
                "total_attempts": 0,
                "ledgers": {},
                "created_utc": utcnow(),
            }
            contracts[self.contract_id] = entry
            return entry
        if int(entry.get("cap", -1)) != int(self.contract["cap"]):
            raise LedgerError(
                f"Contract {self.contract_id} registry total cap {entry.get('cap')} "
                f"does not match budget configuration {self.contract['cap']}"
            )
        if entry.get("config_sha256") != self.budget_config_sha256:
            raise LedgerError(
                f"Contract {self.contract_id} registry config digest does not match "
                "the current budget configuration; budget must not be changed silently"
            )
        return entry

    def _ensure_contract_registry_new(self) -> None:
        """For newly created, zero-usage ledgers only; never touches counters of existing ledgers."""
        if self.contract is None:
            return
        with self._registry_lock():
            registry = self._read_registry()
            self._contract_entry(registry, create=True)
            self._write_registry(registry)

    # -- state -------------------------------------------------------------
    def _verify_category_caps(self) -> None:
        if not self.categories:
            raise LedgerError("Ledger category budgets are empty")
        if any(int(v) < 0 for v in self.categories.values()):
            raise LedgerError("Ledger category budgets cannot be negative")
        if sum(int(v) for v in self.categories.values()) > self.hard_cap:
            raise LedgerError("Sum of category budgets exceeds the hard cap")
        if self.primary_cap > self.hard_cap:
            raise LedgerError("Primary budget exceeds the hard cap")
        if self.primary_cap < 0 or self.hard_cap < 0:
            raise LedgerError("Ledger budgets cannot be negative")

    def _initial_state(self) -> dict:
        return {
            "schema": STATE_SCHEMA,
            "contract_id": self.contract_id,
            "created_utc": utcnow(),
            "updated_utc": utcnow(),
            "software_version": self.software_version,
            "budget_config_sha256": self.budget_config_sha256,
            "contract": dict(self.contract) if self.contract else None,
            "total_attempts": 0,
            "categories": {name: 0 for name in self.categories},
            "runs": {},
            "last_intent_seq": 0,
            "caps": {
                "categories": dict(self.categories),
                "primary": int(self.primary_cap),
                "hard": int(self.hard_cap),
            },
            "history": {
                "path": str(self.history_ledger_path) if self.history_ledger_path else None,
                "expected_attempts": int(self.history_ledger_attempts),
                "expected_sha256": self.history_ledger_sha256,
                "unchanged": None,
            },
        }

    def _init_state(self) -> None:
        with self._lock():
            if not self.state_path.is_file():
                if (self.dir / LEGACY_STATE_FILE).is_file():
                    raise LedgerError(
                        "Legacy-format ledger detected; the software will not silently "
                        "reuse the old budget. Use a new --sa-ledger directory, or "
                        "explicitly audit and migrate the ledger."
                    )
                self._write_state(self._initial_state())
                self._ensure_contract_registry_new()
                return
            if (self.dir / LEGACY_STATE_FILE).is_file():
                raise LedgerError(
                    "Ledger directory contains both legacy-format and current-format "
                    "state files; audit manually before use"
                )
            state = self._read_state()
            if state.get("schema") != STATE_SCHEMA:
                raise LedgerError("Ledger state schema mismatch")
            saved = state.get("caps", {})
            if saved.get("categories") != self.categories:
                raise LedgerError("Ledger category budgets differ from request")
            if int(saved.get("primary", -1)) != self.primary_cap:
                raise LedgerError("Ledger primary budget differs from request")
            if int(saved.get("hard", -1)) != self.hard_cap:
                raise LedgerError("Ledger hard cap differs from request")
            if state.get("contract_id") != self.contract_id:
                raise LedgerError(
                    f"Ledger contract_id {state.get('contract_id')} does not match "
                    f"request {self.contract_id}"
                )
            if state.get("budget_config_sha256") != self.budget_config_sha256:
                raise LedgerError(
                    "Ledger budget configuration digest differs from request; budget "
                    "must not be changed silently when recovering an existing ledger"
                )
            if state.get("contract") != (dict(self.contract) if self.contract else None):
                raise LedgerError("Ledger contract registry identity differs from request")
            if state.get("software_version") != self.software_version:
                raise LedgerError(
                    "Ledger software version differs from request; refusing calls on an "
                    "unaudited cross-version ledger"
                )
            if self.contract is not None:
                try:
                    registry = self._read_registry()
                except LedgerError:
                    raise
                entry = self._contract_entry(registry, create=False)
                if entry is None and int(state.get("total_attempts", 0)) > 0:
                    raise LedgerError(
                        f"Contract {self.contract_id} is missing from the registry, "
                        f"but ledger count is {state.get('total_attempts')}; "
                        "unexplained budget usage"
                    )
                if entry is not None:
                    ledger_key = str(self.dir.resolve())
                    recorded = int(entry["ledgers"].get(ledger_key, 0))
                    if recorded > int(state.get("total_attempts", 0)):
                        raise LedgerError(
                            f"Contract registry records {recorded} attempts for this "
                            f"ledger, greater than ledger state "
                            f"{state.get('total_attempts')}; unexplained budget usage"
                        )

    def _read_state(self) -> dict:
        state = json.loads(self.state_path.read_text(encoding="utf-8"))
        if not isinstance(state, dict):
            raise LedgerError("Ledger state top level must be a JSON object")
        # Older state versions have no last_intent_seq; fill it in memory from
        # total without silently writing it to disk.
        state.setdefault("last_intent_seq", int(state.get("total_attempts", 0)))
        return state

    def _write_state(self, state: dict) -> None:
        state["updated_utc"] = utcnow()
        _atomic_write_text(
            self.state_path,
            json.dumps(_jsonable(state), sort_keys=True, indent=2) + "\n",
        )

    def _lock(self):
        return _AtomicFileLock(self.lock_path)

    def _append(self, row: dict, *, fsync: bool = True) -> dict:
        self.dir.mkdir(parents=True, exist_ok=True)
        with open(self.ledger_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(_jsonable(row), sort_keys=True, separators=(",", ":")) + "\n")
            fh.flush()
            if fsync:
                os.fsync(fh.fileno())
        return row

    def _append_recovery(self, record: dict) -> dict:
        record = {
            "schema": RECOVERY_SCHEMA,
            "contract_id": self.contract_id,
            "software_version": self.software_version,
            "timestamp_utc": utcnow(),
            **_jsonable(record),
        }
        with open(self.recovery_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        return record

    def _owner_payload(self) -> dict:
        return {
            "pid": os.getpid(),
            "host": socket.gethostname(),
            "process_start_ticks": _process_start_ticks(os.getpid()),
            "session": self.session_token,
        }

    def _owner_verdict(self, owner) -> str:
        """Determine the original executor's status for an unfinished INTENT.

        Returns ``SELF`` (this ledger instance), ``DEAD`` (provably exited),
        ``ALIVE`` (may still be running), or ``UNKNOWN`` (cross-host/missing
        evidence).
        """
        if not isinstance(owner, dict) or not owner.get("pid"):
            return "UNKNOWN"
        try:
            pid = int(owner["pid"])
        except (TypeError, ValueError):
            return "UNKNOWN"
        host = owner.get("host")
        if host and host != socket.gethostname():
            return "UNKNOWN"
        session = owner.get("session")
        if pid == os.getpid():
            return "SELF" if session == self.session_token else "UNKNOWN"
        now_ticks = _process_start_ticks(pid)
        if now_ticks is None:
            # On Linux a missing /proc/<pid> proves the process exited; when
            # /proc is unavailable (other platform or permission error) treat
            # owner state as UNKNOWN rather than auto-closing a live run.
            if not Path("/proc").is_dir():
                return "UNKNOWN"
            if not Path(f"/proc/{int(pid)}").exists():
                return "DEAD"
            return "UNKNOWN"
        saved = owner.get("process_start_ticks")
        if saved is not None and int(saved) != int(now_ticks):
            return "DEAD"
        return "ALIVE"

    # -- run registration ---------------------------------------------------
    def begin_run(self, *, run_id: str, category: str, planned_calls: int,
                  metadata: dict | None = None) -> dict:
        if not run_id:
            raise LedgerError("run_id cannot be empty")
        self._check_category(category)
        planned = int(planned_calls)
        if planned <= 0:
            raise LedgerError("planned_calls must be positive")
        if planned > self.categories[category]:
            raise BudgetExceeded(
                f"run {run_id} planned {planned} exceeds category {category} budget "
                f"{self.categories[category]}"
            )
        with self._lock():
            state = self._read_state()
            self._preflight_locked(state)
            existing = state["runs"].get(run_id)
            if existing:
                if existing["category"] != category or int(existing["planned_calls"]) != planned:
                    raise LedgerError(
                        f"run {run_id} is already registered as "
                        f"{existing['category']}/{existing['planned_calls']}, which "
                        f"differs from request {category}/{planned}"
                    )
                return {"run_id": run_id, "category": category,
                        "planned_calls": planned, "created": False}
            # Preflight remaining budget at planning time so an accepted run
            # does not fail partway through.
            cat_used = int(state["categories"][category])
            cat_remaining = int(self.categories[category]) - cat_used
            if planned > cat_remaining:
                raise BudgetExceeded(
                    f"run {run_id} planned {planned} exceeds remaining budget for "
                    f"category {category}: {cat_remaining} "
                    f"(cap {self.categories[category]}, used {cat_used})"
                )
            if category in ("prediction", "training"):
                primary_used = int(state["categories"]["prediction"]) + \
                    int(state["categories"]["training"])
                primary_remaining = int(self.primary_cap) - primary_used
                if planned > primary_remaining:
                    raise BudgetExceeded(
                        f"run {run_id} planned {planned} exceeds remaining primary "
                        f"budget: {primary_remaining} "
                        f"(cap {self.primary_cap}, used {primary_used})"
                    )
            hard_remaining = int(self.hard_cap) - int(state["total_attempts"])
            if planned > hard_remaining:
                raise BudgetExceeded(
                    f"run {run_id} planned {planned} exceeds remaining hard-cap "
                    f"budget: {hard_remaining}"
                )
            if self.contract is not None:
                with self._registry_lock():
                    registry = self._read_registry()
                    entry = self._contract_entry(registry, create=False)
                    if entry is None:
                        raise LedgerError(
                            f"Contract {self.contract_id} is not registered in the "
                            "registry; initialize the ledger with the same budget "
                            "configuration"
                        )
                    remaining = int(entry["cap"]) - int(entry["total_attempts"])
                    if planned > remaining:
                        raise BudgetExceeded(
                            f"run {run_id} planned {planned} exceeds remaining "
                            f"contract budget: {remaining}"
                        )
            run_record = {
                "category": category,
                "planned_calls": planned,
                "attempts": 0,
                "metadata": _jsonable(metadata or {}),
                "created_utc": utcnow(),
            }
            # RUN first: after a crash the RUN row uniquely rebuilds the run
            # registration in state.
            run_row = {
                "schema": ROW_SCHEMA, "contract_id": self.contract_id,
                "event": EVENT_RUN, "run_id": run_id, "category": category,
                "planned_calls": planned, "metadata": _jsonable(metadata or {}),
                "owner": self._owner_payload(),
                "timestamp_utc": utcnow(),
            }
            self._append(run_row)
            state["runs"][run_id] = run_record
            self._write_state(state)
            return {"run_id": run_id, "category": category,
                    "planned_calls": planned, "created": True}

    # -- per-call reservation ----------------------------------------------
    def _check_category(self, category: str) -> None:
        if category not in self.categories:
            raise LedgerError(f"Unknown budget category {category!r}")

    def reserve(self, *, category: str, run_id: str,
                context: dict | None = None) -> dict:
        """Register one attempt; only after it returns may the caller construct/call the SDK.

        Persistence order: INTENT (fsync) -> state (atomic replace) -> contract
        registry. INTENT is the proof of budget consumption; after a crash,
        state can be rebuilt from INTENT.
        """
        self._check_category(category)
        if not run_id:
            raise LedgerError("run_id cannot be empty")
        with self._lock():
            state = self._read_state()
            self._preflight_locked(state)
            state = self._read_state()
            run = state["runs"].get(run_id)
            if run is None:
                raise LedgerError(f"run {run_id} is not registered; call begin_run first")
            if run["category"] != category:
                raise LedgerError(f"run {run_id} category {run['category']} != {category}")
            if int(run["attempts"]) >= int(run["planned_calls"]):
                raise BudgetExceeded(
                    f"run {run_id} planned calls {run['planned_calls']} are exhausted"
                )
            total = int(state["total_attempts"])
            used_cat = int(state["categories"][category])
            primary_used = int(state["categories"]["prediction"]) + \
                int(state["categories"]["training"])
            if used_cat >= self.categories[category]:
                raise BudgetExceeded(
                    f"Category {category} budget {self.categories[category]} is exhausted"
                )
            if category in ("prediction", "training") and \
                    primary_used >= self.primary_cap:
                raise BudgetExceeded(
                    f"Primary budget {self.primary_cap} is exhausted"
                )
            if total >= self.hard_cap:
                raise BudgetExceeded(f"Hard cap {self.hard_cap} is exhausted")
            total += 1
            attempt_id = f"ATT-{total:06d}"
            intent = {
                "schema": ROW_SCHEMA, "contract_id": self.contract_id,
                "event": EVENT_INTENT, "attempt_id": attempt_id, "seq": total,
                "run_id": run_id, "category": category,
                "context": _jsonable(context or {}),
                "owner": self._owner_payload(),
                "timestamp_utc": utcnow(),
            }

            def persist() -> None:
                self._append(intent)
                state["total_attempts"] = total
                state["categories"][category] = used_cat + 1
                state["runs"][run_id]["attempts"] = int(run["attempts"]) + 1
                state["last_intent_seq"] = total
                self._write_state(state)

            if self.contract is not None:
                with self._registry_lock():
                    registry = self._read_registry()
                    entry = self._contract_entry(registry, create=False)
                    if entry is None:
                        raise LedgerError(f"Contract {self.contract_id} is not registered in the registry")
                    if int(entry["total_attempts"]) >= int(entry["cap"]):
                        raise BudgetExceeded(
                            f"Budget contract {self.contract_id} total cap {entry['cap']} is exhausted"
                        )
                    persist()
                    entry["total_attempts"] = int(entry["total_attempts"]) + 1
                    ledger_key = str(self.dir.resolve())
                    entry["ledgers"][ledger_key] = int(
                        entry["ledgers"].get(ledger_key, 0)) + 1
                    self._write_registry(registry)
            else:
                persist()
            returned = dict(intent)
            returned["_session_token"] = self.session_token
            returned["_finished"] = False
            return returned

    def finish(self, attempt: dict, *, ok: bool, samples: int = 0,
               wall_seconds: float = 0.0, meta: dict | None = None,
               error: str | None = None, status: str | None = None) -> dict:
        """Record an attempt result; failures/invalid outputs are also written and retained."""
        if not isinstance(attempt, dict) or attempt.get("event") != EVENT_INTENT:
            raise LedgerError("finish requires the INTENT record returned by reserve")
        if attempt.get("_finished"):
            raise LedgerError(
                f"attempt {attempt.get('attempt_id')} already has a result; duplicate RESULT refused"
            )
        if attempt.get("_session_token") != self.session_token:
            raise LedgerError(
                "attempt does not belong to the current ledger instance; "
                "cross-process/cross-session results must be handled through "
                "UNKNOWN_CONSERVATIVE recovery"
            )
        attempt_id = str(attempt["attempt_id"])
        seq = int(attempt["seq"])
        if attempt_id != f"ATT-{seq:06d}":
            raise LedgerError(f"attempt_id does not match seq: {attempt_id}/{seq}")
        if status is None:
            status = "OK" if ok else "FAILED"
        if status not in VALID_RESULT_STATUS:
            raise LedgerError(f"Invalid RESULT status: {status!r}")
        row = {
            "schema": ROW_SCHEMA, "contract_id": self.contract_id,
            "event": EVENT_RESULT, "attempt_id": attempt_id,
            "seq": seq, "run_id": attempt["run_id"],
            "category": attempt["category"], "status": status, "ok": bool(ok),
            "samples": int(samples), "wall_seconds": float(wall_seconds),
            "error": (str(error)[:800] if error else None),
            "meta": _jsonable(meta or {}), "owner": self._owner_payload(),
            "timestamp_utc": utcnow(),
        }
        with self._lock():
            state = self._read_state()
            run = state["runs"].get(str(attempt["run_id"]))
            if run is None:
                raise LedgerError(f"RESULT run {attempt['run_id']} is not registered")
            if run["category"] != attempt["category"]:
                raise LedgerError("RESULT run category does not match INTENT")
            if attempt["category"] not in self.categories:
                raise LedgerError("RESULT category is invalid")
            if seq < 1 or seq > int(state["total_attempts"]):
                raise LedgerError(
                    f"RESULT seq {seq} is outside the registered ledger range "
                    f"{state['total_attempts']}"
                )
            self._append(row)
        attempt["_finished"] = True
        return row

    def close_unknown(self, *, run_id: str | None = None, note: str = "",
                      force: bool = False) -> list[dict]:
        """Explicitly mark INTENT rows without a result row as unknown (budget is not refunded).

        By default only INTENTs that are provably exited (DEAD), belong to
        this instance (SELF), or whose local process no longer exists (PID
        reuse) may be closed. It refuses while the original executor may still
        be running; operators may use ``force=True`` after manually confirming
        there is no active executor.
        """
        with self._lock():
            self._recover_locked(close_unknown=False, force_unknown=False,
                                 note="close_unknown-preflight")
            rows = self.read_rows()
            unfinished = self._unfinished_intents(rows)
            if run_id is not None:
                unfinished = [r for r in unfinished if r.get("run_id") == run_id]
            verdicts = [(row, self._owner_verdict(row.get("owner")))
                        for row in unfinished]
            blocked = [(row, verdict) for row, verdict in verdicts
                       if not force and verdict not in ("SELF", "DEAD")]
            if blocked:
                detail = ", ".join(
                    f"{row.get('attempt_id')}({verdict})" for row, verdict in blocked
                )
                raise LedgerError(
                    "Unfinished INTENT exists whose original executor may still be "
                    f"running or whose exit cannot be proven: {detail}; refusing to "
                    "close, manual confirmation and force required"
                )
            out = []
            for row, verdict in verdicts:
                result = {
                    "schema": ROW_SCHEMA, "contract_id": self.contract_id,
                    "event": EVENT_RESULT, "attempt_id": row["attempt_id"],
                    "seq": int(row["seq"]), "run_id": row["run_id"],
                    "category": row["category"], "status": "UNKNOWN_CONSERVATIVE",
                    "ok": None, "samples": 0, "wall_seconds": 0.0,
                    "error": str(
                        note or "interrupted/unknown completion; counted conservatively"
                    ),
                    "meta": {"conservative": True, "owner_verdict": verdict,
                             "forced": bool(force)},
                    "owner": self._owner_payload(), "timestamp_utc": utcnow(),
                }
                self._append(result)
                self._append_recovery({
                    "action": "CLOSE_UNKNOWN",
                    "attempt_id": row["attempt_id"],
                    "seq": int(row["seq"]),
                    "run_id": row["run_id"],
                    "category": row["category"],
                    "owner_verdict": verdict,
                    "forced": bool(force),
                    "detail": str(note or ""),
                })
                out.append(result)
            return out

    # -- read / consistency -------------------------------------------------
    def read_rows(self, *, strict: bool = True) -> list[dict]:
        if not self.ledger_path.is_file():
            return []
        rows = []
        with open(self.ledger_path, encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, 1):
                if not line.strip():
                    if strict:
                        raise LedgerError(f"Ledger line {line_no} is blank; refusing to skip silently")
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise LedgerError(
                        f"Ledger line {line_no} is not complete JSON (possibly a partial write): {exc}"
                    ) from exc
                if not isinstance(row, dict):
                    raise LedgerError(f"Ledger line {line_no} is not a JSON object")
                rows.append(row)
        return rows

    def read_recovery_rows(self) -> list[dict]:
        if not self.recovery_path.is_file():
            return []
        rows = []
        with open(self.recovery_path, encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, 1):
                if not line.strip():
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise LedgerError(
                        f"Recovery file line {line_no} is not complete JSON: {exc}"
                    ) from exc
        return rows

    def _probe_tail(self) -> dict | None:
        """Read only the last JSONL line, for fast consistency checks on the write path."""
        if not self.ledger_path.is_file():
            return None
        with open(self.ledger_path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            if size == 0:
                return None
            chunk = min(size, 1 << 20)
            fh.seek(size - chunk)
            data = fh.read()
        if not data.endswith(b"\n"):
            raise LedgerError("Ledger JSONL tail is not a complete line (possibly a partial write); refusing further calls")
        lines = [ln for ln in data.split(b"\n") if ln.strip()]
        if not lines:
            return None
        try:
            row = json.loads(lines[-1].decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise LedgerError(f"Ledger JSONL tail line is corrupted: {exc}") from exc
        if not isinstance(row, dict):
            raise LedgerError("Ledger JSONL tail line is not a JSON object")
        return row

    def _probe_last_intent(self) -> dict | None:
        """Find the last INTENT within a bounded tail window; a healthy ledger only needs to look back one or two lines."""
        if not self.ledger_path.is_file():
            return None
        with open(self.ledger_path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            if size == 0:
                return None
            chunk = min(size, 1 << 18)
            fh.seek(size - chunk)
            data = fh.read()
        if not data.endswith(b"\n"):
            raise LedgerError("Ledger JSONL tail is not a complete line (possibly a partial write); refusing further calls")
        lines = data.split(b"\n")
        if chunk < size and lines:
            lines = lines[1:]  # Discard the first line of the window, which may be truncated
        for raw in reversed(lines):
            if not raw.strip():
                continue
            try:
                row = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise LedgerError(f"Ledger JSONL tail-window line is corrupted: {exc}") from exc
            if isinstance(row, dict) and row.get("event") == EVENT_INTENT:
                return row
        return None

    def _unfinished_intents(self, rows: list[dict]) -> list[dict]:
        intents = [r for r in rows if r.get("event") == EVENT_INTENT]
        finished = {r.get("attempt_id") for r in rows
                    if r.get("event") == EVENT_RESULT}
        return [r for r in intents if r.get("attempt_id") not in finished]

    def _preflight_locked(self, state: dict) -> None:
        """Fast write-path gate: does not scan all history; only checks state/tail/registry.

        If state lag can be uniquely proven from INTENT, performs a full
        recovery; any other inconsistency holds immediately. This method
        requires the ledger lock to be held.
        """
        problems = []
        try:
            total = int(state["total_attempts"])
            cats = {k: int(state["categories"][k]) for k in self.categories}
        except (KeyError, TypeError, ValueError) as exc:
            raise LedgerError(f"Ledger state counter fields are invalid: {exc}") from exc
        if total != sum(cats.values()):
            problems.append("state total != sum(categories)")
        if int(state.get("last_intent_seq", total)) != total:
            problems.append("state last_intent_seq != total")
        tail = self._probe_tail()
        if tail is None:
            if total != 0:
                problems.append("state has counters but JSONL has no rows")
        else:
            if total > 0 and tail.get("event") != EVENT_INTENT:
                last_intent = self._probe_last_intent()
                if last_intent is None:
                    problems.append(
                        "state has counters but no INTENT row found in the JSONL tail"
                    )
                else:
                    try:
                        last_seq = int(last_intent.get("seq"))
                    except (TypeError, ValueError):
                        last_seq = None
                    if last_seq != total:
                        problems.append(
                            f"last INTENT seq {last_seq} in tail does not match state "
                            f"count {total}"
                        )
            event = tail.get("event")
            if event == EVENT_INTENT:
                try:
                    seq = int(tail.get("seq"))
                except (TypeError, ValueError):
                    problems.append("invalid tail INTENT seq")
                    seq = None
                if seq is not None and seq != total:
                    problems.append(
                        f"tail INTENT seq {seq} does not match state count {total}"
                    )
            elif event not in (EVENT_RESULT, EVENT_RUN):
                problems.append(f"Invalid tail event type: {event!r}")
        if problems:
            # On tail/internal counter mismatch, attempt a full recovery; raise
            # if it cannot be uniquely explained.
            self._recover_locked(close_unknown=False, force_unknown=False,
                                 note="preflight-recovery")
            state = self._read_state()
        # Budget caps (rechecked after recovery).
        total = int(state["total_attempts"])
        if total > self.hard_cap:
            raise LedgerError("Ledger count exceeds the hard cap")
        for name, cap in self.categories.items():
            if int(state["categories"][name]) > int(cap):
                raise LedgerError(f"Category {name} count exceeds its budget")
        primary = int(state["categories"].get("prediction", 0)) + \
            int(state["categories"].get("training", 0))
        if primary > self.primary_cap:
            raise LedgerError("prediction+training exceeds the primary budget")
        self._sync_registry_locked(state, repair=True, note="preflight")

    def _sync_registry_locked(self, state: dict, *, repair: bool,
                              note: str = "") -> bool:
        """Check the contract registry; only forward repair of lagging counts is allowed, never refund downward."""
        if self.contract is None:
            return False
        with self._registry_lock():
            registry = self._read_registry()
            entry = self._contract_entry(registry, create=False)
            total = int(state["total_attempts"])
            if entry is None:
                if total == 0:
                    if not repair:
                        raise LedgerError(f"Contract {self.contract_id} is not registered in the registry")
                    self._contract_entry(registry, create=True)
                    self._write_registry(registry)
                    self._append_recovery({
                        "action": "REGISTRY_CREATE_ZERO_STATE",
                        "contract_id": self.contract_id, "detail": note,
                    })
                    return True
                raise LedgerError(
                    f"Contract {self.contract_id} is missing from the registry, but "
                    f"the ledger has consumed {total} attempts; unexplained budget usage"
                )
            contract_total = int(entry["total_attempts"])
            ledgers_sum = sum(int(v) for v in entry["ledgers"].values())
            if contract_total != ledgers_sum:
                raise LedgerError(
                    f"Contract registry total {contract_total} does not match the sum "
                    f"of ledger counts {ledgers_sum}; refusing further calls"
                )
            ledger_key = str(self.dir.resolve())
            recorded = int(entry["ledgers"].get(ledger_key, 0))
            if recorded > total:
                raise LedgerError(
                    f"Contract registry records {recorded} attempts for this ledger, "
                    f"greater than state {total}; unexplained budget usage"
                )
            if recorded == total:
                return False
            if not repair:
                raise LedgerError(
                    f"Contract registry count for this ledger {recorded} lags behind state {total}"
                )
            diff = total - recorded
            entry["ledgers"][ledger_key] = total
            entry["total_attempts"] = contract_total + diff
            if int(entry["total_attempts"]) > int(entry["cap"]):
                raise LedgerError("Contract registry exceeds contract cap after forward repair")
            self._write_registry(registry)
            self._append_recovery({
                "action": "REGISTRY_COUNT_FORWARD",
                "ledger": ledger_key,
                "from": recorded, "to": total,
                "contract_from": contract_total,
                "contract_to": int(entry["total_attempts"]),
                "proof": "PERSISTED_STATE_AND_INTENT_ROWS",
                "detail": note,
            })
            return True

    # -- row audit / recovery ----------------------------------------------
    @staticmethod
    def _as_int(value) -> int | None:
        return as_int(value)

    def _analyze_rows(self, rows: list[dict]) -> dict:
        return analyze_rows(
            rows, contract_id=self.contract_id, categories=self.categories
        )

    def _plan_recovery(self, info: dict, state: dict) -> tuple[list[dict], dict, bool]:
        """Derive state from complete INTENT/RUN records; only forward repair is allowed."""
        problems: list[str] = []
        intents = info["intents"]
        runs_rows = info["runs"]
        target_total = len(intents)
        cat_counts = Counter(str(i["category"]) for i in intents)
        run_counts = Counter(str(i["run_id"]) for i in intents)
        state_runs = state.get("runs", {})
        if not isinstance(state_runs, dict):
            raise LedgerError("Ledger state.runs field is invalid")
        old_total = self._as_int(state.get("total_attempts"))
        if old_total is None:
            raise LedgerError("Ledger state.total_attempts is invalid")
        if old_total > target_total:
            problems.append(
                f"state count {old_total} is greater than persisted INTENT count "
                f"{target_total}; no provable missing INTENT, refusing automatic recovery"
            )
        for name in self.categories:
            value = self._as_int(state.get("categories", {}).get(name))
            if value is None:
                problems.append(f"Invalid count for state category {name}")
                continue
            if value > cat_counts.get(name, 0):
                problems.append(
                    f"state category {name} count {value} is greater than persisted "
                    f"INTENT count {cat_counts.get(name, 0)}; refusing automatic recovery"
                )
        for run_id, rec in state_runs.items():
            if not isinstance(rec, dict):
                problems.append(f"state run {run_id} record is invalid")
                continue
            row = runs_rows.get(run_id)
            if row is None:
                problems.append(
                    f"state run {run_id} lacks a persisted RUN record; refusing automatic repair"
                )
                continue
            if rec.get("category") != row.get("category"):
                problems.append(f"state run {run_id} category does not match RUN record")
            if self._as_int(rec.get("planned_calls")) != self._as_int(
                    row.get("planned_calls")):
                problems.append(f"state run {run_id} planned_calls does not match RUN record")
            attempts = self._as_int(rec.get("attempts"))
            if attempts is None or attempts > run_counts.get(run_id, 0):
                problems.append(
                    f"state run {run_id} attempts {rec.get('attempts')!r} is greater "
                    f"than persisted INTENT count {run_counts.get(run_id, 0)}"
                )
        for run_id, row in runs_rows.items():
            planned = self._as_int(row.get("planned_calls"))
            if planned is not None and run_counts.get(run_id, 0) > planned:
                problems.append(
                    f"run {run_id} INTENT count {run_counts.get(run_id, 0)} "
                    f"exceeds planned {planned}"
                )
        if problems:
            raise LedgerError("Ledger cannot be uniquely recovered: " + "; ".join(problems[:8]))

        new_state = json.loads(json.dumps(state))
        changed = False
        actions: list[dict] = []
        for intent in intents:
            seq = int(intent["seq"])
            if seq > old_total:
                actions.append({
                    "action": "RECOVER_INTENT_STATE",
                    "attempt_id": intent["attempt_id"],
                    "seq": seq,
                    "run_id": intent["run_id"],
                    "category": intent["category"],
                    "proof": "PERSISTED_INTENT_ROW",
                })
        for run_id in runs_rows:
            if run_id not in state_runs:
                row = runs_rows[run_id]
                new_state["runs"][run_id] = {
                    "category": row.get("category"),
                    "planned_calls": int(row.get("planned_calls")),
                    "attempts": int(run_counts.get(run_id, 0)),
                    "metadata": row.get("metadata") or {},
                    "created_utc": row.get("timestamp_utc") or utcnow(),
                }
                actions.append({
                    "action": "RECOVER_RUN_STATE",
                    "run_id": run_id,
                    "proof": "PERSISTED_RUN_ROW",
                })
                changed = True
        for run_id, rec in new_state["runs"].items():
            target = int(run_counts.get(run_id, 0))
            if int(rec.get("attempts", 0)) != target:
                rec["attempts"] = target
                changed = True
        for name in self.categories:
            target = int(cat_counts.get(name, 0))
            if int(new_state["categories"].get(name, 0)) != target:
                new_state["categories"][name] = target
                changed = True
        if int(new_state.get("total_attempts", 0)) != target_total:
            new_state["total_attempts"] = target_total
            changed = True
        if int(new_state.get("last_intent_seq", target_total)) != target_total:
            new_state["last_intent_seq"] = target_total
            changed = True
        if changed and not any(a["action"] == "RECOVER_INTENT_STATE"
                               for a in actions):
            actions.append({
                "action": "RECOVER_COUNTERS",
                "proof": "PERSISTED_INTENT_AND_RUN_ROWS",
                "old_total": old_total,
                "new_total": target_total,
            })
        return actions, new_state, changed

    def _recover_locked(self, *, close_unknown: bool, force_unknown: bool,
                        note: str) -> dict:
        """Full reconciliation; the caller must hold the ledger lock."""
        state = self._read_state()
        rows = self.read_rows()
        info = self._analyze_rows(rows)
        if info["problems"]:
            raise LedgerError(
                "Ledger JSONL structural inconsistency: " + "; ".join(info["problems"][:8])
            )
        actions, new_state, changed = self._plan_recovery(info, state)
        recovered: list[dict] = []
        if changed:
            for action in actions:
                self._append_recovery({**action, "detail": note})
                recovered.append(action)
            self._write_state(new_state)
            state = new_state
        registry_repaired = self._sync_registry_locked(state, repair=True, note=note)
        closed: list[dict] = []
        if close_unknown:
            verdicts = [(row, self._owner_verdict(row.get("owner")))
                        for row in info["unfinished"]]
            blocked = [(row, verdict) for row, verdict in verdicts
                       if not force_unknown and verdict not in ("SELF", "DEAD")]
            if blocked:
                detail = ", ".join(
                    f"{row.get('attempt_id')}({verdict})" for row, verdict in blocked
                )
                raise LedgerError(
                    "Unfinished INTENT exists whose original executor may still be "
                    f"running or whose exit cannot be proven: {detail}; refusing to "
                    "close as UNKNOWN_CONSERVATIVE"
                )
            for row, verdict in verdicts:
                result = {
                    "schema": ROW_SCHEMA, "contract_id": self.contract_id,
                    "event": EVENT_RESULT, "attempt_id": row["attempt_id"],
                    "seq": int(row["seq"]), "run_id": row["run_id"],
                    "category": row["category"], "status": "UNKNOWN_CONSERVATIVE",
                    "ok": None, "samples": 0, "wall_seconds": 0.0,
                    "error": str(
                        note or "interrupted/unknown completion; counted conservatively"
                    ),
                    "meta": {"conservative": True, "owner_verdict": verdict,
                             "forced": bool(force_unknown)},
                    "owner": self._owner_payload(), "timestamp_utc": utcnow(),
                }
                self._append(result)
                self._append_recovery({
                    "action": "CLOSE_UNKNOWN",
                    "attempt_id": row["attempt_id"],
                    "seq": int(row["seq"]),
                    "run_id": row["run_id"],
                    "category": row["category"],
                    "owner_verdict": verdict,
                    "forced": bool(force_unknown),
                    "detail": str(note or ""),
                })
                closed.append(result)
        return {
            "state_repaired": bool(changed),
            "recovered": recovered,
            "registry_repaired": bool(registry_repaired),
            "closed_unknown": closed,
            "recovery_file": str(self.recovery_path),
        }

    def recover_pending(self, *, close_unknown: bool = True,
                        force_unknown: bool = False, note: str = "") -> dict:
        """Conservative recovery on ledger open; returns recovery evidence and verification result."""
        with self._lock():
            report = self._recover_locked(
                close_unknown=close_unknown,
                force_unknown=force_unknown,
                note=note or "assert_usable/open",
            )
        report["verification"] = self.verify()
        return report

    def assert_usable(self, *, recover_pending: bool = True,
                      force_unknown: bool = False, note: str = "") -> dict:
        """Hard gate before customer/CLI continues calls; raises LedgerError on inconsistency."""
        if recover_pending:
            self.recover_pending(
                close_unknown=True, force_unknown=force_unknown, note=note)
        verification = self.verify()
        if not verification.get("all_pass", False):
            raise LedgerError(
                "Ledger failed the integrity audit; refusing further calls: "
                + "; ".join(verification.get("problems", [])[:6])
            )
        return verification

    # -- introspection -----------------------------------------------------
    def history_check(self) -> dict:
        if self.history_ledger_path is None:
            return {"status": "NOT_CONFIGURED", "all_pass": True}
        actual_sha = sha256_file(self.history_ledger_path)
        result = {
            "path": str(self.history_ledger_path),
            "exists": self.history_ledger_path.is_file(),
            "expected_attempts": int(self.history_ledger_attempts),
            "expected_sha256": self.history_ledger_sha256,
            "actual_sha256": actual_sha,
            "sha256_match": actual_sha == self.history_ledger_sha256,
        }
        count = 0
        if self.history_ledger_path.is_file():
            with open(self.history_ledger_path, encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        count += 1
        result["actual_attempts"] = int(count)
        result["attempts_match"] = int(count) == int(self.history_ledger_attempts)
        result["all_pass"] = bool(
            result["exists"] and result["sha256_match"] and result["attempts_match"]
        )
        result["status"] = "PASS" if result["all_pass"] else "FAIL"
        return result

    def _contract_summary(self) -> dict:
        if self.contract is None:
            return {"configured": False, "status": "NOT_CONFIGURED", "all_pass": True}
        problems = []
        try:
            registry = self._read_registry()
        except Exception as exc:  # noqa: BLE001 - expose registry errors explicitly
            return {"configured": True, "status": "FAIL", "all_pass": False,
                    "problems": [f"registry unreadable: {type(exc).__name__}: {exc}"]}
        entry = registry["contracts"].get(self.contract_id)
        if entry is None:
            return {"configured": True, "status": "FAIL", "all_pass": False,
                    "problems": ["contract missing from registry"]}
        ledger_key = str(self.dir.resolve())
        recorded = int(entry["ledgers"].get(ledger_key, 0))
        contract_total = int(entry["total_attempts"])
        ledgers_sum = sum(int(v) for v in entry["ledgers"].values())
        state_total = int(self._read_state()["total_attempts"])
        if int(entry["cap"]) != int(self.contract["cap"]):
            problems.append("contract cap mismatch")
        if entry.get("config_sha256") != self.budget_config_sha256:
            problems.append("contract config sha256 mismatch")
        if contract_total > int(entry["cap"]):
            problems.append("contract total exceeds cap")
        if recorded != state_total:
            problems.append(
                f"registry ledger count {recorded} != state total {state_total}"
            )
        if contract_total != ledgers_sum:
            problems.append(
                f"registry total {contract_total} != sum(ledgers) {ledgers_sum}"
            )
        all_pass = not problems
        return {
            "configured": True,
            "contract_id": self.contract_id,
            "cap": int(entry["cap"]),
            "total_attempts": contract_total,
            "headroom": int(entry["cap"]) - contract_total,
            "registry_path": str(self._registry_path()),
            "config_sha256": entry.get("config_sha256"),
            "ledger_recorded_attempts": recorded,
            "ledgers_total": ledgers_sum,
            "n_ledgers": len(entry["ledgers"]),
            "problems": problems,
            "status": "PASS" if all_pass else "FAIL",
            "all_pass": all_pass,
        }

    def _summary_unlocked(self) -> dict:
        state = self._read_state()
        rows = self.read_rows()
        intents = [r for r in rows if r.get("event") == EVENT_INTENT]
        results = [r for r in rows if r.get("event") == EVENT_RESULT]
        finished = {r.get("attempt_id") for r in results}
        unknown = [r for r in intents if r.get("attempt_id") not in finished]
        ok = [r for r in results if r.get("status") == "OK"]
        failed = [r for r in results if r.get("status") == "FAILED"]
        unknown_closed = [r for r in results
                          if r.get("status") == "UNKNOWN_CONSERVATIVE"]
        per_category = {}
        for name in self.categories:
            cat_intents = [r for r in intents if r.get("category") == name]
            cat_results = [r for r in results if r.get("category") == name]
            per_category[name] = {
                "cap": int(self.categories.get(name, 0)),
                "attempts": int(state["categories"][name]),
                "intents": len(cat_intents),
                "ok": sum(1 for r in cat_results if r.get("status") == "OK"),
                "failed": sum(1 for r in cat_results if r.get("status") == "FAILED"),
                "unknown_conservative": sum(
                    1 for r in cat_results
                    if r.get("status") == "UNKNOWN_CONSERVATIVE"
                ) + len([r for r in unknown if r.get("category") == name]),
                "returned_samples": sum(int(r.get("samples") or 0) for r in cat_results),
                "wall_seconds": float(sum(float(r.get("wall_seconds") or 0.0)
                                          for r in cat_results)),
            }
        primary_used = per_category["prediction"]["attempts"] + \
            per_category["training"]["attempts"]
        run_summary = {}
        for run_id, rec in state["runs"].items():
            run_summary[run_id] = {
                "category": rec["category"],
                "planned_calls": int(rec["planned_calls"]),
                "attempts": int(rec["attempts"]),
                "intents": sum(1 for r in intents if r.get("run_id") == run_id),
                "ok": sum(1 for r in results
                          if r.get("run_id") == run_id and r.get("status") == "OK"),
                "failed": sum(1 for r in results
                              if r.get("run_id") == run_id and r.get("status") == "FAILED"),
                "unknown_conservative": sum(
                    1 for r in results
                    if r.get("run_id") == run_id
                    and r.get("status") == "UNKNOWN_CONSERVATIVE"
                ) + len([r for r in unknown if r["run_id"] == run_id]),
                "metadata": rec.get("metadata"),
            }
        history = self.history_check()
        return {
            "schema": SUMMARY_SCHEMA,
            "contract_id": self.contract_id,
            "software_version": self.software_version,
            "budget_config_sha256": self.budget_config_sha256,
            "created_utc": utcnow(),
            "ledger_path": str(self.ledger_path),
            "state_path": str(self.state_path),
            "recovery_path": str(self.recovery_path),
            "total_attempts": int(state["total_attempts"]),
            "last_intent_seq": int(state.get("last_intent_seq", 0)),
            "primary_attempts": int(primary_used),
            "hard_cap": int(self.hard_cap),
            "primary_cap": int(self.primary_cap),
            "headroom": int(self.hard_cap - state["total_attempts"]),
            "primary_headroom": int(self.primary_cap - primary_used),
            "categories": per_category,
            "runs": run_summary,
            "rows": {
                "intents": len(intents),
                "results": len(results),
                "ok": len(ok),
                "failed": len(failed),
                "unknown_conservative": len(unknown) + len(unknown_closed),
                "unfinished_intents": len(unknown),
                "unlogged_attempts": int(max(0, state["total_attempts"] - len(intents))),
                "pending_intents": int(max(0, len(intents) - state["total_attempts"])),
            },
            "history_ledger": history,
            "contract": self._contract_summary(),
        }

    def summary(self) -> dict:
        with self._lock():
            return self._summary_unlocked()

    def verify(self) -> dict:
        with self._lock():
            try:
                summary = self._summary_unlocked()
                state = self._read_state()
                rows = self.read_rows()
            except LedgerError as exc:
                return {
                    "schema": VERIFICATION_SCHEMA,
                    "contract_id": self.contract_id,
                    "created_utc": utcnow(),
                    "summary": {"rows": {"unreadable": True}},
                    "problems": [f"Ledger records are unreadable: {exc}"],
                    "all_pass": False,
                }
            problems: list[str] = []
            info = self._analyze_rows(rows)
            problems.extend(info["problems"])
            total = int(state["total_attempts"])
            cats = {name: int(state["categories"][name])
                    for name in self.categories}
            n_intents = len(info["intents"])
            if total != n_intents:
                if total > n_intents:
                    problems.append(
                        f"state count {total} is greater than INTENT rows {n_intents}; "
                        "budget usage without INTENT exists"
                    )
                else:
                    problems.append(
                        f"state count {total} lags behind INTENT rows {n_intents}; "
                        "traceable recovery required"
                    )
            if total != sum(cats.values()):
                problems.append("total != sum(categories)")
            for name, cap in self.categories.items():
                if cats[name] > int(cap):
                    problems.append(f"{name} exceeds cap")
                intent_count = sum(1 for r in info["intents"]
                                   if r.get("category") == name)
                if cats[name] != intent_count:
                    problems.append(
                        f"{name} state count {cats[name]} != INTENT rows {intent_count}"
                    )
            primary = cats.get("prediction", 0) + cats.get("training", 0)
            if primary > self.primary_cap:
                problems.append("prediction+training exceeds primary cap")
            if total > self.hard_cap:
                problems.append("total exceeds hard cap")
            if int(state.get("last_intent_seq", total)) != total:
                problems.append(
                    f"state last_intent_seq {state.get('last_intent_seq')} != {total}"
                )
            for run_id, rec in state["runs"].items():
                attempts = int(rec["attempts"])
                planned = int(rec["planned_calls"])
                if attempts > planned:
                    problems.append(f"run {run_id} exceeds planned calls")
                row = info["runs"].get(run_id)
                if row is None:
                    problems.append(f"state run {run_id} is missing RUN record")
                else:
                    if rec.get("category") != row.get("category"):
                        problems.append(f"state run {run_id} category does not match RUN")
                    if planned != self._as_int(row.get("planned_calls")):
                        problems.append(f"state run {run_id} planned_calls does not match RUN")
                intent_count = sum(1 for r in info["intents"]
                                   if r["run_id"] == run_id)
                if attempts != intent_count:
                    problems.append(
                        f"run {run_id} state attempts {attempts} "
                        f"!= INTENT rows {intent_count}"
                    )
            for run_id in info["runs"]:
                if run_id not in state["runs"]:
                    problems.append(f"RUN {run_id} does not appear in state")
            if info["unfinished"]:
                problems.append(
                    f"{len(info['unfinished'])} unfinished INTENT rows; "
                    "must be handled as UNKNOWN_CONSERVATIVE"
                )
            if info["results"] and len(info["results"]) > len(info["intent_by_id"]):
                problems.append("More RESULT rows than INTENT rows")
            if not summary["history_ledger"].get("all_pass", False):
                problems.append("historical research ledger changed")
            contract = summary.get("contract") or {}
            if self.contract is not None and not contract.get("all_pass", False):
                detail = "; ".join(contract.get("problems", [])[:4])
                problems.append(
                    "budget contract registry check failed"
                    + (f": {detail}" if detail else "")
                )
            # Deduplicate while preserving order for report re-verification.
            unique: list[str] = []
            for item in problems:
                if item not in unique:
                    unique.append(item)
            return {
                "schema": VERIFICATION_SCHEMA,
                "contract_id": self.contract_id,
                "created_utc": utcnow(),
                "summary": summary,
                "problems": unique,
                "all_pass": not unique,
            }

    def write_summary(self, path=None) -> dict:
        out = Path(path) if path else self.dir / SUMMARY_FILE
        summary = self.summary()
        summary["verification"] = self.verify()
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + ".tmp")
        tmp.write_text(json.dumps(_jsonable(summary), sort_keys=True, indent=2) + "\n",
                       encoding="utf-8")
        os.replace(tmp, out)
        return summary
